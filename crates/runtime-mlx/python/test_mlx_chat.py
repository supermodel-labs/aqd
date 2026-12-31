#!/usr/bin/env python3
"""Chat-template and EOG helpers for the MLX engine (no model load)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import aqd_settings  # noqa: F401  (the settings aqd passes at launch; before mlx_engine)
from mlx_engine import (
    CHATML_STOP,
    ThinkSplit,
    ToolCallSplit,
    ToolChoiceError,
    apply_tool_choice_guidance,
    build_parsed_message,
    clip_stop_stream,
    emit_generation_pieces,
    eos_stop_strings,
    format_openai_tool_call,
    normalize_messages,
    package_chat_template,
    package_eos_token_ids,
    parse_tool_call_payload,
    prepare_tools_request,
    prompt_has_open_think,
    render_chatml,
    resolve_tools_for_choice,
    tools_are_active,
    unique_stop_sequences,
)
from mlx_convert import restore_tokenizer_artifacts


class ChatmlTests(unittest.TestCase):
    def test_matches_llama_cpp_chatml(self) -> None:
        prompt = render_chatml(
            [{"role": "user", "content": "hello"}],
            add_generation_prompt=True,
        )
        self.assertEqual(
            prompt,
            "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n",
        )

    def test_does_not_use_plaintext_role_prefix(self) -> None:
        prompt = render_chatml([{"role": "user", "content": "hello"}])
        self.assertNotIn("user: hello", prompt)


class PackageTemplateTests(unittest.TestCase):
    def test_prefers_tokenizer_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "tokenizer_config.json").write_text(
                json.dumps({"chat_template": "{{ bos_token }}{{ message }}"}),
                encoding="utf-8",
            )
            self.assertEqual(
                package_chat_template(model_dir),
                "{{ bos_token }}{{ message }}",
            )

    def test_reads_jinja_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "chat_template.jinja").write_text("JINJA", encoding="utf-8")
            self.assertEqual(package_chat_template(model_dir), "JINJA")

    def test_missing_template_is_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(package_chat_template(Path(tmp)))


class EosTests(unittest.TestCase):
    def test_generation_config_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "generation_config.json").write_text(
                json.dumps({"eos_token_id": [128001, 128009]}),
                encoding="utf-8",
            )
            (model_dir / "config.json").write_text(
                json.dumps({"eos_token_id": 128001}),
                encoding="utf-8",
            )
            self.assertEqual(package_eos_token_ids(model_dir), [128001, 128009])

    def test_unique_stop_sequences(self) -> None:
        self.assertEqual(
            unique_stop_sequences([[128001], [128001], [12, 13], []]),
            [[128001], [12, 13]],
        )


class StopClipTests(unittest.TestCase):
    def test_strips_chatml_end(self) -> None:
        text, pending, hit = clip_stop_stream(
            "ok" + CHATML_STOP + "user:",
            "",
            (CHATML_STOP,),
        )
        self.assertEqual(text, "ok")
        self.assertEqual(pending, "")
        self.assertTrue(hit)

    def test_holds_partial_stop(self) -> None:
        text, pending, hit = clip_stop_stream("hello<|im", "", (CHATML_STOP,))
        self.assertEqual(text, "hello")
        self.assertEqual(pending, "<|im")
        self.assertFalse(hit)

    def test_strips_package_eog_surface(self) -> None:
        text, pending, hit = clip_stop_stream(
            "heights.<|eot_id|>",
            "",
            ("<|eot_id|>",),
        )
        self.assertEqual(text, "heights.")
        self.assertEqual(pending, "")
        self.assertTrue(hit)


class EosStopStringTests(unittest.TestCase):
    def test_uses_tokenizer_surface(self) -> None:
        class Tok:
            def convert_ids_to_tokens(self, tid: int) -> str:
                return {128009: "<|eot_id|>", 128001: "<|end_of_text|>"}[tid]

        self.assertEqual(
            eos_stop_strings(Tok(), [128009, 128001]),
            ("<|eot_id|>", "<|end_of_text|>"),
        )


class ConvertRestoreTests(unittest.TestCase):
    def test_copies_dropped_chat_template(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            dest = Path(tmp) / "dest"
            src.mkdir()
            dest.mkdir()
            (src / "tokenizer_config.json").write_text(
                json.dumps({"chat_template": "FROM_HF", "backend": "tokenizers"}),
                encoding="utf-8",
            )
            (dest / "tokenizer_config.json").write_text(
                json.dumps({"backend": "tokenizers"}),
                encoding="utf-8",
            )
            (src / "chat_template.jinja").write_text("JINJA", encoding="utf-8")
            restore_tokenizer_artifacts(src, dest)
            dest_cfg = json.loads((dest / "tokenizer_config.json").read_text(encoding="utf-8"))
            self.assertEqual(dest_cfg["chat_template"], "FROM_HF")
            self.assertEqual((dest / "chat_template.jinja").read_text(encoding="utf-8"), "JINJA")


class ThinkSplitTests(unittest.TestCase):
    def test_inkling_blocks_split_reasoning_and_answer(self) -> None:
        from mlx_engine import INKLING_TEXT_OPEN, INKLING_THINK_OPEN, prompt_has_open_inkling

        self.assertFalse(prompt_has_open_inkling("hello"))
        splitter = ThinkSplit()
        pieces = splitter.feed(f"{INKLING_THINK_OPEN}plan the reply")
        pieces += splitter.feed(f"{INKLING_TEXT_OPEN}hi")
        pieces += splitter.flush()
        reasoning = "".join(text for kind, text in pieces if kind == "reasoning")
        content = "".join(text for kind, text in pieces if kind == "content")
        self.assertEqual(reasoning, "plan the reply")
        self.assertEqual(content, "hi")
        self.assertNotIn("content_thinking", content)

    def test_inkling_open_prompt_starts_in_reasoning(self) -> None:
        from mlx_engine import INKLING_TEXT_OPEN, INKLING_THINK_OPEN

        prompt = f"assistant\n{INKLING_THINK_OPEN}"
        splitter = ThinkSplit.from_prompt(prompt)
        pieces = splitter.feed(f"scratch{INKLING_TEXT_OPEN}done")
        pieces += splitter.flush()
        reasoning = "".join(text for kind, text in pieces if kind == "reasoning")
        content = "".join(text for kind, text in pieces if kind == "content")
        self.assertEqual(reasoning, "scratch")
        self.assertEqual(content, "done")

    def test_inkling_role_token_is_not_answer_text(self) -> None:
        from mlx_engine import INKLING_TEXT_OPEN, INKLING_THINK_OPEN

        splitter = ThinkSplit()
        pieces = splitter.feed(f"<|message_model|>{INKLING_THINK_OPEN}plan")
        pieces += splitter.feed(f"{INKLING_TEXT_OPEN}pong")
        pieces += splitter.flush()
        content = "".join(text for kind, text in pieces if kind == "content")
        reasoning = "".join(text for kind, text in pieces if kind == "reasoning")
        self.assertEqual(reasoning, "plan")
        self.assertEqual(content, "pong")
        self.assertNotIn("message_model", content)

    def test_inkling_thinking_stops_before_end_message(self) -> None:
        from mlx_engine import INKLING_TEXT_OPEN, INKLING_THINK_OPEN

        splitter = ThinkSplit()
        pieces = splitter.feed(f"{INKLING_THINK_OPEN}The user just said \"hey\". No task.")
        pieces += splitter.feed(f"<|end_message|><|message_model|>{INKLING_TEXT_OPEN}Hey.")
        pieces += splitter.flush()
        reasoning = "".join(text for kind, text in pieces if kind == "reasoning")
        content = "".join(text for kind, text in pieces if kind == "content")
        self.assertEqual(reasoning, 'The user just said "hey". No task.')
        self.assertEqual(content, "Hey.")
        self.assertNotIn("end_message", reasoning)
        self.assertNotIn("message_model", reasoning)

    def test_qwen_open_prompt_classifies_trace_as_reasoning(self) -> None:
        prompt = "<|im_start|>assistant\n<think>\n"
        self.assertTrue(prompt_has_open_think(prompt))
        splitter = ThinkSplit.from_prompt(prompt)
        pieces = splitter.feed("Need one sentence. </think>\nCoast redwoods grow tall.")
        pieces += splitter.flush()
        reasoning = "".join(text for kind, text in pieces if kind == "reasoning")
        content = "".join(text for kind, text in pieces if kind == "content")
        self.assertIn("Need one sentence", reasoning)
        self.assertIn("Coast redwoods", content)
        self.assertNotIn("Need one sentence", content)
        self.assertNotIn("<think>", content)
        self.assertNotIn("</think>", content)

    def test_empty_think_prefill_is_answer_only(self) -> None:
        prompt = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.assertFalse(prompt_has_open_think(prompt))
        splitter = ThinkSplit.from_prompt(prompt)
        pieces = splitter.feed("Coast redwoods grow tall.")
        pieces += splitter.flush()
        content = "".join(text for kind, text in pieces if kind == "content")
        self.assertEqual(content, "Coast redwoods grow tall.")
        self.assertEqual([text for kind, text in pieces if kind == "reasoning"], [])


class ToolCallTests(unittest.TestCase):
    def test_normalize_preserves_tool_fields(self) -> None:
        messages = normalize_messages(
            [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "multiply",
                                "arguments": '{"a": 2, "b": 3}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "name": "multiply",
                    "content": "6",
                },
            ]
        )
        self.assertEqual(messages[0]["role"], "assistant")
        self.assertEqual(messages[0]["tool_calls"][0]["function"]["arguments"], {"a": 2, "b": 3})
        self.assertEqual(messages[1]["tool_call_id"], "call_1")
        self.assertEqual(messages[1]["name"], "multiply")
        self.assertEqual(messages[1]["content"], "6")

    def test_tools_are_active(self) -> None:
        tools = [{"type": "function", "function": {"name": "f"}}]
        self.assertTrue(tools_are_active(tools))
        self.assertFalse(tools_are_active(tools, "none"))
        self.assertFalse(tools_are_active(tools, {"type": "none"}))
        self.assertFalse(tools_are_active(None))

    def test_tool_choice_none_omits_tools(self) -> None:
        tools = [{"type": "function", "function": {"name": "f"}}]
        active, choice, guidance = resolve_tools_for_choice(tools, "none")
        self.assertIsNone(active)
        self.assertEqual(choice, "none")
        self.assertIsNone(guidance)

    def test_tool_choice_required(self) -> None:
        tools = [
            {"type": "function", "function": {"name": "a"}},
            {"type": "function", "function": {"name": "b"}},
        ]
        active, choice, guidance = resolve_tools_for_choice(tools, "required")
        self.assertEqual(len(active), 2)
        self.assertEqual(choice, "required")
        self.assertIn("must call", guidance.lower())

    def test_tool_choice_named_filters_tools(self) -> None:
        tools = [
            {"type": "function", "function": {"name": "a"}},
            {"type": "function", "function": {"name": "b"}},
        ]
        active, choice, guidance = resolve_tools_for_choice(
            tools, {"type": "function", "function": {"name": "b"}}
        )
        self.assertEqual([t["function"]["name"] for t in active], ["b"])
        self.assertEqual(choice, {"type": "function", "function": {"name": "b"}})
        self.assertIn("`b`", guidance)

    def test_tool_choice_named_unknown_raises(self) -> None:
        tools = [{"type": "function", "function": {"name": "a"}}]
        with self.assertRaises(ToolChoiceError):
            resolve_tools_for_choice(
                tools, {"type": "function", "function": {"name": "missing"}}
            )

    def test_tool_choice_required_without_tools_raises(self) -> None:
        with self.assertRaises(ToolChoiceError):
            resolve_tools_for_choice(None, "required")

    def test_prepare_tools_request_injects_system_guidance(self) -> None:
        tools = [{"type": "function", "function": {"name": "f"}}]
        messages, active, choice = prepare_tools_request(
            [{"role": "user", "content": "hi"}],
            tools,
            "required",
        )
        self.assertEqual(choice, "required")
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("must call", messages[0]["content"].lower())
        self.assertEqual(messages[1]["role"], "user")

    def test_apply_tool_choice_guidance_appends_system(self) -> None:
        out = apply_tool_choice_guidance(
            [{"role": "system", "content": "Be helpful."}, {"role": "user", "content": "x"}],
            "Must call a tool.",
        )
        self.assertEqual(out[0]["content"], "Be helpful.\n\nMust call a tool.")

    def test_parse_hermes_json_tool_call(self) -> None:
        parsed = parse_tool_call_payload(
            '{"name": "get_weather", "arguments": {"city": "SF"}}'
        )
        self.assertEqual(parsed, [{"name": "get_weather", "arguments": '{"city": "SF"}'}])

    def test_parse_rejects_non_tool_json(self) -> None:
        self.assertEqual(parse_tool_call_payload('{"score": 1, "label": "x"}'), [])

    def test_tool_split_streams_across_tokens(self) -> None:
        split = ToolCallSplit("<tool_call>", "</tool_call>", enabled=True)
        out: list[tuple[str, object]] = []
        for chunk in [
            "Before ",
            "<tool",
            "_call>\n",
            '{"name": "multiply", "arguments": {"a": 2, "b": 3}}',
            "\n</tool_call>After",
        ]:
            out.extend(split.feed(chunk))
        out.extend(split.flush())
        content = "".join(str(p) for k, p in out if k == "content")
        tools = [p for k, p in out if k == "tool_call"]
        self.assertEqual(content, "Before After")
        self.assertEqual(len(tools), 1)
        self.assertEqual(tools[0]["function"]["name"], "multiply")
        self.assertEqual(tools[0]["function"]["arguments"], '{"a": 2, "b": 3}')

    def test_tool_split_leaves_bare_json_as_content(self) -> None:
        # Llama-style bare JSON is not parsed — only tagged tool calls.
        split = ToolCallSplit("<tool_call>", "</tool_call>", enabled=True)
        out = split.feed(
            '{"name": "web_search", "parameters": {"queries": ["weather"]}}'
        )
        out.extend(split.flush())
        self.assertEqual(
            "".join(str(p) for k, p in out if k == "content"),
            '{"name": "web_search", "parameters": {"queries": ["weather"]}}',
        )
        self.assertEqual([p for k, p in out if k == "tool_call"], [])

    def test_build_parsed_message_finish_reason(self) -> None:
        parsed = build_parsed_message(
            {
                "content": ["hi"],
                "reasoning": [],
                "tool_calls": [
                    {
                        "id": "call_0_f",
                        "type": "function",
                        "index": 0,
                        "function": {"name": "f", "arguments": "{}"},
                    }
                ],
            }
        )
        self.assertEqual(parsed["finish_reason"], "tool_calls")
        self.assertEqual(parsed["content"], "hi")
        self.assertNotIn("index", parsed["tool_calls"][0])

    def test_streamed_tool_calls_are_array(self) -> None:
        import mlx_engine as engine

        captured: list[dict] = []
        prev = engine.emit
        engine.emit = captured.append
        accum = {"content": [], "reasoning": [], "tool_calls": []}
        call = format_openai_tool_call("multiply", '{"a": 2}', 0)
        try:
            emit_generation_pieces(
                [("tool_call", call)],
                None,
                1,
                True,
                accum,
            )
        finally:
            engine.emit = prev
        token_events = [
            e for e in captured if e.get("event") == "token" and "tool_calls" in e
        ]
        self.assertEqual(len(token_events), 1)
        tool_calls = token_events[0]["tool_calls"]
        self.assertIsInstance(tool_calls, list)
        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0]["function"]["name"], "multiply")
        self.assertEqual(accum["tool_calls"], [call])


if __name__ == "__main__":
    unittest.main()


class SplitToolPassTests(unittest.TestCase):
    """Stage 1 of a split pulls tool calls out of round text (the full-model path does it in generate). Qwen3.8's
    Qwen3-Coder XML call came back as plain content on an MLX split before."""

    TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    CALL = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"

    def engine(self):
        import mlx_engine

        eng = mlx_engine.MlxEngine()
        try:
            from mlx_lm.tool_parsers import qwen3_coder
        except ImportError as exc:
            self.skipTest(str(exc))
        eng.tokenizer = type("Tok", (), {"tool_call_start": "<tool_call>", "tool_call_end": "</tool_call>",
                                         "tool_parser": staticmethod(qwen3_coder.parse_tool_call)})()
        return eng

    def rounds(self, eng, texts, job="j1", tools=True):
        outs = []
        for i, text in enumerate(texts):
            req = {"job_id": job}
            if i == 0 and tools:
                req["tools"] = self.TOOLS
                req["tool_choice"] = "auto"
            outs.append(eng.split_tool_pass(req, {"tokens": [1], "text": text, "stop": i == len(texts) - 1}))
        return outs

    def test_a_call_cut_across_rounds_parses(self) -> None:
        eng = self.engine()
        cut = len(self.CALL) // 2
        outs = self.rounds(eng, ["Let me check. ", self.CALL[:cut], self.CALL[cut:], ""])
        self.assertEqual("".join(o["text"] for o in outs).strip(), "Let me check.")
        calls = [c for o in outs for c in o.get("tool_calls", [])]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Paris"})
        self.assertNotIn("j1", eng.split_tools)  # dropped once the job stopped

    def test_without_tools_the_text_is_untouched(self) -> None:
        eng = self.engine()
        outs = self.rounds(eng, ["plain ", self.CALL], tools=False)
        self.assertEqual("".join(o["text"] for o in outs), "plain " + self.CALL)
        self.assertFalse(any("tool_calls" in o for o in outs))

    def test_cancel_drops_the_splitter(self) -> None:
        eng = self.engine()
        eng.split_tool_pass({"job_id": "j2", "tools": self.TOOLS}, {"text": "<tool_call>", "stop": False})
        self.assertIn("j2", eng.split_tools)
        eng.cancel_job("j2")
        self.assertNotIn("j2", eng.split_tools)


class SplitReplyThinkTests(unittest.TestCase):
    """Stage 1 of a split never renders the prompt, so it reads from the prompt's ids whether the reply starts inside
    a think block. It used to decide once at load (Inkling only), so a Qwen split with enable_thinking put the whole
    trace in content."""

    def engine(self, prompt: str, inkling_opens: bool = False):
        import mlx_engine

        eng = mlx_engine.MlxEngine()
        eng.tokenizer = type("Tok", (), {"decode": staticmethod(lambda ids: prompt)})()
        eng._reply_opens_thinking = inkling_opens
        eng._inkling = inkling_opens
        slot = mlx_engine.SplitState()
        slot.prompt_tokens = list(range(10))
        return eng, slot

    def test_open_think_in_the_prompt_starts_the_reply_in_reasoning(self) -> None:
        eng, slot = self.engine("<|im_start|>assistant\n<think>\n")
        split = eng._split_reply_split(slot)
        self.assertTrue(split.in_think)
        pieces = split.feed("Add them up.</think>\n\n391")
        self.assertEqual("".join(p for k, p in pieces if k == "reasoning").strip(), "Add them up.")
        self.assertEqual("".join(p for k, p in pieces if k == "content").strip(), "391")

    def test_thinking_off_leaves_the_reply_as_content(self) -> None:
        eng, slot = self.engine("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        self.assertFalse(eng._split_reply_split(slot).in_think)

    def test_load_time_answer_still_applies_without_an_open_tag(self) -> None:
        eng, slot = self.engine("<|im_start|>assistant\n", inkling_opens=True)
        split = eng._split_reply_split(slot)
        self.assertTrue(split.in_think)
        self.assertEqual(split.mode, "inkling")


class SplitPrefillRenderTests(unittest.TestCase):
    """Stage 0 of an MLX split renders the prompt: it must use the request's reasoning options, or enable_thinking
    is dropped and the model answers without thinking."""

    def test_prefill_export_renders_with_the_requests_thinking_options(self) -> None:
        import mlx_engine

        eng = mlx_engine.MlxEngine()
        seen = {}

        class Stop(Exception):
            pass

        def fake_tokenize(messages, **kwargs):
            seen.update(kwargs)
            raise Stop

        eng.tokenize_messages = fake_tokenize
        with self.assertRaises(Stop):
            eng.prefill_export([{"role": "user", "content": "hi"}], 64, 1, "j1",
                               enable_thinking=True, chat_template_kwargs={"reasoning_effort": "low"})
        self.assertTrue(seen["enable_thinking"])
        self.assertEqual(seen["chat_template_kwargs"], {"reasoning_effort": "low"})
