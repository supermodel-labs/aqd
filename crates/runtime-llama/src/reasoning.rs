//! Chat template rendering, tool calling, and OAI response parsing.

use anyhow::{Error, Result};
use aqd_proto::{
    think_prefill::{sanitize_parsed_message_with_prompt, ThinkConsume, ThinkPrefillFilter},
    ChatMessage, OutputChunk, ParsedAssistantMessage, ReasoningOptions, StreamDelta,
    ToolCallParams,
};
use llama_cpp_2::model::{AddBos, ChatTemplateResult, LlamaChatTemplate, LlamaModel};
use llama_cpp_2::openai::{ChatParseStateOaicompat, OpenAIChatTemplateParams};
use llama_cpp_2::token::LlamaToken;
use serde_json::Value;

pub fn render_chat_prompt(
    model: &LlamaModel,
    messages: &[ChatMessage],
    options: &ReasoningOptions,
    tools: &ToolCallParams,
) -> Result<(Vec<LlamaToken>, ChatTemplateResult, ReasoningOptions)> {
    let template = model
        .chat_template(None)
        .unwrap_or_else(|_| LlamaChatTemplate::new("chatml").expect("chatml template"));

    let messages_json =
        serde_json::to_string(messages).map_err(|e| anyhow::anyhow!("serialize messages: {e}"))?;

    // Probe unless thinking is already on. When thinking is off, Qwen-style templates
    // still prefill `<think></think>` — we need to know that so the response parser
    // can consume those tags instead of leaking them into content.
    let model_supports_thinking = if options.enable_thinking {
        true
    } else if !tools.is_active() {
        model_supports_thinking(model, &template, &messages_json, options)?
    } else {
        false
    };
    let template_src = template.to_str().unwrap_or("");
    let mut options = options
        .clone()
        .with_model_default(model_supports_thinking, template_src);
    if tools.is_active() && !options.enable_thinking {
        options.chat_template_kwargs_json =
            remove_thinking_kwargs(options.chat_template_kwargs_json.take());
    }
    // Tool setup clears reasoning kwargs. Inkling still needs effort `none`, or the
    // template falls back to 0.9 and the answer stays inside the thinking block.
    options.pin_inkling_effort_when_thinking_off(template_src);
    // Inkling always closes the turn with thinking tags, then the answer. Parse even
    // when the caller turned thinking off, or the text block never reaches `content`.
    let parse_response = options.should_parse_response(
        tools.is_active(),
        model_supports_thinking || ReasoningOptions::template_emits_inkling_blocks(template_src),
    );

    let params = template_params(&messages_json, &options, tools, parse_response);
    let rendered = model
        .apply_chat_template_oaicompat(&template, &params)
        .map_err(|e| anyhow::anyhow!("apply chat template: {e}"))?;

    let tokens = model
        .str_to_token(&rendered.prompt, AddBos::Never)
        .map_err(|e| anyhow::anyhow!("tokenize prompt: {e}"))?;

    Ok((tokens, rendered, options))
}

fn remove_thinking_kwargs(kwargs_json: Option<String>) -> Option<String> {
    let json = kwargs_json?;
    let mut map: serde_json::Map<String, Value> = serde_json::from_str(&json).ok()?;
    for key in [
        "reasoning_effort",
        "enable_thinking",
        "thinking_budget",
        "enable_reasoning",
    ] {
        map.remove(key);
    }
    if map.is_empty() {
        None
    } else {
        serde_json::to_string(&map).ok()
    }
}

fn template_params<'a>(
    messages_json: &'a str,
    options: &'a ReasoningOptions,
    tools: &'a ToolCallParams,
    parse_response: bool,
) -> OpenAIChatTemplateParams<'a> {
    OpenAIChatTemplateParams {
        messages_json,
        tools_json: tools.tools_json.as_deref(),
        tool_choice: tools.tool_choice_json.as_deref(),
        json_schema: None,
        grammar: None,
        reasoning_format: options.response_reasoning_format(parse_response),
        chat_template_kwargs: options.chat_template_kwargs_json.as_deref(),
        add_generation_prompt: true,
        use_jinja: true,
        parallel_tool_calls: tools.parallel_tool_calls,
        enable_thinking: options.enable_thinking,
        add_bos: false,
        add_eos: false,
        parse_tool_calls: tools.is_active(),
    }
}

fn model_supports_thinking(
    model: &LlamaModel,
    template: &LlamaChatTemplate,
    messages_json: &str,
    options: &ReasoningOptions,
) -> Result<bool> {
    // Thinking capability depends on the template toggle, not tool definitions.
    // Some models (e.g. GLM) fail template render when tools are present but
    // thinking is off — probing with an empty tool list avoids that.
    let no_tools = ToolCallParams::default();

    let off_options = ReasoningOptions {
        enable_thinking: false,
        auto_enable_thinking: false,
        extract_reasoning: options.extract_reasoning,
        reasoning_effort: None,
        reasoning_format: None,
        chat_template_kwargs_json: options.chat_template_kwargs_json.clone(),
    };
    let on_options = ReasoningOptions {
        enable_thinking: true,
        auto_enable_thinking: false,
        extract_reasoning: options.extract_reasoning,
        reasoning_effort: options.reasoning_effort,
        reasoning_format: None,
        chat_template_kwargs_json: options.chat_template_kwargs_json.clone(),
    };
    let off = template_params(messages_json, &off_options, &no_tools, false);
    let on = template_params(messages_json, &on_options, &no_tools, true);

    let off_prompt = match model.apply_chat_template_oaicompat(template, &off) {
        Ok(rendered) => rendered.prompt,
        Err(err) => {
            tracing::debug!(%err, "thinking probe (off) failed; assuming no thinking support");
            return Ok(false);
        }
    };
    let on_prompt = match model.apply_chat_template_oaicompat(template, &on) {
        Ok(rendered) => rendered.prompt,
        Err(err) => {
            tracing::debug!(%err, "thinking probe (on) failed; assuming no thinking support");
            return Ok(false);
        }
    };

    Ok(off_prompt != on_prompt)
}

pub fn parse_assistant_response(
    rendered: &ChatTemplateResult,
    text: &str,
) -> Result<ParsedAssistantMessage> {
    let raw = rendered
        .parse_response_oaicompat(text, false)
        .map_err(|e| anyhow::anyhow!("parse assistant response: {e}"))?;
    ParsedAssistantMessage::from_llama_json(&raw)
        .ok_or_else(|| anyhow::anyhow!("parse assistant response JSON"))
}

pub fn new_parse_state(rendered: &ChatTemplateResult) -> Result<Option<ChatParseStateOaicompat>> {
    if rendered.parser.is_none() {
        return Ok(None);
    }
    rendered
        .streaming_state_oaicompat()
        .map(Some)
        .map_err(|e| anyhow::anyhow!("init response parser: {e}"))
}

pub fn apply_parse_state_update(
    state: &mut ChatParseStateOaicompat,
    piece: &str,
    is_partial: bool,
    on_delta: &mut Option<&mut dyn FnMut(StreamDelta) -> Result<()>>,
    collect: &mut Option<&mut Vec<OutputChunk>>,
    parsed: &mut ParsedAssistantMessage,
    prefill: &mut ThinkPrefillFilter,
) -> Result<()> {
    if piece.is_empty() && is_partial {
        return Ok(());
    }
    for diff_json in state.update(piece, is_partial)? {
        let Some(delta) = StreamDelta::from_llama_diff_json(&diff_json) else {
            continue;
        };
        let Some(delta) = prefill.apply_to_delta(delta) else {
            continue;
        };
        parsed.merge_stream_delta(&delta);
        if let Some(out) = collect.as_deref_mut() {
            if let Some(content) = delta.content.as_ref() {
                out.push(OutputChunk::Content(content.clone()));
            }
            if let Some(reasoning) = delta
                .reasoning_content
                .as_ref()
                .or(delta.reasoning.as_ref())
            {
                out.push(OutputChunk::Reasoning(reasoning.clone()));
            }
        }
        if let Some(cb) = on_delta.as_mut() {
            cb(delta)?;
        }
    }
    Ok(())
}

/// Stop is cooperative: callers bail with this text. It must not be treated as a
/// parse, cache, or MTP failure, or generation continues after Stop.
pub(crate) fn is_job_cancelled(err: &Error) -> bool {
    err.chain()
        .any(|cause| cause.to_string().contains("job cancelled"))
}

fn parsed_has_usable_output(parsed: &ParsedAssistantMessage) -> bool {
    parsed.content.as_ref().is_some_and(|s| !s.is_empty())
        || parsed
            .reasoning_content
            .as_ref()
            .is_some_and(|s| !s.is_empty())
        || parsed.tool_calls.as_ref().is_some_and(|v| !v.is_null())
}

/// Incremental llama.cpp OAI parser over detokenized pieces (single-node and split).
pub struct ParsedGeneration {
    parse_state: Option<ChatParseStateOaicompat>,
    rendered: ChatTemplateResult,
    parsed: ParsedAssistantMessage,
    raw_text: String,
    prefill: ThinkPrefillFilter,
    /// One warning per turn when a partial parse fails and generation continues.
    parse_warned: bool,
}

impl ParsedGeneration {
    pub fn new(rendered: ChatTemplateResult) -> Result<Self> {
        let parse_state = new_parse_state(&rendered)?;
        let prefill = ThinkPrefillFilter::with_generation_prompt(&rendered.generation_prompt);
        Ok(Self {
            parse_state,
            rendered,
            parsed: ParsedAssistantMessage::default(),
            raw_text: String::new(),
            prefill,
            parse_warned: false,
        })
    }

    pub fn from_model(
        model: &LlamaModel,
        messages: &[ChatMessage],
        options: &ReasoningOptions,
        tools: &ToolCallParams,
    ) -> Result<(Vec<LlamaToken>, Self, ReasoningOptions)> {
        let (tokens, rendered, options) = render_chat_prompt(model, messages, options, tools)?;
        Ok((tokens, Self::new(rendered)?, options))
    }

    pub fn push_piece(
        &mut self,
        piece: &str,
        on_delta: &mut Option<&mut dyn FnMut(StreamDelta) -> Result<()>>,
        collect: &mut Option<&mut Vec<OutputChunk>>,
    ) -> Result<()> {
        if piece.is_empty() {
            return Ok(());
        }
        self.raw_text.push_str(piece);
        if let Some(state) = self.parse_state.as_mut() {
            match apply_parse_state_update(
                state,
                piece,
                true,
                on_delta,
                collect,
                &mut self.parsed,
                &mut self.prefill,
            ) {
                Ok(()) => Ok(()),
                Err(err) if is_job_cancelled(&err) => Err(err),
                // A partial peg/diff failure must not abort the sampler. The
                // buffer is re-parsed on the next token, and finish() salvages
                // whatever prefix is still valid.
                Err(err) => {
                    if !self.parse_warned {
                        tracing::warn!(
                            %err,
                            "partial chat parse failed; keeping streamed output and continuing"
                        );
                        self.parse_warned = true;
                    }
                    Ok(())
                }
            }
        } else {
            emit_think_consume(self.prefill.push(piece), on_delta, collect)
        }
    }

    pub fn finish(
        &mut self,
        on_delta: &mut Option<&mut dyn FnMut(StreamDelta) -> Result<()>>,
        collect: &mut Option<&mut Vec<OutputChunk>>,
    ) -> Result<ParsedAssistantMessage> {
        if let Some(state) = self.parse_state.as_mut() {
            if let Err(err) = apply_parse_state_update(
                state,
                "",
                false,
                on_delta,
                collect,
                &mut self.parsed,
                &mut self.prefill,
            ) {
                if is_job_cancelled(&err) {
                    return Err(err);
                }
                if parsed_has_usable_output(&self.parsed) {
                    tracing::warn!(
                        %err,
                        "final chat parse failed; keeping streamed partial parse"
                    );
                } else {
                    tracing::warn!(
                        %err,
                        "final chat parse failed with empty partial; attempting one-shot salvage"
                    );
                }
            }
        }
        if let Some(delta) = self.prefill.flush_to_delta() {
            self.parsed.merge_stream_delta(&delta);
            if let Some(out) = collect.as_deref_mut() {
                if let Some(reasoning) = delta
                    .reasoning_content
                    .as_ref()
                    .or(delta.reasoning.as_ref())
                {
                    out.push(OutputChunk::Reasoning(reasoning.clone()));
                }
                if let Some(content) = delta.content.as_ref() {
                    out.push(OutputChunk::Content(content.clone()));
                }
            }
            if let Some(cb) = on_delta.as_mut() {
                cb(delta)?;
            }
        }
        if !self.raw_text.is_empty() {
            match parse_assistant_response(&self.rendered, &self.raw_text) {
                Ok(final_parsed) => {
                    // Prefer a successful one-shot parse, but don't drop streamed tool_calls if
                    // the one-shot salvage returned content-only after a trailing junk tool call.
                    if final_parsed.tool_calls.is_some() || self.parsed.tool_calls.is_none() {
                        self.parsed = final_parsed;
                    } else if let Some(content) = final_parsed.content {
                        if self.parsed.content.is_none() {
                            self.parsed.content = Some(content);
                        }
                    }
                }
                Err(_) if !parsed_has_usable_output(&self.parsed) => {
                    self.parsed.content = Some(self.raw_text.clone());
                }
                Err(_) => {}
            }
        }
        if self.parsed.tool_calls.is_some() {
            self.parsed.finish_reason = "tool_calls".into();
        } else if self.parsed.finish_reason.is_empty() {
            self.parsed.finish_reason = "stop".into();
        }
        sanitize_parsed_message_with_prompt(&mut self.parsed, &self.rendered.generation_prompt);
        Ok(self.parsed.clone())
    }
}

fn emit_think_consume(
    consumed: ThinkConsume,
    on_delta: &mut Option<&mut dyn FnMut(StreamDelta) -> Result<()>>,
    collect: &mut Option<&mut Vec<OutputChunk>>,
) -> Result<()> {
    let mut chunks = Vec::new();
    if let Some(reasoning) = consumed.reasoning {
        chunks.push(OutputChunk::Reasoning(reasoning));
    }
    if let Some(content) = consumed.content {
        chunks.push(OutputChunk::Content(content));
    }
    if chunks.is_empty() {
        return Ok(());
    }
    emit_output_chunks(&chunks, on_delta, collect.as_deref_mut())?;
    Ok(())
}

pub fn emit_output_chunks(
    chunks: &[OutputChunk],
    on_delta: &mut Option<&mut dyn FnMut(StreamDelta) -> Result<()>>,
    mut collect: Option<&mut Vec<OutputChunk>>,
) -> Result<u32> {
    let mut emitted = 0u32;
    for chunk in chunks {
        if let Some(cb) = on_delta.as_mut() {
            cb(StreamDelta::from_output_chunk(chunk))?;
        }
        if let Some(out) = collect.as_deref_mut() {
            out.push(chunk.clone());
        }
        emitted += 1;
    }
    Ok(emitted)
}

#[cfg(test)]
mod tests {
    use super::{is_job_cancelled, parsed_has_usable_output};
    use aqd_proto::ParsedAssistantMessage;
    use serde_json::json;

    #[test]
    fn cancel_is_not_a_parse_failure() {
        let err = anyhow::anyhow!("job cancelled");
        assert!(is_job_cancelled(&err));
        let wrapped = anyhow::anyhow!("partial chat parse: {err}");
        assert!(is_job_cancelled(&wrapped));
        assert!(!is_job_cancelled(&anyhow::anyhow!("unexpected peg")));
    }

    #[test]
    fn usable_output_detects_content_tools_reasoning() {
        assert!(!parsed_has_usable_output(&ParsedAssistantMessage::default()));
        assert!(parsed_has_usable_output(&ParsedAssistantMessage {
            content: Some("hi".into()),
            ..Default::default()
        }));
        assert!(parsed_has_usable_output(&ParsedAssistantMessage {
            reasoning_content: Some("think".into()),
            ..Default::default()
        }));
        assert!(parsed_has_usable_output(&ParsedAssistantMessage {
            tool_calls: Some(json!([{ "id": "1", "type": "function" }])),
            ..Default::default()
        }));
        assert!(!parsed_has_usable_output(&ParsedAssistantMessage {
            content: Some(String::new()),
            tool_calls: Some(json!(null)),
            ..Default::default()
        }));
    }
}
