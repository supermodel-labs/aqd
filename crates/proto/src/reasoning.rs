//! OpenAI-compatible reasoning / thinking request options.

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::{InferenceRequest, ParsedAssistantMessage, WorkerTask};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct ReasoningConfig {
    pub enabled: Option<bool>,
    pub effort: Option<ReasoningEffort>,
    pub max_tokens: Option<u32>,
    pub exclude: Option<bool>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
        }
    }
}

/// Resolved options passed to llama.cpp chat template + response parser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReasoningOptions {
    pub enable_thinking: bool,
    /// When true, omitted `enable_thinking` follows the chat template default.
    pub auto_enable_thinking: bool,
    /// Split think markup into `reasoning_content`. Default on.
    pub extract_reasoning: bool,
    /// Resolved effort for chat template kwargs (`medium` when unspecified, like OpenAI).
    pub reasoning_effort: Option<ReasoningEffort>,
    /// `none` keeps thinking tags in the raw assistant text (OpenAI-style `content` only).
    pub reasoning_format: Option<String>,
    /// Serialized JSON object for chat template kwargs.
    pub chat_template_kwargs_json: Option<String>,
}

impl Default for ReasoningOptions {
    fn default() -> Self {
        Self {
            enable_thinking: false,
            auto_enable_thinking: false,
            extract_reasoning: true,
            reasoning_effort: None,
            reasoning_format: Some("auto".to_string()),
            chat_template_kwargs_json: None,
        }
    }
}

const THINKING_BOOLEAN_ALIASES: &[&str] = &[
    "enable_thinking",
    "enableThinking",
    "enable_reasoning",
    "use_reasoning",
    "reasoning_enabled",
    "use_thinking",
    "thinking_enabled",
    "enable_think",
    "think_enabled",
];

impl ReasoningOptions {
    pub fn from_request(req: &InferenceRequest) -> Self {
        Self::resolve(
            req.reasoning.as_ref(),
            req.reasoning_effort,
            req.enable_thinking,
            req.extract_reasoning,
            req.thinking_budget,
            req.chat_template_kwargs.as_ref(),
        )
    }

    pub fn from_task(task: &WorkerTask) -> Self {
        Self::resolve(
            task.reasoning.as_ref(),
            task.reasoning_effort,
            task.enable_thinking,
            task.extract_reasoning,
            task.thinking_budget,
            task.chat_template_kwargs.as_ref(),
        )
    }

    /// `extract_reasoning` and `reasoning.exclude` conflict when they disagree.
    /// `exclude: true` means extract off; `exclude: false` means extract on.
    pub fn extract_fields_conflict(req: &InferenceRequest) -> bool {
        match (
            req.extract_reasoning,
            req.reasoning.as_ref().and_then(|r| r.exclude),
        ) {
            (Some(extract), Some(exclude)) => extract == exclude,
            _ => false,
        }
    }

    /// Parse assistant output when tools are active, thinking is on, or the template
    /// can emit thinking tags (including the empty `<think></think>` prefill).
    pub fn should_parse_response(&self, tools_active: bool, model_supports_thinking: bool) -> bool {
        tools_active || self.enable_thinking || model_supports_thinking
    }

    /// llama.cpp response parser format; `none` keeps thinking tags in raw `content`.
    pub fn response_reasoning_format(&self, parse_response: bool) -> Option<&str> {
        if parse_response && self.extract_reasoning {
            // `auto` extracts `<think>` blocks into `reasoning_content`. This must stay
            // on when thinking is *disabled*: Qwen-style templates prefill an empty
            // `<think></think>` pair that llama.cpp prepends to the parse input.
            Some("auto")
        } else {
            Some("none")
        }
    }

    /// Apply the template's native thinking default when the caller omitted the flag.
    ///
    /// Capability (`on` vs `off` prompts differ) is not enough: Gemma supports thinking
    /// but defaults off; Qwen/GLM support it and default on.
    pub fn with_model_default(mut self, model_supports_thinking: bool, template_src: &str) -> Self {
        if self.auto_enable_thinking {
            self.enable_thinking =
                model_supports_thinking && Self::infer_template_thinking_default(template_src);
            self.auto_enable_thinking = false;
        }
        if !self.enable_thinking && !Self::template_emits_inkling_blocks(template_src) {
            self.chat_template_kwargs_json =
                remove_reasoning_effort_from_kwargs(self.chat_template_kwargs_json.take());
        }
        self.pin_inkling_effort_when_thinking_off(template_src);
        self
    }

    /// Inkling's template defaults to effort 0.9 when `reasoning_effort` is absent.
    /// Tool-call setup strips that kwarg, so pin it again after those kwargs are cleared.
    pub fn pin_inkling_effort_when_thinking_off(&mut self, template_src: &str) {
        if self.enable_thinking || !Self::template_emits_inkling_blocks(template_src) {
            return;
        }
        self.chat_template_kwargs_json =
            upsert_reasoning_effort(self.chat_template_kwargs_json.take(), "none");
    }

    /// Inkling 2 assistant turns are `<|content_thinking|>` then `<|content_text|>`.
    /// The model emits both even when effort is 0, so the response parser has to run.
    pub fn template_emits_inkling_blocks(src: &str) -> bool {
        src.contains("<|content_thinking|>") && src.contains("<|content_text|>")
    }

    /// Infer `enable_thinking` when the request omits it, from Jinja source.
    pub fn infer_template_thinking_default(src: &str) -> bool {
        if !src.contains("enable_thinking") && !src.contains("enable_reasoning") {
            return false;
        }

        if jinja_default_bool(src, "enable_thinking", false)
            || jinja_default_bool(src, "enable_reasoning", false)
        {
            return false;
        }
        if jinja_default_bool(src, "enable_thinking", true)
            || jinja_default_bool(src, "enable_reasoning", true)
        {
            return true;
        }

        // Qwen / Ornith / GLM: `{% if enable_thinking is defined and enable_thinking is false %}`
        if src.contains("enable_thinking is false")
            || src.contains("enable_thinking is not true")
            || src.contains("enable_reasoning is false")
        {
            return true;
        }

        // Gemma 4: thought channels; thinking only when explicitly true.
        if src.contains("<|channel>thought") {
            return false;
        }

        // `{% if enable_thinking is defined and enable_thinking %}` → off unless set.
        if src.contains("enable_thinking is defined and enable_thinking")
            || src.contains("enable_reasoning is defined and enable_reasoning")
        {
            return false;
        }

        true
    }

    fn resolve(
        reasoning: Option<&ReasoningConfig>,
        reasoning_effort: Option<ReasoningEffort>,
        enable_thinking: Option<bool>,
        extract_reasoning: Option<bool>,
        thinking_budget: Option<u32>,
        chat_template_kwargs: Option<&Map<String, Value>>,
    ) -> Self {
        let mut enable: Option<bool> = enable_thinking;

        if let Some(reasoning) = reasoning {
            if reasoning.enabled == Some(false)
                || matches!(reasoning.effort, Some(ReasoningEffort::None))
                || reasoning.max_tokens == Some(0)
            {
                enable = Some(false);
            } else if reasoning.enabled == Some(true)
                || reasoning.effort.is_some()
                || reasoning.max_tokens.is_some()
            {
                enable = Some(true);
            }
        }

        if let Some(effort) = reasoning_effort {
            enable = Some(!matches!(effort, ReasoningEffort::None));
        }

        if thinking_budget == Some(0) {
            enable = Some(false);
        }

        if let Some(enabled) = enable_thinking {
            enable = Some(enabled);
        }

        if let Some(kwargs) = chat_template_kwargs {
            for field in THINKING_BOOLEAN_ALIASES {
                if let Some(value) = kwargs.get(*field).and_then(Value::as_bool) {
                    enable = Some(value);
                }
            }
        }

        let auto_enable_thinking = enable.is_none();
        let enable_thinking = enable.unwrap_or(false);
        let extract_reasoning = match extract_reasoning {
            Some(value) => value,
            None => reasoning.and_then(|r| r.exclude) != Some(true),
        };
        let reasoning_format = Some(if extract_reasoning {
            "auto".to_string()
        } else {
            "none".to_string()
        });

        let explicit_effort = reasoning_effort.or_else(|| reasoning.and_then(|r| r.effort));
        let resolved_effort = match (explicit_effort, enable) {
            (Some(ReasoningEffort::None), _) => Some(ReasoningEffort::None),
            (_, Some(false)) => None,
            (Some(effort), _) => Some(effort),
            (None, Some(true)) => Some(ReasoningEffort::Medium),
            (None, None) => None,
        };

        let chat_template_kwargs_json = build_chat_template_kwargs_json(
            resolved_effort,
            enable,
            thinking_budget,
            chat_template_kwargs,
        );

        Self {
            enable_thinking,
            auto_enable_thinking,
            extract_reasoning,
            reasoning_effort: resolved_effort,
            reasoning_format,
            chat_template_kwargs_json,
        }
    }
}

fn jinja_default_bool(src: &str, var: &str, value: bool) -> bool {
    let lit = if value { "true" } else { "false" };
    let cap = if value { "True" } else { "False" };
    [
        format!("{var} | default({lit})"),
        format!("{var}|default({lit})"),
        format!("{var} | default({cap})"),
        format!("{var}|default({cap})"),
    ]
    .iter()
    .any(|needle| src.contains(needle.as_str()))
}

fn upsert_reasoning_effort(kwargs_json: Option<String>, effort: &str) -> Option<String> {
    let mut map: Map<String, Value> = kwargs_json
        .as_deref()
        .and_then(|json| serde_json::from_str(json).ok())
        .unwrap_or_default();
    map.insert(
        "reasoning_effort".to_string(),
        Value::String(effort.to_string()),
    );
    serde_json::to_string(&map).ok()
}

fn remove_reasoning_effort_from_kwargs(kwargs_json: Option<String>) -> Option<String> {
    let json = kwargs_json?;
    let mut map: Map<String, Value> = serde_json::from_str(&json).ok()?;
    map.remove("reasoning_effort");
    if map.is_empty() {
        None
    } else {
        serde_json::to_string(&map).ok()
    }
}

fn build_chat_template_kwargs_json(
    reasoning_effort: Option<ReasoningEffort>,
    enable_thinking: Option<bool>,
    thinking_budget: Option<u32>,
    user_kwargs: Option<&Map<String, Value>>,
) -> Option<String> {
    let mut map = user_kwargs.cloned().unwrap_or_default();

    if let Some(effort) = reasoning_effort {
        map.insert(
            "reasoning_effort".to_string(),
            Value::String(effort.as_str().to_string()),
        );
    }

    if let Some(enabled) = enable_thinking {
        map.insert("enable_thinking".to_string(), json!(enabled));
    }

    if let Some(budget) = thinking_budget {
        map.insert("thinking_budget".to_string(), json!(budget));
    }

    if map.is_empty() {
        None
    } else {
        serde_json::to_string(&map).ok()
    }
}

/// Ordered assistant output chunks for streaming replay and final assembly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutputChunk {
    Content(String),
    Reasoning(String),
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct JobCompletion {
    pub content: Vec<String>,
    pub reasoning: Vec<String>,
    pub parsed: Option<ParsedAssistantMessage>,
    /// Sampler token IDs for this completion, when the worker reported them.
    pub tokens_sampled: Option<u32>,
    /// Prompt token IDs from the model's tokenizer, when the worker reported them.
    pub prompt_tokens: Option<u32>,
}

impl JobCompletion {
    pub fn push_chunk(&mut self, chunk: &OutputChunk) {
        match chunk {
            OutputChunk::Content(s) => self.content.push(s.clone()),
            OutputChunk::Reasoning(s) => self.reasoning.push(s.clone()),
        }
    }

    pub fn content_text(&self) -> String {
        self.content.join("")
    }

    pub fn reasoning_text(&self) -> String {
        if let Some(parsed) = &self.parsed {
            if let Some(reasoning) = parsed.reasoning_content.as_ref().filter(|s| !s.is_empty()) {
                return reasoning.clone();
            }
        }
        self.reasoning.join("")
    }

    pub fn finish_reason(&self) -> &str {
        self.parsed
            .as_ref()
            .map(|p| {
                if p.finish_reason.is_empty() {
                    "stop"
                } else {
                    p.finish_reason.as_str()
                }
            })
            .unwrap_or("stop")
    }

    pub fn openai_message(&self) -> Value {
        if let Some(parsed) = &self.parsed {
            let mut message = json!({
                "role": "assistant",
            });
            if let Some(obj) = message.as_object_mut() {
                if let Some(content) = parsed.content.as_ref().filter(|s| !s.is_empty()) {
                    obj.insert("content".into(), json!(content));
                } else if parsed.tool_calls.is_some() {
                    obj.insert("content".into(), Value::Null);
                } else {
                    obj.insert("content".into(), json!(self.content_text()));
                }
                if let Some(reasoning) = parsed.reasoning_content.as_ref().filter(|s| !s.is_empty())
                {
                    obj.insert("reasoning_content".into(), json!(reasoning));
                }
                if let Some(tool_calls) = parsed.tool_calls.clone() {
                    obj.insert("tool_calls".into(), tool_calls);
                }
            }
            return message;
        }

        let content = self.content_text();
        let reasoning = self.reasoning_text();
        if reasoning.is_empty() {
            json!({
                "role": "assistant",
                "content": content,
            })
        } else {
            json!({
                "role": "assistant",
                "content": content,
                "reasoning_content": reasoning,
            })
        }
    }

    /// Decode tokens from this model's sampler when reported; otherwise streamed pieces.
    pub fn completion_tokens(&self) -> u32 {
        if let Some(n) = self.tokens_sampled.filter(|n| *n > 0) {
            return n;
        }
        let pieces = u32::try_from(self.content.len().saturating_add(self.reasoning.len()))
            .unwrap_or(u32::MAX);
        if pieces > 0 {
            return pieces;
        }
        let mut chars = 0usize;
        if let Some(parsed) = &self.parsed {
            if let Some(content) = parsed.content.as_ref() {
                chars = chars.saturating_add(content.len());
            }
            if let Some(reasoning) = parsed.reasoning_content.as_ref().filter(|s| !s.is_empty()) {
                chars = chars.saturating_add(reasoning.len());
            }
            if let Some(tool_calls) = parsed.tool_calls.as_ref() {
                chars = chars.saturating_add(tool_calls.to_string().len());
            }
        }
        if chars == 0 {
            0
        } else {
            (chars / 4).max(1) as u32
        }
    }
}

/// Gateway/client streaming delta.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct StreamDelta {
    pub content: Option<String>,
    pub reasoning: Option<String>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Option<Value>,
}

impl StreamDelta {
    pub fn from_output_chunk(chunk: &OutputChunk) -> Self {
        match chunk {
            OutputChunk::Content(s) => Self {
                content: Some(s.clone()),
                reasoning: None,
                reasoning_content: None,
                tool_calls: None,
            },
            OutputChunk::Reasoning(s) => Self {
                content: None,
                reasoning: Some(s.clone()),
                reasoning_content: Some(s.clone()),
                tool_calls: None,
            },
        }
    }

    pub fn from_llama_diff_json(raw: &str) -> Option<Self> {
        let value: Value = serde_json::from_str(raw).ok()?;
        let obj = value.as_object()?;
        let mut delta = Self::default();
        if let Some(content) = obj.get("content").and_then(Value::as_str) {
            if !content.is_empty() {
                delta.content = Some(content.to_string());
            }
        }
        if let Some(reasoning) = obj
            .get("reasoning_content")
            .or_else(|| obj.get("reasoning"))
            .and_then(Value::as_str)
        {
            if !reasoning.is_empty() {
                delta.reasoning = Some(reasoning.to_string());
                delta.reasoning_content = Some(reasoning.to_string());
            }
        }
        if let Some(tool_calls) = obj
            .get("tool_calls")
            .cloned()
            .or_else(|| obj.get("tool_call").cloned().map(|call| json!([call])))
        {
            delta.tool_calls = Some(tool_calls);
        }
        if delta.content.is_some() || delta.reasoning.is_some() || delta.tool_calls.is_some() {
            Some(delta)
        } else {
            None
        }
    }

    pub fn is_empty(&self) -> bool {
        self.content.is_none()
            && self.reasoning.is_none()
            && self.reasoning_content.is_none()
            && self.tool_calls.is_none()
    }
}

/// Consumes leading think wrappers from streamed `content`.
/// Inner text becomes reasoning; tags are dropped. Incomplete tags are held
/// so they are not flashed.
#[derive(Debug, Default)]
pub struct ThinkPrefillFilter {
    buf: String,
    live: bool,
    in_think: bool,
    inner_emitted: usize,
    close: Option<&'static str>,
    gen_prompt: String,
    gen_pending: bool,
    consumed_any: bool,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ThinkConsume {
    pub content: Option<String>,
    pub reasoning: Option<String>,
}

impl ThinkConsume {
    fn is_empty(&self) -> bool {
        self.content.is_none() && self.reasoning.is_none()
    }

    fn merge(&mut self, other: Self) {
        if let Some(r) = other.reasoning {
            self.reasoning = Some(match self.reasoning.take() {
                Some(existing) => existing + &r,
                None => r,
            });
        }
        if let Some(c) = other.content {
            self.content = Some(match self.content.take() {
                Some(existing) => existing + &c,
                None => c,
            });
        }
    }
}

impl ThinkPrefillFilter {
    pub fn with_generation_prompt(prompt: &str) -> Self {
        let keep = is_think_generation_prompt(prompt);
        Self {
            gen_prompt: if keep {
                prompt.to_string()
            } else {
                String::new()
            },
            gen_pending: keep,
            close: if keep { prompt_close_tag(prompt) } else { None },
            ..Self::default()
        }
    }

    pub fn push(&mut self, piece: &str) -> ThinkConsume {
        if piece.is_empty() {
            return ThinkConsume::default();
        }
        if self.live {
            return ThinkConsume {
                content: Some(piece.to_string()),
                reasoning: None,
            };
        }
        self.buf.push_str(piece);
        self.drain(true)
    }

    pub fn push_content(&mut self, piece: &str) -> Option<String> {
        self.push(piece).content
    }

    pub fn flush(&mut self) -> ThinkConsume {
        self.drain(false)
    }

    pub fn apply_to_delta(&mut self, mut delta: StreamDelta) -> Option<StreamDelta> {
        let parser_has_reasoning = delta
            .reasoning
            .as_deref()
            .or(delta.reasoning_content.as_deref())
            .is_some_and(|s| !reasoning_is_blank(s));
        if let Some(content) = delta.content.take() {
            let consumed = self.push(&content);
            delta.content = consumed.content;
            if !parser_has_reasoning {
                if let Some(r) = consumed.reasoning {
                    delta.reasoning = Some(r.clone());
                    delta.reasoning_content = Some(r);
                }
            }
        }
        drop_blank_reasoning(&mut delta);
        if delta.is_empty() {
            None
        } else {
            Some(delta)
        }
    }

    pub fn flush_to_delta(&mut self) -> Option<StreamDelta> {
        let consumed = self.flush();
        if consumed.is_empty() {
            return None;
        }
        Some(StreamDelta {
            content: consumed.content,
            reasoning: consumed.reasoning.clone(),
            reasoning_content: consumed.reasoning,
            tool_calls: None,
        })
    }

    fn drain(&mut self, hold: bool) -> ThinkConsume {
        let mut reasoning = String::new();
        let mut content = String::new();

        loop {
            if self.live {
                content.push_str(&self.buf);
                self.buf.clear();
                break;
            }

            match self.try_strip_gen(hold) {
                Drain::Hold => break,
                Drain::Continue => {}
            }

            if self.in_think {
                match self.drain_think_inner(&mut reasoning, hold) {
                    Drain::Hold => break,
                    Drain::Continue => continue,
                }
            }

            if self.buf.is_empty() {
                break;
            }

            let ws = skip_ws(&self.buf, 0);
            if ws == self.buf.len() {
                if self.consumed_any || !hold {
                    self.buf.clear();
                }
                break;
            }

            match match_think_at(&self.buf, ws) {
                ThinkMatch::Open { drain_to, close } => {
                    self.buf.drain(..drain_to);
                    self.in_think = true;
                    self.close = Some(close);
                    self.inner_emitted = 0;
                    self.consumed_any = true;
                }
                ThinkMatch::Close { drain_to } => {
                    self.buf.drain(..drain_to);
                    self.consumed_any = true;
                }
                ThinkMatch::Incomplete if hold => break,
                ThinkMatch::Incomplete | ThinkMatch::None => {
                    let start = if self.consumed_any { ws } else { 0 };
                    self.buf.drain(..start);
                    self.live = true;
                    content.push_str(&self.buf);
                    self.buf.clear();
                }
            }
        }

        ThinkConsume {
            content: nonempty_text(content),
            reasoning: nonblank_text(reasoning),
        }
    }

    fn try_strip_gen(&mut self, hold: bool) -> Drain {
        if !self.gen_pending || self.gen_prompt.is_empty() {
            return Drain::Continue;
        }
        if self.buf.starts_with(&self.gen_prompt) {
            self.buf.drain(..self.gen_prompt.len());
            self.gen_pending = false;
            self.consumed_any = true;
            if let Some(close) = prompt_close_tag(&self.gen_prompt) {
                self.in_think = true;
                self.close = Some(close);
                self.inner_emitted = 0;
            }
            Drain::Continue
        } else if hold && !self.buf.is_empty() && self.gen_prompt.starts_with(&self.buf) {
            Drain::Hold
        } else {
            self.gen_pending = false;
            Drain::Continue
        }
    }

    fn drain_think_inner(&mut self, reasoning: &mut String, hold: bool) -> Drain {
        let close = self.close.unwrap_or(QWEN_CLOSE);
        if self.inner_emitted == 0 {
            let close_at = self.buf.find(close).unwrap_or(self.buf.len());
            self.inner_emitted = skip_ws(&self.buf, 0).min(close_at);
        }
        if let Some(rel) = self.buf.find(close) {
            if rel > self.inner_emitted {
                reasoning.push_str(&self.buf[self.inner_emitted..rel]);
            }
            self.buf.drain(..rel + close.len());
            self.in_think = false;
            self.close = None;
            self.inner_emitted = 0;
            Drain::Continue
        } else if hold {
            let hold_len = hold_suffix_len(&self.buf, close);
            let emit_upto = self.buf.len() - hold_len;
            if emit_upto > self.inner_emitted {
                reasoning.push_str(&self.buf[self.inner_emitted..emit_upto]);
                self.inner_emitted = emit_upto;
            }
            Drain::Hold
        } else {
            if self.buf.len() > self.inner_emitted {
                reasoning.push_str(&self.buf[self.inner_emitted..]);
            }
            self.buf.clear();
            self.in_think = false;
            self.close = None;
            self.inner_emitted = 0;
            Drain::Continue
        }
    }
}

enum Drain {
    Continue,
    Hold,
}

const QWEN_OPEN: &str = "<think>";
const QWEN_CLOSE: &str = "</think>";
const GEMMA_OPEN: &str = "<|channel>thought";
const GEMMA_CLOSE: &str = "<channel|>";

enum ThinkMatch {
    Open {
        drain_to: usize,
        close: &'static str,
    },
    Close {
        drain_to: usize,
    },
    Incomplete,
    None,
}

fn match_think_at(s: &str, i: usize) -> ThinkMatch {
    let tail = &s[i..];
    if tail.starts_with(QWEN_OPEN) {
        return ThinkMatch::Open {
            drain_to: i + QWEN_OPEN.len(),
            close: QWEN_CLOSE,
        };
    }
    if tail.starts_with(GEMMA_OPEN) {
        return ThinkMatch::Open {
            drain_to: i + GEMMA_OPEN.len(),
            close: GEMMA_CLOSE,
        };
    }
    if tail.starts_with(QWEN_CLOSE) {
        return ThinkMatch::Close {
            drain_to: i + QWEN_CLOSE.len(),
        };
    }
    if is_strict_prefix(tail, QWEN_OPEN)
        || is_strict_prefix(tail, GEMMA_OPEN)
        || is_strict_prefix(tail, QWEN_CLOSE)
        || is_strict_prefix(tail, GEMMA_CLOSE)
    {
        return ThinkMatch::Incomplete;
    }
    ThinkMatch::None
}

fn hold_suffix_len(buf: &str, close: &str) -> usize {
    let max = close.len().saturating_sub(1).min(buf.len());
    for len in (1..=max).rev() {
        let suffix = &buf[buf.len() - len..];
        if close.starts_with(suffix) {
            return len;
        }
    }
    0
}

fn drop_blank_reasoning(delta: &mut StreamDelta) {
    let blank = delta
        .reasoning
        .as_deref()
        .or(delta.reasoning_content.as_deref())
        .is_some_and(reasoning_is_blank);
    if blank {
        delta.reasoning = None;
        delta.reasoning_content = None;
    }
}

fn nonempty_text(s: String) -> Option<String> {
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

fn nonblank_text(s: String) -> Option<String> {
    if s.is_empty() || reasoning_is_blank(&s) {
        None
    } else {
        Some(s)
    }
}

/// True when `prompt` is think/channel markup (open, wrap, or whitespace-only).
pub fn is_think_generation_prompt(prompt: &str) -> bool {
    if prompt.is_empty() {
        return false;
    }
    if prompt.chars().all(char::is_whitespace) {
        return true;
    }
    let t = prompt.trim_start();
    t.starts_with(QWEN_OPEN)
        || t.starts_with(QWEN_CLOSE)
        || t.starts_with(GEMMA_OPEN)
        || is_strict_prefix(t, QWEN_OPEN)
        || is_strict_prefix(t, QWEN_CLOSE)
        || is_strict_prefix(t, GEMMA_OPEN)
}

fn prompt_close_tag(prompt: &str) -> Option<&'static str> {
    let has_qwen_open = prompt.contains(QWEN_OPEN);
    let has_qwen_close = prompt.contains(QWEN_CLOSE);
    let has_gemma_open = prompt.contains(GEMMA_OPEN);
    let has_gemma_close = prompt.contains(GEMMA_CLOSE);
    if has_gemma_open && !has_gemma_close {
        Some(GEMMA_CLOSE)
    } else if has_qwen_open && !has_qwen_close {
        Some(QWEN_CLOSE)
    } else {
        None
    }
}

/// True when consuming `prompt` yields no visible content or reasoning.
pub fn is_empty_think_prefill(prompt: &str) -> bool {
    if prompt.is_empty() {
        return false;
    }
    let consumed = consume_think_prefill(prompt, "");
    consumed.content.is_none() && consumed.reasoning.is_none()
}

pub fn consume_think_prefill(text: &str, generation_prompt: &str) -> ThinkConsume {
    let mut filter = ThinkPrefillFilter::with_generation_prompt(generation_prompt);
    let mut out = filter.push(text);
    out.merge(filter.flush());
    out
}

/// Remove leading think wrappers from assistant `content` (inner text is dropped here;
/// use [`consume_think_prefill`] to keep it as reasoning).
pub fn strip_leading_empty_think(text: &str) -> String {
    strip_leading_empty_think_with_prompt(text, "")
}

pub fn strip_leading_empty_think_with_prompt(text: &str, generation_prompt: &str) -> String {
    consume_think_prefill(text, generation_prompt)
        .content
        .unwrap_or_default()
}

pub fn reasoning_is_blank(text: &str) -> bool {
    text.chars().all(char::is_whitespace)
}

pub fn sanitize_parsed_message(parsed: &mut ParsedAssistantMessage) {
    sanitize_parsed_message_with_prompt(parsed, "");
}

pub fn sanitize_parsed_message_with_prompt(
    parsed: &mut ParsedAssistantMessage,
    generation_prompt: &str,
) {
    if let Some(content) = parsed.content.take() {
        let consumed = consume_think_prefill(&content, generation_prompt);
        parsed.content = consumed.content;
        let parser_has_reasoning = parsed
            .reasoning_content
            .as_deref()
            .is_some_and(|s| !reasoning_is_blank(s));
        if !parser_has_reasoning {
            parsed.reasoning_content = consumed.reasoning;
        }
    }
    if parsed
        .reasoning_content
        .as_deref()
        .is_some_and(reasoning_is_blank)
    {
        parsed.reasoning_content = None;
    }
}

fn skip_ws(s: &str, start: usize) -> usize {
    s[start..]
        .char_indices()
        .find(|(_, ch)| !ch.is_whitespace())
        .map(|(i, _)| start + i)
        .unwrap_or(s.len())
}

fn is_strict_prefix(partial: &str, full: &str) -> bool {
    !partial.is_empty() && partial.len() < full.len() && full.starts_with(partial)
}

/// Consume think prefills from streamed content (Qwen/Gemma/Ornith).
pub mod think_prefill {
    pub use super::{
        consume_think_prefill, is_empty_think_prefill, is_think_generation_prompt,
        reasoning_is_blank, sanitize_parsed_message, sanitize_parsed_message_with_prompt,
        strip_leading_empty_think, strip_leading_empty_think_with_prompt, ThinkConsume,
        ThinkPrefillFilter,
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ChatMessage;

    fn user_msg() -> InferenceRequest {
        InferenceRequest {
            model: "test".into(),
            messages: vec![ChatMessage::user_text("hi")],
            max_tokens: Some(16),
            stream: None,
            session_id: None,
            cache_key: None,
            reasoning: None,
            reasoning_effort: None,
            enable_thinking: None,
            extract_reasoning: None,
            thinking_budget: None,
            chat_template_kwargs: None,
            temperature: None,
            top_p: None,
            top_k: None,
            min_p: None,
            repeat_penalty: None,
            frequency_penalty: None,
            presence_penalty: None,
            seed: None,
            stop: None,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
        }
    }

    #[test]
    fn unspecified_defers_to_template_default() {
        let opts = ReasoningOptions::from_request(&user_msg());
        assert!(!opts.enable_thinking);
        assert!(opts.auto_enable_thinking);
        assert!(opts.reasoning_effort.is_none());
        assert_eq!(opts.reasoning_format.as_deref(), Some("auto"));
        assert!(opts.extract_reasoning);
        assert!(opts.chat_template_kwargs_json.is_none());
    }

    #[test]
    fn qwen_template_defaults_thinking_on() {
        let src = "{%- if enable_thinking is defined and enable_thinking is false -%}{{ '</think>' }}{%- endif -%}";
        assert!(ReasoningOptions::infer_template_thinking_default(src));
        let opts = ReasoningOptions::from_request(&user_msg()).with_model_default(true, src);
        assert!(opts.enable_thinking);
        assert!(!opts.auto_enable_thinking);
        assert!(opts.reasoning_effort.is_none());
        assert!(opts.extract_reasoning);
        assert!(opts.chat_template_kwargs_json.is_none());
    }

    #[test]
    fn gemma_template_defaults_thinking_off() {
        let src = "{%- set enable_thinking = enable_thinking | default(false) -%}{%- if enable_thinking -%}<|channel>thought{%- endif -%}";
        assert!(!ReasoningOptions::infer_template_thinking_default(src));
        let opts = ReasoningOptions::from_request(&user_msg()).with_model_default(true, src);
        assert!(!opts.enable_thinking);
        assert!(!opts.auto_enable_thinking);
        assert!(opts.reasoning_effort.is_none());
        assert!(opts.extract_reasoning);
        assert!(opts.chat_template_kwargs_json.is_none());
    }

    #[test]
    fn explicit_false_overrides_qwen_template_default() {
        let mut req = user_msg();
        req.enable_thinking = Some(false);
        let src = "{%- if enable_thinking is defined and enable_thinking is false -%}";
        let opts = ReasoningOptions::from_request(&req).with_model_default(true, src);
        assert!(!opts.enable_thinking);
        assert!(!opts.auto_enable_thinking);
    }

    #[test]
    fn enable_thinking_true_opts_in() {
        let mut req = user_msg();
        req.enable_thinking = Some(true);
        let opts = ReasoningOptions::from_request(&req);
        assert!(opts.enable_thinking);
        assert!(!opts.auto_enable_thinking);
        assert_eq!(opts.reasoning_effort, Some(ReasoningEffort::Medium));
        assert!(opts
            .chat_template_kwargs_json
            .as_deref()
            .unwrap_or("")
            .contains("medium"));
    }

    #[test]
    fn model_default_keeps_thinking_off_for_non_capable_models() {
        let src = "{%- if enable_thinking is defined and enable_thinking is false -%}";
        let opts = ReasoningOptions::from_request(&user_msg()).with_model_default(false, src);
        assert!(!opts.enable_thinking);
        assert!(opts.extract_reasoning);
        assert!(opts.chat_template_kwargs_json.is_none());
    }

    #[test]
    fn reasoning_effort_high_enables_thinking() {
        let mut req = user_msg();
        req.reasoning_effort = Some(ReasoningEffort::High);
        let opts = ReasoningOptions::from_request(&req);
        assert!(opts.enable_thinking);
        assert!(!opts.auto_enable_thinking);
        assert_eq!(opts.reasoning_effort, Some(ReasoningEffort::High));
        assert_eq!(opts.reasoning_format.as_deref(), Some("auto"));
        assert!(opts
            .chat_template_kwargs_json
            .as_deref()
            .unwrap_or("")
            .contains("high"));
        assert!(opts.extract_reasoning);
    }

    #[test]
    fn reasoning_effort_none_disables_thinking() {
        let mut req = user_msg();
        req.reasoning_effort = Some(ReasoningEffort::None);
        let opts = ReasoningOptions::from_request(&req);
        assert!(!opts.enable_thinking);
        assert_eq!(opts.reasoning_effort, Some(ReasoningEffort::None));
    }

    #[test]
    fn enable_thinking_false_wins_over_effort() {
        let mut req = user_msg();
        req.reasoning_effort = Some(ReasoningEffort::High);
        req.enable_thinking = Some(false);
        let opts = ReasoningOptions::from_request(&req);
        assert!(!opts.enable_thinking);
        assert!(opts.reasoning_effort.is_none());
    }

    #[test]
    fn completion_tokens_count_streamed_pieces() {
        let mut completion = JobCompletion::default();
        assert_eq!(completion.completion_tokens(), 0);

        completion.content.push("hello world".into());
        assert_eq!(completion.completion_tokens(), 1);

        completion.reasoning.push("think".into());
        assert_eq!(completion.completion_tokens(), 2);

        completion.content.push(" more".into());
        assert_eq!(completion.completion_tokens(), 3);

        completion.tokens_sampled = Some(11);
        assert_eq!(completion.completion_tokens(), 11);
    }

    #[test]
    fn completion_tokens_counts_parsed_reasoning_and_tools() {
        let mut completion = JobCompletion::default();
        completion.parsed = Some(crate::ParsedAssistantMessage {
            content: None,
            reasoning_content: Some("Let me compute this.".into()),
            tool_calls: Some(serde_json::json!([{
                "function": { "name": "calculator", "arguments": "{\"expression\":\"17 * 23\"}" }
            }])),
            finish_reason: "tool_calls".into(),
        });
        assert!(completion.completion_tokens() > 0);
    }

    #[test]
    fn response_reasoning_format_auto_when_parsing_thinking() {
        let mut opts = ReasoningOptions::from_request(&user_msg());
        opts.enable_thinking = true;
        opts.auto_enable_thinking = false;
        assert_eq!(opts.response_reasoning_format(true), Some("auto"));
        assert_eq!(opts.response_reasoning_format(false), Some("none"));
    }

    #[test]
    fn response_reasoning_format_auto_when_thinking_disabled() {
        let mut opts = ReasoningOptions::from_request(&user_msg());
        opts.enable_thinking = false;
        opts.auto_enable_thinking = false;
        assert_eq!(opts.response_reasoning_format(true), Some("auto"));
        assert!(!opts.enable_thinking);
    }

    #[test]
    fn inkling_thinking_off_requests_effort_none() {
        let src = "<|message_model|><|content_thinking|>...<|content_text|>";
        let mut opts = ReasoningOptions::from_request(&user_msg());
        opts.enable_thinking = false;
        opts.auto_enable_thinking = false;
        opts.chat_template_kwargs_json = Some(r#"{"reasoning_effort":"high"}"#.into());
        let opts = opts.with_model_default(false, src);
        assert!(!opts.enable_thinking);
        assert!(opts.should_parse_response(
            false,
            ReasoningOptions::template_emits_inkling_blocks(src)
        ));
        let kwargs: serde_json::Value =
            serde_json::from_str(opts.chat_template_kwargs_json.as_deref().unwrap()).unwrap();
        assert_eq!(kwargs["reasoning_effort"], "none");
        assert_eq!(opts.response_reasoning_format(true), Some("auto"));
    }

    #[test]
    fn non_inkling_thinking_off_strips_effort() {
        let mut opts = ReasoningOptions::from_request(&user_msg());
        opts.enable_thinking = false;
        opts.auto_enable_thinking = false;
        opts.chat_template_kwargs_json = Some(r#"{"reasoning_effort":"high"}"#.into());
        let opts = opts.with_model_default(false, "{% if enable_thinking %}{% endif %}");
        assert!(opts.chat_template_kwargs_json.is_none());
    }

    #[test]
    fn extract_reasoning_defaults_on_and_can_be_disabled() {
        let opts = ReasoningOptions::from_request(&user_msg());
        assert!(opts.extract_reasoning);
        assert_eq!(opts.response_reasoning_format(true), Some("auto"));

        let mut req = user_msg();
        req.extract_reasoning = Some(false);
        let opts = ReasoningOptions::from_request(&req);
        assert!(!opts.extract_reasoning);
        assert_eq!(opts.reasoning_format.as_deref(), Some("none"));
        assert_eq!(opts.response_reasoning_format(true), Some("none"));
    }

    #[test]
    fn reasoning_exclude_disables_extract() {
        let mut req = user_msg();
        req.reasoning = Some(ReasoningConfig {
            exclude: Some(true),
            ..ReasoningConfig::default()
        });
        let opts = ReasoningOptions::from_request(&req);
        assert!(!opts.extract_reasoning);
        assert!(!ReasoningOptions::extract_fields_conflict(&req));
    }

    #[test]
    fn extract_reasoning_and_exclude_conflict() {
        let mut req = user_msg();
        req.extract_reasoning = Some(true);
        req.reasoning = Some(ReasoningConfig {
            exclude: Some(true),
            ..ReasoningConfig::default()
        });
        assert!(ReasoningOptions::extract_fields_conflict(&req));

        req.extract_reasoning = Some(false);
        req.reasoning = Some(ReasoningConfig {
            exclude: Some(false),
            ..ReasoningConfig::default()
        });
        assert!(ReasoningOptions::extract_fields_conflict(&req));

        req.extract_reasoning = Some(true);
        req.reasoning = Some(ReasoningConfig {
            exclude: Some(false),
            ..ReasoningConfig::default()
        });
        assert!(!ReasoningOptions::extract_fields_conflict(&req));

        req.extract_reasoning = Some(false);
        req.reasoning = Some(ReasoningConfig {
            exclude: Some(true),
            ..ReasoningConfig::default()
        });
        assert!(!ReasoningOptions::extract_fields_conflict(&req));
    }

    #[test]
    fn should_parse_empty_think_prefill_when_model_supports_thinking() {
        let mut opts = ReasoningOptions::from_request(&user_msg());
        opts.enable_thinking = false;
        opts.auto_enable_thinking = false;
        assert!(opts.should_parse_response(false, true));
        assert!(!opts.should_parse_response(false, false));
        assert!(opts.should_parse_response(true, false));
    }

    #[test]
    fn strips_qwen_empty_think_prefill() {
        assert_eq!(strip_leading_empty_think("<think></think>Hello"), "Hello");
        assert_eq!(
            strip_leading_empty_think("<think>\n</think>\n\nHello"),
            "Hello"
        );
        assert_eq!(strip_leading_empty_think("</think>Hello"), "Hello");
        assert!(is_empty_think_prefill("<think></think>"));
        assert!(is_empty_think_prefill("<think>\n</think>"));
        assert!(is_think_generation_prompt("<think>\n"));
        assert!(is_empty_think_prefill("<think>\n"));
    }

    #[test]
    fn strips_gemma_empty_channel_prefill() {
        assert_eq!(
            strip_leading_empty_think("<|channel>thought\n<channel|>Hello"),
            "Hello"
        );
        assert!(is_empty_think_prefill("<|channel>thought\n<channel|>"));
    }

    #[test]
    fn strips_whitespace_generation_prompt() {
        assert_eq!(
            strip_leading_empty_think_with_prompt("\n\nHello", "\n\n"),
            "Hello"
        );
        assert!(is_empty_think_prefill("\n\n"));
        assert!(!is_empty_think_prefill(""));
        assert!(is_think_generation_prompt("<think>\n"));
    }

    #[test]
    fn consumes_non_empty_think_into_reasoning() {
        let qwen = consume_think_prefill("<think>plan</think>Hello", "");
        assert_eq!(qwen.content.as_deref(), Some("Hello"));
        assert_eq!(qwen.reasoning.as_deref(), Some("plan"));

        let gemma = consume_think_prefill("<|channel>thought\nplan<channel|>Hello", "");
        assert_eq!(gemma.content.as_deref(), Some("Hello"));
        assert_eq!(gemma.reasoning.as_deref(), Some("plan"));
    }

    #[test]
    fn stream_filter_holds_partial_tags_then_emits_content() {
        let mut filter = ThinkPrefillFilter::default();
        assert_eq!(filter.push_content("<th"), None);
        assert_eq!(filter.push_content("ink></think>Hi"), Some("Hi".into()));
        assert_eq!(filter.push_content(" there"), Some(" there".into()));
    }

    #[test]
    fn stream_filter_holds_partial_gemma_channel() {
        let mut filter = ThinkPrefillFilter::default();
        assert_eq!(filter.push("<|chan"), ThinkConsume::default());
        assert_eq!(
            filter.push("nel>thought\n<channel|>Hi"),
            ThinkConsume {
                content: Some("Hi".into()),
                reasoning: None,
            }
        );
    }

    #[test]
    fn stream_filter_emits_inner_think_as_reasoning() {
        let mut filter = ThinkPrefillFilter::default();
        assert_eq!(filter.push("<think>"), ThinkConsume::default());
        assert_eq!(
            filter.push("plan"),
            ThinkConsume {
                content: None,
                reasoning: Some("plan".into()),
            }
        );
        assert_eq!(
            filter.push("</think>Hi"),
            ThinkConsume {
                content: Some("Hi".into()),
                reasoning: None,
            }
        );
    }

    #[test]
    fn stream_filter_consumes_generation_prompt_whether_thinking_on_or_off() {
        let mut off = ThinkPrefillFilter::with_generation_prompt("<think></think>");
        assert_eq!(
            off.push("<think></think>Hi"),
            ThinkConsume {
                content: Some("Hi".into()),
                reasoning: None,
            }
        );

        let mut on = ThinkPrefillFilter::with_generation_prompt("<think>\n");
        assert_eq!(
            on.push("<think>\nplan</think>Hi"),
            ThinkConsume {
                content: Some("Hi".into()),
                reasoning: Some("plan".into()),
            }
        );
        assert_eq!(
            consume_think_prefill("<think></think>Hi", ""),
            ThinkConsume {
                content: Some("Hi".into()),
                reasoning: None,
            }
        );
    }

    #[test]
    fn stream_filter_drops_blank_reasoning_deltas() {
        let mut filter = ThinkPrefillFilter::default();
        let delta = StreamDelta {
            content: None,
            reasoning: Some("\n".into()),
            reasoning_content: Some("\n".into()),
            tool_calls: None,
        };
        assert!(filter.apply_to_delta(delta).is_none());

        let mut parsed = ParsedAssistantMessage {
            content: Some("<think></think>\nHello".into()),
            reasoning_content: Some("  \n".into()),
            tool_calls: None,
            finish_reason: "stop".into(),
        };
        sanitize_parsed_message(&mut parsed);
        assert_eq!(parsed.content.as_deref(), Some("Hello"));
        assert!(parsed.reasoning_content.is_none());

        let mut thought = ParsedAssistantMessage {
            content: Some("<think>plan</think>\nHello".into()),
            reasoning_content: None,
            tool_calls: None,
            finish_reason: "stop".into(),
        };
        sanitize_parsed_message(&mut thought);
        assert_eq!(thought.content.as_deref(), Some("Hello"));
        assert_eq!(thought.reasoning_content.as_deref(), Some("plan"));
    }
}
