//! Anthropic Messages API shapes for `POST /v1/messages`.
//!
//! The worker's `--local-listen` server translates these into an
//! [`InferenceRequest`](crate::InferenceRequest) and translates completions back.

use serde::Deserialize;
use serde_json::{json, Map, Value};
use uuid::Uuid;

use crate::{ChatMessage, JobCompletion, StreamDelta};

/// Which JSON shape an inference HTTP handler should write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResponseShape {
    OpenAi,
    Anthropic,
}

/// `POST /v1/messages` body. `session_id` and `cache_key` are aqd extensions.
#[derive(Debug, Deserialize)]
pub struct MessagesRequest {
    model: String,
    messages: Vec<AnthropicInputMessage>,
    max_tokens: u32,
    #[serde(default)]
    system: Option<AnthropicSystem>,
    #[serde(default)]
    stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    tools: Option<Vec<AnthropicTool>>,
    #[serde(default)]
    tool_choice: Option<AnthropicToolChoice>,
    #[serde(default)]
    thinking: Option<AnthropicThinking>,
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    cache_key: Option<String>,
}

#[derive(Debug, Deserialize)]
struct AnthropicInputMessage {
    role: String,
    content: AnthropicInputContent,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AnthropicInputContent {
    Text(String),
    Blocks(Vec<AnthropicContentBlock>),
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AnthropicSystem {
    Text(String),
    Blocks(Vec<AnthropicContentBlock>),
}

#[derive(Debug, Deserialize)]
struct AnthropicContentBlock {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    source: Option<Value>,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    input: Option<Value>,
    #[serde(default)]
    tool_use_id: Option<String>,
    #[serde(default)]
    content: Option<Value>,
    #[serde(default)]
    thinking: Option<String>,
}

#[derive(Debug, Deserialize)]
struct AnthropicTool {
    #[serde(default, rename = "type")]
    kind: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    input_schema: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct AnthropicToolChoice {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    disable_parallel_tool_use: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct AnthropicThinking {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    budget_tokens: Option<u32>,
}

impl MessagesRequest {
    /// Translate a Messages request into the internal chat-completions request.
    pub fn into_inference_request(self) -> Result<crate::InferenceRequest, String> {
        let model = self.model.trim().to_string();
        if model.is_empty() {
            return Err("model is required".into());
        }
        if self.max_tokens == 0 {
            return Err("max_tokens must be greater than 0".into());
        }
        if self.messages.is_empty() {
            return Err("messages must not be empty".into());
        }

        let (enable_thinking, thinking_budget) = match self.thinking {
            None => (None, None),
            Some(thinking) => match thinking.kind.as_str() {
                "disabled" => (Some(false), None),
                "adaptive" => (Some(true), thinking.budget_tokens.filter(|n| *n > 0)),
                "enabled" => {
                    let budget = thinking.budget_tokens.ok_or_else(|| {
                        "thinking.budget_tokens is required when thinking.type is enabled"
                            .to_string()
                    })?;
                    if budget == 0 {
                        return Err("thinking.budget_tokens must be greater than 0".into());
                    }
                    if budget >= self.max_tokens {
                        return Err("thinking.budget_tokens must be less than max_tokens".into());
                    }
                    (Some(true), Some(budget))
                }
                other => return Err(format!(
                    "unsupported thinking.type {other:?}; expected enabled, disabled, or adaptive"
                )),
            },
        };

        let mut messages = Vec::new();
        if let Some(system) = self.system {
            let text = system_text(&system)?;
            if !text.is_empty() {
                messages.push(chat_message(
                    "system",
                    Some(Value::String(text)),
                    None,
                    None,
                    None,
                ));
            }
        }
        for message in &self.messages {
            messages.extend(convert_message(message)?);
        }
        if messages.is_empty() {
            return Err("messages must include user or assistant content".into());
        }

        let (tool_choice, parallel_tool_calls) = match self.tool_choice {
            Some(choice) => {
                let mapped = map_tool_choice(&choice)?;
                (Some(mapped.choice), mapped.parallel_tool_calls)
            }
            None => (None, None),
        };
        let tools = match self.tools {
            Some(tools) => Some(Value::Array(
                tools
                    .into_iter()
                    .map(map_tool)
                    .collect::<Result<Vec<_>, _>>()?,
            )),
            None => None,
        };

        Ok(crate::InferenceRequest {
            model,
            messages,
            max_tokens: Some(self.max_tokens),
            stream: self.stream,
            session_id: self.session_id.filter(|s| !s.is_empty()),
            cache_key: self.cache_key.filter(|s| !s.is_empty()),
            reasoning: None,
            reasoning_effort: None,
            enable_thinking,
            extract_reasoning: None,
            thinking_budget,
            chat_template_kwargs: None,
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            min_p: None,
            repeat_penalty: None,
            frequency_penalty: None,
            presence_penalty: None,
            seed: None,
            stop: self.stop_sequences.filter(|s| !s.is_empty()),
            tools,
            tool_choice,
            parallel_tool_calls,
        })
    }
}

struct MappedToolChoice {
    choice: Value,
    parallel_tool_calls: Option<bool>,
}

fn map_tool_choice(choice: &AnthropicToolChoice) -> Result<MappedToolChoice, String> {
    let parallel_tool_calls = choice.disable_parallel_tool_use.map(|disabled| !disabled);
    let mapped = match choice.kind.as_str() {
        "auto" => json!("auto"),
        "any" => json!("required"),
        "none" => json!("none"),
        "tool" => {
            let name = choice
                .name
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "tool_choice.name is required when tool_choice.type is tool")?;
            json!({ "type": "function", "function": { "name": name } })
        }
        other => {
            return Err(format!(
                "unsupported tool_choice.type {other:?}; expected auto, any, tool, or none"
            ))
        }
    };
    Ok(MappedToolChoice {
        choice: mapped,
        parallel_tool_calls,
    })
}

fn map_tool(tool: AnthropicTool) -> Result<Value, String> {
    if let Some(kind) = tool
        .kind
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if kind != "custom" && kind != "function" {
            return Err(format!("unsupported tool type {kind}"));
        }
    }
    let name = tool
        .name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "tool.name is required".to_string())?;
    let parameters = tool
        .input_schema
        .ok_or_else(|| format!("tool.input_schema is required for {name}"))?;
    let mut function = Map::new();
    function.insert("name".into(), Value::String(name.to_string()));
    if let Some(description) = tool.description.filter(|s| !s.is_empty()) {
        function.insert("description".into(), Value::String(description));
    }
    function.insert("parameters".into(), parameters);
    Ok(json!({ "type": "function", "function": function }))
}

fn system_text(system: &AnthropicSystem) -> Result<String, String> {
    match system {
        AnthropicSystem::Text(text) => Ok(text.clone()),
        AnthropicSystem::Blocks(blocks) => {
            let mut text = String::new();
            for block in blocks {
                if block.kind != "text" {
                    return Err(format!("unsupported system block type {}", block.kind));
                }
                text.push_str(block.text.as_deref().unwrap_or(""));
            }
            Ok(text)
        }
    }
}

fn convert_message(message: &AnthropicInputMessage) -> Result<Vec<ChatMessage>, String> {
    let role = message.role.as_str();
    if role != "user" && role != "assistant" && role != "system" {
        return Err(format!("unsupported message role {role:?}"));
    }
    match &message.content {
        AnthropicInputContent::Text(text) => Ok(vec![chat_message(
            role,
            Some(Value::String(text.clone())),
            None,
            None,
            None,
        )]),
        AnthropicInputContent::Blocks(blocks) => convert_blocks(role, blocks),
    }
}

fn convert_blocks(
    role: &str,
    blocks: &[AnthropicContentBlock],
) -> Result<Vec<ChatMessage>, String> {
    if role == "assistant" {
        return convert_assistant_blocks(blocks);
    }
    let mut out = Vec::new();
    let mut parts = Vec::new();
    for block in blocks {
        match block.kind.as_str() {
            "text" => parts.push(json!({
                "type": "text",
                "text": block.text.clone().unwrap_or_default()
            })),
            "image" => {
                if role != "user" {
                    return Err(format!("image blocks are not valid in {role} messages"));
                }
                parts.push(image_part(block)?);
            }
            "tool_result" => {
                if role != "user" {
                    return Err("tool_result blocks are only valid in user messages".into());
                }
                flush_parts(role, &mut parts, &mut out);
                let id = block
                    .tool_use_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "tool_result.tool_use_id is required".to_string())?;
                let (text, images) = split_tool_result(&block.content);
                out.push(chat_message(
                    "tool",
                    Some(Value::String(text)),
                    None,
                    Some(id.to_string()),
                    None,
                ));
                if !images.is_empty() {
                    out.push(chat_message(
                        "user",
                        Some(Value::Array(images)),
                        None,
                        None,
                        None,
                    ));
                }
            }
            "tool_use" | "thinking" | "redacted_thinking" => {
                return Err(format!(
                    "{} blocks are not valid in {role} messages",
                    block.kind
                ));
            }
            other => return Err(format!("unsupported content block type {other}")),
        }
    }
    flush_parts(role, &mut parts, &mut out);
    if out.is_empty() {
        out.push(chat_message(
            role,
            Some(Value::String(String::new())),
            None,
            None,
            None,
        ));
    }
    Ok(out)
}

fn convert_assistant_blocks(blocks: &[AnthropicContentBlock]) -> Result<Vec<ChatMessage>, String> {
    let mut text = String::new();
    let mut thinking = String::new();
    let mut tool_calls = Vec::new();
    for block in blocks {
        match block.kind.as_str() {
            "text" => text.push_str(block.text.as_deref().unwrap_or("")),
            "thinking" => thinking.push_str(block.thinking.as_deref().unwrap_or("")),
            "redacted_thinking" => {}
            "tool_use" => {
                let id = block
                    .id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "tool_use.id is required".to_string())?;
                let name = block
                    .name
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "tool_use.name is required".to_string())?;
                let input = block.input.clone().unwrap_or_else(|| json!({}));
                let arguments = serde_json::to_string(&input).unwrap_or_else(|_| "{}".into());
                tool_calls.push(json!({
                    "id": id,
                    "type": "function",
                    "function": { "name": name, "arguments": arguments }
                }));
            }
            "image" | "tool_result" => {
                return Err(format!(
                    "{} blocks are not valid in assistant messages",
                    block.kind
                ));
            }
            other => return Err(format!("unsupported content block type {other}")),
        }
    }
    let content = if text.is_empty() {
        Some(Value::Null)
    } else {
        Some(Value::String(text))
    };
    let tool_calls = if tool_calls.is_empty() {
        None
    } else {
        Some(Value::Array(tool_calls))
    };
    let reasoning = if thinking.is_empty() {
        None
    } else {
        Some(thinking)
    };
    Ok(vec![chat_message(
        "assistant",
        content,
        tool_calls,
        None,
        reasoning,
    )])
}

fn flush_parts(role: &str, parts: &mut Vec<Value>, out: &mut Vec<ChatMessage>) {
    if parts.is_empty() {
        return;
    }
    let content = collapse_parts(parts);
    parts.clear();
    out.push(chat_message(role, Some(content), None, None, None));
}

fn collapse_parts(parts: &[Value]) -> Value {
    if parts
        .iter()
        .all(|part| part.get("type").and_then(Value::as_str) == Some("text"))
    {
        let text = parts
            .iter()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<String>();
        Value::String(text)
    } else {
        Value::Array(parts.to_vec())
    }
}

fn image_part(block: &AnthropicContentBlock) -> Result<Value, String> {
    let source = block
        .source
        .as_ref()
        .ok_or_else(|| "image block missing source".to_string())?;
    let kind = source.get("type").and_then(Value::as_str).unwrap_or("");
    if kind == "url" {
        let url = source
            .get("url")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "image source missing url".to_string())?;
        return Ok(json!({ "type": "image_url", "image_url": { "url": url } }));
    }
    if kind != "base64" && !kind.is_empty() {
        return Err(format!("unsupported image source type {kind}"));
    }
    let media = source
        .get("media_type")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("image/png");
    let data = source
        .get("data")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "image source missing data".to_string())?;
    Ok(json!({
        "type": "image_url",
        "image_url": { "url": format!("data:{media};base64,{data}") }
    }))
}

fn split_tool_result(content: &Option<Value>) -> (String, Vec<Value>) {
    match content {
        None | Some(Value::Null) => (String::new(), Vec::new()),
        Some(Value::String(text)) => (text.clone(), Vec::new()),
        Some(Value::Array(blocks)) => {
            let mut text = String::new();
            let mut images = Vec::new();
            for block in blocks {
                let kind = block.get("type").and_then(Value::as_str).unwrap_or("");
                if kind == "text" {
                    text.push_str(block.get("text").and_then(Value::as_str).unwrap_or(""));
                } else if kind == "image" {
                    if let Some(source) = block.get("source") {
                        let synthetic = AnthropicContentBlock {
                            kind: "image".into(),
                            text: None,
                            source: Some(source.clone()),
                            id: None,
                            name: None,
                            input: None,
                            tool_use_id: None,
                            content: None,
                            thinking: None,
                        };
                        if let Ok(part) = image_part(&synthetic) {
                            images.push(part);
                        }
                    }
                }
            }
            (text, images)
        }
        Some(other) => (other.to_string(), Vec::new()),
    }
}

fn chat_message(
    role: &str,
    content: Option<Value>,
    tool_calls: Option<Value>,
    tool_call_id: Option<String>,
    reasoning_content: Option<String>,
) -> ChatMessage {
    ChatMessage {
        role: role.to_string(),
        content,
        tool_calls,
        tool_call_id,
        name: None,
        reasoning_content,
    }
}

pub fn anthropic_message_id(job_id: Uuid) -> String {
    format!("msg_{job_id}")
}

/// Non-streaming Messages response.
pub fn anthropic_message_response(
    id: &str,
    model: &str,
    completion: &JobCompletion,
    input_tokens: u32,
    output_tokens: u32,
) -> Value {
    let (text, reasoning, tool_calls) = assistant_pieces(completion);
    let mut content = Vec::new();
    if !reasoning.is_empty() {
        content.push(json!({ "type": "thinking", "thinking": reasoning, "signature": "" }));
    }
    if !text.is_empty() {
        content.push(json!({ "type": "text", "text": text }));
    }
    let mut saw_tool = false;
    if let Some(tool_calls) = tool_calls {
        for (index, call) in tool_call_list(tool_calls).iter().enumerate() {
            if let Some(block) = tool_call_block(call, index) {
                saw_tool = true;
                content.push(block);
            }
        }
    }
    json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "content": content,
        "model": model,
        "stop_reason": map_stop_reason(completion.finish_reason(), saw_tool),
        "stop_sequence": null,
        "usage": usage_value(
            Some(input_tokens),
            Some(output_tokens),
            None,
            None,
            None,
        )
    })
}

pub fn anthropic_error_body(status: u16, message: &str) -> Value {
    let kind = match status {
        400 | 413 | 422 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        429 => "rate_limit_error",
        503 | 529 => "overloaded_error",
        _ => "api_error",
    };
    json!({ "type": "error", "error": { "type": kind, "message": message } })
}

fn assistant_pieces(completion: &JobCompletion) -> (String, String, Option<&Value>) {
    let tool_calls = completion
        .parsed
        .as_ref()
        .and_then(|parsed| parsed.tool_calls.as_ref());
    let text = if let Some(parsed) = &completion.parsed {
        if let Some(content) = parsed.content.as_ref().filter(|s| !s.is_empty()) {
            content.clone()
        } else if tool_calls.is_some() {
            String::new()
        } else {
            completion.content_text()
        }
    } else {
        completion.content_text()
    };
    (text, completion.reasoning_text(), tool_calls)
}

fn map_stop_reason(finish_reason: &str, saw_tool: bool) -> &'static str {
    match finish_reason {
        "length" | "max_tokens" => "max_tokens",
        "tool_calls" | "tool_use" => "tool_use",
        "content_filter" | "refusal" => "refusal",
        _ if saw_tool => "tool_use",
        _ => "end_turn",
    }
}

fn tool_call_list(value: &Value) -> Vec<&Value> {
    match value {
        Value::Array(items) => items.iter().collect(),
        other => vec![other],
    }
}

fn tool_call_block(call: &Value, fallback_index: usize) -> Option<Value> {
    let obj = call.as_object()?;
    let id = obj
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("toolu_{fallback_index}"));
    let function = obj.get("function");
    let name = function
        .and_then(|value| value.get("name"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| obj.get("name").and_then(Value::as_str))
        .unwrap_or("tool");
    let arguments = function
        .and_then(|value| value.get("arguments"))
        .or_else(|| obj.get("arguments"));
    let input = match arguments {
        None | Some(Value::Null) => json!({}),
        Some(Value::String(raw)) => parse_tool_input(raw),
        Some(other) => other.clone(),
    };
    Some(json!({ "type": "tool_use", "id": id, "name": name, "input": input }))
}

fn parse_tool_input(raw: &str) -> Value {
    if raw.trim().is_empty() {
        json!({})
    } else {
        serde_json::from_str(raw).unwrap_or_else(|_| json!({ "_raw": raw }))
    }
}

fn usage_value(
    input_tokens: Option<u32>,
    output_tokens: Option<u32>,
    ttft_ms: Option<u64>,
    tpot_ms: Option<f64>,
    tps: Option<f64>,
) -> Value {
    let mut usage = Map::new();
    if let Some(tokens) = input_tokens {
        usage.insert("input_tokens".into(), json!(tokens));
    }
    if let Some(tokens) = output_tokens {
        usage.insert("output_tokens".into(), json!(tokens));
    }
    if let Some(ttft_ms) = ttft_ms {
        usage.insert("ttft_ms".into(), json!(ttft_ms));
    }
    if let Some(tpot_ms) = tpot_ms {
        usage.insert("tpot_ms".into(), json!(tpot_ms));
    }
    if let Some(tps) = tps {
        usage.insert("tps".into(), json!(tps));
    }
    Value::Object(usage)
}

/// One Server-Sent Event in the Messages stream.
#[derive(Debug, Clone, PartialEq)]
pub struct AnthropicSseEvent {
    pub event: &'static str,
    pub data: Value,
}

/// One worker stream item, independent of the HTTP server's event enum.
pub enum AnthropicStreamInput<'a> {
    Delta(&'a StreamDelta),
    Keepalive,
    Stop {
        finish_reason: &'a str,
        output_tokens: u32,
        input_tokens: Option<u32>,
        ttft_ms: Option<u64>,
        tpot_ms: Option<f64>,
        tps: Option<f64>,
    },
    Failed {
        message: &'a str,
    },
}

#[derive(Clone, Copy)]
enum OpenBlock {
    Text { index: u32 },
    Thinking { index: u32 },
    Tool { block_index: u32 },
}

#[derive(Default)]
struct ToolSlot {
    started: bool,
    id: String,
    name: String,
    block_index: u32,
    pending_json: String,
}

/// Turns internal token deltas into Anthropic content-block events.
#[derive(Default)]
pub struct AnthropicStreamEncoder {
    id: String,
    model: String,
    input_tokens: u32,
    started: bool,
    stopped: bool,
    saw_tool: bool,
    next_index: u32,
    open: Option<OpenBlock>,
    tools: Vec<ToolSlot>,
}

impl AnthropicStreamEncoder {
    pub fn new(id: impl Into<String>, model: impl Into<String>, input_tokens: u32) -> Self {
        Self {
            id: id.into(),
            model: model.into(),
            input_tokens,
            ..Self::default()
        }
    }

    pub fn start(&mut self) -> Vec<AnthropicSseEvent> {
        if self.started || self.stopped {
            return Vec::new();
        }
        self.started = true;
        vec![AnthropicSseEvent {
            event: "message_start",
            data: json!({
                "type": "message_start",
                "message": {
                    "id": self.id,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": self.model,
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": { "input_tokens": self.input_tokens, "output_tokens": 0 }
                }
            }),
        }]
    }

    pub fn push(&mut self, input: AnthropicStreamInput<'_>) -> Vec<AnthropicSseEvent> {
        if self.stopped {
            return Vec::new();
        }
        let mut events = Vec::new();
        if !self.started {
            events.extend(self.start());
        }
        match input {
            AnthropicStreamInput::Keepalive => {
                events.push(AnthropicSseEvent {
                    event: "ping",
                    data: json!({ "type": "ping" }),
                });
            }
            AnthropicStreamInput::Delta(delta) => {
                if let Some(reasoning) = delta
                    .reasoning_content
                    .as_deref()
                    .or(delta.reasoning.as_deref())
                    .filter(|text| !text.is_empty())
                {
                    events.extend(self.push_thinking(reasoning));
                }
                if let Some(content) = delta.content.as_deref().filter(|text| !text.is_empty()) {
                    events.extend(self.push_text(content));
                }
                if let Some(tool_calls) = delta.tool_calls.as_ref() {
                    events.extend(self.push_tool_calls(tool_calls));
                }
            }
            AnthropicStreamInput::Stop {
                finish_reason,
                output_tokens,
                input_tokens,
                ttft_ms,
                tpot_ms,
                tps,
            } => {
                events.extend(self.finish_tools());
                events.extend(self.close_open());
                events.push(AnthropicSseEvent {
                    event: "message_delta",
                    data: json!({
                        "type": "message_delta",
                        "delta": {
                            "stop_reason": map_stop_reason(finish_reason, self.saw_tool),
                            "stop_sequence": null
                        },
                        "usage": usage_value(input_tokens, Some(output_tokens), ttft_ms, tpot_ms, tps)
                    }),
                });
                events.push(AnthropicSseEvent {
                    event: "message_stop",
                    data: json!({ "type": "message_stop" }),
                });
                self.stopped = true;
            }
            AnthropicStreamInput::Failed { message } => {
                events.extend(self.close_open());
                events.push(AnthropicSseEvent {
                    event: "error",
                    data: json!({
                        "type": "error",
                        "error": { "type": "api_error", "message": message }
                    }),
                });
                self.stopped = true;
            }
        }
        events
    }

    pub fn finish_dangling(&mut self) -> Vec<AnthropicSseEvent> {
        self.push(AnthropicStreamInput::Stop {
            finish_reason: "stop",
            output_tokens: 0,
            input_tokens: None,
            ttft_ms: None,
            tpot_ms: None,
            tps: None,
        })
    }

    fn push_text(&mut self, text: &str) -> Vec<AnthropicSseEvent> {
        let mut events = Vec::new();
        let index = match self.open {
            Some(OpenBlock::Text { index }) => index,
            _ => {
                events.extend(self.close_open());
                let index = self.next_index;
                self.next_index += 1;
                self.open = Some(OpenBlock::Text { index });
                events.push(AnthropicSseEvent {
                    event: "content_block_start",
                    data: json!({
                        "type": "content_block_start",
                        "index": index,
                        "content_block": { "type": "text", "text": "" }
                    }),
                });
                index
            }
        };
        events.push(AnthropicSseEvent {
            event: "content_block_delta",
            data: json!({
                "type": "content_block_delta",
                "index": index,
                "delta": { "type": "text_delta", "text": text }
            }),
        });
        events
    }

    fn push_thinking(&mut self, text: &str) -> Vec<AnthropicSseEvent> {
        let mut events = Vec::new();
        let index = match self.open {
            Some(OpenBlock::Thinking { index }) => index,
            _ => {
                events.extend(self.close_open());
                let index = self.next_index;
                self.next_index += 1;
                self.open = Some(OpenBlock::Thinking { index });
                events.push(AnthropicSseEvent {
                    event: "content_block_start",
                    data: json!({
                        "type": "content_block_start",
                        "index": index,
                        "content_block": { "type": "thinking", "thinking": "" }
                    }),
                });
                index
            }
        };
        events.push(AnthropicSseEvent {
            event: "content_block_delta",
            data: json!({
                "type": "content_block_delta",
                "index": index,
                "delta": { "type": "thinking_delta", "thinking": text }
            }),
        });
        events
    }

    fn push_tool_calls(&mut self, value: &Value) -> Vec<AnthropicSseEvent> {
        let mut events = Vec::new();
        match value {
            Value::Array(items) => {
                for item in items {
                    events.extend(self.push_one_tool(item));
                }
            }
            Value::Object(_) => events.extend(self.push_one_tool(value)),
            _ => {}
        }
        events
    }

    fn push_one_tool(&mut self, value: &Value) -> Vec<AnthropicSseEvent> {
        let Some(obj) = value.as_object() else {
            return Vec::new();
        };
        let index = obj.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
        let id = obj.get("id").and_then(Value::as_str);
        let function = obj.get("function").and_then(Value::as_object);
        let name = function
            .and_then(|item| item.get("name"))
            .and_then(Value::as_str)
            .or_else(|| obj.get("name").and_then(Value::as_str));
        let arguments = function
            .and_then(|item| item.get("arguments"))
            .or_else(|| obj.get("arguments"))
            .and_then(arg_fragment);
        self.apply_tool_delta(index, id, name, arguments.as_deref())
    }

    fn apply_tool_delta(
        &mut self,
        index: usize,
        id: Option<&str>,
        name: Option<&str>,
        arguments: Option<&str>,
    ) -> Vec<AnthropicSseEvent> {
        if self.tools.len() <= index {
            self.tools.resize_with(index + 1, ToolSlot::default);
        }
        if let Some(id) = id.map(str::trim).filter(|s| !s.is_empty()) {
            if self.tools[index].id.is_empty() {
                self.tools[index].id = id.to_string();
            }
        }
        if let Some(name) = name.map(str::trim).filter(|s| !s.is_empty()) {
            if self.tools[index].name.is_empty() {
                self.tools[index].name = name.to_string();
            }
        }
        if let Some(arguments) = arguments.filter(|s| !s.is_empty()) {
            self.tools[index].pending_json.push_str(arguments);
        }
        let mut events = Vec::new();
        if !self.tools[index].started && !self.tools[index].name.is_empty() {
            let id = if self.tools[index].id.is_empty() {
                format!("toolu_{index}")
            } else {
                self.tools[index].id.clone()
            };
            let name = self.tools[index].name.clone();
            events.extend(self.close_open());
            let block_index = self.next_index;
            self.next_index += 1;
            self.tools[index].started = true;
            self.tools[index].block_index = block_index;
            self.tools[index].id = id.clone();
            self.open = Some(OpenBlock::Tool { block_index });
            self.saw_tool = true;
            events.push(AnthropicSseEvent {
                event: "content_block_start",
                data: json!({
                    "type": "content_block_start",
                    "index": block_index,
                    "content_block": { "type": "tool_use", "id": id, "name": name, "input": {} }
                }),
            });
        }
        if self.tools[index].started && !self.tools[index].pending_json.is_empty() {
            let block_index = self.tools[index].block_index;
            let partial = std::mem::take(&mut self.tools[index].pending_json);
            events.push(AnthropicSseEvent {
                event: "content_block_delta",
                data: json!({
                    "type": "content_block_delta",
                    "index": block_index,
                    "delta": { "type": "input_json_delta", "partial_json": partial }
                }),
            });
        }
        events
    }

    fn finish_tools(&mut self) -> Vec<AnthropicSseEvent> {
        let mut events = Vec::new();
        for index in 0..self.tools.len() {
            if self.tools[index].started {
                continue;
            }
            if self.tools[index].name.is_empty()
                && self.tools[index].pending_json.is_empty()
                && self.tools[index].id.is_empty()
            {
                continue;
            }
            if self.tools[index].name.is_empty() {
                self.tools[index].name = "tool".into();
            }
            events.extend(self.apply_tool_delta(index, None, None, None));
        }
        events
    }

    fn close_open(&mut self) -> Vec<AnthropicSseEvent> {
        let Some(open) = self.open.take() else {
            return Vec::new();
        };
        let index = match open {
            OpenBlock::Text { index } | OpenBlock::Thinking { index } => index,
            OpenBlock::Tool { block_index } => block_index,
        };
        vec![AnthropicSseEvent {
            event: "content_block_stop",
            data: json!({ "type": "content_block_stop", "index": index }),
        }]
    }
}

fn arg_fragment(value: &Value) -> Option<String> {
    match value {
        Value::Null => None,
        Value::String(text) if text.is_empty() => None,
        Value::String(text) => Some(text.clone()),
        other => Some(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ParsedAssistantMessage;

    fn parse(body: Value) -> crate::InferenceRequest {
        serde_json::from_value::<MessagesRequest>(body)
            .unwrap()
            .into_inference_request()
            .unwrap()
    }

    #[test]
    fn text_request_maps_system_stops_and_sampling() {
        let req = parse(json!({
            "model": "qwen",
            "max_tokens": 64,
            "system": "be brief",
            "stop_sequences": ["\n\nHuman:"],
            "temperature": 0.2,
            "messages": [{"role": "user", "content": "Hello"}]
        }));
        assert_eq!(req.model, "qwen");
        assert_eq!(req.max_tokens, Some(64));
        assert_eq!(req.messages[0].role, "system");
        assert_eq!(req.messages[1].content, Some(json!("Hello")));
        assert_eq!(
            req.stop.as_deref(),
            Some(["\n\nHuman:".to_string()].as_slice())
        );
    }

    #[test]
    fn completion_uses_message_content_blocks() {
        let completion = JobCompletion {
            parsed: Some(ParsedAssistantMessage {
                content: Some("Hello".into()),
                reasoning_content: Some("hmm".into()),
                tool_calls: Some(json!([{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
                }])),
                finish_reason: "tool_calls".into(),
            }),
            ..JobCompletion::default()
        };
        let body = anthropic_message_response("msg_1", "qwen", &completion, 10, 4);
        assert_eq!(body["type"], "message");
        assert_eq!(body["stop_reason"], "tool_use");
        assert_eq!(body["content"][1]["text"], "Hello");
        assert_eq!(body["content"][2]["input"]["city"], "Paris");
        assert_eq!(body["usage"]["input_tokens"], 10);
        assert_eq!(body["usage"]["output_tokens"], 4);
    }
}
