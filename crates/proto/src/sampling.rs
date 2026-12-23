//! OpenAI-compatible sampling request fields and llama.cpp extensions.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{InferenceRequest, StreamDelta, WorkerTask};

/// Per-request decoding parameters (OpenAI + llama.cpp extensions).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct SamplingParams {
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default = "default_top_k")]
    pub top_k: i32,
    #[serde(default = "default_min_p", skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    #[serde(default = "default_repeat_penalty")]
    pub repeat_penalty: f32,
    #[serde(default = "default_frequency_penalty")]
    pub frequency_penalty: f32,
    #[serde(default = "default_presence_penalty")]
    pub presence_penalty: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
}

/// llama.cpp `common_params_sampling` defaults, except DRY is enabled in the
/// worker sampler chain (multiplier 0.8). Classic token penalties stay off.
fn default_temperature() -> f32 {
    0.80
}

fn default_top_p() -> f32 {
    0.95
}

fn default_top_k() -> i32 {
    40
}

fn default_min_p() -> Option<f32> {
    Some(0.05)
}

fn default_repeat_penalty() -> f32 {
    1.0
}

fn default_frequency_penalty() -> f32 {
    0.0
}

fn default_presence_penalty() -> f32 {
    0.0
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: default_temperature(),
            top_p: default_top_p(),
            top_k: default_top_k(),
            min_p: default_min_p(),
            repeat_penalty: default_repeat_penalty(),
            frequency_penalty: default_frequency_penalty(),
            presence_penalty: default_presence_penalty(),
            // None → worker picks a non-deterministic seed (avoids sticky loops).
            seed: None,
        }
    }
}

impl SamplingParams {
    pub fn from_request(req: &InferenceRequest) -> Self {
        Self {
            temperature: req.temperature.unwrap_or_else(default_temperature),
            top_p: req.top_p.unwrap_or_else(default_top_p),
            top_k: req.top_k.unwrap_or_else(default_top_k),
            min_p: req.min_p.or_else(default_min_p),
            repeat_penalty: req.repeat_penalty.unwrap_or_else(default_repeat_penalty),
            frequency_penalty: req
                .frequency_penalty
                .unwrap_or_else(default_frequency_penalty),
            presence_penalty: req
                .presence_penalty
                .unwrap_or_else(default_presence_penalty),
            seed: req.seed,
        }
    }

    pub fn from_task(task: &WorkerTask) -> Self {
        Self {
            temperature: task.temperature.unwrap_or_else(default_temperature),
            top_p: task.top_p.unwrap_or_else(default_top_p),
            top_k: task.top_k.unwrap_or_else(default_top_k),
            min_p: task.min_p.or_else(default_min_p),
            repeat_penalty: task.repeat_penalty.unwrap_or_else(default_repeat_penalty),
            frequency_penalty: task
                .frequency_penalty
                .unwrap_or_else(default_frequency_penalty),
            presence_penalty: task
                .presence_penalty
                .unwrap_or_else(default_presence_penalty),
            seed: task.seed,
        }
    }
}

/// OpenAI `tools` / `tool_choice` passthrough for agent clients.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ToolCallParams {
    pub tools_json: Option<String>,
    pub tool_choice_json: Option<String>,
    pub parallel_tool_calls: bool,
}

impl ToolCallParams {
    pub fn from_request(req: &InferenceRequest) -> Self {
        Self {
            tools_json: req
                .tools
                .as_ref()
                .and_then(|v| serde_json::to_string(v).ok()),
            tool_choice_json: req.tool_choice.as_ref().and_then(wire_tool_choice),
            parallel_tool_calls: req.parallel_tool_calls.unwrap_or(true),
        }
    }

    pub fn from_task(task: &WorkerTask) -> Self {
        Self {
            tools_json: task
                .tools
                .as_ref()
                .and_then(|v| serde_json::to_string(v).ok()),
            tool_choice_json: task.tool_choice.as_ref().and_then(wire_tool_choice),
            parallel_tool_calls: task.parallel_tool_calls.unwrap_or(true),
        }
    }

    pub fn is_active(&self) -> bool {
        self.tools_json
            .as_ref()
            .is_some_and(|s| !s.is_empty() && s != "null")
    }
}

/// llama.cpp expects bare `auto`/`none`/`required` or a JSON object for a named tool.
fn wire_tool_choice(value: &Value) -> Option<String> {
    match value {
        Value::String(s) => Some(s.clone()),
        Value::Object(_) => serde_json::to_string(value).ok(),
        _ => None,
    }
}

/// Structured assistant output after llama.cpp OAI response parsing.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ParsedAssistantMessage {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Value>,
    #[serde(default = "default_finish_reason")]
    pub finish_reason: String,
}

fn default_finish_reason() -> String {
    "stop".into()
}

impl ParsedAssistantMessage {
    pub fn from_llama_json(raw: &str) -> Option<Self> {
        let value: Value = serde_json::from_str(raw).ok()?;
        let obj = value.as_object()?;
        let tool_calls = obj.get("tool_calls").cloned().filter(|v| !v.is_null());
        let finish_reason = if tool_calls.is_some() {
            "tool_calls".to_string()
        } else {
            "stop".to_string()
        };
        Some(Self {
            content: json_string_or_null(obj.get("content")),
            reasoning_content: obj
                .get("reasoning_content")
                .or_else(|| obj.get("reasoning"))
                .and_then(|v| json_string_or_null(Some(v))),
            tool_calls,
            finish_reason,
        })
    }

    pub fn merge_stream_delta(&mut self, delta: &StreamDelta) {
        if let Some(content) = delta.content.as_ref().filter(|s| !s.is_empty()) {
            self.content = Some(match self.content.take() {
                Some(existing) => format!("{existing}{content}"),
                None => content.clone(),
            });
        }
        if let Some(reasoning) = delta
            .reasoning_content
            .as_ref()
            .or(delta.reasoning.as_ref())
            .filter(|s| !s.is_empty())
        {
            self.reasoning_content = Some(match self.reasoning_content.take() {
                Some(existing) => format!("{existing}{reasoning}"),
                None => reasoning.clone(),
            });
        }
        if let Some(partial) = delta.tool_calls.as_ref() {
            merge_tool_call_delta(&mut self.tool_calls, partial);
            if self.tool_calls.is_some() {
                self.finish_reason = "tool_calls".into();
            }
        }
    }
}

fn json_string_or_null(value: Option<&Value>) -> Option<String> {
    match value {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if s.is_empty() => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(other) => Some(other.to_string()),
    }
}

fn merge_tool_call_object_into(
    existing_items: &mut Vec<Value>,
    delta: &serde_json::Map<String, Value>,
) {
    let index = delta
        .get("index")
        .and_then(Value::as_u64)
        .unwrap_or(existing_items.len().saturating_sub(1) as u64) as usize;
    while existing_items.len() <= index {
        existing_items.push(serde_json::json!({
            "id": "",
            "type": "function",
            "function": { "name": "", "arguments": "" }
        }));
    }
    if let Some(entry) = existing_items.get_mut(index).and_then(Value::as_object_mut) {
        merge_tool_call_entry(entry, delta);
    }
}

fn merge_tool_call_delta(existing: &mut Option<Value>, partial: &Value) {
    match (existing.as_mut(), partial) {
        (None, Value::Array(items)) => *existing = Some(Value::Array(items.clone())),
        (Some(Value::Array(existing_items)), Value::Array(items)) => {
            for item in items {
                if let Value::Object(delta) = item {
                    merge_tool_call_object_into(existing_items, delta);
                }
            }
        }
        (Some(Value::Array(existing_items)), Value::Object(delta)) => {
            merge_tool_call_object_into(existing_items, delta);
        }
        (None, Value::Object(delta)) => {
            let mut items = vec![serde_json::json!({
                "id": "",
                "type": "function",
                "function": { "name": "", "arguments": "" }
            })];
            if let Some(entry) = items[0].as_object_mut() {
                merge_tool_call_entry(entry, delta);
            }
            *existing = Some(Value::Array(items));
        }
        _ => {}
    }
}

fn merge_tool_call_entry(
    entry: &mut serde_json::Map<String, Value>,
    delta: &serde_json::Map<String, Value>,
) {
    if let Some(id) = delta
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        entry.insert("id".into(), Value::String(id.to_string()));
    }
    if let Some(kind) = delta.get("type").and_then(Value::as_str) {
        entry.insert("type".into(), Value::String(kind.to_string()));
    }
    let function = entry
        .entry("function")
        .or_insert_with(|| serde_json::json!({ "name": "", "arguments": "" }));
    if let Some(function_obj) = function.as_object_mut() {
        if let Some(function_delta) = delta.get("function").and_then(Value::as_object) {
            if let Some(name) = function_delta
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                function_obj.insert("name".into(), Value::String(name.to_string()));
            }
            if let Some(args) = function_delta.get("arguments").and_then(Value::as_str) {
                let merged = match function_obj.get("arguments").and_then(Value::as_str) {
                    Some(existing) => format!("{existing}{args}"),
                    None => args.to_string(),
                };
                function_obj.insert("arguments".into(), Value::String(merged));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn defaults_match_llama_cpp_common_sampling() {
        let params = SamplingParams::default();
        assert_eq!(params.temperature, 0.80);
        assert_eq!(params.top_p, 0.95);
        assert_eq!(params.top_k, 40);
        assert_eq!(params.min_p, Some(0.05));
        assert_eq!(params.repeat_penalty, 1.0);
        assert_eq!(params.frequency_penalty, 0.0);
        assert_eq!(params.presence_penalty, 0.0);
    }

    #[test]
    fn omitted_request_fields_use_llama_cpp_defaults() {
        let req: InferenceRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": []
        }))
        .unwrap();
        assert_eq!(
            SamplingParams::from_request(&req),
            SamplingParams::default()
        );
    }

    #[test]
    fn tool_choice_string_is_not_double_json_encoded() {
        assert_eq!(wire_tool_choice(&json!("auto")).as_deref(), Some("auto"));
        assert_eq!(
            wire_tool_choice(&json!("required")).as_deref(),
            Some("required")
        );
    }

    #[test]
    fn tool_choice_object_is_json_encoded() {
        let choice = json!({"type": "function", "function": {"name": "calculator"}});
        let params = ToolCallParams::from_request(&InferenceRequest {
            model: "m".into(),
            messages: vec![],
            max_tokens: None,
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
            tool_choice: Some(choice.clone()),
            parallel_tool_calls: None,
        });
        assert_eq!(
            params.tool_choice_json.as_deref(),
            Some(choice.to_string().as_str())
        );
    }

    #[test]
    fn merge_stream_delta_appends_array_tool_calls() {
        let mut parsed = ParsedAssistantMessage::default();
        parsed.merge_stream_delta(&StreamDelta {
            tool_calls: Some(json!([{
                "id": "call_0_a",
                "type": "function",
                "index": 0,
                "function": { "name": "a", "arguments": "{}" }
            }])),
            ..Default::default()
        });
        parsed.merge_stream_delta(&StreamDelta {
            tool_calls: Some(json!([{
                "id": "call_1_b",
                "type": "function",
                "index": 1,
                "function": { "name": "b", "arguments": "{\"x\":1}" }
            }])),
            ..Default::default()
        });
        assert_eq!(parsed.finish_reason, "tool_calls");
        let calls = parsed.tool_calls.expect("tool_calls");
        let arr = calls.as_array().expect("array");
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0]["id"], "call_0_a");
        assert_eq!(arr[0]["function"]["name"], "a");
        assert_eq!(arr[1]["id"], "call_1_b");
        assert_eq!(arr[1]["function"]["name"], "b");
        assert_eq!(arr[1]["function"]["arguments"], "{\"x\":1}");
    }
}
