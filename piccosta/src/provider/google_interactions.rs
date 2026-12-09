// Google Interactions API on the Google AI Ultra plan ("google-interactions").
//
// Based on pi (MIT, see LICENSE.md): packages/ai/src/api/google-interactions.ts and
// google-interactions-errors.ts. Stateless SSE against
// `POST <baseUrl>/interactions:createPerUserQuota`, authenticated with a plain Bearer token owned
// and refreshed by the official `pi` CLI (`~/.pi/agent/auth.json`, DPoP refresh via `pi auth
// print-bearer-token`). Every request sends `store: false`, `stream: true`, and the full
// conversation as typed steps (`user_input`, `thought`, `model_output`, `function_call`,
// `function_result`), giving full piccosta parity (system prompt, pure `python` tools, Tier 1
// `curate` compaction, thinking-signature replay, and instant cancellation).

use super::{
    BODY_IDLE_TIMEOUT, HEADER_TIMEOUT, Request, StreamEvent, clamp_thinking_level, estimate,
    http_client, http_error, new_output, responses, sse, transcript, transform,
};
use crate::config::Settings;
use crate::message::{AssistantMessage, Content, Message, StopReason};
use crate::model::ProviderConfig;
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::sync::mpsc;

pub const API: &str = "google-interactions";
pub const PROVIDER: &str = "google-ai-ultra";
pub const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

// Google function-call ids, as normalized in pi's google-shared.ts.
const TOOL_ID_LIMIT: usize = 64;
// Google's documented sentinel for replaying function calls the model did not sign (e.g. after
// switching from another model mid tool loop).
const SKIP_THOUGHT_SIGNATURE: &str = "skip_thought_signature_validator";
// Google sends a short default Retry-After (such as 30 s) when it has no reset time; only longer
// values are an actual allowance reset (google-interactions-errors.ts).
const MIN_RESET_SECONDS: u64 = 300;
const GUIDE_URL: &str = "https://ai.dev/connect";
const UPGRADE_URL: &str = "https://ai.dev/ultra";
// Maximum wait for `pi --list-models` or `pi auth print-bearer-token`.
const PI_COMMAND_TIMEOUT: Duration = Duration::from_secs(20);

// Resolve the command used to invoke the official `pi` CLI (for token refresh and model discovery):
// models.json `command`, else settings.json `pi.command`, else `$PICCOSTA_PI_BIN`, else `pi` on PATH.
pub fn pi_command(config: Option<&ProviderConfig>, settings: &Settings) -> Vec<String> {
    if let Some(command) = config.map(|c| &c.command).filter(|c| !c.is_empty()) {
        return command.clone();
    }
    if let Some(value) = settings.get("pi.command") {
        match value {
            Value::String(text) if !text.trim().is_empty() => return vec![text.trim().to_string()],
            Value::Array(items) => {
                let cmd: Vec<String> = items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect();
                if !cmd.is_empty() {
                    return cmd;
                }
            }
            _ => {}
        }
    }
    if let Ok(bin) = std::env::var("PICCOSTA_PI_BIN") {
        let bin = bin.trim();
        if !bin.is_empty() {
            return vec![bin.to_string()];
        }
    }
    vec!["pi".to_string()]
}

// Run the configured `pi` CLI with `args` and return trimmed stdout, bounded by `PI_COMMAND_TIMEOUT`.
// Never logs or returns stderr (avoid leaking any sensitive details on failure).
pub async fn run_pi_command(config: Option<&ProviderConfig>, settings: &Settings, args: &[&str]) -> Result<String, String> {
    let command = pi_command(config, settings);
    let program = command.first().ok_or("pi command is empty")?;
    let mut cmd = tokio::process::Command::new(program);
    cmd.args(&command[1..])
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let (mut child, guard) = crate::proc::Group::spawn(&mut cmd)
        .map_err(|error| format!("could not run pi ({program}): {error}"))?;
    let mut stdout = child.stdout.take().ok_or("pi command has no stdout")?;
    let mut stderr = child.stderr.take().ok_or("pi command has no stderr")?;
    let mut out_bytes = Vec::new();
    let mut err_bytes = Vec::new();
    let result = tokio::time::timeout(PI_COMMAND_TIMEOUT, async {
        use tokio::io::AsyncReadExt;
        tokio::try_join!(child.wait(), stdout.read_to_end(&mut out_bytes), stderr.read_to_end(&mut err_bytes))
    })
    .await;
    drop(stdout);
    drop(stderr);
    drop(guard);
    let status = match result {
        Ok(Ok((status, _, _))) => status,
        Ok(Err(error)) => return Err(format!("pi command failed: {error}")),
        Err(_) => {
            let _ = child.kill().await;
            return Err(format!("pi command timed out after {} s", PI_COMMAND_TIMEOUT.as_secs()));
        }
    };
    let text = String::from_utf8_lossy(&out_bytes).trim().to_string();
    if !status.success() {
        let err = String::from_utf8_lossy(&err_bytes).trim().to_string();
        let detail = if err.is_empty() { format!("exit {}", status.code().unwrap_or(-1)) } else { err };
        return Err(format!("pi command failed: {detail}"));
    }
    Ok(text)
}

// Locate `pi`'s shipped `google-ai-ultra.json` catalog relative to the resolved CLI entry point,
// covering both source checkouts (`packages/coding-agent/dist/cli.js` -> `packages/ai/dist/...`)
// and npm installs (`node_modules/@earendil-works/pi-coding-agent/...`).
fn find_pi_catalog(command: &[String]) -> Option<PathBuf> {
    let entry = command
        .iter()
        .rev()
        .find(|arg| arg.ends_with(".js") || arg.ends_with(".mjs") || arg.ends_with("/pi") || *arg == "pi")?;
    let path = if entry.contains('/') {
        PathBuf::from(entry)
    } else {
        std::env::var_os("PATH")
            .and_then(|paths| std::env::split_paths(&paths).map(|dir| dir.join(entry)).find(|p| p.is_file()))?
    };
    let resolved = std::fs::canonicalize(&path).unwrap_or(path);
    let mut dir = resolved.parent();
    for _ in 0..5 {
        let Some(current) = dir else { break };
        for rel in [
            "ai/dist/providers/data/google-ai-ultra.json",
            "ai/src/providers/data/google-ai-ultra.json",
            "node_modules/@earendil-works/pi-ai/dist/providers/data/google-ai-ultra.json",
            "pi-ai/dist/providers/data/google-ai-ultra.json",
        ] {
            let candidate = current.join(rel);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        dir = current.parent();
    }
    None
}

fn parse_compact_count(raw: &str) -> Option<u64> {
    let raw = raw.trim();
    if let Some(num) = raw.strip_suffix('M') {
        return num.parse::<f64>().ok().map(|v| (v * 1_048_576.0).round() as u64);
    }
    if let Some(num) = raw.strip_suffix('K') {
        return num.parse::<f64>().ok().map(|v| (v * 1_024.0).round() as u64);
    }
    raw.parse::<u64>().ok()
}

// Discover the models offered on the user's connected Google AI Ultra plan via the installed `pi`
// package: first from `pi`'s exact `google-ai-ultra.json` catalog (which carries exact
// `thinkingLevelMap`, `contextWindow`, `maxTokens`, and `inputLimits`), falling back to parsing
// `pi --list-models google-ai-ultra` for single-file bundles.
pub async fn offered_models(config: Option<&ProviderConfig>, settings: &Settings) -> Result<Vec<Value>, String> {
    let base_url = config
        .and_then(|c| c.base_url.as_deref())
        .unwrap_or(DEFAULT_BASE_URL)
        .trim_end_matches('/');
    let command = pi_command(config, settings);
    if let Some(catalog_path) = find_pi_catalog(&command)
        && let Ok(text) = std::fs::read_to_string(&catalog_path)
        && let Ok(root) = serde_json::from_str::<Value>(&text)
        && let Some(entries) = root.get(API).and_then(Value::as_object)
    {
        let mut models = Vec::new();
        for (key, value) in entries {
            if !key.starts_with("chat:") {
                continue;
            }
            let mut model = value.clone();
            if let Some(obj) = model.as_object_mut() {
                obj.insert("provider".into(), PROVIDER.into());
                obj.insert("api".into(), API.into());
                obj.insert("baseUrl".into(), base_url.into());
                models.push(Value::Object(obj.clone()));
            }
        }
        if !models.is_empty() {
            return Ok(models);
        }
    }

    // Fallback: parse `pi --list-models google-ai-ultra` columns.
    let output = run_pi_command(config, settings, &["--list-models", PROVIDER]).await?;
    let mut models = Vec::new();
    for line in output.lines() {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 6 || cols[0] != PROVIDER {
            continue;
        }
        let id = cols[1];
        let context_window = parse_compact_count(cols[2]).unwrap_or(1_048_576);
        let max_tokens = parse_compact_count(cols[3]).unwrap_or(65_536);
        let reasoning = cols[4].eq_ignore_ascii_case("yes");
        let images = cols[5].eq_ignore_ascii_case("yes");
        let input = if images { json!(["text", "image"]) } else { json!(["text"]) };
        let thinking_map = if id.contains("flash-lite") {
            json!({"off": null, "minimal": "minimal", "low": "low", "medium": "medium", "high": "high", "xhigh": null, "max": null})
        } else if id.contains("carbon") {
            json!({"off": null, "minimal": null, "low": "low", "medium": "medium", "high": "high", "xhigh": null, "max": null})
        } else {
            json!({"off": null, "minimal": null, "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": null})
        };
        models.push(json!({
            "id": id,
            "name": id,
            "api": API,
            "provider": PROVIDER,
            "baseUrl": base_url,
            "reasoning": reasoning,
            "thinkingLevelMap": thinking_map,
            "input": input,
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "contextWindow": context_window,
            "maxTokens": max_tokens,
        }));
    }
    if models.is_empty() {
        return Err(format!("pi returned no models for {PROVIDER}; run `pi auth login {PROVIDER}`"));
    }
    Ok(models)
}

fn convert_content(block: &Content) -> Option<Value> {
    match block {
        Content::Text { text, .. } => Some(json!({"type": "text", "text": text})),
        Content::Image { data, mime_type } => Some(json!({"type": "image", "mime_type": mime_type, "data": data})),
        _ => None,
    }
}

fn build_body(request: &Request<'_>) -> Result<Value, String> {
    let model = request.model;
    let resolved = transcript::resolve_transcript(request.messages, false);
    let normalize = |id: &str, _: &AssistantMessage| transform::safe_id(id, TOOL_ID_LIMIT);
    let messages = transform::transform_messages(&resolved, model, &normalize);

    let mut system = String::new();
    let mut steps: Vec<Value> = Vec::new();

    for message in &messages {
        match message {
            Message::System(prompt) => {
                system = transcript::system_message_text(prompt);
            }
            Message::User(user) => {
                let content: Vec<Value> = user
                    .content
                    .clone()
                    .into_blocks()
                    .iter()
                    .filter_map(convert_content)
                    .collect();
                if !content.is_empty() {
                    steps.push(json!({"type": "user_input", "content": content}));
                }
            }
            Message::Assistant(assistant) => {
                let mut signed = false;
                for block in &assistant.content {
                    match block {
                        Content::Thinking { thinking, thinking_signature, .. } => {
                            // Once a prune or compaction altered this turn's prefix, its prompt
                            // cache is already rewriting; drop stale encrypted thoughts and let
                            // `SKIP_THOUGHT_SIGNATURE` cover any paired tool call below.
                            if assistant.prefix_altered {
                                continue;
                            }
                            let mut step = Map::new();
                            step.insert("type".into(), "thought".into());
                            if let Some(sig) = thinking_signature.as_deref().filter(|s| !s.is_empty()) {
                                signed = true;
                                step.insert("signature".into(), sig.into());
                            }
                            if !thinking.trim().is_empty() {
                                step.insert("summary".into(), json!([{"type": "text", "text": thinking}]));
                            }
                            steps.push(Value::Object(step));
                        }
                        Content::Text { text, .. } => {
                            if text.is_empty() {
                                continue;
                            }
                            let piece = json!({"type": "text", "text": text});
                            if let Some(prev) = steps.last_mut().filter(|s| s["type"] == "model_output")
                                && let Some(arr) = prev["content"].as_array_mut()
                            {
                                arr.push(piece);
                            } else {
                                steps.push(json!({"type": "model_output", "content": [piece]}));
                            }
                        }
                        Content::ToolCall { id, name, arguments, .. } => {
                            // Gemini rejects function calls of a turn without a preceding signed
                            // thought step (e.g. after switching models mid tool loop).
                            if !signed {
                                steps.push(json!({"type": "thought", "signature": SKIP_THOUGHT_SIGNATURE}));
                                signed = true;
                            }
                            steps.push(json!({
                                "type": "function_call",
                                "id": id,
                                "name": name,
                                "arguments": Value::Object(arguments.clone()),
                            }));
                        }
                        Content::Image { .. } => {}
                    }
                }
            }
            Message::ToolResult(result) => {
                let images: Vec<Value> = result
                    .content
                    .iter()
                    .filter(|b| matches!(b, Content::Image { .. }))
                    .filter_map(convert_content)
                    .collect();
                let text: String = result
                    .content
                    .iter()
                    .filter_map(|b| if let Content::Text { text, .. } = b { Some(text.as_str()) } else { None })
                    .collect::<Vec<_>>()
                    .join("\n");
                let payload = if !images.is_empty() {
                    let mut parts = Vec::new();
                    if !text.is_empty() {
                        parts.push(json!({"type": "text", "text": text}));
                    }
                    parts.extend(images);
                    Value::Array(parts)
                } else {
                    Value::String(text)
                };
                let mut step = Map::new();
                step.insert("type".into(), "function_result".into());
                step.insert("call_id".into(), result.tool_call_id.clone().into());
                step.insert("name".into(), result.tool_name.clone().into());
                step.insert("result".into(), payload);
                if result.is_error {
                    step.insert("is_error".into(), true.into());
                }
                steps.push(Value::Object(step));
            }
        }
    }

    let estimated_max = estimate::max_output_tokens(model.context_window, model.max_tokens, &resolved);
    let max_output = request.max_output_tokens.map_or(estimated_max, |cap| estimated_max.min(cap));

    let mut generation_config = Map::new();
    generation_config.insert("max_output_tokens".into(), max_output.into());
    if model.reasoning {
        let level = clamp_thinking_level(model, request.thinking_level);
        if level != "off" {
            let mapped = model.provider_thinking_level(level).unwrap_or_else(|| level.into()).to_lowercase();
            if !["minimal", "low", "medium", "high", "xhigh"].contains(&mapped.as_str()) {
                return Err(format!("Unsupported Google Interactions thinking level: {level} -> {mapped}"));
            }
            generation_config.insert("thinking_level".into(), mapped.into());
            generation_config.insert("thinking_summaries".into(), "auto".into());
        }
    }

    let mut body = Map::new();
    body.insert("model".into(), model.id.clone().into());
    body.insert("store".into(), false.into());
    body.insert("stream".into(), true.into());
    if !system.is_empty() {
        body.insert("system_instruction".into(), system.into());
    }
    let tools = transcript::current_tools(messages.iter().filter_map(|m| if let Message::System(s) = m { Some(s) } else { None }));
    if !tools.is_empty() {
        let funcs: Vec<Value> = tools
            .iter()
            .map(|tool| {
                json!({
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                })
            })
            .collect();
        body.insert("tools".into(), Value::Array(funcs));
    }
    if !generation_config.is_empty() {
        body.insert("generation_config".into(), Value::Object(generation_config));
    }
    body.insert("input".into(), Value::Array(steps));
    Ok(Value::Object(body))
}

struct StepState {
    // Wire step index -> output.content index.
    blocks: HashMap<u64, usize>,
    // Wire step index -> accumulated JSON string for streaming `arguments_delta`.
    arg_buffers: HashMap<u64, String>,
    // Final interaction status from `interaction.completed`.
    status: Option<String>,
}

impl StepState {
    fn new() -> Self {
        Self { blocks: HashMap::new(), arg_buffers: HashMap::new(), status: None }
    }

    fn handle(
        &mut self,
        event: Value,
        output: &mut AssistantMessage,
        model: &crate::model::Model,
        send: &mut dyn FnMut(StreamEvent),
    ) -> Result<bool, String> {
        let Some(event_type) = event["event_type"].as_str() else {
            return Ok(false);
        };
        match event_type {
            "step.start" => {
                let Some(wire_index) = event["index"].as_u64() else { return Ok(false) };
                let step = &event["step"];
                let content_index = output.content.len();
                match step["type"].as_str().unwrap_or_default() {
                    "thought" => {
                        let sig = step["signature"].as_str().filter(|s| !s.is_empty()).map(str::to_string);
                        output.content.push(Content::Thinking {
                            thinking: String::new(),
                            thinking_signature: sig,
                            redacted: None,
                            update: None,
                        });
                        self.blocks.insert(wire_index, content_index);
                        send(StreamEvent::ThinkingStart { index: content_index });
                    }
                    "model_output" => {
                        output.content.push(Content::Text { text: String::new(), text_signature: None });
                        self.blocks.insert(wire_index, content_index);
                        send(StreamEvent::TextStart { index: content_index });
                    }
                    "function_call" => {
                        let name = step["name"].as_str().unwrap_or_default().to_string();
                        let id = step["id"]
                            .as_str()
                            .filter(|s| !s.is_empty())
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("{name}_{}_{}", crate::clock::now_ms(), content_index));
                        let initial_args = step["arguments"].as_object().cloned().unwrap_or_default();
                        output.content.push(Content::ToolCall {
                            external: false,
                            id: id.clone(),
                            name: name.clone(),
                            arguments: initial_args,
                            namespace: None,
                            arguments_error: None,
                            thought_signature: None,
                        });
                        self.blocks.insert(wire_index, content_index);
                        self.arg_buffers.insert(wire_index, String::new());
                        send(StreamEvent::ToolCallStart { index: content_index, id, name });
                    }
                    _ => {}
                }
            }
            "step.delta" => {
                let Some(wire_index) = event["index"].as_u64() else { return Ok(false) };
                let Some(&content_index) = self.blocks.get(&wire_index) else { return Ok(false) };
                let delta = &event["delta"];
                let delta_type = delta["type"].as_str().unwrap_or_default();
                match (delta_type, &mut output.content[content_index]) {
                    ("text", Content::Text { text, .. }) => {
                        if let Some(chunk) = delta["text"].as_str().filter(|s| !s.is_empty()) {
                            text.push_str(chunk);
                            send(StreamEvent::TextDelta { index: content_index, delta: chunk.to_string() });
                        }
                    }
                    ("thought_summary", Content::Thinking { thinking, .. }) => {
                        let chunk = delta.pointer("/content/text").and_then(Value::as_str).unwrap_or_default();
                        if !chunk.is_empty() {
                            thinking.push_str(chunk);
                            send(StreamEvent::ThinkingDelta { index: content_index, delta: chunk.to_string() });
                        }
                    }
                    ("thought_signature", Content::Thinking { thinking_signature, .. }) => {
                        if let Some(sig) = delta["signature"].as_str().filter(|s| !s.is_empty()) {
                            thinking_signature.get_or_insert_with(String::new).push_str(sig);
                        }
                    }
                    ("arguments_delta", Content::ToolCall { .. }) => {
                        if let Some(chunk) = delta["arguments"].as_str().filter(|s| !s.is_empty()) {
                            if let Some(buf) = self.arg_buffers.get_mut(&wire_index) {
                                buf.push_str(chunk);
                            }
                            send(StreamEvent::ToolCallDelta { index: content_index, delta: chunk.to_string() });
                        }
                    }
                    _ => {}
                }
            }
            "step.stop" => {
                let Some(wire_index) = event["index"].as_u64() else { return Ok(false) };
                let Some(content_index) = self.blocks.remove(&wire_index) else { return Ok(false) };
                match &mut output.content[content_index] {
                    Content::Text { text, .. } => {
                        send(StreamEvent::TextEnd { index: content_index, content: text.clone() });
                    }
                    Content::Thinking { thinking, .. } => {
                        send(StreamEvent::ThinkingEnd { index: content_index, content: thinking.clone() });
                    }
                    Content::ToolCall { arguments, arguments_error, .. } => {
                        let raw = self.arg_buffers.remove(&wire_index).unwrap_or_default();
                        if !raw.trim().is_empty() {
                            match serde_json::from_str::<Value>(&raw) {
                                Ok(Value::Object(map)) => {
                                    *arguments = map;
                                    *arguments_error = None;
                                }
                                Ok(_) => {
                                    *arguments_error = Some("Tool call arguments must be a JSON object".into());
                                }
                                Err(error) => {
                                    *arguments_error = Some(format!("Invalid tool call JSON: {error}"));
                                }
                            }
                        }
                        send(StreamEvent::ToolCallEnd { index: content_index, tool_call: output.content[content_index].clone() });
                    }
                    Content::Image { .. } => {}
                }
            }
            "interaction.completed" => {
                let inter = &event["interaction"];
                if output.response_id.is_none() {
                    output.response_id = inter["id"].as_str().filter(|s| !s.is_empty()).map(str::to_string);
                }
                if let Some(usage) = inter.get("usage").filter(|v| v.is_object()) {
                    let cached = usage["total_cached_tokens"].as_u64().unwrap_or(0);
                    let thought = usage["total_thought_tokens"].as_u64().unwrap_or(0);
                    let input_total = usage["total_input_tokens"].as_u64().unwrap_or(0);
                    let output_total = usage["total_output_tokens"].as_u64().unwrap_or(0);
                    output.usage.cache_read = cached;
                    output.usage.input = input_total.saturating_sub(cached);
                    output.usage.reasoning = Some(thought);
                    output.usage.output = output_total + thought;
                    output.usage.total_tokens = usage["total_tokens"]
                        .as_u64()
                        .unwrap_or(output.usage.input + output.usage.output + output.usage.cache_read);
                    responses::calculate_cost(model, &mut output.usage);
                }
                let status = inter["status"].as_str().unwrap_or("failed").to_string();
                self.status = Some(status);
                return Ok(true);
            }
            "error" => {
                let message = event
                    .pointer("/error/message")
                    .and_then(Value::as_str)
                    .unwrap_or("Google Interactions stream error");
                return Err(message.to_string());
            }
            _ => {}
        }
        Ok(false)
    }
}

fn format_duration(seconds: u64) -> String {
    let total_minutes = seconds.div_ceil(60);
    let days = total_minutes / 1440;
    let hours = (total_minutes % 1440) / 60;
    let minutes = total_minutes % 60;
    if days > 0 {
        format!("{days}d {hours}h")
    } else if hours > 0 {
        format!("{hours}h {minutes}m")
    } else {
        format!("{minutes}m")
    }
}

// Classify non-2xx responses matching pi's google-interactions-errors.ts so monthly allowance and
// not-on-plan 429s fail immediately instead of triggering agent retry loops.
fn classify_error(status: u16, retry_after: Option<u64>, body: &str, model_id: &str) -> String {
    let trimmed = body.trim();
    let json_text = if trimmed.starts_with('{') || trimmed.starts_with('[') {
        Some(trimmed)
    } else {
        trimmed.lines().find_map(|line| line.strip_prefix("data:").map(str::trim))
    };
    let parsed = json_text.and_then(|s| serde_json::from_str::<Value>(s).ok());
    let first = match &parsed {
        Some(Value::Array(arr)) => arr.first(),
        Some(other) => Some(other),
        None => None,
    };
    let error = first.and_then(|v| v.get("error"));
    let message = error
        .and_then(|e| e.get("message"))
        .and_then(Value::as_str)
        .unwrap_or(trimmed);
    let details = error.and_then(|e| e.get("details")).and_then(Value::as_array);
    let reason = details.into_iter().flatten().find_map(|d| {
        d["@type"].as_str().filter(|t| t.ends_with("google.rpc.ErrorInfo"))?;
        d["reason"].as_str()
    });
    let violations: Vec<&Value> = details
        .into_iter()
        .flatten()
        .filter(|d| d["@type"].as_str().is_some_and(|t| t.ends_with("google.rpc.QuotaFailure")))
        .filter_map(|d| d["violations"].as_array())
        .flatten()
        .collect();
    let is_allowance_quota = |v: &&Value| {
        v["quotaId"]
            .as_str()
            .is_some_and(|q| q.contains("Month") || q.contains("Per30Days") || q.contains("Week") || q.contains("PerDay"))
    };
    let violation = violations.iter().find(|v| is_allowance_quota(v)).or_else(|| violations.first());
    let quota_allowance = violation.is_some_and(is_allowance_quota);
    let quota_limit = violation.and_then(|v| match &v["quotaValue"] {
        Value::Number(n) => n.as_u64(),
        Value::String(s) => s.trim().parse::<u64>().ok(),
        _ => None,
    });

    let lower = message.to_lowercase();
    let hint: Option<String> = if status == 429 {
        let allowance_msg = lower.contains("reached your monthly") || lower.contains("reached today's");
        let upgrade_only = message.contains("Please upgrade your tier")
            && !message.contains("Please retry in")
            && retry_after.is_none();
        if !allowance_msg && (quota_limit == Some(0) || upgrade_only) {
            Some(format!("{model_id} is not available on the Google AI Ultra plan. Choose another model."))
        } else if allowance_msg || quota_allowance || retry_after.is_some_and(|s| s >= MIN_RESET_SECONDS) {
            let resets_in = retry_after.filter(|s| *s >= MIN_RESET_SECONDS).map(format_duration);
            if allowance_msg {
                let mut parts = Vec::new();
                if let Some(r) = resets_in {
                    parts.push(format!("Resets in {r}."));
                }
                parts.push(format!("Learn more: {GUIDE_URL}"));
                Some(parts.join(" "))
            } else {
                let reset_part = resets_in.map_or(String::new(), |r| format!(" (resets in {r})"));
                Some(format!("Monthly Google AI Ultra allowance reached{reset_part}. Learn more: {GUIDE_URL}"))
            }
        } else {
            None
        }
    } else if status == 400
        && (lower.contains("not supported for per-user quota")
            || lower.contains("isn't supported for this request")
            || lower.contains("aren't supported for this request"))
    {
        Some(format!("{model_id} is not available on the Google AI Ultra plan. Choose another model."))
    } else if status == 401
        || (status == 403
            && (reason == Some("ACCESS_TOKEN_SCOPE_INSUFFICIENT") || lower.contains("insufficient authentication scopes")))
    {
        Some(format!("Run `pi auth login {PROVIDER}` to sign in again."))
    } else if status == 402 || status == 403 {
        Some(format!("Your Google account does not have an eligible Google AI Ultra plan ({UPGRADE_URL})."))
    } else {
        None
    };

    match hint {
        Some(hint) => format!("{status} {message} {hint}").trim().to_string(),
        None => format!("{status} {message}").trim().to_string(),
    }
}

pub async fn stream(request: &Request<'_>, events: &mpsc::UnboundedSender<StreamEvent>) -> AssistantMessage {
    let mut output = new_output(request.model, API);
    let mut send = |event| {
        let _ = events.send(event);
    };
    let result = super::abortable(request, async {
        let body = build_body(request)?;
        let url = format!("{}/interactions:createPerUserQuota", request.model.base_url.trim_end_matches('/'));
        request.credential.check_origin(&url)?;
        let mut http = http_client()
            .build()
            .map_err(http_error)?
            .post(&url)
            .header("content-type", "application/json")
            .header("accept", "text/event-stream")
            .header("Authorization", format!("Bearer {}", request.credential.key));
        for (name, value) in request.model.headers.iter().flatten() {
            http = http.header(name, value);
        }
        let response = tokio::time::timeout(HEADER_TIMEOUT, http.body(body.to_string()).send())
            .await
            .map_err(|_| format!("{} API error: response headers timed out after {} s", request.model.provider, HEADER_TIMEOUT.as_secs()))?
            .map_err(|error| format!("{} API error: {}", request.model.provider, http_error(error)))?;
        let status = response.status();
        if !status.is_success() {
            let retry_after = response
                .headers()
                .get("retry-after")
                .and_then(|v| v.to_str().ok()?.trim().parse::<u64>().ok());
            let text = response.text().await.unwrap_or_default();
            return Err(classify_error(status.as_u16(), retry_after, &text, &request.model.id));
        }

        send(StreamEvent::Start);
        let mut state = StepState::new();
        sse::read_events(response, BODY_IDLE_TIMEOUT, "Google", |event| {
            state.handle(event, &mut output, request.model, &mut send)
        })
        .await?;

        let Some(final_status) = state.status else {
            return Err("Google stream ended before interaction.completed".into());
        };
        output.raw_stop_reason = Some(final_status.clone());
        output.stop_reason = match final_status.as_str() {
            "completed" => StopReason::Stop,
            "requires_action" => StopReason::ToolUse,
            "incomplete" => StopReason::Length,
            other => return Err(format!("Interaction ended with status {other}")),
        };
        Ok(())
    })
    .await;
    super::settle(request, &mut output, result);
    output
}

// Resolve `pi`'s auth directory (`$PI_CODING_AGENT_DIR`, default `~/.pi/agent`).
pub fn pi_agent_dir() -> PathBuf {
    std::env::var_os("PI_CODING_AGENT_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| crate::config::home().join(".pi").join("agent"))
}

// Read-only lookup in `pi`'s auth.json, falling back to `pi auth print-bearer-token` only when
// the access token is missing or nearing expiry (so `pi` runs its own DPoP refresh).
pub async fn bearer_from_pi(
    provider: &str,
    config: Option<&ProviderConfig>,
    pi_dir: &Path,
    refresh_margin_ms: i64,
) -> Result<Option<(String, String)>, String> {
    let auth_file = pi_dir.join("auth.json");
    let entries = crate::config::read_json_object(&auth_file)?;
    let Some(entry) = entries.get(provider) else {
        return Ok(None);
    };
    if let Some(access) = entry.get("access").and_then(Value::as_str).filter(|s| !s.is_empty())
        && let Some(expires) = entry.get("expires").and_then(Value::as_i64)
        && expires - crate::clock::now_ms() > refresh_margin_ms
    {
        return Ok(Some((access.to_string(), format!("{} (pi)", auth_file.display()))));
    }
    let settings = Settings::load(&crate::config::agent_dir(), None);
    let min_expiry = format!("{}s", (refresh_margin_ms / 1000).max(60));
    let token = run_pi_command(
        config,
        &settings,
        &["auth", "print-bearer-token", "--provider", provider, "--min-expiry", &min_expiry],
    )
    .await
    .map_err(|error| format!("Could not refresh {provider} token via pi: {error}"))?;
    if token.is_empty() {
        return Err(format!("pi returned an empty bearer token for {provider}; run `pi auth login {provider}`"));
    }
    Ok(Some((token, format!("pi auth print-bearer-token ({})", auth_file.display()))))
}
