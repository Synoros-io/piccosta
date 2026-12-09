// How many tokens a conversation holds: the last response's reported usage, plus an estimate for
// everything after it.
//
// Based on pi 1.4.0 (MIT, see LICENSE.md): packages/ai/src/utils/estimate.ts. Used to keep a
// request's output limit inside the context window, and by compaction to decide when to summarize.
// Lengths count UTF-16 code units, as JavaScript's `.length` does, so thresholds land where pi's do.

use super::transcript;
use crate::message::{Content, Message, StopReason, TextOrBlocks, Usage};
use crate::model::Model;

// pi's rule of thumb for characters per token, and what one image counts as (estimate.ts:15-16).
pub(crate) const CHARS_PER_TOKEN: f64 = 3.5;
const ESTIMATED_IMAGE_CHARS: usize = 4800;

// The context size a response reported: its total, or the sum of its parts when there's no total.
pub fn context_tokens(usage: &Usage) -> u64 {
    if let Some(used) = usage.reported.as_ref().and_then(|reported| reported["used"].as_u64()) { return used; }
    if usage.total_tokens > 0 {
        usage.total_tokens
    } else {
        usage.input + usage.output + usage.cache_read + usage.cache_write
    }
}

fn tokens_for_chars(chars: usize) -> u64 {
    (chars as f64 / CHARS_PER_TOKEN).ceil() as u64
}

fn text_and_image_chars(blocks: &[Content]) -> usize {
    blocks
        .iter()
        .map(|block| match block {
            Content::Text { text, .. } => crate::js::utf16_len(text),
            _ => ESTIMATED_IMAGE_CHARS,
        })
        .sum()
}

// The estimated tokens of one message (estimate.ts:46-68).
pub fn message_tokens(message: &Message) -> u64 {
    match message {
        Message::System(system) => {
            let tools = |list: Option<String>| list.map(|json| tokens_for_chars(crate::js::utf16_len(&json))).unwrap_or(0);
            tokens_for_chars(crate::js::utf16_len(&transcript::system_message_text(system)))
                + tools(system.tools_added.as_ref().filter(|list| !list.is_empty()).and_then(|list| serde_json::to_string(list).ok()))
                + tools(system.tools_removed.as_ref().filter(|list| !list.is_empty()).and_then(|list| serde_json::to_string(list).ok()))
        }
        Message::User(user) => match &user.content {
            TextOrBlocks::Text(text) => tokens_for_chars(crate::js::utf16_len(text)),
            TextOrBlocks::Blocks(blocks) => tokens_for_chars(text_and_image_chars(blocks)),
        },
        Message::ToolResult(result) => tokens_for_chars(text_and_image_chars(&result.content)),
        Message::Assistant(assistant) => {
            let chars: usize = assistant
                .content
                .iter()
                .map(|block| match block {
                    Content::Text { text, .. } => crate::js::utf16_len(text),
                    Content::Thinking { thinking, .. } => crate::js::utf16_len(thinking),
                    Content::ToolCall { name, arguments, .. } => {
                        crate::js::utf16_len(name) + crate::js::utf16_len(&serde_json::Value::Object(arguments.clone()).to_string())
                    }
                    Content::Image { .. } => 0,
                })
                .sum();
            tokens_for_chars(chars)
        }
    }
}

// The complete request's estimated input, with the same system/tool replay its API uses.
// Input: model and messages, including any summary prompt. Output: tokens at pi's request-size
// rate. Folded tools count once; replaced sections and removed tools don't survive folding.
pub fn request_tokens(model: &Model, messages: &[Message]) -> u64 {
    let updates = matches!(model.api.as_str(), "openai-completions" | "openai-responses" | "openai-codex-responses") && model.compat_flag("supportsMidConvoSystemMessages");
    let support = match model.api.as_str() {
        "openai-completions" if updates && model.compat_flag("supportsMidConvoToolAdditions") => transcript::ToolSupport::Additions,
        "openai-responses" | "openai-codex-responses" => super::responses::tool_support(model),
        _ => transcript::ToolSupport::None,
    };
    let mut resolved = transcript::resolve_transcript(messages, updates);
    let (tools, folded) = transcript::request_tools(&resolved, support);
    let mut tokens = if tools.is_empty() { 0 } else { tokens_for_chars(crate::js::utf16_len(&serde_json::to_string(&tools).unwrap_or_default())) };
    let mut system_index = 0;
    for (index, message) in resolved.iter_mut().enumerate() {
        if let Message::System(system) = message {
            system.content = TextOrBlocks::Text(if index == 0 { transcript::system_message_text(system) } else { transcript::render_system_message_update(system) });
            system.sections = None;
            if system_index < folded {
                system.tools_added = None;
                system.tools_removed = None;
            }
            system_index += 1;
        }
        tokens += message_tokens(message);
    }
    tokens
}

fn timestamp_of(message: &Message) -> i64 {
    match message {
        Message::System(system) => system.timestamp,
        Message::User(user) => user.timestamp,
        Message::Assistant(assistant) => assistant.timestamp,
        Message::ToolResult(result) => result.timestamp,
    }
}

// The estimated context size (estimate.ts:96-110): the latest usable reported usage plus estimates
// for the messages after it, or all estimates when no response reported usage. A response's usage
// stops applying once an earlier-dated message (a compaction summary, say) was put ahead of it.
pub fn context_estimate(messages: &[Message]) -> u64 {
    match reported(messages) {
        Some((tokens, index)) => tokens + after_count(messages, index),
        None => messages.iter().map(message_tokens).sum(),
    }
}

// The estimate of what came after the reply at `index`, whose count is the context's size then.
// An external agent (ACP) keeps its own context, and its count already covers every step and result
// of its turn, which the session holds after that reply (a turn saved before its steps were kept
// as they ended has all of them there). Only a user message it hasn't been sent adds to it.
fn after_count(messages: &[Message], index: usize) -> u64 {
    let external = matches!(&messages[index], Message::Assistant(reply) if super::is_external_agent(&reply.api));
    messages[index + 1..].iter().filter(|message| !external || matches!(message, Message::User(_))).map(message_tokens).sum()
}

// The latest usable reported usage and where it is (context_estimate says which apply).
fn reported(messages: &[Message]) -> Option<(u64, usize)> {
    let mut latest_prefix_timestamp = i64::MIN;
    let mut usage_at: Option<(u64, usize)> = None;
    for (index, message) in messages.iter().enumerate() {
        if let Message::Assistant(assistant) = message {
            let applies = assistant.timestamp >= latest_prefix_timestamp;
            let usable = !matches!(assistant.stop_reason, StopReason::Aborted | StopReason::Error);
            let tokens = context_tokens(&assistant.usage);
            if applies && usable && tokens > 0 {
                usage_at = Some((tokens, index));
            }
        }
        latest_prefix_timestamp = latest_prefix_timestamp.max(timestamp_of(message));
    }
    usage_at
}

// A whole request's size as compaction's trigger measures the context (context_estimate): the
// model's own count of what it was last sent, which covers its tools and system text, plus
// estimates for what came after; with no count to go on, the estimate of all of it
// (request_tokens). Estimating it all at CHARS_PER_TOKEN put a request the model had counted at
// 232,587 tokens at 324,050 (slci compaction-test full1, f207-stock-1), past a window it fit.
pub fn request_estimate(model: &Model, messages: &[Message]) -> u64 {
    match reported(messages) {
        Some((tokens, index)) => tokens + after_count(messages, index),
        None => request_tokens(model, messages),
    }
}

// Room left for output: the model's maximum, cut to what fits in the context window after the
// conversation and a safety margin (simple-options.ts:15-22).
pub fn max_output_tokens(context_window: u64, max_tokens: u64, messages: &[Message]) -> u64 {
    const CONTEXT_SAFETY_TOKENS: i64 = 4096;
    if context_window == 0 {
        return max_tokens.max(1);
    }
    let available = context_window as i64 - context_estimate(messages) as i64 - CONTEXT_SAFETY_TOKENS;
    max_tokens.min(available.max(1) as u64)
}
