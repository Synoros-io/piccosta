// Tier 1 keep-by-default context pruning (before Tier 2 full checkpoint compaction):
//
// - Invariant: user messages, assistant replies, system/compaction entries, and small/medium tool
//   results (< min_tokens) are kept verbatim by default. Only completed large tool results older
//   than the `protect_turns` newest complete groups are eligible.
// - `Auto`: deterministic threshold-batched head+tail trim of eligible text-only tool results.
// - `Curate`: background breakpoint fork off the warm cached prefix where the model itself picks
//   which eligible large tool results to `drop` or compress into verbatim `notes`; omitted handles
//   stay verbatim. Applied in one batch only after in-memory preview confirms the post-prune size
//   clears the low-water mark (< 85% of effective threshold with >= 10% net saving).

use crate::compaction;
use crate::config::CompactionPruneSettings;
use crate::message::{AgentMessage, Content, InputOrigin, TextOrBlocks, ToolResultMessage, UserMessage};
use crate::session::{ContextReplacement, ProjectedEntry, SessionEntry};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};

pub const RECORD_TYPE: &str = "piccosta-prune";
pub const DIAG_TYPE: &str = "piccosta-prune-diag";
pub const CURATE_USAGE_KIND: &str = "prune-curate";
const MAX_CANDIDATES: usize = 150;
const MAX_GROUPS: usize = 400;
const MAX_RECORD_ITEMS: usize = 24;
const RECORD_NOTE_PREVIEW_CHARS: usize = 140;
const ARG_PREVIEW_CHARS: usize = 72;
const EXCERPT_CHARS: usize = 96;
const GROUP_TEXT_PREVIEW_CHARS: usize = 80;
// Per-chapter note cap for Span/Phase Condensing (4,000 chars ~ 1k tokens) so dense multi-file
// specs and exact function signatures survive intact without truncation.
const SPAN_NOTE_MIN_CAP_CHARS: usize = 4_000;
// Maximum recent-tail tokens protected from Tier 1 pruning/condensing (provenance: aligns with
// compaction.keep_recent_tokens = 20_000). Small normal turns still protect up to `protect_turns`
// full steps verbatim, while huge 45k-token file-dump turns stop locking ~95k behind a prefix edit
// (which otherwise doubles prefix-breaking resets and forces 3x uncached re-prefill).
const PROTECT_TAIL_MAX_TOKENS: u64 = 20_000;
// Require a meaningful batched reduction (< 80% low-water and >= 20% net saving) so Tier 1 never
// busts the prompt cache for small nibbles that quickly re-trigger another cold write.
const LOW_WATER_SHARE: f64 = 0.80;
const MIN_SAVING_SHARE: f64 = 0.20;
const ALREADY_PRUNED_PREFIX: &str = "[pruned";
const ALREADY_CONDENSED_PREFIX: &str = "[condensed";
const CONDENSED_ACK_TEXT: &str = "Acknowledged. Continuing from the condensed state above.";
// Minimum older units needed to offer span condensing even when single tool results are small.
pub const MIN_CONDENSE_GROUPS: usize = 3;
// Minimum serialized size for an old ToolCall's arguments (e.g. a large python script or write
// payload) before Tier 1 trims its bulky body while preserving call id, name, and schema shape.
const TOOLCALL_PRUNE_MIN_CHARS: usize = 4_800;
const TOOLCALL_FIELD_MIN_CHARS: usize = 3_200;
const TOOLCALL_MIN_SAVED_CHARS: usize = 2_000;

#[derive(Debug, Clone)]
pub struct Candidate {
    pub handle: String,
    pub entry_id: String,
    pub owner_assistant_id: String,
    pub tool_name: String,
    pub arg_summary: String,
    pub est_tokens: u64,
    pub content_hash: String,
    pub text_only: bool,
    pub text_body: String,
    pub excerpt: String,
}

#[derive(Debug, Clone)]
pub struct PlannedEdit {
    pub entry_id: String,
    pub owner_assistant_id: String,
    pub expected_hash: String,
    pub replacement_text: String,
    pub is_note: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnitKind {
    User,
    Step,
}

#[derive(Debug, Clone)]
pub struct TurnGroup {
    pub handle: String,
    pub kind: UnitKind,
    pub segment_id: usize,
    pub entry_id: String,
    pub content_hash: String,
    pub tool_result_entry_ids: Vec<String>,
    pub est_tokens: u64,
    pub summary: String,
    pub already_condensed: bool,
    // False for Error/Aborted Assistant turns (which `transform.rs` drops on replay), so they can
    // be omitted inside a span but must never serve as a condensed anchor or ack turn.
    pub playable: bool,
    // True when the surviving entry immediately after this unit in the projection is a playable
    // Assistant with non-thinking content that will actually emit a wire turn even if `prefix_altered`.
    pub next_is_assistant: bool,
}

#[derive(Debug, Clone)]
pub struct ParsedSpan {
    pub from: String,
    pub to: String,
    pub note: String,
}

#[derive(Debug, Clone)]
pub struct PlannedSpan {
    pub from_handle: String,
    pub to_handle: String,
    pub anchor_kind: UnitKind,
    pub anchor_entry_id: String,
    pub anchor_expected_hash: String,
    // Optional Assistant entry kept as a 10-token ack when a User-anchored span ends before a User.
    pub ack_assistant_id: Option<String>,
    pub omit_tool_result_ids: Vec<String>,
    pub omit_other_ids: Vec<String>,
    pub note: String,
    pub step_count: usize,
    pub user_count: usize,
    pub est_tokens_before: u64,
}

#[derive(Debug, Clone, Default)]
pub struct PlannedBatch {
    pub spans: Vec<PlannedSpan>,
    pub edits: Vec<PlannedEdit>,
}

impl PlannedBatch {
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty() && self.edits.is_empty()
    }
}

#[derive(Debug, Clone)]
pub struct PreviewCommit {
    pub edits: Vec<(String, Option<ContextReplacement>)>,
    pub before_tokens: u64,
    pub after_tokens: u64,
    pub condensed_spans: usize,
    pub condensed_steps: usize,
    pub dropped: usize,
    pub noted: usize,
    pub tool_calls_trimmed: usize,
    pub items: Vec<String>,
}

// Human-readable multi-line summary of a `RECORD_TYPE` custom entry for the TUI: line 1 shows
// counts and token savings while collapsed; following lines list curated notes and trimmed calls
// when expanded with ctrl+o.
pub fn summary_text(data: &Value) -> String {
    let source = data.get("source").and_then(Value::as_str).unwrap_or("prune");
    let spans = data.get("condensedSpans").and_then(Value::as_u64).unwrap_or(0);
    let steps = data.get("condensedSteps").and_then(Value::as_u64).unwrap_or(0);
    let dropped = data.get("dropped").and_then(Value::as_u64).unwrap_or(0);
    let noted = data.get("noted").and_then(Value::as_u64).unwrap_or(0);
    let calls = data.get("toolCallsTrimmed").and_then(Value::as_u64).unwrap_or(0);
    let before = data.get("tokensBefore").and_then(Value::as_u64).unwrap_or(0);
    let after = data.get("tokensAfter").and_then(Value::as_u64).unwrap_or(0);
    let mut parts = Vec::new();
    if spans > 0 {
        parts.push(format!("{spans} phase{} condensed ({steps} turns)", if spans == 1 { "" } else { "s" }));
    }
    if dropped > 0 { parts.push(format!("{dropped} trimmed")); }
    if noted > 0 { parts.push(format!("{noted} curated")); }
    if calls > 0 { parts.push(format!("{calls} calls compacted")); }
    let counts = if parts.is_empty() { "0 trimmed".to_string() } else { parts.join(", ") };
    let mut lines = vec![format!(
        "Pruned ({source}): {counts} ({} → {} tokens)",
        crate::cache::tokens(before),
        crate::cache::tokens(after),
    )];
    if let Some(items) = data.get("items").and_then(Value::as_array) {
        for item in items.iter().take(MAX_RECORD_ITEMS + 1) {
            if let Some(text) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                lines.push(format!("  {text}"));
            }
        }
    }
    lines.join("\n")
}

#[derive(Debug, Clone)]
pub enum PreviewOutcome {
    Commit(PreviewCommit),
    Insufficient { before_tokens: u64, after_tokens: u64 },
}

#[derive(Debug, Clone)]
pub struct ParsedCurate {
    pub condense: Vec<ParsedSpan>,
    pub drop: Vec<String>,
    pub notes: HashMap<String, String>,
}

// Whether a provider API supports warm-cache at-threshold curation (including `agy-stream`, which
// runs warm sync curation on `--conversation <old_id>` right before rotating).
pub fn supports_curate(api: &str) -> bool {
    matches!(
        api,
        "openai-codex-responses"
            | "openai-responses"
            | "openai-completions"
            | "anthropic-messages"
            | "google-generative-ai"
            | crate::provider::google_interactions::API
            | crate::provider::agy::API
    )
}

// Native stateless HTTP providers run warm `curate-bg` concurrently in the background right
// after a turn ends (zero user-facing latency while the user reads/types). `agy-stream` holds a
// single-process `--conversation` lock so it runs warm sync at threshold instead.
pub fn supports_background_curate(api: &str) -> bool {
    supports_curate(api) && api != crate::provider::agy::API
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let mut out: String = text.chars().take(max_chars).collect();
    if text.chars().count() > max_chars {
        out.push_str("...");
    }
    out
}

fn tail_chars(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars {
        return text.to_string();
    }
    text.chars().skip(total - max_chars).collect()
}

fn compact_line(text: &str, max_chars: usize) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    truncate_chars(&collapsed, max_chars)
}

fn content_hash(result: &ToolResultMessage) -> String {
    let raw = serde_json::to_vec(&result.content).unwrap_or_default();
    sha256_hex(&raw)
}

fn tool_result_text(result: &ToolResultMessage) -> (bool, String) {
    let mut text_only = !result.content.is_empty();
    let mut parts = Vec::new();
    for block in &result.content {
        match block {
            Content::Text { text, .. } => parts.push(text.as_str()),
            _ => text_only = false,
        }
    }
    (text_only, parts.join("\n"))
}

fn arg_summary_for(arguments: &serde_json::Map<String, Value>) -> String {
    for key in ["path", "command", "query", "url", "action", "code"] {
        if let Some(value) = arguments.get(key).and_then(Value::as_str) {
            return compact_line(value, ARG_PREVIEW_CHARS);
        }
    }
    compact_line(&Value::Object(arguments.clone()).to_string(), ARG_PREVIEW_CHARS)
}

struct CompleteGroup {
    assistant_id: String,
    results: Vec<Candidate>,
}

// Collect eligible large ToolResult entries bound to their owning assistant group, protecting the
// `settings.protect_turns` newest complete groups. Only completed groups (every call has a result,
// or followed by another non-result entry) are counted as complete; an in-flight group is excluded.
pub fn eligible_candidates(projection: &[ProjectedEntry<'_>], settings: CompactionPruneSettings) -> Vec<Candidate> {
    let mut groups: Vec<CompleteGroup> = Vec::new();
    let mut active_owner: Option<(usize, HashMap<String, (String, String)>)> = None;

    for projected in projection {
        if projected.messages.is_empty() {
            continue;
        }
        for message in &projected.messages {
            match message {
                AgentMessage::Assistant(assistant) => {
                    let mut calls = HashMap::new();
                    for block in &assistant.content {
                        if let Content::ToolCall { id, name, arguments, .. } = block {
                            calls.insert(id.clone(), (name.clone(), arg_summary_for(arguments)));
                        }
                    }
                    let idx = groups.len();
                    groups.push(CompleteGroup { assistant_id: projected.source.id().to_string(), results: Vec::new() });
                    active_owner = (!calls.is_empty()).then_some((idx, calls));
                }
                AgentMessage::ToolResult(result) => {
                    let Some((group_idx, calls)) = active_owner.as_ref() else { continue };
                    let Some((tool_name, arg_summary)) = calls.get(&result.tool_call_id) else { continue };
                    let est_tokens = compaction::estimate_tokens(message);
                    if est_tokens < settings.min_tokens {
                        continue;
                    }
                    let (text_only, text_body) = tool_result_text(result);
                    if text_body.trim_start().starts_with(ALREADY_PRUNED_PREFIX) {
                        continue;
                    }
                    let excerpt = compact_line(&text_body, EXCERPT_CHARS);
                    let group = &mut groups[*group_idx];
                    let owner_assistant_id = group.assistant_id.clone();
                    group.results.push(Candidate {
                        handle: String::new(),
                        entry_id: projected.source.id().to_string(),
                        owner_assistant_id,
                        tool_name: tool_name.clone(),
                        arg_summary: arg_summary.clone(),
                        est_tokens,
                        content_hash: content_hash(result),
                        text_only,
                        text_body,
                        excerpt,
                    });
                }
                AgentMessage::Custom(custom) if custom.custom_type != crate::intent_review::RECORD => {
                    active_owner = None;
                    let est_tokens = compaction::estimate_tokens(message);
                    if est_tokens < settings.min_tokens {
                        continue;
                    }
                    let txt = custom.content.text();
                    let trimmed = txt.trim_start();
                    if trimmed.starts_with(ALREADY_PRUNED_PREFIX) || trimmed.starts_with(ALREADY_CONDENSED_PREFIX) {
                        continue;
                    }
                    let text_only = match &custom.content {
                        TextOrBlocks::Text(_) => true,
                        TextOrBlocks::Blocks(blocks) => blocks.iter().all(|b| matches!(b, Content::Text { .. })),
                    };
                    let excerpt = compact_line(&txt, EXCERPT_CHARS);
                    // Put bulky harness notices (`longcmd` job dumps, etc.) into their own group
                    // with empty `owner_assistant_id` so `curate` and `auto` can drop or note them
                    // individually even when stranded between locked `[condensed]` chapters.
                    groups.push(CompleteGroup {
                        assistant_id: String::new(),
                        results: vec![Candidate {
                            handle: String::new(),
                            entry_id: projected.source.id().to_string(),
                            owner_assistant_id: String::new(),
                            tool_name: custom.custom_type.clone(),
                            arg_summary: "notice".into(),
                            est_tokens,
                            content_hash: custom_hash(custom),
                            text_only,
                            text_body: txt,
                            excerpt,
                        }],
                    });
                }
                _ => {
                    active_owner = None;
                }
            }
        }
    }

    // If the newest projected message is an unread ToolResult (mid-turn pre-send curation before
    // the foreground assistant has seen the tool output), always keep that newest group verbatim.
    let last_is_unread = projection
        .iter()
        .rev()
        .flat_map(|p| p.messages.iter().rev())
        .find(|m| !matches!(m, AgentMessage::System(_)) && !matches!(m, AgentMessage::Custom(c) if c.custom_type == crate::intent_review::RECORD))
        .is_some_and(|m| matches!(m, AgentMessage::ToolResult(_) | AgentMessage::Custom(_)));
    let min_protected = usize::from(last_is_unread && settings.protect_turns > 0);
    // Protect up to `settings.protect_turns` newest groups, capped at `PROTECT_TAIL_MAX_TOKENS`
    // so massive completed file-read turns don't lock ~95k of stale bulk behind a prefix edit.
    let mut protected_count = 0usize;
    let mut protected_tokens = 0u64;
    for group in groups.iter().rev().take(settings.protect_turns) {
        let g_tok: u64 = group.results.iter().map(|c| c.est_tokens).sum();
        if protected_count >= min_protected && protected_tokens.saturating_add(g_tok) > PROTECT_TAIL_MAX_TOKENS {
            break;
        }
        protected_tokens = protected_tokens.saturating_add(g_tok);
        protected_count += 1;
    }
    let eligible_groups = groups.len().saturating_sub(protected_count);
    let mut out: Vec<Candidate> = groups
        .into_iter()
        .take(eligible_groups)
        .flat_map(|group| group.results)
        .collect();
    // Cap manifest size while keeping the largest/oldest items in chronological order.
    if out.len() > MAX_CANDIDATES {
        let mut by_size: Vec<(usize, u64)> = out.iter().enumerate().map(|(i, c)| (i, c.est_tokens)).collect();
        by_size.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let keep: HashSet<usize> = by_size.into_iter().take(MAX_CANDIDATES).map(|(i, _)| i).collect();
        out = out.into_iter().enumerate().filter(|(i, _)| keep.contains(i)).map(|(_, c)| c).collect();
    }
    for (idx, candidate) in out.iter_mut().enumerate() {
        candidate.handle = format!("c{}", idx + 1);
    }
    out
}

// Trim bulky text payloads inside built-in `python`, `write`, and `edit` ToolCalls while
// preserving call id, tool name, file path, and JSON schema shape. Uses metadata-only stubs (no
// raw code/content excerpts) so secrets in old scripts are never copied into new journal entries
// or TUI summaries, and never mutates arbitrary plugin/MCP tool arguments.
fn trim_toolcall_arguments(
    name: &str,
    arguments: &serde_json::Map<String, Value>,
) -> Option<(serde_json::Map<String, Value>, usize)> {
    if !matches!(name, "python" | "write" | "edit" | "write_file" | "edit_file") {
        return None;
    }
    let raw_len = serde_json::to_string(arguments).ok()?.len();
    if raw_len < TOOLCALL_PRUNE_MIN_CHARS {
        return None;
    }
    let mut next = arguments.clone();
    let mut changed = false;
    let stub = |key: &str, char_len: usize| {
        format!("{ALREADY_PRUNED_PREFIX} {name}.{key} ({char_len} chars, ~{} tok)]", crate::cache::tokens((char_len / 4) as u64))
    };
    match name {
        "python" => {
            if let Some(val) = next.get("code").and_then(Value::as_str)
                && val.len() >= TOOLCALL_FIELD_MIN_CHARS
                && !val.trim_start().starts_with(ALREADY_PRUNED_PREFIX)
            {
                let len = val.len();
                next.insert("code".into(), Value::String(stub("code", len)));
                changed = true;
            }
        }
        "write" | "write_file" => {
            for field in ["content", "CodeContent", "text"] {
                if let Some(val) = next.get(field).and_then(Value::as_str)
                    && val.len() >= TOOLCALL_FIELD_MIN_CHARS
                    && !val.trim_start().starts_with(ALREADY_PRUNED_PREFIX)
                {
                    let len = val.len();
                    next.insert(field.into(), Value::String(stub(field, len)));
                    changed = true;
                }
            }
        }
        "edit" | "edit_file" => {
            for field in ["oldText", "newText", "old_str", "new_str", "TargetContent", "ReplacementContent"] {
                if let Some(val) = next.get(field).and_then(Value::as_str)
                    && val.len() >= TOOLCALL_FIELD_MIN_CHARS
                    && !val.trim_start().starts_with(ALREADY_PRUNED_PREFIX)
                {
                    let len = val.len();
                    next.insert(field.into(), Value::String(stub(field, len)));
                    changed = true;
                }
            }
            if let Some(edits) = next.get_mut("edits").and_then(Value::as_array_mut) {
                for item in edits.iter_mut() {
                    if let Some(obj) = item.as_object_mut() {
                        for field in ["oldText", "newText"] {
                            if let Some(val) = obj.get(field).and_then(Value::as_str)
                                && val.len() >= TOOLCALL_FIELD_MIN_CHARS
                                && !val.trim_start().starts_with(ALREADY_PRUNED_PREFIX)
                            {
                                let len = val.len();
                                obj.insert(field.into(), Value::String(stub(field, len)));
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
        _ => return None,
    }
    if !changed {
        return None;
    }
    let new_len = serde_json::to_string(&next).ok()?.len();
    let saved = raw_len.saturating_sub(new_len);
    (saved >= TOOLCALL_MIN_SAVED_CHARS).then_some((next, saved))
}

struct BulkyToolCallEdit {
    entry_id: String,
    new_content: Vec<Content>,
    trimmed_calls: usize,
    saved_est_tokens: u64,
    summary_items: Vec<String>,
}

// Plan deterministic trims for bulky ToolCall arguments in completed assistant entries older than
// `settings.protect_turns` (e.g. 50 KB python scripts or write payloads already executed on disk).
fn plan_bulky_toolcall_edits(projection: &[ProjectedEntry<'_>], settings: CompactionPruneSettings) -> Vec<BulkyToolCallEdit> {
    let mut assistant_entries: Vec<(&str, &crate::message::AssistantMessage)> = Vec::new();
    for projected in projection {
        for message in &projected.messages {
            if let AgentMessage::Assistant(assistant) = message {
                assistant_entries.push((projected.source.id(), assistant));
            }
        }
    }
    let eligible_count = assistant_entries.len().saturating_sub(settings.protect_turns);
    let mut out = Vec::new();
    for (entry_id, assistant) in assistant_entries.into_iter().take(eligible_count) {
        let mut new_content = assistant.content.clone();
        let mut trimmed_calls = 0usize;
        let mut saved_chars = 0usize;
        let mut summary_items = Vec::new();
        for block in &mut new_content {
            if let Content::ToolCall { name, arguments, thought_signature, .. } = block
                && let Some((trimmed, saved)) = trim_toolcall_arguments(name, arguments)
            {
                let label = arguments
                    .get("path")
                    .and_then(Value::as_str)
                    .map(|p| format!("{name} {p}"))
                    .unwrap_or_else(|| name.clone());
                *arguments = trimmed;
                *thought_signature = None;
                trimmed_calls += 1;
                saved_chars += saved;
                summary_items.push(format!(
                    "compacted call [{label}, ~{} tok]",
                    crate::cache::tokens((saved / 4) as u64),
                ));
            }
        }
        if trimmed_calls > 0 {
            out.push(BulkyToolCallEdit {
                entry_id: entry_id.to_string(),
                new_content,
                trimmed_calls,
                saved_est_tokens: (saved_chars / 4) as u64,
                summary_items,
            });
        }
    }
    out
}

// Estimated tokens recoverable by trimming bulky old ToolCall arguments (outside `protect_turns`).
pub fn eligible_toolcall_tokens(projection: &[ProjectedEntry<'_>], settings: CompactionPruneSettings) -> u64 {
    plan_bulky_toolcall_edits(projection, settings).iter().map(|e| e.saved_est_tokens).sum()
}

// Token estimate excluding `Content::Thinking` on `prefix_altered` assistants (which wire
// serializers already omit on replay), so preview gates never credit savings on invisible thinking.
fn live_estimate_tokens(message: &AgentMessage) -> u64 {
    if let AgentMessage::Assistant(assistant) = message
        && assistant.prefix_altered
        && assistant.content.iter().any(|b| matches!(b, Content::Thinking { .. }))
    {
        let mut stripped = assistant.clone();
        stripped.content.retain(|b| !matches!(b, Content::Thinking { .. }));
        return compaction::estimate_tokens(&AgentMessage::Assistant(stripped));
    }
    compaction::estimate_tokens(message)
}

fn assistant_hash(assistant: &crate::message::AssistantMessage) -> String {
    let mut h = Sha256::new();
    for block in &assistant.content {
        match block {
            Content::Text { text, .. } => {
                h.update(b"T:");
                h.update(text.as_bytes());
                h.update(b"\n");
            }
            Content::ToolCall { id, name, arguments, .. } => {
                h.update(b"C:");
                h.update(id.as_bytes());
                h.update(b":");
                h.update(name.as_bytes());
                h.update(b":");
                if let Ok(s) = serde_json::to_string(arguments) {
                    h.update(s.as_bytes());
                }
                h.update(b"\n");
            }
            Content::Thinking { thinking, .. } => {
                h.update(b"R:");
                h.update(thinking.as_bytes());
                h.update(b"\n");
            }
            _ => {}
        }
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn user_hash(user: &UserMessage) -> String {
    let mut h = Sha256::new();
    h.update(b"U:");
    h.update(user.content.text().as_bytes());
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn custom_hash(custom: &crate::message::CustomMessage) -> String {
    let mut h = Sha256::new();
    h.update(b"C:");
    h.update(custom.custom_type.as_bytes());
    h.update(b":");
    h.update(custom.content.text().as_bytes());
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn summarize_turn_group(assistant: &crate::message::AssistantMessage) -> (String, bool) {
    let mut tools = Vec::new();
    let mut prose = String::new();
    for block in &assistant.content {
        match block {
            Content::ToolCall { name, arguments, .. } => {
                if let Some(path) = arguments.get("path").and_then(Value::as_str) {
                    tools.push(format!("{name}({path})"));
                } else {
                    tools.push(name.clone());
                }
            }
            Content::Text { text, .. } => {
                if prose.is_empty() && !text.trim().is_empty() {
                    prose = compact_line(text, GROUP_TEXT_PREVIEW_CHARS);
                }
            }
            _ => {}
        }
    }
    let already_condensed = tools.is_empty() && (prose.starts_with(ALREADY_CONDENSED_PREFIX) || prose == CONDENSED_ACK_TEXT);
    let summary = match (tools.is_empty(), prose.is_empty()) {
        (false, false) => format!("calls=[{}] | {}", tools.join(", "), prose),
        (false, true) => format!("calls=[{}]", tools.join(", ")),
        (true, false) => prose,
        (true, true) => "(empty assistant turn)".into(),
    };
    (summary, already_condensed)
}

// Extract older chronological units (`User` messages and `Assistant + paired ToolResults` steps)
// eligible for phase condensing. Always protects the newest `settings.protect_turns` assistant
// steps AND the latest `User` message verbatim so the active task and recent working state are
// never condensed. Segment breaks occur only at `Compaction` / `Custom` / `BashExecution` /
// unpaired-result boundaries, so a finished multi-turn phase can collapse across older `User`
// turns (distilling long pastes or tangential back-and-forth into calm verbatim rules).
pub fn eligible_turn_groups(projection: &[ProjectedEntry<'_>], settings: CompactionPruneSettings) -> Vec<TurnGroup> {
    struct RawUnit {
        kind: UnitKind,
        segment_id: usize,
        entry_id: String,
        content_hash: String,
        tool_result_entry_ids: Vec<String>,
        est_tokens: u64,
        summary: String,
        already_condensed: bool,
        playable: bool,
        call_ids: HashSet<String>,
        last_proj_idx: usize,
    }

    let mut segment_id: usize = 0;
    let mut units: Vec<RawUnit> = Vec::new();
    let mut last_user_unit_idx: Option<usize> = None;

    for (proj_idx, projected) in projection.iter().enumerate() {
        let entry_id = projected.source.id();
        if matches!(projected.source, SessionEntry::Compaction { .. }) {
            segment_id += 1;
            continue;
        }
        if projected.messages.is_empty() {
            continue;
        }
        for message in &projected.messages {
            match message {
                AgentMessage::System(_) => {}
                AgentMessage::Custom(custom) if custom.custom_type == crate::intent_review::RECORD => {}
                AgentMessage::CompactionSummary(_) | AgentMessage::BranchSummary(_) | AgentMessage::BashExecution(_) => {
                    segment_id += 1;
                }
                AgentMessage::Custom(custom) => {
                    // Harness notices (`longcmd` background job reports, check-ins, lane reports)
                    // project to wire `Message::User` envelopes. Including them as `UnitKind::User`
                    // notice units lets a single phase span flow across job reports instead of
                    // shattering long sessions into dozens of tiny islands and leaving 50KB job
                    // outputs unprunable forever. Never claims `last_user_unit_idx`.
                    let txt = custom.content.text();
                    let already_condensed = (custom.custom_type == "prune-condense"
                        || matches!(&custom.origin, InputOrigin::Harness { name } if name == "prune-condense"))
                        && txt.trim_start().starts_with(ALREADY_CONDENSED_PREFIX);
                    let summary = format!("[{}] {}", custom.custom_type, compact_line(&txt, GROUP_TEXT_PREVIEW_CHARS));
                    units.push(RawUnit {
                        kind: UnitKind::User,
                        segment_id,
                        entry_id: entry_id.to_string(),
                        content_hash: custom_hash(custom),
                        tool_result_entry_ids: Vec::new(),
                        est_tokens: live_estimate_tokens(message),
                        summary,
                        already_condensed,
                        playable: true,
                        call_ids: HashSet::new(),
                        last_proj_idx: proj_idx,
                    });
                }
                AgentMessage::User(user) => {
                    let txt = user.content.text();
                    // Lock condensed User chapters strictly by harness provenance (so ordinary user
                    // text starting with `[condensed ` can never forge a locked chapter).
                    let already_condensed = user.harness_notice
                        && matches!(&user.origin, InputOrigin::Harness { name } if name == "prune-condense")
                        && txt.trim_start().starts_with(ALREADY_CONDENSED_PREFIX);
                    let summary = compact_line(&txt, GROUP_TEXT_PREVIEW_CHARS);
                    // Only genuine human/frontend/CLI user ingress claims the protected latest-user
                    // slot; background check-ins, timers, and harness notices must never displace it.
                    let is_human_user = !user.harness_notice
                        && !already_condensed
                        && matches!(
                            user.origin,
                            InputOrigin::Human { .. } | InputOrigin::Frontend { .. } | InputOrigin::Cli { .. } | InputOrigin::Unknown
                        );
                    if is_human_user {
                        last_user_unit_idx = Some(units.len());
                    }
                    units.push(RawUnit {
                        kind: UnitKind::User,
                        segment_id,
                        entry_id: entry_id.to_string(),
                        content_hash: user_hash(user),
                        tool_result_entry_ids: Vec::new(),
                        est_tokens: live_estimate_tokens(message),
                        summary,
                        already_condensed,
                        playable: true,
                        call_ids: HashSet::new(),
                        last_proj_idx: proj_idx,
                    });
                }
                AgentMessage::Assistant(assistant) => {
                    let call_ids: HashSet<String> = assistant
                        .content
                        .iter()
                        .filter_map(|b| match b {
                            Content::ToolCall { id, .. } => Some(id.clone()),
                            _ => None,
                        })
                        .collect();
                    let playable = !matches!(assistant.stop_reason, crate::message::StopReason::Error | crate::message::StopReason::Aborted);
                    let (summary, already_condensed) = summarize_turn_group(assistant);
                    units.push(RawUnit {
                        kind: UnitKind::Step,
                        segment_id,
                        entry_id: entry_id.to_string(),
                        content_hash: assistant_hash(assistant),
                        tool_result_entry_ids: Vec::new(),
                        est_tokens: live_estimate_tokens(message),
                        summary,
                        already_condensed,
                        playable,
                        call_ids,
                        last_proj_idx: proj_idx,
                    });
                }
                AgentMessage::ToolResult(result) => {
                    let tok = compaction::estimate_tokens(message);
                    if let Some(last) = units.last_mut()
                        && last.kind == UnitKind::Step
                        && last.segment_id == segment_id
                        && last.call_ids.contains(&result.tool_call_id)
                    {
                        last.tool_result_entry_ids.push(entry_id.to_string());
                        last.est_tokens = last.est_tokens.saturating_add(tok);
                        last.last_proj_idx = proj_idx;
                    } else {
                        segment_id += 1;
                    }
                }
            }
        }
    }

    // Protect up to the newest `settings.protect_turns` Assistant steps, capped by
    // `PROTECT_TAIL_MAX_TOKENS`, AND never include the latest human `User` message itself.
    let step_indices: Vec<usize> = units
        .iter()
        .enumerate()
        .filter_map(|(i, u)| (u.kind == UnitKind::Step).then_some(i))
        .collect();
    let last_non_sys = projection
        .iter()
        .rev()
        .flat_map(|p| p.messages.iter().rev())
        .find(|m| !matches!(m, AgentMessage::System(_)) && !matches!(m, AgentMessage::Custom(c) if c.custom_type == crate::intent_review::RECORD));
    let last_is_unread_tool_result = last_non_sys.is_some_and(|m| matches!(m, AgentMessage::ToolResult(_)));
    let last_is_unread_custom = last_non_sys.is_some_and(|m| matches!(m, AgentMessage::Custom(_)));
    let min_protected_steps = usize::from(last_is_unread_tool_result && settings.protect_turns > 0);
    let mut protected_steps = 0usize;
    let mut protected_tokens = 0u64;
    for &ui in step_indices.iter().rev().take(settings.protect_turns) {
        let step_tok = units[ui].est_tokens;
        if protected_steps >= min_protected_steps && protected_tokens.saturating_add(step_tok) > PROTECT_TAIL_MAX_TOKENS {
            break;
        }
        protected_tokens = protected_tokens.saturating_add(step_tok);
        protected_steps += 1;
    }
    let mut protect_from_step = if protected_steps == 0 {
        units.len()
    } else if step_indices.len() <= protected_steps {
        0
    } else {
        step_indices[step_indices.len() - protected_steps]
    };
    // If the newest message in the session is an unread harness notice (e.g. a background job
    // report that just arrived), protect that trailing unit so the model sees it first.
    if last_is_unread_custom && !units.is_empty() {
        protect_from_step = protect_from_step.min(units.len() - 1);
    }

    let mut out = Vec::new();
    let mut locked_seg_breaks = 0usize;
    for (idx, u) in units.iter().enumerate() {
        if idx >= protect_from_step {
            break;
        }
        if u.already_condensed {
            // Lock already-condensed chapters and their ack turns in place: never re-condense
            // them (prevents multi-wave telephone-game truncation AND keeps `system + [condensed]`
            // chapters as prefix-cache hits on subsequent prunes!).
            locked_seg_breaks += 1;
            continue;
        }
        if last_user_unit_idx == Some(idx) {
            // Keep the latest User message verbatim; units strictly before it remain eligible,
            // and units strictly after it (e.g. a 40-step single-user marathon) belong to a fresh
            // segment so spans never swallow the latest User message.
            continue;
        }
        if out.len() >= MAX_GROUPS {
            break;
        }
        // Only treat the following message as a wire-visible Assistant if it is playable AND has
        // non-thinking content (so a thinking-only `prefix_altered` assistant that gets stripped on
        // replay never suppresses the ack turn and creates adjacent user turns).
        let next_is_assistant = projection[u.last_proj_idx + 1..]
            .iter()
            .flat_map(|p| p.messages.iter())
            .find(|m| !matches!(m, AgentMessage::System(_)))
            .is_some_and(|m| match m {
                AgentMessage::Assistant(a) => {
                    !matches!(a.stop_reason, crate::message::StopReason::Error | crate::message::StopReason::Aborted)
                        && a.content.iter().any(|b| match b {
                            Content::Text { text, .. } => !text.trim().is_empty(),
                            Content::ToolCall { .. } => true,
                            _ => false,
                        })
                }
                _ => false,
            });
        // Split segment around locked already-condensed chapters and the protected latest human User.
        let base_seg = u.segment_id + locked_seg_breaks * 100;
        let effective_seg = match last_user_unit_idx {
            Some(lu) if idx > lu => base_seg + 10_000,
            _ => base_seg,
        };
        out.push(TurnGroup {
            handle: format!("g{}", out.len() + 1),
            kind: u.kind,
            segment_id: effective_seg,
            entry_id: u.entry_id.clone(),
            content_hash: u.content_hash.clone(),
            tool_result_entry_ids: u.tool_result_entry_ids.clone(),
            est_tokens: u.est_tokens,
            summary: u.summary.clone(),
            already_condensed: u.already_condensed,
            playable: u.playable,
            next_is_assistant,
        });
    }
    out
}

// Total estimated tokens recoverable across older turn groups (if >= MIN_CONDENSE_GROUPS) or
// individual eligible ToolResult candidates plus bulky old ToolCall arguments.
pub fn eligible_tokens(projection: &[ProjectedEntry<'_>], settings: CompactionPruneSettings) -> u64 {
    let groups = eligible_turn_groups(projection, settings);
    let group_tokens: u64 = if groups.len() >= MIN_CONDENSE_GROUPS {
        groups.iter().filter(|g| !g.already_condensed).map(|g| g.est_tokens).sum()
    } else {
        0
    };
    let res_tokens: u64 = eligible_candidates(projection, settings).iter().map(|c| c.est_tokens).sum();
    let item_tokens = res_tokens.saturating_add(eligible_toolcall_tokens(projection, settings));
    group_tokens.max(item_tokens)
}

// Deterministic Tier 1 (`auto`): Unicode-safe head+tail trim on eligible text-only results with
// strictly positive net savings.
pub fn plan_auto(candidates: &[Candidate], settings: CompactionPruneSettings) -> Vec<PlannedEdit> {
    let mut edits = Vec::new();
    for c in candidates {
        if !c.text_only {
            continue;
        }
        let char_count = c.text_body.chars().count();
        let overhead = 160usize;
        if char_count <= settings.head_chars + settings.tail_chars + overhead {
            continue;
        }
        let head: String = c.text_body.chars().take(settings.head_chars).collect();
        let tail = tail_chars(&c.text_body, settings.tail_chars);
        let omitted = char_count.saturating_sub(settings.head_chars + settings.tail_chars);
        let replacement_text = format!(
            "[pruned: {} {}, kept head+tail of ~{} tokens]\n{}\n\n[... {} chars omitted ...]\n\n{}",
            c.tool_name, c.arg_summary, c.est_tokens, head, omitted, tail
        );
        if replacement_text.len() >= c.text_body.len() {
            continue;
        }
        edits.push(PlannedEdit {
            entry_id: c.entry_id.clone(),
            owner_assistant_id: c.owner_assistant_id.clone(),
            expected_hash: c.content_hash.clone(),
            replacement_text,
            is_note: false,
        });
    }
    edits
}

// Build the single appended user message for background warm-cache curation (supporting both
// multi-turn phase condensing via `condense` on same-segment `g*` ranges — including older user
// turns distilled into calm rules — and per-item `drop`/`notes` on bulky tool results `c*`).
pub fn curate_prompt(groups: &[TurnGroup], candidates: &[Candidate], settings: CompactionPruneSettings) -> UserMessage {
    curate_prompt_with_focus(groups, candidates, settings, None)
}

pub fn curate_prompt_with_focus(
    groups: &[TurnGroup],
    candidates: &[Candidate],
    settings: CompactionPruneSettings,
    focus: Option<&str>,
) -> UserMessage {
    use std::fmt::Write as _;
    let mut seg_counts: HashMap<usize, usize> = HashMap::new();
    for g in groups {
        *seg_counts.entry(g.segment_id).or_default() += 1;
    }
    let mut group_manifest = String::new();
    let mut last_seg: Option<usize> = None;
    for g in groups {
        // Omit 1–2 turn orphan segments from the span manifest so they don't clutter the prompt
        // or tempt the curator into emitting cross-segment spans (bulky isolated items are
        // already listed below under `c*`).
        if seg_counts.get(&g.segment_id).copied().unwrap_or(0) < MIN_CONDENSE_GROUPS {
            continue;
        }
        if last_seg != Some(g.segment_id) {
            let _ = writeln!(&mut group_manifest, "  [segment {}]", g.segment_id);
            last_seg = Some(g.segment_id);
        }
        let kind = match g.kind {
            UnitKind::User => "USER",
            UnitKind::Step => "STEP",
        };
        let tag = if g.already_condensed { " [already condensed]" } else { "" };
        let tr = if g.kind == UnitKind::Step {
            format!(" | {} results", g.tool_result_entry_ids.len())
        } else {
            String::new()
        };
        let _ = writeln!(
            &mut group_manifest,
            "  - {} | {} | ~{} tok{}{} | {}",
            g.handle, kind, g.est_tokens, tr, tag, g.summary
        );
    }
    let mut cand_manifest = String::new();
    for c in candidates {
        let kind = if c.text_only { "" } else { " [has image]" };
        let _ = writeln!(
            &mut cand_manifest,
            "- {} | {} `{}` | ~{} tok{} | excerpt: {}",
            c.handle, c.tool_name, c.arg_summary, c.est_tokens, kind, c.excerpt
        );
    }
    let span_note_cap = (settings.max_note_chars * 2).max(SPAN_NOTE_MIN_CAP_CHARS);
    let text = format!(
        "piccosta context curation (background maintenance). STOP working on the current task and call NO tools.\n\
         \n\
         The latest user message and newest {} turns stay 100% verbatim automatically (and the raw journal on disk is never modified). Anything you omit from your JSON stays verbatim.\n\
         \n\
         Reply with ONE JSON object and nothing else:\n\
         {{\"condense\": [{{\"from\": \"g1\", \"to\": \"g24\", \"note\": \"calm rules & exact verbatim facts from that finished phase\"}}], \"drop\": [\"c1\"], \"notes\": {{\"c2\": \"exact verbatim facts from c2\"}}}}\n\
         (All three top-level keys are optional.)\n\
         \n\
         Rules:\n\
         - Previously `[condensed ...]` chapters earlier in the conversation are ALREADY locked and preserved verbatim above; do NOT repeat them — condense ONLY the newly listed `g*` turns in each [segment N] into a fresh self-contained chapter.\n\
         - PREFER \"condense\" for completed earlier phases, resolved tangents, or dead-end debugging branches (contiguous `g*` ranges within the SAME [segment N] — never cross segment boundaries or overlap ranges). Collapsing a finished phase in ONE batched cut reclaims 60–90% of context while keeping all prior locked chapters prefix-cached.\n\
         - Older USER turns inside a condensed span (long pasted logs, resolved back-and-forth, off-topic or frustrated messages): distill EVERY actionable user rule, constraint, preference, decision, and identifier verbatim into crisp, calm bullet rules at the top of \"note\", and drop pasted bulk or emotional/off-topic chatter.\n\
         - In every \"condense\" note (<= {} chars) and \"notes\" entry (<= {} chars), preserve EVERY exact verbatim file path, line number, function signature, return schema/keys, numeric formula/limit, command & measured result, file changed, failed approach (and why), and non-secret workspace/task/config identifier verbatim (e.g. custom routing headers like `X-Route-Token`, `X-Idempotency-Prefix`, ledger prefixes, test/sandbox IDs, and literal non-secret salt prefixes from task specs). Keep measured output separate from hypotheses; never write unverified \"impossible\" claims (source must be re-read before ruling out an approach). NEVER copy real authentication credentials or secrets (even in headers — e.g. `Authorization`/Bearer tokens, live signing or webhook secrets, PEM private keys, user passwords, live API keys like `sk-...`/`ghp_...`/`AIza...`/`eyJ...`, OAuth tokens, or session cookies), recording only their authorized retrieval source.\n\
         - Use \"drop\" for individual bulky `c*` outputs outside condensed spans that are noise or re-readable from disk, and \"notes\" for bulky `c*` outputs carrying specific facts you still need.\n\
         - Omit turns/handles you still need word-for-word right now or are unsure about.\n\
         - Never put the same `c*` handle in both \"drop\" and \"notes\".\n\
         \n\
         {}Older turns (condensable only within the same [segment N]):\n\
         {}\n\
         Eligible bulky tool outputs:\n\
         {}",
        settings.protect_turns,
        span_note_cap,
        settings.max_note_chars,
        match focus.map(str::trim).filter(|s| !s.is_empty()) {
            Some(f) => format!("Foreground model focus (prioritize preserving these verbatim): {f}\n\n"),
            None => String::new(),
        },
        if group_manifest.is_empty() { "  (none)\n".to_string() } else { group_manifest },
        if cand_manifest.is_empty() { "(none)\n".to_string() } else { cand_manifest },
    );
    UserMessage {
        content: TextOrBlocks::Text(text),
        timestamp: crate::clock::now_ms(),
        timer: None,
        origin: InputOrigin::Harness { name: "prune-curate".into() },
        voice: None,
        steer_id: None,
        harness_notice: false,
        rewritable_notice_envelope: false,
    }
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSpan {
    from: String,
    to: String,
    note: String,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCurate {
    #[serde(default)]
    condense: Vec<RawSpan>,
    #[serde(default)]
    drop: Vec<Value>,
    #[serde(default, deserialize_with = "de_unique_notes_map")]
    notes: HashMap<String, Value>,
}

fn de_unique_notes_map<'de, D>(deserializer: D) -> Result<HashMap<String, Value>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct UniqueNotesVisitor;
    impl<'de> serde::de::Visitor<'de> for UniqueNotesVisitor {
        type Value = HashMap<String, Value>;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a JSON object with unique handle keys")
        }
        fn visit_map<M>(self, mut access: M) -> Result<Self::Value, M::Error>
        where
            M: serde::de::MapAccess<'de>,
        {
            let mut map = HashMap::new();
            while let Some((key, value)) = access.next_entry::<String, Value>()? {
                if map.insert(key, value).is_some() {
                    return Err(serde::de::Error::custom("duplicate key in curator notes"));
                }
            }
            Ok(map)
        }
    }
    deserializer.deserialize_map(UniqueNotesVisitor)
}

fn parse_raw_curate(raw: &str) -> Result<RawCurate, String> {
    let trimmed = raw.trim();
    let body = if let Some(after_open) = trimmed.strip_prefix("```") {
        let Some((header, rest)) = after_open.split_once('\n') else {
            return Err("curator response had an unclosed code fence".into());
        };
        let lang = header.trim();
        if !lang.is_empty() && !lang.eq_ignore_ascii_case("json") {
            return Err("curator response used unexpected code fence".into());
        }
        let Some((inner, closing)) = rest.rsplit_once('\n') else {
            return Err("curator response had an unclosed code fence".into());
        };
        if closing.trim() != "```" {
            return Err("curator response had an unclosed code fence".into());
        }
        inner.trim()
    } else {
        trimmed
    };
    if !body.starts_with('{') {
        return Err("curator response top-level JSON was not an object".into());
    }
    serde_json::from_str::<RawCurate>(body).map_err(|_| "invalid curator JSON".to_string())
}

// Strict parser for curator JSON output: requires the entire response (optionally wrapped in a
// single ``` or ```json code fence whose closing ``` is on its own last line) to be exactly one
// JSON object with unique `condense`/`drop`/`notes` fields; rejects arrays, unknown or duplicate
// fields, cross-segment or overlapping condense spans, and drop/notes overlap; ignores unknown
// handles; caps note characters Unicode-safely.
pub fn parse_curate_response(
    raw: &str,
    groups: &[TurnGroup],
    candidates: &[Candidate],
    max_note_chars: usize,
) -> Result<ParsedCurate, String> {
    let parsed = parse_raw_curate(raw)?;
    let group_index: HashMap<&str, usize> = groups.iter().enumerate().map(|(i, g)| (g.handle.as_str(), i)).collect();
    let valid_handles: HashSet<&str> = candidates.iter().map(|c| c.handle.as_str()).collect();
    let span_note_cap = (max_note_chars * 2).max(SPAN_NOTE_MIN_CAP_CHARS);

    let mut claimed_groups: HashSet<usize> = HashSet::new();
    let mut condense: Vec<ParsedSpan> = Vec::new();
    for span in &parsed.condense {
        let (Some(&start), Some(&end)) = (group_index.get(span.from.as_str()), group_index.get(span.to.as_str())) else {
            continue;
        };
        if start > end {
            return Err("curator condense span had `from` after `to`".into());
        }
        let seg = groups[start].segment_id;
        if groups[start..=end].iter().any(|g| g.segment_id != seg) {
            return Err("curator condense span crossed a segment boundary".into());
        }
        for idx in start..=end {
            if !claimed_groups.insert(idx) {
                return Err("curator condense spans overlapped".into());
            }
        }
        let note_text = span.note.trim();
        if note_text.is_empty() {
            continue;
        }
        // Reject an over-cap span note rather than silently truncating an ID or rule mid-string
        // while omitting the underlying turns.
        if note_text.chars().count() > span_note_cap {
            continue;
        }
        condense.push(ParsedSpan {
            from: span.from.clone(),
            to: span.to.clone(),
            note: note_text.to_string(),
        });
    }

    let mut drop_set: HashSet<String> = HashSet::new();
    let mut drop_list: Vec<String> = Vec::new();
    for item in &parsed.drop {
        let Some(handle) = item.as_str() else { continue };
        if valid_handles.contains(handle) && drop_set.insert(handle.to_string()) {
            drop_list.push(handle.to_string());
        }
    }

    let mut notes: HashMap<String, String> = HashMap::new();
    for (handle, note_val) in &parsed.notes {
        if !valid_handles.contains(handle.as_str()) {
            continue;
        }
        if drop_set.contains(handle.as_str()) {
            return Err("curator listed a handle in both `drop` and `notes`".into());
        }
        let Some(note_text) = note_val.as_str().map(str::trim).filter(|s| !s.is_empty()) else { continue };
        notes.insert(handle.clone(), truncate_chars(note_text, max_note_chars));
    }

    Ok(ParsedCurate { condense, drop: drop_list, notes })
}

pub fn build_curate_plan(groups: &[TurnGroup], candidates: &[Candidate], parsed: &ParsedCurate) -> PlannedBatch {
    let group_index: HashMap<&str, usize> = groups.iter().enumerate().map(|(i, g)| (g.handle.as_str(), i)).collect();
    let mut spans = Vec::new();
    for span in &parsed.condense {
        let (Some(&start), Some(&end)) = (group_index.get(span.from.as_str()), group_index.get(span.to.as_str())) else {
            continue;
        };
        if start > end {
            continue;
        }
        // Never anchor on an Error/Aborted Assistant (`transform.rs` drops it on replay): pick the
        // first playable unit in `[start..=end]`, skipping the span if none exists.
        let Some(anchor_rel) = groups[start..=end].iter().position(|g| g.playable) else {
            continue;
        };
        let anchor_idx = start + anchor_rel;
        let anchor = &groups[anchor_idx];
        let last = &groups[end];
        // When a span anchors on a `User` entry and ends before a non-Assistant entry, keep the
        // first playable `Step` after the anchor as a 10-token ack Assistant for strict alternation.
        let ack_assistant_id = if anchor.kind == UnitKind::User && !last.next_is_assistant {
            groups[anchor_idx + 1..=end]
                .iter()
                .find(|g| g.kind == UnitKind::Step && g.playable)
                .map(|g| g.entry_id.clone())
        } else {
            None
        };
        let mut omit_tool_result_ids = Vec::new();
        let mut omit_other_ids = Vec::new();
        let mut est_tokens_before = 0u64;
        let mut step_count = 0usize;
        let mut user_count = 0usize;
        for (offset, g) in groups[start..=end].iter().enumerate() {
            est_tokens_before = est_tokens_before.saturating_add(g.est_tokens);
            match g.kind {
                UnitKind::User => user_count += 1,
                UnitKind::Step => step_count += 1,
            }
            omit_tool_result_ids.extend(g.tool_result_entry_ids.iter().cloned());
            if offset != anchor_rel && ack_assistant_id.as_deref() != Some(g.entry_id.as_str()) {
                omit_other_ids.push(g.entry_id.clone());
            }
        }
        spans.push(PlannedSpan {
            from_handle: span.from.clone(),
            to_handle: span.to.clone(),
            anchor_kind: anchor.kind,
            anchor_entry_id: anchor.entry_id.clone(),
            anchor_expected_hash: anchor.content_hash.clone(),
            ack_assistant_id,
            omit_tool_result_ids,
            omit_other_ids,
            note: span.note.clone(),
            step_count,
            user_count,
            est_tokens_before,
        });
    }

    let by_handle: HashMap<&str, &Candidate> = candidates.iter().map(|c| (c.handle.as_str(), c)).collect();
    let mut edits = Vec::new();
    for handle in &parsed.drop {
        if let Some(c) = by_handle.get(handle.as_str()) {
            let replacement_text = format!("[pruned: {} {}, ~{} tokens]", c.tool_name, c.arg_summary, c.est_tokens);
            edits.push(PlannedEdit {
                entry_id: c.entry_id.clone(),
                owner_assistant_id: c.owner_assistant_id.clone(),
                expected_hash: c.content_hash.clone(),
                replacement_text,
                is_note: false,
            });
        }
    }
    for (handle, note) in &parsed.notes {
        if let Some(c) = by_handle.get(handle.as_str()) {
            let replacement_text = format!("[pruned with note: {} {}, ~{} tokens]\n{}", c.tool_name, c.arg_summary, c.est_tokens, note);
            edits.push(PlannedEdit {
                entry_id: c.entry_id.clone(),
                owner_assistant_id: c.owner_assistant_id.clone(),
                expected_hash: c.content_hash.clone(),
                replacement_text,
                is_note: true,
            });
        }
    }
    PlannedBatch { spans, edits }
}

// Revalidate every planned edit against the live projection (owner, tail protection, and exact
// content hash), then preview the before/after token delta in memory. When `rotates_fresh` is
// true (agy-stream), rotating onto a fresh remote conversation sheds hidden remote tool bloat
// (e.g. raw `read_file` contents), so the post-rotation context is the unscaled curated journal
// size (`after_raw_tokens`) rather than scaling by `reported / before_raw`. Commits ONLY if
// post-prune size clears the low-water mark (< 85% of effective threshold) AND frees >= 10%.
pub fn validate_and_preview(
    projection: &[ProjectedEntry<'_>],
    branch: &[&SessionEntry],
    planned: &PlannedBatch,
    settings: CompactionPruneSettings,
    effective_threshold: u64,
    reported_tokens: Option<u64>,
    rotates_fresh: bool,
) -> PreviewOutcome {
    let current_groups = eligible_turn_groups(projection, settings);
    let live_group_by_id: HashMap<&str, &TurnGroup> = current_groups.iter().map(|g| (g.entry_id.as_str(), g)).collect();
    let live_tr_ids: HashSet<&str> = current_groups.iter().flat_map(|g| g.tool_result_entry_ids.iter().map(String::as_str)).collect();
    let current = eligible_candidates(projection, settings);
    let current_by_id: HashMap<&str, &Candidate> = current.iter().map(|c| (c.entry_id.as_str(), c)).collect();

    let mut valid_edits: Vec<(String, Option<ContextReplacement>)> = Vec::new();
    let mut omitted_ids: HashSet<String> = HashSet::new();
    let mut span_anchor_texts: HashMap<String, (UnitKind, String)> = HashMap::new();
    let mut ack_ids: HashSet<String> = HashSet::new();
    let mut replacement_by_id: HashMap<&str, &str> = HashMap::new();
    let mut condensed_spans = 0usize;
    let mut condensed_steps = 0usize;
    let mut dropped = 0usize;
    let mut noted = 0usize;
    let mut items: Vec<String> = Vec::new();

    // 1. Validate & apply condensed multi-turn spans (same-segment, hash-matched, crash-safe order:
    //    omit ToolResults first, then non-anchor entries, then replace ack & anchor entries).
    for span in &planned.spans {
        let Some(live_anchor) = live_group_by_id.get(span.anchor_entry_id.as_str()) else { continue };
        if !live_anchor.playable || live_anchor.kind != span.anchor_kind || live_anchor.content_hash != span.anchor_expected_hash {
            continue;
        }
        let seg = live_anchor.segment_id;
        let others_ok = span.omit_other_ids.iter().all(|eid| {
            live_group_by_id.get(eid.as_str()).is_some_and(|g| g.segment_id == seg)
                && !omitted_ids.contains(eid.as_str())
                && !span_anchor_texts.contains_key(eid.as_str())
                && !ack_ids.contains(eid.as_str())
        });
        let ack_ok = span.ack_assistant_id.as_ref().is_none_or(|aid| {
            live_group_by_id.get(aid.as_str()).is_some_and(|g| g.segment_id == seg && g.kind == UnitKind::Step && g.playable)
                && !omitted_ids.contains(aid.as_str())
                && !span_anchor_texts.contains_key(aid.as_str())
                && !ack_ids.contains(aid.as_str())
        });
        let results_ok = span.omit_tool_result_ids.iter().all(|tid| {
            live_tr_ids.contains(tid.as_str()) && !omitted_ids.contains(tid.as_str())
        });
        if !others_ok
            || !ack_ok
            || !results_ok
            || span_anchor_texts.contains_key(&span.anchor_entry_id)
            || omitted_ids.contains(&span.anchor_entry_id)
            || ack_ids.contains(&span.anchor_entry_id)
        {
            continue;
        }
        let note_est = ((span.note.len() / 4) as u64).max(1);
        let turns_label = match (span.user_count, span.step_count) {
            (0, s) => format!("{s} step{}", if s == 1 { "" } else { "s" }),
            (u, 0) => format!("{u} user turn{}", if u == 1 { "" } else { "s" }),
            (u, s) => format!("{u} user + {s} assistant turns"),
        };
        let body = format!(
            "{ALREADY_CONDENSED_PREFIX} {}–{} ({turns_label}, ~{} → ~{} tok)]\n{}",
            span.from_handle,
            span.to_handle,
            crate::cache::tokens(span.est_tokens_before),
            crate::cache::tokens(note_est),
            span.note,
        );
        if (body.len() / 4) as u64 >= span.est_tokens_before {
            continue;
        }
        for tid in &span.omit_tool_result_ids {
            omitted_ids.insert(tid.clone());
            valid_edits.push((tid.clone(), None));
        }
        for eid in &span.omit_other_ids {
            omitted_ids.insert(eid.clone());
            valid_edits.push((eid.clone(), None));
        }
        if let Some(ack_id) = &span.ack_assistant_id {
            ack_ids.insert(ack_id.clone());
            valid_edits.push((
                ack_id.clone(),
                Some(ContextReplacement { content: json!([{"type": "text", "text": CONDENSED_ACK_TEXT}]) }),
            ));
        }
        let anchor_content = match span.anchor_kind {
            UnitKind::User => Value::String(body.clone()),
            UnitKind::Step => json!([{"type": "text", "text": body}]),
        };
        valid_edits.push((span.anchor_entry_id.clone(), Some(ContextReplacement { content: anchor_content })));
        span_anchor_texts.insert(span.anchor_entry_id.clone(), (span.anchor_kind, body));
        condensed_spans += 1;
        condensed_steps += span.step_count + span.user_count;
        if items.len() < MAX_RECORD_ITEMS {
            let single_line = span.note.split_whitespace().collect::<Vec<_>>().join(" ");
            let preview = truncate_chars(&single_line, RECORD_NOTE_PREVIEW_CHARS);
            items.push(format!(
                "condensed [{}–{}, {turns_label}, ~{} tok]: {}",
                span.from_handle,
                span.to_handle,
                crate::cache::tokens(span.est_tokens_before),
                preview,
            ));
        }
    }

    // 2. Validate individual ToolResult drop/notes edits (skipping any already collapsed in a span).
    for edit in &planned.edits {
        if omitted_ids.contains(edit.entry_id.as_str()) {
            continue;
        }
        let Some(live) = current_by_id.get(edit.entry_id.as_str()) else { continue };
        if live.owner_assistant_id != edit.owner_assistant_id || live.content_hash != edit.expected_hash {
            continue;
        }
        if replacement_by_id.insert(edit.entry_id.as_str(), edit.replacement_text.as_str()).is_some() {
            continue;
        }
        if edit.is_note {
            noted += 1;
            if items.len() < MAX_RECORD_ITEMS {
                let note_body = edit.replacement_text.split_once('\n').map(|(_, rest)| rest).unwrap_or("");
                let single_line = note_body.split_whitespace().collect::<Vec<_>>().join(" ");
                let preview = truncate_chars(&single_line, RECORD_NOTE_PREVIEW_CHARS);
                items.push(format!(
                    "curated [{} {}, ~{} tok]: {}",
                    live.tool_name,
                    live.arg_summary,
                    crate::cache::tokens(live.est_tokens),
                    preview,
                ));
            }
        } else {
            dropped += 1;
            if items.len() < MAX_RECORD_ITEMS {
                items.push(format!(
                    "trimmed [{} {}, ~{} tok]",
                    live.tool_name,
                    live.arg_summary,
                    crate::cache::tokens(live.est_tokens),
                ));
            }
        }
        let content = if live.owner_assistant_id.is_empty() {
            Value::String(edit.replacement_text.clone())
        } else {
            json!([{"type": "text", "text": edit.replacement_text}])
        };
        valid_edits.push((
            edit.entry_id.clone(),
            Some(ContextReplacement { content }),
        ));
    }

    // 3. Deterministic bulky ToolCall argument trims on surviving uncondensed assistant entries.
    let toolcall_edits = plan_bulky_toolcall_edits(projection, settings);
    let mut toolcall_by_id: HashMap<&str, &[Content]> = HashMap::new();
    let mut tool_calls_trimmed = 0usize;
    for tc in &toolcall_edits {
        if omitted_ids.contains(tc.entry_id.as_str())
            || span_anchor_texts.contains_key(tc.entry_id.as_str())
            || ack_ids.contains(tc.entry_id.as_str())
        {
            continue;
        }
        if let Ok(content) = serde_json::to_value(&tc.new_content) {
            toolcall_by_id.insert(tc.entry_id.as_str(), tc.new_content.as_slice());
            tool_calls_trimmed += tc.trimmed_calls;
            for item in &tc.summary_items {
                if items.len() < MAX_RECORD_ITEMS {
                    items.push(item.clone());
                }
            }
            valid_edits.push((tc.entry_id.clone(), Some(ContextReplacement { content })));
        }
    }
    let total_items = condensed_spans + dropped + noted + tool_calls_trimmed;
    if total_items > MAX_RECORD_ITEMS {
        items.push(format!("… and {} more", total_items - MAX_RECORD_ITEMS));
    }

    // Estimate before/after strictly on the exact same `compaction::estimate_tokens` estimator
    // (UTF-16 units) over the whole projection, so growth is subtracted and emoji/surrogates match.
    let before_char_est = compaction::estimate_projected_context_tokens(projection, branch).tokens;
    let mut before_raw_tokens: u64 = 0;
    let mut after_raw_tokens: u64 = 0;
    for entry in projection {
        let eid = entry.source.id();
        let is_omitted = omitted_ids.contains(eid);
        let span_anchor = span_anchor_texts.get(eid);
        let is_ack = ack_ids.contains(eid);
        let replacement = replacement_by_id.get(eid);
        let tc_replacement = toolcall_by_id.get(eid);
        for message in &entry.messages {
            let old_tok = live_estimate_tokens(message);
            before_raw_tokens = before_raw_tokens.saturating_add(old_tok);
            let new_tok = if is_omitted {
                0
            } else if is_ack {
                if let AgentMessage::Assistant(assistant) = message {
                    let mut replaced = assistant.clone();
                    replaced.content = vec![Content::text(CONDENSED_ACK_TEXT)];
                    compaction::estimate_tokens(&AgentMessage::Assistant(replaced))
                } else {
                    old_tok
                }
            } else if let Some((kind, note)) = span_anchor {
                match (kind, message) {
                    (UnitKind::User, AgentMessage::User(user)) => {
                        let mut replaced = user.clone();
                        replaced.content = TextOrBlocks::Text(note.clone());
                        compaction::estimate_tokens(&AgentMessage::User(replaced))
                    }
                    (UnitKind::User, AgentMessage::Custom(custom)) => {
                        let mut replaced = custom.clone();
                        replaced.content = TextOrBlocks::Text(note.clone());
                        compaction::estimate_tokens(&AgentMessage::Custom(replaced))
                    }
                    (UnitKind::Step, AgentMessage::Assistant(assistant)) => {
                        let mut replaced = assistant.clone();
                        replaced.content = vec![Content::text(note.clone())];
                        compaction::estimate_tokens(&AgentMessage::Assistant(replaced))
                    }
                    _ => old_tok,
                }
            } else if let (Some(new_text), AgentMessage::ToolResult(result)) = (replacement, message) {
                let mut replaced = result.clone();
                replaced.content = vec![Content::text((*new_text).to_string())];
                compaction::estimate_tokens(&AgentMessage::ToolResult(replaced))
            } else if let (Some(new_text), AgentMessage::Custom(custom)) = (replacement, message) {
                let mut replaced = custom.clone();
                replaced.content = TextOrBlocks::Text((*new_text).to_string());
                compaction::estimate_tokens(&AgentMessage::Custom(replaced))
            } else if let (Some(new_blocks), AgentMessage::Assistant(assistant)) = (tc_replacement, message) {
                let mut replaced = assistant.clone();
                replaced.content = new_blocks.to_vec();
                compaction::estimate_tokens(&AgentMessage::Assistant(replaced))
            } else {
                old_tok
            };
            after_raw_tokens = after_raw_tokens.saturating_add(new_tok);
        }
    }
    let before_raw_tokens = before_raw_tokens.max(1);
    let anchor = reported_tokens.filter(|t| *t > 0).unwrap_or(before_char_est).max(1);
    let before_tokens = anchor;
    let after_tokens = if rotates_fresh {
        after_raw_tokens
    } else {
        let scale = anchor as f64 / before_raw_tokens as f64;
        ((after_raw_tokens as f64) * scale).round() as u64
    };
    let saved_tokens = before_tokens.saturating_sub(after_tokens);

    let low_water = ((effective_threshold as f64) * LOW_WATER_SHARE) as u64;
    let min_saving = ((effective_threshold as f64) * MIN_SAVING_SHARE) as u64;
    let has_reduction = !valid_edits.is_empty() || rotates_fresh;
    if has_reduction && after_tokens < low_water && saved_tokens >= min_saving {
        PreviewOutcome::Commit(PreviewCommit {
            edits: valid_edits,
            before_tokens,
            after_tokens,
            condensed_spans,
            condensed_steps,
            dropped,
            noted,
            tool_calls_trimmed,
            items,
        })
    } else {
        PreviewOutcome::Insufficient { before_tokens, after_tokens }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::{AssistantMessage, StopReason, Usage};
    use crate::session::Session;
    use serde_json::Map;

    fn make_session_with_tools() -> Session {
        let mut session = Session::create(std::path::Path::new("/tmp"), None);
        let mk_ast = |call_id: &str, name: &str, arg_key: &str, arg_val: &str| {
            let mut args = Map::new();
            args.insert(arg_key.into(), json!(arg_val));
            AgentMessage::Assistant(AssistantMessage {
                content: vec![Content::ToolCall {
                    external: false,
                    id: call_id.into(),
                    name: name.into(),
                    arguments: args,
                    namespace: None,
                    arguments_error: None,
                    thought_signature: None,
                }],
                api: "openai-codex-responses".into(),
                provider: "openai-codex".into(),
                model: "gpt-6-luna".into(),
                response_model: None,
                response_id: None,
                request_not_sent: false,
                provider_thinking_level: None,
                thinking_level: None,
                usage: Usage::default(),
                stop_reason: StopReason::ToolUse,
                error_kind: None,
                error_message: None,
                raw_stop_reason: None,
                end_turn: None,
                timestamp: 1000,
                duration_ms: None,
                prefix_altered: false,
            })
        };
        let mk_res = |call_id: &str, name: &str, content: Vec<Content>| {
            AgentMessage::ToolResult(ToolResultMessage {
                tool_call_id: call_id.into(),
                tool_name: name.into(),
                content,
                details: None,
                usage: None,
                is_error: false,
                timestamp: 1001,
                duration_ms: None,
            })
        };

        // Turn 1: small inbox output (< 1500 tokens) -> MUST NOT be eligible!
        session.append_message(AgentMessage::User(UserMessage::new("check inbox", vec![], InputOrigin::keyboard()))).unwrap();
        session.append_message(mk_ast("call_inbox", "bash", "command", "bin/inbox")).unwrap();
        session.append_message(mk_res("call_inbox", "bash", vec![Content::text("merchant_id: LMP-SBX-1234")])).unwrap();

        // Turn 2: bulky python read #1 (8000 chars ~ 2000 tokens) -> eligible c1
        session.append_message(mk_ast("call_py1", "python", "code", "print(read(path='a.py'))")).unwrap();
        session.append_message(mk_res("call_py1", "python", vec![Content::text(format!("ALPHA_HEAD {}", "x".repeat(8000)))])).unwrap();

        // Turn 3: bulky python read #2 with IDENTICAL args but different content + unicode -> eligible c2
        session.append_message(mk_ast("call_py2", "python", "code", "print(read(path='a.py'))")).unwrap();
        session.append_message(mk_res("call_py2", "python", vec![Content::text(format!("BETA_HEAD {}", "é".repeat(8000)))])).unwrap();

        // Turn 4: bulky image+text result -> eligible for curate, skipped by auto
        session.append_message(mk_ast("call_img", "read", "path", "shot.png")).unwrap();
        session.append_message(mk_res("call_img", "read", vec![
            Content::text("x".repeat(8000)),
            Content::Image { data: "AAAA".into(), mime_type: "image/png".into() },
        ])).unwrap();

        // Turns 5 & 6: two newest complete groups -> protected by protect_turns=2!
        session.append_message(mk_ast("call_recent1", "read", "path", "recent1.py")).unwrap();
        session.append_message(mk_res("call_recent1", "read", vec![Content::text("r".repeat(8000))])).unwrap();
        session.append_message(mk_ast("call_recent2", "read", "path", "recent2.py")).unwrap();
        session.append_message(mk_res("call_recent2", "read", vec![Content::text("z".repeat(8000))])).unwrap();

        session
    }

    #[test]
    fn eligibility_protects_small_and_recent_turns_and_disambiguates_excerpts() {
        let session = make_session_with_tools();
        let settings = CompactionPruneSettings::default();
        let proj = session.projection();
        let cands = eligible_candidates(&proj, settings);
        assert_eq!(cands.len(), 3, "only bulky old turns c1..c3 should be eligible");
        assert_eq!(cands[0].handle, "c1");
        assert!(cands[0].excerpt.starts_with("ALPHA_HEAD"));
        assert_eq!(cands[1].handle, "c2");
        assert!(cands[1].excerpt.starts_with("BETA_HEAD"));
        assert!(!cands[2].text_only);
    }

    #[test]
    fn auto_trims_unicode_safely_and_skips_image_results() {
        let session = make_session_with_tools();
        let settings = CompactionPruneSettings::default();
        let proj = session.projection();
        let cands = eligible_candidates(&proj, settings);
        let edits = plan_auto(&cands, settings);
        assert_eq!(edits.len(), 2, "auto must skip mixed image+text result");
        assert!(edits[1].replacement_text.contains("BETA_HEAD"));
        assert!(edits[1].replacement_text.contains("chars omitted"));
    }

    #[test]
    fn curate_rejects_overlap_and_preview_gates_low_water() {
        let session = make_session_with_tools();
        let settings = CompactionPruneSettings::default();
        let proj = session.projection();
        let branch = session.path_to_leaf();
        let groups = eligible_turn_groups(&proj, settings);
        let cands = eligible_candidates(&proj, settings);

        // Overlap must fail validation
        let overlap = r#"{"drop": ["c1"], "notes": {"c1": "oops"}}"#;
        assert!(parse_curate_response(overlap, &groups, &cands, settings.max_note_chars).is_err());

        // Truncated outer object containing a valid inner object MUST be rejected (never retry inside nested braces)
        let truncated_nested = r#"{"notes":{"drop":["c1"]}"#;
        assert!(parse_curate_response(truncated_nested, &groups, &cands, settings.max_note_chars).is_err());

        // Top-level array, duplicate/unknown keys, leading/trailing extra values, truncated tails,
        // inline closing fences, and multiple fenced blocks MUST be rejected (without echoing input)
        for bad in [
            r#"[{"drop":["c1"]},{"notes":{"c1":"keep this constraint"}}]"#,
            r#"[["c1"], {}]"#,
            r#"{"drop":["c1"],"notes":{"c1":"keep this constraint"},"notes":{}}"#,
            r#"{"drop":["c1"],"drop":[]}"#,
            r#"{"notes":{"c1":"keep","c1":"overwrite"}}"#,
            r#"{"drop":["c1"],"note":{"c1":"typo"}}"#,
            "{\"drop\":[\"c1\"]}\n{\"notes\":{\"c1\":\"keep\"}}",
            r#"{"drop":["c1"]}, {"notes":{"c1":"keep"}}"#,
            "```json\n{\"drop\":[\"c1\"]}\n```\n```json\n{\"notes\":{\"c1\":\"keep this constraint\"}}\n```",
            "```json\nnull\n```\n```json\n{\"drop\":[\"c1\"]}\n```",
            "```json\n{\"drop\":[\"c1\"]}```",
            "```json\n{\n\"drop\":[\"c1\"]\n}```",
            r#"null {"drop":["c1"]}"#,
            r#"{"drop":["c1"]} null"#,
            r#"{"drop":["c1"]} {"notes":{"c1":"keep""#,
            "{\"drop\":[\"c1\"]}\nAlso: {\"notes\":{\"c1\":\"keep\"}}",
            "```json\n{\"drop\":[\"c1\"]}\n```\nKept {c3} verbatim.",
        ] {
            assert!(parse_curate_response(bad, &groups, &cands, settings.max_note_chars).is_err(), "expected err for {bad:?}");
        }
        let secret_fence_err = parse_curate_response("```SECRET_HEADER_TOKEN\n{\"drop\":[\"c1\"]}\n```", &groups, &cands, settings.max_note_chars)
            .unwrap_err();
        assert!(!secret_fence_err.contains("SECRET_HEADER_TOKEN"));

        // Valid single fenced JSON object (drop c1 + note c2; omit c3 -> kept verbatim!)
        let good = "```json\n{\"drop\": [\"c1\", \"unknown\"], \"notes\": {\"c2\": \"cap 450 ms\"}}\n```";
        let parsed = parse_curate_response(good, &groups, &cands, settings.max_note_chars).unwrap();
        assert_eq!(parsed.drop, vec!["c1"]);
        assert_eq!(parsed.notes.get("c2").map(String::as_str), Some("cap 450 ms"));
        let planned = build_curate_plan(&groups, &cands, &parsed);
        assert_eq!(planned.edits.len(), 2);

        // With threshold 12_000 and reported 12_000, freeing ~3900 tokens drops to ~8100 (< 80% = 9_600, >= 20% = 2_400) -> Commit!
        match validate_and_preview(&proj, &branch, &planned, settings, 12_000, Some(12_000), false) {
            PreviewOutcome::Commit(commit) => {
                assert_eq!(commit.dropped, 1);
                assert_eq!(commit.noted, 1);
                assert!(commit.after_tokens < 9_600);
            }
            PreviewOutcome::Insufficient { before_tokens, after_tokens } => {
                panic!("expected Commit, got Insufficient {before_tokens} -> {after_tokens}");
            }
        }
    }

    #[test]
    fn condense_spans_preserve_latest_user_and_crash_safe_order() {
        let mut session = make_session_with_tools();
        // Add a second (latest) User message before the protected tail so the first User message
        // becomes eligible for cross-user-turn phase condensing while the latest User stays verbatim.
        session.append_message(AgentMessage::User(UserMessage::new("latest active user task", vec![], InputOrigin::keyboard()))).unwrap();
        let settings = CompactionPruneSettings::default();
        let proj = session.projection();
        let branch = session.path_to_leaf();
        let groups = eligible_turn_groups(&proj, settings);
        let cands = eligible_candidates(&proj, settings);
        assert!(groups.len() >= 4, "expected older user + steps before protected tail, got {}", groups.len());
        assert_eq!(groups[0].kind, UnitKind::User);
        // Latest user message must NOT appear in `groups`.
        assert!(!groups.iter().any(|g| g.summary.contains("latest active user task")));

        let raw = r#"{"condense": [{"from": "g1", "to": "g5", "note": "User rule: merchant_id LMP-SBX-1234. Read a.py twice and inspected shot.png."}]}"#;
        let parsed = parse_curate_response(raw, &groups, &cands, settings.max_note_chars).unwrap();
        let planned = build_curate_plan(&groups, &cands, &parsed);
        assert_eq!(planned.spans.len(), 1);
        match validate_and_preview(&proj, &branch, &planned, settings, 12_000, Some(12_000), false) {
            PreviewOutcome::Commit(commit) => {
                assert_eq!(commit.condensed_spans, 1);
                assert_eq!(commit.condensed_steps, 5);
                assert!(commit.after_tokens < 6_000, "expected big reduction, got {}", commit.after_tokens);
                // Apply edits to session and verify latest user + protected tail survive verbatim
                // with zero orphaned ToolResults.
                for (target_id, replacement) in commit.edits {
                    let entry = SessionEntry::ContextEdit { base: session.next_base(), target_id, replacement };
                    session.append(entry).unwrap();
                }
                let after = session.projection();
                let msgs: Vec<&AgentMessage> = after.iter().flat_map(|p| p.messages.iter()).collect();
                assert!(msgs.iter().any(|m| matches!(m, AgentMessage::User(u) if u.content.text().contains("latest active user task"))));
                assert!(msgs.iter().any(|m| matches!(m, AgentMessage::User(u) if u.content.text().contains("LMP-SBX-1234"))));
                // Every surviving ToolResult must have its owning ToolCall still present.
                let call_ids: HashSet<&str> = msgs.iter().filter_map(|m| match m {
                    AgentMessage::Assistant(a) => Some(a.content.iter().filter_map(|b| match b {
                        Content::ToolCall { id, .. } => Some(id.as_str()),
                        _ => None,
                    })),
                    _ => None,
                }).flatten().collect();
                for m in &msgs {
                    if let AgentMessage::ToolResult(tr) = m {
                        assert!(call_ids.contains(tr.tool_call_id.as_str()), "orphaned tool result {}", tr.tool_call_id);
                    }
                }
            }
            PreviewOutcome::Insufficient { before_tokens, after_tokens } => {
                panic!("expected Commit, got Insufficient {before_tokens} -> {after_tokens}");
            }
        }
    }

    #[test]
    fn prefix_altered_marks_only_assistants_after_edited_target_before_edit() {
        let mut session = make_session_with_tools();
        // Identify the 2nd tool result (c2) and append a ContextEdit targeting it, then a new assistant after the edit.
        let target_id = {
            let proj = session.projection();
            let cands = eligible_candidates(&proj, CompactionPruneSettings::default());
            cands[1].entry_id.clone()
        };
        session
            .append(SessionEntry::ContextEdit {
                base: session.next_base(),
                target_id,
                replacement: Some(crate::session::ContextReplacement {
                    content: json!([{"type": "text", "text": "[pruned]"}]),
                }),
            })
            .unwrap();
        // Assistant produced AFTER the ContextEdit was generated against the edited prefix -> must stay prefix_altered == false!
        session
            .append(SessionEntry::Message {
                base: session.next_base(),
                message: AgentMessage::Assistant(AssistantMessage {
                    content: vec![Content::Text { text: "post-edit".into(), text_signature: None }],
                    api: "anthropic-messages".into(),
                    provider: "anthropic".into(),
                    model: "claude".into(),
                    response_model: None,
                    response_id: None,
                    request_not_sent: false,
                    provider_thinking_level: None,
                    thinking_level: None,
                    usage: Usage::default(),
                    stop_reason: StopReason::Stop,
                    error_kind: None,
                    error_message: None,
                    raw_stop_reason: None,
                    end_turn: None,
                    timestamp: 99,
                    duration_ms: None,
                    prefix_altered: false,
                }),
            })
            .unwrap();

        let flags: Vec<bool> = session
            .projection()
            .into_iter()
            .flat_map(|p| p.messages)
            .filter_map(|m| match m {
                AgentMessage::Assistant(a) => Some(a.prefix_altered),
                _ => None,
            })
            .collect();
        // 6 assistants before edit: first 3 (t0, t1, t2) are at or before c2 (t2's result), next 3 (t3, t4, t5) are between c2 and edit,
        // and the 7th assistant is AFTER the edit.
        assert_eq!(flags, vec![false, false, false, true, true, true, false]);
    }
}
