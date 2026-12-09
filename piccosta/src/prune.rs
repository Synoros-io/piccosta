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
const MAX_RECORD_ITEMS: usize = 24;
const RECORD_NOTE_PREVIEW_CHARS: usize = 140;
const ARG_PREVIEW_CHARS: usize = 72;
const EXCERPT_CHARS: usize = 96;
const LOW_WATER_SHARE: f64 = 0.90;
const MIN_SAVING_SHARE: f64 = 0.10;
const ALREADY_PRUNED_PREFIX: &str = "[pruned";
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

#[derive(Debug, Clone)]
pub struct PreviewCommit {
    pub edits: Vec<(String, ContextReplacement)>,
    pub before_tokens: u64,
    pub after_tokens: u64,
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
    let dropped = data.get("dropped").and_then(Value::as_u64).unwrap_or(0);
    let noted = data.get("noted").and_then(Value::as_u64).unwrap_or(0);
    let calls = data.get("toolCallsTrimmed").and_then(Value::as_u64).unwrap_or(0);
    let before = data.get("tokensBefore").and_then(Value::as_u64).unwrap_or(0);
    let after = data.get("tokensAfter").and_then(Value::as_u64).unwrap_or(0);
    let mut parts = Vec::new();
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
    pub drop: Vec<String>,
    pub notes: HashMap<String, String>,
}

// Whether a provider API supports an independent background warm-cache curation fork without
// touching the foreground connection or mutating remote child state.
pub fn supports_background_curate(api: &str) -> bool {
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
                _ => {
                    active_owner = None;
                }
            }
        }
    }

    let eligible_groups = groups.len().saturating_sub(settings.protect_turns);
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
    if !matches!(name, "python" | "write" | "edit") {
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
        "write" => {
            if let Some(val) = next.get("content").and_then(Value::as_str)
                && val.len() >= TOOLCALL_FIELD_MIN_CHARS
                && !val.trim_start().starts_with(ALREADY_PRUNED_PREFIX)
            {
                let len = val.len();
                next.insert("content".into(), Value::String(stub("content", len)));
                changed = true;
            }
        }
        "edit" => {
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

// Total estimated tokens across eligible ToolResult candidates plus bulky old ToolCall arguments.
pub fn eligible_tokens(projection: &[ProjectedEntry<'_>], settings: CompactionPruneSettings) -> u64 {
    let res_tokens: u64 = eligible_candidates(projection, settings).iter().map(|c| c.est_tokens).sum();
    res_tokens.saturating_add(eligible_toolcall_tokens(projection, settings))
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

// Build the single appended user message for background warm-cache curation.
pub fn curate_prompt(candidates: &[Candidate], settings: CompactionPruneSettings) -> UserMessage {
    let mut manifest = String::new();
    for c in candidates {
        use std::fmt::Write as _;
        let kind = if c.text_only { "" } else { " [has image]" };
        let _ = writeln!(
            &mut manifest,
            "- {} | {} `{}` | ~{} tok{} | excerpt: {}",
            c.handle, c.tool_name, c.arg_summary, c.est_tokens, kind, c.excerpt
        );
    }
    let text = format!(
        "piccosta context curation (background maintenance). STOP working on the current task and call NO tools.\n\
         \n\
         User messages, assistant replies, recent turns, and small/medium tool outputs are ALREADY kept verbatim.\n\
         Below are ONLY the older bulky tool outputs eligible for pruning. Any handle you omit stays verbatim (keep-by-default).\n\
         \n\
         Reply with ONE JSON object and nothing else:\n\
         {{\"drop\": [\"c1\", ...], \"notes\": {{\"c2\": \"exact verbatim facts needed from c2\"}}}}\n\
         \n\
         Rules:\n\
         - Put a handle in \"drop\" ONLY if it is bulk noise / already-processed file reads whose content can be re-read from disk or is no longer needed.\n\
         - Put a handle in \"notes\" if it is bulky BUT contains specific facts, rules, constraints, numeric limits, format requirements, paths, non-secret identifiers (such as config, routing, header, merchant, or sandbox IDs), or non-obvious findings. Preserve non-secret identifiers verbatim. Record raw measured numbers, exact commands/configs, and file paths — never unverified conclusions or \"impossible\" claims; keep measured output separate from hypotheses (source code must be re-read from disk before ruling out an approach). For any secret or credential (such as private keys, passwords, API keys, session cookies, or OAuth tokens), record only its authorized retrieval source, never its value. Keep each note concise (<= {} chars) with exact verbatim values.\n\
         - Omit a handle from BOTH \"drop\" and \"notes\" if you still need it word-for-word (active file/spec) or are unsure.\n\
         - Never put the same handle in both \"drop\" and \"notes\".\n\
         \n\
         Eligible bulky tool outputs:\n\
         {}",
        settings.max_note_chars, manifest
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
struct RawCurate {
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
// JSON object with unique `drop`/`notes` fields and unique note keys; rejects arrays, unknown or
// duplicate fields, multiple/truncated/trailing values, and drop/notes overlap; ignores unknown
// handles; caps note characters Unicode-safely.
pub fn parse_curate_response(raw: &str, candidates: &[Candidate], max_note_chars: usize) -> Result<ParsedCurate, String> {
    let parsed = parse_raw_curate(raw)?;
    let valid_handles: HashSet<&str> = candidates.iter().map(|c| c.handle.as_str()).collect();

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

    Ok(ParsedCurate { drop: drop_list, notes })
}

pub fn build_curate_edits(candidates: &[Candidate], parsed: &ParsedCurate) -> Vec<PlannedEdit> {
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
    edits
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
    planned: &[PlannedEdit],
    settings: CompactionPruneSettings,
    effective_threshold: u64,
    reported_tokens: Option<u64>,
    rotates_fresh: bool,
) -> PreviewOutcome {
    let current = eligible_candidates(projection, settings);
    let current_by_id: HashMap<&str, &Candidate> = current.iter().map(|c| (c.entry_id.as_str(), c)).collect();

    let mut valid_edits: Vec<(String, ContextReplacement)> = Vec::new();
    let mut replacement_by_id: HashMap<&str, &str> = HashMap::new();
    let mut dropped = 0usize;
    let mut noted = 0usize;
    let mut items: Vec<String> = Vec::new();

    for edit in planned {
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
        valid_edits.push((
            edit.entry_id.clone(),
            ContextReplacement { content: json!([{"type": "text", "text": edit.replacement_text}]) },
        ));
    }
    let toolcall_edits = plan_bulky_toolcall_edits(projection, settings);
    let mut toolcall_by_id: HashMap<&str, &[Content]> = HashMap::new();
    let mut tool_calls_trimmed = 0usize;
    for tc in &toolcall_edits {
        if let Ok(content) = serde_json::to_value(&tc.new_content) {
            toolcall_by_id.insert(tc.entry_id.as_str(), tc.new_content.as_slice());
            tool_calls_trimmed += tc.trimmed_calls;
            for item in &tc.summary_items {
                if items.len() < MAX_RECORD_ITEMS {
                    items.push(item.clone());
                }
            }
            valid_edits.push((tc.entry_id.clone(), ContextReplacement { content }));
        }
    }
    let total_items = dropped + noted + tool_calls_trimmed;
    if total_items > MAX_RECORD_ITEMS {
        items.push(format!("… and {} more", total_items - MAX_RECORD_ITEMS));
    }

    // Estimate before/after strictly on the exact same `compaction::estimate_tokens` estimator
    // (UTF-16 units) over the whole projection, so growth is subtracted and emoji/surrogates match.
    let before_char_est = compaction::estimate_projected_context_tokens(projection, branch).tokens;
    let mut before_raw_tokens: u64 = 0;
    let mut after_raw_tokens: u64 = 0;
    for entry in projection {
        let replacement = replacement_by_id.get(entry.source.id());
        let tc_replacement = toolcall_by_id.get(entry.source.id());
        for message in &entry.messages {
            let old_tok = compaction::estimate_tokens(message);
            before_raw_tokens = before_raw_tokens.saturating_add(old_tok);
            let new_tok = if let (Some(new_text), AgentMessage::ToolResult(result)) = (replacement, message) {
                let mut replaced = result.clone();
                replaced.content = vec![Content::text((*new_text).to_string())];
                compaction::estimate_tokens(&AgentMessage::ToolResult(replaced))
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
        PreviewOutcome::Commit(PreviewCommit { edits: valid_edits, before_tokens, after_tokens, dropped, noted, tool_calls_trimmed, items })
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
        let cands = eligible_candidates(&proj, settings);

        // Overlap must fail validation
        let overlap = r#"{"drop": ["c1"], "notes": {"c1": "oops"}}"#;
        assert!(parse_curate_response(overlap, &cands, settings.max_note_chars).is_err());

        // Truncated outer object containing a valid inner object MUST be rejected (never retry inside nested braces)
        let truncated_nested = r#"{"notes":{"drop":["c1"]}"#;
        assert!(parse_curate_response(truncated_nested, &cands, settings.max_note_chars).is_err());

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
            assert!(parse_curate_response(bad, &cands, settings.max_note_chars).is_err(), "expected err for {bad:?}");
        }
        let secret_fence_err = parse_curate_response("```SECRET_HEADER_TOKEN\n{\"drop\":[\"c1\"]}\n```", &cands, settings.max_note_chars)
            .unwrap_err();
        assert!(!secret_fence_err.contains("SECRET_HEADER_TOKEN"));

        // Valid single fenced JSON object (drop c1 + note c2; omit c3 -> kept verbatim!)
        let good = "```json\n{\"drop\": [\"c1\", \"unknown\"], \"notes\": {\"c2\": \"cap 450 ms\"}}\n```";
        let parsed = parse_curate_response(good, &cands, settings.max_note_chars).unwrap();
        assert_eq!(parsed.drop, vec!["c1"]);
        assert_eq!(parsed.notes.get("c2").map(String::as_str), Some("cap 450 ms"));
        let planned = build_curate_edits(&cands, &parsed);
        assert_eq!(planned.len(), 2);

        // With threshold 12_000 and reported 12_000, freeing ~3900 tokens drops to ~8100 (< 85% = 10_200, >= 10% = 1200) -> Commit!
        match validate_and_preview(&proj, &branch, &planned, settings, 12_000, Some(12_000), false) {
            PreviewOutcome::Commit(commit) => {
                assert_eq!(commit.dropped, 1);
                assert_eq!(commit.noted, 1);
                assert!(commit.after_tokens < 10_200);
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
