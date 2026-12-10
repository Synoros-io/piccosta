// Self-managed context editing: let the model inspect, summarize or omit bulky entries in its
// active context via append-only SessionEntry::ContextEdit records while keeping the immutable
// session journal intact. User messages stay verbatim; custom harness notices cannot be rewritten
// in place; tool-call / tool-result pairing is tracked per owning assistant so edits never break
// provider API invariants.

use super::{Tool, ToolContext, ToolFuture, ToolOutput};
use crate::compaction;
use crate::message::{AgentMessage, Content, ToolDefinition};
use crate::session::{ContextReplacement, ProjectedEntry, SessionEntry};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

pub const NAME: &str = "context";
const DEFAULT_READ_CHARS: usize = 12_000;
const MAX_READ_CHARS: usize = 100_000;
const PREVIEW_CHARS: usize = 80;
const OMITTED_STUB: &str = "[omitted]";
const INACTIVE_TURN_ERROR: &str = "Context inspection and edits are only allowed during the foreground turn that started them.";

#[derive(Debug, Clone)]
pub struct PendingEdit {
    pub target_id: String,
    pub replacement: Option<ContextReplacement>,
}

#[derive(Debug, Clone)]
enum EntryKind {
    Assistant { has_calls: bool, playable: bool },
    // `owner` is the slot of the immediately owning Assistant entry in `entries`, if any.
    ToolResult { owner: Option<usize>, tool_name: String },
    Custom { custom_type: String },
    BashExecution,
    BranchSummary,
    Protected,
}

#[derive(Debug, Clone)]
struct EntryView {
    id: String,
    kind: EntryKind,
    tokens: u64,
    text: String,
    omitted: bool,
}

#[derive(Default)]
struct State {
    // Monotonic foreground turn id; a detached python cell keeps its older turn id and cannot
    // inspect or mutate a later turn's context.
    next_turn: u64,
    active_turn: Option<u64>,
    entries: Vec<EntryView>,
    context_window: u64,
    compact_threshold: u64,
    pending: Vec<PendingEdit>,
    compact_request: Option<Option<String>>,
}

// Per-session snapshot and edit queue shared between the agent loop and direct or python-nested
// `context` tool calls.
#[derive(Default)]
pub struct ContextShared {
    inner: Mutex<State>,
}

impl ContextShared {
    // Snapshot the active projection before running a turn's tools, excluding the current in-flight
    // assistant entry (whose tool calls are about to run) and entries omitted from model context.
    pub fn begin_turn(
        &self,
        projection: &[ProjectedEntry<'_>],
        exclude_id: &str,
        context_window: u64,
        compact_threshold: u64,
    ) -> u64 {
        let mut entries: Vec<EntryView> = Vec::new();
        // Track the immediately preceding assistant turn and its tool-call IDs so each ToolResult
        // binds to its exact owning assistant rather than a session-wide call ID.
        let mut current_assistant: Option<(usize, HashSet<String>)> = None;
        for projected in projection {
            if projected.messages.is_empty() || projected.source.id() == exclude_id {
                continue;
            }
            // Skip entries that `to_model_messages` omits from the wire transcript.
            if matches!(
                projected.messages.first(),
                Some(AgentMessage::BashExecution(exec)) if exec.exclude_from_context == Some(true)
            ) || matches!(
                projected.messages.first(),
                Some(AgentMessage::Custom(custom)) if custom.custom_type == crate::intent_review::RECORD
            ) {
                continue;
            }
            let slot = entries.len();
            let kind = classify(projected.source, &projected.messages, slot, &mut current_assistant);
            let tokens: u64 = projected.messages.iter().map(compaction::estimate_tokens).sum();
            let text = render_messages(&projected.messages);
            entries.push(EntryView { id: projected.source.id().to_string(), kind, tokens, text, omitted: false });
        }
        let mut state = self.inner.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        state.next_turn = state.next_turn.wrapping_add(1).max(1);
        let turn = state.next_turn;
        state.active_turn = Some(turn);
        state.entries = entries;
        state.context_window = context_window;
        state.compact_threshold = compact_threshold;
        state.pending.clear();
        state.compact_request = None;
        turn
    }

    // End the foreground turn and take any edits queued by `context` calls during it.
    pub fn end_turn(&self) -> Vec<PendingEdit> {
        let mut state = self.inner.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        state.active_turn = None;
        std::mem::take(&mut state.pending)
    }

    // Non-blocking model-initiated warm background compaction fork from the current cache point.
    fn request_compact(&self, turn: Option<u64>, focus: Option<String>) -> Result<String, String> {
        let mut state = self.inner.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if turn.is_none() || state.active_turn != turn {
            return Err(INACTIVE_TURN_ERROR.into());
        }
        let cleaned = focus.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
        state.compact_request = Some(cleaned);
        Ok("Warm background compaction queued from this cache point; keep working — older finished phases will condense in the background and swap in seamlessly while keeping your newly appended tail.".into())
    }

    pub fn take_compact_request(&self) -> Option<Option<String>> {
        let mut state = self.inner.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        state.compact_request.take()
    }

    fn list(&self, turn: Option<u64>, min_tokens: u64) -> Result<String, String> {
        let state = self.inner.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if turn.is_none() || state.active_turn != turn {
            return Err(INACTIVE_TURN_ERROR.into());
        }
        let total: u64 = state.entries.iter().filter(|entry| !entry.omitted).map(|entry| entry.tokens).sum();
        let editable: Vec<&EntryView> = state
            .entries
            .iter()
            .filter(|entry| !entry.omitted && !matches!(entry.kind, EntryKind::Protected) && entry.tokens >= min_tokens)
            .collect();
        let mut header = format!("Context: ~{}", format_tokens(total));
        if state.context_window > 0 {
            let pct = (total as f64 / state.context_window as f64 * 100.0).round() as u64;
            header.push_str(&format!("/{} ({pct}%)", format_tokens(state.context_window)));
        }
        if state.compact_threshold > 0 {
            header.push_str(&format!(", compacts ~{}", format_tokens(state.compact_threshold)));
        }
        let filter = if min_tokens > 0 { format!(" with >= {min_tokens} tok") } else { String::new() };
        let mut lines = vec![format!("{header}. {} editable entries{filter}:", editable.len())];
        for entry in editable {
            lines.push(format!("{} | {} | ~{} tok | {}", entry.id, role_label(&entry.kind), entry.tokens, preview(&entry.text)));
        }
        Ok(lines.join("\n"))
    }

    fn read(&self, turn: Option<u64>, id: &str, max_chars: usize) -> Result<String, String> {
        let state = self.inner.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if turn.is_none() || state.active_turn != turn {
            return Err(INACTIVE_TURN_ERROR.into());
        }
        let entry = state
            .entries
            .iter()
            .find(|entry| entry.id == id && !entry.omitted)
            .ok_or_else(|| format!("Entry \"{id}\" is not in active context."))?;
        if matches!(entry.kind, EntryKind::Protected) {
            return Err(format!("Entry \"{id}\" is protected and cannot be inspected or edited here."));
        }
        let limit = max_chars.clamp(1, MAX_READ_CHARS);
        let total_chars = entry.text.chars().count();
        let body: String = entry.text.chars().take(limit).collect();
        let tail = if total_chars > limit { format!("\n\n[truncated at {limit} of {total_chars} chars]") } else { String::new() };
        Ok(format!("[{} | {} | ~{} tok]\n{body}{tail}", entry.id, role_label(&entry.kind), entry.tokens))
    }

    fn replace(&self, turn: Option<u64>, edits: &[(String, String)]) -> Result<String, String> {
        if edits.is_empty() {
            return Err("edits must be a non-empty list of {id, text} objects.".into());
        }
        let mut state = self.inner.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if turn.is_none() || state.active_turn != turn {
            return Err(INACTIVE_TURN_ERROR.into());
        }
        let index: HashMap<&str, usize> = state.entries.iter().enumerate().map(|(i, entry)| (entry.id.as_str(), i)).collect();
        let mut seen = HashSet::new();
        let mut validated = Vec::with_capacity(edits.len());
        for (id, text) in edits {
            if !seen.insert(id.as_str()) {
                return Err(format!("Duplicate entry id \"{id}\" in replace batch."));
            }
            if text.trim().is_empty() {
                return Err(format!("Replacement text for \"{id}\" cannot be empty; use omit instead."));
            }
            let Some(&slot) = index.get(id.as_str()) else {
                return Err(format!("Entry \"{id}\" is not in active context."));
            };
            let entry = &state.entries[slot];
            if entry.omitted {
                return Err(format!("Entry \"{id}\" is already omitted."));
            }
            // Only ToolResult and text-only Assistant entries can be replaced in place; User
            // messages stay verbatim, and Custom notices cannot have forged text placed inside
            // their authenticated envelope.
            match &entry.kind {
                EntryKind::Protected => return Err(format!("Entry \"{id}\" is protected and cannot be edited.")),
                EntryKind::Assistant { has_calls: true, .. } => {
                    return Err(format!(
                        "Cannot replace assistant entry \"{id}\" because it contains tool calls; replace its tool result entries instead, or omit \"{id}\" to drop the whole call/result group."
                    ));
                }
                EntryKind::Custom { .. } | EntryKind::BashExecution | EntryKind::BranchSummary => {
                    return Err(format!("Entry \"{id}\" ({}) cannot be replaced in place; use omit instead.", role_label(&entry.kind)));
                }
                EntryKind::Assistant { has_calls: false, .. } | EntryKind::ToolResult { .. } => {
                    validated.push((slot, id.clone(), text.clone()));
                }
            }
        }
        let mut saved: i64 = 0;
        for (slot, id, text) in validated {
            let old_tokens = state.entries[slot].tokens;
            let new_tokens = estimate_text_tokens(&text);
            saved += old_tokens as i64 - new_tokens as i64;
            state.entries[slot].text = text.clone();
            state.entries[slot].tokens = new_tokens;
            state.pending.push(PendingEdit { target_id: id, replacement: Some(ContextReplacement { content: Value::String(text) }) });
        }
        Ok(format!("Replaced {} entr{} (net ~{} tokens saved).", edits.len(), if edits.len() == 1 { "y" } else { "ies" }, saved.max(0)))
    }

    fn omit(&self, turn: Option<u64>, ids: &[String]) -> Result<String, String> {
        if ids.is_empty() {
            return Err("ids must be a non-empty list of entry ids.".into());
        }
        let mut state = self.inner.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if turn.is_none() || state.active_turn != turn {
            return Err(INACTIVE_TURN_ERROR.into());
        }
        let index: HashMap<&str, usize> = state.entries.iter().enumerate().map(|(i, entry)| (entry.id.as_str(), i)).collect();
        let mut requested = Vec::new();
        let mut seen = HashSet::new();
        for id in ids {
            if !seen.insert(id.as_str()) {
                continue;
            }
            let Some(&slot) = index.get(id.as_str()) else {
                return Err(format!("Entry \"{id}\" is not in active context."));
            };
            let entry = &state.entries[slot];
            if entry.omitted {
                return Err(format!("Entry \"{id}\" is already omitted."));
            }
            if matches!(entry.kind, EntryKind::Protected) {
                return Err(format!("Entry \"{id}\" is protected and cannot be omitted."));
            }
            requested.push(slot);
        }
        // Any omitted assistant with tool calls must also omit every paired tool result owned by
        // that assistant slot.
        let mut omitted_assistants: HashSet<usize> = HashSet::new();
        let mut omit_slots: HashSet<usize> = HashSet::new();
        for &slot in &requested {
            if let EntryKind::Assistant { has_calls, .. } = &state.entries[slot].kind {
                omit_slots.insert(slot);
                if *has_calls {
                    omitted_assistants.insert(slot);
                }
            }
        }
        for (slot, entry) in state.entries.iter().enumerate() {
            if !entry.omitted
                && let EntryKind::ToolResult { owner: Some(owner), .. } = entry.kind
                && omitted_assistants.contains(&owner)
            {
                omit_slots.insert(slot);
            }
        }
        let mut stub_slots: HashSet<usize> = HashSet::new();
        for &slot in &requested {
            if omit_slots.contains(&slot) {
                continue;
            }
            match state.entries[slot].kind {
                EntryKind::ToolResult { owner: Some(owner), .. } if !state.entries[owner].omitted && !omit_slots.contains(&owner) => {
                    stub_slots.insert(slot);
                }
                _ => {
                    omit_slots.insert(slot);
                }
            }
        }
        // Write ToolResult omissions before their owning Assistant omission so a crash mid-batch
        // leaves a missing-result turn (which transform.rs repairs) rather than an orphaned result.
        let mut ordered_omit: Vec<usize> = omit_slots.into_iter().collect();
        ordered_omit.sort_unstable_by_key(|&slot| (matches!(state.entries[slot].kind, EntryKind::Assistant { .. }), slot));
        let mut ordered_stub: Vec<usize> = stub_slots.into_iter().collect();
        ordered_stub.sort_unstable();
        let mut saved: i64 = 0;
        for &slot in &ordered_omit {
            let id = state.entries[slot].id.clone();
            saved += state.entries[slot].tokens as i64;
            state.entries[slot].omitted = true;
            state.entries[slot].tokens = 0;
            state.pending.push(PendingEdit { target_id: id, replacement: None });
        }
        let stub_tokens = estimate_text_tokens(OMITTED_STUB);
        let mut stubbed_count = 0usize;
        for &slot in &ordered_stub {
            if state.entries[slot].text == OMITTED_STUB {
                continue;
            }
            let id = state.entries[slot].id.clone();
            saved += state.entries[slot].tokens as i64 - stub_tokens as i64;
            state.entries[slot].text = OMITTED_STUB.into();
            state.entries[slot].tokens = stub_tokens;
            state.pending.push(PendingEdit { target_id: id, replacement: Some(ContextReplacement { content: Value::String(OMITTED_STUB.into()) }) });
            stubbed_count += 1;
        }
        let mut summary = format!("Omitted {}", ordered_omit.len());
        if stubbed_count > 0 {
            summary.push_str(&format!(", stubbed {stubbed_count} tool result(s) to preserve call pairing"));
        }
        summary.push_str(&format!(" (net ~{} tokens saved).", saved.max(0)));
        Ok(summary)
    }

    // Collapse a contiguous completed span of non-protected entries `[from_id..=to_id]` into a
    // single text-only Assistant note on `from_id`, omitting the remaining entries in the span
    // (including all paired ToolResults of assistants inside the span). Never crosses a protected
    // entry (`User`, `System`, `Compaction`) and refuses to orphan boundary ToolResults.
    fn condense(&self, turn: Option<u64>, from_id: &str, to_id: &str, text: &str) -> Result<String, String> {
        let note = text.trim();
        if note.is_empty() {
            return Err("condense requires non-empty text.".into());
        }
        let mut state = self.inner.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if turn.is_none() || state.active_turn != turn {
            return Err(INACTIVE_TURN_ERROR.into());
        }
        let index: HashMap<&str, usize> = state.entries.iter().enumerate().map(|(i, entry)| (entry.id.as_str(), i)).collect();
        let Some(&start) = index.get(from_id) else {
            return Err(format!("Entry \"{from_id}\" is not in active context."));
        };
        let Some(&end) = index.get(to_id) else {
            return Err(format!("Entry \"{to_id}\" is not in active context."));
        };
        if start > end {
            return Err(format!("from_id \"{from_id}\" comes after to_id \"{to_id}\"."));
        }
        if state.entries[start].omitted {
            return Err(format!("Entry \"{from_id}\" is already omitted."));
        }
        match state.entries[start].kind {
            EntryKind::Assistant { playable: true, .. } => {}
            EntryKind::Assistant { playable: false, .. } => {
                return Err(format!("condense from_id \"{from_id}\" is an error/aborted assistant turn and cannot anchor a condensed note; pick the next completed assistant entry."));
            }
            _ => {
                return Err(format!("condense from_id \"{from_id}\" must be an assistant entry (got {}).", role_label(&state.entries[start].kind)));
            }
        }
        let mut assistants_in_span: HashSet<usize> = HashSet::new();
        let mut span_slots: HashSet<usize> = HashSet::new();
        for slot in start..=end {
            let entry = &state.entries[slot];
            if entry.omitted {
                continue;
            }
            match entry.kind {
                EntryKind::Protected => {
                    return Err(format!("Cannot condense across protected entry \"{}\" (user/system/compaction stay verbatim).", entry.id));
                }
                EntryKind::Custom { .. } | EntryKind::BashExecution | EntryKind::BranchSummary => {
                    return Err(format!("Cannot condense across {} entry \"{}\"; split the range around it or omit it explicitly.", role_label(&entry.kind), entry.id));
                }
                EntryKind::ToolResult { owner: Some(owner), .. } if owner < start => {
                    return Err(format!("Entry \"{}\" is a tool result owned by assistant \"{}\" before from_id; start the range at that assistant instead.", entry.id, state.entries[owner].id));
                }
                EntryKind::Assistant { .. } => {
                    assistants_in_span.insert(slot);
                }
                EntryKind::ToolResult { .. } => {}
            }
            span_slots.insert(slot);
        }
        // Automatically include paired ToolResults owned by assistants in the span so none orphan.
        for (slot, entry) in state.entries.iter().enumerate() {
            if !entry.omitted
                && let EntryKind::ToolResult { owner: Some(owner), .. } = entry.kind
                && assistants_in_span.contains(&owner)
            {
                span_slots.insert(slot);
            }
        }
        let mut omit_slots: Vec<usize> = span_slots.iter().copied().filter(|&s| s != start).collect();
        // Omit ToolResults before Assistants so even a partial replay never sees an orphaned result.
        omit_slots.sort_unstable_by_key(|&slot| (matches!(state.entries[slot].kind, EntryKind::Assistant { .. }), slot));

        let total_entries = 1 + omit_slots.len();
        let before_tokens: u64 = std::iter::once(start).chain(omit_slots.iter().copied()).map(|s| state.entries[s].tokens).sum();
        let body = format!("[condensed {total_entries} entries (~{} tok)]\n{note}", format_tokens(before_tokens));
        let new_tokens = estimate_text_tokens(&body);
        if new_tokens >= before_tokens {
            return Err(format!("condense replacement (~{} tok) is not smaller than the selected span (~{} tok); write a shorter summary or widen the span.", format_tokens(new_tokens), format_tokens(before_tokens)));
        }

        for &slot in &omit_slots {
            let id = state.entries[slot].id.clone();
            state.entries[slot].omitted = true;
            state.entries[slot].tokens = 0;
            state.pending.push(PendingEdit { target_id: id, replacement: None });
        }
        let anchor_id = state.entries[start].id.clone();
        state.entries[start].kind = EntryKind::Assistant { has_calls: false, playable: true };
        state.entries[start].text = body.clone();
        state.entries[start].tokens = new_tokens;
        state.pending.push(PendingEdit {
            target_id: anchor_id,
            replacement: Some(ContextReplacement { content: json!([{"type": "text", "text": body}]) }),
        });

        let saved = before_tokens.saturating_sub(new_tokens);
        Ok(format!("Condensed {total_entries} entries ({} → {} tokens, net ~{} saved).", format_tokens(before_tokens), format_tokens(new_tokens), format_tokens(saved)))
    }
}

pub struct ContextTool;

impl Tool for ContextTool {
    fn name(&self) -> &str {
        NAME
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: NAME.into(),
            description: "Inspect or prune your active conversation context (the journal on disk stays intact; user messages stay verbatim). Actions: list (entry ids, roles, estimated tokens and previews; optional min_tokens), read (full text of one id; optional max_chars), replace (replace tool results or text-only assistant turns via edits=[{id, text}]), omit (drop entries by ids; tool results become \"[omitted]\" unless their assistant turn is also omitted), condense (collapse a completed contiguous span of assistant+tool entries [from_id..=to_id] into one concise verbatim-fact note without crossing any user message), compact (non-blocking: fork a warm background copy from this cache point to condense older finished phases while you keep working — ideal right after finishing a phase or starting a long background job; optional focus says what to prioritize; swaps in seamlessly with your newly appended tail preserved). Editing older entries rewrites prompt cache from that point forward, so batch large stale outputs or trigger compact at natural phase boundaries.".into(),
            parameters: json!({
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": {"type": "string", "enum": ["list", "read", "replace", "omit", "condense", "compact"]},
                    "min_tokens": {"type": "integer", "description": "For list: only show entries at or above this estimated token size"},
                    "id": {"type": "string", "description": "For read: entry id"},
                    "max_chars": {"type": "integer", "description": "For read: max characters to return (default 12000)"},
                    "edits": {
                        "type": "array",
                        "description": "For replace: entries to replace with concise text",
                        "items": {
                            "type": "object",
                            "required": ["id", "text"],
                            "properties": {
                                "id": {"type": "string"},
                                "text": {"type": "string"}
                            }
                        }
                    },
                    "ids": {
                        "type": "array",
                        "description": "For omit: entry ids to drop from active context",
                        "items": {"type": "string"}
                    },
                    "from_id": {"type": "string", "description": "For condense: first assistant entry id of the completed span to collapse"},
                    "to_id": {"type": "string", "description": "For condense: last entry id of the completed span to collapse (inclusive; paired tool results are included automatically)"},
                    "text": {"type": "string", "description": "For condense: concise verbatim-fact summary replacing the span"},
                    "focus": {"type": "string", "description": "For compact: optional focus instructions telling the warm background fork what facts/decisions to prioritize preserving"}
                }
            }),
            constrained_sampling: None,
        }
    }

    fn prompt_snippet(&self) -> Option<&str> {
        Some("inspect, summarize or omit bulky entries from active context, or trigger non-blocking warm background compaction")
    }

    fn prompt_guidelines(&self) -> &'static [&'static str] {
        &[
            "When `[context: ...]` climbs past ~80–85% of the `prune` / `compact` mark and you finish a phase or start a long background job, call `context(action=\"compact\", focus=\"...\")` (non-blocking) listing key verbatim facts/rules to keep so a warm background fork compacts earlier turns while you keep working; avoid compacting before ~70% so prompt cache stays warm",
        ]
    }

    // Edits only this session's projection, never project files or commands.
    fn read_only(&self) -> bool {
        true
    }

    fn execute<'a>(&'a self, arguments: Map<String, Value>, context: &'a ToolContext) -> ToolFuture<'a> {
        Box::pin(async move {
            let action = arguments.get("action").and_then(Value::as_str).unwrap_or_default();
            let turn = context.context_turn;
            let text = match action {
                "list" => {
                    let min_tokens = arguments.get("min_tokens").and_then(Value::as_u64).unwrap_or(0);
                    context.shared.context.list(turn, min_tokens)?
                }
                "read" => {
                    let id = arguments.get("id").and_then(Value::as_str).ok_or("read requires id")?;
                    let max_chars = arguments.get("max_chars").and_then(Value::as_u64).map_or(DEFAULT_READ_CHARS, |n| n as usize);
                    context.shared.context.read(turn, id, max_chars)?
                }
                "replace" => {
                    let items = arguments.get("edits").and_then(Value::as_array).ok_or("replace requires edits")?;
                    let mut edits = Vec::with_capacity(items.len());
                    for item in items {
                        let id = item.get("id").and_then(Value::as_str).ok_or("each edit requires string id")?;
                        let text = item.get("text").and_then(Value::as_str).ok_or("each edit requires string text")?;
                        edits.push((id.to_string(), text.to_string()));
                    }
                    context.shared.context.replace(turn, &edits)?
                }
                "omit" => {
                    let items = arguments.get("ids").and_then(Value::as_array).ok_or("omit requires ids")?;
                    let mut ids = Vec::with_capacity(items.len());
                    for item in items {
                        let id = item.as_str().ok_or("ids must be strings")?;
                        ids.push(id.to_string());
                    }
                    context.shared.context.omit(turn, &ids)?
                }
                "condense" => {
                    let from_id = arguments.get("from_id").and_then(Value::as_str).ok_or("condense requires from_id")?;
                    let to_id = arguments.get("to_id").and_then(Value::as_str).ok_or("condense requires to_id")?;
                    let note = arguments.get("text").and_then(Value::as_str).ok_or("condense requires text")?;
                    context.shared.context.condense(turn, from_id, to_id, note)?
                }
                "compact" => {
                    let focus = arguments.get("focus").and_then(Value::as_str).map(str::to_string);
                    context.shared.context.request_compact(turn, focus)?
                }
                other => return Err(format!("Unknown context action \"{other}\": list, read, replace, omit, condense or compact")),
            };
            Ok(ToolOutput { content: vec![Content::text(text)], details: None, is_error: false })
        })
    }
}

fn classify(
    source: &SessionEntry,
    messages: &[AgentMessage],
    slot: usize,
    current_assistant: &mut Option<(usize, HashSet<String>)>,
) -> EntryKind {
    if matches!(source, SessionEntry::Compaction { .. }) {
        *current_assistant = None;
        return EntryKind::Protected;
    }
    match messages.first() {
        Some(AgentMessage::System(_)) => EntryKind::Protected,
        Some(AgentMessage::CompactionSummary(_)) | Some(AgentMessage::User(_)) | None => {
            *current_assistant = None;
            EntryKind::Protected
        }
        Some(AgentMessage::Assistant(assistant)) => {
            let call_ids: HashSet<String> = assistant
                .content
                .iter()
                .filter_map(|block| match block {
                    Content::ToolCall { id, .. } => Some(id.clone()),
                    _ => None,
                })
                .collect();
            let has_calls = !call_ids.is_empty();
            let playable = !matches!(assistant.stop_reason, crate::message::StopReason::Error | crate::message::StopReason::Aborted);
            *current_assistant = has_calls.then_some((slot, call_ids));
            EntryKind::Assistant { has_calls, playable }
        }
        Some(AgentMessage::ToolResult(result)) => {
            let owner = current_assistant
                .as_ref()
                .and_then(|(assistant_slot, call_ids)| call_ids.contains(&result.tool_call_id).then_some(*assistant_slot));
            EntryKind::ToolResult { owner, tool_name: result.tool_name.clone() }
        }
        Some(AgentMessage::Custom(custom)) => {
            *current_assistant = None;
            EntryKind::Custom { custom_type: custom.custom_type.clone() }
        }
        Some(AgentMessage::BashExecution(_)) => {
            *current_assistant = None;
            EntryKind::BashExecution
        }
        Some(AgentMessage::BranchSummary(_)) => {
            *current_assistant = None;
            EntryKind::BranchSummary
        }
    }
}

fn role_label(kind: &EntryKind) -> String {
    match kind {
        EntryKind::Assistant { has_calls: false, .. } => "assistant".into(),
        EntryKind::Assistant { has_calls: true, .. } => "assistant(calls)".into(),
        EntryKind::ToolResult { tool_name, .. } => format!("tool:{tool_name}"),
        EntryKind::Custom { custom_type } => format!("custom:{custom_type}"),
        EntryKind::BashExecution => "bash".into(),
        EntryKind::BranchSummary => "branch-summary".into(),
        EntryKind::Protected => "protected".into(),
    }
}

fn render_messages(messages: &[AgentMessage]) -> String {
    messages
        .iter()
        .map(|message| match message {
            AgentMessage::User(user) => user.content.text(),
            AgentMessage::Custom(custom) => custom.content.text(),
            AgentMessage::Assistant(assistant) => assistant
                .content
                .iter()
                .filter_map(|block| match block {
                    Content::Text { text, .. } if !text.is_empty() => Some(text.clone()),
                    Content::ToolCall { name, arguments, .. } => Some(format!("[call {name} {}]", Value::Object(arguments.clone()))),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n"),
            AgentMessage::ToolResult(result) => result
                .content
                .iter()
                .filter_map(|block| match block {
                    Content::Text { text, .. } => Some(text.as_str()),
                    Content::Image { .. } => Some("[image]"),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n"),
            AgentMessage::BashExecution(bash) => format!("$ {}\n{}", bash.command, bash.output),
            AgentMessage::BranchSummary(summary) => summary.summary.clone(),
            AgentMessage::CompactionSummary(summary) => summary.summary.clone(),
            AgentMessage::System(_) => String::new(),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn preview(text: &str) -> String {
    let flat: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out: String = flat.chars().take(PREVIEW_CHARS).collect();
    if flat.chars().count() > PREVIEW_CHARS {
        out.push('…');
    }
    out
}

fn estimate_text_tokens(text: &str) -> u64 {
    (crate::js::utf16_len(text) as f64 / 4.0).ceil() as u64
}

// Compact token formatter shared by context list and the per-turn meter (e.g. 42.1k, 850).
pub fn format_tokens(tokens: u64) -> String {
    if tokens >= 10_000 {
        format!("{:.1}k", tokens as f64 / 1000.0)
    } else if tokens >= 1_000 {
        format!("{:.2}k", tokens as f64 / 1000.0)
    } else {
        tokens.to_string()
    }
}
