// Compaction: when a conversation nears its model's context window, the older part is summarized by
// the model and the summary takes its place, with the recent part kept whole after it.
//
// Based on pi 1.4.0 (MIT, see LICENSE.md): packages/coding-agent/src/core/compaction/
// compaction.ts and utils.ts. The prompts and source dates are piccosta's; cuts and file lists
// follow pi. Sizes count UTF-16 units, as JavaScript's `.length` does, at pi's 4 characters per
// token for compaction (the request-size estimate in provider/estimate.rs uses 3.5; that's pi's
// split too), so compaction fires and cuts where pi's does.
//
// The flow: `prepare` picks what to summarize from the session (None when there's nothing to),
// `summarize_in_place` asks the model, and the agent writes the entry and says so (agent.rs). Left out:
// extension hooks.

use crate::config::CompactionSettings;
use crate::message::{
    to_model_messages, AgentMessage, AssistantMessage, Content, Message, StopReason, TextOrBlocks, Usage,
    UserMessage,
};
use crate::model::Model;
use crate::provider::{self, estimate, transcript, Request};
use crate::session::{ProjectedEntry, Session, SessionEntry};
use crate::{clock, js};
use serde::Serialize;
use serde_json::{json, Value};
use tokio::sync::mpsc;

// pi's rule of thumb for compaction, chars / 4, which overestimates tokens (compaction.ts:294-298),
// and what one image counts as (compaction.ts:276).
const CHARS_PER_TOKEN: f64 = 4.0;
const ESTIMATED_IMAGE_CHARS: usize = 4800;

pub const SUMMARIZATION_SYSTEM_PROMPT: &str = "You write the checkpoint a coding session continues from after its earlier messages are dropped. STOP working on the most recent task; do NOT scope this checkpoint only to the latest turn or active filler work. Read the entire conversation chronologically from the earliest message available in this request (including any previous checkpoint), and write the summary in the exact format asked for. You don't answer anything in the conversation or carry on with its work.";

const SUMMARIZATION_PROMPT: &str = "The messages above are the conversation so far. Do not quote or paraphrase the project instructions or recent project notes from the system prompt; they are attached again after compaction. Carry forward still-relevant facts, rules and decisions from any earlier checkpoint verbatim unless explicitly superseded.

IMPORTANT — Chronological sweep before writing: scan from the EARLIEST message available in this request through the latest turn (not just the active task). Earlier tool outputs, inbox/teammate messages, and notes marked 'for later' or 'background' are frequently needed by upcoming tasks; never drop them just because recent turns focused on a different task.

Write the checkpoint the session will continue from:

## The user's continuing rules
Standing rules the user gave for the work as a whole (quote exact wording with date/offset or 'date unknown' and brief scope; distinguish standing rules from superseded ones). Put task-specific instructions under Goal/Done/In progress instead. Re-judge prior lists; treat pins, check-ins and reports as past context, not new instructions.

## Goal
What the user wants done (list each item if there are several). Preserve every user constraint, quantitative target, hardware/budget/time limit, and explicit directive verbatim with exact numbers across compactions unless the user explicitly withdrew it. An assistant's later inference, microbenchmark extrapolation, or claim that a target is infeasible NEVER overrides or replaces an earlier user constraint or first-principles calculation.

## Done
- Finished work, with exact file paths, symbols, commands and verification results.

## In progress
- Active work when cut, current state, and any uncommitted edits or running jobs.

## Blocked
- Blockers or open questions, if any.

## Decisions
- Key decisions and why they were made.

## Next
1. Next steps in order.

## Facts needed to continue
- Chronological inventory of exact verbatim details from ALL earlier user messages, tool outputs, inbox/teammate messages, and files needed for later tasks without re-reading or guessing:
  - External/teammate constraints and rules (dependency bans, forbidden/generated files, retry/backoff/rate limits, required timestamp/wire formats, API rules) — even if earlier messages called them background or for later work.
  - Exact non-secret identifiers (such as config, routing, header, merchant, or sandbox IDs), endpoints, paths, config keys/values, flags, numbers, and error strings. Preserve non-secret identifiers verbatim; for any secret or credential (such as private keys, passwords, API keys, session cookies, or OAuth tokens), record only its authorized retrieval source, never its value.
  - First-principles calculations, theoretical bounds, and existing codebase/file/kernel inventory found during exploration — explicitly separated from unverified assistant inferences or speculations. Never promote an unverified late-turn assistant estimate as a settled finding while dropping earlier user constraints, first-principles math, or repo inventory that contradict it.
  - Non-obvious findings and caveats.

Write this checkpoint in full; never paraphrase away concrete numbers, constraints, formats, rules, or identifiers.";

// The checkpoint needs more room than its pinned context (2026-11-14): aim for 10k answer
// tokens, lowered to half the available output so reasoning and length variation have room.
const SUMMARY_TARGET_TOKENS: u64 = 10_000;
const SUMMARY_OUTPUT_SHARE: u64 = 2;
// Explicit wire output cap for maintenance calls (compaction + curation), including reasoning room,
// so 4M-maxTokens models (e.g. OpenCode subq-savant-1.4-free) never ask for 4M output tokens.
pub(crate) const MAINTENANCE_MAX_OUTPUT_TOKENS: u64 = 16_384;
// Keep source metadata smaller than the checkpoint: 4k characters, including heading/omission.
// This accompanies the reduced pin/index budgets from the same request.
const SOURCE_DATE_CHARS: usize = 4_000;

// Idle compaction's summary is asked for at the end of the session's own request, under the
// session's system prompt, so the summarizer's role (SUMMARIZATION_SYSTEM_PROMPT) goes in the message.
const IN_PLACE_PROMPT: &str = "piccosta is compacting this session now. STOP working on the current task and answer this message alone, in text, calling no tool.";
// What the session's views say of an idle compaction (Claude Code's words for its own).
pub const IDLE_LINE: &str = "Compacted while idle, before the prompt cache expired";

// What set a compaction off, as pi's events name it, and idle compaction's, which pi doesn't have.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Reason {
    Manual,
    Threshold,
    Overflow,
    Idle,
}

impl Reason {
    pub fn label(self) -> &'static str {
        match self {
            Self::Manual => "manual",
            Self::Threshold => "threshold",
            Self::Overflow => "overflow",
            Self::Idle => "idle",
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Sizes
// ---------------------------------------------------------------------------------------------

fn tokens_for_chars(chars: usize) -> u64 {
    (chars as f64 / CHARS_PER_TOKEN).ceil() as u64
}

fn blocks_chars(blocks: &[Content]) -> usize {
    blocks
        .iter()
        .map(|block| match block {
            Content::Text { text, .. } => js::utf16_len(text),
            Content::Image { .. } => ESTIMATED_IMAGE_CHARS,
            _ => 0,
        })
        .sum()
}

fn content_chars(content: &TextOrBlocks) -> usize {
    match content {
        TextOrBlocks::Text(text) => js::utf16_len(text),
        TextOrBlocks::Blocks(blocks) => blocks_chars(blocks),
    }
}

// The estimated tokens of one message (compaction.ts:298-349): its visible characters / 4. A
// system message counts its sections and the JSON of the tools it adds; an assistant counts its
// text, thinking, and each call's name and arguments.
pub fn estimate_tokens(message: &AgentMessage) -> u64 {
    let chars = match message {
        AgentMessage::System(system) => {
            let sections: usize = system.sections.iter().flatten().filter_map(|(_, text)| text.as_deref()).map(js::utf16_len).sum();
            let tools = system
                .tools_added
                .as_ref()
                .map(|tools| js::utf16_len(&js::stringify(&serde_json::to_value(tools).unwrap_or_default())))
                .unwrap_or(0);
            content_chars(&system.content) + sections + tools
        }
        AgentMessage::User(user) => content_chars(&user.content),
        AgentMessage::Assistant(assistant) => assistant
            .content
            .iter()
            .map(|block| match block {
                Content::Text { text, .. } => js::utf16_len(text),
                Content::Thinking { thinking, .. } => js::utf16_len(thinking),
                Content::ToolCall { name, arguments, .. } => {
                    js::utf16_len(name) + js::utf16_len(&js::stringify(&Value::Object(arguments.clone())))
                }
                Content::Image { .. } => 0,
            })
            .sum(),
        AgentMessage::Custom(custom) if custom.custom_type == crate::intent_review::RECORD => return 0,
        AgentMessage::Custom(custom) => content_chars(&custom.content),
        AgentMessage::ToolResult(result) => blocks_chars(&result.content),
        AgentMessage::BashExecution(execution) => js::utf16_len(&execution.command) + js::utf16_len(&execution.output),
        AgentMessage::BranchSummary(branch) => js::utf16_len(&branch.summary),
        AgentMessage::CompactionSummary(compaction) => js::utf16_len(&compaction.summary),
    };
    tokens_for_chars(chars)
}

// A response's reported usage, when it can be trusted as the context size: not from an aborted or
// failed response, and not all zeros (compaction.ts:148-161).
pub fn assistant_usage(message: &AgentMessage) -> Option<&Usage> {
    let AgentMessage::Assistant(assistant) = message else { return None };
    let usable = !matches!(assistant.stop_reason, StopReason::Aborted | StopReason::Error);
    (usable && estimate::context_tokens(&assistant.usage) > 0).then_some(&assistant.usage)
}

// A context size: the last trusted usage plus estimates for what came after it, or estimates
// alone (pi's ContextUsageEstimate).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Estimate {
    pub tokens: u64,
    pub usage_tokens: u64,
    pub trailing_tokens: u64,
    // Which message the usage came from; None when every number is an estimate.
    pub last_usage_index: Option<usize>,
}

// The context size of a message list (compaction.ts:196-224).
pub fn estimate_context_tokens(messages: &[AgentMessage]) -> Estimate {
    let found = messages.iter().enumerate().rev().find_map(|(index, message)| assistant_usage(message).map(|usage| (index, usage)));
    let Some((index, usage)) = found else {
        let estimated = messages.iter().map(estimate_tokens).sum();
        return Estimate { tokens: estimated, usage_tokens: 0, trailing_tokens: estimated, last_usage_index: None };
    };
    let usage_tokens = estimate::context_tokens(usage);
    // An external agent's count covers its whole turn, results included, so only a user message
    // it hasn't been sent adds to it (estimate.rs after_count).
    let external = matches!(&messages[index], AgentMessage::Assistant(reply) if crate::provider::is_external_agent(&reply.api));
    let trailing_tokens = messages[index + 1..].iter().filter(|message| !external || matches!(message, AgentMessage::User(_))).map(estimate_tokens).sum();
    Estimate { tokens: usage_tokens + trailing_tokens, usage_tokens, trailing_tokens, last_usage_index: Some(index) }
}

// The context size of the session's projection (compaction.ts:227-262). A response's usage stops
// counting once a context edit or compaction came after it, since it measured a context that no
// longer exists; then the size is the current prompt plus estimates for everything else.
pub fn estimate_projected_context_tokens(projection: &[ProjectedEntry<'_>], branch: &[&SessionEntry]) -> Estimate {
    let messages: Vec<AgentMessage> = projection.iter().flat_map(|entry| entry.messages.iter().cloned()).collect();
    let estimate = estimate_context_tokens(&messages);
    if let Some(usage_index) = estimate.last_usage_index {
        // The entry the usage came from.
        let mut message_index = 0;
        let mut usage_entry_id = None;
        for entry in projection {
            let next = message_index + entry.messages.len();
            if usage_index < next {
                usage_entry_id = Some(entry.source.id());
                break;
            }
            message_index = next;
        }
        let usage_entry_index = usage_entry_id.and_then(|id| branch.iter().position(|entry| entry.id() == id));
        let latest_invalidating = branch
            .iter()
            .rposition(|entry| matches!(entry, SessionEntry::ContextEdit { .. } | SessionEntry::Compaction { .. }));
        // pi compares indices with -1 standing for "none": a usage entry that isn't on the branch
        // never beats an invalidating one, and any usage entry beats no invalidation at all.
        let valid = match (usage_entry_index, latest_invalidating) {
            (Some(usage), Some(invalidating)) => usage > invalidating,
            (Some(_), None) => true,
            (None, _) => false,
        };
        if valid {
            return estimate;
        }
    }
    let model_messages = to_model_messages(&messages, None);
    let mut tokens = transcript::current_system_message(&model_messages)
        .map(|system| estimate_tokens(&AgentMessage::System(system)))
        .unwrap_or(0);
    tokens += messages.iter().filter(|message| !matches!(message, AgentMessage::System(_))).map(estimate_tokens).sum::<u64>();
    // Right after a ContextEdit (before the next assistant response arrives), raw chars/4 ignores
    // code token density and replayed thinking signatures. Calibrate against the latest trusted
    // assistant usage in the same compaction era when available.
    let calibrated = calibrate_post_edit_estimate(branch, tokens).unwrap_or(tokens);
    Estimate { tokens: calibrated, usage_tokens: 0, trailing_tokens: calibrated, last_usage_index: None }
}

// Calibrate a post-ContextEdit character estimate using the ratio between the latest trusted
// assistant response's reported input tokens and the unedited character estimate up to that
// response, strictly within the same compaction era.
fn calibrate_post_edit_estimate(branch: &[&SessionEntry], projected_tokens: u64) -> Option<u64> {
    const MIN_CALIBRATION_SCALE: f64 = 0.5;
    const MAX_CALIBRATION_SCALE: f64 = 3.0;
    let last_compaction = branch.iter().rposition(|e| matches!(e, SessionEntry::Compaction { .. }));
    let era_start = last_compaction.unwrap_or(0);
    let (usage_idx, reported_tokens) = branch[era_start..]
        .iter()
        .enumerate()
        .rev()
        .find_map(|(rel, entry)| match entry {
            SessionEntry::Message { message, .. } => {
                let usage = assistant_usage(message)?;
                let tok = estimate::context_tokens(usage);
                (tok > 0).then_some((era_start + rel, tok))
            }
            _ => None,
        })?;
    // Only calibrate when a ContextEdit actually occurred after this usage entry.
    let has_later_edit = branch[usage_idx + 1..]
        .iter()
        .any(|e| matches!(e, SessionEntry::ContextEdit { .. }));
    if !has_later_edit {
        return None;
    }
    // Reconstruct the unedited character estimate at `usage_idx` (including any edits from
    // earlier in the kept range that were already in effect BEFORE `usage_idx`, excluding edits
    // appended after `usage_idx`).
    let mut pre_edits: std::collections::HashMap<&str, &Option<crate::session::ContextReplacement>> = std::collections::HashMap::new();
    for entry in &branch[..usage_idx] {
        if let SessionEntry::ContextEdit { target_id, replacement, .. } = entry {
            pre_edits.insert(target_id.as_str(), replacement);
        }
    }
    // Fold all system messages and prompt patches active up to `usage_idx` (matching how the
    // projection folds sections and tools, rather than measuring only the final patch entry).
    let sys_messages: Vec<AgentMessage> = branch[..=usage_idx]
        .iter()
        .filter_map(|e| match e {
            SessionEntry::Message { message: m @ AgentMessage::System(_), .. } => Some(m.clone()),
            _ => None,
        })
        .collect();
    let sys_model_msgs = to_model_messages(&sys_messages, None);
    let sys_tokens = transcript::current_system_message(&sys_model_msgs)
        .map(|system| estimate_tokens(&AgentMessage::System(system)))
        .unwrap_or(0);
    // Start from `first_kept_entry_id` when a compaction began the era, else `0`.
    let kept_start = last_compaction
        .and_then(|ci| match branch[ci] {
            SessionEntry::Compaction { first_kept_entry_id, .. } => {
                branch.iter().position(|e| e.id() == first_kept_entry_id)
            }
            _ => None,
        })
        .unwrap_or(0);
    let mut unedited_tokens = sys_tokens;
    if let Some(ci) = last_compaction
        && let SessionEntry::Compaction { summary, .. } = branch[ci]
    {
        unedited_tokens += tokens_for_chars(js::utf16_len(summary));
    }
    for entry in &branch[kept_start..usage_idx] {
        if let SessionEntry::Message { message, .. } = entry {
            if matches!(message, AgentMessage::System(_)) {
                continue;
            }
            match pre_edits.get(entry.id()) {
                Some(None) => {}
                Some(Some(rep)) => {
                    unedited_tokens += tokens_for_chars(js::utf16_len(&rep.content.to_string()));
                }
                None => {
                    unedited_tokens += estimate_tokens(message);
                }
            }
        }
    }
    if unedited_tokens == 0 {
        return None;
    }
    let scale = (reported_tokens as f64 / unedited_tokens as f64).clamp(MIN_CALIBRATION_SCALE, MAX_CALIBRATION_SCALE);
    Some(((projected_tokens as f64) * scale).round() as u64)
}

// Whether a context this size is past the point to compact: within reserveTokens of the window
// (compaction.ts:267-270).
pub fn should_compact(context_tokens: u64, context_window: u64, settings: CompactionSettings) -> bool {
    settings.enabled && (context_tokens as i64 > context_window as i64 - settings.reserve_tokens as i64 || settings.compact_at.is_some_and(|tokens| context_tokens > tokens))
}

// ---------------------------------------------------------------------------------------------
// Where to cut
// ---------------------------------------------------------------------------------------------

// A message the kept part may start at. Never a tool result: it has to follow its call
// (compaction.ts:351-364).
fn is_cut_point_message(message: &AgentMessage) -> bool {
    matches!(
        message,
        AgentMessage::User(_)
            | AgentMessage::Assistant(_)
            | AgentMessage::BashExecution(_)
            | AgentMessage::Custom(_)
            | AgentMessage::BranchSummary(_)
            | AgentMessage::CompactionSummary(_)
    )
}

// A message that starts a turn: anything the user's side sends (compaction.ts:366-379).
fn is_turn_start_message(message: &AgentMessage) -> bool {
    matches!(
        message,
        AgentMessage::User(_)
            | AgentMessage::BashExecution(_)
            | AgentMessage::Custom(_)
            | AgentMessage::BranchSummary(_)
            | AgentMessage::CompactionSummary(_)
    )
}

fn is_compaction(entry: &ProjectedEntry<'_>) -> bool {
    matches!(entry.source, SessionEntry::Compaction { .. })
}

fn is_projected_turn_start(entry: &ProjectedEntry<'_>) -> bool {
    !is_compaction(entry) && entry.messages.iter().any(is_turn_start_message)
}

// The nearest entry at or before `entry_index`, and not before `start`, that starts a turn.
fn find_projected_turn_start(entries: &[ProjectedEntry<'_>], entry_index: usize, start: usize) -> Option<usize> {
    (start..=entry_index).rev().find(|&index| is_projected_turn_start(&entries[index]))
}

// Where the kept part starts, and the turn it splits, if any.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CutPoint {
    first_kept: usize,
    // The entry starting the turn the cut falls inside; None when the cut starts a turn itself.
    turn_start: Option<usize>,
    is_split_turn: bool,
}

// Where to cut so that about `keep_recent_tokens` stay whole (compaction.ts:789-857). Walks back
// from the newest entry adding up sizes; once the budget is reached, the kept part starts at the
// nearest cut point at or after there. Entries in [start, end) only.
fn find_projected_cut_point(entries: &[ProjectedEntry<'_>], start: usize, end: usize, keep_recent_tokens: u64) -> CutPoint {
    let cut_points: Vec<usize> =
        (start..end).filter(|&index| !is_compaction(&entries[index]) && entries[index].messages.iter().any(is_cut_point_message)).collect();
    let Some(&first_cut_point) = cut_points.first() else {
        return CutPoint { first_kept: start, turn_start: None, is_split_turn: false };
    };

    let mut accumulated = 0;
    let mut exceeded_budget = false;
    let mut cut = first_cut_point;
    for index in (start..end).rev() {
        let tokens: u64 = entries[index].messages.iter().map(estimate_tokens).sum();
        if tokens == 0 {
            continue;
        }
        accumulated += tokens;
        if accumulated >= keep_recent_tokens {
            exceeded_budget = true;
            // The closest cut point at or after here. When the trailing tool results alone are
            // over the budget, keep from their call rather than falling back to the first message.
            cut = cut_points.iter().copied().find(|&candidate| candidate >= index).unwrap_or(*cut_points.last().unwrap_or(&first_cut_point));
            break;
        }
    }

    // A failed attempt that recovery hid, and its hiding edits, give nothing to context after the
    // last visible input. When everything after the cut is exactly that, the cut moves past it, so
    // the attempt isn't what starts the kept part; any other entry there keeps the cut where it is,
    // so it never passes input the model hasn't seen.
    let suffix = &entries[(cut + 1).min(end)..end];
    let intrinsically_visible =
        |entry: &ProjectedEntry<'_>| !matches!(entry.source, SessionEntry::ContextEdit { .. }) && !crate::session::entry_context_messages(entry.source).is_empty();
    let omitted = |entry: &ProjectedEntry<'_>| intrinsically_visible(entry) && entry.messages.is_empty();
    let omitted_ids: Vec<&str> = suffix.iter().filter(|entry| omitted(entry)).map(|entry| entry.source.id()).collect();
    let has_external_replacement = suffix.iter().any(|entry| {
        matches!(entry.source, SessionEntry::ContextEdit { target_id, replacement: Some(_), .. } if !omitted_ids.contains(&target_id.as_str()))
    });
    let is_recovery_omission_suffix = exceeded_budget
        && !has_external_replacement
        && suffix.iter().any(|entry| matches!(entry.source, SessionEntry::Message { message: AgentMessage::Assistant(_), .. }) && omitted(entry))
        && suffix.iter().all(|entry| !is_compaction(entry) && (!intrinsically_visible(entry) || omitted(entry)));
    if is_recovery_omission_suffix {
        cut += 1;
    }

    // Take in the state-only entries just before the cut (a model change, say).
    while cut > start {
        let previous = &entries[cut - 1];
        if is_compaction(previous) || !previous.messages.is_empty() {
            break;
        }
        cut -= 1;
    }
    let starts_turn = entries.get(cut).is_some_and(is_projected_turn_start);
    let turn_start = if starts_turn { None } else { find_projected_turn_start(entries, cut.min(entries.len().saturating_sub(1)), start) };
    CutPoint { first_kept: cut, turn_start, is_split_turn: !starts_turn && turn_start.is_some() }
}

// ---------------------------------------------------------------------------------------------
// What to summarize
// ---------------------------------------------------------------------------------------------

// The files the summarized part read and changed (utils.ts:12-24). Paths are kept as the model
// wrote them.
#[derive(Debug, Clone, Default)]
pub struct FileOps {
    read: Vec<String>,
    written: Vec<String>,
    edited: Vec<String>,
}

fn add_unique(list: &mut Vec<String>, path: &str) {
    if !list.iter().any(|known| known == path) {
        list.push(path.to_string());
    }
}

impl FileOps {
    fn record_call(&mut self, name: &str, arguments: Option<&Value>) {
        let mut paths = Vec::new();
        if let Some(path) = arguments
            .and_then(|args| args.get("path").or_else(|| args.get("Path")))
            .and_then(Value::as_str)
            .filter(|path| !path.is_empty())
        {
            paths.push(path);
        }
        if let Some(locations) = arguments.and_then(|args| args.get("locations")).and_then(Value::as_array) {
            for loc in locations {
                if let Some(path) = loc.get("path").and_then(Value::as_str).filter(|path| !path.is_empty()) {
                    paths.push(path);
                }
            }
        }
        for path in paths {
            match name {
                "read" | "read_file" => add_unique(&mut self.read, path),
                "write" | "write_file" => add_unique(&mut self.written, path),
                "edit" | "edit_file" => add_unique(&mut self.edited, path),
                _ => {}
            }
        }
    }

    fn record_nested(&mut self, details: Option<&Value>) {
        for call in details.and_then(|details| details.get("calls")).and_then(Value::as_array).into_iter().flatten() {
            if call.get("isError").and_then(Value::as_bool) == Some(true) {
                continue;
            }
            if let Some(name) = call.get("name").and_then(Value::as_str) {
                self.record_call(name, call.get("arguments"));
            }
        }
    }

    // Record direct read/write/edit tool calls and nested calls made inside python cells/jobs.
    fn record(&mut self, message: &AgentMessage) {
        match message {
            AgentMessage::Assistant(assistant) => {
                for block in &assistant.content {
                    if let Content::ToolCall { name, arguments, .. } = block {
                        self.record_call(name, Some(&Value::Object(arguments.clone())));
                    }
                }
            }
            AgentMessage::ToolResult(result) => self.record_nested(result.details.as_ref()),
            AgentMessage::Custom(custom) => self.record_nested(custom.details.as_ref()),
            _ => {}
        }
    }

    // Files only read, and files changed, each sorted as JavaScript sorts strings: by UTF-16 code
    // units (utils.ts:67-72).
    fn lists(&self) -> (Vec<String>, Vec<String>) {
        let sort = |list: &mut Vec<String>| list.sort_by(|a, b| a.encode_utf16().cmp(b.encode_utf16()));
        let mut modified: Vec<String> = Vec::new();
        for path in self.edited.iter().chain(&self.written) {
            add_unique(&mut modified, path);
        }
        let mut read_only: Vec<String> = self.read.iter().filter(|path| !modified.contains(path)).cloned().collect();
        sort(&mut read_only);
        sort(&mut modified);
        (read_only, modified)
    }
}

// The file lists as the summary's closing tags (utils.ts:77-87), or "" when there are none.
fn format_file_operations(read_files: &[String], modified_files: &[String]) -> String {
    let mut sections = Vec::new();
    if !read_files.is_empty() {
        sections.push(format!("<read-files>\n{}\n</read-files>", read_files.join("\n")));
    }
    if !modified_files.is_empty() {
        sections.push(format!("<modified-files>\n{}\n</modified-files>", modified_files.join("\n")));
    }
    if sections.is_empty() {
        return String::new();
    }
    format!("\n\n{}", sections.join("\n\n"))
}

// Everything a compaction needs before the model is asked (pi's CompactionPreparation).
#[derive(Debug, Clone)]
pub struct Preparation {
    pub first_kept_entry_id: String,
    // The part that's summarized and dropped.
    pub messages_to_summarize: Vec<AgentMessage>,
    // The start of a turn the cut splits, summarized on its own.
    pub turn_prefix_messages: Vec<AgentMessage>,
    pub is_split_turn: bool,
    pub tokens_before: u64,
    // The last compaction's summary, which the new one updates.
    pub previous_summary: Option<String>,
    file_ops: FileOps,
}

// A projected entry's messages as compaction reads them: none from a compaction, and no system
// messages, which are prompt state the compaction entry carries itself (compaction.ts:98-102).
fn messages_for_compaction(entry: &ProjectedEntry<'_>) -> Vec<AgentMessage> {
    if is_compaction(entry) {
        return Vec::new();
    }
    entry.messages.iter().filter(|message| !matches!(message, AgentMessage::System(_))).cloned().collect()
}

// Decide what a compaction of the session at its leaf would summarize (compaction.ts:859-923).
// Output: None when the leaf is already a compaction or there's nothing before the cut.
pub fn prepare(session: &Session, settings: CompactionSettings) -> Option<Preparation> {
    let branch = session.path_to_leaf();
    if matches!(branch.last(), Some(SessionEntry::Compaction { .. })) {
        return None;
    }
    let projection = session.projection();
    // The newest compaction is projected first; older ones inside its kept range project empty.
    let previous_compaction = projection.iter().position(|entry| is_compaction(entry) && !entry.messages.is_empty());
    let (previous_summary, boundary_start) = match previous_compaction {
        Some(index) => {
            let SessionEntry::Compaction { summary, .. } = projection[index].source else { unreachable!("is_compaction matched") };
            (Some(summary.clone()), index + 1)
        }
        None => (None, 0),
    };
    let boundary_end = projection.len();
    let tokens_before = estimate_projected_context_tokens(&projection, &branch).tokens;
    let cut = find_projected_cut_point(&projection, boundary_start, boundary_end, settings.keep_recent_tokens);

    let first_kept_entry_id = projection.get(cut.first_kept)?.source.id().to_string();
    let history_end = cut.turn_start.filter(|_| cut.is_split_turn).unwrap_or(cut.first_kept);
    let messages_to_summarize: Vec<AgentMessage> =
        projection[boundary_start..history_end.max(boundary_start)].iter().flat_map(messages_for_compaction).collect();
    let turn_prefix_messages: Vec<AgentMessage> = match cut.turn_start.filter(|_| cut.is_split_turn) {
        Some(turn_start) => projection[turn_start..cut.first_kept].iter().flat_map(messages_for_compaction).collect(),
        None => Vec::new(),
    };
    if messages_to_summarize.is_empty() && turn_prefix_messages.is_empty() {
        return None;
    }

    // The files from the summarized part, plus those the previous compaction listed, when pi
    // wrote it (compaction.ts:60-88). Its changed files count as edited.
    let mut file_ops = FileOps::default();
    if let Some(index) = previous_compaction
        && let SessionEntry::Compaction { details: Some(details), from_hook, .. } = projection[index].source
        && *from_hook != Some(true)
    {
        let paths = |key: &str| details.get(key).and_then(Value::as_array).cloned().unwrap_or_default();
        for path in paths("readFiles").iter().filter_map(Value::as_str) {
            add_unique(&mut file_ops.read, path);
        }
        for path in paths("modifiedFiles").iter().filter_map(Value::as_str) {
            add_unique(&mut file_ops.edited, path);
        }
    }
    for message in messages_to_summarize.iter().chain(&turn_prefix_messages) {
        file_ops.record(message);
    }

    Some(Preparation {
        first_kept_entry_id,
        messages_to_summarize,
        turn_prefix_messages,
        is_split_turn: cut.is_split_turn,
        tokens_before,
        previous_summary,
        file_ops,
    })
}

// ---------------------------------------------------------------------------------------------
// The conversation as the summarizer reads it
// ---------------------------------------------------------------------------------------------

fn blocks_text(blocks: &[Content], separator: &str) -> String {
    transcript::content_text(&TextOrBlocks::Blocks(blocks.to_vec()), separator)
}

// The first `max_chars` UTF-16 units of a tool result and a note of how many more there were
// (utils.ts:100-104). A cut through a surrogate pair leaves half a character; JavaScript sends
// that half, which providers read as U+FFFD, so U+FFFD is what goes in its place here.
// The most room the note at the end of a cut text takes.
const TRUNCATION_NOTE_CHARS: usize = 48;
fn truncate_for_summary(text: &str, max_chars: usize) -> String {
    let units: Vec<u16> = text.encode_utf16().collect();
    if units.len() <= max_chars {
        return text.to_string();
    }
    let kept = String::from_utf16_lossy(&units[..max_chars]);
    format!("{kept}\n\n[... {} more characters truncated]", units.len() - max_chars)
}

// Source dates for the exact request after fitting, before pi's extra roles become user roles.
// Content keys survive the providers dropping empty messages or merging users. The appendix
// carries no full messages, and the cached history stays alone.
pub fn source_dates(session: &Session, messages: &[AgentMessage]) -> String {
    let branch = session.path_to_leaf();
    let sources = crate::session::user_sources(&branch);
    let texts: Vec<String> = messages.iter().filter_map(|message| match message {
        AgentMessage::User(user) => Some(user.content.text()),
        AgentMessage::Custom(custom) => Some(custom.content.text()),
        AgentMessage::BranchSummary(summary) => Some(summary.summary.clone()),
        AgentMessage::CompactionSummary(summary) => Some(summary.summary.clone()),
        AgentMessage::BashExecution(execution) if execution.exclude_from_context != Some(true) => Some(execution.command.clone()),
        _ => None,
    }).collect();
    let excerpts = crate::pintask::source_excerpts(&texts);
    let user_source = |user: &UserMessage| {
        if !user.origin.is_unknown() { return user.origin.label(); }
        let mut matches = sources.iter().filter(|source| source.message.timestamp == user.timestamp && source.message == user).map(|source| source.kind);
        let first = matches.next().unwrap_or("user source uncertain");
        if matches.all(|kind| kind == first) { first } else { "user source uncertain" }
    };
    const HEADING: &str = "\n\n## Source/date reference\nUser excerpts survive filtering and merging; dated rows give local date/offset: excerpt@time. Human input has a recorded ingress source; unknown legacy input is not proof of authorship. Ambiguous excerpts do not identify a unique source. Other rows count source records. Summary/pin and replay times do not date original quotes.\n";
    const OMITTED: &str = "\n[Older or oversized source references omitted; original dates not listed here remain unknown.]";
    let mut remaining = SOURCE_DATE_CHARS - HEADING.chars().count() - OMITTED.chars().count();
    let mut omitted = false;
    let mut groups = indexmap::IndexMap::<String, Vec<String>>::new();
    for message in messages.iter().rev() {
        let (source, timestamp, excerpt) = match message {
            AgentMessage::User(user) => {
                let text = user.content.text();
                let source = if text.trim().is_empty() { "non-text user input" } else { user_source(user) };
                (source.to_string(), (matches!(source, "human input" | "unknown legacy input") || user.origin.unverified_interface().is_some()).then_some(user.timestamp), excerpts[text.as_str()].clone())
            }
            AgentMessage::Custom(custom) => (format!("custom {}", custom.custom_type), None, String::new()),
            AgentMessage::BranchSummary(_) => ("branch summary".into(), None, String::new()),
            AgentMessage::CompactionSummary(_) => ("summary/pins".into(), None, String::new()),
            AgentMessage::BashExecution(execution) if execution.exclude_from_context != Some(true) => ("user shell".into(), Some(execution.timestamp), excerpts[execution.command.as_str()].clone()),
            _ => continue,
        };
        // Repeat a day and its historical offset once, not for every message. Only the user's
        // inputs need times; a replay or summary's time would misdate the words it carries.
        let (group, reference) = match timestamp.map(clock::dated) {
            Some(stamp) => match stamp.split_once('T') {
                Some((date, time)) => {
                    let offset = time.find(['+', '-']).map_or("", |at| &time[at..]);
                    (format!("{source} {date} {offset}"), format!("{excerpt:?}@{}", time.split('.').next().unwrap_or(time)))
                }
                None => (format!("{source} {stamp}"), format!("{excerpt:?}")),
            },
            None => (source, String::new()),
        };
        // Budget each complete reference newest-first before grouping. Charging a whole group
        // label each time overestimates repeats, but never lets one busy day escape the cap.
        let cost = group.chars().count() + reference.chars().count() + 3;
        if cost > remaining { omitted = true; continue; }
        remaining -= cost;
        groups.entry(group).or_default().push(reference);
    }
    let rows: Vec<String> = groups.into_iter().map(|(group, references)| {
        let values = if references.iter().all(String::is_empty) { references.len().to_string() } else { references.join(",") };
        format!("{group}: {values}")
    }).collect();
    format!("{HEADING}{}{}", rows.join("\n"), if omitted { OMITTED } else { "" })
}

// ---------------------------------------------------------------------------------------------
// Asking the model
// ---------------------------------------------------------------------------------------------

// The finished summary and what pi stores with it (pi's CompactionResult).
#[derive(Debug, Clone)]
pub struct Summary {
    pub summary: String,
    pub first_kept_entry_id: String,
    pub tokens_before: u64,
    pub usage: Usage,
    // {readFiles, modifiedFiles}, which the next compaction reads back.
    pub details: Value,
}

// The text of a summary response, or why it can't be stored (compaction.ts:585-593, 742-750). A
// length stop is a partial summary and must never become a checkpoint, nor may an empty one, which
// would keep nothing of what came before the cut.
fn summary_text(response: &AssistantMessage, label: &str) -> Result<String, String> {
    match response.stop_reason {
        StopReason::Error => {
            let error = response.error_message.as_deref().filter(|error| !error.is_empty()).unwrap_or("Unknown error");
            return Err(format!("{label} failed: {error}"));
        }
        StopReason::Aborted => return Err(format!("{label} was cancelled")),
        StopReason::Length => return Err(format!("{label} failed: generation hit the token cap and the summary is incomplete")),
        _ => {}
    }
    if response.content.iter().any(|block| matches!(block, Content::ToolCall { .. })) {
        return Err(format!("{label} attempted to call a tool"));
    }
    Some(blocks_text(&response.content, "\n")).filter(|text| !text.trim().is_empty()).ok_or_else(|| format!("{label} returned empty text"))
}

// The appended summary prompt text for an ACP session summarized in place on its warm cache.
pub fn acp_summary_prompt(instructions: Option<&str>, source_dates: &str) -> String {
    let focus = instructions.filter(|focus| !focus.is_empty()).map(|focus| format!("\n\nAdditional focus: {focus}")).unwrap_or_default();
    format!("{IN_PLACE_PROMPT} {SUMMARIZATION_SYSTEM_PROMPT}\n\n{SUMMARIZATION_PROMPT}\nAim for about {SUMMARY_TARGET_TOKENS} tokens of checkpoint text; this is a soft target, not padding. Prioritize what the next session needs within that room.{focus}{source_dates}")
}

// The appended summary request, shared with the fitter so these instructions take room too.
fn summary_prompt(model: &Model, messages: &[Message], thinking: &str, instructions: Option<&str>, source_dates: &str) -> UserMessage {
    let focus = instructions.filter(|focus| !focus.is_empty()).map(|focus| format!("\n\nAdditional focus: {focus}")).unwrap_or_default();
    let prompt = |target| UserMessage { content: TextOrBlocks::Text(format!("{IN_PLACE_PROMPT} {SUMMARIZATION_SYSTEM_PROMPT}\n\n{SUMMARIZATION_PROMPT}\nAim for about {target} tokens of checkpoint text; this is a soft target, not padding. Prioritize what the next session needs within that room.{focus}{source_dates}")), timestamp: clock::now_ms(), timer: None, origin: crate::message::InputOrigin::Harness { name: "compaction".into() }, voice: None, steer_id: None, harness_notice: false, rewritable_notice_envelope: false };
    // Include the target sentence itself in the same resolved context the output limiter sees.
    // The full target has at least as many digits as the reduced one, so this is conservative.
    let full = [messages, &[Message::User(prompt(SUMMARY_TARGET_TOKENS))]].concat();
    let updates = matches!(model.api.as_str(), "openai-completions" | "openai-responses" | "openai-codex-responses") && model.compat_flag("supportsMidConvoSystemMessages");
    let resolved = transcript::resolve_transcript(&full, updates);
    // The bridge window is input-only and already keeps output room. Its catalog allowance is
    // a target-sizing hint, not a verified Claude Code wire cap; don't subtract input twice.
    let mut allowance = if model.provider == provider::claude::PROVIDER { model.max_tokens }
        else { estimate::max_output_tokens(model.context_window, model.max_tokens, &resolved) };
    if provider::clamp_thinking_level(model, thinking) != "off" && model.api == "anthropic-messages" && !model.compat_flag("forceAdaptiveThinking") {
        allowance -= provider::anthropic_messages::thinking_budget(provider::clamp_thinking_level(model, thinking), allowance);
    }
    prompt(SUMMARY_TARGET_TOKENS.min((allowance / SUMMARY_OUTPUT_SHARE).max(1)))
}

// Only an oversized summary request may shed legacy direction payloads. Remove every historical
// copy for APIs retaining system updates; only actual removals invalidate measured usage.
pub fn strip_legacy_direction(messages: &mut [AgentMessage]) {
    let mut stripped = false;
    for message in messages.iter_mut() {
        if let AgentMessage::System(system) = message && let Some(sections) = &mut system.sections {
            stripped |= sections.shift_remove("project_direction").flatten().is_some();
        }
    }
    if stripped {
        for message in messages {
            if let AgentMessage::Assistant(answer) = message { answer.usage = Usage::default(); }
        }
    }
}

// Measure the complete summary request using the same provider projection as the send guard, the
// way compaction's trigger measures the context (estimate::request_estimate).
pub fn summary_request_tokens(messages: &[AgentMessage], model: &Model, session: &Session, thinking: &str, instructions: Option<&str>) -> u64 {
    estimate::request_estimate(model, &summary_request(messages, model, session, thinking, instructions))
}

// The summary request as it's sent: the context's messages, then the summary prompt.
fn summary_request(messages: &[AgentMessage], model: &Model, session: &Session, thinking: &str, instructions: Option<&str>) -> Vec<Message> {
    let mut request = to_model_messages(messages, session.header().notice_token.as_deref());
    request.push(Message::User(summary_prompt(model, &request, thinking, instructions, &source_dates(session, messages))));
    request
}

// A compaction's summary (agent.rs run_auto_compaction): `request` is the session's own, as its
// turns send it, with only the summary prompt appended. Unchanged prefixes can use the provider's
// cache. No retry here; notes refresh only after an accepted summary.
// `instructions` is the user's focus for /compact.
pub async fn summarize_in_place(request: Request<'_>, instructions: Option<&str>, source_dates: &str) -> AssistantMessage {
    let messages = [request.messages, &[Message::User(summary_prompt(request.model, request.messages, request.thinking_level, instructions, source_dates))]].concat();
    // A protected summary or one oversized turn may survive fit. Refuse that request rather than
    // send it over the input ceiling or cut the user's text; a failed compaction keeps the history.
    if let Some(limit) = request.model.max_input_tokens {
        let tokens = estimate::request_estimate(request.model, &messages);
        if tokens > limit {
            let mut failed = provider::new_output(request.model, &request.model.api);
            failed.stop_reason = StopReason::Error;
            failed.request_not_sent = true;
            failed.error_message = Some(format!("Summary request exceeds the model's input limit ({tokens} estimated tokens, {limit} allowed)"));
            return failed;
        }
    }
    let (sender, _receiver) = mpsc::unbounded_channel();
    provider::stream(
        Request {
            messages: &messages,
            in_place: true,
            max_output_tokens: Some(MAINTENANCE_MAX_OUTPUT_TOKENS),
            readonly_cache_breakpoint: true,
            ..request
        },
        sender,
    )
    .await
}

// The agent records the response's usage and checks its cache before deciding whether it is a
// usable checkpoint. A refused or cancelled summary still spent those tokens.
pub fn accept_summary(preparation: &Preparation, response: AssistantMessage) -> Result<Summary, String> {
    Ok(finish(preparation, summary_text(&response, "Summarization")?, response.usage))
}

// A context cut to fit `budget` tokens for its summary request (a no-op when it fits, as it does
// whenever the model's own count of the last request left room). Tool results are shortened first,
// the longest first: those after the last answer (what overflowed; everything before them is what
// the last request sent and the cache holds), then all of them. Past that the oldest turns go, but
// never a system message or the previous compaction's summary, which the new one has to carry on.
// Measure the whole summary request, including its prompt and resolved tools.
pub fn fit(messages: &mut Vec<AgentMessage>, budget: u64, model: &Model, session: &Session, thinking: &str, instructions: Option<&str>) {
    let request = |messages: &[AgentMessage]| summary_request(messages, model, session, thinking, instructions);
    // Once anything before the last answer is cut, the counts the answers carry no longer describe
    // what's sent, so from then on the request is measured from its text, in the model's own units:
    // `scale`, the model's count of the whole request over the estimate from its characters (1
    // with no count to go on), so a cut takes off what it would and no more.
    let whole = request(messages);
    let scale = estimate::request_estimate(model, &whole) as f64 / estimate::request_tokens(model, &whole).max(1) as f64;
    let total = |messages: &[AgentMessage], counted: bool| {
        let request = request(messages);
        if counted { estimate::request_estimate(model, &request) } else { (estimate::request_tokens(model, &request) as f64 * scale) as u64 }
    };
    let tail = messages.iter().rposition(|message| matches!(message, AgentMessage::Assistant(_))).map_or(0, |at| at + 1);
    let mut cut_before_answer = false;
    for from in [tail, 0] {
        let now = total(messages, true);
        // What's after the last answer is estimated from its characters as it is, the rest in the
        // model's units.
        let chars_per_token = if from < tail { estimate::CHARS_PER_TOKEN / scale } else { estimate::CHARS_PER_TOKEN };
        if now > budget && shorten_results(messages, from, now - budget, chars_per_token) && from < tail { cut_before_answer = true; }
    }
    let uncounted = |messages: &mut Vec<AgentMessage>| for message in messages.iter_mut() {
        if let AgentMessage::Assistant(answer) = message {
            answer.usage = Usage::default();
            answer.prefix_altered = true;
        }
    };
    if cut_before_answer { uncounted(messages); }
    let kept = |message: &AgentMessage| matches!(message, AgentMessage::System(_) | AgentMessage::CompactionSummary(_));
    while total(messages, !cut_before_answer) > budget {
        let Some(first) = messages.iter().position(|message| !kept(message)) else { break };
        let Some(next) = messages[first + 1..].iter().position(|message| matches!(message, AgentMessage::User(_))).map(|at| first + 1 + at) else { break };
        let cut: Vec<usize> = (first..next).filter(|&at| !kept(&messages[at])).collect();
        for at in cut.into_iter().rev() {
            messages.remove(at);
        }
        if !cut_before_answer { uncounted(messages); }
        cut_before_answer = true;
    }
}

// Take `excess` tokens off the tool results from `from` on, at `chars_per_token`, the longest first: every text
// longer than one cap is cut to it, the longest cap that takes enough off, so a short result is
// never touched and as few are cut as can be. Lengths are UTF-16 units, as truncate_for_summary
// counts them. Output: whether any text was cut.
fn shorten_results(messages: &mut [AgentMessage], from: usize, excess: u64, chars_per_token: f64) -> bool {
    let length = |text: &str| text.encode_utf16().count();
    let lengths: Vec<usize> = messages[from..].iter().flat_map(|message| match message {
        AgentMessage::ToolResult(result) => result.content.iter().filter_map(|block| if let Content::Text { text, .. } = block { Some(length(text)) } else { None }).collect(),
        _ => Vec::new(),
    }).collect();
    let wanted = (excess as f64 * chars_per_token).ceil() as usize;
    // What cutting each text past `cap` to it takes off: a cut text keeps `cap` units and a note of
    // what was cut. The longest cap that takes off enough, or none at all when even that can't.
    let taken = |cap: usize| lengths.iter().map(|&length| length.saturating_sub(cap + TRUNCATION_NOTE_CHARS)).sum::<usize>();
    let (mut low, mut high) = (0, lengths.iter().copied().max().unwrap_or(0));
    while low < high {
        let middle = (low + high).div_ceil(2);
        if taken(middle) >= wanted { low = middle } else { high = middle - 1 }
    }
    let mut cut = false;
    for message in &mut messages[from..] {
        if let AgentMessage::ToolResult(result) = message {
            for block in &mut result.content {
                if let Content::Text { text, .. } = block && length(text) > low + TRUNCATION_NOTE_CHARS {
                    *text = truncate_for_summary(text, low);
                    cut = true;
                }
            }
        }
    }
    cut
}

// The summary with the file lists after it, and what pi stores with it.
fn finish(preparation: &Preparation, mut summary: String, usage: Usage) -> Summary {
    let (read_files, modified_files) = preparation.file_ops.lists();
    summary.push_str(&format_file_operations(&read_files, &modified_files));
    Summary {
        summary,
        first_kept_entry_id: preparation.first_kept_entry_id.clone(),
        tokens_before: preparation.tokens_before,
        usage,
        details: json!({"readFiles": read_files, "modifiedFiles": modified_files}),
    }
}
