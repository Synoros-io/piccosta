// What a window shows of a session, made where the session's file is, so that only that crosses to
// a window, wherever it is (Jack, 2026-11-25: "one piccosta runs and only has to send its textual
// state over the network"). A window gets:
// - its messages' text, newest last: a page when it attaches, and the page before each time it
//   scrolls to the top of what it has (older);
// - each tool call as the line it draws for it: its name, a few words of its arguments, how many
//   lines its output has and whether it failed. A call's output goes only when the window shows it
//   (tools open, ctrl+o), a screen of it at a time as the user scrolls through it (output);
// - the session's title, model, thinking level, team, queue, context size and cost.
// What it doesn't draw stays here: system prompts, a compaction's summary, a call's whole arguments
// (an edit carries whole files), pictures, and an ACP agent's own output (agy's calls are one line).
// Wrapping to the window's width is the window's. Each frame names the entries its messages start
// and end at; a window attaching again says the first and last it has, and carries on from there
// when they're both still shown (R23: nothing is guessed, no offset into the file is trusted).

use crate::message::{AgentMessage, Content, TextOrBlocks};
use crate::provider::responses::Tally;
use crate::session::{Session, SessionEntry};
use serde_json::{Map, Value, json};
use std::collections::HashSet;
use std::io::{Read, Seek};
use std::path::Path;

// How much of the newest messages, as sent, a window gets when it attaches and at each scroll to
// the top: a screen of text is a few KiB (60 rows of 200 columns is 12 KB), so about a screen and a
// little scrollback. A window whose screen it doesn't fill asks for the page before at once.
const PAGE_BYTES: usize = 16 * 1024;
// The most of a call's output one ask brings, whatever rows it asks for: a screen of long lines.
const OUTPUT_BYTES: usize = 16 * 1024;
// The most of a compaction or branch summary kept in a view frame so ctrl+o can inspect it
// without inflating paging frames.
const SUMMARY_PREVIEW_BYTES: usize = 12 * 1024;
const TRUNCATION_MARKER: &str = "\n… (truncated)";

pub(crate) struct View {
    journal: std::fs::File,
    session: Session,
    // Where the entries held start in the file (just after the header when they're all of it), where
    // the header ends, and where the next whole line starts.
    first: u64,
    header: u64,
    read: u64,
    // The messages a window shows of what's held, oldest first, each with the id of the entry it
    // came from; the window has those from `sent` on.
    shown: Vec<(String, AgentMessage)>,
    sent: usize,
    // The calls an ACP agent ran itself: a window draws their line only, never their output.
    external: HashSet<String>,
    // What the file said up to where this view first read to (attach.rs summary), and how many
    // entries came after that.
    summary: Value,
    appended: usize,
    tokens: u64,
    cost: Tally,
}

// How a view frame changes what the window holds: all of it again, messages after it, or before.
#[derive(Clone, Copy)]
enum Mode { Replace, Add, Prepend }

impl View {
    // A view of the session in `file`, from its end: the header and the whole entries in the tail
    // window (or one oversized entry), read here and never sent as they are.
    // Output: the view, with the window's first page ready to send (frame).
    pub fn open(file: &Path, mut journal: std::fs::File, end: u64) -> std::io::Result<Self> {
        // Don't let the last line's own newline start an empty page if that line fills the tail.
        let (first, head) = super::tail_start(&mut journal, end.saturating_sub(1))?;
        let first = first.max(head.len() as u64);
        let (text, read) = whole_lines(&mut journal, first, end)?;
        let session = Session::parse(file, &format!("{}{text}", String::from_utf8_lossy(&head))).map_err(|error| std::io::Error::other(error.to_string()))?;
        let mut view = Self {
            journal, session, first, header: head.len() as u64, read, shown: Vec::new(), sent: 0, external: HashSet::new(),
            summary: Value::Null, appended: 0, tokens: 0, cost: Tally::default(),
        };
        view.rebuild();
        if view.shown.is_empty() { view.read_older()?; }
        view.sent = view.page_start(view.shown.len());
        Ok(view)
    }

    // Where the file has been read to: what the summary of what came before covers.
    pub fn read(&self) -> u64 { self.read }

    // Whether the view holds less than the whole file, so a summary of the rest is wanted.
    pub fn partial(&self) -> bool { self.first > self.header }

    // The first frame: what the window shows when it attaches. A window that had the messages from
    // entry `first` to entry `last` gets what came after them, when both are still shown; any
    // other gets the newest page.
    pub fn first_frame(&mut self, had: Option<(&str, &str)>) -> Value {
        let found = had.and_then(|(first, last)| Some((self.position(first)?, self.shown.iter().rposition(|(id, _)| id == last)?)));
        match found {
            Some((first, last)) if first <= last => {
                self.sent = first;
                self.frame(Mode::Add, last + 1)
            }
            _ => self.frame(Mode::Replace, self.sent),
        }
    }

    // Where the first message from entry `id` is among those shown.
    fn position(&self, id: &str) -> Option<usize> { self.shown.iter().position(|(shown, _)| shown == id) }

    // What the whole file before this view's end said (attach.rs summary): the session's title,
    // model and cost, where the entries held don't say. Output: the frame saying so.
    pub fn summarized(&mut self, summary: Value) -> Value {
        self.summary = summary;
        self.account();
        self.frame(Mode::Add, self.shown.len())
    }

    // The entries written since, through `end`: the frame adding what they show, or showing all of
    // it again when they changed what came before (a different branch).
    // None when no whole line came.
    pub fn grow(&mut self, end: u64) -> std::io::Result<Option<Value>> {
        if end <= self.read { return Ok(None); }
        let (text, read) = whole_lines(&mut self.journal, self.read, end)?;
        if read == self.read { return Ok(None); }
        self.read = read;
        let before = self.session.entries().len();
        let mut replace = self.session.follow_lines(&text);
        let added = &self.session.entries()[before..];
        self.appended += added.len();
        replace |= added.iter().any(|entry| matches!(entry, SessionEntry::Message { message: AgentMessage::System(_), .. }));
        // A compaction or prune changes the model's context but only adds to the transcript.
        // Keep the window's scrollback whenever the rebuilt branch still starts the same.
        if replace {
            let before: Vec<String> = self.shown.iter().map(|(id, _)| id.clone()).collect();
            self.rebuild();
            if before.len() <= self.shown.len() && self.shown.iter().zip(&before).all(|((id, _), was)| id == was) {
                return Ok(Some(self.frame(Mode::Add, before.len())));
            }
            self.sent = self.page_start(self.shown.len());
            return Ok(Some(self.frame(Mode::Replace, self.sent)));
        }
        // Each new context message adds to the context, a reply's usage saying what all of it came
        // to; synthetic display notes (ACP notices, prune records) are never part of model context.
        let mut messages: Vec<(String, AgentMessage)> = Vec::new();
        for entry in added {
            let id = entry.id().to_string();
            if let Some(note) = entry_note(entry) {
                messages.push((id.clone(), note));
            }
            for message in crate::session::entry_context_messages(entry) {
                if let Some(usage) = crate::compaction::assistant_usage(&message) {
                    self.tokens = crate::provider::estimate::context_tokens(usage);
                } else {
                    self.tokens += crate::compaction::estimate_tokens(&message);
                }
                messages.push((id.clone(), message));
            }
        }
        add_cost(&mut self.cost, added);
        let from = self.shown.len();
        self.shown.extend(messages.iter().filter_map(|(id, message)| shown(message, &mut self.external).map(|message| (id.clone(), message))));
        Ok(Some(self.frame(Mode::Add, from)))
    }

    // The page before the window's first message, from entry `before`, read from the file when
    // that's the first held, until there's a message to show or the file's start. Output: the frame
    // putting it in front; a replacement when the window's first message isn't shown here.
    pub fn older(&mut self, before: &str) -> std::io::Result<Value> {
        let Some(position) = self.position(before) else {
            self.sent = self.page_start(self.shown.len());
            return Ok(self.frame(Mode::Replace, self.sent));
        };
        // Asked again from a place the window has since gone back past: it has that page.
        if position > self.sent { return Ok(self.frame(Mode::Prepend, self.sent)); }
        self.sent = position;
        if self.sent == 0 { self.sent = self.read_older()?; }
        let end = self.sent;
        self.sent = self.page_start(end);
        Ok(self.frame(Mode::Prepend, end))
    }

    // How many messages were prepended. Skip pages with no visible entries, and search before
    // the preceding line's newline so even a line larger than the tail read makes progress.
    fn read_older(&mut self) -> std::io::Result<usize> {
        let had = self.shown.len();
        while self.shown.len() == had && self.partial() {
            let (start, _) = super::tail_start(&mut self.journal, self.first - 1)?;
            let (text, _) = whole_lines(&mut self.journal, start, self.first)?;
            self.session.prepend_lines(&text);
            self.first = start;
            self.rebuild();
        }
        Ok(self.shown.len() - had)
    }

    // A screen of the output of the call `id`: from byte `from` of it as drawn (tui/render.rs clean,
    // its diff for an edit), at most `rows` lines and OUTPUT_BYTES, ending on a character. Output:
    // {"output": {id, from, text, diff, more}}, `more` saying there's more after it; none for a call
    // that isn't in what's held (the window had it from a view since replaced).
    pub fn output(&self, id: &str, from: usize, rows: usize) -> Value {
        let found = self.session.entries().iter().rev().find_map(|entry| match entry {
            SessionEntry::Message { message: AgentMessage::ToolResult(result), .. } if result.tool_call_id == id => Some(result),
            _ => None,
        });
        let Some(result) = found else { return json!({"output": {"id": id, "from": from, "text": "", "diff": false, "more": false}}) };
        let diff = result.details.as_ref().and_then(|details| details.get("diff")).and_then(Value::as_str);
        let text = crate::tui::render::clean(&diff.map_or_else(|| TextOrBlocks::Blocks(result.content.clone()).text(), str::to_string));
        let from = text.floor_char_boundary(from.min(text.len()));
        let rest = &text[from..];
        let lines = rest.match_indices('\n').nth(rows.max(1) - 1).map_or(rest.len(), |(at, _)| at + 1);
        let end = rest.floor_char_boundary(lines.min(OUTPUT_BYTES));
        json!({"output": {"id": id, "from": from, "text": &rest[..end], "diff": diff.is_some(), "more": from + end < text.len()}})
    }

    // An event of the session's runtime as the window draws it, in place: a call's arguments as its
    // line, its output as its line count, a reply's start as its message is shown. Output: false for one it doesn't draw at all (a call's arguments
    // streaming in).
    pub fn event(&mut self, event: &mut Value) -> bool {
        match event["type"].as_str().unwrap_or_default() {
            "message_update" => {
                let update = &mut event["assistantMessageEvent"];
                match update["type"].as_str() {
                    Some("toolcall_delta") => return false,
                    Some("toolcall_end") => {
                        let call = &mut update["toolCall"];
                        if call["external"] == true && let Some(id) = call["id"].as_str() { self.external.insert(id.to_string()); }
                        if let Some(arguments) = call["arguments"].as_object() { call["arguments"] = Value::Object(call_line(arguments)); }
                    }
                    _ => {}
                }
            }
            "message_start" => {
                if let Some(message) = serde_json::from_value(event["message"].take()).ok().and_then(|message| shown(&message, &mut self.external)) {
                    event["message"] = serde_json::to_value(message).unwrap_or_default();
                }
            }
            "tool_execution_start" | "tool_execution_update" | "tool_execution_end" => {
                if let Some(arguments) = event["args"].as_object() { event["args"] = Value::Object(call_line(arguments)); }
                for key in ["partialResult", "result"] {
                    if let Some(result) = event.get_mut(key).filter(|result| !result.is_null()) {
                        let text = result["content"].as_array().into_iter().flatten().filter_map(|block| block["text"].as_str()).collect::<Vec<_>>().join("\n");
                        *result = counted(&text, result.get("details"));
                    }
                }
            }
            // What a compaction did: numbers plus a bounded preview of the summary (used by --single).
            "compaction_end" => if let Some(result) = event.get_mut("result").filter(|result| result.is_object()) {
                let summary = result.get("summary").and_then(Value::as_str).map(|text| {
                    let mut preview = text.to_string();
                    clamp_summary(&mut preview);
                    preview
                });
                let mut trimmed = json!({"tokensBefore": result["tokensBefore"], "estimatedTokensAfter": result["estimatedTokensAfter"]});
                if let Some(summary) = summary {
                    trimmed["summary"] = json!(summary);
                }
                *result = trimmed;
            },
            _ => {}
        }
        true
    }

    // The window shows the branch as written; only the model's context is compacted or pruned.
    fn rebuild(&mut self) {
        let mut external = HashSet::new();
        self.shown = self.session.path_to_leaf().into_iter()
            .flat_map(|entry| entry_note(entry).into_iter().chain(crate::session::entry_context_messages(entry)).map(move |message| (entry.id(), message)))
            .filter_map(|(id, message)| shown(&message, &mut external).map(|message| (id.to_string(), message)))
            .collect();
        self.external = external;
        self.account();
    }

    // The context size and cost of the whole session. A view that starts partway through the file
    // has the summary's cost for the file up to where it first read, and adds what came since; its
    // context is the summary's too when no compaction in what's held says otherwise.
    fn account(&mut self) {
        let (projection, branch) = (self.session.projection(), self.session.path_to_leaf());
        self.tokens = crate::compaction::estimate_projected_context_tokens(&projection, &branch).tokens;
        if !self.summary.is_null() && !branch.iter().any(|entry| matches!(entry, SessionEntry::Compaction { .. })) {
            self.tokens = self.summary["contextTokens"].as_u64().unwrap_or(self.tokens);
        }
        self.cost = match serde_json::from_value::<Tally>(self.summary["cost"].clone()) {
            Ok(mut cost) => {
                let entries = self.session.entries();
                add_cost(&mut cost, &entries[entries.len().saturating_sub(self.appended)..]);
                cost
            }
            Err(_) => {
                let mut cost = Tally::default();
                for message in projection.iter().flat_map(|entry| &entry.messages) {
                    if let AgentMessage::Assistant(reply) = message { cost.add(&reply.usage, &reply.provider); }
                }
                for entry in &branch {
                    if let SessionEntry::Usage { provider, usage, .. } = entry { cost.add(usage, provider); }
                }
                cost
            }
        };
    }

    // Where the page ending at `end` starts: PAGE_BYTES of messages as sent, at least one.
    fn page_start(&self, end: usize) -> usize {
        let mut size = 0;
        let mut start = end;
        while start > 0 && (start == end || size < PAGE_BYTES) {
            start -= 1;
            size += serde_json::to_string(&self.shown[start].1).map_or(0, |text| text.len());
        }
        start
    }

    // A frame of the view: the session's state, and the messages it brings: from `sent` to the end
    // for a replacement, from `bound` on for an addition, and from `sent` to `bound` (what the
    // window had started at) for older ones.
    fn frame(&self, mode: Mode, bound: usize) -> Value {
        let (range, mode) = match mode {
            Mode::Replace => (self.sent..self.shown.len(), "replace"),
            Mode::Add => (bound..self.shown.len(), "add"),
            Mode::Prepend => (self.sent..bound, "prepend"),
        };
        let session = &self.session;
        let summary = &self.summary;
        let said = |key: &str| summary[key].as_str().map(str::to_string);
        let (model, thinking) = session.state();
        let model = model.map(|(provider, id)| format!("{provider}/{id}")).or_else(|| said("model")).unwrap_or_default();
        // The level and the team where what's held says them, else as the whole file did.
        let level_here = session.path_to_leaf().iter().any(|entry| matches!(entry, SessionEntry::ThinkingLevelChange { .. }));
        let thinking = if level_here { thinking } else { said("thinking").unwrap_or(thinking) };
        let title = if crate::host::name(session).is_some() { None } else { said("title") }.unwrap_or_else(|| crate::host::title(session));
        let team = Some(crate::host::team(session)).filter(|team| !team.models.is_empty()).map(|team| json!(team)).unwrap_or_else(|| summary["team"].clone());
        let queued: Vec<String> = session.queued().iter().filter_map(|message| if let AgentMessage::User(user) = message { Some(user.content.text()) } else { None }).collect();
        // More before what the window has: messages held and not sent, or file not read yet. The
        // number is the count it has then, so each place is asked from once.
        let older = (self.sent > 0 || self.partial()).then_some(self.shown.len() - self.sent);
        let page = &self.shown[range];
        let messages: Vec<&AgentMessage> = page.iter().map(|(_, message)| message).collect();
        let (first, last) = (page.first().map(|(id, _)| id), page.last().map(|(id, _)| id));
        json!({"view": {"mode": mode, "first": first, "last": last, "title": title, "id": session.id(), "cwd": session.header().cwd, "model": model, "thinking": thinking,
            "contextWindow": summary["contextWindow"], "fast": summary["fast"], "team": team, "queued": queued, "older": older,
            "contextTokens": self.tokens, "cost": self.cost, "messages": messages}})
    }
}

// The bytes from `from` to `to` as text, through the last whole line in them, and where that line
// ends. A line still being written waits for its end.
fn whole_lines(journal: &mut std::fs::File, from: u64, to: u64) -> std::io::Result<(String, u64)> {
    let mut bytes = Vec::new();
    journal.seek(std::io::SeekFrom::Start(from))?;
    journal.take(to.saturating_sub(from)).read_to_end(&mut bytes)?;
    let whole = bytes.iter().rposition(|byte| *byte == b'\n').map_or(0, |end| end + 1);
    Ok((String::from_utf8_lossy(&bytes[..whole]).into_owned(), from + whole as u64))
}

// A message as a window draws it, None for one it doesn't draw (tui/mod.rs message_rows). Its
// text stays whole; a call is its name and a few words of its arguments (tui/render.rs summary);
// a result is its line count until the window shows it (output); what only a model reads back
// (signatures, a compaction's summary, pictures) stays here. `external` gathers the calls an ACP
// agent ran itself.
fn shown(message: &AgentMessage, external: &mut HashSet<String>) -> Option<AgentMessage> {
    let mut message = message.clone();
    match &mut message {
        AgentMessage::System(_) | AgentMessage::BashExecution(_) => return None,
        AgentMessage::Custom(custom) if !custom.display => return None,
        AgentMessage::User(user) => if let TextOrBlocks::Blocks(blocks) = &mut user.content { blocks.retain(|block| !matches!(block, Content::Image { .. })); },
        AgentMessage::Assistant(reply) => {
            reply.content.retain(|block| !matches!(block, Content::Image { .. }));
            for block in &mut reply.content {
                match block {
                    Content::Text { text_signature, .. } => *text_signature = None,
                    Content::Thinking { thinking_signature, .. } => *thinking_signature = None,
                    Content::ToolCall { external: by_agent, id, arguments, arguments_error, thought_signature, .. } => {
                        if *by_agent { external.insert(id.clone()); }
                        *arguments = call_line(arguments);
                        (*arguments_error, *thought_signature) = (None, None);
                    }
                    Content::Image { .. } => {}
                }
            }
        }
        AgentMessage::ToolResult(result) => {
            let view = counted(&TextOrBlocks::Blocks(std::mem::take(&mut result.content)).text(), result.details.as_ref());
            result.details = Some(view["details"].clone());
        }
        AgentMessage::CompactionSummary(summary) => clamp_summary(&mut summary.summary),
        AgentMessage::BranchSummary(summary) => clamp_summary(&mut summary.summary),
        AgentMessage::Custom(_) => {}
    }
    Some(message)
}

// A call's arguments as the few words its line shows of them.
fn call_line(arguments: &Map<String, Value>) -> Map<String, Value> {
    Map::from_iter([("summary".to_string(), Value::String(crate::tui::render::summary(arguments)))])
}

// A tool's output as a result a window draws while it's folded: no text, and how many lines the
// output has as drawn (its diff, for an edit).
fn counted(text: &str, details: Option<&Value>) -> Value {
    let diff = details.and_then(|details| details.get("diff")).and_then(Value::as_str);
    json!({"content": [], "details": {"lines": crate::tui::render::clean(diff.unwrap_or(text)).lines().count()}})
}

// Add what `entries` cost: their usage records and the replies they hold.
fn add_cost(cost: &mut Tally, entries: &[SessionEntry]) {
    for entry in entries {
        if let SessionEntry::Usage { provider, usage, .. } = entry { cost.add(usage, provider); }
        for message in crate::session::entry_context_messages(entry) {
            if let AgentMessage::Assistant(reply) = message { cost.add(&reply.usage, &reply.provider); }
        }
    }
}

fn clamp_summary(text: &mut String) {
    if text.len() > SUMMARY_PREVIEW_BYTES {
        let cut = text.floor_char_boundary(SUMMARY_PREVIEW_BYTES.saturating_sub(TRUNCATION_MARKER.len()));
        text.truncate(cut);
        text.push_str(TRUNCATION_MARKER);
    }
}

// Harness-written custom entries (ACP notes and Tier 1 prune records) rendered in the transcript
// without becoming part of the model's conversation.
fn entry_note(entry: &SessionEntry) -> Option<AgentMessage> {
    let SessionEntry::Custom { base, custom_type, data: Some(data) } = entry else { return None };
    let mut text = if custom_type == crate::provider::acp_client::NOTE {
        data["text"].as_str()?.to_string()
    } else if custom_type == crate::prune::RECORD_TYPE {
        crate::prune::summary_text(data)
    } else {
        return None;
    };
    clamp_summary(&mut text);
    Some(AgentMessage::Custom(crate::message::CustomMessage {
        custom_type: custom_type.clone(), origin: Default::default(), content: TextOrBlocks::Text(text),
        display: true, details: None, timestamp: crate::clock::ms_from_iso(&base.timestamp).unwrap_or(0), steer_id: None,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::CompactionSummaryMessage;
    use crate::session::EntryBase;

    #[test]
    fn shown_preserves_and_clamps_compaction_summary() {
        let mut ext = HashSet::new();
        let short = AgentMessage::CompactionSummary(CompactionSummaryMessage {
            summary: "## Goal\nKeep training run alive".into(),
            tokens_before: 120_000,
            timestamp: 1,
        });
        let Some(AgentMessage::CompactionSummary(got)) = shown(&short, &mut ext) else {
            panic!("expected compaction summary");
        };
        assert_eq!(got.summary, "## Goal\nKeep training run alive");

        let huge = AgentMessage::CompactionSummary(CompactionSummaryMessage {
            summary: "é".repeat(SUMMARY_PREVIEW_BYTES),
            tokens_before: 250_000,
            timestamp: 2,
        });
        let Some(AgentMessage::CompactionSummary(clamped)) = shown(&huge, &mut ext) else {
            panic!("expected clamped compaction summary");
        };
        assert!(clamped.summary.ends_with(TRUNCATION_MARKER));
        assert!(clamped.summary.len() <= SUMMARY_PREVIEW_BYTES);
    }

    #[test]
    fn entry_note_renders_prune_record_with_items() {
        let entry = SessionEntry::Custom {
            base: EntryBase { id: "e1".into(), parent_id: None, timestamp: "2026-12-08T00:00:00Z".into() },
            custom_type: crate::prune::RECORD_TYPE.into(),
            data: Some(json!({
                "source": "curate-bg",
                "dropped": 3,
                "noted": 2,
                "tokensBefore": 180000,
                "tokensAfter": 64000,
                "items": ["curated [bash train.py, ~12k tok]: epoch 4 loss 0.31, ckpt=/tmp/e4.pt", "trimmed [read log.txt, ~8k tok]"]
            })),
        };
        let Some(AgentMessage::Custom(msg)) = entry_note(&entry) else {
            panic!("expected custom message for prune record");
        };
        assert!(msg.display);
        let text = msg.content.text();
        assert!(text.contains("Pruned (curate-bg): 3 trimmed, 2 curated (180k → 64k tokens)"), "got: {text}");
        assert!(text.contains("epoch 4 loss 0.31"));

        let oversized = SessionEntry::Custom {
            base: EntryBase { id: "e2".into(), parent_id: None, timestamp: "2026-12-08T00:00:00Z".into() },
            custom_type: crate::prune::RECORD_TYPE.into(),
            data: Some(json!({
                "source": "curate-bg",
                "dropped": 1,
                "noted": 1,
                "tokensBefore": 180000,
                "tokensAfter": 64000,
                "items": ["x".repeat(SUMMARY_PREVIEW_BYTES * 2)]
            })),
        };
        let Some(AgentMessage::Custom(clamped)) = entry_note(&oversized) else {
            panic!("expected clamped prune custom message");
        };
        let clamped_text = clamped.content.text();
        assert!(clamped_text.ends_with(TRUNCATION_MARKER));
        assert!(clamped_text.len() <= SUMMARY_PREVIEW_BYTES);
    }
}
