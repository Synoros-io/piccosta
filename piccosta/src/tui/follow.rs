// Each attached session's view, from what its host sends (attach/view.rs): its messages as the
// window draws them, and the session's state around them.
use super::{render, Slot};
use crate::message::AgentMessage;
use serde_json::Value;
use std::collections::HashMap;
use std::path::PathBuf;

#[derive(Default)]
pub(super) struct Transcript {
    pub messages: Vec<AgentMessage>,
    pub tools: HashMap<String, render::ToolView>,
    pub call_owner: HashMap<String, usize>,
    pub cache: HashMap<usize, (u16, render::Flags, render::Rows)>,
    pub context_tokens: u64,
    pub cost: crate::provider::responses::Tally,
}

impl Transcript {
    pub fn touch(&mut self, call_id: &str) {
        if let Some(index) = self.call_owner.get(call_id) { self.cache.remove(index); }
    }

    pub fn remember(&mut self, message: AgentMessage) {
        match &message {
            AgentMessage::Assistant(reply) => {
                for block in &reply.content {
                    if let crate::message::Content::ToolCall { id, .. } = block { self.call_owner.insert(id.clone(), self.messages.len()); }
                }
                if let Some(before) = self.messages.iter().rposition(|message| matches!(message, AgentMessage::Assistant(_))) { self.cache.remove(&before); }
                let usage = &reply.usage;
                let used = crate::provider::estimate::context_tokens(usage);
                if used > 0 { self.context_tokens = used; }
                self.cost.add(usage, &reply.provider);
            }
            AgentMessage::ToolResult(result) => {
                self.tools.insert(result.tool_call_id.clone(), render::ToolView::counted(result.details.as_ref(), result.is_error, false));
                self.touch(&result.tool_call_id);
            }
            _ => {}
        }
        self.messages.push(message);
    }

    // Auxiliary usage has no transcript message and must not replace the context-size reading.
    pub fn account(&mut self, entry: &crate::session::SessionEntry) {
        if let crate::session::SessionEntry::Usage { provider, usage, .. } = entry { self.cost.add(usage, provider); }
    }

    fn from_messages(messages: impl IntoIterator<Item = AgentMessage>) -> Self {
        let mut transcript = Self::default();
        for message in messages { transcript.remember(message); }
        transcript
    }

    pub fn append(&mut self, mut delta: Self) {
        if delta.messages.iter().any(|message| matches!(message, AgentMessage::Assistant(_)))
            && let Some(before) = self.messages.iter().rposition(|message| matches!(message, AgentMessage::Assistant(_))) { self.cache.remove(&before); }
        for call in delta.tools.keys() { self.touch(call); }
        let offset = self.messages.len();
        self.call_owner.extend(delta.call_owner.into_iter().map(|(id, index)| (id, index + offset)));
        self.tools.extend(delta.tools);
        self.messages.append(&mut delta.messages);
        (self.context_tokens, self.cost) = (delta.context_tokens, delta.cost);
    }
}

// How a view frame changes what a slot holds (attach/view.rs Mode).
#[derive(PartialEq)]
enum Mode { Replace, Add, Prepend }

pub(super) struct Followed {
    title: String,
    id: String,
    cwd: PathBuf,
    model: String,
    thinking: String,
    // The model's window and whether it runs fast, as its host said; None when it didn't.
    context_window: Option<u64>,
    fast: Option<bool>,
    team: crate::host::Team,
    // Messages in its file waiting for a run to take them (session queued): shown above the editor.
    queued: Vec<String>,
    // Whether there's more before what the slot has, and where: what an ask for older says it's
    // asking from, so each place is asked once.
    older: Option<u64>,
    pub transcript: Transcript,
    mode: Mode,
}

impl Followed {
    // A view frame from the session's host. Output: Err when it isn't one.
    pub fn from_wire(mut view: Value) -> Result<Self, String> {
        let messages: Vec<AgentMessage> = serde_json::from_value(view["messages"].take()).map_err(|error| format!("its view was something else: {error}"))?;
        let mut transcript = Transcript::from_messages(messages);
        transcript.context_tokens = view["contextTokens"].as_u64().unwrap_or(0);
        transcript.cost = serde_json::from_value(view["cost"].take()).unwrap_or_default();
        let text = |key: &str| view[key].as_str().unwrap_or_default().to_string();
        Ok(Self {
            title: text("title"), id: text("id"), cwd: text("cwd").into(), model: text("model"), thinking: text("thinking"),
            context_window: view["contextWindow"].as_u64(), fast: view["fast"].as_bool(),
            team: serde_json::from_value(view["team"].take()).unwrap_or_default(),
            queued: serde_json::from_value(view["queued"].take()).unwrap_or_default(),
            older: view["older"].as_u64(),
            mode: match view["mode"].as_str() { Some("add") => Mode::Add, Some("prepend") => Mode::Prepend, _ => Mode::Replace },
            transcript,
        })
    }

    // Output: the retired transcript, to dispose of back on the worker. Applying a replacement
    // swaps ready state; neither replaying nor freeing a large conversation holds up input.
    pub fn apply(self, slot: &mut Slot) -> Option<Transcript> {
        if slot.parent.is_none() { slot.title = self.title; }
        slot.id = self.id;
        slot.cwd = self.cwd;
        slot.model = self.model;
        slot.thinking = self.thinking;
        if let Some(window) = self.context_window { slot.context_window = window; }
        if let Some(fast) = self.fast { slot.fast = fast; }
        slot.team = self.team;
        slot.queued = self.queued;
        slot.older = self.older;
        let mut transcript = self.transcript;
        match self.mode {
            Mode::Add => { slot.transcript.append(transcript); None }
            // Older messages go in front, and every place in the transcript moves, so it's made
            // again; the tools' views the slot had stay, holding what it fetched of their output.
            Mode::Prepend => {
                let (tokens, cost) = (transcript.context_tokens, transcript.cost);
                transcript.messages.extend(slot.transcript.messages.iter().cloned());
                let mut joined = Transcript::from_messages(transcript.messages);
                joined.tools.extend(slot.transcript.tools.iter().map(|(id, view)| (id.clone(), view.clone())));
                (joined.context_tokens, joined.cost) = (tokens, cost);
                Some(std::mem::replace(&mut slot.transcript, joined))
            }
            // A command's report (/usage, /status, /help …) is this pane's, not the session's, so a
            // frame that brings the whole view again (a new attachment, a compaction) would drop
            // one that came before it. The pane keeps them, after what the host sent.
            Mode::Replace => {
                transcript.messages.extend(slot.transcript.messages.iter().filter(|message| super::commands::is_report(message)).cloned());
                Some(std::mem::replace(&mut slot.transcript, transcript))
            }
        }
    }
}
