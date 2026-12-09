// A session attached to (attach.rs at the crate's root), read into the slot that shows it. Every
// session is, the same way wherever it runs: one attach request, to this machine's session host
// (service.rs) or to the node's through the user's carrier (costa/session.rs), which sends what the
// slot shows of it (attach/view.rs, follow.rs): the newest page of its messages, then each new one,
// older pages and a call's output as the user scrolls to them. The reply forming
// is drawn as it streams until the view brings it whole, the turn's starts, ends, retries and
// compactions set the slot's state, and the runtime's questions come up as pickers. Everything
// typed goes back on the attachment, a message or a command alike, whoever runs the session. A
// lost attachment is made again after a wait that doubles as a node terminal's does (term.rs).

use super::{App, Update, commands, follow::Followed, term};
use crate::{agent::Event, attach::wire::{self, Connection, Frame as WireFrame, Transport}, costa::{SessionHost, scratch::Notice}, message::AgentMessage};
use serde_json::{Value, json};
use std::{collections::VecDeque, sync::{Arc, Weak}, time::Instant};
use tokio::sync::{mpsc, watch};

// Messages typed and not yet answered on one attachment: more than anyone types between answers.
const INPUT_QUEUE: usize = 16;
// How far back a reply that settled is looked for among the messages the view brought.
const SETTLED_LOOKBACK: usize = 8;

// A slot's attachment: the task reading it, how it is, where input goes, and the inputs sent on
// it not yet answered, oldest first: a message's text, which goes back to the draft if the
// attachment is lost first, or None for an input with nothing to give back (esc, a command).
// Every input has its entry, so each answer is matched to the input it answers.
pub(super) struct Attachment {
    task: tokio::task::AbortHandle,
    pub state: String,
    pub(super) up: bool,
    input: mpsc::Sender<String>,
    waiting: VecDeque<Option<String>>,
    // The far piccosta said it takes session commands on this attachment (attach/controls.rs).
    controls: bool,
    pub scratch: watch::Receiver<Notice>,
}
impl Drop for Attachment { fn drop(&mut self) { self.task.abort(); } }
impl Attachment {
    // Whether a session command sent now would be understood. Output: None while the attachment
    // is down, else whether its far side takes them.
    pub fn takes_controls(&self) -> Option<bool> { self.up.then_some(self.controls) }
}

// What an attachment says, for its slot: its view, how the link is, the runtime's state, the live
// lane, and answers.
pub(super) enum Frame { View(Box<Followed>, wire::Resume), Link(String, bool), State(bool, bool, Value), Live(Value), Ordered(Value, Option<crate::runtime::Cursor>), Baseline(Value, wire::Resume, bool), Skipped, Answer(Value), Controls }

impl App {
    // Attach to the sessions shown here, and let go of the rest. A session not shown has its state
    // from the scans (scanned) or its node's list, and its runtime may be let go while nothing
    // reads it (service.rs). One not made yet has nothing to attach to until its first message
    // makes it (create).
    pub(super) fn attach_shown(&mut self) {
        for slot in 0..self.slots.len() {
            let shown = self.panes.iter().any(|pane| pane.target == super::Target::Session(slot));
            let view = &self.slots[slot];
            // One with something typed for it waiting is attached until that's sent, shown or not.
            let Some(file) = view.path.as_ref().filter(|_| shown || !view.outbox.is_empty()) else { self.slots[slot].attachment = None; continue };
            if view.attachment.is_some() { continue; }
            let host = view.remote.as_ref().map(|remote| SessionHost::new(&self.host.agent_dir, &remote.node));
            let request = wire::request(&view.id, &file.to_string_lossy(), view.flags.as_deref().unwrap_or(&self.args));
            let resume = view.resume.clone();
            let (ticket, sender) = (Arc::downgrade(&view.incarnation), self.sender.clone());
            let (input, typed) = mpsc::channel(INPUT_QUEUE);
            let (notices, scratch) = watch::channel(Notice::Empty("Waiting for the node's scratchpad…".into()));
            let task = tokio::spawn(read(host, (request, resume), slot, (ticket, sender), typed, notices));
            self.slots[slot].attachment = Some(Attachment { task: task.abort_handle(), state: String::new(), up: false, input, waiting: VecDeque::new(), controls: false, scratch });
        }
    }

    // A frame from a slot's attachment; one for a session since replaced in that slot is dropped.
    pub(super) fn attached(&mut self, slot: usize, ticket: Weak<()>, frame: Frame) {
        let visible = self.panes.iter().any(|pane| pane.target == super::Target::Session(slot));
        let view = &mut self.slots[slot];
        if !ticket.ptr_eq(&Arc::downgrade(&view.incarnation)) { return; }
        match frame {
            Frame::View(followed, resume) => {
                (view.saved, view.resume) = (true, resume);
                if let Some(old) = followed.apply(view) { self.retire(old); }
                self.settle(slot);
                let view = &mut self.slots[slot];
                if self.inline && view.restored && self.printed.0 == slot { self.printed.1 = view.messages.len(); }
                view.restored = false;
            }
            Frame::Link(state, up) => {
                if !up {
                    (view.partial, view.partial_model) = (None, None);
                    view.observe_work(false, &Value::Null);
                }
                let Some(attachment) = &mut view.attachment else { return };
                (attachment.state, attachment.up) = (state, up);
                // The next connection may reach another piccosta: it says again what it takes.
                if !up { attachment.controls = false; }
                // Sent and never answered: maybe taken, maybe not, so it's the user's to send again.
                let unanswered: Vec<String> = if up { Vec::new() } else { attachment.waiting.drain(..).flatten().collect() };
                for text in &unanswered { view.draft.insert(text); }
                if !unanswered.is_empty() { self.notice = Some("The attachment was lost before its answer: what you sent is back in the draft, maybe taken, maybe not.".into()); }
                // An attachment coming back during a close mustn't send another prompt.
                if up && !view.closing { for text in std::mem::take(&mut self.slots[slot].outbox) { self.send_on(slot, text); } }
            }
            Frame::State(running, working, state) => {
                // A turn that ended unseen (this pane attached late, or a frame was dropped).
                if view.working && !working && !visible { view.unread = true; }
                view.running = running;
                view.observe_work(working, &state);
                view.held = state["queued"].as_array().map(|queued| queued.iter().filter_map(|text| text.as_str().map(str::to_string)).collect()).unwrap_or_default();
                let model = &state["sessionModel"];
                if let Some(name) = model["model"].as_str() { view.model = name.into(); }
                if let Some(effort) = model["effort"].as_str() { view.thinking = effort.into(); }
                if let Some(window) = model["contextWindow"].as_u64() { view.context_window = window; }
                if let Some(fast) = model["fast"].as_bool() { view.fast = fast; }
                if let Some(on) = model["autoCompaction"].as_bool() { view.auto_compaction = on; }
                view.host_said = state;
            }
            Frame::Baseline(state, resume, gap) => {
                view.resume = resume;
                (view.partial, view.partial_model) = (None, None);
                view.observe_work(state["workingMs"].is_u64(), &state);
                self.replace_questions(slot, state["questions"].as_array().map_or(&[], Vec::as_slice));
                if gap { self.notice = Some("The host could not replay the old event cursor; refreshed from the session and current runtime.".into()); }
            }
            Frame::Ordered(event, cursor) => {
                view.resume.ordered = cursor;
                self.session_event(slot, event);
            }
            // A tool's end comes on the live lane only to a reader who came after it ended
            // (runtime.rs keep): those reading then had it as an ordered event.
            Frame::Live(event) if matches!(event["type"].as_str(), Some("message_start" | "message_update" | "message_end" | "tool_execution_start" | "tool_execution_update" | "tool_execution_end")) => self.session_event(slot, event),
            Frame::Live(_) => {},
            // Some of the reply forming went missing: the view brings it whole.
            Frame::Skipped => (view.partial, view.partial_model) = (None, None),
            Frame::Controls => if let Some(attachment) = &mut view.attachment { attachment.controls = true; },
            Frame::Answer(answer) => {
                let text = view.attachment.as_mut().and_then(|attachment| attachment.waiting.pop_front()).flatten();
                // What was taken back out of the queue goes into the draft, ahead of what's there.
                if let Some(taken) = answer["take-back"]["taken"].as_array().filter(|taken| !taken.is_empty()) {
                    let taken: Vec<&str> = taken.iter().filter_map(Value::as_str).collect();
                    let draft = std::mem::take(&mut view.draft.text);
                    view.draft = super::Editor::with(if draft.is_empty() { taken.join("\n") } else { format!("{}\n{draft}", taken.join("\n")) });
                    return;
                }
                if let Some(jobs) = answer["jobs"]["jobs"].as_array() {
                    let jobs: Vec<&str> = jobs.iter().filter_map(Value::as_str).collect();
                    if jobs.is_empty() { self.notice = Some("No background jobs.".into()) } else { view.messages.push(commands::report_message(jobs.join("\n"))) }
                    return;
                }
                // A screen more of a call's output, when it carries on from what the slot has.
                if let Some(output) = answer.get("output") {
                    let id = output["id"].as_str().unwrap_or_default();
                    if let Some(tool) = view.tools.get_mut(id).filter(|tool| output["from"].as_u64() == Some(tool.text.len() as u64)) {
                        tool.text.push_str(output["text"].as_str().unwrap_or_default());
                        (tool.diff, tool.more) = (output["diff"] == true, output["more"] == true);
                        view.touch(id);
                    }
                    return;
                }
                // Older messages are in place (follow.rs apply); the view says if there are more.
                if answer.get("older").is_some() || answer.get("answer").is_some() || answer.get("hurry").is_some() { return; }
                self.notice = Some(match (answer["error"].as_str(), text) {
                    (Some(error), Some(text)) => { view.draft.insert(&text); format!("Couldn't send it: {error}. It's back in the draft.") }
                    (Some(error), None) => format!("Not done: {error}."),
                    (None, _) => answered(&answer),
                });
            }
        }
    }

    // Input on a slot's attachment while it's up. Output: false when there's none up to take it.
    pub(super) fn attach_input(&mut self, slot: usize, line: Value, text: Option<String>) -> bool {
        let Some(attachment) = self.slots[slot].attachment.as_mut().filter(|attachment| attachment.up) else { return false };
        if attachment.input.try_send(line.to_string()).is_err() { return false; }
        attachment.waiting.push_back(text);
        true
    }

    // A message typed here for the slot's session, on its attachment, marked as typed at this
    // machine's keyboard; while the attachment isn't up yet, it waits in the outbox.
    pub(super) fn send_on(&mut self, slot: usize, text: String) {
        let typed = match crate::attach::client::this_machine() {
            machine if machine.is_empty() => "tui".to_owned(),
            machine => format!("tui on {machine}"),
        };
        if !self.attach_input(slot, crate::attach::client::send_request(&text, Some(&typed)), Some(text.clone())) {
            self.slots[slot].outbox.push(text);
            self.attach_shown();
        }
    }

    // Apply a numbered state transition or a live preview. The view may already hold the
    // preview's whole message or tool result; in that case there is nothing left to draw.
    fn session_event(&mut self, slot: usize, event: Value) {
        let kind = event["type"].as_str().unwrap_or_default();
        match kind {
            "message_end" => {
                if let (Some((_, started)), Some(timestamp)) = (&mut self.slots[slot].partial_model, event["timestamp"].as_i64()) { *started = timestamp; }
                return self.settle(slot);
            }
            "error" => {
                if let Some(error) = event["message"].as_str() {
                    self.slots[slot].messages.push(commands::report_message(error.into()));
                    self.notice = Some(error.into());
                }
                return;
            }
            "question" => return self.question(slot, &event),
            "question_end" => {
                let id = event["id"].as_str();
                self.questions.retain(|picker| picker.question.as_deref() != id);
                if self.picker.as_ref().is_some_and(|picker| picker.question.as_deref() == id) { self.picker = None; }
                return;
            }
            "queue_update" => {
                let texts = |name: &str| event[name].as_array().into_iter().flatten().filter_map(|text| text.as_str().map(str::to_string)).collect::<Vec<_>>();
                self.slots[slot].held = texts("steering").into_iter().chain(texts("followUp")).collect();
                return;
            }
            _ => {}
        }
        let view = &self.slots[slot];
        let text = |name: &str| event[name].as_str().unwrap_or_default().to_string();
        let args = || serde_json::from_value(event["args"].clone()).unwrap_or_default();
        let finished = |call: &str| view.tools.get(call).is_some_and(|tool| !tool.running);
        let event = match kind {
            "message_start" => match serde_json::from_value(event["message"].clone()) {
                Ok(AgentMessage::Assistant(reply)) if !settled(&view.messages, reply.timestamp) => Event::MessageStart { message: AgentMessage::Assistant(reply) },
                _ => return,
            },
            "message_update" => Event::MessageUpdate { usage: serde_json::from_value(event["usage"].clone()).unwrap_or_default(), assistant_message_event: event["assistantMessageEvent"].clone() },
            "tool_execution_start" if !finished(&text("toolCallId")) => Event::ToolExecutionStart { tool_call_id: text("toolCallId"), tool_name: text("toolName"), args: args() },
            "tool_execution_update" if !finished(&text("toolCallId")) => Event::ToolExecutionUpdate { tool_call_id: text("toolCallId"), tool_name: text("toolName"), args: args(), partial_result: event["partialResult"].clone() },
            "tool_execution_end" => Event::ToolExecutionEnd { tool_call_id: text("toolCallId"), tool_name: text("toolName"), result: event["result"].clone(), is_error: event["isError"] == true, duration_ms: None },
            "agent_start" => Event::AgentStart,
            "agent_settled" => Event::AgentSettled { aborted: event["aborted"] == true },
            "auto_retry_start" => Event::AutoRetryStart { attempt: parsed(&event["attempt"]).unwrap_or(0), max_attempts: parsed(&event["maxAttempts"]).unwrap_or(0), delay_ms: parsed(&event["delayMs"]).unwrap_or(0), error_message: text("errorMessage") },
            "auto_retry_end" => Event::AutoRetryEnd { success: event["success"] == true, attempt: parsed(&event["attempt"]).unwrap_or(0), final_error: None },
            "compaction_start" => match parsed(&event["reason"]) { Some(reason) => Event::CompactionStart { reason }, None => return },
            "compaction_end" => match parsed(&event["reason"]) {
                Some(reason) => Event::CompactionEnd { reason, result: Some(event["result"].clone()).filter(|result| !result.is_null()), aborted: event["aborted"] == true, will_retry: event["willRetry"] == true, error_message: event["errorMessage"].as_str().map(str::to_string) },
                None => return,
            },
            "entry_appended" => match parsed(&event["entry"]) { Some(entry) => Event::EntryAppended { entry }, None => return },
            _ => return,
        };
        self.update(slot, Update::Event(Box::new(event)));
    }

    // Reset this pane's pickers to the open questions at a known cursor, keeping an open picker
    // the user may already be answering.
    fn replace_questions(&mut self, slot: usize, open: &[Value]) {
        let obsolete = |picker: &super::Picker| picker.cancel == Some(slot) && picker.question.as_deref().is_some_and(|id| !open.iter().any(|question| question["id"] == id));
        self.questions.retain(|picker| !obsolete(picker));
        if self.picker.as_ref().is_some_and(obsolete) { self.picker = None; }
        for question in open { self.question(slot, question); }
    }

    // A question the session's turn asks (a tool's approval, an agent's permission request), as a
    // picker; the choice goes back on the attachment, and the first window to answer settles it.
    // Esc on it stops the turn, as it always has.
    fn question(&mut self, slot: usize, event: &Value) {
        let (id, title) = (event["id"].as_str().unwrap_or_default().to_string(), event["title"].as_str().unwrap_or_default());
        // A resumed cursor may already have displayed this question.
        if self.questions.iter().chain(&self.picker).any(|picker| picker.cancel == Some(slot) && picker.question.as_deref() == Some(&id)) { return; }
        let items: Vec<String> = event["items"].as_array().into_iter().flatten().filter_map(|item| item.as_str().map(str::to_string)).collect();
        let (answer, answered) = tokio::sync::oneshot::channel();
        let (sender, asked) = (self.sender.clone(), id.clone());
        tokio::spawn(async move { if let Ok(choice) = answered.await { let _ = sender.send((slot, Update::Answered(asked, choice))); } });
        self.questions.push_back(super::Picker { title: format!("{} · {title}", self.slots[slot].title), items, filter: String::new(), selected: 0, apply: |_, _| {}, delete: None, confirming: false, free: None, answer: Some(answer), cancel: Some(slot), text: false, masked: false, question: Some(id) });
    }

    // After the view brought messages: the reply that was forming, once it holds it whole, is
    // drawn from there and no longer as it formed.
    pub(super) fn settle(&mut self, slot: usize) {
        let view = &mut self.slots[slot];
        if view.partial_model.as_ref().is_some_and(|(_, started)| settled(&view.messages, *started)) {
            (view.partial, view.partial_model) = (None, None);
        }
    }
}

// What an answered input did, as the notice says it. Input: the answer without an error: a
// message sent or a run stopped, a compaction taken, or a setting as {its name: its value,
// "when": when it holds} (attach/controls.rs).
fn answered(answer: &Value) -> String {
    if let Some(sent) = answer["sent"].as_str().or(answer["stopped"].as_str()) { return format!("Sent: {sent}."); }
    if let Some(when) = answer["compact"].as_str() { return format!("It compacts {when}."); }
    if let Some(stopped) = answer["jobs-stop"]["stopped"].as_u64() { return format!("Stopped {stopped} background job{}.", if stopped == 1 { "" } else { "s" }); }
    let when = answer["when"].as_str().map(|when| format!(", {when}")).unwrap_or_default();
    match answer.as_object().and_then(|said| said.iter().find(|(name, _)| *name != "when")) {
        Some((name, value)) => format!("Its {name} is {}{when}.", value.as_str().map_or_else(|| value.to_string(), str::to_string)),
        None => "Done.".into(),
    }
}

// A field of a live event as the type it's read as, None when it isn't one.
fn parsed<T: serde::de::DeserializeOwned>(value: &Value) -> Option<T> {
    serde_json::from_value(value.clone()).ok()
}

// Whether the newest messages hold the reply that started at `started`.
fn settled(messages: &[AgentMessage], started: i64) -> bool {
    messages.iter().rev().take(SETTLED_LOOKBACK).any(|message| matches!(message, AgentMessage::Assistant(reply) if reply.timestamp == started))
}

// A slot's attachment, for as long as the slot holds it: to its node's host through the user's
// carrier, or to this machine's (`host` None); attached again after a wait whenever it's lost,
// from where its copy stood, its frames sent to the slot as updates.
async fn read(host: Option<SessionHost>, (request, mut resume): (Value, wire::Resume), slot: usize, (ticket, sender): (Weak<()>, tokio::sync::mpsc::UnboundedSender<(usize, Update)>), mut typed: mpsc::Receiver<String>, scratch: watch::Sender<Notice>) {
    let report = |frame: Frame| sender.send((slot, Update::Attached(ticket.clone(), Box::new(frame)))).is_ok();
    let mut wait = term::RETRY_FIRST;
    while ticket.strong_count() > 0 {
        let started = Instant::now();
        let why = connection(host.as_ref(), (&request, &mut resume), &mut typed, &report, &scratch).await.err().unwrap_or_else(|| "it ended".into());
        scratch.send_replace(Notice::Empty("Session attachment disconnected".into()));
        if started.elapsed() >= term::STEADY { wait = term::RETRY_FIRST; }
        if !report(Frame::Link(format!("{why} · again in {} s", wait.as_secs()), false)) { return; }
        tokio::time::sleep(wait).await;
        wait = (wait * 2).min(term::RETRY_CEILING);
    }
}

// One connection until it is lost; the retry and draft policy belong to the slot, not the wire.
async fn connection(host: Option<&SessionHost>, (request, resume): (&Value, &mut wire::Resume), typed: &mut mpsc::Receiver<String>, report: &impl Fn(Frame) -> bool, scratch: &watch::Sender<Notice>) -> Result<(), String> {
    let Some(host) = host else { return stream(Transport::Host, (request, resume), typed, report, scratch, &mut false).await };
    loop {
        let (carrier, route) = host.attach().await?;
        let mut up = false;
        let result = stream(Transport::Command { carrier: &carrier, native: route.native() }, (request, resume), typed, report, scratch, &mut up).await;
        if !up && let Err(error) = &result && host.attach_refused(route, error).await { continue; }
        return result;
    }
}

// Forward one attachment. Until the first frame no input can be accepted, and a carrier
// refusal can be retried without moving anything the user typed to another connection.
async fn stream(transport: Transport<'_>, (request, resume): (&Value, &mut wire::Resume), typed: &mut mpsc::Receiver<String>, report: &impl Fn(Frame) -> bool, scratch: &watch::Sender<Notice>, up: &mut bool) -> Result<(), String> {
    let remote = matches!(transport, Transport::Command { .. });
    let mut wire = Connection::open(transport, request, resume.clone()).await?;
    let mut announced = false;
    loop {
        tokio::select! {
            result = wire.next() => {
                let Some(frame) = result? else { return wire.why().await };
                if let WireFrame::Problem(error) = frame { *up = true; return Err(error); }
                if !*up && matches!(frame, WireFrame::State(..)) { *up = true; report(Frame::Link(String::new(), true)); }
                *resume = wire.resume.clone();
                let frame = match frame {
                    // Its messages made ready here, off the UI's thread.
                    WireFrame::View(view) => Frame::View(Box::new(Followed::from_wire(view)?), resume.clone()),
                    WireFrame::Live(event) => Frame::Live(event),
                    WireFrame::Ordered(event) => Frame::Ordered(event, resume.ordered),
                    WireFrame::Baseline(state, gap) => Frame::Baseline(state, resume.clone(), gap),
                    WireFrame::Skipped => Frame::Skipped,
                    WireFrame::State(running, working, _, state) => {
                        if remote && !announced {
                            scratch.send_replace(Notice::Empty("Older piccosta on this node does not announce its scratchpad".into()));
                            announced = true;
                        }
                        Frame::State(running, working, state)
                    }
                    WireFrame::Scratch(notice) => { announced = true; scratch.send_replace(notice); continue; }
                    WireFrame::Answer(answer) => Frame::Answer(answer),
                    WireFrame::Controls => Frame::Controls,
                    WireFrame::Failed(_) | WireFrame::Other => continue,
                    WireFrame::Problem(_) => unreachable!(),
                };
                report(frame);
            }
            Some(line) = typed.recv(), if *up => wire.send(&line).await?,
        }
    }
}

// A request asking for the page of messages before the slot's first, from entry `first`.
pub(super) fn older_request(first: &str) -> Value {
    json!({"do": "older", "before": first})
}
