// The session runtime: what runs a session, the same in every piccosta that runs one (the session
// host, print mode, rpc, ACP). It holds the session's agent and does what it's asked one thing at
// a time, except a message, a stop and a close, which it takes at once, mid-turn too. It listens on
// an owner-only local stream named for the session (ipc.rs), so every window reaches it the same
// way, with a JSON line:
// - {"do": "message", "text": ...}: steers the turn when one runs (its commands move to the
//   background, so the model reads it at the next step), else starts one;
// - {"do": "stop"}: end the runtime and its jobs, leaving the session open and unread work saved;
// - {"do": "hurry"}: a window's send-now, after its message went in: the turn's commands move to
//   the background so it reads the queue at once; with none to move, stop it for the next prompt;
// - {"do": "take-back"}: what's queued and not yet read, taken out and given back as texts;
// - {"do": "jobs"} and {"do": "jobs-stop"}: its background jobs, listed or killed;
// - {"do": "answer", "id", "choice"}: a window's answer to a question the turn asked
//   (a tool's approval, an agent's permission request); the first answer wins;
// - {"do": "close"}: stop, kill its jobs and end;
// - {"do": "command", "command": {"name": ..., "value": ...}}: a setting, as in the TUI;
//   the older {"do": "thinking", "level": ...} is still accepted;
// - {"do": "status"}: whether it's working and since when, what's queued, how many jobs run and
//   readers read it, and the session whose command started it and its job, when one did (a
//   subagent);
// - {"do": "tools"} and {"do": "tool", "name", "arguments"}: the session's tools an ACP agent lacks,
//   as an MCP tools/list result, and one of them run, beside the turn, answered with its result as
//   MCP's tools/call gives it (Outside; mcp.rs serves both to the agent);
// - {"do": "subscribe"}: a line when it's subscribed, one for each turn that ends, then one when it
//   ends itself; with "events": true instead, the live lane: the reply forming (its start, its
//   deltas, a tool starting and its output so far) as json mode prints those events, first what has
//   formed so far and the questions waiting, then each as it happens, with the turn's starts and
//   ends, retries, compactions, queue changes and errors: the live part of attaching (attach.rs),
//   whose reader has each message from the session's file once it's whole. A reader that falls
//   behind is let go.
// A session runs where its socket takes connections (or would, but for a full backlog: connect),
// and nowhere else. Asking it anything (connecting, writing, reading the answer) has one deadline,
// so nothing here waits on a runtime that's stopped or stuck for longer. A message for a session
// nobody runs goes into its file as a queued message, never sent to a model, which the next runtime
// takes ahead of anything else; the session host opens it for that (service.rs open).
//
// The session file's lock is held for a moment at each change of hands: a runtime claiming the
// session (binding its socket, reading the file, listening: one step), a sender delivering or
// queueing a message, and a runtime giving the session up (it stops listening and puts what's
// unread into the file). So a message either reaches a runtime, which keeps it until it's read or
// written into the file, or is in the file before the next runtime reads it, and nothing writes the
// file of a session a runtime holds but that runtime.

use crate::agent::{Agent, Event};
use crate::host::{Host, Team};
use crate::message::{AgentMessage, InputOrigin, StopReason, UserMessage};
use crate::model::Model;
use crate::session::Session;
use crate::tools::{Tool, ToolContext, ToolOutput, ToolShared};
use serde_json::{json, Value};
use sha2::Digest;
use std::collections::{BTreeMap, VecDeque};
use std::io::{BufRead, Read, Write};
use crate::ipc::{connect, Timed};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak, atomic::{AtomicBool, Ordering}};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::sync::{mpsc, oneshot};

// What a refused start says, after the session file's path.
pub const LIVE_ELSEWHERE: &str = "is open in another piccosta";
// How long a start or a sender waits out another's moment with the session file's lock. A lock
// held longer is a piccosta from before runtimes (0.11.3 and older), which held it as long as it
// ran the session.
const LOCK_WAIT: Duration = Duration::from_secs(2);
const LOCK_POLL: Duration = Duration::from_millis(20);
// Ordinary requests are answered at once. Stop and close also wait for the turn and its runtime
// to settle. Leave time for the provider's persistence fence before that answer is due.
pub(crate) const ASK_WAIT: Duration = Duration::from_secs(2);
pub const STOP_WAIT: Duration = Duration::from_secs(15);
// Give an ACP agent its normal cancellation window (five seconds), then drop the turn ourselves
// even if the provider is still blocked on a pipe. This doesn't abort the runtime's disk cleanup.
const CANCEL_GRACE: Duration = Duration::from_secs(6);
// How long status gets. Its listener answers it at once, off the session's thread, so one that
// hasn't within this is stopped or stuck. Kept short because the terminal UI asks every runtime
// in its sessions' folders on the thread its own sessions run on (a stopped assistant held each
// of its turns up by the whole ASK_WAIT, every scan, 2026-11-03).
const STATUS_WAIT: Duration = Duration::from_millis(250);
// The receiver's durable deliveries: <session file>.inbox, one JSON line each, with a text and
// delivery_id. Before runtimes (0.11.3 and older) these held bare texts, which are still read.
const INBOX_SUFFIX: &str = ".inbox";
// The most messages one session holds waiting for its next step (B2), in its runtime's queue, its
// inbox, or its file when nothing runs it: far more than a person types between turns, or than its
// lanes and jobs report in one; past it a sender is refused and told so, and nothing grows.
pub const MAX_QUEUED: usize = 64;
const QUEUE_FULL: &str = "its queue of messages waiting for a turn is full";
// How long a runtime waits for a request's line once a client connects.
const READ_WAIT: Duration = Duration::from_secs(1);
// A forwarded send can carry the same four images as the attachment. Leave space for message
// metadata and JSON's worst-case escaping of the text, which a legacy runtime request repeats.
const MAX_SOCKET_REQUEST: u64 = crate::attach::controls::MAX_INPUT + 12 * crate::attach::MAX_REQUEST;
// A permission question should not hold a turn all night after its window goes away. An
// unanswered question is declined; a later turn can ask again when someone is there.
const QUESTION_WAIT: Duration = Duration::from_secs(120);
// The events waiting for one reader of the reply forming: at the few dozen deltas a second a model
// streams, about half a minute of a reader not reading, a few hundred KiB. Past it the reader is
// let go, so it never slows the agent or grows this runtime's memory.
const PREVIEW_QUEUE: usize = 1024;
// What each session's idle compaction did last, or why it didn't, for /status: none of it goes into
// the conversation, and the debug log is off unless claudeBridge.debugPath is set.
static IDLE_NOTES: Mutex<BTreeMap<String, String>> = Mutex::new(BTreeMap::new());

// What a runtime is asked. Message, Stop and Close are taken at once; the rest wait their turn.
// Stop and Close answer on their sender, when there is one, once they've taken effect.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(tag = "name", content = "value", rename_all = "snake_case")]
pub enum Command {
    #[serde(skip)]
    Prompt(UserMessage),
    #[serde(skip)]
    Message(UserMessage),
    #[serde(skip)]
    StartCall(Instant, crate::voice::CallOptions, oneshot::Sender<Result<String, String>>),
    // The call's process telling the user something on screen: a voice turn that failed.
    #[serde(skip)]
    VoiceNote(String),
    // A durable check-in starts a turn even when a frontend normally starts each one itself.
    #[serde(skip)]
    Checkin,
    // Only the owning runtime admits a user timer. It must never enter the durable inbox first.
    #[serde(skip)]
    Timer(UserMessage, bool, Instant, oneshot::Sender<Result<TimerOutcome, String>>),
    #[serde(skip)]
    Stop(Option<oneshot::Sender<()>>),
    #[serde(skip)]
    Close(Option<oneshot::Sender<()>>),
    // Acknowledge only between runs, after the frontend has set Handle::draining.
    #[serde(skip)]
    Drain(oneshot::Sender<()>),
    // A weak ticket expires when the frontend shows it again or edits its draft.
    // Only the runtime knows whether it has settled.
    #[serde(skip)]
    ReleaseIfIdle(std::sync::Weak<()>),
    // The session host's schedule: drop what has waited in the queue past its deadline (agent.rs
    // expire_queue), at once, without a turn.
    #[serde(skip)]
    ExpireQueue,
    Model(String),
    Thinking(String),
    Name(String),
    Compact(Option<String>),
    AutoCompaction(bool),
    Fast(bool),
    AutoRetry(bool),
    // Work with other models from the next prompt on (none: alone again).
    Team(Team),
}

// Delivery or skip advances a timer; a deferred review stays due without spending its count.
#[derive(Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimerOutcome { Delivered, SkippedBusy, SkippedNotRunning, Deferred, SkippedUnchanged, SkippedRefused }

impl TimerOutcome {
    pub fn label(self) -> &'static str {
        match self { Self::Delivered => "delivered", Self::SkippedBusy => "skipped busy", Self::SkippedNotRunning => "skipped not running", Self::Deferred => "deferred", Self::SkippedUnchanged => "skipped unchanged", Self::SkippedRefused => "skipped restricted model" }
    }
}

// What the runtime reports after each piece of work: how it went (`notice`: work no frontend asked
// for, a message or a job's end), and the model and level the session has now. Only `frontend`
// completions consume a frontend's command slot; socket work can finish without owning one.
pub struct Done {
    pub result: Result<(), String>,
    pub notice: bool,
    pub frontend: bool,
    pub title: Option<String>,
    pub model: Model,
    pub thinking: String,
}

// What the socket reads of a runtime: since when it's working, and who hears its turn ends.
#[derive(Default)]
struct Watch {
    since: Option<i64>,
    session_model: Option<Value>,
    closing: bool,
    say: bool,
    review: Option<tokio_util::sync::CancellationToken>,
    receipts: std::collections::HashSet<String>,
    timer_answer: Option<(String, oneshot::Sender<Result<TimerOutcome, String>>)>,
    subscribers: Vec<mpsc::UnboundedSender<String>>,
    // The readers of the reply forming, and what a reader who attaches partway is given of it, every
    // part whole (Formed): an ACP agent's whole turn is one reply, saved to the file only when it
    // ends, so this is all such a reader has of it.
    previews: Vec<mpsc::Sender<String>>,
    forming: Vec<Formed>,
    // The agent's queue and its tools' jobs, for a window's take-back, send-now, /ps and /stop.
    handle: Option<crate::agent::Handle>,
    shared: Option<Arc<ToolShared>>,
    // Questions waiting for a window's answer: each one's id, its line on the live lane, and
    // where the answer goes.
    questions: Vec<(String, String, oneshot::Sender<String>)>,
    // What a call from outside the turn runs with, once the session's tools are ready.
    outside: Option<Outside>,
    // Enough state to redraw if a reader has fallen behind the ordered ring.
    phase: Option<String>,
    errors: (u64, String),
    ordered: Ordered,
}

// One item of the reply forming as a reader who attaches partway is given it, whole: what it shows
// (its key: the reply's start, a part's start, text or end, a tool's start or where it is now), its
// latest event, and for a part's text the whole text so far, which goes into that event's delta
// when a reader is given it (line), so a long reply isn't copied again at each delta.
struct Formed {
    key: String,
    event: Value,
    text: Option<String>,
}

impl Formed {
    fn line(&self) -> String {
        let Some(text) = &self.text else { return self.event.to_string() };
        let mut event = self.event.clone();
        event["assistantMessageEvent"]["delta"] = text.as_str().into();
        event.to_string()
    }
}

// The item an event of the reply forming updates, and for a delta the text it adds. Starts and ends
// are kept as they are; a part's deltas join into one; a tool's updates and its end replace the
// event before. agy sends an edit's whole arguments again with each update, so keeping every event
// grew with the updates; this grows with the turn's steps.
fn formed_key(event: &Event) -> Option<(String, Option<String>)> {
    match event {
        Event::MessageStart { .. } => Some(("start".into(), None)),
        Event::MessageUpdate { assistant_message_event: update, .. } => {
            let index = &update["contentIndex"];
            match update["type"].as_str().unwrap_or_default().rsplit_once('_') {
                Some((_, "delta")) => Some((format!("part {index} text"), Some(update["delta"].as_str().unwrap_or_default().to_string()))),
                Some((_, step)) => Some((format!("part {index} {step}"), None)),
                None => None,
            }
        }
        Event::ToolExecutionStart { tool_call_id, .. } => Some((format!("tool {tool_call_id} start"), None)),
        Event::ToolExecutionUpdate { tool_call_id, .. } | Event::ToolExecutionEnd { tool_call_id, .. } => Some((format!("tool {tool_call_id} now"), None)),
        _ => None,
    }
}

// Keep roughly a turn's tool and state transitions, each whole.
const ORDERED_EVENTS: usize = 256;
pub(crate) const ORDERED_BATCH: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct Cursor { pub epoch: uuid::Uuid, pub sequence: u64 }

struct Ordered {
    cursor: Cursor,
    history: VecDeque<Value>,
    file: Option<PathBuf>,
}

impl Default for Ordered {
    fn default() -> Self {
        Self { cursor: Cursor { epoch: uuid::Uuid::new_v4(), sequence: 0 }, history: VecDeque::new(), file: None }
    }
}

impl Watch {
    // Stamp the event with the journal bytes it follows before leaving the runtime.
    fn ordered(&mut self, event: Value) {
        let ordered = &mut self.ordered;
        ordered.cursor.sequence += 1;
        let at = ordered.file.as_ref().and_then(|file| file.metadata().ok()).map_or(0, |metadata| metadata.len());
        if ordered.history.len() == ORDERED_EVENTS { ordered.history.pop_front(); }
        ordered.history.push_back(json!({"cursor": ordered.cursor, "at": at, "event": event}));
    }

    // One bounded batch strictly after `after`. A baseline is not a replay: it explicitly
    // replaces the caller's presentation state when this runtime cannot honour its cursor.
    fn replay(&mut self, after: Option<Cursor>) -> Vec<Value> {
        let current = self.ordered.cursor;
        let available = self.ordered.history.len() as u64;
        if let Some(after) = after && after.epoch == current.epoch && (current.sequence - available..=current.sequence).contains(&after.sequence) {
            return self.ordered.history.iter().skip((after.sequence - (current.sequence - available)) as usize).take(ORDERED_BATCH).cloned().collect();
        }
        let questions: Vec<Value> = self.questions.iter().filter_map(|(_, line, _)| serde_json::from_str(line).ok()).collect();
        let at = self.ordered.file.as_ref().and_then(|file| file.metadata().ok()).map_or(0, |metadata| metadata.len());
        vec![json!({"cursor": current, "at": at, "baseline": {"questions": questions, "phase": self.phase, "workingMs": working_ms(self.since)}})]
    }
    fn model(&mut self, agent: &Agent) {
        let model = agent.model();
        let fast = crate::agent::service_tier(&agent.session, model).as_deref() == Some(crate::provider::FAST_TIER);
        self.session_model = Some(json!({"model": format!("{}/{}", model.provider, model.id), "effort": agent.thinking_level(), "contextWindow": model.context_window, "fast": fast, "autoCompaction": agent.auto_compaction()}));
        // Publish effective tool capabilities and MCP snapshot only after readiness (`outside`
        // exists), never during pre-plugin startup when the tool list is still provisional.
        if let Some(outside) = &mut self.outside {
            self.say = agent.tools().iter().any(|tool| tool.name() == crate::tools::say::NAME);
            let (asks, yolo) = (outside.asks, outside.yolo);
            *outside = Outside::new(agent, asks, yolo);
        }
    }

    // Answer the one timer prompt being appended, if this is its occurrence. Nothing else owns
    // that admission answer; ordinary message ordering and persistence remain the agent's job.
    fn timer_done(&mut self, id: &str, result: Result<TimerOutcome, String>) {
        if let Some((_, answer)) = self.timer_answer.take_if(|(wanted, _)| wanted == id) { let _ = answer.send(result); }
    }

    fn tell(&mut self, line: &str) {
        self.subscribers.retain(|subscriber| subscriber.send(line.to_string()).is_ok());
    }

    // Keep the diagnostic in order with the state transitions the window has seen.
    fn fail(&mut self, text: &str) {
        self.errors = (self.errors.0 + 1, text.to_string());
        self.ordered(json!({"type": "error", "message": text}));
    }

    // Keep an item of the reply forming for readers who come later, whole: in its place when it's
    // there already, a delta added to its part's text, else after the rest.
    fn keep(&mut self, key: String, event: Value, delta: Option<String>) {
        match (self.forming.iter_mut().find(|item| item.key == key), delta) {
            (Some(Formed { text: Some(text), .. }), Some(delta)) => text.push_str(&delta),
            (Some(item), _) => item.event = event,
            (None, delta) => self.forming.push(Formed { key, event, text: delta }),
        }
    }

    // An event of the reply forming: kept for readers who come later (keep), and sent to those
    // reading now, never waiting for one (a full queue lets that reader go). At the end, clear what
    // was forming; the saved reply shares the preview's timestamp and replaces it in the window.
    fn show(&mut self, event: &Event) {
        let starts = matches!(event, Event::MessageStart { message: AgentMessage::Assistant(_) });
        if let Event::MessageEnd { message: AgentMessage::Assistant(reply) } = event {
            self.forming = Vec::new();
            let line = json!({"type": "message_end", "timestamp": reply.timestamp}).to_string();
            self.previews.retain(|reader| reader.try_send(line.clone()).is_ok());
            return;
        }
        if starts { self.forming = Vec::new(); }
        // ACP wrote its result before saying the tool ended. The journal brings it whole, so
        // don't send the same payload again on either event lane.
        if let Event::ToolExecutionEnd { result, .. } = event && result.pointer("/details/acp").is_some() { return; }
        match event {
            Event::CompactionStart { reason } => self.phase = Some(format!("compacting ({})", reason.label())),
            Event::AutoRetryStart { attempt, max_attempts, delay_ms, error_message } => self.phase = Some(format!("retry {attempt}/{max_attempts} in {}s: {error_message}", delay_ms / 1000)),
            Event::CompactionEnd { error_message: Some(error), .. } => { self.phase = None; self.errors = (self.errors.0 + 1, error.clone()); }
            Event::CompactionEnd { .. } | Event::AutoRetryEnd { .. } | Event::AgentSettled { .. } => self.phase = None,
            _ => {}
        }
        let state = matches!(event, Event::AgentStart | Event::AgentSettled { .. } | Event::AutoRetryStart { .. } | Event::AutoRetryEnd { .. } | Event::CompactionStart { .. } | Event::CompactionEnd { .. } | Event::QueueUpdate { .. } | Event::ToolExecutionEnd { .. })
            || matches!(event, Event::EntryAppended { entry: crate::session::SessionEntry::Custom { .. } });
        if state {
            if let Ok(line) = serde_json::to_value(event) {
                // A finished tool stays with the reply forming too, so a reader who comes later
                // sees it done; those reading now have it from the ordered events.
                if let Event::ToolExecutionEnd { .. } = event && let Some((key, _)) = formed_key(event) { self.keep(key, line.clone(), None); }
                self.ordered(line);
            }
            return;
        }
        let forming = starts || matches!(event, Event::MessageUpdate { .. } | Event::ToolExecutionStart { .. } | Event::ToolExecutionUpdate { .. });
        if !forming { return; }
        let Ok(value) = serde_json::to_value(event) else { return };
        let line = value.to_string();
        if let Some((key, delta)) = formed_key(event) { self.keep(key, value, delta); }
        self.previews.retain(|reader| reader.try_send(line.clone()).is_ok());
    }
}

// What a call from outside the session's turn runs with: an ACP agent's MCP server (mcp.rs) calls
// while the agent's own turn streams, so it can't wait for the turn, nor borrow the session the turn
// holds. The session's tools the agent lacks, a context that borrows no session (whose cancel the
// runtime's end fires), and whether a tool's own question goes to the windows, as the turn's gate
// does (spawn), or the call is refused.
#[derive(Clone)]
struct Outside {
    tools: Vec<Arc<dyn Tool>>,
    context: ToolContext<'static>,
    asks: bool,
    yolo: bool,
}

impl Outside {
    // The agent's tools served to an ACP agent: all but the built-in ones it has its own of (read,
    // bash, edit, write, context, web tools), so checkin, say, subagent, sessions, ledger, plugins,
    // plus piccosta's persistent `python` batching tool when enabled by `python.mode`.
    fn new(agent: &Agent, asks: bool, yolo: bool) -> Self {
        let context = ToolContext { cancel: tokio_util::sync::CancellationToken::new(), ..agent.tool_context(None) };
        let settings = crate::config::Settings::load(&crate::config::agent_dir(), Some(&context.cwd));
        let tools = crate::tools::for_mcp(agent.tools(), &settings, agent.model(), agent.tool_shared());
        Outside { tools, context, asks, yolo }
    }

    // Run the tool `request` names on its arguments, checked as the turn checks a call: a tool it
    // doesn't have and bad arguments fail, and a tool's own question needs the person's yes unless
    // `--yolo` / `settings.yolo` is active.
    async fn call(&self, request: &Value, cancel: tokio_util::sync::CancellationToken, watch: &Arc<Mutex<Watch>>) -> Result<ToolOutput, String> {
        let name = request["name"].as_str().unwrap_or_default();
        let tool = self.tools.iter().find(|tool| tool.name() == name).ok_or_else(|| format!("Tool {name} not found"))?;
        let arguments = tool.prepare_arguments(request["arguments"].as_object().cloned().unwrap_or_default());
        let validated = crate::tools::validate::validate(name, &tool.definition().parameters, &arguments)?;
        let question = (!self.yolo).then(|| {
            tool.approval(&validated).or_else(|| {
                (name == crate::tools::python::NAME && self.asks).then(|| "Run Python code in this session?".to_string())
            })
        }).flatten();
        if let Some(question) = question {
            if !self.asks { return Err(format!("{question} No user approval is available here; the call was refused.")); }
            if ask_windows(watch, format!("{name}: {question}"), vec!["No".into(), "Yes".into()]).await.as_deref() != Some("Yes") { return Err(format!("The user declined this {name} call or did not answer in time.")); }
        }
        tool.execute(validated, &ToolContext { cancel, ..self.context.clone() }).await
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub fn idle_note(session_id: &str) -> Option<String> {
    lock(&IDLE_NOTES).get(session_id).cloned()
}

// --- The socket ---

// The socket: the session file's name with SOCKET_SUFFIX after it.
pub const SOCKET_SUFFIX: &str = ".sock";
// Unlike the inbox lock, this lease lives through a runtime and each of its submitted saves.
// A cancelled LocalSet may drop the runtime, but the last save still owns this kernel lock.
pub const OWNERSHIP_SUFFIX: &str = ".owner";

pub struct Ownership {
    _file: std::fs::File,
    accepting: AtomicBool,
}

impl Ownership {
    pub fn retain(lease: &Weak<Self>) -> std::io::Result<Arc<Self>> {
        lease.upgrade().filter(|lease| lease.accepting.load(Ordering::Acquire))
            .ok_or_else(|| std::io::Error::other("the session ownership was released"))
    }
}

// Input: a saved session's path. Output: an exclusive lease, or a busy/error result. Claims take
// it under the inbox lock; deletion takes it first, then rechecks the file under that lock.
pub(crate) fn ownership(file: &Path) -> Result<Arc<Ownership>, std::fs::TryLockError> {
    let path = PathBuf::from(format!("{}{OWNERSHIP_SUFFIX}", file.display()));
    let lease = crate::platform::private_file(std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false))
        .open(path).map_err(std::fs::TryLockError::Error)?;
    lease.try_lock()?;
    Ok(Arc::new(Ownership { _file: lease, accepting: AtomicBool::new(true) }))
}

// Called on the disk worker. Keep deletion exclusive through the last rename: a claim waiting on
// the old session inode must see that its path vanished before it can create a new lease file.
pub(crate) fn deletion_guard(file: &Path) -> Result<(Arc<Ownership>, Option<std::fs::File>, std::fs::File), String> {
    let deadline = Instant::now() + crate::provider::claude::persistence_timeout();
    let ownership = loop {
        if !file.exists() { return Err(format!("{} was deleted", file.display())); }
        match ownership(file) {
            Ok(ownership) => break ownership,
            Err(std::fs::TryLockError::WouldBlock) if Instant::now() < deadline => std::thread::sleep(LOCK_POLL),
            Err(error) => return Err(format!("{} cannot be deleted while a runtime or save holds it: {error}", file.display())),
        }
    };
    let held = hold(file)?;
    if !file.exists() { return Err(format!("{} was deleted", file.display())); }
    let journal = crate::provider::claude::deletion_lock(file).map_err(|error| error.to_string())?;
    Ok((ownership, held, journal))
}

pub fn socket_path(file: &Path) -> PathBuf {
    PathBuf::from(format!("{}{SOCKET_SUFFIX}", file.display()))
}

// The session file's lock, for a moment. None when the file isn't there yet: a session not on disk
// has a new name nobody else has.
fn hold(file: &Path) -> Result<Option<std::fs::File>, String> {
    let Ok(handle) = std::fs::File::open(file) else { return Ok(None) };
    let deadline = Instant::now() + LOCK_WAIT;
    loop {
        match crate::platform::try_session_lock(&handle) {
            Ok(()) => return Ok(Some(handle)),
            Err(std::fs::TryLockError::WouldBlock) if Instant::now() < deadline => std::thread::sleep(LOCK_POLL),
            Err(std::fs::TryLockError::WouldBlock) => return Err(format!("{} {LIVE_ELSEWHERE} (an older one, which needs a restart to let go of it)", file.display())),
            Err(std::fs::TryLockError::Error(error)) => return Err(format!("{}: {error}", file.display())),
        }
    }
}

// The way into a claimed session's runtime: what the socket takes goes through it, until it's shut
// (None) when the runtime gives the session up, or the claim goes unrun.
type Gate = Arc<Mutex<Option<mpsc::UnboundedSender<Command>>>>;

// The session, claimed by this process: its socket, listening, and what it has taken, which the
// runtime reads (`taken`). This process runs the session while this lives.
pub struct Claim {
    file: PathBuf,
    listening: Option<tokio::task::JoinHandle<()>>,
    gate: Gate,
    taken: mpsc::UnboundedReceiver<Command>,
    watch: Arc<Mutex<Watch>>,
    ownership: Arc<Ownership>,
}

impl Claim {
    pub fn ownership(&self) -> Weak<Ownership> { Arc::downgrade(&self.ownership) }
}

// A claim no runtime gave up (its open failed after claiming, say): the messages it took go into
// the file for the next runtime, under the file's lock, then the socket goes.
impl Drop for Claim {
    fn drop(&mut self) {
        if let Some(outside) = lock(&self.watch).outside.take() { outside.context.cancel.cancel(); }
        self.ownership.accepting.store(false, Ordering::Release);
        if lock(&self.gate).is_some() {
            let _held = hold(&self.file);
            lock(&self.gate).take();
            let mut session = Session::open(&self.file, self.file.parent().unwrap_or(Path::new("/"))).ok();
            while let Ok(command) = self.taken.try_recv() {
                if let (Command::Message(message), Some(session)) = (command, session.as_mut())
                    && !message.is_empty()
                {
                    let _ = session.queue_message(AgentMessage::User(message));
                }
            }
        }
        if let Some(listening) = self.listening.take() {
            listening.abort();
        }
        lock(&HERE).remove(&self.file);
        crate::ipc::remove(&self.file);
    }
}

// The runtimes of this process (the session host's, for one), by their session's file, as its own
// readers (attach.rs, scans) and askers (ask) reach them in memory rather than through the
// runtime's socket: what it shows, the gate its commands go through, and the tokio runtime its
// requests are answered on.
struct Here { watch: Weak<Mutex<Watch>>, gate: Gate, tasks: tokio::runtime::Handle }
static HERE: std::sync::LazyLock<Mutex<std::collections::HashMap<PathBuf, Here>>> = std::sync::LazyLock::new(Default::default);
fn here(file: &Path) -> Option<Arc<Mutex<Watch>>> { lock(&HERE).get(file)?.watch.upgrade() }

// Pull ordered events from memory. The runtime socket offers the same pull to another process.
pub(crate) fn replay(file: &Path, after: Option<Cursor>) -> Option<Vec<Value>> {
    let watch = here(file)?;
    Some(lock(&watch).replay(after))
}

// The live lane of the session in `file` when this process runs it: what has formed so far,
// then each preview as it comes, until the runtime ends. None when it runs elsewhere.
pub(crate) fn live(file: &Path) -> Option<(Vec<String>, mpsc::Receiver<String>)> {
    let watch = here(file)?;
    Some(subscribed(&mut lock(&watch)))
}

// A new reader of the live lane, taken with what's formed so no event is missed or sent twice.
fn subscribed(watched: &mut Watch) -> (Vec<String>, mpsc::Receiver<String>) {
    let (reader, lines) = mpsc::channel(PREVIEW_QUEUE);
    let formed = watched.forming.iter().map(Formed::line).collect();
    watched.previews.push(reader);
    (formed, lines)
}

// How long a run that started at `since` (epoch ms, this machine's clock) has been going: what a
// window on another machine, whose clock may be off from this one's, can count from.
pub(crate) fn working_ms(since: Option<i64>) -> Option<i64> { since.map(|since| crate::clock::now_ms().saturating_sub(since).max(0)) }

// What a runtime's status says (status): whether it works and since when, its model, queue, jobs,
// readers, open questions, phase and errors, and whose subagent it is.
fn status_of(watch: &mut Watch) -> Value {
    watch.previews.retain(|reader| !reader.is_closed());
    // The runtime's own process says whose subagent it is; the session host's environment names
    // none (service.rs), so its sessions are nobody's.
    let (parent, job) = (std::env::var(crate::tools::subagent::SESSION_ENV).ok(), std::env::var(crate::tools::subagent::CHILD_ENV).ok());
    let queued: Vec<String> = watch.handle.as_ref().map(|handle| { let (steer, follow_up) = handle.queued(); steer.into_iter().chain(follow_up).collect() }).unwrap_or_default();
    let jobs = watch.shared.as_ref().map_or(0, |shared| shared.jobs.running_count());
    let questions: Vec<Value> = watch.questions.iter().filter(|(.., answer)| !answer.is_closed()).filter_map(|(_, line, _)| serde_json::from_str(line).ok()).collect();
    json!({"working": watch.since.is_some(), "since": watch.since, "workingMs": working_ms(watch.since), "parent": parent, "job": job, "say": watch.say && !watch.closing, "sessionModel": watch.session_model,
        "queued": queued, "jobs": jobs, "readers": watch.previews.len(), "questions": questions, "phase": watch.phase, "errors": {"count": watch.errors.0, "last": watch.errors.1}})
}

// Claim a session for this process to run, in one step under its file's lock: bind its socket (one
// left by a piccosta that died takes no connections and is taken over), read the file again so the
// session holds whatever was queued meanwhile, take in an old inbox, and start listening. Output:
// the claim, None for a session kept in memory, or an error when another piccosta runs it, or its
// old inbox couldn't be kept.
pub fn claim(session: &mut Session, automatic_in: Option<&Path>) -> Result<Option<Claim>, String> {
    let Some(file) = session.file().map(Path::to_path_buf) else { return Ok(None) };
    let _held = hold(&file)?;
    if automatic_in.is_some_and(|agent_dir| crate::session::is_closed(agent_dir, &file)) { return Err("session closed before wake".into()); }
    if (_held.is_some() || session.has_conversation()) && !file.exists() { return Err(format!("{} was deleted", file.display())); }
    let failed = |error: std::io::Error| format!("{}: {error}", socket_path(&file).display());
    std::fs::create_dir_all(file.parent().unwrap_or(Path::new("/"))).map_err(failed)?;
    let ownership = ownership(&file).map_err(|error| match error {
        std::fs::TryLockError::WouldBlock => format!("{} {LIVE_ELSEWHERE} (a runtime or save still holds ownership)", file.display()),
        std::fs::TryLockError::Error(error) => failed(error),
    })?;
    let listener = crate::ipc::bind(&file).map_err(|error| if error.kind() == std::io::ErrorKind::AddrInUse { format!("{} {LIVE_ELSEWHERE}", file.display()) } else { failed(error) })?;
    if file.exists() {
        let cwd = PathBuf::from(&session.header().cwd);
        *session = Session::open(&file, &cwd).map_err(|error| error.to_string())?;
    }
    take_inbox(session).map_err(|error| format!("{}: {error}", file.display()))?;
    let (taken_by, taken) = mpsc::unbounded_channel();
    let (gate, watch): (Gate, Arc<Mutex<Watch>>) = (Arc::new(Mutex::new(Some(taken_by))), Arc::default());
    lock(&watch).ordered.file = Some(file.clone());
    let listening = Some(listen(listener, gate.clone(), watch.clone(), file.clone()));
    lock(&HERE).insert(file.clone(), Here { watch: Arc::downgrade(&watch), gate: gate.clone(), tasks: tokio::runtime::Handle::current() });
    Ok(Some(Claim { file, listening, gate, taken, watch, ownership }))
}

// Take requests on the socket through the gate, one connection at a time, until the task is
// aborted. That can come mid-request, since it comes under the file's lock (the runtime giving the
// session up, or an unrun claim going), and a message is only ever sent under it, so the one cut
// short is never a message. A request is a whole line: one its sender didn't finish writing is
// never acted on, so a sender whose write failed knows it wasn't (ask). An answer that comes once
// its request has taken effect (a stop, a close) is written by a task of its own, a subscriber's
// lines by another.
fn listen(listener: crate::ipc::Listener, gate: Gate, watch: Arc<Mutex<Watch>>, file: PathBuf) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        loop {
            let Ok(stream) = crate::ipc::accept(&listener).await else { return };
            let peer = crate::ipc::client_peer(&stream);
            let (read, mut write) = tokio::io::split(stream);
            let mut line = String::new();
            let mut input = tokio::io::BufReader::new(read).take(MAX_SOCKET_REQUEST);
            if !matches!(tokio::time::timeout(READ_WAIT, input.read_line(&mut line)).await, Ok(Ok(1..))) || !line.ends_with('\n') {
                continue;
            }
            let request: Value = serde_json::from_str(&line).unwrap_or_default();
            if request["do"] == "subscribe" {
                subscribe_on(request["events"] == true, &watch, write);
                continue;
            }
            if request["do"] == "tool" {
                call_on(request, &watch, input, write);
                continue;
            }
            let tools = request["do"] == "tools";
            match answer_request(request, peer, &gate, &watch, &file).await {
                Reply::Now(reply) if tools => { tokio::spawn(async move { let _ = crate::mcp::write_frame(&mut write, &reply).await; }); }
                Reply::Now(reply) => { let _ = write.write_all(format!("{reply}\n").as_bytes()).await; }
                Reply::Later(reply) => { tokio::spawn(async move { let reply = reply.await; let _ = write.write_all(format!("{reply}\n").as_bytes()).await; }); }
            }
        }
    })
}

// A subscriber on the socket: the reply forming and what the turn is doing (`events`, an older
// reader's live lane; this process's own readers take it from memory, live), else each turn's
// end, after a line saying it's subscribed, for as long as it reads them.
fn subscribe_on(events: bool, watch: &Arc<Mutex<Watch>>, mut write: impl AsyncWrite + Unpin + Send + 'static) {
    if events {
        let (formed, mut lines) = subscribed(&mut lock(watch));
        tokio::spawn(async move {
            for line in std::iter::once(json!({"ok": true}).to_string()).chain(formed) {
                if write.write_all(format!("{line}\n").as_bytes()).await.is_err() { return; }
            }
            while let Some(line) = lines.recv().await {
                if write.write_all(format!("{line}\n").as_bytes()).await.is_err() { return; }
            }
        });
        return;
    }
    let (subscriber, mut lines) = mpsc::unbounded_channel();
    lock(watch).subscribers.push(subscriber);
    tokio::spawn(async move {
        let mut next = Some(json!({"ok": true}).to_string());
        while let Some(line) = next {
            if write.write_all(format!("{line}\n").as_bytes()).await.is_err() { break; }
            next = lines.recv().await;
        }
    });
}

// A call of one of the session's tools from outside its turn (Outside), in a task of its own beside
// whatever the runtime does. The caller hanging up (anything more on its side of the connection,
// which only ever ends) or the runtime ending cancels it. The answer is the tool's result as MCP's
// tools/call gives it, a failure included.
fn call_on(request: Value, watch: &Arc<Mutex<Watch>>, mut input: impl tokio::io::AsyncRead + Unpin + Send + 'static, mut write: impl AsyncWrite + Unpin + Send + 'static) {
    let (outside, asking) = (lock(watch).outside.clone(), watch.clone());
    tokio::spawn(async move {
        let reply = match outside {
            None => json!({"error": "The session's tools aren't ready."}),
            Some(outside) => {
                let (cancel, mut hung_up) = (outside.context.cancel.child_token(), [0; 1]);
                let output = tokio::select! {
                    biased;
                    () = cancel.cancelled() => Err("The session ended before its tool answered.".into()),
                    _ = input.read(&mut hung_up) => return cancel.cancel(),
                    output = outside.call(&request, cancel.clone(), &asking) => output,
                };
                match output {
                    Ok(output) => crate::mcp::result(&output.content, output.is_error),
                    Err(error) => crate::mcp::result(&[crate::message::Content::text(error)], true),
                }
            }
        };
        let _ = crate::mcp::write_frame(&mut write, &reply).await;
    });
}

// What a request to a runtime comes to: its answer now, or one that comes once the request has
// taken effect (a stop or close done, a call started, a timer admitted).
enum Reply { Now(Value), Later(std::pin::Pin<Box<dyn std::future::Future<Output = Value> + Send>>) }

// Answer one request to the runtime of the session in `file` from `peer` (the process asking): the
// same whether it came on the runtime's socket (listen) or from a caller in this process (ask,
// with this process as the peer). Commands go through `gate` to the runtime; `watch` is what it
// shows.
async fn answer_request(request: Value, peer: Option<i32>, gate: &Gate, watch: &Arc<Mutex<Watch>>, file: &Path) -> Reply {
    let send = |command| lock(gate).as_ref().is_some_and(|taken| taken.send(command).is_ok());
    Reply::Now(match request["do"].as_str().unwrap_or_default() {
        "status" => status_of(&mut lock(watch)),
        "ordered" => json!({"ordered": lock(watch).replay(serde_json::from_value(request["after"].clone()).ok())}),
        "take-back" => {
            let taken: Vec<String> = lock(watch).handle.as_ref().map(|handle| { let (steer, follow_up) = handle.clear(); steer.into_iter().chain(follow_up).map(|message| message.content.text()).collect() }).unwrap_or_default();
            json!({"ok": true, "taken": taken})
        }
        "jobs" => json!({"ok": true, "jobs": lock(watch).shared.as_ref().map(|shared| shared.jobs.describe()).unwrap_or_default()}),
        "tools" => match &lock(watch).outside {
            Some(outside) => json!({"tools": crate::mcp::manifest(&outside.tools.iter().map(|tool| tool.definition()).collect::<Vec<_>>())}),
            None => json!({"error": "The session's tools aren't ready."}),
        },
        "jobs-stop" => {
            let shared = lock(watch).shared.clone();
            let count = shared.as_ref().map_or(0, |shared| shared.jobs.running_count());
            if let Some(shared) = shared { shared.jobs.kill_all(crate::tools::jobs::STOPPED_BY_USER, false); }
            json!({"ok": true, "stopped": count})
        }
        "answer" => {
            let mut watched = lock(watch);
            let at = watched.questions.iter().position(|(id, ..)| request["id"].as_str() == Some(id));
            let answered = at.is_some_and(|at| {
                let (id, _, answer) = watched.questions.remove(at);
                // Number the settlement at the same time as removing the question, so a baseline
                // read at that cursor cannot see one change without the other.
                watched.ordered(json!({"type": "question_end", "id": id}));
                answer.send(request["choice"].as_str().unwrap_or_default().to_string()).is_ok()
            });
            json!({"ok": answered})
        }
        // Send-now: the commands the turn runs move to the background so it reads its
        // queue at once; when none can (the model is writing), it stops and the queue is
        // its next prompt.
        "hurry" => {
            let (shared, api) = { let watched = lock(watch); (watched.shared.clone(), watched.handle.as_ref().and_then(crate::agent::Handle::running_api)) };
            // An external agent (ACP) runs its own commands, which can't move to the background, and
            // stopping its turn ends them and its subagents: its turn goes on, and the message
            // waits for it to end.
            let external = api.as_deref().is_some_and(crate::provider::is_external_agent);
            if !external && !shared.is_some_and(|shared| shared.jobs.detach_all()) { requeue_stop(watch, &send); }
            json!({"ok": true})
        }
        "message" | "tell" if lock(watch).handle.as_ref().is_some_and(|handle| { let (steer, follow_up) = handle.queued(); steer.len() + follow_up.len() >= MAX_QUEUED }) => json!({"ok": false, "error": QUEUE_FULL}),
        "message" | "tell" => match tokio::task::spawn_blocking(move || socket_message(&request, peer)).await {
            Ok(message) => json!({"ok": send(Command::Message(message))}),
            Err(error) => json!({"ok": false, "error": error.to_string()}),
        },
        crate::voice::CALL_REQUEST => {
            if lock(watch).since.is_some() {
                return Reply::Now(json!({"error": "session busy; call not started"}));
            }
            let (answer, answered) = oneshot::channel();
            // A busy runtime may take the command later. Don't start a call after the
            // caller has stopped waiting for one, or replace a newer call from that queue.
            let remaining = request["expiresAt"].as_i64().map(|at| Duration::from_millis(at.saturating_sub(crate::clock::now_ms()).max(0) as u64)).unwrap_or(ASK_WAIT).min(ASK_WAIT);
            let options = crate::voice::CallOptions { hands_free: request["handsFree"] == true, no_filler: request["noFiller"] == true, fast: request["fast"] == true };
            let sent = send(Command::StartCall(Instant::now() + remaining, options, answer));
            return Reply::Later(Box::pin(async move {
                let result = if sent { answered.await.unwrap_or_else(|_| Err("session closed before the call started".into())) } else { Err("session is closing".into()) };
                match result { Ok(call) => json!({"ok": true, "call": call}), Err(error) => json!({"error": error}) }
            }));
        }
        "checkin" => json!({"ok": send(Command::Checkin)}),
        "voice-note" => json!({"ok": send(Command::VoiceNote(request["text"].as_str().unwrap_or_default().into()))}),
        "stop-review" => {
            let review = lock(watch).review.clone().filter(|cancel| !cancel.is_cancelled());
            if let Some(cancel) = &review { cancel.cancel(); }
            json!({"ok": review.is_some()})
        },
        "command" | "thinking" => {
            let command = if request["do"] == "thinking" { json!({"name": "thinking", "value": request["level"]}) } else { request["command"].clone() };
            match serde_json::from_value::<Command>(command) {
                Ok(Command::Thinking(level)) if !crate::provider::THINKING_LEVELS.contains(&level.as_str()) => json!({"ok": false, "error": "no such level"}),
                Ok(command) => json!({"ok": send(command)}),
                Err(error) => json!({"ok": false, "error": error.to_string()}),
            }
        },
        "timer" if lock(watch).receipts.contains(request["id"].as_str().unwrap_or_default()) => json!({"outcome": TimerOutcome::Delivered}),
        "timer" => {
            let (answer, answered) = oneshot::channel();
            // Authentication may wait on disk. It must not extend the dispatcher's
            // admission window and replay a timer after cancellation won the store lock.
            let remaining = request["expiresAt"].as_i64().map(|at| Duration::from_millis(at.saturating_sub(crate::clock::now_ms()).max(0) as u64)).unwrap_or(ASK_WAIT).min(ASK_WAIT);
            let expires = Instant::now() + remaining;
            let (target, id) = (file.to_path_buf(), request["id"].as_str().unwrap_or_default().to_string());
            let admitted = tokio::task::spawn_blocking(move || crate::tools::checkin::timer_input(&crate::config::agent_dir(), &target, &id, peer)).await;
            let (message, review) = match admitted {
                Ok(Ok(input)) => input,
                Ok(Err(error)) => return Reply::Now(json!({"error": error})),
                Err(error) => return Reply::Now(json!({"error": error.to_string()})),
            };
            let sent = Instant::now() < expires && send(Command::Timer(message, review, expires, answer));
            return Reply::Later(Box::pin(async move {
                let result = if sent { tokio::time::timeout_at(tokio::time::Instant::from_std(expires), answered).await.ok().and_then(Result::ok) } else { None };
                match result {
                    Some(Ok(outcome)) => json!({"outcome": outcome}),
                    Some(Err(error)) => json!({"error": error}),
                    None => json!({"error": "timer admission was not confirmed"}),
                }
            }));
        }
        "stop" | "close" => {
            // An explicit stop ends the runtime and its jobs but doesn't mark the session closed.
            // Keeping the old runtime would let already queued work start right after the stop.
            let (answer, answered) = oneshot::channel();
            let sent = send(Command::Close(Some(answer)));
            return Reply::Later(Box::pin(async move { json!({"ok": sent && answered.await.is_ok()}) }));
        }
        _ => json!({"ok": false, "error": "no such request"}),
    })
}

// Send-now can deliberately start another turn. Put the unread queue back as prompts after the
// interruption, in order. An explicit stop never does this.
fn requeue_stop(watch: &Arc<Mutex<Watch>>, send: &impl Fn(Command) -> bool) {
    let (steer, follow_up) = lock(watch).handle.as_ref().map(crate::agent::Handle::clear).unwrap_or_default();
    send(Command::Stop(None));
    let mut had_empty_wake = false;
    let mut sent_prompt = false;
    for message in steer.into_iter().chain(follow_up) {
        if message.is_empty() {
            had_empty_wake = true;
        } else {
            sent_prompt = true;
            send(Command::Prompt(message));
        }
    }
    // Preserve the `.inbox` drain signal when "Send now" interrupted a turn whose only queued
    // steer was a keyboard wake nudge (`send_keyboard`), without journaling a blank user message.
    if had_empty_wake && !sent_prompt {
        send(Command::Prompt(UserMessage::new("", Vec::new(), InputOrigin::Unknown)));
    }
}

// A question for whichever windows show the session (attach.rs carries it on the live lane): the
// first answer wins, and every window is told when it's settled, answered or not (the call it
// gates was stopped). Output: the answer, or Err when the question went unanswered.
async fn ask_windows(watch: &Arc<Mutex<Watch>>, title: String, items: Vec<String>) -> Option<String> {
    // Settles the question for every window however the wait ends, a dropped call included.
    struct Settled(Arc<Mutex<Watch>>, String);
    impl Drop for Settled {
        fn drop(&mut self) {
            let mut watched = lock(&self.0);
            if let Some(at) = watched.questions.iter().position(|(id, ..)| *id == self.1) {
                watched.questions.remove(at);
                watched.ordered(json!({"type": "question_end", "id": self.1}));
            }
        }
    }
    let (answer, answered) = oneshot::channel();
    let id = uuid::Uuid::new_v4().to_string();
    let line = json!({"type": "question", "id": id, "title": title, "items": items});
    {
        let mut watched = lock(watch);
        // A question past this many open is refused instead of waiting for an unseen answer.
        const OPEN_QUESTIONS: usize = 16;
        if watched.questions.len() >= OPEN_QUESTIONS { return None; }
        watched.questions.push((id.clone(), line.to_string(), answer));
        watched.ordered(line);
    }
    let _settled = Settled(watch.clone(), id);
    tokio::time::timeout(QUESTION_WAIT, answered).await.ok()?.ok()
}

// A claimed sender is an agent only when the socket peer also owns that session's runtime.
// Shell children cannot borrow the parent's identity, and a sender never gets to claim Human.
fn sending_session(file: &Path, peer: Option<i32>) -> Option<String> {
    let peer = peer?;
    // A session this process runs, asked by this process: its owner is the peer.
    if peer == std::process::id() as i32 && here(file).is_some() { return crate::session::index::header(file).ok().map(|header| header.id); }
    let stream = connect(file).ok()?;
    (crate::ipc::peer(&stream) == Some(peer)).then(|| crate::session::index::header(file).ok().map(|header| header.id)).flatten()
}

fn socket_message(request: &Value, peer: Option<i32>) -> UserMessage {
    let origin = if request["do"] == "tell" { InputOrigin::cli("tell") }
        else if let Some(session) = request["sender"].as_str().and_then(|file| sending_session(Path::new(file), peer)) { InputOrigin::AgentMessage { session } }
        else { InputOrigin::frontend("runtime socket") };
    // Decode the body alone. Even malformed origin/timestamp/timer fields are not authority.
    let content = request.get("message").and_then(|message| message.get("content")).and_then(|content| serde_json::from_value(content.clone()).ok())
        .unwrap_or_else(|| crate::message::TextOrBlocks::Text(request["text"].as_str().unwrap_or_default().into()));
    UserMessage { content, timestamp: crate::clock::now_ms(), timer: None, origin, voice: None, steer_id: None, harness_notice: false, rewritable_notice_envelope: false }
}

// --- Asking a runtime from outside ---

// A process known for sure: its pid, its start time and the boot it started in. A pid passes on
// once its process is gone, and a start time counts from boot, so only all three name one process:
// a run launch started, as it started, or the runtime on a socket, as it was connected to.
#[derive(Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Run {
    pub pid: i32,
    start: u64,
    boot: String,
}

impl Run {
    // The live process `pid` names now; None once it's gone.
    pub(crate) fn of(pid: i32) -> Option<Run> {
        Some(Run { pid, start: crate::proc::start(pid)?, boot: crate::proc::boot_id() })
    }

    pub(crate) fn alive(&self) -> bool { Self::of(self.pid).as_ref() == Some(self) }
}

// What came of asking a runtime (ask).
pub enum Asked {
    // Nothing listens on the session's socket: nobody runs it.
    Nobody,
    // The request never reached it whole: its socket isn't taking connections (stopped or stuck,
    // with its backlog full), or the write didn't finish in time. It can't have acted on it.
    Unread,
    // Its answer; Null when the connection ended without one, or with a garbled one: it ended or
    // died, maybe after acting on the request.
    Answered(Value),
    // It has the request whole and didn't answer in time (it's stopped, or stuck); who it is, by
    // its socket's peer credentials, when they could be read.
    Silent(Option<Run>),
}

// Ask the runtime of the session in `file`, all of it (connecting, writing, reading the answer)
// within `wait`: in memory when this process runs it (answer_request on its tokio runtime, this
// process the asker), else on its socket. Blocking either way; never called on the thread a
// runtime of this process runs on, which answers some requests.
pub fn ask(file: &Path, request: Value, wait: Duration) -> Asked {
    let deadline = Instant::now() + wait;
    let found = lock(&HERE).get(file).and_then(|here| Some((here.watch.upgrade()?, here.gate.clone(), here.tasks.clone())));
    if let Some((watch, gate, tasks)) = found {
        let (answer, answered) = std::sync::mpsc::sync_channel(1);
        let (file, own) = (file.to_path_buf(), std::process::id() as i32);
        tasks.spawn(async move {
            let reply = match answer_request(request, Some(own), &gate, &watch, &file).await { Reply::Now(reply) => reply, Reply::Later(reply) => reply.await };
            let _ = answer.send(reply);
        });
        return answered.recv_timeout(wait).map_or_else(|_| Asked::Silent(Run::of(own)), Asked::Answered);
    }
    let stream = match connect(file) {
        Ok(stream) => stream,
        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => return Asked::Unread,
        Err(_) => return Asked::Nobody,
    };
    let runner = crate::ipc::peer(&stream).and_then(Run::of);
    if Timed(&stream, deadline).write_all(format!("{request}\n").as_bytes()).is_err() {
        return Asked::Unread;
    }
    let mut line = String::new();
    match std::io::BufReader::new(Timed(&stream, deadline)).read_line(&mut line) {
        Err(error) if matches!(error.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => Asked::Silent(runner),
        _ => Asked::Answered(serde_json::from_str(&line).unwrap_or_default()),
    }
}

// What the runtime of the session in `file` says of itself (status above): None when nothing runs
// it, Null when it didn't answer in time (it's stopped, or stuck), though it runs it.
pub fn status(file: &Path) -> Option<Value> {
    if let Some(watch) = here(file) { return Some(status_of(&mut lock(&watch))); }
    match ask(file, json!({"do": "status"}), STATUS_WAIT) {
        Asked::Nobody => None,
        Asked::Answered(status) => Some(status),
        Asked::Unread | Asked::Silent(_) => Some(Value::Null),
    }
}

// Whether something runs the session in `file`: this process, or whatever's socket takes a
// connection, or would but for a full backlog (connect).
pub fn running(file: &Path) -> bool {
    here(file).is_some() || connect(file).map_or_else(|error| error.kind() == std::io::ErrorKind::WouldBlock, |_| true)
}

// Stop or close (`what`) the session in `file` from outside, as another session or a window does. The
// piccosta running it is never killed for it: the session host runs every other session too.
// Output: None when nothing runs it; Ok when its turn has stopped (or it closed); else why not.
pub fn end(file: &Path, what: &str) -> Option<Result<(), String>> {
    let waited = STOP_WAIT.as_secs();
    Some(match ask(file, json!({"do": what}), STOP_WAIT) {
        Asked::Nobody => return None,
        Asked::Answered(reply) if reply["ok"] == true => Ok(()),
        Asked::Answered(reply) => Err(format!("the piccosta running it did not confirm {what}: {reply}")),
        Asked::Silent(_) => Err(format!("it didn't answer in {waited} s (it's stopped, or stuck); it was left alone")),
        Asked::Unread => Err("the piccosta running it isn't taking requests (it's stopped, or stuck), so it couldn't be told: it was left alone".into()),
    })
}

// After an acknowledged close, save the user's marker under the claim/handoff lock. An automatic
// claim either sees this marker, or got there first and keeps the view open for another close.
pub fn close_by_user(agent_dir: &Path, file: &Path) -> Result<(), String> {
    let _held = hold(file)?;
    if running(file) { return Err("a runtime claimed the session before its close was saved; try /close again".into()); }
    crate::session::set_closed_by_user(agent_dir, file)
}

// Change the session in `file` while nothing runs it, under its lock so no runtime starts meanwhile.
// Output: None when a runtime runs it.
pub fn when_idle<T>(file: &Path, change: impl FnOnce(&mut Session) -> T) -> Result<Option<T>, String> {
    let _held = hold(file)?;
    if running(file) {
        return Ok(None);
    }
    let mut session = Session::open(file, file.parent().unwrap_or(Path::new("/"))).map_err(|error| error.to_string())?;
    Ok(Some(change(&mut session)))
}

// What became of a message (send). Unconfirmed: the runtime running it has it whole but didn't
// answer in time (it's stopped, or stuck), and reads it if it goes on; or its connection ended
// without an answer, maybe after it took the message. Either way it isn't sent again.
pub enum Sent {
    Delivered,
    Unconfirmed,
    Queued,
    // Nobody ran it: the session host opened it for the message, which it's answering.
    Opened,
    // Queued, and the session host couldn't open it for it, saying why: the next runtime of the
    // session answers it.
    NotOpened(String),
}

impl Sent {
    // What became of it, as a window or another session says it.
    pub fn said(&self) -> String {
        match self {
            Self::Delivered => "delivered".into(),
            Self::Unconfirmed => "sent, not confirmed".into(),
            Self::Queued => "queued in the session".into(),
            Self::Opened => "opened for it".into(),
            Self::NotOpened(why) => format!("queued in the session, which couldn't be opened: {why}"),
        }
    }
}

// A message for the session in `file`, under the file's lock: to the runtime running it, else into
// the file as a queued message, and the session host opens the session to answer it. A message
// once sent is never sent again. Not called on the session host's own runtime thread, since the
// host's answer comes from there (service.rs).
pub fn send(file: &Path, message: &UserMessage, sender: Option<&Path>, caller: crate::service::Caller) -> Result<Sent, String> {
    let held = hold(file)?;
    let request = json!({"do": if matches!(message.origin, InputOrigin::Cli { .. }) { "tell" } else { "message" }, "text": message.content.text(), "message": {"content": message.content}, "sender": sender});
    let mut answer = ask(file, request.clone(), ASK_WAIT);
    if matches!(&answer, Asked::Answered(answer) if answer["error"] == "no such request") && request["do"] == "tell" {
        answer = ask(file, json!({"do": "message", "text": message.content.text()}), ASK_WAIT);
    }
    match answer {
        Asked::Nobody => {}
        Asked::Answered(answer) if answer["ok"] == true => return Ok(Sent::Delivered),
        Asked::Answered(Value::Null) | Asked::Silent(_) => return Ok(Sent::Unconfirmed),
        Asked::Answered(_) => return Err(format!("{} is running but didn't take the message", file.display())),
        Asked::Unread => return Err(format!("{} is running but isn't taking messages (it's stopped, or stuck), so it wasn't sent", file.display())),
    }
    if held.is_none() {
        return Err(format!("{}: no such session", file.display()));
    }
    let mut session = Session::open(file, file.parent().unwrap_or(Path::new("/"))).map_err(|error| error.to_string())?;
    if session.queued().len() >= MAX_QUEUED { return Err(format!("{}: {QUEUE_FULL}", file.display())); }
    let message = socket_message(&request, Some(std::process::id() as i32));
    session.queue_message(AgentMessage::User(message)).map_err(|error| format!("{}: {error}", file.display()))?;
    // An agent's message (a lane it starts, a session it tells) opens the session as the agent's,
    // whose turns nobody attends, so a question in them is answered at once (runtime spawn's gate),
    // not held for a window that isn't there.
    drop(held);
    Ok(opened(file, crate::service::Wake::Message, caller))
}

// Ask the session host to open the session in `file` for `caller` (service.rs open) and answer
// what's queued in it: Opened, or NotOpened with why.
fn opened(file: &Path, wake: crate::service::Wake, caller: crate::service::Caller) -> Sent {
    crate::service::open(file, Some(wake), &[], caller).map_or_else(Sent::NotOpened, |()| Sent::Opened)
}

// A transcript is durable as one input before waking even an idle editor.
pub(crate) fn send_voice(file: &Path, message: &UserMessage) -> Result<Sent, String> {
    let id = &message.voice.as_ref().ok_or("missing voice receipt")?.id;
    deliver_to(file, &format!("voice:{id}"), message, true, None)
}

// Snapshot both the conversation and unread deliveries, for a call's filler and listen programs.
// Holding the handoff lock prevents the owner from moving the inbox between these reads; nothing is
// consumed or written here.
pub(crate) fn voice_context(file: &Path) -> Result<(Session, Vec<UserMessage>), String> {
    let _held = hold(file)?;
    let session = Session::read(file).map_err(|error| error.to_string())?;
    let mut pending: Vec<_> = session.queued().into_iter().filter_map(|message| if let AgentMessage::User(user) = message { Some(user) } else { None }).collect();
    let inbox = PathBuf::from(format!("{}{INBOX_SUFFIX}", file.display()));
    let text = match std::fs::read_to_string(inbox) { Ok(text) => text, Err(error) if error.kind() == std::io::ErrorKind::NotFound => String::new(), Err(error) => return Err(error.to_string()) };
    for line in text.lines().filter_map(|line| serde_json::from_str::<Value>(line).ok()) {
        if !line["delivery_id"].as_str().is_some_and(|id| session.has_delivery(id)) && let Ok(message) = serde_json::from_value(line["message"].clone()) { pending.push(message); }
    }
    Ok((session, pending))
}

// A retryable delivery is on disk before its sender advances a cursor. The inbox belongs to the
// receiver, under the same handoff lock as claim and shutdown. Its id survives consumption, so a
// check-in can retry a lost wake answer without repeating a message the receiver already took.
pub fn deliver(file: &Path, id: &str, message: &UserMessage) -> Result<(), String> {
    deliver_to(file, id, message, false, None).map(|_| ())
}

// Origin says what the harness recorded at its own ingress, not who can tamper with its files.
// A same-user process deliberately writing the inbox/session can forge it. The intent reviewer
// catches drift, not a hostile agent forging JSON. This path records what a keyboard handler
// took, under the interface it names: a window's keystrokes arriving on its attachment (attach.rs),
// here or from another machine. The socket only wakes the owner; when nobody runs the session, the
// session host opens it to answer. CLI/RPC/ACP never enter it.
pub(crate) fn send_keyboard(file: &Path, input: &UserMessage, interface: &str) -> Result<Sent, String> {
    let message = UserMessage { origin: InputOrigin::Human { interface: interface.into() }, timer: None, ..input.clone() };
    deliver_to(file, &format!("keyboard:{}", uuid::Uuid::new_v4()), &message, false, Some(crate::service::Wake::Message))
}

// A check-in uses the same durable inbox, but wakes the session too: one nobody runs is opened by
// the session host to answer it (a closed one isn't; its timers are filtered before this).
pub fn deliver_checkin(file: &Path, id: &str, message: &UserMessage) -> Result<(), String> {
    match deliver_to(file, id, message, true, Some(crate::service::Wake::Checkin))? {
        Sent::NotOpened(why) => Err(format!("check-in delivered, but its session couldn't be opened: {why}")),
        _ => Ok(()),
    }
}

// Ask the owner to admit an ordinary prompt, without holding the session file. Its user entry
// carries the occurrence id; a retry is acknowledged without starting that prompt again.
pub fn deliver_timer(file: &Path, message: &UserMessage, review: bool) -> Result<TimerOutcome, String> {
    let timer = message.timer.as_ref().ok_or("missing timer occurrence")?;
    match ask(file, json!({"do": "timer", "id": timer.id, "title": timer.title, "text": message.content.text(), "message": message, "expiresAt": crate::clock::now_ms().saturating_add(ASK_WAIT.as_millis() as i64)}), ASK_WAIT) {
        // A dead owner may have admitted this review before losing its answer. Reconcile its
        // ATTEMPT receipt first; live owners use their receipt cache, not a raw read every tick.
        Asked::Nobody if review && Session::read(file).map_err(|error| error.to_string())?.has_delivery(&timer.id) => Ok(TimerOutcome::Delivered),
        Asked::Nobody => Ok(TimerOutcome::SkippedNotRunning),
        Asked::Answered(answer) => serde_json::from_value(answer["outcome"].clone()).map_err(|_| answer["error"].as_str().unwrap_or("timer admission was not confirmed").to_string()),
        _ => Err("timer admission was not confirmed".into()),
    }
}

fn deliver_to(file: &Path, id: &str, message: &UserMessage, wake: bool, open: Option<crate::service::Wake>) -> Result<Sent, String> {
    let held = hold(file)?;
    if message.voice.is_some() && !running(file) { return Err("voice session is not running; open it before speaking".into()); }
    if held.is_none() { return Err(format!("{}: no such session for delivery", file.display())); }
    let inbox = PathBuf::from(format!("{}{INBOX_SUFFIX}", file.display()));
    let mut output = std::fs::OpenOptions::new().read(true).append(true).create(true).open(&inbox).map_err(|error| error.to_string())?;
    let mut pending = String::new();
    output.read_to_string(&mut pending).map_err(|error| error.to_string())?;
    if !pending.lines().filter_map(|line| serde_json::from_str::<Value>(line).ok()).any(|line| line["delivery_id"] == id) {
        if pending.lines().count() >= MAX_QUEUED { return Err(format!("{}: {QUEUE_FULL}", file.display())); }
        let length = output.metadata().map_err(|error| error.to_string())?.len();
        // Older live receivers only read text. Keep it beside the typed payload so a rolling
        // restart cannot acknowledge an empty message or discard an unread inbox.
        let line = format!("{}\n", json!({"text": message.content.text(), "message": message, "delivery_id": id}));
        if let Err(error) = output.write_all(line.as_bytes()).and_then(|()| output.sync_all()) {
            return Err(match output.set_len(length) {
                Ok(()) => error.to_string(),
                Err(rollback) => format!("{error}; could not remove partial delivery: {rollback}"),
            });
        }
    }
    // Shutdown takes this same lock. Either the runner takes the wake before it checks for idle,
    // or it is already gone and the next one takes the inbox in as it claims the session (the
    // session host opens one for it when `open` says how); EOF is not an acknowledgement.
    match ask(file, json!({"do": if wake { "checkin" } else { "message" }, "text": ""}), ASK_WAIT) {
        Asked::Answered(answer) if answer["ok"] == true => Ok(Sent::Delivered),
        Asked::Nobody => {
            drop(held);
            Ok(open.map_or(Sent::Queued, |wake| opened(file, wake, crate::service::Caller::Host)))
        }
        _ if !wake => Ok(Sent::Unconfirmed),
        _ => Err(format!("{}: check-in wake was not confirmed", file.display())),
    }
}

pub(crate) fn inbox_path(file: &Path) -> PathBuf {
    let mut path = file.as_os_str().to_os_string();
    path.push(INBOX_SUFFIX);
    path.into()
}

// Drop expired input under the session's lock, folding the inbox in only if it too has expired
// input. Return true only when neither holds pending input, so the sweep can cache that journal.
pub fn expire_unrun(file: &Path) -> Result<bool, String> {
    let Some(_held) = hold(file)? else { return Ok(false) };
    if running(file) { return Ok(false); }
    let failed = |error: std::io::Error| format!("{}: {error}", file.display());
    let mut session = Session::open(file, file.parent().unwrap_or(Path::new("/"))).map_err(|error| error.to_string())?;
    let (_, oldest) = crate::agent::queue_deadline();
    let inbox = match std::fs::read_to_string(inbox_path(file)) {
        Ok(inbox) => Some(inbox),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => return Err(failed(error)),
    };
    let stale_inbox = inbox.as_deref().is_some_and(|inbox| inbox.lines().filter_map(|line| serde_json::from_str::<Value>(line).ok()).any(|line| line["message"]["timestamp"].as_i64().is_some_and(|at| at < oldest)));
    if stale_inbox { take_inbox(&mut session).map_err(failed)?; }
    if let Some(dropped) = crate::agent::expired(&session) {
        session.append_custom(crate::session::DROPPED_TYPE, Some(dropped)).map_err(failed)?;
    }
    Ok((inbox.is_none() || stale_inbox) && session.queued_entries().is_empty())
}

// Take durable input at a turn or steering boundary. The runtime and the agent both use this;
// neither can race a sender or a handoff while moving the inbox into the session.
pub fn receive(session: &mut Session) -> Result<(), String> {
    let _held = session.file().map(hold).transpose()?;
    take_inbox(session).map_err(|error| format!("could not take session deliveries: {error}"))
}

// Move an inbox into the session before deleting it. Called under the session's handoff lock.
// Older inboxes had no delivery ids: their whole-file hash is the receipt, as before.
fn take_inbox(session: &mut Session) -> std::io::Result<()> {
    let Some(file) = session.file().map(Path::to_path_buf) else { return Ok(()) };
    let inbox = inbox_path(&file);
    let Some(handle) = hold(&inbox).map_err(std::io::Error::other)? else { return Ok(()) };
    let mut pending = String::new();
    (&handle).read_to_string(&mut pending)?;
    let hash: String = sha2::Sha256::digest(&pending).iter().map(|byte| format!("{byte:02x}")).collect();
    let name = json!({"size": pending.len(), "sha256": hash});
    let taken = session.entries().iter().any(|entry| matches!(entry, crate::session::SessionEntry::Custom { custom_type, data: Some(data), .. } if custom_type == crate::session::QUEUED_TYPE && data["inbox"] == name));
    let mut texts = Vec::new();
    for line in pending.lines().filter_map(|line| serde_json::from_str::<Value>(line).ok()) {
        // An older build's record of a quick voice model's cost: nothing to say to the model.
        if line.get("voiceUsage").is_some() { continue; }
        if let Some(id) = line["delivery_id"].as_str() {
            // Recorded ingress, not authenticated authorship: same-user file writers can forge it.
            let message = line.get("message").and_then(|message| serde_json::from_value(message.clone()).ok())
                .unwrap_or_else(|| UserMessage::new(line["text"].as_str().unwrap_or_default(), Vec::new(), InputOrigin::Unknown));
            session.queue_delivery(id, message)?;
        } else if !taken && let Some(text) = line["text"].as_str() {
            texts.push(text.to_string());
        }
    }
    if !texts.is_empty() {
        session.append_custom(crate::session::QUEUED_TYPE, Some(json!({"texts": texts, "inbox": name})))?;
    }
    std::fs::OpenOptions::new().append(true).open(&file)?.sync_all()?;
    drop(handle);
    std::fs::remove_file(inbox)
}

// Subscribe to the turn ends of the runtime running the session in `file`: each line it sends goes
// to `heard`, until it ends. Output: whether it ended saying so, rather than going silent.
pub async fn subscribe(file: &Path, mut heard: impl FnMut(Value)) -> bool {
    let Ok(mut stream) = crate::ipc::connect_async(file).await else { return false };
    if stream.write_all(format!("{}\n", json!({"do": "subscribe"})).as_bytes()).await.is_err() {
        return false;
    }
    let mut lines = tokio::io::BufReader::new(stream).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        let line: Value = serde_json::from_str(&line).unwrap_or_default();
        if line["end"] == true {
            return true;
        }
        heard(line);
    }
    false
}

// --- The runtime ---

enum Work {
    Command(Command, bool),
    Notice(crate::message::CustomMessage),
    // Idle compaction's time (Agent::idle_compaction_due).
    Idle,
    Review(Value),
}

// A sleep until `at` (epoch ms), over at once when that's past.
fn until(at: i64) -> tokio::time::Sleep {
    tokio::time::sleep(Duration::from_millis(at.saturating_sub(crate::clock::now_ms()).max(0) as u64))
}

// Start a session's runtime. Input: what Host::open made; `wake`, whether it starts turns no
// frontend asked for (a job's end, a message, what was queued for it); `until_idle`, whether it
// ends when it has nothing left to do (a run of its own) rather than when its frontend lets go of
// it; and where its reports go. Output: where its commands go, its task, which hands the agent back
// when it ends, and whether it opened (its plugins found and its model ready) or why not. Runs on a
// LocalSet: the agent's future isn't Send (rustc can't prove it through the providers'
// higher-ranked lifetimes). A runtime that wakes and stays (the session host's) asks the windows
// showing it the questions a turn has (ask_windows); the others keep the gates their frontend set.
pub fn spawn(host: Arc<Host>, mut agent: Agent, shared: Arc<ToolShared>, wake: bool, until_idle: bool, mut done: impl FnMut(Done) + 'static) -> (mpsc::UnboundedSender<Command>, tokio::task::JoinHandle<Agent>, oneshot::Receiver<Result<(), String>>) {
    let (sender, mut commands) = mpsc::unbounded_channel();
    let (opened, ready_answer) = oneshot::channel();
    // A run of its own has nobody watching to try a failed request again.
    if until_idle {
        agent.set_retry(host.settings.retry(true));
    }
    let mut claim = agent.take_claim();
    let watch = claim.as_ref().map_or_else(Arc::default, |claim| claim.watch.clone());
    {
        let mut watched = lock(&watch);
        watched.receipts = agent.session.delivery_ids();
        watched.model(&agent);
        (watched.handle, watched.shared) = (Some(agent.handle()), Some(shared.clone()));
    }
    // Not for a session an agent's command opened: its turns are unattended, as a print run's are.
    if wake && !until_idle && !host.agent_caller {
        // A tool's own question needs a yes from the person unless `--yolo` / `settings.yolo` is
        // active; an agent's permission request follows the same rule.
        let (asking, automatic) = (watch.clone(), host.yolo);
        agent.set_gate(std::rc::Rc::new(move |_: String, name: String, _: serde_json::Map<String, Value>, question: Option<String>, _: bool| {
            let asking = asking.clone();
            Box::pin(async move {
                let Some(question) = question else { return Ok(()) };
                if automatic { return Ok(()); }
                if ask_windows(&asking, format!("{name}: {question}"), vec!["No".into(), "Yes".into()]).await.as_deref() == Some("Yes") { Ok(()) } else { Err(format!("The user declined this {name} call or did not answer in time.")) }
            })
        }), true);
        let asking = watch.clone();
        agent.set_interaction(Arc::new(move |request| {
            let asking = asking.clone();
            Box::pin(async move {
                if let Some(answer) = request.auto_allow(automatic) { return Ok(answer); }
                let items = request.labels();
                if items.is_empty() { return Err("This frontend does not support elicitation forms".into()); }
                let answer = ask_windows(&asking, request.title(), items).await;
                Ok(request.answer_label(answer.as_deref()))
            })
        }));
    }
    // Each turn the model ends goes to the subscribers, with how many jobs still run.
    let (heard, jobs) = (watch.clone(), shared.clone());
    agent.tap(move |event| {
        if let Event::MessageEnd { message: AgentMessage::User(user) } = event && let Some(timer) = &user.timer {
            let mut watched = lock(&heard);
            watched.receipts.insert(timer.id.clone());
            watched.timer_done(&timer.id, Ok(TimerOutcome::Delivered));
        }
        if let Event::AgentEnd { messages, will_retry: false, entry_id } = event
            && let Some(AgentMessage::Assistant(last)) = messages.last()
            && last.stop_reason != StopReason::ToolUse
        {
            lock(&heard).tell(&json!({"turn_end": {"entry_id": entry_id, "jobs": jobs.jobs.running_count()}}).to_string());
        }
        lock(&heard).show(event);
    });
    let minutes = |key: &str, default: u64| host.settings.get(key).and_then(Value::as_u64).unwrap_or(default);
    let (wait_minutes, check_minutes) = (minutes("manager.inactiveMinutes", crate::manager::INACTIVE_MINUTES), minutes("manager.checkMinutes", crate::manager::CHECK_MINUTES));
    // Every session's lanes report to its own home, watched from now whether it has lanes yet or
    // not; one kept only in memory has no file for their reports to go to.
    let busy = watch.clone();
    let watcher = agent.session.file().map(|file| {
        let lanes = crate::manager::watch(crate::manager::lanes_home(&host.agent_dir, file), file.to_path_buf(), sender.downgrade(), (wait_minutes, check_minutes), move || lock(&busy).since.is_none());
        tokio::task::spawn_local(lanes)
    });
    let asks = wake && !until_idle && !host.agent_caller;
    let timer = agent.session.file().map(|file| tokio::task::spawn_local(crate::tools::checkin::watch(host.agent_dir.clone(), Some(file.to_path_buf()))));
    let task = tokio::task::spawn_local(async move {
        let handle = agent.handle();
        let mut reviews = crate::intent_review::State::default();
        let mut team = crate::host::team(&agent.session);
        let mut queue: VecDeque<(Command, bool)> = VecDeque::new();
        let mut closing: Option<Option<oneshot::Sender<()>>> = None;
        let mut preparing = Box::pin(host.ready(&mut agent));
        let ready = loop {
            tokio::select! {
                result = &mut preparing => break result,
                command = next(&mut commands, &mut claim) => match command {
                    Some((Command::Close(answer), _)) => {
                        lock(&watch).closing = true;
                        closing = Some(answer);
                        break Err("Session closed during plugin discovery".into());
                    }
                    Some((Command::Timer(message, review, _, answer), _)) => {
                        let outcome = if message.timer.as_ref().is_some_and(|timer| lock(&watch).receipts.contains(&timer.id)) { TimerOutcome::Delivered } else if review { TimerOutcome::Deferred } else { TimerOutcome::SkippedBusy };
                        let _ = answer.send(Ok(outcome));
                    }
                    Some(command) => queue.push_back(command),
                    None => break Err("Session closed during plugin discovery".into()),
                }
            }
        };
        drop(preparing);
        {
            let mut watched = lock(&watch);
            watched.say = ready.is_ok() && agent.tools().iter().any(|tool| tool.name() == crate::tools::say::NAME);
            if ready.is_ok() { watched.outside = Some(Outside::new(&agent, asks, host.yolo)); }
        }
        let _ = opened.send(ready.clone());
        if let Err(error) = ready {
            // Startup itself owns no command slot. Reject each accepted frontend command before
            // closing instead of letting one unsolicited failure consume an arbitrary slot.
            commands.close();
            queue.extend(std::iter::from_fn(|| commands.try_recv().ok()).map(|command| (command, true)));
            lock(&watch).fail(&format!("The session couldn't open: {error}"));
            done(Done { result: Err(error.clone()), notice: false, frontend: false, title: None, model: agent.model().clone(), thinking: agent.thinking_level().to_string() });
            for (command, frontend) in &queue {
                if *frontend && !matches!(command, Command::Stop(_) | Command::Close(_) | Command::Drain(_) | Command::ReleaseIfIdle(_) | Command::ExpireQueue | Command::Message(_) | Command::Checkin | Command::Timer(..)) {
                    done(Done { result: Err(error.clone()), notice: false, frontend: true, title: None, model: agent.model().clone(), thinking: agent.thinking_level().to_string() });
                }
            }
            queue.push_front((Command::Close(closing.take().flatten()), false));
        }
        // A run of its own takes what was queued for it at once. Any other runtime leaves it
        // until it's told to start (a message, a check-in, the host waking it for one): opening a
        // session to show it or to take it over never answers anything by itself.
        if until_idle && !agent.session.queued().is_empty() {
            queue.push_back((Command::Message(UserMessage::new("", Vec::new(), InputOrigin::Unknown)), false));
        }
        // The session file's lock, while a run of its own lets go.
        let mut held = None;
        // Idle compaction: the time set for the session's last request and that request's (epoch ms),
        // which goes off only while nothing runs, once per request (`spent`), and never in a run of
        // its own, which ends when it's idle. What it does, or why not, goes to the debug log once,
        // and is kept for /status (idle_note).
        let (mut idle, mut spent, mut said, id) = (None::<(i64, i64)>, 0, String::new(), agent.session.id().to_string());
        // A release asked for while idle compaction is still to come, done once it has come.
        let mut release = None;
        let mut say = move |line: String| if line != said {
            crate::provider::claude::debug(&format!("idle compaction, session {id}: {line}"));
            lock(&IDLE_NOTES).insert(id.clone(), line.clone());
            said = line;
        };
        let at = crate::clock::iso_from_ms;
        loop {
            // Set before anything queued is taken, a release included, which waits while it's due.
            match (!until_idle && !handle.draining()).then(|| agent.idle_compaction_due()) {
                Some(Ok((due, request))) if request != spent => {
                    if let Some((_, was)) = idle.filter(|&(_, was)| was != request) {
                        say(format!("skipped for the request at {}: a newer request", at(was)));
                    }
                    idle = Some((due, request));
                    say(format!("due at {} for the request at {}", at(due), at(request)));
                }
                Some(Err(why)) => {
                    idle = None;
                    say(why);
                }
                _ => {}
            }
            // A draining runtime still takes stops and close, but no queued work. The same
            // flag is set before a newly spawned runtime can run during a waiting restart.
            let queued = queue.iter().position(|(command, _)| !handle.draining() || matches!(command, Command::Stop(_) | Command::Close(_) | Command::Drain(_)));
            let work = match queued.and_then(|at| queue.remove(at)) {
                Some((command, frontend)) => Work::Command(command, frontend),
                None => {
                    if let Some(generation) = release.take_if(|_| idle.is_none() && !handle.draining() && !reviews.running()) {
                        queue.push_back((Command::ReleaseIfIdle(generation), false));
                        continue;
                    }
                    // Work that's there goes first: a message or a job's report starts a turn that
                    // reads the cache while it's warm, and idle compaction would only hold it up.
                    tokio::select! {
                        biased;
                        command = next(&mut commands, &mut claim) => match command {
                            Some((command, frontend)) => Work::Command(command, frontend),
                            None => break,
                        },
                        result = reviews.next() => Work::Review(result),
                        Some(notice) = agent.notice(), if wake && !handle.draining() => Work::Notice(notice),
                        () = until(idle.map_or(0, |(due, _)| due)), if idle.is_some() && !handle.draining() => Work::Idle,
                    }
                }
            };
            let work = match work {
                Work::Review(result) => {
                    lock(&watch).review = None;
                    if let Err(error) = crate::intent_review::apply(&mut agent, &host, result) { eprintln!("piccosta intent review: {error}"); }
                    if until_idle && queue.is_empty() && commands.is_empty() && claim.as_ref().is_none_or(|claim| claim.taken.is_empty()) { break; }
                    continue;
                }
                Work::Command(Command::Stop(answer), _) => {
                    if let Some(data) = reviews.stop().await && let Err(error) = crate::intent_review::apply(&mut agent, &host, data) { eprintln!("piccosta intent review: {error}"); }
                    lock(&watch).review = None;
                    answer.map(|answer| answer.send(()));
                    if until_idle {
                        break;
                    }
                    continue;
                }
                Work::Command(Command::Close(answer), _) => {
                    lock(&watch).closing = true;
                    closing = Some(answer);
                    break;
                }
                Work::Command(Command::Drain(answer), _) => {
                    let _ = answer.send(());
                    continue;
                }
                // Not work the windows see: the session isn't marked working for it.
                Work::Command(Command::ExpireQueue, _) => {
                    if let Err(error) = agent.expire_queue() { eprintln!("piccosta: {}: {error}", agent.session.file().map(|file| file.display().to_string()).unwrap_or_default()); }
                    continue;
                }
                Work::Command(Command::Timer(message, review, expires, answer), _) => {
                    let Some(timer) = &message.timer else { let _ = answer.send(Err("missing timer occurrence".into())); continue };
                    if answer.is_closed() || Instant::now() >= expires { continue; }
                    // Accepted occurrences count while their prompt is running too. Admission and
                    // starting use one command, so later messages follow the ordinary prompt order.
                    if lock(&watch).receipts.contains(&timer.id) {
                        let _ = answer.send(Ok(TimerOutcome::Delivered));
                        continue;
                    }
                    if handle.draining() || !queue.is_empty() || !commands.is_empty() || claim.as_ref().is_some_and(|claim| !claim.taken.is_empty()) || agent.has_pending_work() || reviews.running() || review && shared.jobs.running_count() != 0 {
                        let _ = answer.send(Ok(if review { TimerOutcome::Deferred } else { TimerOutcome::SkippedBusy }));
                        continue;
                    }
                    if review {
                        let result = reviews.start(&host, &mut agent, &timer.id);
                        if matches!(result, Ok(TimerOutcome::Delivered)) {
                            let mut watched = lock(&watch);
                            watched.receipts.insert(timer.id.clone());
                            watched.review = reviews.cancellation();
                        }
                        let _ = answer.send(result);
                        continue;
                    }
                    if agent.unattended_allowed().is_err() { let _ = answer.send(Ok(TimerOutcome::SkippedBusy)); continue; }
                    lock(&watch).timer_answer = Some((timer.id.clone(), answer));
                    Work::Command(Command::Prompt(message), false)
                }
                Work::Command(command, frontend) if handle.draining() => {
                    queue.push_back((command, frontend));
                    continue;
                }
                Work::Command(Command::ReleaseIfIdle(generation), _) => {
                    if generation.upgrade().is_none() { continue; }
                    if idle.is_some() || reviews.running() {
                        release = Some(generation);
                        continue;
                    }
                    held = agent.session.file().map(hold);
                    let on_call = crate::voice::live_call(&host.agent_dir, agent.session.file());
                    if !on_call && queue.is_empty() && commands.is_empty() && claim.as_ref().is_none_or(|claim| claim.taken.is_empty()) && shared.jobs.running_count() == 0 && !agent.has_pending_work() {
                        break;
                    }
                    held = None;
                    continue;
                }
                Work::Command(Command::Checkin, frontend) => Work::Command(Command::Message(UserMessage::new("", Vec::new(), InputOrigin::Checkin)), frontend),
                // A frontend that starts every turn itself (rpc, ACP) gets an idle message with
                // its next prompt. A check-in above explicitly asks for its own turn.
                Work::Command(Command::Message(message), _) if !wake => {
                    let kept = agent.receive().and_then(|()| {
                        if message.is_empty() { Ok(()) } else { agent.session.queue_message(AgentMessage::User(message)).map(|_| ()).map_err(|error| error.to_string()) }
                    });
                    if let Err(error) = kept { eprintln!("piccosta: could not queue a message: {error}"); }
                    continue;
                }
                Work::Notice(notice) if crate::tools::jobs::stopped_by_user(&notice) => {
                    agent.hold_notice(notice);
                    continue;
                }
                // Skipped when what it was set for no longer holds: the cache's life can run out
                // first (the session opened late, or the computer slept), and the plan's usage can
                // change. A background job still running doesn't stop it: the job's report waits
                // in its queue until the summary is in, then starts a turn of its own.
                Work::Idle => {
                    let Some((_, request)) = idle.take() else { continue };
                    spent = request;
                    if let Err(why) = agent.idle_compaction_due() {
                        say(format!("skipped for the request at {}: {why}", at(request)));
                        continue;
                    }
                    say(format!("compacting for the request at {}", at(request)));
                    Work::Idle
                }
                work => work,
            };
            // Completion routing is independent of authorship: RPC/ACP still own their prompt
            // slots even though they cannot prove a human wrote the input.
            let notice = match &work {
                Work::Notice(_) | Work::Command(Command::Message(_), _) => true,
                Work::Command(Command::Prompt(message), _) => message.timer.is_some(),
                _ => false,
            };
            let frontend = !notice && matches!(work, Work::Command(_, true));
            let mut setting = None;
            let compacting = matches!(work, Work::Idle);
            lock(&watch).since = Some(crate::clock::now_ms());
            let mut stops = Vec::new();
            let mut stop_deadline = None;
            let mut receiving = true;
            let attended = agent.unattended_allowed().is_ok();
            let occurrence = match &work { Work::Command(Command::Prompt(message), _) => message.timer.as_ref().map(|timer| timer.id.clone()), _ => None };
            let result = {
                let run = perform(&host, &mut agent, &mut team, work);
                tokio::pin!(run);
                loop {
                    tokio::select! {
                        result = &mut run => break result,
                        () = async { if let Some(deadline) = stop_deadline { tokio::time::sleep_until(deadline).await } }, if stop_deadline.is_some() => {
                            break Err("Operation aborted".into());
                        },
                        () = until(idle.map_or(0, |(due, _)| due)), if idle.is_some() => if let Some((_, request)) = idle.take() {
                            spent = request;
                            say(format!("skipped for the request at {}: busy, the session was working", at(request)));
                        },
                        command = next(&mut commands, &mut claim), if receiving => match command {
                            Some((Command::Timer(message, review, _, answer), _)) => {
                                let id = message.timer.as_ref().map(|timer| timer.id.as_str());
                                let result = if id.is_some_and(|id| lock(&watch).receipts.contains(id)) { Ok(TimerOutcome::Delivered) }
                                    else if id.is_some() && occurrence.as_deref() == id { Err("timer prompt append was not confirmed".into()) }
                                    else { Ok(if review { TimerOutcome::Deferred } else { TimerOutcome::SkippedBusy }) };
                                let _ = answer.send(result);
                            }
                            Some(other) if closing.is_some() => queue.push_back(other),
                            // A message for a session compacting while idle stops the compaction and
                            // goes next: its turn reads the cache that's still warm.
                            Some((command @ (Command::Message(_) | Command::Checkin | Command::Prompt(..)), frontend)) if compacting && !handle.draining() => {
                                handle.abort();
                                queue.push_back((command, frontend));
                            }
                            // Steering is taken only by a run of the model, at its next step or
                            // before it ends. Work that isn't one (a name, a team, /compact, a
                            // check-in with nothing to answer) would leave it there unread until
                            // some later turn, so a message for it waits in the queue instead and
                            // starts its own turn when that work is done.
                            Some((Command::Checkin, _)) if !handle.draining() && attended && handle.running_api().is_some() => {
                                handle.steer(UserMessage::new("", Vec::new(), InputOrigin::Checkin));
                                shared.jobs.detach_all();
                            }
                            Some((Command::Message(message), _)) if !handle.draining() && attended && handle.running_api().is_some() => {
                                handle.steer(message);
                                shared.jobs.detach_all();
                            }
                            Some((Command::Stop(answer), _)) => {
                                reviews.cancel();
                                shared.jobs.detach_all();
                                handle.abort();
                                stops.push(answer);
                            }
                            Some((Command::Close(answer), _)) => {
                                let mut watched = lock(&watch);
                                watched.closing = true;
                                if let Some(outside) = watched.outside.take() { outside.context.cancel.cancel(); }
                                drop(watched);
                                reviews.cancel();
                                shared.jobs.kill_all(crate::tools::jobs::STOPPED_BY_USER, true);
                                handle.abort();
                                stop_deadline = Some(tokio::time::Instant::now() + CANCEL_GRACE);
                                closing = Some(answer);
                            }
                            // Apply one request setting mid-run, then complete it in command order.
                            // Later settings wait too, so no frontend completion slot is skipped.
                            Some((command @ (Command::Thinking(_) | Command::Fast(_)), frontend)) if setting.is_none() && queue.is_empty() && !handle.draining() => {
                                match &command {
                                    Command::Thinking(level) => { handle.swap_thinking(Some(level.clone())); }
                                    Command::Fast(on) => { handle.swap_fast(Some(*on)); }
                                    _ => unreachable!(),
                                }
                                setting = Some((command, frontend));
                            }
                            Some(other) => queue.push_back(other),
                            None => {
                                receiving = false;
                                lock(&watch).closing = true;
                                handle.abort();
                                stop_deadline.get_or_insert_with(|| tokio::time::Instant::now() + CANCEL_GRACE);
                                closing.get_or_insert(None);
                            }
                        },
                    }
                }
            };
            {
                let mut watched = lock(&watch);
                watched.since = None;
                watched.model(&agent);
            }
            // Only the normal user-message append acknowledges delivery. If it never happened,
            // the sender retries; there is no separate queued receipt to strand at the idle gate.
            if let Some(id) = &occurrence {
                lock(&watch).timer_done(id, Err(result.as_ref().err().cloned().unwrap_or_else(|| "timer prompt was not appended".into())));
            }
            // Complete the absorbed setting even if a request took it. The run's own Done comes
            // first; reapplying the same thinking level records nothing.
            handle.swap_fast(None);
            handle.swap_thinking(None);
            if let Some(setting) = setting { queue.push_front(setting); }
            // What a stop left unread stays queued here, for the session's next turn (or rpc's
            // clear_queue); it goes into the file when the session is given up.
            let stopped = !stops.is_empty();
            stops.into_iter().flatten().for_each(|answer| {
                let _ = answer.send(());
            });
            // Idle compaction was no frontend's work, so none hears of it but through its events.
            match result {
                Err(error) if compacting => say(format!("failed: {error}")),
                _ if compacting => {}
                result => done(Done {
                    // Every window showing the session hears what went wrong, not only the one
                    // that asked.
                    result: result.inspect_err(|error| lock(&watch).fail(error)), notice, frontend, title: occurrence.as_ref().map(|_| crate::host::title(&agent.session)), model: agent.model().clone(), thinking: agent.thinking_level().to_string() }),
            }
            if closing.is_some() || (until_idle && stopped) {
                break;
            }
            // A run of its own lets go of the session when nothing's left, unless something came
            // in as it did, which it answers first. Under the file's lock, which a sender delivers
            // under too: once it's held, every message sent is in, and a sender after it finds
            // nobody and queues its message in the file.
            if until_idle && queue.is_empty() && !reviews.running() {
                held = agent.session.file().map(hold);
                if commands.is_empty() && claim.as_ref().is_none_or(|claim| claim.taken.is_empty()) {
                    break;
                }
                held = None;
            }
        }
        lock(&watch).closing = true;
        if let Some(outside) = lock(&watch).outside.take() { outside.context.cancel.cancel(); }
        if let Some(file) = agent.session.file() { crate::voice::hang_up(&host.agent_dir, file); }
        // The end, under the file's lock: the socket stops taking requests and the gate shuts, what's
        // unread goes into the file, the socket goes, then the jobs.
        let held = held.or_else(|| agent.session.file().map(hold));
        commands.close();
        let mut left = Vec::new();
        let mut closed: Vec<_> = closing.iter_mut().filter_map(Option::take).collect();
        if let Some(claim) = claim.as_mut() {
            if let Some(listening) = claim.listening.take() {
                listening.abort();
                let _ = listening.await;
            }
            lock(&claim.gate).take();
            left.extend(std::iter::from_fn(|| claim.taken.try_recv().ok()).map(|command| (command, false)));
        }
        if let Err(error) = take_inbox(&mut agent.session) { eprintln!("piccosta: could not keep deliveries at shutdown: {error}"); }
        requeue(&mut agent);
        for (command, _) in queue.into_iter().chain(left).chain(std::iter::from_fn(|| commands.try_recv().ok()).map(|command| (command, true))) {
            let message = match command {
                Command::Message(message) | Command::Prompt(message) if !message.is_empty() => Some(AgentMessage::User(message)),
                Command::Timer(_, review, _, answer) => {
                    let _ = answer.send(Ok(if review { TimerOutcome::Deferred } else { TimerOutcome::SkippedBusy }));
                    None
                }
                Command::Stop(Some(answer)) | Command::Close(Some(answer)) => {
                    closed.push(answer);
                    None
                }
                _ => None,
            };
            if let Some(message) = message && let Err(error) = agent.session.queue_message(message) {
                eprintln!("piccosta: could not keep runtime input: {error}");
            }
        }
        shared.jobs.shutdown("quit");
        if let Ok(Some(data)) = tokio::time::timeout(CANCEL_GRACE, reviews.stop()).await && let Err(error) = crate::intent_review::record(&mut agent, &data) { eprintln!("piccosta intent review: {error}"); }
        agent.keep_notices();
        // Fence queued provider work before giving up the socket. If the bounded close times out,
        // a started save keeps the ownership lease itself, so no new runtime can overtake it. A
        // runtime let go while idle (its frontend went, or the host released it) keeps its Claude
        // Code waiting with the cache it wrote, for the next runtime of the session to take up
        // (claude::make_room bounds how many wait).
        let released = closing.is_none() && !until_idle;
        let fenced = if released { crate::provider::release(agent.session.id()); Ok(()) } else { crate::provider::close(agent.session.id(), closing.is_some()).await };
        if let Err(error) = fenced { eprintln!("piccosta: {error}"); }
        lock(&watch).tell(&json!({"end": true}).to_string());
        drop(claim);
        drop(held);
        if let Some(watcher) = watcher {
            watcher.abort();
        }
        if let Some(timer) = timer {
            timer.abort();
        }
        lock(&IDLE_NOTES).remove(agent.session.id());
        shared.web.shutdown();
        for answer in closed { let _ = answer.send(()); }
        agent
    });
    (sender, task, ready_answer)
}

// The next command and its completion channel: true for the frontend, not the socket. This
// flag says nothing about authorship. None once the frontend has let go of the runtime.
async fn next(commands: &mut mpsc::UnboundedReceiver<Command>, claim: &mut Option<Claim>) -> Option<(Command, bool)> {
    let taken = async {
        match claim {
            Some(claim) => claim.taken.recv().await,
            None => std::future::pending().await,
        }
    };
    tokio::select! {
        command = commands.recv() => command.map(|command| (command, true)),
        Some(command) = taken => Some((command, false)),
    }
}

// One piece of work: a frontend's command, a message (a turn on it, with the session's team), a
// background job's end, or idle compaction.
async fn perform(host: &Host, agent: &mut Agent, team: &mut Team, work: Work) -> Result<(), String> {
    let written = |result: std::io::Result<()>| result.map_err(|error| format!("could not write the session: {error}"));
    let command = match work {
        Work::Command(command, _) => command,
        Work::Notice(notice) => return agent.take_notice(notice).await,
        Work::Idle => return agent.compact_idle().await,
        Work::Review(_) => return Ok(()),
    };
    if matches!(command, Command::Prompt(..) | Command::Message(_)) {
        agent.receive()?;
    }
    match command {
        Command::Prompt(message) => host.answer(agent, team, message).await,
        Command::Message(message) => {
            // The person's message, typed at a window, is attended whoever carried it: this one, or
            // one waiting in the session that a keyboard handler recorded (send_keyboard), which an
            // empty wake has it answer.
            let person = |message: &UserMessage| matches!(message.origin, InputOrigin::Human { .. });
            let typed = agent.session.queued().iter().any(|queued| matches!(queued, AgentMessage::User(user) if person(user)));
            if !person(&message) && !typed { agent.unattended_allowed()?; }
            host.answer(agent, team, message).await
        }
        Command::StartCall(expires, options, answer) => {
            let result = crate::voice::start_call(&host.agent_dir, agent, expires, options);
            let _ = answer.send(result.clone());
            result.map(drop)
        }
        Command::VoiceNote(text) => agent.record_custom(crate::voice::NOTE, json!({"text": text})),
        Command::Team(asked) => {
            *team = crate::host::record_team(&host.registry()?, &mut agent.session, &asked)?;
            Ok(())
        }
        Command::Compact(instructions) => agent.compact(instructions.as_deref()).await,
        Command::Thinking(level) => written(agent.set_thinking_level(&level)),
        Command::Name(name) => written(agent.set_name(&name)),
        Command::Fast(on) => agent.set_fast(on),
        Command::AutoCompaction(enabled) => {
            agent.set_auto_compaction(enabled);
            Ok(())
        }
        Command::AutoRetry(enabled) => {
            agent.set_auto_retry(enabled);
            Ok(())
        }
        Command::Model(name) => host.switch_model(agent, &name),
        Command::Stop(_) | Command::Close(_) | Command::ReleaseIfIdle(_) | Command::ExpireQueue | Command::Drain(_) | Command::Checkin | Command::Timer(..) => Ok(()),
    }
}

// Put what the agent has queued and not taken (steering, follow-ups) into the session file, where
// its next turn, here or in the next runtime, takes it first.
fn requeue(agent: &mut Agent) {
    let (steer, follow_up) = agent.handle().clear();
    for message in steer.into_iter().chain(follow_up) {
        // Empty steer messages are only runtime-socket wake nudges for `.inbox` deliveries;
        // never write them into `piccosta-queued` as blank user messages.
        if message.is_empty() {
            continue;
        }
        if let Err(error) = agent.session.queue_message(AgentMessage::User(message)) {
            eprintln!("piccosta: could not keep a message: {error}");
        }
    }
}
