// The agent: one prompt in, model turns and tool calls until the model is done, every message
// written to the session as it happens, and events out for whoever is watching (json mode, the
// UI).
//
// Based on pi 1.4.0 (MIT, see LICENSE.md): packages/agent/src/agent-loop.ts (turns, tool
// batches, event order) and the run controller of packages/coding-agent/src/core/agent-session.ts
// (system prompt updates, persistence, retry, queued messages). What pi keeps in memory and syncs
// back to the session, this reads from the session: each request's context is built from the
// session tree (agent-session.ts prepareRequest), so a retry's context edit or a compaction is
// simply what the next request sees.
//
// Event order for a prompt with one tool call, as pi emits it: agent_start, turn_start, the
// starting messages (message_start/end each: a system update first if the prompt or tools
// changed, then the user message), the assistant's message_start, message_update*, message_end,
// tool_execution_start, tool_execution_update*, tool_execution_end, the tool result's
// message_start/end, turn_end, then the next turn_start ... and agent_end. A retry runs another
// agent_start..agent_end; agent_settled comes once at the very end.
//
// Compaction (compaction.rs) is checked where pi checks it: before a prompt is sent, before each
// next response within a run, and after a run, where a context overflow is compacted and asked
// again once.

use crate::auth::{self, CredentialPaths};
use crate::compaction::{self, Reason};
use crate::config::{CompactionSettings, ContextSettings, RetrySettings};
use crate::message::{
    AgentMessage, AssistantErrorKind, AssistantMessage, Content, CustomMessage, InputOrigin, StopReason, SystemMessage, TextOrBlocks, ToolDefinition, ToolReference,
    ToolResultMessage, Usage, UserMessage,
};
use crate::model::{Model, ModelRegistry};
use crate::provider::{self, transcript, Request, StreamEvent};
use crate::session::{Session, SessionEntry};
use crate::tools::{self, Tool, ToolContext, ToolShared, ToolUpdate};
use crate::{clock, pintask, retry};
use futures_util::stream::{FuturesUnordered, StreamExt};
use indexmap::IndexMap;
use serde::Serialize;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

// The text a tool call gets when its response hit the output limit: its arguments may be cut off,
// so none of the calls run (agent-loop.ts:493).
fn truncated_call_text(name: &str) -> String {
    format!(
        "Tool call \"{name}\" was not executed: the response hit the output token limit, so its arguments may be truncated. Re-issue the tool call with complete arguments."
    )
}

// What the agent reports, in pi's AgentSessionEvent shapes so json mode prints the same lines.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case", rename_all_fields = "camelCase")]
pub enum Event {
    AgentStart,
    AgentEnd {
        messages: Vec<AgentMessage>,
        will_retry: bool,
        entry_id: String,
    },
    AgentSettled {
        aborted: bool,
    },
    TurnStart,
    TurnEnd {
        message: AgentMessage,
        tool_results: Vec<AgentMessage>,
    },
    MessageStart {
        message: AgentMessage,
    },
    // pi's json shape: the cumulative usage and the stream event without its partial message.
    MessageUpdate {
        usage: Usage,
        assistant_message_event: Value,
    },
    MessageEnd {
        message: AgentMessage,
    },
    ToolExecutionStart {
        tool_call_id: String,
        tool_name: String,
        args: Map<String, Value>,
    },
    ToolExecutionUpdate {
        tool_call_id: String,
        tool_name: String,
        args: Map<String, Value>,
        partial_result: Value,
    },
    ToolExecutionEnd {
        tool_call_id: String,
        tool_name: String,
        result: Value,
        is_error: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        duration_ms: Option<u64>,
    },
    AutoRetryStart {
        attempt: u32,
        max_attempts: u32,
        delay_ms: u64,
        error_message: String,
    },
    AutoRetryEnd {
        success: bool,
        attempt: u32,
        #[serde(skip_serializing_if = "Option::is_none")]
        final_error: Option<String>,
    },
    CompactionStart {
        reason: Reason,
    },
    // `result` is pi's CompactionResult on success; pi leaves it and `errorMessage` out otherwise.
    CompactionEnd {
        reason: Reason,
        #[serde(skip_serializing_if = "Option::is_none")]
        result: Option<Value>,
        aborted: bool,
        will_retry: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        error_message: Option<String>,
    },
    SummarizationRetryScheduled {
        attempt: u32,
        max_attempts: u32,
        delay_ms: u64,
        error_message: String,
    },
    SummarizationRetryAttemptStart {
        source: &'static str,
        reason: Reason,
    },
    SummarizationRetryFinished,
    // What's still queued, after queued messages were taken into the conversation (pi emits it
    // before their message_start).
    QueueUpdate {
        steering: Vec<String>,
        follow_up: Vec<String>,
    },
    // An entry written outside the message flow: a context edit hiding a failed attempt, a
    // feature's own record.
    EntryAppended {
        entry: SessionEntry,
    },
}

pub type EventSink = Box<dyn FnMut(&Event) + Send>;

// Asked before each tool call runs, with the tool's name and arguments: Ok to run it, or the
// reason it was refused, which becomes the call's error result. A frontend that asks the user
// sets one (rpc mode for T3 Code's approvals). A tool's own question always needs a yes;
// without a frontend it is refused. The last flag is the tool's read-only declaration.
pub type Gate = std::rc::Rc<dyn Fn(String, String, Map<String, Value>, Option<String>, bool) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<(), String>>>>>;

// A session's controls for whoever drives it while it runs: abort the current run, and queue
// messages for it. Steering goes in after the current turn's tool calls, a follow-up when the
// model would otherwise stop (pi's steer and followUp, each one at a time by default). The Notify
// wakes print mode's wait for background jobs when a message is queued.
#[derive(Clone, Default)]
pub struct Handle(Arc<(std::sync::Mutex<Inbox>, tokio::sync::Notify)>);

#[derive(Default)]
struct Inbox {
    // The token of the run in progress; each prompt puts in a fresh one, so a handle taken before
    // the prompt still aborts it.
    cancel: CancellationToken,
    // The turn executing now, independent of a frontend's model selection for its next turn.
    running_api: Option<String>,
    steer: Vec<UserMessage>,
    follow_up: Vec<UserMessage>,
    steering_all: bool,
    follow_up_all: bool,
    // Settings that came during the run, for its next request.
    fast: Option<bool>,
    thinking: Option<String>,
    // A restart lets the tool loop finish, but leaves new inputs for the next runtime.
    draining: bool,
}

impl Handle {
    pub fn abort(&self) {
        self.lock().cancel.cancel();
    }

    pub fn set_draining(&self, draining: bool) {
        self.lock().draining = draining;
    }

    pub fn draining(&self) -> bool {
        self.lock().draining
    }

    // The running turn's API, or None before it starts and after it settles.
    pub fn running_api(&self) -> Option<String> { self.lock().running_api.clone() }

    // A message for the running turn's next step. An empty one is only a wake (a check-in, or a
    // delivery waiting in the session's inbox): one waiting already says the same, and each is
    // dropped when taken, so a second isn't queued. Without that, every wake during a long turn
    // stayed in the queue (16 in one session on 2026-11-25), shown as blank rows and counted
    // toward MAX_QUEUED, past which the session refuses messages.
    pub fn steer(&self, message: UserMessage) {
        let mut inbox = self.lock();
        if !(message.is_empty() && inbox.steer.iter().any(UserMessage::is_empty)) { inbox.steer.push(message); }
        drop(inbox);
        self.0.1.notify_one();
    }

    // All the steering queued, taken by a turn that delivers it itself: an external agent's (ACP),
    // which takes it in the middle of its turn. An empty one only wakes a run (a check-in with
    // nothing to say), so it's taken and dropped, as `steering` drops it.
    pub fn take_steering(&self) -> Vec<UserMessage> {
        std::mem::take(&mut self.lock().steer).into_iter().filter(|message| !message.is_empty()).collect()
    }

    // Whether any non-empty steering message is queued right now (without draining it).
    pub fn has_steering(&self) -> bool {
        self.lock().steer.iter().any(|message| !message.is_empty())
    }

    // Steering taken and not delivered, put back ahead of what's queued, in order.
    pub fn steer_first(&self, messages: Vec<UserMessage>) {
        self.lock().steer.splice(0..0, messages);
    }

    // Look at what's queued again, as a new message would have it looked at.
    pub fn wake(&self) {
        self.0.1.notify_one();
    }

    // Wakes when a message is queued (or was since the last wake).
    pub async fn queued_more(&self) {
        self.0.1.notified().await;
    }

    // A message for after the running turn; an empty wake as `steer` takes one.
    pub fn follow_up(&self, message: UserMessage) {
        let mut inbox = self.lock();
        if !(message.is_empty() && inbox.follow_up.iter().any(UserMessage::is_empty)) { inbox.follow_up.push(message); }
        drop(inbox);
        self.0.1.notify_one();
    }

    pub fn set_steering_mode(&self, mode: &str) {
        self.lock().steering_all = mode == "all";
    }

    pub fn set_follow_up_mode(&self, mode: &str) {
        self.lock().follow_up_all = mode == "all";
    }

    // Put in (Some) or take out (None) a /fast for the run's next request. Output: what was there.
    pub fn swap_fast(&self, on: Option<bool>) -> Option<bool> {
        std::mem::replace(&mut self.lock().fast, on)
    }

    // Put in or take out a thinking level for the run's next request.
    pub fn swap_thinking(&self, level: Option<String>) -> Option<String> {
        std::mem::replace(&mut self.lock().thinking, level)
    }

    // What's queued and not sent yet: steering, then follow-ups. A wake is no message, so it isn't
    // listed (a window would draw it as a blank row) and doesn't count toward MAX_QUEUED.
    pub fn queued(&self) -> (Vec<String>, Vec<String>) {
        let inbox = self.lock();
        let texts = |queue: &Vec<UserMessage>| queue.iter().filter(|message| !message.is_empty()).map(|message| message.content.text()).collect();
        (texts(&inbox.steer), texts(&inbox.follow_up))
    }

    // Take back everything queued (pi's clear_queue), e.g. to put it back in the editor on abort.
    pub fn clear(&self) -> (Vec<UserMessage>, Vec<UserMessage>) {
        let mut inbox = self.lock();
        (std::mem::take(&mut inbox.steer), std::mem::take(&mut inbox.follow_up))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inbox> {
        self.0.0.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

fn dequeue(queue: &mut Vec<UserMessage>, all: bool) -> Vec<UserMessage> {
    let count = if all { queue.len() } else { queue.len().min(1) };
    queue.drain(..count).collect()
}

// A stream event in pi's json form (json-event.ts:16-35): its type and content index, the delta or
// finished block, and a tool call's id and name on its start.
fn stream_event_json(event: &StreamEvent) -> Option<Value> {
    Some(match event {
        StreamEvent::Start | StreamEvent::ExternalStart { .. } | StreamEvent::ExternalUpdate { .. } | StreamEvent::ExternalStep { .. } | StreamEvent::ExternalSteered | StreamEvent::AcpNote(_) => return None,
        StreamEvent::TextStart { index } => json!({"type": "text_start", "contentIndex": index}),
        StreamEvent::TextDelta { index, delta } => json!({"type": "text_delta", "contentIndex": index, "delta": delta}),
        StreamEvent::TextEnd { index, content } => json!({"type": "text_end", "contentIndex": index, "content": content}),
        StreamEvent::ThinkingStart { index } => json!({"type": "thinking_start", "contentIndex": index}),
        StreamEvent::ThinkingDelta { index, delta } => json!({"type": "thinking_delta", "contentIndex": index, "delta": delta}),
        StreamEvent::ThinkingEnd { index, content } => json!({"type": "thinking_end", "contentIndex": index, "content": content}),
        StreamEvent::ToolCallStart { index, id, name } => json!({"type": "toolcall_start", "contentIndex": index, "id": id, "toolName": name}),
        StreamEvent::ToolCallDelta { index, delta } => json!({"type": "toolcall_delta", "contentIndex": index, "delta": delta}),
        StreamEvent::ToolCallEnd { index, tool_call } => json!({"type": "toolcall_end", "contentIndex": index, "toolCall": tool_call}),
    })
}

// A tool's outcome as pi's AgentToolResult: content and details, details `{}` for a failure.
fn result_json(content: &[Content], details: &Option<Value>) -> Value {
    let mut result = Map::new();
    result.insert("content".into(), serde_json::to_value(content).unwrap_or_default());
    if let Some(details) = details {
        result.insert("details".into(), details.clone());
    }
    Value::Object(result)
}

// Everything the agent runs with.
pub struct AgentConfig {
    pub model: Model,
    pub registry: ModelRegistry,
    pub credentials: CredentialPaths,
    pub thinking_level: String,
    pub tools: Vec<Arc<dyn Tool>>,
    pub tool_shared: Arc<ToolShared>,
    pub cwd: PathBuf,
    // The system prompt as sections (prompt.rs).
    pub sections: IndexMap<String, String>,
    // Whether the prompt carries the session's AGENTS.md files (--no-context-files turns them off);
    // they're looked at before each run, for an edit (prompt_update).
    pub context_files: bool,
    pub recent_ledger: String,
    pub retry: RetrySettings,
    // When to compact, resolved for this model.
    pub compaction: CompactionSettings,
    // Per-turn context meter and editable context toggles.
    pub context: ContextSettings,
    // How Codex requests travel (config.rs transport).
    pub transport: String,
    // Background jobs' finish messages.
    pub notices: mpsc::UnboundedReceiver<CustomMessage>,
    pub interaction: Option<provider::Interact>,
    pub interactive: bool,
    pub elicitation: bool,
    pub yolo: bool,
    // Print and json mode: hold the run open while a background job runs, so its finish message
    // becomes a turn before the process exits.
    pub hold_for_jobs: bool,
    // Where the session's project ledger is (manager.rs project_home): once the session has
    // appended to it, its compactions add the ledger's newest entries.
    pub ledger_home: PathBuf,
    // The session's socket, which its runtime listens on (runtime.rs).
    pub claim: Option<crate::runtime::Claim>,
}

// Maximum new context growth (`(now - snapshot) / threshold`) tolerated before a `curate-bg`
// draft is treated as stale. When `curate-bg` runs while the user reads/types, drift is 0 and
// it commits instantaneously; when large tool turns pile on mid-flight (>15% drift), discard the
// stale draft instead of busting cache while leaving a giant unpruned tail behind.
const BG_CURATE_MAX_DRIFT_SHARE: f64 = 0.15;

struct BackgroundPrune {
    generation: u64,
    model_key: String,
    snapshot_tokens: u64,
    model_requested: bool,
    groups: Vec<crate::prune::TurnGroup>,
    candidates: Vec<crate::prune::Candidate>,
    cancel: CancellationToken,
    receiver: Option<tokio::sync::oneshot::Receiver<AssistantMessage>>,
    finished: Option<Result<crate::prune::PlannedBatch, String>>,
    _task: tokio::task::JoinHandle<()>,
}

impl Drop for BackgroundPrune {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

#[derive(Default)]
struct PruneState {
    generation: u64,
    active: Option<BackgroundPrune>,
    retired: Vec<BackgroundPrune>,
    last_attempted_gen: Option<u64>,
    last_attempted_eligible_tokens: u64,
}

pub struct Agent {
    pub session: Session,
    pub(crate) pending_plugins: Option<tools::plugin::Discovery>,
    config: AgentConfig,
    ownership: Option<std::sync::Weak<crate::runtime::Ownership>>,
    emit: EventSink,
    gate: Option<Gate>,
    // Whether the gate lets every call with no question of its own through without asking anyone:
    // a python cell's calls then don't wait on this loop for it (tools/python.rs).
    gate_passes_unasked: bool,
    // Cancelled when the user aborts; each run gets a fresh one, which the handle then holds.
    cancel: CancellationToken,
    handle: Handle,
    // The retry in progress: attempts made so far.
    retry_attempt: u32,
    // Whether this prompt already compacted and asked again after an overflow; a second overflow
    // then fails instead of looping (agent-session.ts _overflowRecoveryAttempted).
    overflow_recovery_attempted: bool,
    // Background job messages kept for the next prompt instead of starting a turn of their own.
    // The loop guard's count of the same tool call made back to back: the call, and how many times.
    repeated_call: (String, u32),
    // When the model was last told the machine is overused (machine.rs).
    machine_noted: Option<std::time::Instant>,
    // Tier 1 keep-by-default background curation state.
    prune: PruneState,
}

// The loop guards. A response whose last LOOP_WINDOW
// bytes are one unit of at most LOOP_UNIT_MAX bytes over and over is stuck: hy4-preview streamed one
// placeholder token for ten minutes (sweep, 2026-10-30). Eight thousand bytes of one short unit
// is far past any table rule or run of digits a real answer has; it's checked each time another
// LOOP_CHECK_EVERY bytes have streamed. And the same tool call (tool and arguments) made
// REPEATED_CALL_LIMIT times back to back with the same result ends the run: a model that hasn't
// changed its call after five identical results won't on the sixth. A call whose result changes
// (a poll, a queue worked through) is making progress and goes on.
const LOOP_WINDOW: usize = 8000;
const LOOP_UNIT_MAX: usize = 50;
const LOOP_CHECK_EVERY: usize = 500;
const REPEATED_CALL_LIMIT: u32 = 5;
// Eligible tool-result token growth (as a share of the prune threshold) required before retrying
// curation within the same session generation after an insufficient or previous attempt.
const PRUNE_RETRY_GROWTH_SHARE: f64 = 0.15;
pub const LOOP_NOTE_TYPE: &str = "piccosta-loop-guard";
// How long a message waits in a session's queue for a turn before it's dropped, unless
// `service.queueDays` says otherwise: a week (the costa-fabric manager for Jack, 2026-11-23: he's
// away for weeks and a session can sit unread that long), so a queue still empties (ontology B2). A dropped one's notice quotes the
// start of its first line, this many characters.
const QUEUE_DAYS: u64 = 7;
const DAY_MS: u64 = 24 * 60 * 60 * 1000;
const EXPIRED_CHARS: usize = 80;

// The oldest a queued message may be (epoch ms) and the days that makes: `service.queueDays`, else
// QUEUE_DAYS.
pub(crate) fn queue_deadline() -> (u64, i64) {
    let days = crate::config::Settings::load(&crate::config::agent_dir(), None).get("service.queueDays").and_then(Value::as_u64).unwrap_or(QUEUE_DAYS);
    (days, clock::now_ms().saturating_sub(i64::try_from(days.saturating_mul(DAY_MS)).unwrap_or(i64::MAX)))
}

// What a drop of `session`'s queue past its deadline says (session.rs DROPPED_TYPE): the entries
// that go, and a notice quoting each one's first line. None when nothing has waited that long.
// Shared by a runtime (Agent::expire_queue) and the host's sweep of sessions nothing runs
// (runtime.rs expire_unrun).
pub(crate) fn expired(session: &Session) -> Option<Value> {
    let (days, oldest) = queue_deadline();
    let (entries, quoted): (Vec<String>, Vec<String>) = session.queued_entries().into_iter().filter_map(|(id, messages)| match messages.first() {
        Some(AgentMessage::User(user)) if user.timestamp < oldest => Some((id, user.content.text().lines().next().unwrap_or_default().chars().take(EXPIRED_CHARS).collect())),
        _ => None,
    }).unzip();
    if entries.is_empty() { return None; }
    let text = format!("{} message{} queued more than {days} days ago went without a turn: {}", entries.len(), if entries.len() == 1 { "" } else { "s" }, quoted.join(" · "));
    Some(json!({"entries": entries, "text": text}))
}

// The unit `text` ends in when its last LOOP_WINDOW bytes are that unit over and over.
fn looping(text: &str) -> Option<String> {
    let tail = text.as_bytes().get(text.len().checked_sub(LOOP_WINDOW)?..)?;
    let unit = (1..=LOOP_UNIT_MAX).find(|&unit| tail[unit..].iter().zip(tail).all(|(later, earlier)| later == earlier))?;
    Some(String::from_utf8_lossy(&tail[tail.len() - unit..]).into_owned())
}

// The session entry /fast writes, {"on": true or false}. A session without one runs at its model's
// own serviceTier from models.json.
pub const FAST_TYPE: &str = "piccosta-fast";

// How far into its prompt cache's life an idle session compacts: Claude Code 2.1.319's
// lastActivityAt + (expiresAt - lastActivityAt) * 0.9, 54 minutes of an hour.
const IDLE_SHARE: f64 = 0.9;
// How long idle compaction's request may take to go out once it's decided on: a terminal UI draws on
// the sessions' thread, and a debug build drawing a 450 KB transcript held the request back 3.2 to
// 3.6 s (2026-11-08). Closer than this to the cache's expiry, it doesn't run.
const IDLE_SEND_MS: i64 = 5_000;

// The service tier `model`'s requests ask for in `session`: /fast's last choice there, on a model
// that offers fast mode, else the model's own.
pub fn service_tier(session: &Session, model: &Model) -> Option<String> {
    let offered = provider::FAST_APIS.contains(&model.api.as_str());
    let chosen = session.path_to_leaf().into_iter().rev().filter(|_| offered).find_map(|entry| match entry {
        SessionEntry::Custom { custom_type, data: Some(data), .. } if custom_type == FAST_TYPE => data["on"].as_bool(),
        _ => None,
    });
    chosen.map_or_else(|| model.service_tier.clone(), |on| on.then(|| provider::FAST_TIER.to_string()))
}

struct ToolRun {
    index: usize,
    call_id: String,
    name: String,
    output: Result<tools::ToolOutput, String>,
    // How long the tool ran; None for a call that never started (pi leaves durationMs out then).
    duration_ms: Option<u64>,
}

// Companion voice notice emitted right after a queued voice user message when draining or staging
// rotation, stamped with `<steer_id>:voice-notice` so ACP deduplication stays invariant to
// regenerated timestamps.
pub(crate) fn queued_voice_notice(message: &AgentMessage) -> Option<AgentMessage> {
    let AgentMessage::User(user) = message else { return None };
    user.voice.as_deref().map(|delivery| {
        let mut note = crate::voice::notice(delivery);
        note.steer_id = user.steer_id.as_ref().map(|id| format!("{id}:voice-notice"));
        AgentMessage::Custom(note)
    })
}

impl Agent {
    // Input: the session, what to run with, and where events go. Records the model and thinking
    // level on the session where they differ from what it last had (sdk.ts:253-278, 449-452).
    pub fn new(mut session: Session, config: AgentConfig, emit: EventSink) -> std::io::Result<Agent> {
        let (model, thinking_level) = session.state();
        let has_thinking_entry = session.path_to_leaf().iter().any(|entry| matches!(entry, SessionEntry::ThinkingLevelChange { .. }));
        if model.as_ref() != Some(&(config.model.provider.clone(), config.model.id.clone())) {
            let base = session.next_base();
            session.append(SessionEntry::ModelChange { base, provider: config.model.provider.clone(), model_id: config.model.id.clone() })?;
        }
        let level = provider::clamp_thinking_level(&config.model, &config.thinking_level).to_string();
        if !has_thinking_entry || thinking_level != level {
            let base = session.next_base();
            session.append(SessionEntry::ThinkingLevelChange { base, thinking_level: level.clone() })?;
        }
        let mut config = AgentConfig { thinking_level: level, ..config };
        config.model.service_tier = service_tier(&session, &config.model);
        let handle = Handle::default();
        let cancel = handle.lock().cancel.clone();
        let ownership = config.claim.as_ref().map(crate::runtime::Claim::ownership);
        Ok(Agent { session, pending_plugins: None, config, ownership, emit, gate: None, gate_passes_unasked: false, cancel, handle, retry_attempt: 0, overflow_recovery_attempted: false, repeated_call: (String::new(), 0), machine_noted: None, prune: PruneState::default() })
    }

    // The controls for this agent's runs (abort on Ctrl-C or Escape, queued messages).
    pub fn handle(&self) -> Handle {
        self.handle.clone()
    }

    // Have `watch` see every event before whoever the events go to (the runtime's turn ends).
    pub fn tap(&mut self, mut watch: impl FnMut(&Event) + Send + 'static) {
        let mut emit = std::mem::replace(&mut self.emit, Box::new(|_| {}));
        self.emit = Box::new(move |event| {
            watch(event);
            emit(event);
        });
    }

    pub fn take_claim(&mut self) -> Option<crate::runtime::Claim> {
        self.config.claim.take()
    }

    // A fresh cancel token for the run about to start, the one the handle aborts.
    fn fresh_cancel(&mut self) {
        self.cancel = CancellationToken::new();
        self.handle.lock().cancel = self.cancel.clone();
    }

    pub(crate) fn tools(&self) -> &[Arc<dyn Tool>] { &self.config.tools }
    pub(crate) fn tool_shared(&self) -> &Arc<tools::ToolShared> { &self.config.tool_shared }
    pub(crate) fn install_tools(&mut self, tools: Vec<Arc<dyn Tool>>, sections: IndexMap<String, String>) {
        self.config.tools = tools;
        self.config.sections = sections;
    }

    pub fn model(&self) -> &Model {
        &self.config.model
    }

    // Whether the last run was stopped by the user.
    pub fn aborted(&self) -> bool {
        self.cancel.is_cancelled()
    }

    pub fn thinking_level(&self) -> &str {
        &self.config.thinking_level
    }

    // Switch models for the next request. The prompt sections and compaction settings depend on
    // the model, so the caller resolves them again; the thinking level is clamped to the new
    // model. The session records both changes. Picking the model the session is already on records
    // nothing: a model change lets the prompt be brought up to date, which rewrites the cache, and a
    // frontend that sets the model it's already on after each run left a model change after every
    // answer in real sessions (2026-11-01).
    pub fn set_model(&mut self, model: Model, registry: ModelRegistry, sections: IndexMap<String, String>, compaction: CompactionSettings) -> std::io::Result<()> {
        if (&model.provider, &model.id) != (&self.config.model.provider, &self.config.model.id) {
            let base = self.session.next_base();
            self.session.append(SessionEntry::ModelChange { base, provider: model.provider.clone(), model_id: model.id.clone() })?;
        }
        self.config.model = Model { service_tier: service_tier(&self.session, &model), ..model };
        // A provider added since this session opened must bring its credential settings too.
        self.config.registry = registry;
        self.config.sections = sections;
        // The new model's compaction numbers, with the session's on/off kept (/autocompact).
        self.config.compaction = CompactionSettings { enabled: self.config.compaction.enabled, ..compaction };
        self.reset_prune();
        let level = self.config.thinking_level.clone();
        self.set_thinking_level(&level)
    }

    // A thinking level for the next request, clamped to what the model supports. Recorded only
    // when it changes.
    pub fn set_thinking_level(&mut self, level: &str) -> std::io::Result<()> {
        let level = provider::clamp_thinking_level(&self.config.model, level).to_string();
        if level != self.config.thinking_level {
            let base = self.session.next_base();
            self.session.append(SessionEntry::ThinkingLevelChange { base, thinking_level: level.clone() })?;
            self.config.thinking_level = level;
        }
        Ok(())
    }

    // Fast mode on or off from the next request on, on the APIs that offer it, kept in the session.
    pub fn set_fast(&mut self, on: bool) -> Result<(), String> {
        if !provider::FAST_APIS.contains(&self.config.model.api.as_str()) {
            return Err(format!("fast mode isn't offered on {}", self.config.model.provider));
        }
        self.session.append_custom(FAST_TYPE, Some(json!({"on": on}))).map_err(|error| format!("could not write the session: {error}"))?;
        self.config.model.service_tier = service_tier(&self.session, &self.config.model);
        Ok(())
    }

    pub fn auto_compaction(&self) -> bool {
        self.config.compaction.enabled
    }

    // Turn automatic compaction or retries on or off for this session (pi's set_auto_compaction,
    // set_auto_retry).
    pub fn set_auto_compaction(&mut self, enabled: bool) {
        self.config.compaction.enabled = enabled;
    }

    pub fn set_auto_retry(&mut self, enabled: bool) {
        self.config.retry.enabled = enabled;
    }

    pub fn set_retry(&mut self, retry: crate::config::RetrySettings) {
        self.config.retry = retry;
    }

    // Name the session (pi's set_session_name), as a session_info entry.
    pub fn set_name(&mut self, name: &str) -> std::io::Result<()> {
        let base = self.session.next_base();
        self.session.append(SessionEntry::SessionInfo { base, name: Some(name.to_string()) }).map(|_| ())
    }

    // Compact now, as the user asked, with their instructions for the summary. As in pi
    // (agent-session.ts compact), compaction_start always comes and a session with nothing to cut
    // gets a compaction_end that says why. Output: an error only when the session can't be
    // written; the outcome is in the compaction_end event.
    pub async fn compact(&mut self, instructions: Option<&str>) -> Result<(), String> {
        self.fresh_cancel();
        if self.config.model.api == provider::acp_client::API {
            (self.emit)(&Event::CompactionStart { reason: Reason::Manual });
            (self.emit)(&Event::CompactionEnd {
                reason: Reason::Manual,
                result: None,
                aborted: false,
                will_retry: false,
                error_message: Some("Compaction failed: live ACP summarization is disabled to prevent prompt leaks into chat.".into()),
            });
            return Ok(());
        }
        if self.config.model.api == provider::agy::API {
            return self.run_agy_compaction(Reason::Manual, instructions).await;
        }
        if compaction::prepare(&self.session, self.config.compaction).is_none() {
            let already = matches!(self.session.path_to_leaf().last(), Some(SessionEntry::Compaction { .. }));
            let why = if already { "Already compacted" } else { "Nothing to compact (session too small)" };
            (self.emit)(&Event::CompactionStart { reason: Reason::Manual });
            (self.emit)(&Event::CompactionEnd { reason: Reason::Manual, result: None, aborted: false, will_retry: false, error_message: Some(format!("Compaction failed: {why}")) });
            return Ok(());
        }
        self.run_auto_compaction(Reason::Manual, false, instructions).await.map(drop)
    }

    // The external context can fill up in a single tool-heavy turn. If the local keep
    // budget covers the whole transcript, let prepare pick its last valid cut instead.
    async fn run_agy_compaction(&mut self, reason: Reason, instructions: Option<&str>) -> Result<(), String> {
        (self.emit)(&Event::CompactionStart { reason });
        let Some(mut preparation) = compaction::prepare(&self.session, self.config.compaction).or_else(|| {
            compaction::prepare(&self.session, CompactionSettings { keep_recent_tokens: 0, ..self.config.compaction })
        }) else {
            (self.emit)(&Event::CompactionEnd { reason, result: None, aborted: false, will_retry: false,
                error_message: Some("Nothing to compact before the cut".into()) });
            return Ok(());
        };
        let reported_used = self
            .session
            .projection()
            .iter()
            .rev()
            .find_map(|entry| {
                entry.messages.iter().rev().find_map(|message| match message {
                    AgentMessage::Assistant(reply) if reply.api == provider::agy::API => {
                        reply.usage.reported.as_ref()?.get("used")?.as_u64()
                    }
                    _ => None,
                })
            })
            .unwrap_or(0);
        preparation.tokens_before = preparation.tokens_before.max(reported_used);

        let keeps_ledger = crate::manager::keeps_ledger(&self.session);
        let pinning = pintask::enabled() || keeps_ledger;
        let previous_status = if pinning { pintask::strip_previous_block(&mut preparation, &self.session.path_to_leaf()) } else { "none" };

        self.apply_pending_settings();
        let raw_messages: Vec<_> = preparation.messages_to_summarize.iter().chain(&preparation.turn_prefix_messages).cloned().collect();
        let source_dates = compaction::source_dates(&self.session, &raw_messages);
        let summary_prompt = compaction::acp_summary_prompt(instructions, &source_dates);
        let model_messages = crate::message::to_model_messages(&raw_messages, self.session.header().notice_token.as_deref());
        let current_model_messages = crate::message::to_model_messages(&self.session.context().messages, self.session.header().notice_token.as_deref());
        let cancel = self.cancel.child_token();
        let session = self.request_session();
        let credential = auth::credential_for(&self.config.model.provider, self.config.registry.provider_config(&self.config.model.provider), &self.config.credentials).await;
        let outcome = match credential {
            Err(error) => Err(error),
            Ok(credential) => {
                let req = Self::request(&self.config, &session, &model_messages, &credential, cancel.clone(), self.ownership.clone());
                let response = if reason == Reason::Threshold {
                    let inbox = self.handle.clone();
                    let summarize_cancel = cancel.clone();
                    let fut = provider::agy::summarize(&req, &current_model_messages, preparation.previous_summary.as_deref(), &summary_prompt);
                    tokio::pin!(fut);
                    loop {
                        tokio::select! {
                            biased;
                            res = &mut fut => break res,
                            () = inbox.queued_more() => {
                                if inbox.has_steering() {
                                    summarize_cancel.cancel();
                                }
                            }
                        }
                    }
                } else {
                    provider::agy::summarize(&req, &current_model_messages, preparation.previous_summary.as_deref(), &summary_prompt).await
                };
                response.and_then(|reply| compaction::accept_summary(&preparation, reply))
            }
        };

        let summary = match outcome {
            Ok(summary) if !cancel.is_cancelled() => summary,
            outcome => {
                let aborted = cancel.is_cancelled();
                let error_message = match outcome {
                    Err(error) if !aborted => Some(match reason {
                        Reason::Manual => format!("Compaction failed: {error}"),
                        _ => format!("Auto-compaction failed: {error}"),
                    }),
                    _ => None,
                };
                (self.emit)(&Event::CompactionEnd { reason, result: None, aborted, will_retry: false, error_message });
                return Ok(());
            }
        };

        let write_error = |error: std::io::Error| format!("Could not write the session: {error}");
        let ledger = if self.config.context_files { crate::manager::ledger_view(&self.config.ledger_home) } else { String::new() };
        let pin = pinning.then(|| pintask::pin(&self.session.path_to_leaf(), &preparation, reason, &summary.summary, previous_status, &ledger));
        let stored_summary = format!("{}{}", summary.summary, pin.as_ref().map_or("", |pin| pin.block.as_str()));
        // Stage the agy rotation write-ahead (preserving old `conversation_id`/`prints` beside
        // `pending_rotation { compaction_id }`) BEFORE appending the compaction entry. A crash or
        // write failure before `append_compaction` reconciles back to the old remote automatically;
        // a crash after `append_compaction` rolls forward to the new seed automatically.
        let compaction_base = self.session.next_base();
        let preview_messages = self.session.context_after_compaction(compaction_base.clone(), stored_summary.clone(), summary.first_kept_entry_id.clone(), summary.tokens_before);
        let preview_model_messages = crate::message::to_model_messages(&preview_messages, self.session.header().notice_token.as_deref());
        // context_after_compaction projects the synthetic summary first, then the kept entries.
        let seed = provider::agy::rotation_seed(&self.session, &stored_summary, &preview_model_messages[1..]);
        let fail = |emit: &mut EventSink, error: String| -> Result<(), String> {
            emit(&Event::CompactionEnd { reason, result: None, aborted: false, will_retry: false, error_message: Some(error.clone()) });
            Err(error)
        };
        let staged = match provider::agy::stage_rotate(&self.session, compaction_base.id.clone(), &preview_model_messages, seed).await {
            Ok(staged) => staged,
            Err(error) => return fail(&mut self.emit, format!("Could not stage agy rotation: {error}")),
        };
        let compaction_id = match self
            .session
            .append_compaction_with_base(
                compaction_base,
                stored_summary.clone(),
                summary.first_kept_entry_id.clone(),
                summary.tokens_before,
                Some(summary.details.clone()),
                Some(false),
                Some(summary.usage.clone()),
            )
            .map_err(write_error)
        {
            Ok(id) => id,
            Err(error) => {
                if let Err(rollback) = staged.rollback() { return fail(&mut self.emit, format!("{error}; rollback: {rollback}")); }
                return fail(&mut self.emit, error);
            }
        };
        if let Err(error) = self.session.sync().map_err(write_error) {
            // The compaction entry is already indexed and may remain on disk; keep `pending_rotation`
            // intact and drop the old live connection so the next turn reconciles after syncing.
            drop(staged);
            provider::agy::close_async(self.session.id()).await;
            return fail(&mut self.emit, error);
        }
        if let Err(error) = staged.commit().await { return fail(&mut self.emit, error); }
        self.reset_prune();
        let post_messages = self.session.context().messages;
        if let Some(system) = self.prompt_update().await {
            let message = AgentMessage::System(system);
            (self.emit)(&Event::MessageStart { message: message.clone() });
            (self.emit)(&Event::MessageEnd { message: message.clone() });
            if let Err(error) = self.session.append_message(message).map_err(write_error) {
                return fail(&mut self.emit, error);
            }
        }
        if let Some(pin) = &pin {
            let stats_id = match self.session.append_custom(pintask::STATS_ENTRY, Some(pin.stats(&compaction_id))).map_err(write_error) {
                Ok(id) => id,
                Err(error) => return fail(&mut self.emit, error),
            };
            if let Some(entry) = self.session.entry(&stats_id).cloned() {
                (self.emit)(&Event::EntryAppended { entry });
            }
        }

        let estimated_tokens_after: u64 = post_messages.iter().map(compaction::estimate_tokens).sum();
        let result = json!({
            "summary": stored_summary,
            "firstKeptEntryId": summary.first_kept_entry_id,
            "tokensBefore": summary.tokens_before,
            "estimatedTokensAfter": estimated_tokens_after,
            "usage": summary.usage,
            "details": summary.details,
        });
        (self.emit)(&Event::CompactionEnd { reason, result: Some(result), aborted: false, will_retry: false, error_message: None });
        Ok(())
    }

    // The prompt the session runs with is built once and kept in it, as its system message, so
    // every request repeats it byte for byte: any change to it rewrites the provider's whole prompt
    // cache (a new build's wording did that to every running session on its next turn, 11.9M tokens
    // written in a day, 2026-11-01). It's built again only when what it's made from changes: the
    // session has none yet; it was compacted or put on another model with no assistant reply since
    // (the first request already checks it, even when identical); or its AGENTS.md files now differ,
    // compared file text to file text (prompt::instructions), so piccosta's wording around them doesn't
    // count. Until then a new build's wording, a tool's description or a changed scale wait.
    // Output: the system message to add, None when nothing differs.
    async fn prompt_update(&mut self) -> Option<SystemMessage> {
        let event = self.session.path_to_leaf().into_iter().rev().find_map(|entry| match entry {
            SessionEntry::Message { message: AgentMessage::System(_) | AgentMessage::Assistant(_), .. } => Some(false),
            SessionEntry::Compaction { .. }
            | SessionEntry::ModelChange { .. }
            | SessionEntry::ContextEdit { .. } => Some(true),
            SessionEntry::Custom { custom_type, .. } if custom_type == crate::prune::RECORD_TYPE => Some(true),
            _ => None,
        });
        let mut context_messages = self.session.context().messages;
        self.clear_edited_usage(&mut context_messages);
        let messages = crate::message::to_model_messages(&context_messages, self.session.header().notice_token.as_deref());
        let current = transcript::current_system_message(&messages);
        let missing_prompt = current.is_none();
        // Copies and reopenings keep the prompt's namespace, so ordinary deliveries leave this
        // equal. Reconcile only a missing or obsolete notice rule.
        let notice_changed = current.as_ref().and_then(|system| system.sections.as_ref()?.get("notice_provenance")?.as_ref()) != self.config.sections.get("notice_provenance");
        let held_direction = current.as_ref().and_then(|system| system.sections.as_ref()?.get("project_direction")?.clone());
        let held_recent = current.as_ref().and_then(|system| system.sections.as_ref()?.get("project_recent")?.clone());
        let held = current.as_ref().and_then(|system| system.sections.as_ref()?.get("project_context")?.as_deref());
        let held_rules = current.as_ref().and_then(|system| system.sections.as_ref()?.get("rules")?.as_deref()).unwrap_or("");
        let held_tools = current.as_ref().and_then(|system| system.sections.as_ref()?.get("tools")?.as_deref()).unwrap_or("");
        // One-time refresh for live sessions frozen on pre-fix prompts: a `$HOME/ledger.md`
        // climbed out of a repo, the old ambiguous plans/notes rule, or the 6-word ledger stub.
        let home_ledger = std::env::var_os("HOME")
            .map(std::path::PathBuf::from)
            .filter(|home| home != &self.config.cwd)
            .map(|home| home.join(&self.config.recent_ledger));
        let stale_home_recent = home_ledger.as_ref().is_some_and(|path| {
            held_recent.as_deref().is_some_and(|recent| recent.contains(&path.display().to_string()))
        });
        let stale_harness_prompt = held_rules.contains("Do not create unrequested notes, reports or plans")
            || held_rules.contains("Don't create documents (notes, reports, plans, summaries)")
            || (held_tools.contains("- ledger: the project's ledger and desktop notifications")
                && !held_tools.contains("survive compaction"));
        let boundary = missing_prompt || event.is_none_or(|event| event) || stale_home_recent || stale_harness_prompt;
        let now = if self.config.context_files { crate::prompt::context_now(&self.config.cwd, &crate::config::agent_dir()) } else { Some(None) };
        // An edit is a file whose text the prompt doesn't hold yet. One gone from the list (removed,
        // or a second link to a file already there) waits for the next compaction, which builds the
        // prompt again anyway, rather than rewriting the cache now.
        let edited = now.as_ref().is_some_and(|project| {
            let held = crate::prompt::instructions(held);
            // Each file's part with its closing tag, so a file cut short isn't found inside the old one.
            crate::prompt::instructions(project.as_deref()).split_inclusive(crate::prompt::FILE_END).any(|file| !held.contains(file))
        });
        // Instruction and notice patches keep both snapshots, including legacy direction, until
        // a boundary. Only then migrate direction away and read the latest project notes.
        let recent = if boundary {
            if self.config.context_files {
                crate::prompt::recent_now(&self.config.cwd, &self.config.recent_ledger, &self.config.ledger_home, held_recent.as_deref()).unwrap_or(held_recent)
            } else { None }
        } else { held_recent };
        crate::prompt::set_section(&mut self.config.sections, "project_direction", if boundary { None } else { held_direction });
        crate::prompt::set_section(&mut self.config.sections, "project_recent", recent);
        if !boundary && !edited && !notice_changed {
            // Typed and spoken inputs on a call need `say` now. Add `say` (and refresh `python` if
            // the cached `python` definition still advertises `def say(` from an older build) so
            // unrelated updates can still wait until the next compaction.
            if provider::is_external_agent(&self.config.model.api) { return None; }
            let held_tools = current.as_ref().and_then(|system| system.tools_added.as_deref()).unwrap_or_default();
            let has_say = held_tools.iter().any(|tool| tool.name == tools::say::NAME);
            let stale_python = held_tools.iter().any(|tool| tool.name == tools::python::NAME && tool.description.contains("def say("));
            if has_say && !stale_python { return None; }
            crate::voice::active_call(&crate::config::agent_dir(), self.session.file())?;
            let mut added = Vec::new();
            if !has_say && let Some(say) = self.config.tools.iter().find(|tool| tool.name() == tools::say::NAME) {
                added.push(say.definition());
            }
            if stale_python && let Some(python) = self.config.tools.iter().find(|tool| tool.name() == tools::python::NAME) {
                added.push(python.definition());
            }
            return (!added.is_empty()).then(|| SystemMessage { content: TextOrBlocks::Text(String::new()), sections: None, tools_added: Some(added), tools_removed: None, timestamp: clock::now_ms() });
        }
        if let Some(project) = now {
            crate::prompt::set_section(&mut self.config.sections, "project_context", project);
        }
        let (cwd, directory) = (self.config.cwd.clone(), self.config.tool_shared.bin_dir.parent()?.to_path_buf());
        let path = tokio::task::spawn_blocking(move || crate::scratchpad::path(&cwd, &directory)).await.ok()?;
        self.config.sections.insert("cwd".into(), crate::prompt::cwd(&self.config.cwd, &path));
        self.prompt_patch()
    }

    // What makes the prompt the session holds the one this build makes now: the sections that
    // differ (None for one that went), the tools added or changed, and the tools gone. None when
    // it's the same.
    fn prompt_patch(&self) -> Option<SystemMessage> {
        let current = transcript::current_system_message(&crate::message::to_model_messages(&self.session.context().messages, self.session.header().notice_token.as_deref()));
        let held: IndexMap<String, Option<String>> = current.as_ref().and_then(|system| system.sections.clone()).unwrap_or_default();
        let held_tools = current.and_then(|system| system.tools_added).unwrap_or_default();
        let tools: Vec<ToolDefinition> = self.config.tools.iter().filter(|_| !provider::is_external_agent(&self.config.model.api)).map(|tool| tool.definition()).collect();
        let mut patch: IndexMap<String, Option<String>> = self.config.sections.iter().filter(|(name, text)| held.get(*name) != Some(&Some((*text).clone()))).map(|(name, text)| (name.clone(), Some(text.clone()))).collect();
        patch.extend(held.keys().filter(|name| !self.config.sections.contains_key(*name)).map(|name| (name.clone(), None)));
        let added: Vec<ToolDefinition> = tools.iter().filter(|tool| !held_tools.contains(tool)).cloned().collect();
        let removed: Vec<ToolReference> = held_tools.iter().filter(|held| !tools.iter().any(|tool| tool.name == held.name)).map(|held| ToolReference { name: held.name.clone() }).collect();
        (!patch.is_empty() || !added.is_empty() || !removed.is_empty()).then(|| SystemMessage {
            content: TextOrBlocks::Text(String::new()),
            sections: (!patch.is_empty()).then_some(patch),
            tools_added: (!added.is_empty()).then_some(added),
            tools_removed: (!removed.is_empty()).then_some(removed),
            timestamp: clock::now_ms(),
        })
    }

    // Append a batch of messages in one session write (rolling back on error) and announce them.
    // The first `queued_count` non-System messages are queued durable entries from `session.queued()`;
    // when `queued_count >= 2`, `Session::append_message_batch` writes a `CONSUMING_TYPE` marker so
    // even a mid-write crash recovers any unlanded tail on reopen.
    fn add_messages_batch(&mut self, messages: Vec<AgentMessage>, queued_count: usize, new_messages: &mut Vec<AgentMessage>) -> Result<(), String> {
        if messages.is_empty() {
            return Ok(());
        }
        let mut expanded = Vec::with_capacity(messages.len());
        let mut queued_seen = 0usize;
        for message in messages {
            let is_queued = !matches!(message, AgentMessage::System(_)) && queued_seen < queued_count;
            if is_queued {
                queued_seen += 1;
            }
            let notice = queued_voice_notice(&message);
            expanded.push((message, is_queued));
            if let Some(notice) = notice {
                expanded.push((notice, false));
            }
        }
        self.session
            .append_message_batch(&expanded)
            .map_err(|error| format!("Could not write the session: {error}"))?;
        for (message, _) in expanded {
            if matches!(message, AgentMessage::User(_)) {
                self.overflow_recovery_attempted = false;
            }
            (self.emit)(&Event::MessageStart { message: message.clone() });
            (self.emit)(&Event::MessageEnd { message: message.clone() });
            new_messages.push(message);
        }
        Ok(())
    }

    // Add a message to the session and announce it. Custom messages are their own entry type.
    fn add_message(&mut self, message: AgentMessage, new_messages: &mut Vec<AgentMessage>) -> Result<String, String> {
        // A message from the user starts fresh overflow recovery and may carry a quick receipt.
        let notice = if let AgentMessage::User(user) = &message {
            self.overflow_recovery_attempted = false;
            user.voice.as_deref().map(crate::voice::notice)
        } else { None };
        let id = match &message {
            AgentMessage::Custom(custom) => self.session.append_custom_message(custom),
            _ => self.session.append_message(message.clone()),
        }
        .map_err(|error| format!("Could not write the session: {error}"))?;
        // Announce only an entry that was saved. A timer's delivery answer uses this same point,
        // so a failed ordinary append cannot leave a phantom receipt or a queued timer behind.
        (self.emit)(&Event::MessageStart { message: message.clone() });
        (self.emit)(&Event::MessageEnd { message: message.clone() });
        new_messages.push(message);
        if let Some(notice) = notice {
            self.add_message(AgentMessage::Custom(notice), new_messages)?;
        }
        Ok(id)
    }

    // Owner-only audit persistence. Verdict metadata is visible but never model context;
    // advisories are passive context, not queued prompts that could start another turn.
    pub(crate) fn record_custom(&mut self, kind: &str, data: Value) -> Result<(), String> {
        self.record_entry(SessionEntry::Custom { base: self.session.next_base(), custom_type: kind.into(), data: Some(data) })
    }

    pub(crate) fn record_entry(&mut self, entry: SessionEntry) -> Result<(), String> {
        self.session.append(entry.clone()).map_err(|error| error.to_string())?;
        (self.emit)(&Event::EntryAppended { entry });
        Ok(())
    }

    pub(crate) fn record_notice(&mut self, notice: CustomMessage) -> Result<(), String> {
        self.add_message(AgentMessage::Custom(notice), &mut Vec::new()).map(|_| ())
    }

    // Send the user's prompt, with any images (rpc mode's `images`), and run until the model is
    // done (and any retry or background job it waits on). An empty one with none answers only
    // what's queued in the session. Output: an error only when the session can't be written; model
    // failures end up in the session as failed assistant messages, as in pi.
    pub async fn prompt(&mut self, message: UserMessage) -> Result<(), String> {
        // A prompt in a closed session opens it again.
        if let Some(file) = self.session.file() {
            crate::session::set_closed(&crate::config::agent_dir(), file, false);
        }
        self.run_from((!message.is_empty()).then_some(AgentMessage::User(message))).await
    }

    // Input: the gate, and whether it passes every call that has no question of its own unasked
    // (false when that can change while the session runs, as an ACP client's mode can).
    pub fn set_gate(&mut self, gate: Gate, passes_unasked: bool) {
        self.gate = Some(gate);
        self.gate_passes_unasked = passes_unasked;
    }

    pub fn set_interaction(&mut self, interaction: provider::Interact) {
        self.config.interaction = Some(interaction);
        self.config.interactive = true;
    }

    pub fn set_elicitation_support(&mut self, supported: bool) { self.config.elicitation = supported; }

    pub fn unattended_allowed(&self) -> Result<(), String> {
        if self.config.model.interactive_only { Err("This provider permits user-picked interactive sessions only; unattended turns are disabled by interactiveOnly in models.json.".into()) } else { Ok(()) }
    }

    // A background job's finish message, when one comes while nothing runs. A frontend waits on
    // this between prompts and hands what arrives to `take_notice`.
    pub async fn notice(&mut self) -> Option<CustomMessage> {
        self.config.notices.recv().await
    }

    // Releasing an idle runtime must not throw away notices or a prompt it hasn't taken yet.
    pub fn has_pending_work(&self) -> bool {
        let inbox = self.handle.lock();
        !self.config.notices.is_empty() || !self.session.queued().is_empty() || !inbox.steer.is_empty() || !inbox.follow_up.is_empty()
    }

    // Run a turn on a background job's finish message, as longcmd does in pi when the session
    // is idle.
    pub async fn take_notice(&mut self, notice: CustomMessage) -> Result<(), String> {
        if self.config.model.interactive_only { self.hold_notice(notice); return self.unattended_allowed(); }
        self.run_from(Some(AgentMessage::Custom(notice))).await
    }

    // Keep a job's message for the next prompt, which it goes in ahead of: a kill the user asked
    // for (/stop) is news for the model, not a reason to answer.
    pub fn hold_notice(&mut self, notice: CustomMessage) {
        if let Err(error) = self.session.queue_message(AgentMessage::Custom(notice)) {
            eprintln!("piccosta: could not keep a job report: {error}");
        }
    }

    // Drop the messages that have waited in the session's queue longer than `service.queueDays`
    // (B2), saying what went in the same entry (session.rs DROPPED_TYPE), which windows show. Done
    // as a run takes the queue, and between runs on the session host's schedule (service.rs tend),
    // so a message never waits past its deadline for a turn that doesn't come.
    pub(crate) fn expire_queue(&mut self) -> Result<(), String> {
        match expired(&self.session) {
            Some(dropped) => self.record_custom(crate::session::DROPPED_TYPE, dropped),
            None => Ok(()),
        }
    }

    pub fn keep_notices(&mut self) {
        self.config.notices.close();
        while let Ok(notice) = self.config.notices.try_recv() {
            self.hold_notice(notice);
        }
    }

    // A run, starting with the messages queued in the session (sent while nothing ran it, or left
    // by a stop), then `first`.
    async fn run_from(&mut self, first: Option<AgentMessage>) -> Result<(), String> {
        self.expire_queue()?;
        let queued = self.session.queued();
        // Passive news may join the user's next prompt, but cannot start a turn of its own: a run
        // starts for a prompt, or for the person's message waiting in the session (typed at a window).
        let typed = queued.iter().any(|message| matches!(message, AgentMessage::User(user) if matches!(user.origin, crate::message::InputOrigin::Human { .. })));
        if self.config.model.interactive_only && (!self.config.interactive || !(matches!(first, Some(AgentMessage::User(_))) || typed)) {
            return Err("This provider permits user-picked interactive sessions only; unattended and print turns are refused (interactiveOnly in models.json).".into());
        }
        if queued.is_empty() && first.is_none() {
            return Ok(());
        }
        self.fresh_cancel();
        // However the run ends, an error included, it ends settled, so nothing waits on it after it's
        // over (a frontend's working state).
        self.handle.lock().running_api = Some(self.config.model.api.clone());
        let ran = self.turns(queued, first).await;
        self.handle.lock().running_api = None;
        // A job that ended during the run counts no more for a voice call's lulls.
        crate::voice::working(&self.session, &[], self.config.tool_shared.jobs.running_count()).await;
        (self.emit)(&Event::AgentSettled { aborted: ran.as_ref().is_ok_and(|aborted| *aborted) });
        ran.map(drop)
    }

    // The turns of one run (run_from): the queued messages and `first`, then whatever follows them
    // (retries, compaction, job messages, queued follow-ups). Output: whether it was aborted.
    async fn turns(&mut self, queued: Vec<AgentMessage>, first: Option<AgentMessage>) -> Result<bool, String> {
        // Compact first when the last response left the context past the threshold; the new
        // prompt replaces any retry that schedules (agent-session.ts _prepareRun, _startRun).
        if let Some((assistant, entry_id)) = self.last_projected_assistant() {
            self.check_compaction(&assistant, Some(&entry_id), false).await?;
            if self.cancel.is_cancelled() {
                if let Some(message) = first {
                    self.session
                        .queue_message(message)
                        .map_err(|error| format!("Could not keep message after cancelled compaction: {error}"))?;
                }
                return Ok(true);
            }
        }
        let mut starting_queued = queued.len();
        let mut starting = queued;
        starting.extend(first);
        let mut aborted = false;
        loop {
            if let Some(system) = self.prompt_update().await {
                starting.insert(0, AgentMessage::System(system));
            }
            // The end of a run, failed or not, which a Claude query still parked on tool calls
            // doesn't outlive: parked, it lapses with its cache, and a restart can hand it over.
            let outcome = self.run(std::mem::take(&mut starting), std::mem::take(&mut starting_queued)).await;
            provider::claude::end_run(self.session.id());
            let outcome = outcome?;
            crate::scale::after_turn();
            if outcome.aborted {
                aborted = true;
                break;
            }
            if let Some(failed) = outcome.retry {
                if !self.wait_to_retry(&failed).await? {
                    aborted = self.cancel.is_cancelled();
                    break;
                }
                continue;
            }
            if self.handle.draining() {
                break;
            }
            // After the run: compact when the context filled up, and after an overflow ask again
            // on the compacted context (agent-session.ts _handlePostAgentRun).
            if let Some((assistant, entry_id)) = &outcome.last_assistant
                && self.check_compaction(assistant, Some(entry_id), true).await?
            {
                if self.cancel.is_cancelled() {
                    aborted = true;
                    break;
                }
                continue;
            }
            if self.config.model.interactive_only { break; }
            // Durable deliveries queued earlier (e.g. deferred at an ACP turn boundary) must run
            // before any standalone job-finish notice so a non-voice CustomMessage never buries them.
            let durable = self.deliveries()?;
            if !durable.is_empty() {
                starting_queued = durable.len();
                starting.extend(durable);
                continue;
            }
            // A background job's message that came after the last turn starts a turn of its own.
            if let Ok(notice) = self.config.notices.try_recv() {
                starting.push(AgentMessage::Custom(notice));
                continue;
            }
            // What the user queued that no turn took (follow-ups, and steering that came after
            // the last turn) starts the next run.
            let (queued, durable_count) = self.take_queued()?;
            if !queued.is_empty() {
                starting.extend(queued);
                starting_queued = durable_count;
                continue;
            }
            if self.config.hold_for_jobs && self.config.tool_shared.jobs.running_count() > 0 {
                match self.wait_for_job().await? {
                    Some((messages, durable_count)) => {
                        starting.extend(messages);
                        starting_queued = durable_count;
                        continue;
                    }
                    None => {
                        aborted = self.cancel.is_cancelled();
                        break;
                    }
                }
            }
            break;
        }
        Ok(aborted)
    }

    pub(crate) fn receive(&mut self) -> Result<(), String> { crate::runtime::receive(&mut self.session) }

    // Durable deliveries are taken where steering is taken, not held until the whole run ends.
    fn deliveries(&mut self) -> Result<Vec<AgentMessage>, String> {
        self.receive()?;
        Ok(self.session.queued())
    }

    // The next of what's queued (steering first, then follow-ups), as user messages, and said.
    // Returns `(messages, durable_count)` where the first `durable_count` came from `session.queued()`.
    fn take_queued(&mut self) -> Result<(Vec<AgentMessage>, usize), String> {
        let mut messages = self.deliveries()?;
        let durable_count = messages.len();
        let queued = {
            let mut inbox = self.handle.lock();
            if inbox.steer.is_empty() {
                let all = inbox.follow_up_all;
                dequeue(&mut inbox.follow_up, all)
            } else {
                let all = inbox.steering_all;
                dequeue(&mut inbox.steer, all)
            }
        };
        if !queued.is_empty() {
            self.announce_queue();
        }
        messages.extend(queued.into_iter().filter(|message| !message.is_empty()).map(AgentMessage::User));
        Ok((messages, durable_count))
    }

    // Print and json mode with a job still running after the model's last turn: wait for its
    // finish message (longcmd.ts:533-554), or a message queued meanwhile (one sent to its
    // runtime). PICCOSTA_LONGCMD_HOLD_S caps the wait, then the jobs are killed and
    // their messages say why. Output: what starts the next turn, None when the wait was stopped.
    async fn wait_for_job(&mut self) -> Result<Option<(Vec<AgentMessage>, usize)>, String> {
        let shared = self.config.tool_shared.clone();
        let jobs = &shared.jobs;
        let cap = jobs.hold.map(|hold| tokio::time::Instant::now() + hold);
        let mut killed = false;
        let handle = self.handle.clone();
        loop {
            tokio::select! {
                notice = self.config.notices.recv() => match notice {
                    Some(notice) => {
                        let mut messages = self.deliveries()?;
                        let durable_count = messages.len();
                        messages.push(AgentMessage::Custom(notice));
                        return Ok(Some((messages, durable_count)));
                    }
                    None => return Ok(None),
                },
                () = handle.0.1.notified() => {
                    let (queued, durable_count) = self.take_queued()?;
                    if !queued.is_empty() {
                        return Ok(Some((queued, durable_count)));
                    }
                }
                () = self.cancel.cancelled() => return Ok(None),
                () = tokio::time::sleep_until(cap.unwrap_or_else(tokio::time::Instant::now)), if cap.is_some() && !killed => {
                    killed = true;
                    let hold = crate::tools::jobs::seconds_text(jobs.hold.unwrap_or_default());
                    jobs.kill_all(&format!("print mode stopped waiting after {hold}, {}", crate::tools::jobs::HOLD_ENV), false);
                }
            }
        }
    }

    // Before a retry: count it, say so, hide the failed response from context, and wait
    // (agent-session.ts:3787-3827). Output: false when the wait was aborted or attempts ran out.
    async fn wait_to_retry(&mut self, failed: &FailedResponse) -> Result<bool, String> {
        self.retry_attempt += 1;
        let retry = self.config.retry;
        if self.retry_attempt > retry.max_retries {
            (self.emit)(&Event::AutoRetryEnd { success: false, attempt: self.retry_attempt - 1, final_error: Some(failed.error.clone()) });
            self.retry_attempt = 0;
            return Ok(false);
        }
        let delay = retry::delay_ms(retry.base_delay_ms, retry.max_delay_ms, self.retry_attempt);
        (self.emit)(&Event::AutoRetryStart { attempt: self.retry_attempt, max_attempts: retry.max_retries, delay_ms: delay, error_message: failed.error.clone() });
        self.omit_attempt(&failed.entry_id, &failed.message)?;
        tokio::select! {
            () = tokio::time::sleep(Duration::from_millis(delay)) => Ok(true),
            () = self.cancel.cancelled() => {
                (self.emit)(&Event::AutoRetryEnd { success: false, attempt: self.retry_attempt, final_error: Some("Retry cancelled".into()) });
                self.retry_attempt = 0;
                Ok(false)
            }
        }
    }

    // One agent_start..agent_end cycle: the starting messages, then turns until the model stops
    // calling tools and nothing is queued (agent-loop.ts runLoop).
    async fn run(&mut self, starting: Vec<AgentMessage>, starting_queued: usize) -> Result<RunOutcome, String> {
        let mut new_messages = Vec::new();
        let run_started = Instant::now();
        let mut turn_number: u32 = 0;
        self.repeated_call = (String::new(), 0);
        (self.emit)(&Event::AgentStart);
        (self.emit)(&Event::TurnStart);
        self.add_messages_batch(starting, starting_queued, &mut new_messages)?;
        // Explicit ACP request boundary: after the initial inputs are appended, absorb any durable
        // deliveries and eligible steering that arrived while pre-turn compaction ran, so they are
        // framed once in the initial prompt instead of colliding immediately after session setup.
        // Never absorb a durable batch containing non-text blocks (e.g. an image) into an
        // unrelated text turn; leave it untouched in `session.queued()` (voice notices do not
        // advance the queue boundary, so leaving it untouched has no crash window).
        if self.config.model.api == provider::acp_client::API && !self.handle.draining() && !self.cancel.is_cancelled() {
            let has_initial = new_messages.iter().any(|message| !matches!(message, AgentMessage::System(_)));
            let is_text_only = |message: &AgentMessage| match message {
                AgentMessage::User(user) => user.content.clone().into_blocks().iter().all(|block| matches!(block, Content::Text { .. })),
                AgentMessage::Custom(custom) => custom.content.clone().into_blocks().iter().all(|block| matches!(block, Content::Text { .. })),
                _ => true,
            };
            let durable = self.deliveries()?;
            let absorb_durable = !has_initial || durable.iter().all(is_text_only);
            let mut extra = Vec::new();
            let mut extra_queued = 0usize;
            if absorb_durable {
                extra_queued = durable.len();
                extra.extend(durable);
                let steering = self.handle.take_steering();
                let mut keep_steering = Vec::new();
                for user in steering {
                    if user.is_empty() { continue; }
                    let text_only = user.content.clone().into_blocks().iter().all(|block| matches!(block, Content::Text { .. }));
                    if text_only || (!has_initial && extra.is_empty()) {
                        extra.push(AgentMessage::User(user));
                    } else {
                        keep_steering.push(user);
                    }
                }
                if !keep_steering.is_empty() {
                    self.handle.steer_first(keep_steering);
                }
            }
            if !extra.is_empty() {
                self.announce_queue();
                self.add_messages_batch(extra, extra_queued, &mut new_messages)?;
            }
        }
        loop {
            turn_number += 1;
            // Before each response, with all it will carry in the session (the starting messages,
            // steering, job notices): compact if it wouldn't fit (agent-session.ts
            // _compactBeforeNextAssistantResponse).
            self.compact_before_next_response().await?;
            for notice in [crate::voice::missing_notice(&self.session), crate::voice::filled(&self.session)].into_iter().flatten() {
                self.add_message(AgentMessage::Custom(notice), &mut new_messages)?;
            }
            crate::voice::record_stamp(&self.session, &self.config.tool_shared);
            let (assistant, entry_id, mut results) = self.respond(&mut new_messages).await?;
            new_messages.push(AgentMessage::Assistant(assistant.clone()));
            if self.config.model.api == provider::acp_client::API {
                provider::acp_client::checkpoint(&self.session, &assistant)?;
            } else if self.config.model.api == provider::agy::API {
                provider::agy::checkpoint(&self.session, &assistant)?;
            }

            if matches!(assistant.stop_reason, StopReason::Error | StopReason::Aborted) {
                (self.emit)(&Event::TurnEnd { message: AgentMessage::Assistant(assistant.clone()), tool_results: results });
                self.collect_background_prune()?;
                let will_retry = self.will_retry(&assistant);
                (self.emit)(&Event::AgentEnd { messages: new_messages, will_retry, entry_id: entry_id.clone() });
                let aborted = assistant.stop_reason == StopReason::Aborted;
                let retry = will_retry.then(|| FailedResponse {
                    entry_id: entry_id.clone(),
                    error: assistant.error_message.clone().unwrap_or_default(),
                    message: assistant.clone(),
                });
                if !will_retry && !aborted && self.retry_attempt > 0 {
                    (self.emit)(&Event::AutoRetryEnd { success: false, attempt: self.retry_attempt, final_error: assistant.error_message.clone() });
                    self.retry_attempt = 0;
                }
                return Ok(RunOutcome { aborted, retry, last_assistant: Some((assistant, entry_id)) });
            }
            if self.retry_attempt > 0 {
                (self.emit)(&Event::AutoRetryEnd { success: true, attempt: self.retry_attempt, final_error: None });
                self.retry_attempt = 0;
            }

            let has_calls = assistant.content.iter().any(|block| matches!(block, Content::ToolCall { external: false, .. }));
            let mut outcome = String::new();
            if has_calls {
                let mut runs = if assistant.stop_reason == StopReason::Length {
                    self.refuse_truncated_calls(&assistant)
                } else {
                    let context_turn = self.snapshot_context(&entry_id);
                    let runs = self.execute_tools(&assistant, context_turn).await;
                    if context_turn.is_some() {
                        self.append_context_edits(&entry_id)?;
                    }
                    runs
                };
                self.append_web_results()?;
                // What the calls returned, for the loop guard: computed before appending dynamic
                // machine notes or the per-turn meter so changing elapsed/turn counts never mask a loop.
                outcome = runs
                    .iter()
                    .filter_map(|run| match &run.output {
                        Ok(output) => serde_json::to_string(&output.content).ok(),
                        Err(message) => serde_json::to_string(&[Content::text(message.clone())]).ok(),
                    })
                    .collect();
                // An overused machine and the per-turn context meter go on the end of the last
                // successful result, where the model reads them without mutating earlier cached turns.
                if let (Some(note), Some(output)) = (crate::machine::note(&self.config.cwd, &mut self.machine_noted), runs.iter_mut().rev().find_map(|run| run.output.as_mut().ok())) {
                    output.content.push(Content::text(note));
                }
                if self.config.context.meter
                    && !provider::is_external_agent(&self.config.model.api)
                    && let Some(meter) = self.context_meter(turn_number, run_started, &runs)
                    && let Some(output) = runs.iter_mut().rev().find_map(|run| run.output.as_mut().ok())
                {
                    output.content.push(Content::text(meter));
                }
                for run in runs {
                    let message = tool_result_message(run);
                    self.add_message(AgentMessage::ToolResult(message.clone()), &mut new_messages)?;
                    results.push(AgentMessage::ToolResult(message));
                }
            }
            (self.emit)(&Event::TurnEnd { message: AgentMessage::Assistant(assistant.clone()), tool_results: results });
            self.collect_background_prune()?;
            if let Some(focus) = self.config.tool_shared.context.take_compact_request() {
                self.start_background_curate(&assistant, focus, true).await;
            } else {
                self.maybe_start_background_curate(&assistant).await;
            }

            // The call loop guard: the same call with the same result again and again ends the run,
            // with a note to the user and the model saying which.
            for block in &assistant.content {
                if let Content::ToolCall { external: false, name, arguments, .. } = block {
                    let call = format!("{name} {}\n{outcome}", Value::Object(arguments.clone()));
                    self.repeated_call = if self.repeated_call.0 == call { (call, self.repeated_call.1 + 1) } else { (call, 1) };
                }
            }
            if self.repeated_call.1 >= REPEATED_CALL_LIMIT {
                let text = format!("piccosta stopped the run: the same call was made {} times in a row ({}).", self.repeated_call.1, crate::tools::jobs::command_preview(self.repeated_call.0.split('\n').next().unwrap_or_default()));
                let note = CustomMessage { custom_type: LOOP_NOTE_TYPE.into(), origin: InputOrigin::Harness { name: LOOP_NOTE_TYPE.into() }, content: TextOrBlocks::Text(text), display: true, details: None, timestamp: clock::now_ms(), steer_id: None };
                self.add_message(AgentMessage::Custom(note), &mut new_messages)?;
                (self.emit)(&Event::AgentEnd { messages: new_messages, will_retry: false, entry_id: entry_id.clone() });
                return Ok(RunOutcome { aborted: false, retry: None, last_assistant: Some((assistant, entry_id)) });
            }

            let aborted = self.cancel.is_cancelled();
            // Background jobs that finished during the turn, and what the user queued to steer,
            // go into the next one.
            let (steering, steering_queued) = if aborted { (Vec::new(), 0) } else { self.steering()? };
            if aborted || (!has_calls && steering.is_empty()) {
                (self.emit)(&Event::AgentEnd { messages: new_messages, will_retry: false, entry_id: entry_id.clone() });
                return Ok(RunOutcome { aborted, retry: None, last_assistant: Some((assistant, entry_id)) });
            }
            (self.emit)(&Event::TurnStart);
            // What's left queued, just before the queued messages start, where pi says it.
            if steering.iter().any(|message| matches!(message, AgentMessage::User(_))) {
                self.announce_queue();
            }
            self.add_messages_batch(steering, steering_queued, &mut new_messages)?;
        }
    }

    // What steers the next turn: background jobs' finish messages, then the user's steering.
    // Returns `(messages, durable_count)` where the first `durable_count` came from `session.queued()`.
    fn steering(&mut self) -> Result<(Vec<AgentMessage>, usize), String> {
        if self.handle.draining() || self.config.model.interactive_only {
            return Ok((Vec::new(), 0));
        }
        let mut messages = self.deliveries()?;
        let durable_count = messages.len();
        messages.extend(std::iter::from_fn(|| self.config.notices.try_recv().ok()).map(AgentMessage::Custom));
        let steer = {
            let mut inbox = self.handle.lock();
            let all = inbox.steering_all;
            dequeue(&mut inbox.steer, all)
        };
        messages.extend(steer.into_iter().filter(|message| !message.is_empty()).map(AgentMessage::User));
        Ok((messages, durable_count))
    }

    fn announce_queue(&mut self) {
        let (steering, follow_up) = self.handle.queued();
        (self.emit)(&Event::QueueUpdate { steering, follow_up });
    }

    fn will_retry(&self, assistant: &AssistantMessage) -> bool {
        let retry = self.config.retry;
        !provider::is_external_agent(&self.config.model.api) && retry.enabled
            && retry::is_retryable(assistant)
            && !retry::is_context_overflow(assistant, self.config.model.context_window)
            && self.retry_attempt < retry.max_retries
    }

    // Apply settings before any request, summaries too. A failed setting waits for the run's end.
    fn apply_pending_settings(&mut self) {
        if let Some(on) = self.handle.swap_fast(None) && self.set_fast(on).is_err() {
            self.handle.swap_fast(Some(on));
        }
        if let Some(level) = self.handle.swap_thinking(None) && self.set_thinking_level(&level).is_err() {
            self.handle.swap_thinking(Some(level));
        }
    }

    // Ask the model for one response and stream it out as events, keeping ACP steps as they end.
    // Output: the final message, its entry id, and any ACP results, all already in the session.
    async fn respond(&mut self, new_messages: &mut Vec<AgentMessage>) -> Result<(AssistantMessage, String, Vec<AgentMessage>), String> {
        self.apply_pending_settings();
        let mut external = Vec::new();
        let mut context_messages = self.session.context().messages;
        self.clear_edited_usage(&mut context_messages);
        let messages = crate::message::to_model_messages(&context_messages, self.session.header().notice_token.as_deref());
        let call_fast = crate::voice::active_call_fast(&crate::config::agent_dir(), self.session.file());
        let model = &self.config.model;
        let credential = auth::credential_for(&model.provider, self.config.registry.provider_config(&model.provider), &self.config.credentials).await;
        let message = match credential {
            Ok(credential) => {
                let (sender, mut events) = mpsc::unbounded_channel();
                // The stream loop guard stops the request through its own token, so a stopped loop
                // isn't taken for the user's abort.
                let guard = self.cancel.child_token();
                let session = self.request_session();
                // An external agent (ACP) takes the user's messages in the middle of its turn: this
                // turn takes each as it comes, hands its text over (steer_to), and saves it once
                // the agent has it (ExternalSteered). Other models read steering at their next step.
                // agy-stream owns its running commands and internal timers in its child process,
                // so never kill it on queued messages or durable job notices; only explicit Esc
                // cancels a live agy-stream turn.
                let (inbox, token) = (self.handle.clone(), self.session.header().notice_token.clone());
                let steers = model.api == provider::acp_client::API;
                let (steer_to, steer_from) = mpsc::unbounded_channel::<provider::SteerMessage>();
                // Call-scoped `--fast` override: applies fast service tier (where offered) and
                // lowers thinking to `low` for this request only without mutating session entries.
                let mut fast_model = model.clone();
                let fast_thinking = if call_fast {
                    if provider::FAST_APIS.contains(&fast_model.api.as_str()) {
                        fast_model.service_tier = Some(provider::FAST_TIER.to_string());
                    }
                    if matches!(self.config.thinking_level.as_str(), "medium" | "high" | "xhigh" | "max") {
                        Some(provider::clamp_thinking_level(&fast_model, "low").to_string())
                    } else {
                        None
                    }
                } else {
                    None
                };
                let mut request = Self::request(&self.config, &session, &messages, &credential, guard.clone(), self.ownership.clone());
                if call_fast {
                    request.model = &fast_model;
                    if let Some(level) = fast_thinking.as_deref() {
                        request.thinking_level = level;
                    }
                }
                if steers { request.steering = Some(std::sync::Arc::new(tokio::sync::Mutex::new(steer_from))); }
                let response = provider::stream(request, sender);
                // What was handed over and not yet taken in: its messages, and those of them that
                // came as steering (put back if the turn ends first; the inbox's stay queued).
                let mut steered: Option<(Vec<AgentMessage>, usize, Vec<UserMessage>)> = None;
                tokio::pin!(response);
                let (emit, journal) = (&mut self.emit, &mut self.session);
                let mut journal_error = None;
                let mut started = false;
                // Journal bytes and live previews arrive independently. Give the saved reply
                // the same identity as its preview so either arrival order settles it once.
                let mut started_at = clock::now_ms();
                if model.api == provider::acp_client::API && let Some(last) = messages.iter().rev().find_map(|message| match message {
                    crate::message::Message::Assistant(reply) => Some(reply.timestamp),
                    _ => None,
                }) {
                    started_at = started_at.max(last.saturating_add(1));
                }
                let preview = |timestamp| {
                    let mut partial = provider::new_output(model, &model.api);
                    partial.timestamp = timestamp;
                    partial.stop_reason = StopReason::Stop;
                    partial
                };
                // pi sends the partial message's usage, which these APIs fill in only at the end:
                // zeros while streaming.
                let (mut streamed, mut checked_at, mut looped) = (String::new(), 0, None);
                // The provider can finish with deltas still buffered. Check those on the same path
                // as deltas received while it runs, before handing either to the frontend.
                let mut handle = |event: Option<StreamEvent>, emit: &mut EventSink, started: &mut bool| {
                    if journal_error.is_some() { return; }
                    // A wake (None): what came for the running turn, the session's inbox first, then
                    // the steering queued, handed to the agent one batch at a time (or interrupting
                    // agy-stream immediately so the queued user message starts the next turn).
                    let Some(event) = event else {
                        if steered.is_some() { return; }
                        let Ok(durable) = crate::runtime::receive(journal).map(|()| journal.queued()) else { return };
                        let durable_count = durable.len();
                        let mut queued = inbox.take_steering();
                        for user in &mut queued {
                            if user.steer_id.is_none() {
                                user.steer_id = Some(uuid::Uuid::new_v4().to_string());
                            }
                        }
                        let taken: Vec<AgentMessage> = durable.into_iter().chain(queued.iter().cloned().map(AgentMessage::User)).collect();
                        if taken.is_empty() { return; }
                        // The agent takes text only, and spoken voice turns wait for the turn
                        // boundary so `voice_stamp` stays attributed to the in-flight request and
                        // pre-interruption `say` calls are rejected against `cut_floor`.
                        let text_only = taken.iter().all(|message| matches!(message, AgentMessage::User(user) if user.voice.is_none() && user.content.clone().into_blocks().iter().all(|block| matches!(block, crate::message::Content::Text { .. }))));
                        let framed = crate::message::to_model_messages(&taken, token.as_deref());
                        let text = framed.iter().filter_map(|message| match message { crate::message::Message::User(user) => Some(user.content.text()), _ => None }).collect::<Vec<_>>().join("\n\n");
                        let prints = provider::acp_client::user_prints(&framed);
                        if !text_only || steer_to.send(provider::SteerMessage { text, prints }).is_err() { inbox.steer_first(queued); return; }
                        steered = Some((taken, durable_count, queued));
                        return;
                    };
                    if let StreamEvent::TextDelta { delta, .. } | StreamEvent::ThinkingDelta { delta, .. } = &event {
                        streamed.push_str(delta);
                        if looped.is_none() && streamed.len() >= checked_at + LOOP_CHECK_EVERY {
                            checked_at = streamed.len();
                            looped = looping(&streamed);
                            if looped.is_some() { guard.cancel(); }
                        }
                    }
                    match event {
                        StreamEvent::AcpNote(note) => {
                            let entry = SessionEntry::Custom { base: journal.next_base(), custom_type: provider::acp_client::NOTE.into(), data: Some(note) };
                            match journal.append(entry.clone()) {
                                Ok(_) => emit(&Event::EntryAppended { entry }),
                                Err(error) => { journal_error = Some(error); guard.cancel(); }
                            }
                        }
                        StreamEvent::ExternalStart { id, name, arguments } => emit(&Event::ToolExecutionStart { tool_call_id: id, tool_name: name, args: arguments }),
                        StreamEvent::ExternalUpdate { id, name, arguments, result } => emit(&Event::ToolExecutionUpdate { tool_call_id: id, tool_name: name, args: arguments, partial_result: result }),
                        // What was handed over went into the agent's turn: saved where it went in,
                        // then a new preview for what the agent says after it, and a look for more.
                        StreamEvent::ExternalSteered => {
                            let Some((taken, durable_count, _)) = steered.take() else { return };
                            let batch: Vec<(AgentMessage, bool)> = taken
                                .iter()
                                .enumerate()
                                .map(|(index, message)| (message.clone(), index < durable_count))
                                .collect();
                            if let Err(error) = journal.append_message_batch(&batch) {
                                journal_error = Some(error);
                                guard.cancel();
                                return;
                            }
                            for message in taken {
                                new_messages.push(message.clone());
                                emit(&Event::MessageStart { message: message.clone() });
                                emit(&Event::MessageEnd { message });
                            }
                            let (steering, follow_up) = inbox.queued();
                            emit(&Event::QueueUpdate { steering, follow_up });
                            started_at = clock::now_ms().max(started_at.saturating_add(1));
                            emit(&Event::MessageStart { message: AgentMessage::Assistant(preview(started_at)) });
                            inbox.wake();
                        }
                        // A step with no words or calls of its own brings results of calls saved in
                        // an earlier one: those are saved, and the reply forming carries on as it was.
                        StreamEvent::ExternalStep { content, results } => {
                            let save = || -> std::io::Result<()> {
                                let words = !content.is_empty();
                                let mut part = preview(started_at);
                                part.content = content;
                                // A step saved while the turn goes on isn't its end: what counts
                                // finished turns (a lane's reports, print mode) skips it, as it
                                // skips any reply that called tools. The turn's last reply ends it.
                                part.stop_reason = StopReason::ToolUse;
                                let part = AgentMessage::Assistant(part);
                                if words {
                                    journal.append_message(part.clone())?;
                                    new_messages.push(part.clone());
                                }
                                let first = external.len();
                                for result in results {
                                    let message = AgentMessage::ToolResult(result);
                                    journal.append_message(message.clone())?;
                                    new_messages.push(message.clone());
                                    external.push(message);
                                }
                                if words { emit(&Event::MessageEnd { message: part }); }
                                for message in &external[first..] {
                                    let AgentMessage::ToolResult(result) = message else { unreachable!() };
                                    emit(&Event::ToolExecutionEnd { tool_call_id: result.tool_call_id.clone(), tool_name: result.tool_name.clone(), result: result_json(&result.content, &result.details), is_error: result.is_error, duration_ms: None });
                                    emit(&Event::MessageStart { message: message.clone() });
                                    emit(&Event::MessageEnd { message: message.clone() });
                                }
                                if words {
                                    started_at = clock::now_ms().max(started_at.saturating_add(1));
                                    emit(&Event::MessageStart { message: AgentMessage::Assistant(preview(started_at)) });
                                }
                                Ok(())
                            };
                            if let Err(error) = save() { journal_error = Some(error); guard.cancel(); }
                        }
                        StreamEvent::Start => {
                            *started = true;
                            emit(&Event::MessageStart { message: AgentMessage::Assistant(preview(started_at)) });
                        }
                        other => if let Some(json) = stream_event_json(&other) { emit(&Event::MessageUpdate { usage: Usage::default(), assistant_message_event: json }); },
                    }
                };
                let mut message = loop {
                    tokio::select! {
                        biased;
                        Some(event) = events.recv() => handle(Some(event), emit, &mut started),
                        () = inbox.queued_more(), if steers => handle(None, emit, &mut started),
                        message = &mut response => break message,
                    }
                };
                while let Ok(event) = events.try_recv() {
                    handle(Some(event), emit, &mut started);
                }
                // Handed over and never taken in, the turn having ended first: the steering goes
                // back to the queue, and the inbox's messages are still queued, for the next turn.
                if let Some((_, _, queued)) = steered.take() { inbox.steer_first(queued); }
                if let Some(error) = journal_error { return Err(format!("Could not write the session: {error}")); }
                if started {
                    message.timestamp = started_at;
                } else {
                    emit(&Event::MessageStart { message: AgentMessage::Assistant(message.clone()) });
                }
                // A stopped loop is the model's failure, not the user's abort, and not one to retry.
                if let Some(unit) = looped.filter(|_| !self.cancel.is_cancelled()) {
                    message.stop_reason = StopReason::Error;
                    message.error_kind = Some(AssistantErrorKind::LoopGuard);
                    message.error_message = Some(format!("Stopped a looping response: the model kept repeating {:?}", unit.trim()));
                }
                message
            }
            Err(error) => {
                let mut failed = provider::new_output(model, &model.api);
                failed.stop_reason = StopReason::Error;
                failed.request_not_sent = provider::is_external_agent(&model.api);
                failed.error_message = Some(error);
                failed.thinking_level = Some(self.config.thinking_level.clone());
                (self.emit)(&Event::MessageStart { message: AgentMessage::Assistant(failed.clone()) });
                failed
            }
        };
        // A Claude model's turn can learn that it gets 200K, not 1M (claude::stream); the session
        // compacts against that from here.
        self.follow_claude_window();
        let model = &mut self.config.model;
        if provider::is_external_agent(&model.api) && let Some(size) = message.usage.reported.as_ref().and_then(|usage| usage["size"].as_u64()).filter(|size| *size > 0) {
            model.context_window = size;
        }
        (self.emit)(&Event::MessageEnd { message: AgentMessage::Assistant(message.clone()) });
        let id = self.session.append_message(AgentMessage::Assistant(message.clone())).map_err(|error| format!("Could not write the session: {error}"))?;
        self.check_cache(&id, &message)?;
        // The bridge's one notice, that Claude Code is newer than the version it was checked against.
        if let Some(text) = provider::claude::take_notice(self.session.id()) {
            let entry = SessionEntry::Custom { base: self.session.next_base(), custom_type: provider::claude::NOTICE_TYPE.into(), data: Some(json!({"text": text})) };
            self.session.append(entry.clone()).map_err(|error| format!("Could not write the session: {error}"))?;
            (self.emit)(&Event::EntryAppended { entry });
        }
        // A response that neither failed nor ran out of room ends any overflow recovery.
        if !matches!(message.stop_reason, StopReason::Error | StopReason::Length) {
            self.overflow_recovery_attempted = false;
        }
        Ok((message, id, external))
    }

    // Both ordinary answers and summary responses can miss the cache, even when the summary
    // cannot be kept. Its usage entry names the response without putting it in the conversation.
    fn check_cache(&mut self, id: &str, message: &AssistantMessage) -> Result<(), String> {
        if let Some(miss) = crate::cache::check(&self.session, id, message, provider::claude::take_rewrite(self.session.id(), message)) {
            let entry = SessionEntry::Custom { base: self.session.next_base(), custom_type: crate::cache::MISS_TYPE.into(), data: Some(miss) };
            self.session.append(entry.clone()).map_err(|error| format!("Could not write the session: {error}"))?;
            (self.emit)(&Event::EntryAppended { entry });
        }
        Ok(())
    }

    // Copy the request's own address so its journal can take notes while the model runs.
    fn request_session(&self) -> (String, Option<PathBuf>, bool) {
        let fresh = !self.session.path_to_leaf().iter().any(|entry| match entry {
            SessionEntry::Compaction { .. } | SessionEntry::BranchSummary { .. } | SessionEntry::ContextEdit { .. } => true,
            SessionEntry::Message { message: AgentMessage::Assistant(assistant), .. } => !assistant.request_not_sent,
            _ => false,
        });
        (self.session.id().into(), self.session.file().map(Path::to_path_buf), fresh)
    }

    // A request on the session's own context, the same for each turn and for idle compaction: its
    // model, level, transport, files and cache key, so the provider keeps the one cached prefix.
    fn request<'a>(config: &'a AgentConfig, (id, file, fresh): &'a (String, Option<PathBuf>, bool), messages: &'a [crate::message::Message], credential: &'a auth::Credential, cancel: CancellationToken, ownership: Option<std::sync::Weak<crate::runtime::Ownership>>) -> Request<'a> {
        Request { model: &config.model, provider_config: config.registry.provider_config(&config.model.provider), interaction: config.interaction.clone(), interactive: config.interactive, elicitation: config.elicitation, yolo: config.yolo, messages, credential, session_id: Some(id), in_place: false, transport: &config.transport,
            thinking_level: &config.thinking_level, session_file: file.as_deref(), ownership, fresh_conversation: *fresh,
            cwd: &config.cwd, cancel, steering: None, max_output_tokens: None, readonly_cache_breakpoint: false }
    }

    // When this session compacts while idle (runtime.rs keeps the time), as Claude Code's
    // idleCompaction does: IDLE_SHARE of the way from its last request to the expiry of the prompt
    // cache that request wrote, so the next turn sends the summary rather than writing the whole
    // context to the cache again. The last request is the newest the provider says it read (its
    // usage), a stopped or failed one too: what it cached is what the next request reads first, and
    // one that never got there cached nothing. Output: that time and the request's (epoch ms), or why
    // not: compaction or compaction.idle is off; the context changed after the request (a compaction,
    // another model or level, a new prompt), so its cache isn't what the next request reads; the
    // provider's cache life isn't known, or ends before a request would get there; on the Claude
    // bridge, no query of Claude Code's holds that cache; the context is under
    // compaction.idleMinTokens; or the model's plan is running low (Claude Code's near_limit).
    pub fn idle_compaction_due(&self) -> Result<(i64, i64), String> {
        let (settings, model) = (self.config.compaction, &self.config.model);
        if provider::is_external_agent(&self.config.model.api) { return Err(provider::acp_client::NO_COMPACTION.into()); }
        if !settings.enabled || !settings.idle {
            return Err("compaction or compaction.idle is off".into());
        }
        let branch = self.session.path_to_leaf();
        let found = branch.iter().rposition(|entry| matches!(entry, SessionEntry::Message { message: AgentMessage::Assistant(last), .. }
            if last.usage.input + last.usage.cache_read + last.usage.cache_write > 0));
        let Some((at, SessionEntry::Message { message: AgentMessage::Assistant(last), .. })) = found.map(|at| (at, branch[at])) else { return Err("no request yet".into()) };
        let changed = |entry: &&SessionEntry| matches!(entry, SessionEntry::Compaction { .. } | SessionEntry::ModelChange { .. } | SessionEntry::ThinkingLevelChange { .. }
            | SessionEntry::ContextEdit { .. } | SessionEntry::Message { message: AgentMessage::System(_), .. });
        if branch[at + 1..].iter().any(changed) {
            return Err("the cache is cold: the context changed since the last request".into());
        }
        let Some(ttl) = settings.cache_seconds.map(Duration::from_secs).or_else(|| provider::cache_ttl(model, &last.usage)) else {
            return Err(format!("{}'s cache life isn't known (compaction.cacheSeconds sets one)", model.provider));
        };
        let expires = last.timestamp + ttl.as_millis() as i64;
        if crate::clock::now_ms() + IDLE_SEND_MS >= expires {
            return Err(format!("the cache expires at {}, before a request would get there", crate::clock::iso_from_ms(expires)));
        }
        if model.provider == provider::claude::PROVIDER && !provider::claude::waiting(self.session.id()) {
            return Err("no Claude Code query waits with this session's context, and a new one would write all of it again".into());
        }
        let tokens = compaction::estimate_projected_context_tokens(&self.session.projection(), &branch).tokens;
        if tokens < settings.idle_min_tokens {
            return Err(format!("{tokens} tokens of context, under compaction.idleMinTokens ({})", settings.idle_min_tokens));
        }
        if crate::scale::low(&crate::config::agent_dir(), &format!("{}/{}", model.provider, model.id)) {
            return Err("the model's plan is running low".into());
        }
        Ok((last.timestamp + (ttl.as_millis() as f64 * IDLE_SHARE) as i64, last.timestamp))
    }

    // Compact now, while idle, the summary asked for in the session's own request (above).
    pub async fn compact_idle(&mut self) -> Result<(), String> {
        self.fresh_cancel();
        self.run_auto_compaction(Reason::Idle, false, None).await.map(drop)
    }

    // The newest response in the model's context, and the entry it came from.
    fn last_projected_assistant(&self) -> Option<(AssistantMessage, String)> {
        self.session.projection().iter().rev().find_map(|entry| {
            entry.messages.iter().rev().find_map(|message| match message {
                AgentMessage::Assistant(assistant) => Some((assistant.clone(), entry.source.id().to_string())),
                _ => None,
            })
        })
    }

    // Hide a failed attempt from the model's context for good, with the results of any tools it
    // called, so a result never outlives its call (agent-session.ts _omitRecoveryAttempt). The
    // entries stay in the file; context edits leave them out.
    fn omit_attempt(&mut self, entry_id: &str, assistant: &AssistantMessage) -> Result<(), String> {
        let call_ids: Vec<&str> = assistant
            .content
            .iter()
            .filter_map(|block| match block {
                Content::ToolCall { id, .. } => Some(id.as_str()),
                _ => None,
            })
            .collect();
        let mut targets = vec![entry_id.to_string()];
        let projection = self.session.projection();
        if let Some(position) = projection.iter().position(|entry| entry.source.id() == entry_id) {
            'after: for entry in &projection[position + 1..] {
                for message in &entry.messages {
                    match message {
                        AgentMessage::Assistant(_) => break 'after,
                        AgentMessage::ToolResult(result) if call_ids.contains(&result.tool_call_id.as_str()) => {
                            targets.push(entry.source.id().to_string());
                        }
                        _ => {}
                    }
                }
            }
        }
        drop(projection);
        for target_id in targets {
            let entry = SessionEntry::ContextEdit { base: self.session.next_base(), target_id, replacement: None };
            self.session.append(entry.clone()).map_err(|error| format!("Could not write the session: {error}"))?;
            (self.emit)(&Event::EntryAppended { entry });
        }
        Ok(())
    }

    // Whether a response calls for compaction, and run it if so (agent-session.ts
    // _checkCompaction). Three cases: an overflow or a length stop short of the model's output
    // limit is compacted and asked again once; a successful response that overflowed is compacted
    // and kept; and a context past the threshold is compacted. Input: the response, its entry,
    // and whether an aborted response is skipped (after a run) or checked (before a prompt).
    // Output: whether the caller should ask the model again.
    async fn check_compaction(&mut self, assistant: &AssistantMessage, entry_id: Option<&str>, skip_aborted: bool) -> Result<bool, String> {
        let settings = self.config.compaction;
        if !settings.enabled || (skip_aborted && assistant.stop_reason == StopReason::Aborted) {
            return Ok(false);
        }
        // A response from another model says nothing about this one's window: switching from a
        // small-context model to a larger one shouldn't compact for the old one's overflow.
        let model = &self.config.model;
        let same_model = model.provider == assistant.provider && model.id == assistant.model;
        let context_window = model.compaction_window(settings.reserve_tokens);
        let max_tokens = model.max_tokens;

        let branch = self.session.path_to_leaf();
        // A response from before the latest compaction measured a context that's gone.
        let compaction_ms = branch
            .iter()
            .rev()
            .find(|entry| matches!(entry, SessionEntry::Compaction { .. }))
            .map(|entry| clock::ms_from_iso(&entry.base().timestamp).unwrap_or(0));
        if compaction_ms.is_some_and(|compacted| assistant.timestamp <= compacted) {
            return Ok(false);
        }

        if provider::is_external_agent(&self.config.model.api) {
            // Agy reports a context size per step. Its accumulated billable input for the
            // whole turn is not the live conversation size. Skip pre-turn threshold compaction
            // right after an aborted turn (Esc steer) or when this assistant turn was already
            // pruned/rotated (`pruned_after`), otherwise the next pre-turn check re-sees the same
            // stale `used` and fires a duplicate `verbatim-rotate`.
            let agy_after: &[&SessionEntry] = match entry_id.and_then(|id| branch.iter().position(|entry| entry.id() == id)) {
                Some(index) => &branch[index + 1..],
                None => &[],
            };
            // Only suppress re-evaluation after an actual Tier 1 prune or prune-diag attempt for
            // this `used` sample (never after unrelated retry cleanup `ContextEdit`s).
            let agy_pruned_after = agy_after.iter().any(|entry| {
                matches!(
                    entry,
                    SessionEntry::Custom { custom_type, .. }
                        if custom_type == crate::prune::RECORD_TYPE || custom_type == crate::prune::DIAG_TYPE
                )
            });
            if model.api == provider::agy::API && same_model && assistant.api == provider::agy::API
                && assistant.stop_reason != StopReason::Aborted
                && !agy_pruned_after
                && let Some(used) = assistant.usage.reported.as_ref().and_then(|v| v["used"].as_u64())
            {
                let compact_at = self.compact_threshold();
                let prune_at = self.prune_threshold();
                if used >= compact_at {
                    if self.try_tier1_prune(Some(used), true, compact_at).await? {
                        return Ok(false);
                    }
                    if self.handle.has_steering() {
                        return Ok(false);
                    }
                    self.run_agy_compaction(Reason::Threshold, None).await?;
                } else if settings.prune.mode != crate::config::CompactionPruneMode::Off
                    && prune_at > 0
                    && prune_at < compact_at
                    && used >= prune_at
                {
                    let _ = self.try_tier1_prune(Some(used), true, prune_at).await?;
                }
            }
            return Ok(false);
        }

        let projection = self.session.projection();
        let is_projected = entry_id.is_none_or(|id| {
            projection.iter().any(|entry| entry.source.id() == id && entry.messages.iter().any(|message| matches!(message, AgentMessage::Assistant(_))))
        });
        let after: &[&SessionEntry] = match entry_id.and_then(|id| branch.iter().position(|entry| entry.id() == id)) {
            Some(index) => &branch[index + 1..],
            None => &[],
        };
        let edited_after = after.iter().any(|entry| matches!(entry, SessionEntry::ContextEdit { .. }));
        let prune_attempted_after = after.iter().any(|entry| {
            matches!(
                entry,
                SessionEntry::Custom { custom_type, .. }
                    if custom_type == crate::prune::RECORD_TYPE || custom_type == crate::prune::DIAG_TYPE
            )
        });
        let latest_edit_of_it = after.iter().rev().find_map(|entry| match entry {
            SessionEntry::ContextEdit { target_id, replacement, .. } if Some(target_id.as_str()) == entry_id => Some(replacement),
            _ => None,
        });
        // An explicit overflow is recovered unless the attempt was already hidden or compacted away.
        let retained_for_recovery = entry_id.is_none()
            || (!after.iter().any(|entry| matches!(entry, SessionEntry::Compaction { .. }))
                && latest_edit_of_it.is_none_or(|replacement| replacement.is_some()));
        let usage_matches_projection = is_projected && !edited_after;
        let explicit_overflow = assistant.stop_reason == StopReason::Error && retry::is_context_overflow(assistant, 0);
        let context_overflow = same_model
            && ((explicit_overflow && retained_for_recovery)
                || (usage_matches_projection && retry::is_context_overflow(assistant, context_window)));
        let recoverable_length = same_model && is_projected && retry::is_recoverable_length(assistant, max_tokens);

        if context_overflow || recoverable_length {
            drop(projection);
            drop(branch);
            // A completed response can't be continued, so it's kept and only the context shrinks.
            let will_retry = assistant.stop_reason != StopReason::Stop;
            if !will_retry {
                return self.run_auto_compaction(Reason::Overflow, false, None).await;
            }
            if self.overflow_recovery_attempted {
                let error_message = if context_overflow {
                    "Context overflow recovery failed after one compact-and-retry attempt. Try reducing context or switching to a larger-context model."
                } else {
                    "Truncated response recovery failed after one compact-and-retry attempt."
                };
                (self.emit)(&Event::CompactionEnd {
                    reason: Reason::Overflow,
                    result: None,
                    aborted: false,
                    will_retry: false,
                    error_message: Some(error_message.into()),
                });
                return Ok(false);
            }
            self.overflow_recovery_attempted = true;
            if let Some(id) = entry_id {
                self.omit_attempt(id, assistant)?;
            }
            return self.run_auto_compaction(Reason::Overflow, true, None).await;
        }

        // The threshold. A failed or zero-usage response reports no usable size, so the size is
        // estimated from the last response that did; an unmeasured ContextEdit after the latest
        // assistant usage invalidates `direct_tokens` until the next response arrives, whereas
        // earlier edits before a fresh response leave `direct_tokens` valid.
        let proj_est = compaction::estimate_projected_context_tokens(&projection, &branch);
        let fresh_usage = proj_est.last_usage_index.is_some();
        let direct_tokens = provider::estimate::context_tokens(&assistant.usage);
        let context_tokens = if !fresh_usage {
            proj_est.tokens
        } else if assistant.stop_reason == StopReason::Error || direct_tokens == 0 {
            let messages: Vec<AgentMessage> = projection.iter().flat_map(|entry| entry.messages.iter().cloned()).collect();
            let estimate = compaction::estimate_context_tokens(&messages);
            // Usage from a response kept across the last compaction still measures the old,
            // larger context and would compact again right away.
            if let (Some(index), Some(compacted)) = (estimate.last_usage_index, compaction_ms)
                && let AgentMessage::Assistant(usage_source) = &messages[index]
                && usage_source.timestamp <= compacted
            {
                return Ok(false);
            }
            estimate.tokens
        } else {
            direct_tokens
        };
        drop(projection);
        drop(branch);
        // Never pass a failed/aborted reply's partial usage as `reported`; when `fresh_usage` is
        // true, `proj_est.tokens` carries the last successful assistant's reported size + tail.
        let reported = if !matches!(assistant.stop_reason, StopReason::Error | StopReason::Aborted) && direct_tokens > 0 && fresh_usage {
            Some(direct_tokens)
        } else if fresh_usage && proj_est.usage_tokens > 0 {
            Some(proj_est.tokens)
        } else {
            None
        };
        // If the foreground model explicitly requested a warm background fork via
        // `context(action="compact")` and it has already finished, swap it in seamlessly now
        // (even below `prune.at`) while keeping any newly appended tail verbatim.
        self.collect_background_prune()?;
        if let Some(snap_tok) = self.ready_model_requested_bg_snapshot()
            && self.try_tier1_prune(reported, false, snap_tok.max(1)).await?
        {
            return Ok(false);
        }
        if compaction::should_compact(context_tokens, context_window, settings) {
            let threshold = self.compact_threshold();
            if !prune_attempted_after && self.try_tier1_prune(reported, true, threshold).await? {
                return Ok(false);
            }
            if self.cancel.is_cancelled() {
                return Ok(false);
            }
            return self.run_auto_compaction(Reason::Threshold, false, None).await;
        }
        // When `compaction.prune.at` sits below Tier 2 `compactAt`, apply any ready warm
        // background curation instantaneously (0ms wait) — NEVER block the user synchronously
        // between `prune.at` and `compactAt` on native providers. If no background job has
        // started yet (e.g. a restored session), kick it off warm in the background and return.
        let prune_at = self.prune_threshold();
        if !prune_attempted_after
            && settings.prune.mode != crate::config::CompactionPruneMode::Off
            && prune_at > 0
            && prune_at < self.compact_threshold()
            && context_tokens > prune_at
        {
            let non_blocking_bg = settings.prune.mode == crate::config::CompactionPruneMode::Curate
                && crate::prune::supports_background_curate(&self.config.model.api);
            if non_blocking_bg {
                // Commit immediately if a fresh background draft is already done; otherwise start
                // one warm in the background (if not already running) and let the user's turn run.
                if self.try_tier1_prune(reported, false, prune_at).await? {
                    return Ok(false);
                }
                if self.prune.active.is_none() {
                    self.maybe_start_background_curate(assistant).await;
                }
            } else {
                let elig_tokens = {
                    let projection = self.session.projection();
                    crate::prune::eligible_tokens(&projection, settings.prune)
                };
                let min_growth = ((prune_at as f64) * PRUNE_RETRY_GROWTH_SHARE) as u64;
                let should_try = self.prune.last_attempted_gen != Some(self.prune.generation)
                    || elig_tokens >= self.prune.last_attempted_eligible_tokens.saturating_add(min_growth);
                if should_try && !self.try_tier1_prune(reported, true, prune_at).await? {
                    self.prune.last_attempted_gen = Some(self.prune.generation);
                    self.prune.last_attempted_eligible_tokens = elig_tokens;
                }
            }
        }
        Ok(false)
    }

    // A Claude model's window as the bridge serves it now (claude::context_window): 200K while the
    // model is kept as refused 1M, 1M again once it isn't, under any contextWindow models.json's
    // modelOverrides gives it. Set both ways, not only lowered: a session that learned 200K kept it
    // for the life of its process, even after the refusal was found wrong and cleared (2026-11-20).
    fn follow_claude_window(&mut self) {
        let model = &mut self.config.model;
        if model.provider != provider::claude::PROVIDER { return; }
        let served = provider::claude::context_window(&model.id, model.max_tokens);
        let ceiling = self.config.registry.provider_config(&model.provider)
            .and_then(|config| config.model_overrides.get(&model.id))
            .and_then(|overrides| overrides.get("contextWindow"))
            .and_then(serde_json::Value::as_u64);
        model.context_window = ceiling.map_or(served, |ceiling| ceiling.min(served));
    }

    // Right before a response, inside a run (its messages and tool results all in): compact only
    // when the request wouldn't fit, since a compaction rewrites the whole prompt cache (on the Claude
    // bridge, all of it). So compactAt waits for the turn's end, and the room kept for the reply
    // is reserveTokens, except on the bridge, whose window already keeps it (claude context_window).
    // An estimate that falls short still gets the overflow's compact-and-retry after the run.
    async fn compact_before_next_response(&mut self) -> Result<(), String> {
        if provider::is_external_agent(&self.config.model.api) { return Ok(()); }
        self.follow_claude_window();
        self.collect_background_prune()?;
        if let Some(snap_tok) = self.ready_model_requested_bg_snapshot() {
            let _ = self.try_tier1_prune(None, false, snap_tok.max(1)).await?;
        }
        let reply_room = if self.config.model.provider == provider::claude::PROVIDER { 0 } else { self.config.compaction.reserve_tokens };
        let context_window = self.config.model.compaction_window(reply_room);
        if context_window == 0 {
            return Ok(());
        }
        let tokens = {
            let projection = self.session.projection();
            let branch = self.session.path_to_leaf();
            compaction::estimate_projected_context_tokens(&projection, &branch).tokens
        };
        let last_resort = CompactionSettings { compact_at: None, reserve_tokens: reply_room, ..self.config.compaction };
        if compaction::should_compact(tokens, context_window, last_resort) {
            // Pre-send guard: run warm-cached Tier 1 curate/auto before falling back to a full
            // Tier 2 summary wipe (which would run a synchronous LLM call here anyway).
            let threshold = self.compact_threshold();
            if !self.try_tier1_prune(None, true, threshold).await? {
                if self.cancel.is_cancelled() {
                    return Ok(());
                }
                self.run_auto_compaction(Reason::Threshold, false, None).await?;
            }
        }
        Ok(())
    }

    fn reset_prune(&mut self) {
        self.prune.generation = self.prune.generation.wrapping_add(1);
        self.prune.active = None;
        self.prune.retired.clear();
        self.prune.last_attempted_gen = None;
        self.prune.last_attempted_eligible_tokens = 0;
    }

    fn assistant_text(response: &AssistantMessage) -> String {
        response
            .content
            .iter()
            .filter_map(|block| match block {
                Content::Text { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    // Classify curator request failures into fixed, credential-safe diagnostic labels so session
    // telemetry surfaces why curation failed without ever recording raw provider error bodies.
    fn classify_curate_error(response: &AssistantMessage) -> &'static str {
        let lower = response.error_message.as_deref().unwrap_or_default().to_ascii_lowercase();
        if lower.contains("401") || lower.contains("403") || lower.contains("unauthorized") || lower.contains("permission denied") || lower.contains("scope") {
            "curator request failed (auth)"
        } else if lower.contains("429") || lower.contains("rate limit") || lower.contains("rate_limit") || lower.contains("ratelimit") || lower.contains("too many requests") || lower.contains("quota") || lower.contains("allowance") {
            "curator request failed (rate-limit)"
        } else if lower.contains("timed out") || lower.contains("timeout") {
            "curator request failed (timeout)"
        } else if lower.contains("400") || lower.contains("invalid") || lower.contains("too long") || lower.contains("overflow") {
            "curator request failed (bad-request)"
        } else if lower.contains("500") || lower.contains("502") || lower.contains("503") || lower.contains("504") || lower.contains("overloaded") {
            "curator request failed (server-error)"
        } else if lower.contains("stream") || lower.contains("connection") || lower.contains("closed") || lower.contains("reset") {
            "curator request failed (stream-cut)"
        } else {
            "curator request failed"
        }
    }

    fn parse_curate_assistant(
        response: &AssistantMessage,
        groups: &[crate::prune::TurnGroup],
        candidates: &[crate::prune::Candidate],
        max_note_chars: usize,
    ) -> Result<crate::prune::PlannedBatch, String> {
        if matches!(response.stop_reason, StopReason::Error) {
            return Err(Self::classify_curate_error(response).into());
        }
        if matches!(response.stop_reason, StopReason::Aborted) {
            return Err("curator request aborted".into());
        }
        if response.content.iter().any(|block| matches!(block, Content::ToolCall { .. })) {
            return Err("curator emitted tool call".into());
        }
        let text = Self::assistant_text(response);
        crate::prune::parse_curate_response(&text, groups, candidates, max_note_chars)
            .map(|plan| crate::prune::build_curate_plan(groups, candidates, &plan))
    }

    fn record_prune_usage(&mut self, response: &AssistantMessage, note: Option<String>) -> Result<(), String> {
        if response.request_not_sent {
            return Ok(());
        }
        let entry = SessionEntry::Usage {
            base: self.session.next_base(),
            kind: crate::prune::CURATE_USAGE_KIND.into(),
            provider: response.provider.clone(),
            model: response.model.clone(),
            usage: response.usage.clone(),
            note,
        };
        let _id = self.session.append(entry.clone()).map_err(|error| format!("Could not write the session: {error}"))?;
        (self.emit)(&Event::EntryAppended { entry });
        Ok(())
    }

    fn collect_background_prune(&mut self) -> Result<(), String> {
        let max_note = self.config.compaction.prune.max_note_chars;
        let mut usages: Vec<(AssistantMessage, Option<String>)> = Vec::new();
        if let Some(active) = self.prune.active.as_mut()
            && let Some(rx) = active.receiver.as_mut()
        {
            match rx.try_recv() {
                Ok(response) => {
                    active.receiver = None;
                    let parsed = Self::parse_curate_assistant(&response, &active.groups, &active.candidates, max_note);
                    let note = parsed.as_ref().err().cloned();
                    usages.push((response, note));
                    active.finished = Some(parsed);
                }
                Err(tokio::sync::oneshot::error::TryRecvError::Closed) => {
                    active.receiver = None;
                    active.finished = Some(Err("background curation task closed without response".into()));
                }
                Err(tokio::sync::oneshot::error::TryRecvError::Empty) => {}
            }
        }
        let mut keep_retired = Vec::new();
        for mut job in std::mem::take(&mut self.prune.retired) {
            if let Some(rx) = job.receiver.as_mut() {
                match rx.try_recv() {
                    Ok(response) => {
                        job.receiver = None;
                        usages.push((response, Some("retired before apply".into())));
                    }
                    Err(tokio::sync::oneshot::error::TryRecvError::Empty) => {
                        keep_retired.push(job);
                    }
                    Err(tokio::sync::oneshot::error::TryRecvError::Closed) => {}
                }
            }
        }
        self.prune.retired = keep_retired;
        for (response, note) in usages {
            self.record_prune_usage(&response, note)?;
        }
        Ok(())
    }

    fn ready_model_requested_bg_snapshot(&self) -> Option<u64> {
        let model_key = format!("{}/{}", self.config.model.provider, self.config.model.id);
        self.prune
            .active
            .as_ref()
            .filter(|job| {
                job.model_requested
                    && job.generation == self.prune.generation
                    && job.model_key == model_key
                    && job.finished.is_some()
            })
            .map(|job| job.snapshot_tokens)
    }

    // Launch warm background curation right when context reaches `prune.at` (or `share * compactAt`
    // if `prune.at` is unset), using the session's exact live `thinking_level` so prompt cache hits
    // 95-99% and finishes silently while the user reads/types (zero foreground pause!).
    async fn maybe_start_background_curate(&mut self, assistant: &AssistantMessage) {
        self.start_background_curate(assistant, None, false).await;
    }

    async fn start_background_curate(&mut self, assistant: &AssistantMessage, focus: Option<String>, forced: bool) {
        let settings = self.config.compaction;
        if !crate::prune::supports_background_curate(&self.config.model.api)
            || self.cancel.is_cancelled()
            || matches!(assistant.stop_reason, StopReason::Error | StopReason::Aborted | StopReason::Length)
        {
            return;
        }
        if !forced
            && (!settings.enabled
                || settings.prune.mode != crate::config::CompactionPruneMode::Curate
                || self.prune.active.is_some())
        {
            return;
        }
        if forced && let Some(prev) = self.prune.active.take() {
            // A fresh model-requested fork supersedes any older automatic background draft.
            self.prune.retired.push(prev);
        }
        let prune_at = self.prune_threshold();
        let compact_at = self.compact_threshold();
        if !forced && prune_at == 0 {
            return;
        }
        let projection = self.session.projection();
        let branch = self.session.path_to_leaf();
        let context_tokens = {
            let est = compaction::estimate_projected_context_tokens(&projection, &branch);
            let direct = provider::estimate::context_tokens(&assistant.usage);
            if est.last_usage_index.is_some() && direct > 0 {
                direct
            } else {
                est.tokens
            }
        };
        if !forced {
            // When an explicit `prune.at < compactAt` is configured (e.g. 375k / 500k), fire warm
            // background curation right at `prune.at` rather than 85% early (prevents stale tails).
            // When `prune.at == compactAt`, fire at `settings.prune.share * compactAt`.
            let trigger = if prune_at < compact_at {
                prune_at
            } else {
                ((compact_at as f64) * settings.prune.share) as u64
            };
            if context_tokens < trigger {
                return;
            }
        }
        let groups = crate::prune::eligible_turn_groups(&projection, settings.prune);
        let candidates = crate::prune::eligible_candidates(&projection, settings.prune);
        let elig_tokens = crate::prune::eligible_tokens(&projection, settings.prune);
        let has_work = groups.len() >= crate::prune::MIN_CONDENSE_GROUPS || !candidates.is_empty();
        if !has_work {
            return;
        }
        if !forced {
            if elig_tokens < ((prune_at as f64) * 0.18) as u64 {
                return;
            }
            if self.prune.last_attempted_gen == Some(self.prune.generation)
                && elig_tokens < self.prune.last_attempted_eligible_tokens.saturating_add(((prune_at as f64) * PRUNE_RETRY_GROWTH_SHARE) as u64)
            {
                return;
            }
        }
        let mut context_messages: Vec<AgentMessage> = projection.iter().flat_map(|e| e.messages.iter().cloned()).collect();
        drop(projection);
        drop(branch);
        self.clear_edited_usage(&mut context_messages);
        let mut messages = crate::message::to_model_messages(&context_messages, self.session.header().notice_token.as_deref());
        messages.push(crate::message::Message::User(crate::prune::curate_prompt_with_focus(
            &groups,
            &candidates,
            settings.prune,
            focus.as_deref(),
        )));
        let reply_room = if self.config.model.provider == provider::claude::PROVIDER { 0 } else { settings.reserve_tokens };
        let window = self.config.model.compaction_window(reply_room);
        let curate_room = reply_room.min(8_192);
        let est = provider::estimate::request_estimate(&self.config.model, &messages);
        if (window > 0 && est > window.saturating_sub(curate_room))
            || self.config.model.max_input_tokens.is_some_and(|limit| est > limit)
        {
            return;
        }
        let Ok(credential) = auth::credential_for(
            &self.config.model.provider,
            self.config.registry.provider_config(&self.config.model.provider),
            &self.config.credentials,
        )
        .await
        else {
            return;
        };

        let model = self.config.model.clone();
        let provider_config = self.config.registry.provider_config(&model.provider).cloned();
        let session_id = self.session.id().to_string();
        // Exact live thinking_level — empirically proven on google-ai-ultra/gemini-4-hydrogen:
        // switching high->low busts 100% of prompt cache (0% vs 94.7% hit).
        let thinking_level = self.config.thinking_level.clone();
        let cwd = self.config.cwd.clone();
        let cancel = CancellationToken::new();
        let task_cancel = cancel.clone();
        let (tx, rx) = tokio::sync::oneshot::channel();
        let task = tokio::task::spawn_local(async move {
            let (ev_tx, _ev_rx) = mpsc::unbounded_channel();
            let req = Request {
                model: &model,
                provider_config: provider_config.as_ref(),
                interaction: None,
                interactive: false,
                elicitation: false,
                yolo: false,
                messages: &messages,
                credential: &credential,
                session_id: Some(&session_id),
                in_place: true,
                transport: "sse",
                thinking_level: &thinking_level,
                session_file: None,
                fresh_conversation: false,
                ownership: None,
                cwd: &cwd,
                cancel: task_cancel,
                steering: None,
                max_output_tokens: Some(compaction::MAINTENANCE_MAX_OUTPUT_TOKENS),
                readonly_cache_breakpoint: true,
            };
            let response = provider::stream(req, ev_tx).await;
            let _ = tx.send(response);
        });
        let model_key = format!("{}/{}", self.config.model.provider, self.config.model.id);
        self.prune.last_attempted_gen = Some(self.prune.generation);
        self.prune.last_attempted_eligible_tokens = elig_tokens;
        self.prune.active = Some(BackgroundPrune {
            generation: self.prune.generation,
            model_key,
            snapshot_tokens: context_tokens,
            model_requested: forced,
            groups,
            candidates,
            cancel,
            receiver: Some(rx),
            finished: None,
            _task: task,
        });
    }

    // Attempt Tier 1 keep-by-default pruning before falling through to Tier 2 full checkpoint.
    // Previews in memory first; commits ZERO edits if post-prune size doesn't clear low-water.
    async fn try_tier1_prune(&mut self, reported_tokens: Option<u64>, allow_sync_curate: bool, threshold: u64) -> Result<bool, String> {
        self.collect_background_prune()?;
        let settings = self.config.compaction;
        if !settings.enabled || settings.prune.mode == crate::config::CompactionPruneMode::Off {
            return Ok(false);
        }
        if self.config.model.api == provider::acp_client::API {
            return Ok(false);
        }
        if threshold == 0 {
            return Ok(false);
        }

        let (planned, source_label): (crate::prune::PlannedBatch, &'static str) = match settings.prune.mode {
            crate::config::CompactionPruneMode::Off => return Ok(false),
            crate::config::CompactionPruneMode::Auto => {
                let projection = self.session.projection();
                let candidates = crate::prune::eligible_candidates(&projection, settings.prune);
                (crate::prune::PlannedBatch { spans: Vec::new(), edits: crate::prune::plan_auto(&candidates, settings.prune) }, "auto")
            }
            crate::config::CompactionPruneMode::Curate => {
                if !crate::prune::supports_curate(&self.config.model.api) {
                    return Ok(false);
                }
                let model_key = format!("{}/{}", self.config.model.provider, self.config.model.id);
                let matching_bg = self
                    .prune
                    .active
                    .as_ref()
                    .is_some_and(|job| job.generation == self.prune.generation && job.model_key == model_key);
                let bg_ready_now = matching_bg && self.prune.active.as_ref().is_some_and(|job| job.finished.is_some());
                // Non-blocking path (`!allow_sync_curate`, e.g. between `prune.at` and `compactAt`):
                // commit immediately ONLY if `curate-bg` is already done; never stall while it runs.
                if !allow_sync_curate && matching_bg && !bg_ready_now {
                    return Ok(false);
                }
                let (bg_snapshot_tokens, bg_model_requested) = if matching_bg {
                    self.prune
                        .active
                        .as_ref()
                        .map(|job| (job.snapshot_tokens, job.model_requested))
                        .unwrap_or((0, false))
                } else {
                    (0, false)
                };
                let bg_batch: Option<crate::prune::PlannedBatch> = if matching_bg {
                    // Blocking ceiling path (`allow_sync_curate`): wait up to `wait_ms` if still running.
                    let pending_rx = self.prune.active.as_mut().and_then(|job| job.receiver.take());
                    if let Some(mut rx) = pending_rx {
                        (self.emit)(&Event::CompactionStart { reason: Reason::Threshold });
                        let wait = Duration::from_millis(settings.prune.wait_ms);
                        let waited = tokio::select! {
                            biased;
                            () = self.cancel.cancelled() => None,
                            res = tokio::time::timeout(wait, &mut rx) => res.ok().and_then(Result::ok),
                        };
                        let aborted = self.cancel.is_cancelled();
                        (self.emit)(&Event::CompactionEnd {
                            reason: Reason::Threshold,
                            result: None,
                            aborted,
                            will_retry: false,
                            error_message: None,
                        });
                        if let Some(response) = waited {
                            let max_note = settings.prune.max_note_chars;
                            let parsed = if let Some(active) = self.prune.active.as_ref() {
                                Self::parse_curate_assistant(&response, &active.groups, &active.candidates, max_note)
                            } else {
                                Err("no active curation".into())
                            };
                            let note = parsed.as_ref().err().cloned();
                            self.record_prune_usage(&response, note)?;
                            if let Some(active) = self.prune.active.as_mut() {
                                active.finished = Some(parsed);
                            }
                        } else {
                            if let Some(mut active) = self.prune.active.take() {
                                active.receiver = Some(rx);
                                self.prune.retired.push(active);
                            }
                            if aborted {
                                self.record_prune_diag("aborted", "curate-bg", threshold, reported_tokens.unwrap_or(0), reported_tokens.unwrap_or(0), 0, 0)?;
                                return Ok(false);
                            }
                        }
                    }
                    self.prune.active.take().and_then(|mut job| job.finished.take()).and_then(Result::ok)
                } else {
                    None
                };
                // Stale-tail freshness guard: for automatic threshold `curate-bg`, if large turns
                // landed mid-flight (`current - snapshot > 15%`), discard the stale draft rather
                // than busting cache with a giant unpruned overhang. For explicit model-triggered
                // `context(action="compact")` forks, keeping newly appended foreground work intact
                // while swapping in the condensed prefix is the entire point — always keep it!
                let current_tokens_now = reported_tokens.unwrap_or_else(|| {
                    let projection = self.session.projection();
                    let branch = self.session.path_to_leaf();
                    compaction::estimate_projected_context_tokens(&projection, &branch).tokens
                });
                let fresh_bg = if let Some(batch) = bg_batch {
                    if bg_model_requested {
                        Some(batch)
                    } else {
                        let drift = current_tokens_now.saturating_sub(bg_snapshot_tokens);
                        let max_drift = ((threshold as f64) * BG_CURATE_MAX_DRIFT_SHARE) as u64;
                        (drift <= max_drift).then_some(batch)
                    }
                } else {
                    None
                };
                if let Some(batch) = fresh_bg {
                    let label = if bg_model_requested { "model-compact-bg" } else { "curate-bg" };
                    (batch, label)
                } else if allow_sync_curate {
                    let projection = self.session.projection();
                    let groups = crate::prune::eligible_turn_groups(&projection, settings.prune);
                    let candidates = crate::prune::eligible_candidates(&projection, settings.prune);
                    let tc_tokens = crate::prune::eligible_toolcall_tokens(&projection, settings.prune);
                    let has_curate_work = groups.len() >= crate::prune::MIN_CONDENSE_GROUPS || !candidates.is_empty();
                    if !has_curate_work {
                        if self.config.model.api == provider::agy::API {
                            (crate::prune::PlannedBatch::default(), "verbatim-rotate")
                        } else if tc_tokens > 0 {
                            (crate::prune::PlannedBatch::default(), "toolcall-trim")
                        } else {
                            drop(projection);
                            self.record_prune_diag("skipped-no-candidates", "curate-sync", threshold, reported_tokens.unwrap_or(0), reported_tokens.unwrap_or(0), 0, 0)?;
                            return Ok(false);
                        }
                    } else {
                        let mut context_messages: Vec<AgentMessage> = projection.iter().flat_map(|e| e.messages.iter().cloned()).collect();
                        drop(projection);
                        self.clear_edited_usage(&mut context_messages);
                        let mut messages = crate::message::to_model_messages(&context_messages, self.session.header().notice_token.as_deref());
                        messages.push(crate::message::Message::User(crate::prune::curate_prompt(&groups, &candidates, settings.prune)));
                        let reply_room = if self.config.model.provider == provider::claude::PROVIDER { 0 } else { settings.reserve_tokens };
                        let window = self.config.model.compaction_window(reply_room);
                        // Reserve 8k headroom (4k for `provider::estimate`'s safety margin + 4k
                        // for the curator's compact JSON plan) rather than the full 16k reply room.
                        let curate_room = reply_room.min(8_192);
                        let est = provider::estimate::request_estimate(&self.config.model, &messages);
                        if (window > 0 && est > window.saturating_sub(curate_room))
                            || self.config.model.max_input_tokens.is_some_and(|limit| est > limit)
                        {
                            if tc_tokens > 0 {
                                (crate::prune::PlannedBatch::default(), "toolcall-trim")
                            } else {
                                return Ok(false);
                            }
                        } else {
                        let Ok(credential) = auth::credential_for(
                            &self.config.model.provider,
                            self.config.registry.provider_config(&self.config.model.provider),
                            &self.config.credentials,
                        )
                        .await
                        else {
                            return Ok(false);
                        };
                        let session_info = self.request_session();
                        let (ev_tx, _ev_rx) = mpsc::unbounded_channel();
                        let base_req = Self::request(&self.config, &session_info, &messages, &credential, self.cancel.child_token(), self.ownership.clone());
                        // Keep the session's exact live `thinking_level` on all providers:
                        // empirically verified on google-ai-ultra/gemini-4-hydrogen that switching
                        // high -> low busts 100% of prompt cache (0% vs 94.7% hit).
                        let req = Request {
                            in_place: true,
                            transport: "sse",
                            max_output_tokens: Some(compaction::MAINTENANCE_MAX_OUTPUT_TOKENS),
                            readonly_cache_breakpoint: true,
                            ..base_req
                        };
                        (self.emit)(&Event::CompactionStart { reason: Reason::Threshold });
                        let response = if self.config.model.api == provider::agy::API {
                            let inbox = self.handle.clone();
                            let curate_cancel = req.cancel.clone();
                            let fut = provider::agy::curate(&req);
                            tokio::pin!(fut);
                            let res = loop {
                                tokio::select! {
                                    biased;
                                    res = &mut fut => break res,
                                    () = inbox.queued_more() => {
                                        if inbox.has_steering() {
                                            curate_cancel.cancel();
                                        }
                                    }
                                }
                            };
                            res.unwrap_or_else(|err| {
                                let mut out = provider::new_output(&self.config.model, provider::agy::API);
                                out.stop_reason = if curate_cancel.is_cancelled() { StopReason::Aborted } else { StopReason::Error };
                                out.error_message = Some(err);
                                out
                            })
                        } else {
                            provider::stream(req, ev_tx).await
                        };
                        let aborted = self.cancel.is_cancelled() || response.stop_reason == StopReason::Aborted;
                        (self.emit)(&Event::CompactionEnd {
                            reason: Reason::Threshold,
                            result: None,
                            aborted,
                            will_retry: false,
                            error_message: None,
                        });
                        let parsed = Self::parse_curate_assistant(&response, &groups, &candidates, settings.prune.max_note_chars);
                        self.record_prune_usage(&response, parsed.as_ref().err().cloned())?;
                        if aborted {
                            self.record_prune_diag("aborted", "curate-sync", threshold, reported_tokens.unwrap_or(0), reported_tokens.unwrap_or(0), 0, 0)?;
                            return Ok(false);
                        }
                        match parsed {
                            Ok(batch) => (batch, "curate-sync"),
                            Err(_) => (crate::prune::PlannedBatch::default(), "curate-sync"),
                        }
                        }
                    }
                } else {
                    // Non-blocking `prune.at` path: no fresh `curate-bg` draft ready yet — return
                    // immediately so the user's turn never stalls (background curate runs instead).
                    return Ok(false);
                }
            }
        };

        let rotates_fresh = self.config.model.api == provider::agy::API;
        let (elig_res_tokens, elig_tc_tokens) = {
            let projection = self.session.projection();
            let res: u64 = crate::prune::eligible_candidates(&projection, settings.prune).iter().map(|c| c.est_tokens).sum();
            let tc = crate::prune::eligible_toolcall_tokens(&projection, settings.prune);
            (res, tc)
        };
        if planned.is_empty() && !rotates_fresh && elig_tc_tokens == 0 {
            self.record_prune_diag("skipped-empty-plan", source_label, threshold, reported_tokens.unwrap_or(0), reported_tokens.unwrap_or(0), elig_res_tokens, elig_tc_tokens)?;
            return Ok(false);
        }
        let preview_threshold = if source_label == "model-compact-bg" {
            let live_est = reported_tokens.unwrap_or_else(|| {
                let projection = self.session.projection();
                let branch = self.session.path_to_leaf();
                compaction::estimate_projected_context_tokens(&projection, &branch).tokens
            });
            threshold.max(live_est)
        } else {
            threshold
        };
        let preview = {
            let projection = self.session.projection();
            let branch = self.session.path_to_leaf();
            crate::prune::validate_and_preview(&projection, &branch, &planned, settings.prune, preview_threshold, reported_tokens, rotates_fresh)
        };
        match preview {
            crate::prune::PreviewOutcome::Commit(commit) => {
                let mut bases = self.session.next_bases(commit.edits.len() + 1).into_iter();
                let mut batch: Vec<SessionEntry> = Vec::with_capacity(commit.edits.len() + 1);
                for (target_id, replacement) in commit.edits {
                    batch.push(SessionEntry::ContextEdit {
                        base: bases.next().expect("allocated base"),
                        target_id,
                        replacement,
                    });
                }
                batch.push(SessionEntry::Custom {
                    base: bases.next().expect("allocated base"),
                    custom_type: crate::prune::RECORD_TYPE.into(),
                    data: Some(json!({
                        "source": source_label,
                        "threshold": threshold,
                        "condensedSpans": commit.condensed_spans,
                        "condensedSteps": commit.condensed_steps,
                        "dropped": commit.dropped,
                        "noted": commit.noted,
                        "toolCallsTrimmed": commit.tool_calls_trimmed,
                        "tokensBefore": commit.before_tokens,
                        "tokensAfter": commit.after_tokens,
                        "items": commit.items,
                    })),
                });
                self.session.append_batch(batch.clone()).map_err(|error| format!("Could not write context prune batch: {error}"))?;
                for entry in batch {
                    (self.emit)(&Event::EntryAppended { entry });
                }
                if self.config.model.api == provider::agy::API {
                    provider::agy::invalidate_after_prune(&self.session).await?;
                }
                self.reset_prune();
                // Tier 1 prune/rotate starts a fresh prefix anyway, so refresh `<project_recent>`
                // (including the live project ledger) and any updated rules/tools right now.
                if let Some(system) = self.prompt_update().await {
                    let message = AgentMessage::System(system);
                    (self.emit)(&Event::MessageStart { message: message.clone() });
                    (self.emit)(&Event::MessageEnd { message: message.clone() });
                    self.session.append_message(message).map_err(|error| format!("Could not write refreshed prompt: {error}"))?;
                }
                Ok(true)
            }
            crate::prune::PreviewOutcome::Insufficient { before_tokens, after_tokens } => {
                self.record_prune_diag("insufficient", source_label, threshold, before_tokens, after_tokens, elig_res_tokens, elig_tc_tokens)?;
                Ok(false)
            }
        }
    }

    // Record a lightweight non-LLM diagnostic entry whenever Tier 1 pruning skips or returns
    // insufficient savings so `piccosta telemetry` can audit prune firing and reclamation across sessions.
    fn record_prune_diag(
        &mut self,
        outcome: &str,
        source: &str,
        threshold: u64,
        before_tokens: u64,
        after_tokens: u64,
        eligible_result_tokens: u64,
        eligible_toolcall_tokens: u64,
    ) -> Result<(), String> {
        let entry = SessionEntry::Custom {
            base: self.session.next_base(),
            custom_type: crate::prune::DIAG_TYPE.into(),
            data: Some(json!({
                "outcome": outcome,
                "source": source,
                "threshold": threshold,
                "tokensBefore": before_tokens,
                "tokensAfter": after_tokens,
                "eligibleResultTokens": eligible_result_tokens,
                "eligibleToolCallTokens": eligible_toolcall_tokens,
            })),
        };
        self.session.append(entry.clone()).map_err(|error| format!("Could not write prune diagnostic: {error}"))?;
        (self.emit)(&Event::EntryAppended { entry });
        Ok(())
    }

    // Compact now (agent-session.ts _runAutoCompaction): summarize what's before the cut, write
    // the compaction entry with the user's own words pinned onto pi's summary (pintask.rs), and
    // report it. A failure is reported and leaves the session as it was. Output: whether to ask the
    // model again, which only an overflow recovery does.
    async fn run_auto_compaction(&mut self, reason: Reason, will_retry: bool, instructions: Option<&str>) -> Result<bool, String> {
        if provider::is_external_agent(&self.config.model.api) { return Err(provider::acp_client::NO_COMPACTION.into()); }
        let Some(mut preparation) = compaction::prepare(&self.session, self.config.compaction) else { return Ok(false) };
        (self.emit)(&Event::CompactionStart { reason });
        // A session that keeps the project's ledger compacts with the user's words pinned and the
        // ledger's newest entries, whatever pintask's setting; any other as pintask says.
        let keeps_ledger = crate::manager::keeps_ledger(&self.session);
        let pinning = pintask::enabled() || keeps_ledger;
        let previous_status = if pinning { pintask::strip_previous_block(&mut preparation, &self.session.path_to_leaf()) } else { "none" };

        self.apply_pending_settings();
        let mut messages = self.session.context().messages;
        self.clear_edited_usage(&mut messages);
        let reply_room = if self.config.model.provider == provider::claude::PROVIDER { 0 } else { self.config.compaction.reserve_tokens };
        let context_window = self.config.model.compaction_window(reply_room);
        // Fitting summaries extend the held request unchanged. An oversized legacy direction
        // can prevent fitting even on a smaller model; strip it only from this request copy.
        if context_window > 0 && compaction::summary_request_tokens(&messages, &self.config.model, &self.session, &self.config.thinking_level, instructions) > context_window.saturating_sub(reply_room) {
            compaction::strip_legacy_direction(&mut messages);
        }
        let cancel = self.cancel.child_token();
        let model = &self.config.model;
        let credential = auth::credential_for(&model.provider, self.config.registry.provider_config(&model.provider), &self.config.credentials).await;
        let outcome = match credential {
            Err(error) => Err(error),
            Ok(credential) => {
                // Ask at the end of the session's request; unchanged prefixes can use its cache.
                // A context past the model's window (an overflow, or a switch to a smaller
                // model) is cut to fit first (compaction::fit); the bridge's window already keeps
                // room for the reply.
                if context_window > 0 {
                    compaction::fit(&mut messages, context_window.saturating_sub(reply_room), model, &self.session, &self.config.thinking_level, instructions);
                }
                let source_dates = compaction::source_dates(&self.session, &messages);
                let messages = crate::message::to_model_messages(&messages, self.session.header().notice_token.as_deref());
                let response = compaction::summarize_in_place(Self::request(&self.config, &self.request_session(), &messages, &credential, cancel.clone(), self.ownership.clone()), instructions, &source_dates).await;
                // A local refusal spent nothing and must leave the journal unchanged.
                if !response.request_not_sent {
                    let entry = SessionEntry::Usage { base: self.session.next_base(), kind: "compaction".into(), provider: response.provider.clone(), model: response.model.clone(),
                        usage: response.usage.clone(), note: None };
                    let id = self.session.append(entry.clone()).map_err(|error| format!("Could not write the session: {error}"))?;
                    (self.emit)(&Event::EntryAppended { entry });
                    self.check_cache(&id, &response)?;
                }
                compaction::accept_summary(&preparation, response)
            }
        };

        let summary = match outcome {
            Ok(summary) if !cancel.is_cancelled() => summary,
            outcome => {
                let aborted = cancel.is_cancelled();
                let error_message = match outcome {
                    Err(error) if !aborted => Some(match reason {
                        Reason::Overflow => format!("Context overflow recovery failed: {error}"),
                        Reason::Manual => format!("Compaction failed: {error}"),
                        _ => format!("Auto-compaction failed: {error}"),
                    }),
                    _ => None,
                };
                (self.emit)(&Event::CompactionEnd { reason, result: None, aborted, will_retry: false, error_message });
                return Ok(false);
            }
        };

        let write_error = |error: std::io::Error| format!("Could not write the session: {error}");
        let ledger = if self.config.context_files { crate::manager::ledger_view(&self.config.ledger_home) } else { String::new() };
        let pin = pinning.then(|| pintask::pin(&self.session.path_to_leaf(), &preparation, reason, &summary.summary, previous_status, &ledger));
        let stored_summary = format!("{}{}", summary.summary, pin.as_ref().map_or("", |pin| pin.block.as_str()));
        let compaction_id = self
            .session
            .append_compaction(
                stored_summary.clone(),
                summary.first_kept_entry_id.clone(),
                summary.tokens_before,
                Some(summary.details.clone()),
                Some(false),
                None,
            )
            .map_err(write_error)?;
        self.reset_prune();
        // The compacted context starts a new cache anyway, so the prompt is brought up to date now,
        // before the first response on it: a compaction inside a tool loop goes straight on to the
        // next response, and an update left for the next run would rewrite the cache a second time.
        if let Some(system) = self.prompt_update().await {
            let message = AgentMessage::System(system);
            (self.emit)(&Event::MessageStart { message: message.clone() });
            (self.emit)(&Event::MessageEnd { message: message.clone() });
            self.session.append_message(message).map_err(write_error)?;
        }
        if let Some(pin) = &pin {
            let stats_id = self.session.append_custom(pintask::STATS_ENTRY, Some(pin.stats(&compaction_id))).map_err(write_error)?;
            if let Some(entry) = self.session.entry(&stats_id).cloned() {
                (self.emit)(&Event::EntryAppended { entry });
            }
        }
        let estimated_tokens_after: u64 = self.session.context().messages.iter().map(compaction::estimate_tokens).sum();
        let result = json!({
            "summary": stored_summary,
            "firstKeptEntryId": summary.first_kept_entry_id,
            "tokensBefore": summary.tokens_before,
            "estimatedTokensAfter": estimated_tokens_after,
            "usage": summary.usage,
            "details": summary.details,
        });
        (self.emit)(&Event::CompactionEnd { reason, result: Some(result), aborted: false, will_retry, error_message: None });
        Ok(will_retry)
    }

    // Whether the `context` tool is reachable in this session (directly or inside `python`).
    fn has_context_tool(&self) -> bool {
        if provider::is_external_agent(&self.config.model.api) {
            return false;
        }
        self.config.tools.iter().any(|tool| tool.name() == tools::context::NAME)
            || (self.config.tools.iter().any(|tool| tool.name() == tools::python::NAME)
                && self.config.tool_shared.python.unbound().iter().any(|tool| tool.name() == tools::context::NAME))
    }

    // After a ContextEdit, earlier assistant usage no longer reflects the active context size.
    // Clear it on the ephemeral request copy so provider output-token budgeting measures the real
    // shrunk projection instead of capping output against pre-prune usage.
    fn clear_edited_usage(&self, messages: &mut [AgentMessage]) {
        let branch = self.session.path_to_leaf();
        let last_edit = branch.iter().rposition(|entry| matches!(entry, SessionEntry::ContextEdit { .. }));
        let last_usage = branch.iter().rposition(|entry| matches!(
            entry,
            SessionEntry::Message { message: AgentMessage::Assistant(reply), .. }
                if !matches!(reply.stop_reason, StopReason::Aborted | StopReason::Error)
                    && provider::estimate::context_tokens(&reply.usage) > 0
        ));
        if let Some(edit_at) = last_edit && last_usage.is_none_or(|usage_at| edit_at > usage_at) {
            for message in messages {
                if let AgentMessage::Assistant(reply) = message {
                    reply.usage = Usage::default();
                }
            }
        }
    }

    // Snapshot the active context for `context` tool calls in this turn.
    fn snapshot_context(&self, current_assistant_id: &str) -> Option<u64> {
        if !self.has_context_tool() {
            return None;
        }
        let projection = self.session.projection();
        let threshold = self.compact_threshold();
        Some(self.config.tool_shared.context.begin_turn(&projection, current_assistant_id, self.config.model.context_window, threshold))
    }

    // Commit any append-only ContextEdit entries queued by `context` calls during this turn.
    fn append_context_edits(&mut self, current_assistant_id: &str) -> Result<(), String> {
        let edits = self.config.tool_shared.context.end_turn();
        if edits.is_empty() {
            return Ok(());
        }
        let valid_targets: std::collections::HashSet<String> = self
            .session
            .projection()
            .into_iter()
            .filter(|entry| {
                entry.source.id() != current_assistant_id
                    && !entry.messages.is_empty()
                    && !matches!(entry.source, SessionEntry::Compaction { .. })
                    && !matches!(entry.messages.first(), Some(AgentMessage::System(_) | AgentMessage::CompactionSummary(_) | AgentMessage::User(_)))
            })
            .map(|entry| entry.source.id().to_string())
            .collect();
        let kept: Vec<_> = edits.into_iter().filter(|edit| valid_targets.contains(&edit.target_id)).collect();
        if !kept.is_empty() {
            let mut bases = self.session.next_bases(kept.len()).into_iter();
            let batch: Vec<SessionEntry> = kept
                .into_iter()
                .map(|edit| SessionEntry::ContextEdit {
                    base: bases.next().expect("allocated base"),
                    target_id: edit.target_id,
                    replacement: edit.replacement,
                })
                .collect();
            self.session.append_batch(batch.clone()).map_err(|error| format!("Could not write context edits: {error}"))?;
            for entry in batch {
                (self.emit)(&Event::EntryAppended { entry });
            }
            self.reset_prune();
        }
        Ok(())
    }

    fn compact_threshold(&self) -> u64 {
        let context_window = self.config.model.compaction_window(self.config.compaction.reserve_tokens);
        let by_window = context_window.saturating_sub(self.config.compaction.reserve_tokens);
        let is_agy = self.config.model.api == provider::agy::API;
        let effective_at = self
            .config
            .compaction
            .compact_at
            .map(|at| if is_agy { at.min(provider::agy::MAX_SAFE_COMPACT_AT) } else { at })
            .or_else(|| is_agy.then_some(provider::agy::DEFAULT_COMPACT_AT));
        match effective_at {
            Some(at) if by_window > 0 => at.min(by_window),
            Some(at) => at,
            None => by_window,
        }
    }

    // Effective Tier 1 pruning threshold: `compaction.prune.at` capped by `compact_threshold()`,
    // falling back to `compact_threshold()` when unset or on smaller-window models.
    fn prune_threshold(&self) -> u64 {
        let compact = self.compact_threshold();
        match self.config.compaction.prune.at {
            Some(at) if compact > 0 => at.min(compact),
            Some(at) => at,
            None => compact,
        }
    }

    // One-line runtime status appended to the last tool result so the model sees context pressure,
    // turn count, cost and elapsed time without invalidating earlier cached messages.
    fn context_meter(&self, turn: u32, started: Instant, runs: &[ToolRun]) -> Option<String> {
        let window = self.config.model.context_window;
        if window == 0 {
            return None;
        }
        let mut tokens = {
            let projection = self.session.projection();
            let branch = self.session.path_to_leaf();
            compaction::estimate_projected_context_tokens(&projection, &branch).tokens
        };
        for run in runs {
            let chars: usize = match &run.output {
                Ok(output) => output
                    .content
                    .iter()
                    .map(|block| match block {
                        Content::Text { text, .. } => crate::js::utf16_len(text),
                        Content::Image { .. } => 4800,
                        _ => 0,
                    })
                    .sum(),
                Err(message) => crate::js::utf16_len(message),
            };
            tokens += (chars as f64 / 4.0).ceil() as u64;
        }
        let pct = (tokens as f64 / window as f64 * 100.0).round() as u64;
        let threshold = self.compact_threshold();
        let prune_at = self.prune_threshold();
        let trigger = if prune_at > 0 && prune_at < threshold { prune_at } else { threshold };
        let compact_note = if self.config.compaction.enabled && threshold > 0 && tokens * 2 >= trigger {
            if prune_at > 0 && prune_at < threshold {
                format!(", prune ~{}, compact ~{}", tools::context::format_tokens(prune_at), tools::context::format_tokens(threshold))
            } else {
                format!(", compact ~{}", tools::context::format_tokens(threshold))
            }
        } else {
            String::new()
        };
        let mut stats = crate::session::index::Statistics::default();
        for entry in self.session.entries() {
            stats.add(entry);
        }
        let cost = stats.cost();
        let cost_part = if !cost.unknown() && cost.total >= 0.005 {
            format!(" · {}", cost.dollars(2))
        } else {
            String::new()
        };
        let secs = started.elapsed().as_secs();
        Some(format!(
            "[context: {}/{} ({pct}%{compact_note}) · turn {turn}{cost_part} · {secs}s]",
            tools::context::format_tokens(tokens),
            tools::context::format_tokens(window),
        ))
    }

    // What the web tools stored during the batch, as "web-search-results" custom entries ahead of
    // the batch's results (pi-web-access appends them while its tools run).
    fn append_web_results(&mut self) -> Result<(), String> {
        for data in self.config.tool_shared.web.store.take_entries() {
            let id = self.session.append_custom(tools::web::store::SESSION_ENTRY_TYPE, Some(data)).map_err(|error| format!("Could not write the session: {error}"))?;
            if let Some(entry) = self.session.entry(&id).cloned() {
                (self.emit)(&Event::EntryAppended { entry });
            }
        }
        Ok(())
    }

    // What a tool call knows of the session: `session` borrowed for a turn's calls, None for one
    // from outside the turn (runtime.rs Outside), whose tools read the file instead.
    pub(crate) fn tool_context<'a>(&self, session: Option<&'a Session>) -> ToolContext<'a> {
        ToolContext {
            session,
            call_id: String::new(),
            cwd: self.config.cwd.clone(),
            session_id: self.session.id().to_string(),
            session_file: self.session.file().map(PathBuf::from),
            provider: self.config.model.provider.clone(),
            model_id: self.config.model.id.clone(),
            thinking_level: self.config.thinking_level.clone(),
            model_accepts_images: self.config.model.input.iter().any(|kind| kind == "image"),
            image_limits: tools::image::Limits::of(self.config.model.input_limits.as_ref()),
            cancel: self.cancel.clone(),
            updates: None,
            shared: self.config.tool_shared.clone(),
            gate: None,
            in_code: false,
            context_turn: None,
        }
    }

    fn refuse_truncated_calls(&mut self, assistant: &AssistantMessage) -> Vec<ToolRun> {
        let mut runs = Vec::new();
        for (index, block) in assistant.content.iter().enumerate() {
            let Content::ToolCall { external: false, id, name, arguments, .. } = block else { continue };
            (self.emit)(&Event::ToolExecutionStart { tool_call_id: id.clone(), tool_name: name.clone(), args: arguments.clone() });
            let run = ToolRun { index, call_id: id.clone(), name: name.clone(), output: Err(truncated_call_text(name)), duration_ms: None };
            Self::emit_tool_end(&mut self.emit, &run);
            runs.push(run);
        }
        runs
    }

    fn emit_tool_end(emit: &mut EventSink, run: &ToolRun) {
        let (result, is_error) = match &run.output {
            Ok(output) => (result_json(&output.content, &output.details), output.is_error),
            Err(message) => (result_json(&[Content::text(message.clone())], &Some(json!({}))), true),
        };
        emit(&Event::ToolExecutionEnd {
            tool_call_id: run.call_id.clone(),
            tool_name: run.name.clone(),
            result,
            is_error,
            duration_ms: run.duration_ms,
        });
    }

    // Run one response's tool calls (agent-loop.ts executeToolCallsParallel). Each call is
    // announced and checked in order; unknown tools and bad arguments fail right there. The rest
    // run at once, ending in whatever order they finish; the results come back in call order.
    async fn execute_tools(&mut self, assistant: &AssistantMessage, context_turn: Option<u64>) -> Vec<ToolRun> {
        let mut finished: Vec<Option<ToolRun>> = Vec::new();
        let mut pending = FuturesUnordered::new();
        let (update_sender, mut updates) = mpsc::unbounded_channel::<(usize, ToolUpdate)>();
        let mut calls: Vec<(String, String, Map<String, Value>)> = Vec::new();
        // A python cell's calls ask the gate through here, since only this loop holds it; with no
        // gate the cell applies the no-gate rule itself (python.rs).
        let (gate_sender, mut gate_asks) = mpsc::unbounded_channel::<tools::python::GateAsk>();
        let gate_sender = self.gate.is_some().then_some(gate_sender);
        let mut asking = FuturesUnordered::new();
        // The calls that run below (not refused, not `say`), by slot.
        let mut running = Vec::new();
        for block in &assistant.content {
            let Content::ToolCall { external: false, id, name, arguments, arguments_error, .. } = block else { continue };
            let slot = finished.len();
            finished.push(None);
            calls.push((id.clone(), name.clone(), arguments.clone()));
            (self.emit)(&Event::ToolExecutionStart { tool_call_id: id.clone(), tool_name: name.clone(), args: arguments.clone() });
            // An unknown tool, bad arguments or an abort fails the call right here.
            let checked = match self.config.tools.iter().find(|tool| tool.name() == name).cloned() {
                None => Err(format!("Tool {name} not found")),
                Some(_) if arguments_error.is_some() => Err(format!("Invalid arguments for tool \"{name}\": {}", arguments_error.as_deref().unwrap_or_default())),
                Some(tool) => tools::validate::validate(name, &tool.definition().parameters, &tool.prepare_arguments(arguments.clone()))
                    .and_then(|validated| if self.cancel.is_cancelled() { Err("Operation aborted".to_string()) } else { Ok((tool, validated)) }),
            };
            // The gate's answer for a call that passed the checks; an abort while it waits is an
            // abort.
            let checked = match (checked, self.gate.clone()) {
                (Ok((tool, validated)), Some(gate)) => tokio::select! {
                    allowed = gate(id.clone(), name.clone(), validated.clone(), tool.approval(&validated), tool.read_only()) => allowed.map(|()| (tool, validated)),
                    () = self.cancel.cancelled() => Err("Operation aborted".to_string()),
                },
                (Ok((tool, validated)), None) => match tool.approval(&validated) {
                    Some(question) => Err(format!("{question} No user approval is available here; the call was refused.")),
                    None => Ok((tool, validated)),
                },
                (checked, _) => checked,
            };
            let (tool, validated) = match checked {
                Ok(ready) => ready,
                Err(output) => {
                    let run = ToolRun { index: slot, call_id: id.clone(), name: name.clone(), output: Err(output), duration_ms: None };
                    Self::emit_tool_end(&mut self.emit, &run);
                    finished[slot] = Some(run);
                    continue;
                }
            };
            // `say` only enqueues. Execute it after approval but before advancing the batch,
            // so a refused call is silent and concurrent tools cannot reorder the spoken lines.
            if name == tools::say::NAME {
                let context = ToolContext { call_id: id.clone(), ..self.tool_context(Some(&self.session)) };
                let started = Instant::now();
                let output = tool.execute(validated, &context).await;
                let run = ToolRun { index: slot, call_id: id.clone(), name: name.clone(), output, duration_ms: Some(started.elapsed().as_millis() as u64) };
                Self::emit_tool_end(&mut self.emit, &run);
                finished[slot] = Some(run);
                continue;
            }
            // Each call gets its own update channel, tagged with its slot on the way out.
            let (sender, mut receiver) = mpsc::unbounded_channel::<ToolUpdate>();
            let forward = update_sender.clone();
            tokio::spawn(async move {
                while let Some(update) = receiver.recv().await {
                    if forward.send((slot, update)).is_err() {
                        break;
                    }
                }
            });
            let context = ToolContext { call_id: id.clone(), updates: Some(sender), gate: gate_sender.clone().map(|asks| tools::python::GateLink { asks, passes_unasked: self.gate_passes_unasked }), context_turn, ..self.tool_context(Some(&self.session)) };
            let (call_id, call_name) = (id.clone(), name.clone());
            running.push(slot);
            pending.push(async move {
                let started = Instant::now();
                let output = tool.execute(validated, &context).await;
                ToolRun { index: slot, call_id, name: call_name, output, duration_ms: Some(started.elapsed().as_millis() as u64) }
            });
        }
        drop(update_sender);
        drop(gate_sender);
        // On a voice call the filler hears what main is doing while these run, and when they end.
        let tools: Vec<(&str, &Map<String, Value>)> = running.iter().map(|&slot| (calls[slot].1.as_str(), &calls[slot].2)).collect();
        if !tools.is_empty() { crate::voice::working(&self.session, &tools, self.config.tool_shared.jobs.running_count()).await; }

        while !pending.is_empty() {
            tokio::select! {
                Some(run) = pending.next() => {
                    Self::emit_tool_end(&mut self.emit, &run);
                    let index = run.index;
                    finished[index] = Some(run);
                }
                Some(ask) = gate_asks.recv() => if let Some(gate) = self.gate.clone() {
                    asking.push(async move {
                        let allowed = gate(ask.call_id, ask.name, ask.arguments, ask.question, ask.read_only).await;
                        let _ = ask.answer.send(allowed);
                    });
                },
                Some(()) = asking.next() => {}
                Some((slot, update)) = updates.recv() => {
                    let (call_id, name, args) = &calls[slot];
                    (self.emit)(&Event::ToolExecutionUpdate {
                        tool_call_id: call_id.clone(),
                        tool_name: name.clone(),
                        args: args.clone(),
                        partial_result: result_json(&update.content, &update.details),
                    });
                }
            }
        }
        if !tools.is_empty() { crate::voice::working(&self.session, &[], self.config.tool_shared.jobs.running_count()).await; }
        finished.into_iter().flatten().collect()
    }
}

struct FailedResponse {
    entry_id: String,
    error: String,
    message: AssistantMessage,
}

struct RunOutcome {
    aborted: bool,
    retry: Option<FailedResponse>,
    // The run's last response and its entry, for the compaction check after it.
    last_assistant: Option<(AssistantMessage, String)>,
}

// The tool result message for a finished call (agent-loop.ts:934-950). A failure's text is its
// error message, with empty details, as pi records it.
fn tool_result_message(run: ToolRun) -> ToolResultMessage {
    let (content, details, is_error) = match run.output {
        Ok(output) => (output.content, output.details, output.is_error),
        Err(message) => (vec![Content::text(message)], Some(json!({})), true),
    };
    ToolResultMessage {
        tool_call_id: run.call_id,
        tool_name: run.name,
        content,
        details,
        usage: None,
        is_error,
        timestamp: clock::now_ms(),
        duration_ms: run.duration_ms.map(|ms| ms as f64),
    }
}
