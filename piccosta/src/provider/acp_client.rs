// ACP as a provider: the child owns its tools and login, piccosta owns the local transcript and
// the user's interactions. There is one bidirectional reader, including while an approval waits.

use super::{Interact, Interaction, Request, StreamEvent, acp_wire as wire, child::Child};
use crate::message::{AssistantMessage, Content, CostState, Message, StopReason, ToolResultMessage};
use crate::model::ProviderConfig;
use futures_util::{StreamExt, stream::FuturesUnordered};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex, MutexGuard};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

pub const API: &str = "acp";
pub const NOTE: &str = "piccosta-acp-note";
pub const NO_COMPACTION: &str = "Piccosta compaction is unavailable for ACP agents: they own their context. Use a new session or the agent's own context controls.";
pub(crate) const TEXT_ONLY_ERROR: &str = "This ACP client supports text prompts only";
pub(crate) const UNCERTAIN_STEER_ERROR: &str = "An earlier prompt or steered message was interrupted while being sent to the ACP agent; outcome uncertain, so it was not automatically resent. Resend it if the agent did not receive it.";
const UNCERTAIN_STEER_NOTE: &str = "An earlier prompt or steered message was interrupted while being sent to the ACP agent; outcome uncertain, so it was not automatically resent with this turn. Resend it if the agent did not receive it.";
// Default proactive compaction threshold for ACP sessions (well below agy's ~400k auto-wipe so
// piccosta writes the checkpoint and rotates to a fresh session/new first).
pub const DEFAULT_COMPACT_AT: u64 = 320_000;
// ACP server mode already gives a cancelled prompt five seconds to settle. A child that never
// acknowledges cancellation is closed, not reused with an outstanding prompt.
const CANCEL_WAIT: Duration = Duration::from_secs(5);
const PROTOCOL_VERSION: u64 = 1;
// ACP's existing defensive budget leaves room for large tool results, not an endless frame.
const FRAME_MAX_BYTES: usize = 16 * 1024 * 1024;

static LIVE: LazyLock<Mutex<HashMap<String, Connection>>> = LazyLock::new(Default::default);
// Fallback for rotated in-memory sessions (--no-session) that have no sidecar file on disk.
static ROTATED: LazyLock<Mutex<HashMap<String, Record>>> = LazyLock::new(Default::default);
static CLOSING: Mutex<Vec<tokio::task::JoinHandle<()>>> = Mutex::new(Vec::new());
fn live() -> MutexGuard<'static, HashMap<String, Connection>> {
    LIVE.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}
fn rotated() -> MutexGuard<'static, HashMap<String, Record>> {
    ROTATED.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

// What piccosta knows of the agent's conversation, beside the session file. The agent owns the
// conversation (Jack, 2026-11-24: "its just acping to tehir harness"): nothing here is a reason to
// refuse a message. `prints` is what the agent was last sent, written before the prompt goes, so a
// prompt whose outcome is unknown (in flight at a crash, a cancel) is never sent again; `replay` is
// what the agent last replayed of itself. `identity` is kept for reading the file, not checked.
#[derive(Clone, Serialize, Deserialize)]
struct PendingRotation {
    compaction_id: String,
    prints: Vec<String>,
    seed: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    ambiguous_legacy: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    carried_steered: Vec<String>,
}

#[derive(Clone, Serialize, Deserialize)]
struct Record {
    identity: String,
    #[serde(default)]
    system_prompt_hash: String,
    remote: String,
    prints: Vec<String>,
    replay: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    replay_tail: Option<Value>,
    in_flight: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    used: Option<u64>,
    // Set when the ACP agent compacts (usage drops or /compact runs); cleared once the next turn
    // prepends piccosta's ledger, direction and recent verbatim user turns to prevent amnesia.
    #[serde(default, skip_serializing_if = "is_false")]
    compacted: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    fresh_grounding: bool,
    // Piccosta-built checkpoint seed written when rotating an ACP session to a fresh conversation
    // before the external agent's own compaction fires; cleared only after the next prompt succeeds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    seed: Option<String>,
    // Canonical fingerprints of steered user messages confirmed written to the child while
    // `in_flight` is true; cleared once `prints` advances so crash recovery never replays them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    steered_prints: Vec<String>,
    // Canonical fingerprints of steered user messages persisted BEFORE writing to the child;
    // promoted to `steered_prints` once `child.write` succeeds, or rolled back on a clean write
    // error. Anything remaining here after a crash/cancel had uncertain wire delivery and is
    // surfaced explicitly rather than silently consumed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pending_steered_prints: Vec<String>,
    // Write-ahead staged compaction rotation: preserves old `remote`/`prints` until the matching
    // `compaction_id` lands in the session journal, enabling automatic rollback or roll-forward.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pending_rotation: Option<PendingRotation>,
    // Schema version of `prints`: 0 (absent in pre-upgrade sidecars) means legacy content-only
    // user hashes that also skipped all `request_not_sent` assistants; `PRINTS_VERSION` (2) means
    // modern `steer_id`/timestamp-keyed prints.
    #[serde(default, skip_serializing_if = "is_zero")]
    prints_version: u8,
}
const PRINTS_VERSION: u8 = 2;
fn is_false(value: &bool) -> bool { !*value }
fn is_zero(value: &u8) -> bool { *value == 0 }
impl Record {
    // Load replays one stream, not separate turns. Keep only its last text item so adjacent user
    // chunks still merge after empty/cancelled turns, without storing a second whole transcript.
    fn append_replay(&mut self, turn: Replay) {
        let mut normalized = Replay::default();
        if let Some(tail) = self.replay_tail.take() {
            self.replay.pop();
            normalized.items.push(tail);
        }
        for item in turn.items {
            if let (Some(role), Some(text)) = (item["role"].as_str(), item["text"].as_str()) {
                normalized.text(role, text);
            } else {
                normalized.items.push(item);
            }
        }
        self.replay_tail = normalized.items.last().filter(|item| item["role"].is_string()).cloned();
        self.replay.extend(normalized.prints());
    }
}

fn hash(mut value: Value) -> String {
    // JSON key order and the way a tool update was split are not differences in history.
    value.sort_all_objects();
    Sha256::digest(value.to_string()).iter().map(|byte| format!("{byte:02x}")).collect()
}
// Setup diagnostics never reached the agent. Every prefix/count operation must skip exactly
// the same messages; uncertain failures have no such marker and remain part of the history.
// Permanent local non-text rejections (`TEXT_ONLY_ERROR`) stay in the conversation boundary so a
// cold reopen (`session/new` clearing `prints`) never resurrects an already-rejected image.
fn conversation(messages: &[Message]) -> impl Iterator<Item = &Message> {
    messages.iter().filter(|message| {
        !matches!(message, Message::System(_))
            && !matches!(
                message,
                Message::Assistant(assistant)
                    if assistant.request_not_sent
                        && !matches!(assistant.error_message.as_deref(), Some(TEXT_ONLY_ERROR | UNCERTAIN_STEER_ERROR))
            )
    })
}
fn prints(messages: &[Message]) -> Vec<String> {
    conversation(messages)
        .filter_map(|message| {
            Some(match message {
                Message::System(_) => return None,
                Message::User(user) => steer_print(user),
                Message::Assistant(assistant) => hash(json!({"role": "assistant", "provider": assistant.provider, "model": assistant.model, "content": assistant.content, "stop": assistant.stop_reason})),
                Message::ToolResult(result) => hash(json!({"role": "toolResult", "id": result.tool_call_id, "content": result.content, "isError": result.is_error})),
            })
        })
        .collect()
}
fn legacy_user_print(user: &crate::message::UserMessage) -> String {
    hash(json!({"role": "user", "content": user.content.clone().into_blocks()}))
}
// Legacy pre-upgrade projection: skipped ALL `request_not_sent` assistants (including
// `TEXT_ONLY_ERROR`) and fingerprinted user messages by content alone. Returns `(conv_index, hash)`
// mapping each legacy entry back to its exact index in modern `conversation(messages)`.
fn legacy_prints_indexed(conversation: &[&Message]) -> Vec<(usize, String)> {
    conversation
        .iter()
        .enumerate()
        .filter_map(|(index, message)| {
            if matches!(message, Message::Assistant(assistant) if assistant.request_not_sent) {
                return None;
            }
            let digest = match message {
                Message::System(_) => return None,
                Message::User(user) => legacy_user_print(user),
                Message::Assistant(assistant) => hash(
                    json!({"role": "assistant", "provider": assistant.provider, "model": assistant.model, "content": assistant.content, "stop": assistant.stop_reason}),
                ),
                Message::ToolResult(result) => {
                    hash(json!({"role": "toolResult", "id": result.tool_call_id, "content": result.content, "isError": result.is_error}))
                }
            };
            Some((index, digest))
        })
        .collect()
}
fn steer_print(user: &crate::message::UserMessage) -> String {
    // Queued deliveries (`<queue_id>:<offset>`), companion voice notices
    // (`<steer_id>:voice-notice`), and live in-memory steers (`<uuid>`) have globally unique
    // immutable `steer_id`s, so fingerprinting by `steer_id` alone stays invariant to batch
    // timestamp rewrites (e.g. queued CustomMessage job reports) and notice insertion.
    match &user.steer_id {
        Some(id) => hash(json!({"role": "user", "steer_id": id})),
        None => hash(json!({
            "role": "user",
            "timestamp": user.timestamp,
            "content": user.content.clone().into_blocks(),
        })),
    }
}
pub(crate) fn user_prints(messages: &[Message]) -> Vec<String> {
    messages
        .iter()
        .filter_map(|message| match message {
            Message::User(user) => Some(steer_print(user)),
            _ => None,
        })
        .collect()
}
pub(crate) fn sidecar(file: &Path) -> PathBuf {
    let mut name = file.as_os_str().to_os_string();
    name.push(".acp.json");
    name.into()
}
fn save(path: Option<&Path>, record: &Record) -> Result<(), String> {
    let Some(path) = path else { return Ok(()) };
    let partial = path.with_extension(format!("{}.partial", uuid::Uuid::new_v4().simple()));
    let saved = (|| {
        crate::platform::private_dir(path.parent().ok_or("ACP record has no directory")?).map_err(|error| error.to_string())?;
        crate::auth::write_private_json(&partial, &serde_json::to_value(record).map_err(|error| error.to_string())?).map_err(|error| error.to_string())?;
        std::fs::File::open(&partial).and_then(|file| file.sync_all()).map_err(|error| error.to_string())?;
        std::fs::rename(&partial, path).map_err(|error| error.to_string())?;
        #[cfg(unix)]
        std::fs::File::open(path.parent().ok_or("ACP record has no directory")?).and_then(|dir| dir.sync_all()).map_err(|error| error.to_string())?;
        Ok(())
    })();
    if saved.is_err() {
        let _ = std::fs::remove_file(partial);
    }
    saved
}

fn persist_record(session_id: &str, file: Option<&Path>, record: &Record) -> Result<(), String> {
    if file.is_some() {
        save(file, record)
    } else {
        if !session_id.is_empty() {
            rotated().insert(session_id.into(), record.clone());
        }
        Ok(())
    }
}

fn store_live(session: &str, connection: Connection) {
    live().insert(session.into(), connection);
    rotated().remove(session);
}

struct Connection {
    session_id: String,
    child: Child,
    yolo_args: Vec<String>,
    next_id: u64,
    initialized: Value,
    state: Value,
    record: Record,
    file: Option<PathBuf>,
    acknowledged: Option<String>,
    // Why this connection's agent conversation is a new one when piccosta's session had another
    // (none was saved, the agent can't load one, or loading failed): said at the next turn's start.
    restarted: Option<String>,
    // While a turn's prompt runs: the user's messages the turn hands over for it, and where the
    // turn's events go.
    steer: Option<(super::Steering, mpsc::UnboundedSender<StreamEvent>)>,
}
impl Connection {
    fn spawn(session_id: &str, config: &ProviderConfig, cwd: &Path, record: Record, file: Option<PathBuf>, yolo_args: &[String]) -> Result<Self, String> {
        let (program, args) = config.command.split_first().filter(|(program, _)| !program.is_empty()).ok_or("ACP provider needs command (executable and argv) in models.json")?;
        let mut command = std::process::Command::new(program);
        command.args(args).args(yolo_args).current_dir(cwd);
        Ok(Self {
            session_id: session_id.into(),
            child: Child::start(command, true).map_err(|error| format!("ACP child: {error}"))?,
            yolo_args: yolo_args.to_vec(),
            next_id: 0,
            initialized: Value::Null,
            state: Value::Null,
            record,
            file,
            acknowledged: None,
            restarted: None,
            steer: None,
        })
    }

    // Keep dispatching notifications and requests while our response or a frontend answer is
    // outstanding. Cancellation drops every frontend waiter, replies to the child, then drains
    // all in-flight prompts. There is no automatic retry on a lost response.
    #[allow(clippy::too_many_arguments)]
    async fn call(
        &mut self,
        method: &str,
        params: Value,
        cancel: &CancellationToken,
        gate: (Option<Interact>, bool),
        allow_overlap: bool,
        late_steer: Option<(&super::SteerMessage, &mpsc::UnboundedSender<StreamEvent>)>,
        updates: &mut (dyn FnMut(Value) + Send),
    ) -> Result<Value, String> {
        let (interaction, yolo) = gate;
        let prev_pending_len = self.record.pending_steered_prints.len();
        if let Some((steered, _)) = late_steer {
            if !steered.prints.is_empty() {
                self.record.pending_steered_prints.extend(steered.prints.iter().cloned());
                persist_record(&self.session_id, self.file.as_deref(), &self.record)?;
            }
        }
        self.next_id += 1;
        let id = json!(self.next_id);
        let message = wire::request(id.clone(), method, params);
        let write_result = tokio::select! {
            result = self.child.write(&message) => result,
            () = cancel.cancelled() => Err("ACP request delivery interrupted; outcome uncertain".into()),
        };
        if let Err(error) = write_result {
            if late_steer.is_some() && self.record.pending_steered_prints.len() > prev_pending_len && !cancel.is_cancelled() {
                // Pipe write failed cleanly before ExternalSteered; undo pending_steered_prints so
                // the re-queued user message is not marked uncertain on the next turn.
                self.record.pending_steered_prints.truncate(prev_pending_len);
                let _ = persist_record(&self.session_id, self.file.as_deref(), &self.record);
            }
            return Err(error);
        }
        if let Some((steered, events)) = late_steer {
            if self.record.pending_steered_prints.len() > prev_pending_len {
                let confirmed: Vec<String> = self.record.pending_steered_prints.drain(prev_pending_len..).collect();
                self.record.steered_prints.extend(confirmed);
                let _ = persist_record(&self.session_id, self.file.as_deref(), &self.record);
            }
            updates(json!({"sessionUpdate": "user_message_chunk", "content": {"type": "text", "text": steered.text}}));
            let _ = events.send(StreamEvent::ExternalSteered);
        }
        let mut pending = FuturesUnordered::new();
        let mut waiting = HashMap::<String, (Value, String)>::new();
        let mut cancelled = false;
        let mut deadline = None;
        // Overlapping mid-turn steering is only enabled on providers verified to support it
        // (`allow_overlap`), and only after real assistant/tool activity has begun on the current
        // prompt (`activity_seen`), never during setup or back-to-back within milliseconds. All
        // sent prompt IDs stay tracked in `in_flight` until every one returns a terminal response.
        let mut steer = if method == "session/prompt" && allow_overlap { self.steer.clone() } else { None };
        let mut in_flight: Vec<Value> = vec![id];
        let mut last_ok: Option<Value> = None;
        let mut best_rank: u8 = 0;
        let mut first_stop_err: Option<String> = None;
        let mut first_err: Option<String> = None;
        let mut activity_seen = false;
        loop {
            tokio::select! {
                line = self.child.next_line(Some(FRAME_MAX_BYTES)) => {
                    let line = line.ok_or_else(|| format!("ACP child closed its output or exceeded the frame limit. {}", self.child.stderr_so_far()))?;
                    if line.trim().is_empty() { continue; }
                    let message: Value = serde_json::from_str(&line).map_err(|error| format!("Invalid ACP JSON: {error}"))?;
                    if !wire::valid(&message) { return Err("Invalid ACP JSON-RPC envelope".into()); }
                    if let Some(method) = message["method"].as_str() {
                        let params = message.get("params").cloned().unwrap_or_else(|| json!({}));
                        if method == "session/update" {
                            if params["sessionId"].as_str() == Some(&self.record.remote) {
                                let update = &params["update"];
                                if is_assistant_activity(update) {
                                    activity_seen = true;
                                }
                                self.notice(update);
                                updates(update.clone());
                            }
                        } else if let Some(request_id) = message.get("id") {
                            if !matches!(method, "session/request_permission" | "elicitation/create") {
                                self.child.write(&wire::error(request_id.clone(), -32601, "ACP client method is not supported", None)).await?;
                                continue;
                            }
                            if params["sessionId"].as_str() != Some(&self.record.remote) {
                                self.child.write(&wire::error(request_id.clone(), -32602, "Unknown session", None)).await?;
                                continue;
                            }
                            if method == "session/request_permission" {
                                activity_seen = true;
                                let mut call = params["toolCall"].clone();
                                call["sessionUpdate"] = "tool_call_update".into();
                                updates(call);
                            }
                            let request = Interaction { method: method.into(), params };
                            let request_id = request_id.clone();
                            if waiting.contains_key(&request_id.to_string()) { return Err("Duplicate ACP interaction ID".into()); }
                            waiting.insert(request_id.to_string(), (request_id.clone(), method.into()));
                            let interaction = interaction.clone();
                            pending.push(async move {
                                let answer = if cancelled {
                                    Ok(request.answer(None))
                                } else if let Some(interaction) = interaction {
                                    // The frontend's current mode overrides the startup flag.
                                    interaction(request.clone()).await
                                } else {
                                    Ok(request.unattended(yolo))
                                };
                                let answer = answer.and_then(|answer| {
                                    if request.method == "session/request_permission" {
                                        let outcome = answer.pointer("/outcome/outcome").and_then(Value::as_str);
                                        let selected = answer.pointer("/outcome/optionId").and_then(Value::as_str);
                                        if outcome != Some("cancelled") && !(outcome == Some("selected") && request.choices().iter().any(|(id, _)| Some(id.as_str()) == selected)) {
                                            return Err("Frontend selected an option the agent did not offer".into());
                                        }
                                    } else if !matches!(answer["action"].as_str(), Some("accept" | "decline" | "cancel")) {
                                        return Err("Invalid elicitation answer".into());
                                    }
                                    Ok(answer)
                                });
                                (request_id, answer)
                            });
                        }
                    } else if let Some(pos) = in_flight.iter().position(|pending_id| *pending_id == message["id"]) {
                        in_flight.remove(pos);
                        if let Some(error) = message.get("error") {
                            if first_err.is_none() {
                                first_err = Some(format!("ACP {method}: {error}"));
                            }
                        } else if method == "session/prompt" {
                            let result = message["result"].clone();
                            match parse_stop_reason(&result) {
                                Ok(reason) => {
                                    let rank = stop_priority(reason);
                                    if rank >= best_rank {
                                        best_rank = rank;
                                        last_ok = Some(result);
                                    }
                                }
                                Err(error) => {
                                    if first_stop_err.is_none() {
                                        first_stop_err = Some(error);
                                    }
                                }
                            }
                        } else {
                            last_ok = Some(message["result"].clone());
                        }
                        if in_flight.is_empty() {
                            if !waiting.is_empty() { return Err("ACP prompt ended with unanswered interactions; outcome uncertain".into()); }
                            if let Some(error) = first_err { return Err(error); }
                            if cancelled {
                                return Ok(last_ok.filter(|result| result["stopReason"] == "cancelled").unwrap_or_else(|| json!({"stopReason": "cancelled"})));
                            }
                            if let Some(error) = first_stop_err { return Err(error); }
                            return last_ok.ok_or_else(|| format!("ACP {method} ended without a result"));
                        }
                    }
                }
                Some((request_id, answer)) = pending.next(), if !pending.is_empty() => {
                    waiting.remove(&request_id.to_string());
                    let response = match answer {
                        Ok(answer) => wire::reply(request_id, answer),
                        Err(error) => wire::error(request_id, -32601, error, None),
                    };
                    self.child.write(&response).await?;
                }
                steered = async { match &steer { Some((from, _)) => from.lock().await.recv().await, None => std::future::pending().await } }, if !cancelled && steer.is_some() && activity_seen => {
                    let (Some(steered), Some((_, events))) = (steered, steer.clone()) else { steer = None; continue };
                    let prev_pending_len = self.record.pending_steered_prints.len();
                    if !steered.prints.is_empty() {
                        self.record.pending_steered_prints.extend(steered.prints.iter().cloned());
                        persist_record(&self.session_id, self.file.as_deref(), &self.record)?;
                    }
                    self.next_id += 1;
                    let next = json!(self.next_id);
                    if let Err(error) = self.child.write(&wire::request(next.clone(), method, json!({"sessionId": self.record.remote, "prompt": [{"type": "text", "text": steered.text}]}))).await {
                        if self.record.pending_steered_prints.len() > prev_pending_len {
                            self.record.pending_steered_prints.truncate(prev_pending_len);
                            let _ = persist_record(&self.session_id, self.file.as_deref(), &self.record);
                        }
                        return Err(error);
                    }
                    if self.record.pending_steered_prints.len() > prev_pending_len {
                        let confirmed: Vec<String> = self.record.pending_steered_prints.drain(prev_pending_len..).collect();
                        self.record.steered_prints.extend(confirmed);
                        let _ = persist_record(&self.session_id, self.file.as_deref(), &self.record);
                    }
                    in_flight.push(next);
                    activity_seen = false;
                    updates(json!({"sessionUpdate": "user_message_chunk", "content": {"type": "text", "text": steered.text}}));
                    let _ = events.send(StreamEvent::ExternalSteered);
                }
                () = cancel.cancelled(), if !cancelled => {
                    cancelled = true;
                    pending.clear();
                    for (_, (id, method)) in waiting.drain() {
                        let answer = if method == "session/request_permission" { super::permission_answer(None) } else { json!({"action": "cancel"}) };
                        self.child.write(&wire::reply(id, answer)).await?;
                    }
                    if method != "session/prompt" { return Err("ACP setup cancelled".into()); }
                    self.child.write(&wire::notification("session/cancel", json!({"sessionId": self.record.remote}))).await?;
                    deadline = Some(tokio::time::Instant::now() + CANCEL_WAIT);
                }
                () = async { if let Some(deadline) = deadline { tokio::time::sleep_until(deadline).await; } else { std::future::pending().await } } => return Err("ACP prompt did not settle after cancellation; child closed, outcome uncertain".into()),
            }
        }
    }

    async fn initialize(&mut self, cancel: &CancellationToken, elicitation: bool) -> Result<(), String> {
        let capabilities = if elicitation { json!({"elicitation": {"form": {}}}) } else { json!({}) };
        self.initialized = self
            .call(
                "initialize",
                json!({"protocolVersion": PROTOCOL_VERSION, "clientCapabilities": capabilities, "clientInfo": {"name": "piccosta", "version": env!("CARGO_PKG_VERSION")}}),
                cancel,
                (None, false),
                false,
                None,
                &mut |_| {},
            )
            .await?;
        if self.initialized["protocolVersion"] != PROTOCOL_VERSION {
            return Err("ACP agent did not negotiate protocol version 1".into());
        }
        Ok(())
    }

    // Open the agent's session, new or loaded, for the piccosta session in `session` (None: only
    // listing models), which the agent gets piccosta's own tools for as an MCP server (mcp.rs).
    // The agent's saved conversation is loaded and its replay taken as the truth; a new one is started
    // only when there's none, the agent can't load one, or loading it fails (`restarted` says why).
    async fn open(&mut self, config: &ProviderConfig, cwd: &Path, session: Option<&Path>, cancel: &CancellationToken) -> Result<(), String> {
        if !self.record.remote.is_empty() && self.initialized.pointer("/agentCapabilities/loadSession") != Some(&Value::Bool(true)) {
            self.restarted = Some("the agent can't load a saved conversation".into());
            self.record.remote.clear();
        }
        let mut params = json!({"cwd": cwd, "mcpServers": session.and_then(crate::mcp::server).into_iter().collect::<Vec<_>>()});
        if let Some(meta) = &config.session_meta { params["_meta"] = meta.clone(); }
        let mut replay = Replay::default();
        let loaded = if self.record.remote.is_empty() { None } else {
            let mut loading = params.clone();
            loading["sessionId"] = self.record.remote.clone().into();
            match self.call("session/load", loading, cancel, (None, false), false, None, &mut |update| replay.update(&update)).await {
                Ok(result) => Some(result),
                Err(error) if cancel.is_cancelled() => return Err(error),
                Err(_) => {
                    self.restarted = Some("the agent couldn't load the saved conversation".into());
                    None
                }
            }
        };
        let result = match loaded {
            // What the agent replays is the conversation; piccosta's record of it follows.
            Some(result) => {
                self.record.replay = replay.prints();
                self.record.replay_tail = None;
                result
            }
            None => {
                let result = self.call("session/new", params, cancel, (None, false), false, None, &mut |_| {}).await?;
                self.record.remote = result["sessionId"].as_str().filter(|id| !id.is_empty()).ok_or("ACP session/new returned no sessionId")?.into();
                self.record.used = None;
                self.record.fresh_grounding = true;
                if self.restarted.is_some() { self.record.compacted = true; }
                // Keep `prints` across a planned piccosta compaction rotation (`seed.is_some()`) or
                // an interrupted in-flight turn (`in_flight`), and always preserve steer delivery
                // markers across `session/new` fallback so `unsent()` never resends a prompt whose
                // effects may have already run in the lost remote conversation.
                if self.record.seed.is_none() && !self.record.in_flight {
                    self.record.prints.clear();
                    self.record.prints_version = PRINTS_VERSION;
                }
                (self.record.replay, self.record.replay_tail) = (Vec::new(), None);
                result
            }
        };
        self.state = result;
        persist_record(&self.session_id, self.file.as_deref(), &self.record)
    }

    // What an update to this conversation changes in the connection itself: the config options
    // the agent offers.
    fn notice(&mut self, update: &Value) {
        if update["sessionUpdate"] == "config_option_update" && update["configOptions"].is_array() { self.state["configOptions"] = update["configOptions"].clone(); }
    }

    #[allow(clippy::too_many_arguments)]
    async fn prompt_one(
        &mut self,
        request: &Request<'_>,
        text: &str,
        allow_overlap: bool,
        late_steer: Option<(&super::SteerMessage, &mpsc::UnboundedSender<StreamEvent>)>,
        events: &mpsc::UnboundedSender<StreamEvent>,
        update: &mut (dyn FnMut(Value) + Send),
    ) -> Result<(Value, bool), String> {
        let note = |data| { let _ = events.send(StreamEvent::AcpNote(data)); };
        let mut used = self.record.used;
        let mut compacted = false;
        // Antigravity doesn't forward permissions from the subagents it starts itself.
        let warn = !request.yolo && self.initialized.pointer("/agentCapabilities/_meta/antigravity").is_some();
        self.steer = allow_overlap.then(|| request.steering.clone().map(|from| (from, events.clone()))).flatten();
        let result = {
            let mut on_update = |event: Value| {
                match event["sessionUpdate"].as_str() {
                    Some("usage_update") => {
                        if let Some(after) = event["used"].as_u64()
                            && let Some(before) = used.replace(after).filter(|before| {
                                super::agy::context_dropped(*before, after)
                            })
                        {
                            compacted = true;
                            let text = format!("Agent compacted: {} → {} tokens of context", crate::cache::tokens(before), crate::cache::tokens(after));
                            note(json!({"text": text, "tokensBefore": before, "tokensAfter": after}));
                        }
                    }
                    Some("tool_call") if warn && event["name"] == "invoke_subagent" => {
                        note(json!({"text": "Antigravity's subagent permissions don't reach piccosta. A flagged call in one waits until stopped."}));
                    }
                    _ => {}
                }
                update(event);
            };
            self.call(
                "session/prompt",
                json!({"sessionId": self.record.remote, "prompt": [{"type": "text", "text": text}]}),
                &request.cancel,
                (request.interaction.clone(), request.yolo),
                allow_overlap,
                late_steer,
                &mut on_update,
            )
            .await
        };
        self.steer = None;
        self.record.used = used;
        if compacted {
            self.record.compacted = true;
            let _ = persist_record(&self.session_id, self.file.as_deref(), &self.record);
        }
        result.map(|value| (value, compacted))
    }

    async fn set(&mut self, id: &str, value: &str, cancel: &CancellationToken) -> Result<(), String> {
        let option = options(&self.state).into_iter().find(|option| option["id"] == id).ok_or_else(|| format!("ACP agent no longer offers config option {id}"))?;
        if !selections(&option).iter().any(|(id, _)| id == value) {
            return Err(format!("ACP option {id} does not offer value {value}"));
        }
        if option["currentValue"] == value {
            return Ok(());
        }
        let result = self.call("session/set_config_option", json!({"sessionId": self.record.remote, "configId": id, "value": value}), cancel, (None, false), false, None, &mut |_| {}).await?;
        if !result["configOptions"].is_array() {
            return Err("ACP set_config_option returned no configOptions".into());
        }
        self.state["configOptions"] = result["configOptions"].clone();
        if !options(&self.state).iter().any(|option| option["id"] == id && option["currentValue"] == value) {
            return Err(format!("ACP agent did not confirm {id}={value}"));
        }
        Ok(())
    }

    async fn configure(&mut self, config: &ProviderConfig, model: &str, effort: Option<&str>, cancel: &CancellationToken) -> Result<(), String> {
        let option = category(&self.state, "model").ok_or("ACP agent offered no model config option")?;
        self.set(option["id"].as_str().ok_or("ACP model option has no id")?, model, cancel).await?;
        // Model selection can replace the option IDs and their allowed efforts.
        if let Some(effort) = effort {
            let option = category(&self.state, "thought_level").ok_or("ACP agent no longer offers a thinking option")?;
            self.set(option["id"].as_str().ok_or("ACP effort option has no id")?, effort, cancel).await?;
        }
        for (id, value) in &config.config_options {
            if options(&self.state).iter().any(|option| option["id"] == *id && matches!(option["category"].as_str(), Some("model" | "thought_level"))) {
                return Err("Choose ACP model and thinking through piccosta, not configOptions".into());
            }
            self.set(id, value, cancel).await?;
        }
        Ok(())
    }
}

fn options(state: &Value) -> Vec<Value> {
    state["configOptions"].as_array().cloned().unwrap_or_default()
}
fn category(state: &Value, category: &str) -> Option<Value> {
    options(state).into_iter().find(|option| option["category"] == category)
}
fn selections(option: &Value) -> Vec<(String, String)> {
    option["options"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|entry| match entry["value"].as_str() {
            Some(value) => vec![(value.to_string(), entry["name"].as_str().unwrap_or(value).to_string())],
            None => selections(entry),
        })
        .collect()
}
// Discover on the existing background catalog refresh, never on the TUI input thread. Limits and
// prices aren't part of ACP's model list, so zero limits and an unknown cost mean not supplied.
pub async fn offered_models(config: &ProviderConfig) -> Result<Vec<Value>, String> {
    let cwd = std::env::current_dir().map_err(|error| error.to_string())?;
    let record = Record { identity: String::new(), remote: String::new(), prints: Vec::new(), replay: Vec::new(), replay_tail: None, in_flight: false, used: None, compacted: false, fresh_grounding: false, system_prompt_hash: String::new(), seed: None, steered_prints: Vec::new(), pending_steered_prints: Vec::new(), pending_rotation: None, prints_version: PRINTS_VERSION };
    let mut connection = Connection::spawn("", config, &cwd, record, None, &[])?;
    let cancel = CancellationToken::new();
    let listed = async {
        connection.initialize(&cancel, false).await?;
        connection.open(config, &cwd, None, &cancel).await?;
        let models = category(&connection.state, "model").map(|option| selections(&option)).unwrap_or_default();
        if models.is_empty() {
            return Err("ACP agent offered no selectable models".into());
        }
        let mut listed = Vec::new();
        for (id, name) in models {
            if !config.accepts_model(&id)? {
                continue;
            }
            connection.configure(config, &id, None, &cancel).await?;
            let efforts = category(&connection.state, "thought_level").map(|option| selections(&option)).unwrap_or_default();
            let thinking: Map<String, Value> = super::THINKING_LEVELS
                .into_iter()
                .map(|level| {
                    let offered = efforts.iter().find(|(id, _)| id == level || (level == "off" && id == "none"));
                    (level.into(), offered.map_or(Value::Null, |(id, _)| id.clone().into()))
                })
                .collect();
            listed.push(
                json!({"id": id, "name": name, "api": API, "input": ["text"], "reasoning": !efforts.is_empty(), "thinkingLevelMap": thinking, "contextWindow": 0, "maxTokens": 0}),
            );
        }
        Ok(listed)
    }
    .await;
    // The session opened only to read the list is closed where the agent can close one, so an agent
    // that keeps a history of them (agy) isn't left an empty conversation at every listing.
    if connection.initialized.pointer("/agentCapabilities/sessionCapabilities/close").is_some() && !connection.record.remote.is_empty() {
        let closing = json!({"sessionId": connection.record.remote});
        let _ = connection.call("session/close", closing, &cancel, (None, false), false, None, &mut |_| {}).await;
    }
    connection.child.close().await;
    listed
}

// Normalize replay independent of chunk sizes and tool-update boundaries. Only message text and
// tool records are promised by loadSession; plans, usage, titles and thinking are not history.
#[derive(Default)]
struct Replay {
    items: Vec<Value>,
}
impl Replay {
    fn text(&mut self, role: &str, text: &str) {
        if text.is_empty() {
            return;
        }
        if let Some(last) = self.items.last_mut().filter(|last| last["role"] == role) {
            if let Value::String(whole) = &mut last["text"] {
                whole.push_str(text);
            }
        } else {
            self.items.push(json!({"role": role, "text": text}));
        }
    }
    fn update(&mut self, update: &Value) {
        match update["sessionUpdate"].as_str() {
            Some("user_message_chunk") => self.text("user", update.pointer("/content/text").and_then(Value::as_str).unwrap_or_default()),
            Some("agent_message_chunk") => self.text("assistant", update.pointer("/content/text").and_then(Value::as_str).unwrap_or_default()),
            Some("tool_call" | "tool_call_update") => {
                let Some(id) = update["toolCallId"].as_str() else { return };
                let at = self.items.iter().position(|item| item["toolCallId"] == id).unwrap_or_else(|| {
                    self.items.push(json!({"toolCallId": id}));
                    self.items.len() - 1
                });
                for field in ["title", "kind", "status", "rawInput", "rawOutput", "content", "locations"] {
                    if let Some(value) = update.get(field) {
                        self.items[at][field] = value.clone();
                    }
                }
            }
            _ => {}
        }
    }
    fn prints(&self) -> Vec<String> {
        self.items.iter().cloned().map(hash).collect()
    }
}

// True when a `session/update` represents real assistant/tool activity (not config, command,
// synthetic user echo, or usage updates).
fn is_assistant_activity(update: &Value) -> bool {
    match update["sessionUpdate"].as_str() {
        Some("agent_message_chunk" | "agent_thought_chunk") => {
            update.pointer("/content/text").and_then(Value::as_str).is_some_and(|text| !text.is_empty())
        }
        Some("tool_call" | "tool_call_update") => true,
        _ => false,
    }
}

fn parse_stop_reason(response: &Value) -> Result<StopReason, String> {
    match response["stopReason"].as_str() {
        Some("end_turn") => Ok(StopReason::Stop),
        Some("cancelled") => Ok(StopReason::Aborted),
        Some("max_tokens" | "max_turn_requests") => Ok(StopReason::Length),
        other => Err(format!("Unknown ACP stop reason {other:?}; prompt will not be resent")),
    }
}

fn stop_priority(reason: StopReason) -> u8 {
    match reason {
        StopReason::Stop => 1,
        StopReason::Length => 2,
        StopReason::Aborted => 3,
        _ => 0,
    }
}

fn merge_stop_reason(current: StopReason, next: StopReason) -> StopReason {
    if stop_priority(next) > stop_priority(current) { next } else { current }
}

struct Turn<'a> {
    output: AssistantMessage,
    events: &'a mpsc::UnboundedSender<StreamEvent>,
    // The agent's calls still running, by id: where each sits in the step being written (None once
    // that step is saved), what the agent has reported of it, and the name it shows under.
    calls: HashMap<String, (Option<usize>, Value, String)>,
    finished: HashSet<String>,
    results: Vec<ToolResultMessage>,
    replay: Replay,
    // True once any real assistant text, thought, or tool activity has been observed in this turn
    // (including steps already flushed to the journal).
    had_activity: bool,
}
impl Turn<'_> {
    fn update(&mut self, update: Value) {
        if is_assistant_activity(&update) {
            self.had_activity = true;
        }
        self.replay.update(&update);
        match update["sessionUpdate"].as_str() {
            Some(kind @ ("agent_message_chunk" | "agent_thought_chunk")) => {
                let Some(text) = update.pointer("/content/text").and_then(Value::as_str) else { return };
                let thinking = kind == "agent_thought_chunk";
                let append = self.output.content.last().is_some_and(|block| matches!((block, thinking), (Content::Text { .. }, false) | (Content::Thinking { .. }, true)));
                if !append {
                    self.output.content.push(if thinking { Content::Thinking { thinking: String::new(), thinking_signature: None, redacted: None, update: None } } else { Content::text("") });
                    let index = self.output.content.len() - 1;
                    let _ = self.events.send(if thinking { StreamEvent::ThinkingStart { index } } else { StreamEvent::TextStart { index } });
                }
                let index = self.output.content.len() - 1;
                match &mut self.output.content[index] {
                    Content::Text { text: whole, .. } | Content::Thinking { thinking: whole, .. } => whole.push_str(text),
                    _ => {}
                }
                let _ = self.events.send(if thinking { StreamEvent::ThinkingDelta { index, delta: text.into() } } else { StreamEvent::TextDelta { index, delta: text.into() } });
            }
            Some("tool_call" | "tool_call_update") => self.tool(update),
            // A message the person sent into the turn: what the agent did before it is saved first,
            // so the session reads in the order it happened.
            Some("user_message_chunk") => self.flush(),
            Some("usage_update") => self.output.usage.reported = Some(update),
            _ => {}
        }
    }

    fn tool(&mut self, update: Value) {
        let Some(id) = update["toolCallId"].as_str().filter(|id| !id.is_empty()).map(str::to_string) else {
            return;
        };
        if self.finished.contains(&id) { return; }
        let fresh = !self.calls.contains_key(&id);
        let (index, raw, name) = self.calls.entry(id.clone()).or_insert_with(|| {
            let index = self.output.content.len();
            self.output.content.push(Content::ToolCall {
                external: true,
                id: id.clone(),
                name: String::new(),
                arguments: Map::new(),
                namespace: None,
                arguments_error: None,
                thought_signature: None,
            });
            (Some(index), json!({}), String::new())
        });
        if let (Some(raw), Some(update)) = (raw.as_object_mut(), update.as_object()) {
            raw.extend(update.clone());
        }
        // Named by its kind (execute, read, edit…): agy writes the whole command into the title, which
        // would be the name over several lines. The title's first line only when no kind says more.
        if name.is_empty() {
            let kind = raw["kind"].as_str().filter(|kind| !kind.is_empty() && *kind != "other");
            *name = kind.or_else(|| raw["title"].as_str().and_then(|title| title.lines().next())).unwrap_or("Agent tool").into();
        }
        let arguments = match raw.get("rawInput") {
            Some(Value::Object(arguments)) => arguments.clone(),
            Some(value) => Map::from_iter([("input".into(), value.clone())]),
            None => Map::new(),
        };
        let name = name.clone();
        // A call in the step being written carries what is known of it. One whose step is saved
        // already keeps what it was saved with; its updates and result go to whoever watches, and
        // the result to the next step.
        if let Some(index) = *index {
            if let Content::ToolCall { name: shown, arguments: given, .. } = &mut self.output.content[index] {
                (*shown, *given) = (name.clone(), arguments.clone());
            }
            if fresh {
                let _ = self.events.send(StreamEvent::ToolCallStart { index, id: id.clone(), name: name.clone() });
                let _ = self.events.send(StreamEvent::ExternalStart { id: id.clone(), name: name.clone(), arguments: arguments.clone() });
            }
            let _ = self.events.send(StreamEvent::ToolCallEnd { index, tool_call: self.output.content[index].clone() });
        }
        let content = tool_content(raw);
        if matches!(raw["status"].as_str(), Some("completed" | "failed")) {
            self.results.push(ToolResultMessage {
                tool_call_id: id.clone(),
                tool_name: name,
                content,
                details: Some(json!({"acp": reported(raw)})),
                usage: None,
                is_error: raw["status"] == "failed",
                timestamp: crate::clock::now_ms(),
                duration_ms: None,
            });
            self.calls.remove(&id);
            self.finished.insert(id);
            self.flush();
        } else {
            let _ = self.events.send(StreamEvent::ExternalUpdate { id, name, arguments, result: json!({"content": content, "details": {"acp": raw}}) });
        }
    }

    // Saves what the agent did since the last step: its words and its calls where it made them,
    // those still running included, and the results that have come. An agent that keeps work going
    // in the background can hold one prompt open for hours (transformerTesting, 2026-11-25: 16:12
    // to past 20:00 with nothing saved, so every window that opened it showed 16:12), so its work
    // is saved as it happens, not when the prompt ends.
    fn flush(&mut self) {
        if self.output.content.is_empty() && self.results.is_empty() { return; }
        for (index, ..) in self.calls.values_mut() { *index = None; }
        let _ = self.events.send(StreamEvent::ExternalStep { content: std::mem::take(&mut self.output.content), results: std::mem::take(&mut self.results) });
    }

    fn finish_calls(&mut self) {
        let pending: Vec<String> = self.calls.keys().cloned().collect();
        for id in pending {
            self.tool(json!({"sessionUpdate": "tool_call_update", "toolCallId": id, "status": "failed", "content": [{"type": "content", "content": {"type": "text", "text": "Outcome unknown: ACP prompt ended without a terminal tool result."}}]}));
        }
    }
}
// What the session keeps of an agent's report of a finished call: which call, how it ended, its kind
// and the places it touched, for a piccosta serving ACP to send on as the call's last update
// (acp.rs) and its runtime to tell the agent's calls from its own (runtime.rs). Its input, output,
// diffs and title are the call's arguments and the result's content already, and the updates
// before it brought them to whoever watched; kept again they were most of a session's file.
fn reported(raw: &Value) -> Value {
    const KEPT: [&str; 4] = ["toolCallId", "status", "kind", "locations"];
    Value::Object(KEPT.iter().filter_map(|key| Some((key.to_string(), raw.get(*key)?.clone()))).collect())
}

fn tool_content(raw: &Value) -> Vec<Content> {
    let text: Vec<String> = raw["content"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|content| content.pointer("/content/text").and_then(Value::as_str).map(str::to_string).unwrap_or_else(|| content.to_string()))
        .collect();
    vec![Content::text(if text.is_empty() { raw.get("rawOutput").map_or(String::new(), Value::to_string) } else { text.join("\n") })]
}

pub async fn stream(request: &Request<'_>, events: &mpsc::UnboundedSender<StreamEvent>) -> AssistantMessage {
    let mut turn = Turn { output: super::new_output(request.model, API), events, calls: HashMap::new(), finished: HashSet::new(), results: Vec::new(), replay: Replay::default(), had_activity: false };
    turn.output.usage.cost.state = CostState::Unknown;
    turn.output.usage.tokens_unknown = true;
    turn.output.request_not_sent = true;
    let _ = events.send(StreamEvent::Start);
    let result = run(request, &mut turn).await;
    turn.finish_calls();
    super::settle(request, &mut turn.output, result);
    turn.output
}
async fn run(request: &Request<'_>, turn: &mut Turn<'_>) -> Result<(), String> {
    let config = request.provider_config.ok_or("ACP provider has no models.json command")?;
    if request.in_place {
        return Err(NO_COMPACTION.into());
    }
    let session = request.session_id.ok_or("ACP needs a local session identity")?;
    let current = prints(request.messages);
    let mut connection = connect(request, config, session).await?;
    let (new, uncertain_steers, ambiguous_legacy) = unsent(&connection.record, &current, request.messages, request.session_file);
    let is_text_only_user = |message: &&Message| {
        matches!(message, Message::User(user) if user.content.clone().into_blocks().iter().all(|block| matches!(block, Content::Text { .. })))
    };
    let is_harness_notice_msg = |message: &&Message| {
        matches!(message, Message::User(user) if user.harness_notice)
    };
    if new.is_empty() || (uncertain_steers > 0 && new.iter().all(is_harness_notice_msg)) {
        if uncertain_steers > 0 {
            // Keep `pending_steered_prints` durable until `checkpoint()` syncs the journaled
            // `UNCERTAIN_STEER_ERROR` assistant entry, so a second crash cannot erase the warning.
            let response_id = uuid::Uuid::new_v4().to_string();
            turn.output.response_id = Some(response_id.clone());
            connection.acknowledged = Some(response_id);
            store_live(session, connection);
            return Err(UNCERTAIN_STEER_ERROR.into());
        }
        store_live(session, connection);
        return Err("Nothing new for the agent: what this session holds since its last reply was sent to it already.".into());
    }
    let text_only_new: Vec<&Message> = new.iter().copied().filter(is_text_only_user).collect();
    let skipped_non_text = text_only_new.len() < new.len();
    let has_substantive_text = text_only_new.iter().any(|message| !is_harness_notice_msg(message));
    if skipped_non_text && !has_substantive_text {
        // Defer advancing `prints` and retiring steer markers to `checkpoint()` so the journal
        // (including queue consumption, any `AcpNote`, and `TEXT_ONLY_ERROR`) is synced to disk
        // before updating the sidecar, keeping `seed` and `compacted` untouched and the live
        // connection intact.
        if uncertain_steers > 0 {
            let _ = turn.events.send(StreamEvent::AcpNote(json!({"text": UNCERTAIN_STEER_NOTE})));
        }
        let response_id = uuid::Uuid::new_v4().to_string();
        turn.output.response_id = Some(response_id.clone());
        connection.acknowledged = Some(response_id);
        store_live(session, connection);
        return Err(TEXT_ONLY_ERROR.into());
    }
    if uncertain_steers > 0 {
        let _ = turn.events.send(StreamEvent::AcpNote(json!({"text": UNCERTAIN_STEER_NOTE})));
    }
    if skipped_non_text {
        // A queued non-text message shared this turn with valid text prompt(s): surface a note for
        // the skipped attachment and still deliver the valid text prompts so they are never lost.
        let _ = turn.events.send(StreamEvent::AcpNote(json!({
            "text": "Skipped an unsupported non-text prompt (this ACP client supports text prompts only); sent the remaining text prompt."
        })));
    }
    let mut text = text_only_new
        .iter()
        .filter_map(|message| match message {
            Message::User(user) => Some(user.content.text()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n\n");
    let restarted = connection.restarted.take();
    if let Some(why) = &restarted {
        let note = format!("[piccosta: {why}, so this is a new agent conversation without the earlier messages.]\n\n");
        turn.update(json!({"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": note}}));
    }
    let seeded = connection.record.seed.clone();
    let reground = connection.record.compacted || restarted.is_some();
    let (system, system_prompt_hash) = super::agy::system_prompt(request);
    if seeded.is_some() || connection.record.fresh_grounding || reground || (!system.is_empty() && system_prompt_hash != connection.record.system_prompt_hash) {
        let times = new.iter().filter_map(|message| match message { Message::User(user) => Some(user.timestamp), _ => None });
        let header = super::agy::grounding(request, &system, seeded.as_deref(), reground && seeded.is_none(), times);
        let call = crate::voice::active_call_instructions(&crate::config::agent_dir(), request.session_file);
        text = std::iter::once(header).chain(call).chain(Some(text)).collect::<Vec<_>>().join("\n\n");
    }
    let effort = request.model.provider_thinking_level(request.thinking_level);
    connection.configure(config, &request.model.id, effort.as_deref(), &request.cancel).await?;
    turn.output.provider_thinking_level = effort;
    turn.replay.text("user", &text);
    // Keep `compacted`, `seed`, `steered_prints`, and `pending_steered_prints` durable until
    // `checkpoint()` syncs the journal before retiring steer delivery markers. Promote any
    // ambiguous pre-upgrade legacy tail into `pending_steered_prints` before replacing legacy
    // `prints` so a second crash before `checkpoint()` cannot erase the uncertainty warning.
    for print in ambiguous_legacy {
        if !connection.record.pending_steered_prints.contains(&print) {
            connection.record.pending_steered_prints.push(print);
        }
    }
    connection.record.prints = current;
    connection.record.prints_version = PRINTS_VERSION;
    connection.record.in_flight = true;
    persist_record(session, connection.file.as_deref(), &connection.record)?;
    // From here even a partial write is uncertain. Never classify it as a setup failure.
    turn.output.request_not_sent = false;
    // Count only real wire activity from the seeded prompt itself, never the local restart notice.
    turn.had_activity = false;
    let is_antigravity = connection.initialized.pointer("/agentCapabilities/_meta/antigravity").is_some();
    // Keep a seed-bearing or restarted prompt single-flight through its own terminal outcome so
    // queued follow-up messages wait and never race with fresh session startup.
    let allow_overlap_initial = is_antigravity && seeded.is_none() && restarted.is_none();
    let (response, mut compacted_during_turn) = connection
        .prompt_one(request, &text, allow_overlap_initial, None, turn.events, &mut |update| turn.update(update))
        .await?;
    let mut stop_reason = parse_stop_reason(&response)?;
    if seeded.is_some() {
        if stop_reason != StopReason::Aborted && !turn.had_activity {
            // Anomalous empty completion on a checkpoint-seeded turn: preserve the seed for
            // recovery (on disk or in ROTATED for fileless sessions) and drop the suspect child.
            connection.record.compacted |= compacted_during_turn;
            let _ = persist_record(session, connection.file.as_deref(), &connection.record);
            connection.child.close().await;
            return Err("ACP agent ended the compacted checkpoint turn with no output; checkpoint preserved for recovery.".into());
        }
        if stop_reason != StopReason::Aborted {
            connection.record.seed = None;
            persist_record(session, connection.file.as_deref(), &connection.record)?;
        }
    }
    // Drain any steering messages that waited during a single-flight prompt or arrived just as
    // the prompt settled. If it compacted, leave the batch unacknowledged: the outer turn
    // picks it up with fresh grounding before it is sent.
    while !compacted_during_turn
        && stop_reason != StopReason::Aborted
        && !request.cancel.is_cancelled()
        && let Some(late) = request.steering.as_ref().and_then(|from| from.try_lock().ok()?.try_recv().ok())
    {
        let (late_response, late_compacted) = connection
            .prompt_one(request, &late.text, false, Some((&late, turn.events)), turn.events, &mut |update| turn.update(update))
            .await?;
        compacted_during_turn |= late_compacted;
        let late_stop = parse_stop_reason(&late_response)?;
        stop_reason = merge_stop_reason(stop_reason, late_stop);
    }
    if stop_reason == StopReason::Aborted {
        connection.record.compacted |= compacted_during_turn;
    } else {
        connection.record.compacted = compacted_during_turn;
        connection.record.fresh_grounding = false;
        connection.record.system_prompt_hash = system_prompt_hash;
    }
    persist_record(session, connection.file.as_deref(), &connection.record)?;
    turn.output.stop_reason = stop_reason;
    // The agent ended its turn: a call it left open is marked unknown (finish_calls), not a reason
    // to fail the turn or drop the conversation.
    turn.finish_calls();
    connection.record.append_replay(std::mem::take(&mut turn.replay));
    let response_id = uuid::Uuid::new_v4().to_string();
    turn.output.response_id = Some(response_id.clone());
    connection.acknowledged = Some(response_id);
    store_live(session, connection);
    Ok(())
}
// The session's connection to its agent, as a turn or /compact needs it: the live one when its
// process runs with this request's permission flags, else a new process that loads the saved
// conversation, or starts a new one and says why at the next turn (`restarted`).
async fn connect(request: &Request<'_>, config: &ProviderConfig, session: &str) -> Result<Connection, String> {
    if !config.accepts_model(&request.model.id)? {
        return Err("ACP model refused by provider modelFilter".into());
    }
    if config.interactive_only && (!request.interactive || std::env::var_os(crate::tools::subagent::CHILD_ENV).is_some() || crate::manager::started_by_agent()) {
        return Err("This ACP provider permits user-picked interactive sessions only (interactiveOnly in models.json).".into());
    }
    let system = super::transcript::current_system_message(request.messages).map(|message| super::transcript::system_message_text(&message)).unwrap_or_default();
    // Kept in the record, not checked: a changed command, folder or instructions still loads the
    // same agent conversation. The permission flags that follow yolo aren't part of its identity.
    let identity = hash(json!([session, request.model.provider, config.command, config.session_meta, request.cwd, request.session_file, system]));
    let file = request.session_file.map(sidecar);
    let yolo_args = yolo_args(config, request.yolo);
    let mut connection = live().remove(session);
    // These args belong to the process, not its conversation. Close it before loading the same
    // saved session in a child with the right permission mode.
    let previous = if let Some(mut old) = connection.take_if(|old| old.yolo_args != yolo_args) {
        if old.file.is_none() {
            rotated().insert(session.into(), old.record.clone());
        }
        old.child.close().await;
        Some(old.record)
    } else { None };
    if let Some(connection) = connection {
        if connection.file.is_none() {
            rotated().insert(session.into(), connection.record.clone());
        }
        return Ok(connection);
    }
    let rotated_record = rotated().get(session).cloned();
    let mut record = if let Some(record) = previous { record } else if let Some(record) = rotated_record { record } else {
        match file.as_ref().map(std::fs::read_to_string).transpose() {
            Ok(Some(text)) => serde_json::from_str::<Record>(&text).map_err(|error| format!("ACP session record is unreadable: {error}"))?,
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => return Err(format!("ACP session record: {error}")),
            _ => Record { identity, remote: String::new(), prints: Vec::new(), replay: Vec::new(), replay_tail: None, in_flight: false, used: None, compacted: false, fresh_grounding: false, system_prompt_hash: String::new(), seed: None, steered_prints: Vec::new(), pending_steered_prints: Vec::new(), pending_rotation: None, prints_version: PRINTS_VERSION },
        }
    };
    reconcile_pending_rotation(&mut record, session, file.as_deref(), request.session_file)?;
    if record.used.is_none() && !record.remote.is_empty() {
        record.used = request.messages.iter().rev().find_map(|message| match message {
            Message::Assistant(reply) if reply.api == API && reply.provider == request.model.provider => reply.usage.reported.as_ref()?.get("used")?.as_u64(),
            _ => None,
        });
    }
    // A session with history and no agent conversation (it ran on another model until now, or
    // its record is gone) starts one, and says the agent hasn't seen what came before. A planned
    // piccosta compaction rotation (`seed.is_some()`) is silent and carries its own checkpoint.
    let unseen = record.remote.is_empty() && record.seed.is_none() && !request.fresh_conversation;
    let mut child = Connection::spawn(session, config, request.cwd, record, file, yolo_args)?;
    if unseen { child.restarted = Some("this session had no agent conversation".into()); }
    child.initialize(&request.cancel, request.elicitation).await?;
    child.open(config, request.cwd, request.session_file, &request.cancel).await?;
    Ok(child)
}
fn yolo_args(config: &ProviderConfig, yolo: bool) -> &[String] {
    if yolo { &config.yolo_args } else { &[] }
}

fn apply_rotation(record: &mut Record, pending: PendingRotation) {
    record.remote.clear();
    record.prints = pending.prints;
    record.prints_version = PRINTS_VERSION;
    // Keep `steered_prints` and `pending_steered_prints` across rotation: a crash after live
    // steering and before journaling `ExternalSteered` can leave that delivery queued while
    // compaction rotates on the pre-queue projection. Also carry forward any ambiguous
    // pre-upgrade legacy in-flight tail captured before replacing legacy `prints`.
    for print in pending.ambiguous_legacy {
        if !record.pending_steered_prints.contains(&print) {
            record.pending_steered_prints.push(print);
        }
    }
    for print in pending.carried_steered {
        if !record.steered_prints.contains(&print) {
            record.steered_prints.push(print);
        }
    }
    record.replay.clear();
    record.replay_tail = None;
    record.in_flight = false;
    record.used = None;
    record.compacted = false;
    record.seed = Some(pending.seed);
    record.pending_rotation = None;
}

// Reconcile any write-ahead `pending_rotation` left by an interrupted compaction: if its
// `compaction_id` is in the journal, sync the journal first before promoting the sidecar to the
// fresh seed; otherwise roll back to the intact prior remote conversation.
fn reconcile_pending_rotation(record: &mut Record, session_id: &str, sidecar_file: Option<&Path>, session_file: Option<&Path>) -> Result<(), String> {
    let Some(pending) = record.pending_rotation.as_ref() else { return Ok(()) };
    let landed = match session_file {
        Some(path) => crate::session::Session::read(path)
            .map_err(|error| format!("Could not verify pending ACP compaction rotation: {error}"))?
            .entry(&pending.compaction_id)
            .is_some(),
        None => false,
    };
    if landed {
        if let Some(path) = session_file {
            crate::session::Session::sync_path(path)
                .map_err(|error| format!("Could not sync session journal before promoting ACP compaction rotation: {error}"))?;
        }
        if let Some(pending) = record.pending_rotation.take() {
            apply_rotation(record, pending);
        }
    } else {
        record.pending_rotation = None;
    }
    persist_record(session_id, sidecar_file, record)
}

// Staged write-ahead ACP compaction rotation: writes `pending_rotation { compaction_id }` beside
// the intact old `remote`/`prints` BEFORE `append_compaction()`. If `append_compaction()` fails
// cleanly, `rollback()` restores the old sidecar; if `sync()` fails after append, `abandon().await`
// keeps `pending_rotation` on disk and drops the old live connection so recovery syncs and
// reconciles; if both succeed, `commit().await` promotes immediately.
#[allow(dead_code)]
pub(crate) struct StagedRotation {
    session_id: String,
    file: Option<PathBuf>,
    staged_record: Record,
    prev_disk: Option<Record>,
    prev_rotated: Option<Record>,
}

#[allow(dead_code)]
impl StagedRotation {
    pub(crate) async fn commit(mut self) {
        if let Some(pending) = self.staged_record.pending_rotation.take() {
            apply_rotation(&mut self.staged_record, pending);
        }
        // Best-effort promotion to the clean rotated record; if disk write fails after journal
        // sync, `pending_rotation` is already durable on disk and rolls forward on next connect.
        let _ = persist_record(&self.session_id, self.file.as_deref(), &self.staged_record);
        // Bind `old` before `if let` so the `live()` MutexGuard drops before awaiting child close.
        let old = live().remove(&self.session_id);
        if let Some(mut old) = old {
            old.child.close().await;
        }
    }

    // Leave `pending_rotation` durable on disk (or in `ROTATED`) and drop the old live connection
    // when journal sync had an uncertain outcome, forcing the next connect to sync and reconcile.
    pub(crate) async fn abandon(self) {
        let old = live().remove(&self.session_id);
        if let Some(mut old) = old {
            old.child.close().await;
        }
    }

    pub(crate) fn rollback(self) {
        if let Some(file) = self.file.as_deref() {
            match self.prev_disk {
                Some(prev) => { let _ = save(Some(file), &prev); }
                None => { let _ = std::fs::remove_file(file); }
            }
        } else {
            let mut map = rotated();
            match self.prev_rotated {
                Some(prev) => { map.insert(self.session_id, prev); }
                None => { map.remove(&self.session_id); }
            }
        }
    }
}

// Stage an ACP rotation to a brand-new remote conversation (`session/new`) seeded with piccosta's
// compaction checkpoint. Call `commit().await` after appending compaction to the journal, or
// `rollback()` if the journal write fails.
#[allow(dead_code)]
pub(crate) fn stage_rotate(session_id: &str, session_file: Option<&Path>, compaction_id: String, pre_messages: &[Message], queued_messages: &[Message], post_messages: &[Message], seed: String) -> Result<StagedRotation, String> {
    let file = session_file.map(sidecar);
    let prev_disk = match file.as_ref().map(std::fs::read_to_string).transpose() {
        Ok(Some(text)) => Some(serde_json::from_str::<Record>(&text).map_err(|error| format!("ACP session record is unreadable: {error}"))?),
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => return Err(format!("ACP session record: {error}")),
        _ => None,
    };
    let prev_rotated = if file.is_none() { rotated().get(session_id).cloned() } else { None };
    let from_live = live().get(session_id).map(|connection| connection.record.clone());
    let mut staged_record = from_live
        .or_else(|| prev_rotated.clone())
        .or_else(|| prev_disk.clone())
        .unwrap_or_else(|| Record { identity: String::new(), remote: String::new(), prints: Vec::new(), replay: Vec::new(), replay_tail: None, in_flight: false, used: None, compacted: false, fresh_grounding: false, system_prompt_hash: String::new(), seed: None, steered_prints: Vec::new(), pending_steered_prints: Vec::new(), pending_rotation: None, prints_version: PRINTS_VERSION });
    let mut pre_with_queued = pre_messages.to_vec();
    pre_with_queued.extend_from_slice(queued_messages);
    let (to_send, _, ambiguous_legacy) = unsent(&staged_record, &prints(&pre_with_queued), &pre_with_queued, session_file);
    let to_send_prints: HashSet<String> = to_send
        .iter()
        .filter_map(|message| match message {
            Message::User(user) => Some(steer_print(user)),
            _ => None,
        })
        .collect();
    // Preserve queued deliveries (and their expanded companion voice notices) already matched by
    // `staged_record.prints` across rotation so replacing `prints` with the pre-queue
    // post-compaction projection never resends them when the queue drains. Unmatched queued
    // prompts and fresh notices stay in `to_send_prints` and remain eligible to send.
    let mut carried_steered = Vec::new();
    for message in queued_messages {
        if let Message::User(user) = message {
            let print = steer_print(user);
            if !to_send_prints.contains(&print)
                && !ambiguous_legacy.contains(&print)
                && !staged_record.pending_steered_prints.contains(&print)
                && !staged_record.steered_prints.contains(&print)
                && !carried_steered.contains(&print)
            {
                carried_steered.push(print);
            }
        }
    }
    staged_record.pending_rotation = Some(PendingRotation {
        compaction_id,
        prints: prints(post_messages),
        seed,
        ambiguous_legacy,
        carried_steered,
    });
    if file.is_some() {
        save(file.as_deref(), &staged_record)?;
    } else {
        rotated().insert(session_id.into(), staged_record.clone());
    }
    Ok(StagedRotation { session_id: session_id.into(), file, staged_record, prev_disk, prev_rotated })
}

#[derive(Default)]
struct LegacyDroppedContext {
    before_steer_id: HashMap<String, Vec<Message>>,
    after_queued: Vec<Message>,
}

fn load_legacy_dropped(session_file: Option<&Path>) -> LegacyDroppedContext {
    let Some(path) = session_file else { return LegacyDroppedContext::default() };
    let Ok(session) = crate::session::Session::read(path) else { return LegacyDroppedContext::default() };
    let token = session.header().notice_token.as_deref();
    let (raw_before, raw_after) = session.legacy_dropped_tail();
    let before_steer_id = raw_before
        .into_iter()
        .map(|(key, msgs)| (key, crate::message::to_model_messages(&msgs, token)))
        .collect();
    let after_queued = crate::message::to_model_messages(&raw_after, token);
    LegacyDroppedContext { before_steer_id, after_queued }
}

// The user's messages the agent hasn't been sent: those after the longest prefix still matching
// what it was last sent (`prints`), and never before the session's last reply, so an edited,
// branched, cancelled, or partially rewound history never resends an already-dispatched prompt
// and never causes a refusal. Replies, tool results and errors in between are piccosta's own
// record of what the agent did, which it has. A saved step is already a reply for this fallback
// even if the host went down before the turn's last message.
fn unsent<'a>(record: &Record, current: &[String], messages: &'a [Message], session_file: Option<&Path>) -> (Vec<&'a Message>, usize, Vec<String>) {
    let conversation: Vec<&Message> = conversation(messages).collect();
    let after_last_reply = conversation
        .iter()
        .rposition(|message| !matches!(message, Message::User(_)))
        .map_or(0, |at| at + 1);
    let common_prefix = current.iter().zip(record.prints.iter()).take_while(|(a, b)| a == b).count();
    // Every pending steer marker represents an interrupted wire write: matched ones are excluded
    // from resending, and unmatched ones (e.g. an unjournaled in-memory steer) still trigger a
    // warning without suppressing any new prompt.
    let mut uncertain = record.pending_steered_prints.len();
    let mut ambiguous_legacy = Vec::new();
    let mut legacy_tail_prints: Vec<&str> = Vec::new();
    let is_legacy_prints = record.prints_version < PRINTS_VERSION && !record.prints.is_empty();
    let start = if is_legacy_prints {
        let legacy = legacy_prints_indexed(&conversation);
        let legacy_common = legacy.iter().zip(record.prints.iter()).take_while(|((_, a), b)| a == *b).count();
        let legacy_before_tail = legacy.iter().take_while(|(idx, _)| *idx < after_last_reply).count();
        if record.in_flight && legacy_common >= legacy_before_tail && record.prints.len() > legacy_before_tail {
            // Pre-upgrade content-only prints lack delivery identity, and an old batch may have
            // inserted a voice notice or rewritten a queued notice's `at` timestamp (even on the
            // very first turn where `legacy_before_tail == 0` and `legacy_common == 0`). Align
            // user messages after `after_last_reply` (interleaved with any journal-recorded
            // dropped queued deliveries) against the legacy in-flight tail in dispatch order so
            // unmatched or dropped earlier slots can never suppress a fresh delivery arriving later.
            legacy_tail_prints.extend(record.prints[legacy_before_tail..].iter().map(String::as_str));
            after_last_reply
        } else if !record.in_flight && legacy_common == record.prints.len() {
            (legacy[legacy_common - 1].0 + 1).max(after_last_reply)
        } else {
            after_last_reply
        }
    } else {
        common_prefix.max(after_last_reply)
    };
    let dispatched_prints: HashSet<&str> = record.prints.iter().map(String::as_str).collect();
    let mut skipped_steers: std::collections::VecDeque<&str> = record.steered_prints.iter().map(String::as_str).collect();
    let mut pending_steers: std::collections::VecDeque<&str> = record.pending_steered_prints.iter().map(String::as_str).collect();
    // Filter already-dispatched messages tracked by modern `steer_id` or confirmed/pending steer
    // markers first; anything left enters legacy order-preserving tail alignment if applicable.
    let mut tail_users: Vec<(&Message, &crate::message::UserMessage)> = Vec::new();
    for message in conversation.into_iter().skip(start) {
        let Message::User(user) = message else { continue };
        let print = steer_print(user);
        if !is_legacy_prints && user.steer_id.is_some() && dispatched_prints.contains(print.as_str()) {
            continue;
        }
        if let Some(pos) = skipped_steers.iter().position(|sent| *sent == print.as_str()) {
            skipped_steers.remove(pos);
            continue;
        }
        if let Some(pos) = pending_steers.iter().position(|pending| *pending == print.as_str()) {
            pending_steers.remove(pos);
            continue;
        }
        tail_users.push((message, user));
    }
    if legacy_tail_prints.is_empty() {
        let to_send = tail_users.into_iter().map(|(message, _)| message).collect();
        return (to_send, uncertain, ambiguous_legacy);
    }
    // Order-preserving legacy tail alignment with journal-dropped queue evidence:
    // Interleave any dropped queued deliveries at their chronological queue positions, then run an
    // exact monotone DP over a FIFO prefix maximizing `(total_exact, surviving_exact)` (ties to
    // earliest slots). Because the queue is strictly FIFO, any non-matching surviving message whose
    // timestamp is preserved (plain prompts AND `AgentMessage::User` notices like check-ins, lane
    // reports, and agent messages) ends the legacy batch immediately rather than skipping forward
    // to match a later identical-text prompt; only dropped entries (which may predate the turn) or
    // surviving queued non-voice `AgentMessage::Custom` notice envelopes (whose `at` timestamp is
    // rewritten to commit time by `SessionEntry::CustomMessage`) can bridge across slots inside the
    // batch. Within each interval strictly between anchors (and before the first non-matched
    // non-rewritable surviving message in the tail), assign ONLY that interval's unmatched slots to
    // surviving queued rewritable custom notice envelopes.
    let mut dropped_ctx = load_legacy_dropped(session_file);
    struct LegacyItem {
        msg_idx: Option<usize>,
        steer_id: Option<String>,
        legacy_hash: String,
        is_voice_notice: bool,
        is_rewritable_notice: bool,
    }
    let push_dropped = |items: &mut Vec<LegacyItem>, dropped: Vec<Message>| {
        for message in dropped {
            if let Message::User(du) = message {
                let is_voice_notice = du.steer_id.as_deref().is_some_and(|s| s.ends_with(":voice-notice"));
                items.push(LegacyItem {
                    msg_idx: None,
                    steer_id: du.steer_id.clone(),
                    legacy_hash: legacy_user_print(&du),
                    is_voice_notice,
                    is_rewritable_notice: false,
                });
            }
        }
    };
    let mut aligned_items: Vec<LegacyItem> = Vec::with_capacity(tail_users.len() + dropped_ctx.after_queued.len());
    let last_queued_pos = tail_users.iter().rposition(|(_, user)| user.steer_id.is_some());
    if last_queued_pos.is_none() && !dropped_ctx.after_queued.is_empty() {
        let after = std::mem::take(&mut dropped_ctx.after_queued);
        push_dropped(&mut aligned_items, after);
    }
    for (idx, (_, user)) in tail_users.iter().enumerate() {
        if let Some(id) = user.steer_id.as_deref()
            && let Some(dropped_before) = dropped_ctx.before_steer_id.remove(id)
        {
            push_dropped(&mut aligned_items, dropped_before);
        }
        let is_voice_notice = user.steer_id.as_deref().is_some_and(|s| s.ends_with(":voice-notice"));
        let is_rewritable_notice = user.steer_id.is_some() && user.rewritable_notice_envelope && !is_voice_notice;
        aligned_items.push(LegacyItem {
            msg_idx: Some(idx),
            steer_id: user.steer_id.clone(),
            legacy_hash: legacy_user_print(user),
            is_voice_notice,
            is_rewritable_notice,
        });
        if last_queued_pos == Some(idx) && !dropped_ctx.after_queued.is_empty() {
            let after = std::mem::take(&mut dropped_ctx.after_queued);
            push_dropped(&mut aligned_items, after);
        }
    }

    let k = aligned_items.len();
    let m = legacy_tail_prints.len();
    let has_companion: Vec<bool> = (0..k)
        .map(|i| {
            if aligned_items[i].is_voice_notice {
                return false;
            }
            let Some(id) = aligned_items[i].steer_id.as_deref() else { return false };
            let expected = format!("{id}:voice-notice");
            i + 1 < k
                && aligned_items[i + 1].msg_idx.is_some() == aligned_items[i].msg_idx.is_some()
                && aligned_items[i + 1].steer_id.as_deref() == Some(expected.as_str())
        })
        .collect();

    // DP score: `(total_exact, surviving_exact)`.
    // Actions:
    //   0 = stop batch (surviving item did not belong to the legacy batch; everything from here is new)
    //   1 = skip legacy slot `j` (lost/rewound legacy entry before `item[i]`)
    //   2 = exact match `item[i]` to slot `j` (plus companion voice notice if present)
    //   3 = bridge surviving queued rewritable custom notice envelope across slot `j` (rewritten `at` timestamp)
    //   4 = skip dropped item `i` (dropped before the legacy turn ran)
    let mut dp = vec![vec![(0usize, 0usize); m + 1]; k + 1];
    let mut choice = vec![vec![0u8; m + 1]; k + 1];
    for i in (0..k).rev() {
        for j in (0..m).rev() {
            let (mut best, mut act) = if aligned_items[i].msg_idx.is_none() {
                (dp[i + 1][j], 4u8)
            } else {
                ((0usize, 0usize), 0u8)
            };
            let skip_slot = dp[i][j + 1];
            if skip_slot > best {
                best = skip_slot;
                act = 1;
            }
            if aligned_items[i].is_rewritable_notice {
                let bridge = dp[i + 1][j + 1];
                if bridge > best {
                    best = bridge;
                    act = 3;
                }
            }
            if !aligned_items[i].is_voice_notice && aligned_items[i].legacy_hash == legacy_tail_prints[j] {
                let (next_i, next_j) = if has_companion[i] {
                    (i + 2, (j + 2).min(m))
                } else {
                    (i + 1, j + 1)
                };
                let (mut total, mut surv) = dp[next_i][next_j];
                total += 1;
                if aligned_items[i].msg_idx.is_some() {
                    surv += 1;
                }
                if (total, surv) >= best {
                    best = (total, surv);
                    act = 2;
                }
            }
            dp[i][j] = best;
            choice[i][j] = act;
        }
    }

    enum LegacyAnchorKind {
        Exact,
        VoiceNotice,
    }
    struct LegacyAnchor {
        item_idx: usize,
        slot_idx: Option<usize>,
        kind: LegacyAnchorKind,
    }
    let mut anchors: Vec<LegacyAnchor> = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < k && j < m {
        match choice[i][j] {
            0 => break,
            1 => j += 1,
            3 => {
                i += 1;
                j += 1;
            }
            4 => i += 1,
            _ => {
                anchors.push(LegacyAnchor { item_idx: i, slot_idx: Some(j), kind: LegacyAnchorKind::Exact });
                if has_companion[i] {
                    let voice_slot = if j + 1 < m { Some(j + 1) } else { None };
                    anchors.push(LegacyAnchor { item_idx: i + 1, slot_idx: voice_slot, kind: LegacyAnchorKind::VoiceNotice });
                    i += 2;
                    j = (j + 2).min(m);
                } else {
                    i += 1;
                    j += 1;
                }
            }
        }
    }

    let mut to_send: Vec<&Message> = Vec::with_capacity(tail_users.len());
    let mut item_start = 0usize;
    let mut slot_start = 0usize;
    for anchor in anchors {
        let mut gap_slots = anchor.slot_idx.map_or(0, |slot_idx| slot_idx.saturating_sub(slot_start));
        for item in &aligned_items[item_start..anchor.item_idx] {
            let Some(msg_idx) = item.msg_idx else { continue };
            let (message, user) = tail_users[msg_idx];
            if gap_slots > 0 && item.is_rewritable_notice {
                gap_slots -= 1;
                ambiguous_legacy.push(steer_print(user));
                uncertain += 1;
            } else {
                to_send.push(message);
            }
        }
        if let Some(msg_idx) = aligned_items[anchor.item_idx].msg_idx
            && matches!(anchor.kind, LegacyAnchorKind::Exact)
        {
            let (_, anchor_user) = tail_users[msg_idx];
            ambiguous_legacy.push(steer_print(anchor_user));
            uncertain += 1;
        }
        item_start = anchor.item_idx + 1;
        if let Some(slot_idx) = anchor.slot_idx {
            slot_start = slot_idx + 1;
        }
    }
    let mut tail_slots = m.saturating_sub(slot_start);
    let mut batch_ended = false;
    for item in &aligned_items[item_start..] {
        let Some(msg_idx) = item.msg_idx else { continue };
        let (message, user) = tail_users[msg_idx];
        if !batch_ended && tail_slots > 0 && item.is_rewritable_notice {
            tail_slots -= 1;
            ambiguous_legacy.push(steer_print(user));
            uncertain += 1;
        } else {
            batch_ended = true;
            to_send.push(message);
        }
    }
    (to_send, uncertain, ambiguous_legacy)
}

// The assistant and all external results are now on disk. Sync the session journal before
// advancing `prints` or retiring steer delivery markers so a durable sidecar can never outrun
// the journal entries it describes.
fn checkpoint_record(record: &mut Record, file: Option<&Path>, session: &crate::session::Session) -> Result<(), String> {
    session
        .sync()
        .map_err(|error| format!("Could not sync session journal before checkpointing ACP history: {error}"))?;
    let queued_now = session.queued();
    let mut still_queued: HashSet<String> = user_prints(&crate::message::to_model_messages(
        &queued_now,
        session.header().notice_token.as_deref(),
    ))
    .into_iter()
    .collect();
    for message in &queued_now {
        if let crate::message::AgentMessage::User(user) = message
            && user.voice.is_some()
            && let Some(id) = &user.steer_id
        {
            still_queued.insert(hash(json!({"role": "user", "steer_id": format!("{id}:voice-notice")})));
        }
    }
    let prev = record.clone();
    record.prints = prints(&crate::message::to_model_messages(&session.context().messages, session.header().notice_token.as_deref()));
    record.prints_version = PRINTS_VERSION;
    record.steered_prints.retain(|print| still_queued.contains(print));
    record.pending_steered_prints.retain(|print| still_queued.contains(print));
    record.in_flight = false;
    if let Err(error) = save(file, record) {
        *record = prev;
        return Err(format!("Could not checkpoint ACP history: {error}"));
    }
    Ok(())
}

pub fn checkpoint(session: &crate::session::Session, assistant: &AssistantMessage) -> Result<(), String> {
    let mut live = live();
    let Some(connection) = live.get_mut(session.id()) else { return Ok(()) };
    // Two missing IDs prove nothing: a credential failure never dispatched its user input.
    let Some(acknowledged) = connection.acknowledged.as_deref().filter(|id| !id.is_empty()) else { return Ok(()) };
    if assistant.response_id.as_deref() != Some(acknowledged) {
        return Ok(());
    }
    checkpoint_record(&mut connection.record, connection.file.as_deref(), session)?;
    connection.acknowledged = None;
    Ok(())
}
// End the owned process now on explicit session shutdown, even if it keeps its input open.
pub fn stop(session: &str) {
    live().remove(session);
    rotated().remove(session);
}

pub fn close(session: &str) {
    rotated().remove(session);
    let old = live().remove(session);
    if let Some(mut connection) = old {
        let mut closing = CLOSING.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        closing.retain(|task| !task.is_finished());
        closing.push(tokio::spawn(async move {
            connection.child.close().await;
        }));
    }
}
pub async fn shutdown() {
    rotated().clear();
    let connections: Vec<_> = live().drain().map(|(_, connection)| connection).collect();
    futures_util::future::join_all(connections.into_iter().map(|mut connection| async move {
        connection.child.close().await;
    }))
    .await;
    let closing: Vec<_> = CLOSING.lock().unwrap_or_else(std::sync::PoisonError::into_inner).drain(..).collect();
    let _ = futures_util::future::join_all(closing).await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::{AgentMessage, InputOrigin, TextOrBlocks, UserMessage};
    use crate::session::Session;
    use std::os::unix::fs::PermissionsExt;

    fn empty_record() -> Record {
        Record {
            identity: "id".into(),
            remote: "remote-1".into(),
            prints: vec!["p0".into()],
            replay: Vec::new(),
            replay_tail: None,
            in_flight: true,
            used: None,
            compacted: false, fresh_grounding: false, system_prompt_hash: String::new(),
            seed: None,
            steered_prints: Vec::new(),
            pending_steered_prints: Vec::new(),
            pending_rotation: None,
            prints_version: PRINTS_VERSION,
        }
    }

    #[test]
    fn apply_rotation_preserves_steer_markers() {
        let mut record = empty_record();
        record.steered_prints = vec!["confirmed-1".into()];
        record.pending_steered_prints = vec!["pending-1".into()];
        apply_rotation(&mut record, PendingRotation { compaction_id: "c1".into(), prints: vec!["c-print".into()], seed: "seed".into(), ambiguous_legacy: vec!["legacy-ambig".into()], carried_steered: vec!["modern-queued".into()] });
        assert_eq!(record.remote, "");
        assert_eq!(record.prints, vec!["c-print"]);
        assert_eq!(record.seed.as_deref(), Some("seed"));
        assert_eq!(record.steered_prints, vec!["confirmed-1", "modern-queued"]);
        assert_eq!(record.pending_steered_prints, vec!["pending-1", "legacy-ambig"]);
    }

    #[test]
    fn checkpoint_syncs_journal_and_retains_still_queued_steers() {
        let dir = std::env::temp_dir().join(format!("piccosta-acp-test-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut session = Session::create(&dir, Some(&dir));
        let first = AgentMessage::User(UserMessage {
            content: TextOrBlocks::Text("hello".into()),
            timestamp: 1000,
            timer: None,
            origin: InputOrigin::Human { interface: "test".into() },
            voice: None,
            steer_id: None,
            harness_notice: false,
            rewritable_notice_envelope: false,
        });
        session.append_message(first).unwrap();
        let queued = AgentMessage::User(UserMessage {
            content: TextOrBlocks::Text("steered-later".into()),
            timestamp: 2000,
            timer: None,
            origin: InputOrigin::Human { interface: "test".into() },
            voice: None,
            steer_id: None,
            harness_notice: false,
            rewritable_notice_envelope: false,
        });
        session.append_custom(crate::session::QUEUED_TYPE, Some(json!({"message": queued}))).unwrap();
        let queued_items = session.queued();
        let queued_print = user_prints(&crate::message::to_model_messages(&queued_items, session.header().notice_token.as_deref()))[0].clone();

        let session_path = session.file().unwrap().to_path_buf();
        let sidecar_path = sidecar(&session_path);

        // 1. Confirmed steer whose delivery is still queued stays in `steered_prints` after checkpoint.
        let mut record = empty_record();
        record.steered_prints = vec![queued_print.clone(), "already-consumed".into()];
        save(Some(&sidecar_path), &record).unwrap();
        checkpoint_record(&mut record, Some(&sidecar_path), &session).unwrap();
        assert_eq!(record.steered_prints, vec![queued_print.clone()]);

        // 2. Consume the queued item, make the journal read-only so `session.sync()` fails, and
        //    verify `checkpoint_record` refuses to clear `steered_prints` or overwrite the sidecar.
        let consumed: Vec<(AgentMessage, bool)> = queued_items.into_iter().map(|m| (m, true)).collect();
        session.append_message_batch(&consumed).unwrap();
        std::fs::set_permissions(&session_path, std::fs::Permissions::from_mode(0o444)).unwrap();
        let err = checkpoint_record(&mut record, Some(&sidecar_path), &session).unwrap_err();
        assert!(err.contains("sync session journal"), "unexpected error: {err}");
        assert_eq!(record.steered_prints, vec![queued_print.clone()]);
        let disk_before: Record = serde_json::from_str(&std::fs::read_to_string(&sidecar_path).unwrap()).unwrap();
        assert_eq!(disk_before.steered_prints, vec![queued_print]);

        // 3. Restore writable permissions; checkpoint now syncs and retires `steered_prints`.
        std::fs::set_permissions(&session_path, std::fs::Permissions::from_mode(0o644)).unwrap();
        checkpoint_record(&mut record, Some(&sidecar_path), &session).unwrap();
        assert!(record.steered_prints.is_empty());
        let disk_after: Record = serde_json::from_str(&std::fs::read_to_string(&sidecar_path).unwrap()).unwrap();
        assert!(disk_after.steered_prints.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unsent_preserves_common_prefix_after_rewind() {
        let user = |text: &str, ts: i64, steer_id: Option<&str>| {
            Message::User(UserMessage {
                content: TextOrBlocks::Text(text.into()),
                timestamp: ts,
                timer: None,
                origin: InputOrigin::Human { interface: "test".into() },
                voice: None,
                steer_id: steer_id.map(str::to_string),
                harness_notice: false,
                rewritable_notice_envelope: false,
            })
        };
        let base_reply = Message::Assistant(serde_json::from_value(json!({
            "content": [{"type": "text", "text": "reply-1"}],
            "api": API,
            "provider": "mock",
            "model": "mock",
            "usage": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "totalTokens": 0, "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0}},
            "stopReason": "stop",
            "timestamp": 100
        })).unwrap());

        let before_rewind = vec![
            user("BASE", 1, None),
            base_reply.clone(),
            user("SLOW_INITIAL", 2, None),
            user("CONFIRMED_STEER", 3, Some("q1:0")),
            user("CRASH_PROMPT", 4, None),
        ];
        let mut record = empty_record();
        record.prints = prints(&before_rewind);
        record.steered_prints = user_prints(&[before_rewind[3].clone()]);

        let after_rewind = vec![
            user("BASE", 1, None),
            base_reply,
            user("SLOW_INITIAL", 2, None),
            user("CONFIRMED_STEER", 3, Some("q1:0")),
            user("AFTER_POWER_LOSS", 5, None),
        ];
        let current = prints(&after_rewind);
        let (to_send, uncertain, ambiguous) = unsent(&record, &current, &after_rewind, None);
        assert_eq!(uncertain, 0);
        assert!(ambiguous.is_empty());
        let texts: Vec<String> = to_send
            .into_iter()
            .filter_map(|m| match m {
                Message::User(u) => Some(u.content.text()),
                _ => None,
            })
            .collect();
        assert_eq!(texts, vec!["AFTER_POWER_LOSS"]);
    }

    #[test]
    fn unsent_does_not_suppress_fresh_same_text_prompt_after_rewind() {
        let user = |text: &str, ts: i64| {
            Message::User(UserMessage {
                content: TextOrBlocks::Text(text.into()),
                timestamp: ts,
                timer: None,
                origin: InputOrigin::Human { interface: "tui".into() },
                voice: None,
                steer_id: None,
                harness_notice: false,
                rewritable_notice_envelope: false,
            })
        };
        let base_reply = Message::Assistant(serde_json::from_value(json!({
            "content": [{"type": "text", "text": "reply-1"}],
            "api": API,
            "provider": "mock",
            "model": "mock",
            "usage": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "totalTokens": 0, "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0}},
            "stopReason": "stop",
            "timestamp": 100
        })).unwrap());

        let before_rewind = vec![
            user("BASE", 1000),
            base_reply.clone(),
            user("continue", 2000),
            user("show results", 2001),
        ];
        let mut record = empty_record();
        record.prints = prints(&before_rewind);

        // Journal rewinds to before the ["continue", "show results"] batch; user types a fresh
        // "continue" from the same interface with a new timestamp.
        let after_rewind = vec![
            user("BASE", 1000),
            base_reply,
            user("continue", 3000),
        ];
        let current = prints(&after_rewind);
        let (to_send, uncertain, ambiguous) = unsent(&record, &current, &after_rewind, None);
        assert_eq!(uncertain, 0);
        assert!(ambiguous.is_empty());
        let texts: Vec<String> = to_send
            .into_iter()
            .filter_map(|m| match m {
                Message::User(u) => Some(u.content.text()),
                _ => None,
            })
            .collect();
        assert_eq!(texts, vec!["continue"]);
    }

    #[test]
    fn unsent_reports_uncertainty_for_ambiguous_legacy_in_flight_tail() {
        let user = |text: &str, ts: i64| {
            Message::User(UserMessage {
                content: TextOrBlocks::Text(text.into()),
                timestamp: ts,
                timer: None,
                origin: InputOrigin::Human { interface: "tui".into() },
                voice: None,
                steer_id: None,
                harness_notice: false,
                rewritable_notice_envelope: false,
            })
        };
        let base_reply = Message::Assistant(serde_json::from_value(json!({
            "content": [{"type": "text", "text": "reply-1"}],
            "api": API,
            "provider": "mock",
            "model": "mock",
            "usage": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "totalTokens": 0, "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0}},
            "stopReason": "stop",
            "timestamp": 100
        })).unwrap());

        let legacy_only = |msgs: &[Message]| -> Vec<String> {
            let conv: Vec<&Message> = conversation(msgs).collect();
            legacy_prints_indexed(&conv).into_iter().map(|(_, digest)| digest).collect()
        };

        // Case 1: legacy in-flight sidecar ends in ["continue"]; journal lost it; user types fresh "continue".
        // Must report uncertain delivery rather than silently returning ("Nothing new", uncertain=0).
        let old_single = vec![user("BASE", 1000), base_reply.clone(), user("continue", 2000)];
        let mut rec1 = empty_record();
        rec1.prints_version = 0;
        rec1.in_flight = true;
        rec1.prints = legacy_only(&old_single);
        let fresh_same = vec![user("BASE", 1000), base_reply.clone(), user("continue", 3000)];
        let (to_send1, uncertain1, ambiguous1) = unsent(&rec1, &prints(&fresh_same), &fresh_same, None);
        assert!(to_send1.is_empty());
        assert_eq!(uncertain1, 1);
        assert_eq!(ambiguous1.len(), 1);

        // Case 2: legacy in-flight sidecar ends in ["continue", "show results"]; journal keeps
        // "continue" and replaces "show results" with "new prompt". Must exclude "continue",
        // return its fingerprint in `ambiguous` for durable pending warning, and send ONLY "new prompt".
        let old_pair = vec![user("BASE", 1000), base_reply.clone(), user("continue", 2000), user("show results", 2001)];
        let mut rec2 = empty_record();
        rec2.prints_version = 0;
        rec2.in_flight = true;
        rec2.prints = legacy_only(&old_pair);
        let partial_rewind = vec![user("BASE", 1000), base_reply.clone(), user("continue", 2000), user("new prompt", 3000)];
        let (to_send2, uncertain2, ambiguous2) = unsent(&rec2, &prints(&partial_rewind), &partial_rewind, None);
        let texts2: Vec<String> = to_send2
            .into_iter()
            .filter_map(|m| match m { Message::User(u) => Some(u.content.text()), _ => None })
            .collect();
        assert_eq!(texts2, vec!["new prompt"]);
        assert_eq!(uncertain2, 1);
        assert_eq!(ambiguous2, user_prints(&[partial_rewind[2].clone()]));

        // Case 3 (job19#2): history contains an older rejected image (`TEXT_ONLY_ERROR`,
        // `request_not_sent = true`), then a normal reply, then an in-flight "continue".
        // Pre-upgrade prints skipped `request_not_sent` entries; legacy recovery must still match
        // past the rejected image, exclude "continue", and report uncertainty.
        let rejected = Message::Assistant(serde_json::from_value(json!({
            "content": [],
            "api": API,
            "provider": "mock",
            "model": "mock",
            "requestNotSent": true,
            "errorMessage": TEXT_ONLY_ERROR,
            "usage": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "totalTokens": 0, "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0}},
            "stopReason": "error",
            "timestamp": 50
        })).unwrap());
        let old_with_img = vec![user("IMG_PLACEHOLDER", 500), rejected.clone(), user("BASE", 1000), base_reply.clone(), user("continue", 2000)];
        let mut rec3 = empty_record();
        rec3.prints_version = 0;
        rec3.in_flight = true;
        rec3.prints = legacy_only(&old_with_img);
        assert_eq!(rec3.prints.len(), 4); // skipped `rejected` just like pre-upgrade HEAD
        let with_new = vec![user("IMG_PLACEHOLDER", 500), rejected, user("BASE", 1000), base_reply, user("continue", 2000), user("after img", 3000)];
        let (to_send3, uncertain3, ambiguous3) = unsent(&rec3, &prints(&with_new), &with_new, None);
        let texts3: Vec<String> = to_send3
            .into_iter()
            .filter_map(|m| match m { Message::User(u) => Some(u.content.text()), _ => None })
            .collect();
        assert_eq!(texts3, vec!["after img"]);
        assert_eq!(uncertain3, 1);
        assert_eq!(ambiguous3, user_prints(&[with_new[4].clone()]));

        // Case 4 (job20#1): `stage_rotate()` before recovery on a legacy `in_flight` sidecar
        // captures the ambiguous tail into `PendingRotation.ambiguous_legacy` so rotation promotes
        // it to `pending_steered_prints` rather than erasing the warning.
        let dir = std::env::temp_dir().join(format!("piccosta-acp-stage-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let fake_session = dir.join("sess.jsonl");
        let sidecar_path = sidecar(&fake_session);
        save(Some(&sidecar_path), &rec1).unwrap();
        let post = vec![user("compacted summary", 4000)];
        let mut staged = stage_rotate("s-leg", Some(&fake_session), "c-leg".into(), &old_single, &[], &post, "seed".into()).unwrap();
        let pending = staged.staged_record.pending_rotation.take().unwrap();
        assert_eq!(pending.ambiguous_legacy, user_prints(&[old_single[2].clone()]));
        assert!(pending.carried_steered.is_empty());
        apply_rotation(&mut staged.staged_record, pending);
        assert_eq!(staged.staged_record.pending_steered_prints, user_prints(&[old_single[2].clone()]));

        // Case 5 (job22#1): modern `in_flight` sidecar matched a queued initial prompt Q1 while
        // an unmatched new queued prompt Q2 also waits; `stage_rotate()` carries ONLY Q1 in
        // `carried_steered` so rotation excludes Q1 and keeps Q2 eligible to send.
        let q1 = Message::User(UserMessage {
            content: TextOrBlocks::Text("continue".into()),
            timestamp: 2500,
            timer: None,
            origin: InputOrigin::Human { interface: "tui".into() },
            voice: None,
            steer_id: Some("q1:0".into()),
            harness_notice: false,
            rewritable_notice_envelope: false,
        });
        let q2 = Message::User(UserMessage {
            content: TextOrBlocks::Text("brand new".into()),
            timestamp: 2600,
            timer: None,
            origin: InputOrigin::Human { interface: "tui".into() },
            voice: None,
            steer_id: Some("q2:0".into()),
            harness_notice: false,
            rewritable_notice_envelope: false,
        });
        let mut rec_modern = empty_record();
        rec_modern.in_flight = true;
        rec_modern.prints = prints(&[old_single[0].clone(), old_single[1].clone(), q1.clone()]);
        save(Some(&sidecar_path), &rec_modern).unwrap();
        let pre_only = vec![old_single[0].clone(), old_single[1].clone()];
        let queued_pair = vec![q1.clone(), q2];
        let mut staged_m = stage_rotate("s-mod", Some(&fake_session), "c-mod".into(), &pre_only, &queued_pair, &post, "seed".into()).unwrap();
        let pending_m = staged_m.staged_record.pending_rotation.take().unwrap();
        assert!(pending_m.ambiguous_legacy.is_empty());
        assert_eq!(pending_m.carried_steered, user_prints(&[q1.clone()]));
        apply_rotation(&mut staged_m.staged_record, pending_m);
        assert_eq!(staged_m.staged_record.steered_prints, user_prints(&[q1]));

        // Case 6 (job23#1): mixed queue [q1(voice), voice_notice, q2(text)] + queued job report
        // whose batch timestamp changed -> `stage_rotate()` carries BOTH q1 (and its companion
        // voice notice), q2, AND the job report while keeping genuinely new q3 eligible to send.
        let vq1 = Message::User(UserMessage {
            content: TextOrBlocks::Text("voice q1".into()),
            timestamp: 3000,
            timer: None,
            origin: InputOrigin::Human { interface: "voice".into() },
            voice: None,
            steer_id: Some("vq1:0".into()),
            harness_notice: false,
            rewritable_notice_envelope: false,
        });
        let vq1_notice = Message::User(UserMessage {
            content: TextOrBlocks::Text("voice notice".into()),
            timestamp: 3001,
            timer: None,
            origin: InputOrigin::Unknown,
            voice: None,
            steer_id: Some("vq1:0:voice-notice".into()),
            harness_notice: true,
            rewritable_notice_envelope: true,
        });
        let vq2 = Message::User(UserMessage {
            content: TextOrBlocks::Text("text q2".into()),
            timestamp: 3002,
            timer: None,
            origin: InputOrigin::Human { interface: "tui".into() },
            voice: None,
            steer_id: Some("vq2:0".into()),
            harness_notice: false,
            rewritable_notice_envelope: false,
        });
        let job_dispatched = Message::User(UserMessage {
            content: TextOrBlocks::Text("<piccosta-notice at=\"2026-12-08T00:00:09Z\">job done".into()),
            timestamp: 3009,
            timer: None,
            origin: InputOrigin::Unknown,
            voice: None,
            steer_id: Some("jq1:0".into()),
            harness_notice: false,
            rewritable_notice_envelope: true,
        });
        let job_queued_orig_ts = Message::User(UserMessage {
            content: TextOrBlocks::Text("<piccosta-notice at=\"2026-12-08T00:00:03Z\">job done".into()),
            timestamp: 3003,
            timer: None,
            origin: InputOrigin::Unknown,
            voice: None,
            steer_id: Some("jq1:0".into()),
            harness_notice: false,
            rewritable_notice_envelope: true,
        });
        let vq3_new = Message::User(UserMessage {
            content: TextOrBlocks::Text("fresh q3".into()),
            timestamp: 3010,
            timer: None,
            origin: InputOrigin::Human { interface: "tui".into() },
            voice: None,
            steer_id: Some("vq3:0".into()),
            harness_notice: false,
            rewritable_notice_envelope: false,
        });
        let mut rec_mixed = empty_record();
        rec_mixed.in_flight = true;
        rec_mixed.prints = prints(&[
            old_single[0].clone(),
            old_single[1].clone(),
            vq1.clone(),
            vq1_notice.clone(),
            vq2.clone(),
            job_dispatched.clone(),
        ]);
        save(Some(&sidecar_path), &rec_mixed).unwrap();
        let queued_mixed = vec![vq1.clone(), vq1_notice.clone(), vq2.clone(), job_queued_orig_ts.clone(), vq3_new.clone()];
        let mut staged_mix = stage_rotate("s-mix", Some(&fake_session), "c-mix".into(), &pre_only, &queued_mixed, &post, "seed".into()).unwrap();
        let pending_mix = staged_mix.staged_record.pending_rotation.take().unwrap();
        assert!(pending_mix.ambiguous_legacy.is_empty());
        assert_eq!(pending_mix.carried_steered, vec![
            steer_print(match &vq1 { Message::User(u) => u, _ => unreachable!() }),
            steer_print(match &vq1_notice { Message::User(u) => u, _ => unreachable!() }),
            steer_print(match &vq2 { Message::User(u) => u, _ => unreachable!() }),
            steer_print(match &job_queued_orig_ts { Message::User(u) => u, _ => unreachable!() }),
        ]);

        // Case 7 (job24#1 + job25#1/#2 + job26#1): LEGACY in_flight sidecar dispatched
        // [voice q1, voice notice, text q2, job report(T_batch)]; journal rewound to queue-only
        // [q1, q2, job report(T_orig), FRESH job report q4_fresh, q3_fresh].
        // (a) `stage_rotate()` (receiving expanded companion voice notice just like `agent.rs`)
        //     marks q1, q2, AND job_queued_orig_ts in `ambiguous_legacy`, carries `vq1:0:voice-notice`
        //     in `carried_steered`, and keeps BOTH `job_fresh` AND `vq3_new` eligible!
        // (b) direct recovery without `/compact` (with regenerated companion voice notice at a new
        //     timestamp) excludes q1, regenerated voice notice, q2, AND job_queued_orig_ts, sending
        //     ONLY `job_fresh` and `vq3_new`!
        let mut rec_leg_mix = empty_record();
        rec_leg_mix.prints_version = 0;
        rec_leg_mix.in_flight = true;
        rec_leg_mix.prints = legacy_only(&[
            old_single[0].clone(),
            old_single[1].clone(),
            vq1.clone(),
            vq1_notice.clone(),
            vq2.clone(),
            job_dispatched.clone(),
        ]);
        save(Some(&sidecar_path), &rec_leg_mix).unwrap();
        let regenerated_notice = Message::User(UserMessage {
            content: TextOrBlocks::Text("voice notice regenerated at later ts".into()),
            timestamp: 9999,
            timer: None,
            origin: InputOrigin::Unknown,
            voice: None,
            steer_id: Some("vq1:0:voice-notice".into()),
            harness_notice: true,
            rewritable_notice_envelope: true,
        });
        let job_fresh = Message::User(UserMessage {
            content: TextOrBlocks::Text("<piccosta-notice at=\"2026-12-08T00:00:11Z\">fresh job done".into()),
            timestamp: 3011,
            timer: None,
            origin: InputOrigin::Unknown,
            voice: None,
            steer_id: Some("jq2:0".into()),
            harness_notice: false,
            rewritable_notice_envelope: true,
        });
        let queued_leg_mix = vec![
            vq1.clone(),
            regenerated_notice.clone(),
            vq2.clone(),
            job_queued_orig_ts.clone(),
            job_fresh.clone(),
            vq3_new.clone(),
        ];
        let mut staged_lm = stage_rotate("s-lmix", Some(&fake_session), "c-lmix".into(), &pre_only, &queued_leg_mix, &post, "seed".into()).unwrap();
        let pending_lm = staged_lm.staged_record.pending_rotation.take().unwrap();
        assert_eq!(pending_lm.ambiguous_legacy, vec![
            steer_print(match &vq1 { Message::User(u) => u, _ => unreachable!() }),
            steer_print(match &vq2 { Message::User(u) => u, _ => unreachable!() }),
            steer_print(match &job_queued_orig_ts { Message::User(u) => u, _ => unreachable!() }),
        ]);
        assert_eq!(pending_lm.carried_steered, vec![
            steer_print(match &regenerated_notice { Message::User(u) => u, _ => unreachable!() }),
        ]);
        apply_rotation(&mut staged_lm.staged_record, pending_lm);
        assert_eq!(staged_lm.staged_record.prints_version, PRINTS_VERSION);
        let mut post_with_drained = post.clone();
        post_with_drained.extend_from_slice(&queued_leg_mix);
        let (to_send_post, uncertain_post, _) = unsent(&staged_lm.staged_record, &prints(&post_with_drained), &post_with_drained, None);
        let texts_post: Vec<String> = to_send_post
            .into_iter()
            .filter_map(|m| match m { Message::User(u) => Some(u.content.text()), _ => None })
            .collect();
        assert_eq!(texts_post, vec!["<piccosta-notice at=\"2026-12-08T00:00:11Z\">fresh job done", "fresh q3"]);
        assert_eq!(uncertain_post, 3);

        let direct_recovery = vec![
            old_single[0].clone(),
            old_single[1].clone(),
            vq1,
            regenerated_notice,
            vq2.clone(),
            job_queued_orig_ts.clone(),
            job_fresh.clone(),
            vq3_new.clone(),
        ];
        let (to_send_dir, uncertain_dir, ambig_dir) = unsent(&rec_leg_mix, &prints(&direct_recovery), &direct_recovery, None);
        let texts_dir: Vec<String> = to_send_dir
            .into_iter()
            .filter_map(|m| match m { Message::User(u) => Some(u.content.text()), _ => None })
            .collect();
        assert_eq!(texts_dir, vec!["<piccosta-notice at=\"2026-12-08T00:00:11Z\">fresh job done", "fresh q3"]);
        assert_eq!(uncertain_dir, 3);
        assert_eq!(ambig_dir.len(), 3);

        // Case 8 (job26#2): LEGACY in_flight FIRST batch `[queued job report, text q2]` with NO
        // earlier reply (`after_last_reply == 0`, `legacy_common == 0` because the job report's
        // rewritten `at` timestamp changes its legacy hash). Direct recovery must STILL match q2
        // and the job report slot, send NEITHER, and report uncertainty for both.
        let mut rec_first_legacy = empty_record();
        rec_first_legacy.prints_version = 0;
        rec_first_legacy.in_flight = true;
        rec_first_legacy.prints = legacy_only(&[job_dispatched, vq2.clone()]);
        let first_recovery = vec![job_queued_orig_ts, vq2];
        let (to_send_first, uncertain_first, ambig_first) = unsent(&rec_first_legacy, &prints(&first_recovery), &first_recovery, None);
        assert!(to_send_first.is_empty());
        assert_eq!(uncertain_first, 2);
        assert_eq!(ambig_first.len(), 2);

        // Case 9: MODERN (`prints_version == PRINTS_VERSION`) in_flight turn-1 rewind of an
        // ordinary prompt must NOT trigger legacy matching or falsely suppress a fresh queued job report.
        let mut rec_modern_first = empty_record();
        rec_modern_first.prints_version = PRINTS_VERSION;
        rec_modern_first.in_flight = true;
        rec_modern_first.prints = prints(&[user("rewound plain prompt", 1000)]);
        let modern_after = vec![job_fresh.clone()];
        let (to_send_mod, uncertain_mod, ambig_mod) = unsent(&rec_modern_first, &prints(&modern_after), &modern_after, None);
        assert_eq!(to_send_mod.len(), 1);
        assert_eq!(uncertain_mod, 0);
        assert!(ambig_mod.is_empty());

        // Case 10 (job27#1): LEGACY in_flight batch `[Q1 text, Q2 text]` where Q1 expired after
        // the crash, Q2 remains queued, and a fresh job report arrives AFTER Q2. Order-preserving
        // anchor alignment matches Q2 to the LAST dispatched slot (index 1), leaving ZERO slots
        // after Q2, so BOTH direct recovery AND `stage_rotate()` exclude ONLY Q2 and send the
        // fresh job report once!
        let q1_expired = Message::User(UserMessage {
            content: TextOrBlocks::Text("expired q1".into()),
            timestamp: 2999,
            timer: None,
            origin: InputOrigin::Human { interface: "tui".into() },
            voice: None,
            steer_id: Some("exp1:0".into()),
            harness_notice: false,
            rewritable_notice_envelope: false,
        });
        let q2_surviving = Message::User(UserMessage {
            content: TextOrBlocks::Text("surviving q2".into()),
            timestamp: 3000,
            timer: None,
            origin: InputOrigin::Human { interface: "tui".into() },
            voice: None,
            steer_id: Some("surv2:0".into()),
            harness_notice: false,
            rewritable_notice_envelope: false,
        });
        let mut rec_expired_q1 = empty_record();
        rec_expired_q1.prints_version = 0;
        rec_expired_q1.in_flight = true;
        rec_expired_q1.prints = legacy_only(&[old_single[0].clone(), old_single[1].clone(), q1_expired, q2_surviving.clone()]);
        let direct_after_expiry = vec![old_single[0].clone(), old_single[1].clone(), q2_surviving.clone(), job_fresh.clone()];
        let (to_send_exp, uncertain_exp, ambig_exp) = unsent(&rec_expired_q1, &prints(&direct_after_expiry), &direct_after_expiry, None);
        let texts_exp: Vec<String> = to_send_exp
            .into_iter()
            .filter_map(|m| match m { Message::User(u) => Some(u.content.text()), _ => None })
            .collect();
        assert_eq!(texts_exp, vec!["<piccosta-notice at=\"2026-12-08T00:00:11Z\">fresh job done"]);
        assert_eq!(uncertain_exp, 1);
        assert_eq!(ambig_exp, vec![steer_print(match &q2_surviving { Message::User(u) => u, _ => unreachable!() })]);

        save(Some(&sidecar_path), &rec_expired_q1).unwrap();
        let queued_after_expiry = vec![q2_surviving.clone(), job_fresh.clone()];
        let mut staged_exp = stage_rotate("s-exp", Some(&fake_session), "c-exp".into(), &pre_only, &queued_after_expiry, &post, "seed".into()).unwrap();
        let pending_exp = staged_exp.staged_record.pending_rotation.take().unwrap();
        assert_eq!(pending_exp.ambiguous_legacy, vec![steer_print(match &q2_surviving { Message::User(u) => u, _ => unreachable!() })]);
        assert!(pending_exp.carried_steered.is_empty());

        // Case 11 (job28#1): LEGACY in_flight batch `[Q1("continue"), Q2("continue")]` with
        // IDENTICAL text where Q1 is dropped in the journal (`piccosta-queue-dropped`), Q2 survives,
        // and a fresh job report arrives after Q2. DP prioritizes surviving exact matches then
        // dropped exact matches, aligning Q1 (dropped) -> slot 0 and Q2 (surviving) -> slot 1, so
        // 0 slots remain after Q2 and the fresh job report is sent once on BOTH direct recovery
        // and `stage_rotate()`.
        let mut real_sess = Session::create(&dir, Some(&dir));
        real_sess.append_message(AgentMessage::User(UserMessage {
            content: TextOrBlocks::Text("BASE".into()),
            timestamp: 1000,
            timer: None,
            origin: InputOrigin::Human { interface: "tui".into() },
            voice: None,
            steer_id: None,
            harness_notice: false,
            rewritable_notice_envelope: false,
        })).unwrap();
        let reply_agent = match &old_single[1] { Message::Assistant(a) => AgentMessage::Assistant(a.clone()), _ => unreachable!() };
        real_sess.append_message(reply_agent).unwrap();
        let q1_same_id = real_sess.append_custom(crate::session::QUEUED_TYPE, Some(json!({"message": {
            "role": "user", "origin": {"kind": "human", "interface": "tui"}, "content": "continue", "timestamp": 1000000
        }}))).unwrap();
        real_sess.append_custom(crate::session::DROPPED_TYPE, Some(json!({"entries": [q1_same_id], "text": "expired"}))).unwrap();
        let q2_same_id = real_sess.append_custom(crate::session::QUEUED_TYPE, Some(json!({"message": {
            "role": "user", "origin": {"kind": "human", "interface": "tui"}, "content": "continue", "timestamp": 3000
        }}))).unwrap();
        let q3_job_id = real_sess.append_custom(crate::session::QUEUED_TYPE, Some(json!({"message": {
            "role": "custom", "customType": "longcmd", "origin": {"kind": "job_report", "id": 77},
            "content": "FRESH_JOB_IDENTICAL_Q12", "display": true, "timestamp": 3011
        }}))).unwrap();
        let sess_path = real_sess.file().unwrap().to_path_buf();
        let sess_sidecar = sidecar(&sess_path);
        let sess_queued_msgs = crate::message::to_model_messages(&real_sess.queued(), real_sess.header().notice_token.as_deref());
        let sess_pre_msgs = crate::message::to_model_messages(&real_sess.context().messages, real_sess.header().notice_token.as_deref());
        let cont_msg = user("continue", 3000);
        let mut rec_same = empty_record();
        rec_same.prints_version = 0;
        rec_same.in_flight = true;
        rec_same.prints = legacy_only(&[sess_pre_msgs[0].clone(), sess_pre_msgs[1].clone(), cont_msg.clone(), cont_msg.clone()]);
        save(Some(&sess_sidecar), &rec_same).unwrap();

        let mut direct_same = sess_pre_msgs.clone();
        direct_same.extend_from_slice(&sess_queued_msgs);
        let (to_send_same, uncertain_same, ambig_same) = unsent(&rec_same, &prints(&direct_same), &direct_same, Some(&sess_path));
        assert_eq!(to_send_same.len(), 1);
        assert!(match to_send_same[0] { Message::User(u) => u.content.text().contains("FRESH_JOB_IDENTICAL_Q12"), _ => false });
        assert_eq!(uncertain_same, 1);
        assert_eq!(ambig_same, vec![hash(json!({"role": "user", "steer_id": format!("{q2_same_id}:0")}))]);

        let mut staged_same = stage_rotate("s-same", Some(&sess_path), "c-same".into(), &sess_pre_msgs, &sess_queued_msgs, &post, "seed".into()).unwrap();
        let pending_same = staged_same.staged_record.pending_rotation.take().unwrap();
        assert_eq!(pending_same.ambiguous_legacy, vec![hash(json!({"role": "user", "steer_id": format!("{q2_same_id}:0")}))]);
        assert!(pending_same.carried_steered.is_empty());

        // Case 11b: Negative check — if only ONE "continue" was in `legacy_tail` (i.e. Q1 was
        // dropped BEFORE the legacy turn dispatched Q2 alone), surviving Q2 MUST take priority
        // over dropped Q1 so Q2 is STILL excluded (never stolen by Q1) while Q3 is sent once!
        let mut rec_single_same = empty_record();
        rec_single_same.prints_version = 0;
        rec_single_same.in_flight = true;
        rec_single_same.prints = legacy_only(&[sess_pre_msgs[0].clone(), sess_pre_msgs[1].clone(), cont_msg]);
        let (to_send_single, uncertain_single, ambig_single) = unsent(&rec_single_same, &prints(&direct_same), &direct_same, Some(&sess_path));
        assert_eq!(to_send_single.len(), 1);
        assert!(match to_send_single[0] { Message::User(u) => u.steer_id.as_deref() == Some(format!("{q3_job_id}:0").as_str()), _ => false });
        assert_eq!(uncertain_single, 1);
        assert_eq!(ambig_single, vec![hash(json!({"role": "user", "steer_id": format!("{q2_same_id}:0")}))]);

        // Case 12 (job29#1): LEGACY in_flight batch `[Q1("continue"), Q2("continue")]` where Q1
        // is dropped, Q2 survives, and the user queues Q3("new instruction B") followed by
        // Q4("continue"). Because Q3 was not in the interrupted batch, Q3 is a FIFO boundary and
        // Q4 queued after it CANNOT match a legacy slot — BOTH Q3 and Q4 must be delivered on
        // direct recovery AND `stage_rotate()`!
        let mut sess12 = Session::create(&dir, Some(&dir));
        sess12.append_message(AgentMessage::User(UserMessage {
            content: TextOrBlocks::Text("BASE".into()),
            timestamp: 1000,
            timer: None,
            origin: InputOrigin::Human { interface: "tui".into() },
            voice: None,
            steer_id: None,
            harness_notice: false,
            rewritable_notice_envelope: false,
        })).unwrap();
        let reply12 = match &old_single[1] { Message::Assistant(a) => AgentMessage::Assistant(a.clone()), _ => unreachable!() };
        sess12.append_message(reply12).unwrap();
        let c12_q1 = sess12.append_custom(crate::session::QUEUED_TYPE, Some(json!({"message": {
            "role": "user", "origin": {"kind": "human", "interface": "tui"}, "content": "continue", "timestamp": 1000000
        }}))).unwrap();
        sess12.append_custom(crate::session::DROPPED_TYPE, Some(json!({"entries": [c12_q1], "text": "expired"}))).unwrap();
        let c12_q2 = sess12.append_custom(crate::session::QUEUED_TYPE, Some(json!({"message": {
            "role": "user", "origin": {"kind": "human", "interface": "tui"}, "content": "continue", "timestamp": 3000
        }}))).unwrap();
        let _c12_q3 = sess12.append_custom(crate::session::QUEUED_TYPE, Some(json!({"message": {
            "role": "user", "origin": {"kind": "human", "interface": "tui"}, "content": "new instruction B", "timestamp": 3010
        }}))).unwrap();
        let _c12_q4 = sess12.append_custom(crate::session::QUEUED_TYPE, Some(json!({"message": {
            "role": "user", "origin": {"kind": "human", "interface": "tui"}, "content": "continue", "timestamp": 3020
        }}))).unwrap();
        let sess12_path = sess12.file().unwrap().to_path_buf();
        let sess12_sidecar = sidecar(&sess12_path);
        save(Some(&sess12_sidecar), &rec_same).unwrap();
        let sess12_pre = crate::message::to_model_messages(&sess12.context().messages, sess12.header().notice_token.as_deref());
        let sess12_queued = crate::message::to_model_messages(&sess12.queued(), sess12.header().notice_token.as_deref());
        let mut direct12 = sess12_pre.clone();
        direct12.extend_from_slice(&sess12_queued);
        let (to_send12, uncertain12, ambig12) = unsent(&rec_same, &prints(&direct12), &direct12, Some(&sess12_path));
        let texts12: Vec<String> = to_send12
            .into_iter()
            .filter_map(|m| match m { Message::User(u) => Some(u.content.text()), _ => None })
            .collect();
        assert_eq!(texts12, vec!["new instruction B", "continue"]);
        assert_eq!(uncertain12, 1);
        assert_eq!(ambig12, vec![hash(json!({"role": "user", "steer_id": format!("{c12_q2}:0")}))]);

        let mut staged12 = stage_rotate("s-12", Some(&sess12_path), "c-12".into(), &sess12_pre, &sess12_queued, &post, "seed".into()).unwrap();
        let pending12 = staged12.staged_record.pending_rotation.take().unwrap();
        assert_eq!(pending12.ambiguous_legacy, vec![hash(json!({"role": "user", "steer_id": format!("{c12_q2}:0")}))]);
        assert!(pending12.carried_steered.is_empty());

        // Case 13 (job30#1): LEGACY in_flight tail `["A", "continue"]` rewound to preceding reply,
        // and now a FRESH check-in (`AgentMessage::User` with `InputOrigin::Checkin`) followed by a
        // fresh `"continue"` is queued. Because `SessionEntry::Message` preserves `user.timestamp`
        // verbatim, a check-in's legacy hash is NEVER rewritten; a non-matching check-in must end
        // the legacy batch so BOTH the check-in AND the fresh `"continue"` are delivered on direct
        // recovery AND `/compact` (`stage_rotate()`).
        let mut sess13 = Session::create(&dir, Some(&dir));
        sess13.append_message(AgentMessage::User(UserMessage {
            content: TextOrBlocks::Text("BASE".into()),
            timestamp: 1000,
            timer: None,
            origin: InputOrigin::Human { interface: "tui".into() },
            voice: None,
            steer_id: None,
            harness_notice: false,
            rewritable_notice_envelope: false,
        })).unwrap();
        let reply13 = match &old_single[1] { Message::Assistant(a) => AgentMessage::Assistant(a.clone()), _ => unreachable!() };
        sess13.append_message(reply13).unwrap();
        let _c13_checkin = sess13.append_custom(crate::session::QUEUED_TYPE, Some(json!({"message": {
            "role": "user", "origin": {"kind": "checkin"}, "content": "FRESH_CHECKIN_BODY", "timestamp": 5000
        }}))).unwrap();
        let _c13_cont = sess13.append_custom(crate::session::QUEUED_TYPE, Some(json!({"message": {
            "role": "user", "origin": {"kind": "human", "interface": "tui"}, "content": "continue", "timestamp": 5010
        }}))).unwrap();
        let sess13_path = sess13.file().unwrap().to_path_buf();
        let sess13_sidecar = sidecar(&sess13_path);
        let sess13_pre = crate::message::to_model_messages(&sess13.context().messages, sess13.header().notice_token.as_deref());
        let sess13_queued = crate::message::to_model_messages(&sess13.queued(), sess13.header().notice_token.as_deref());
        assert!(match &sess13_queued[0] { Message::User(u) => !u.rewritable_notice_envelope, _ => false });
        let mut rec13 = empty_record();
        rec13.prints_version = 0;
        rec13.in_flight = true;
        rec13.prints = legacy_only(&[sess13_pre[0].clone(), sess13_pre[1].clone(), user("A", 4000), user("continue", 4010)]);
        save(Some(&sess13_sidecar), &rec13).unwrap();

        let mut direct13 = sess13_pre.clone();
        direct13.extend_from_slice(&sess13_queued);
        let (to_send13, uncertain13, ambig13) = unsent(&rec13, &prints(&direct13), &direct13, Some(&sess13_path));
        assert_eq!(to_send13.len(), 2);
        assert!(match to_send13[0] { Message::User(u) => u.content.text().contains("FRESH_CHECKIN_BODY"), _ => false });
        assert_eq!(match to_send13[1] { Message::User(u) => u.content.text(), _ => String::new() }, "continue");
        assert_eq!(uncertain13, 0);
        assert!(ambig13.is_empty());

        let mut staged13 = stage_rotate("s-13", Some(&sess13_path), "c-13".into(), &sess13_pre, &sess13_queued, &post, "seed".into()).unwrap();
        let pending13 = staged13.staged_record.pending_rotation.take().unwrap();
        assert!(pending13.ambiguous_legacy.is_empty());
        assert!(pending13.carried_steered.is_empty());

        // Case 13b (positive check): if that exact check-in WAS in the legacy in_flight batch
        // `[checkin, "continue"]`, its timestamp IS preserved verbatim, so exact match still
        // matches BOTH and suppresses BOTH without bridging.
        let mut rec13b = empty_record();
        rec13b.prints_version = 0;
        rec13b.in_flight = true;
        rec13b.prints = legacy_only(&[sess13_pre[0].clone(), sess13_pre[1].clone(), sess13_queued[0].clone(), sess13_queued[1].clone()]);
        let (to_send13b, uncertain13b, ambig13b) = unsent(&rec13b, &prints(&direct13), &direct13, Some(&sess13_path));
        assert!(to_send13b.is_empty());
        assert_eq!(uncertain13b, 2);
        assert_eq!(ambig13b.len(), 2);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
