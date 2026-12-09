mod history;

use history::Forming;
// Window-facing session state, for the desktop. The TUI reads the same stream (tui/attach.rs).
pub use super::wire::Carrier;
use super::wire::{Connection, Frame, Transport};
use crate::{
    costa::{SessionHost, scratch::Notice},
    message::AgentMessage,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    path::PathBuf,
    sync::Arc,
    time::Duration,
};
use tokio::sync::{mpsc, watch};

// Coalesce bursts of tokens to one paint per 60 Hz display frame.
const PAINT_INTERVAL: Duration = Duration::from_nanos(1_000_000_000 / 60);
pub(crate) const CATALOG_VERSION: u64 = 1;
// The most a session list may be, here or from another machine (costa/legacy.rs).
pub use crate::costa::legacy::LIST_REPLY;
// The most any other short answer may be: a model list (Jack's whole /model list, 2026-11-21, was
// 5,339 bytes) or a new session's file and folder. About two hundred times that.
pub const SHORT_REPLY: u64 = 1024 * 1024;

#[derive(Clone, Deserialize)]
pub struct SessionRow {
    pub file: PathBuf,
    pub title: String,
    pub cwd: PathBuf,
    pub model: String,
    #[serde(default)]
    pub running: bool,
    #[serde(default)]
    pub working: bool,
    #[serde(default)]
    pub closed: bool,
    #[serde(rename = "modifiedMs")]
    pub modified_ms: Option<i64>,
    // The session that started this one, while it still answers for it.
    #[serde(default)]
    pub parent: Option<PathBuf>,
    // What it said last, for a session running or active in the last few minutes (remote.rs).
    #[serde(default)]
    pub last: Option<LastReply>,
}

#[derive(Clone, Deserialize)]
pub struct LastReply {
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub asks: bool,
    #[serde(default)]
    pub stop: Option<String>,
    #[serde(default)]
    pub failed: bool,
}

#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionModel {
    pub model: String,
    pub effort: String,
    pub context_window: u64,
}

#[derive(Clone, Default)]
pub struct View {
    pub messages: Arc<Vec<AgentMessage>>,
    pub forming: String,
    pub state: Option<(bool, bool)>, // running, working
    pub live_model: Option<SessionModel>,
    pub recorded_model: Option<String>,
    pub recorded_effort: Option<String>,
    pub title: Option<String>,
    pub context_tokens: Option<u64>,
    pub answer: Option<(u64, Result<String, String>)>,
    pub failure: String,
    pub disconnected: String,
    // The far piccosta takes pictures and session changes on this attachment (attach/controls.rs).
    pub controls: bool,
}

// List, create and attach all use the same node route, including legacy refusal handling.
#[derive(Clone)]
pub enum Host {
    Local(Carrier),
    Node(SessionHost),
}
impl Host {
    // One short request, answered by this machine's piccosta or another's (both through
    // legacy::run): at most `bound` bytes of answer (LIST_REPLY for a catalogue, SHORT_REPLY
    // otherwise), within the carrier's time. A longer answer is refused and its helper's
    // process group ended.
    pub async fn request(&self, request: Value, bound: u64) -> Result<Vec<u8>, String> {
        match self {
            Self::Node(host) => host.request(request, bound).await,
            Self::Local(carrier) => {
                let wait = if request["do"] == "call" { crate::voice::CALL_WAIT } else { crate::costa::legacy::DEADLINE };
                tokio::time::timeout(
                    wait,
                    crate::costa::legacy::run(&carrier.0, format!("{request}\n").into_bytes(), bound),
                )
                .await
                .map_err(|_| "Local piccosta did not answer".to_string())?
            }
        }
    }
    // This machine's piccosta, found in order: PICCOSTA_BIN; the one beside the running program
    // (a developer's build of the same revision, without replacing the installed launcher); PATH.
    // Output: Err saying where it looked when it's in none of them.
    pub fn local() -> Result<Self, String> {
        const PROGRAM: &str = "piccosta";
        let sibling = || {
            let sibling = std::env::current_exe().ok()?.with_file_name(PROGRAM);
            sibling.is_file().then(|| sibling.into_os_string())
        };
        let on_path = || {
            std::env::split_paths(&std::env::var_os("PATH")?)
                .map(|folder| folder.join(PROGRAM))
                .find(|candidate| candidate.is_file())
                .map(PathBuf::into_os_string)
        };
        let program = std::env::var_os("PICCOSTA_BIN").or_else(sibling).or_else(on_path).ok_or_else(|| {
            format!("{PROGRAM} isn't beside this program or on its PATH. Install {PROGRAM}, or set PICCOSTA_BIN to its path.")
        })?;
        Ok(Self::Local(Carrier(vec![program, "remote".into(), "--json".into()])))
    }

    pub async fn catalog(&self) -> Result<Catalog, String> {
        let printed = self
            .request(json!({"do": "list", "catalog": CATALOG_VERSION}), LIST_REPLY)
            .await?;
        parse_catalog(&printed)
    }
    // The models the machine can run, for a picker. Err from an older piccosta, which has no list.
    pub async fn models(&self) -> Result<Models, String> {
        let printed = self.request(json!({"do": "models"}), SHORT_REPLY).await?;
        serde_json::from_slice(&printed).map_err(|error| format!("Invalid model list: {error}"))
    }
    // A new session in `cwd`, on `model` when one is named, else the machine's defaultModel.
    pub async fn create(&self, cwd: &str, model: Option<&str>) -> Result<SessionRow, String> {
        #[derive(Deserialize)]
        struct Created {
            file: PathBuf,
            cwd: PathBuf,
        }
        let mut request = json!({"do": "new", "cwd": cwd});
        if let Some(model) = model {
            request["model"] = json!(model);
        }
        let printed = self.request(request, SHORT_REPLY).await?;
        let created: Created = serde_json::from_slice(&printed)
            .map_err(|error| format!("Invalid new session: {error}"))?;
        Ok(SessionRow {
            file: created.file,
            cwd: created.cwd,
            title: "New session".into(),
            model: model.unwrap_or_default().to_owned(),
            running: false,
            working: false,
            closed: false,
            modified_ms: Some(crate::clock::now_ms()),
            parent: None,
            last: None,
        })
    }
}

// A machine's models (attach/controls.rs models): each with the thinking levels it takes.
#[derive(Clone, Deserialize)]
pub struct Models {
    pub models: Vec<ModelChoice>,
    pub default: Option<String>,
    #[serde(rename = "defaultThinking")]
    pub default_thinking: Option<String>,
}
#[derive(Clone, Deserialize)]
pub struct ModelChoice {
    pub name: String,
    pub levels: Vec<String>,
}

#[derive(Deserialize)]
pub struct Catalog {
    pub sessions: Vec<SessionRow>,
    catalog: Option<u64>,
}

impl Catalog {
    pub fn is_full(&self) -> bool {
        self.catalog == Some(CATALOG_VERSION)
    }
}

fn parse_catalog(printed: &[u8]) -> Result<Catalog, String> {
    serde_json::from_slice(printed).map_err(|error| format!("Invalid session list: {error}"))
}

// The form of the keyboard claim on a send (attach.rs `typed`). A far piccosta that doesn't know
// it ignores the field and records the message as a frontend's, as before.
pub const KEYBOARD_VERSION: u64 = 1;

// A send on an attachment. Only a keyboard handler passes `typed`: the TUI's prompt and the
// desktop's composer, naming where it was typed. Everything else sends without it.
pub fn send_request(text: &str, typed: Option<&str>) -> Value {
    let mut request = json!({"do": "send", "text": text});
    if let Some(interface) = typed {
        request["keyboard"] = json!({"version": KEYBOARD_VERSION, "interface": interface});
    }
    request
}

// This machine's name as the system knows it, for "tui on NODE": the person reading a session on
// another machine sees where its input was typed. Empty when the system won't say.
#[cfg(unix)]
pub fn this_machine() -> String {
    // POSIX's HOST_NAME_MAX is 255; one more byte for the terminating NUL.
    const HOST_NAME_BYTES: usize = 256;
    let mut name = [0u8; HOST_NAME_BYTES];
    // SAFETY: gethostname writes at most `len` bytes into the buffer it's given.
    if unsafe { libc::gethostname(name.as_mut_ptr().cast(), name.len()) } != 0 {
        return String::new();
    }
    let end = name
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(name.len());
    String::from_utf8_lossy(&name[..end]).into_owned()
}
#[cfg(not(unix))]
pub fn this_machine() -> String {
    String::new()
}

pub struct Attachment {
    task: tokio::task::JoinHandle<()>,
    pub views: watch::Receiver<View>,
    pub scratch: watch::Receiver<Notice>,
    input: mpsc::Sender<String>,
}
impl Drop for Attachment {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl Attachment {
    // One visible session owns one child and one outstanding input. Dropping it never replays an
    // uncertain send or stops the agent on the host.
    pub fn open(
        runtime: &tokio::runtime::Handle,
        host: Host,
        file: PathBuf,
        repaint: impl Fn() + Send + Sync + 'static,
    ) -> Self {
        let (published, views) = watch::channel(View::default());
        let (input, mut typed) = mpsc::channel(1);
        let (notices, scratch) =
            watch::channel(Notice::Empty("Waiting for the node's scratchpad…".into()));
        let task = runtime.spawn(async move {
            let mut view = View::default();
            let report = |view: &View| {
                published.send_replace(view.clone());
                repaint();
            };
            let request = super::wire::request(&crate::session::id_of(&file), &file.to_string_lossy(), &[]);
            let error = loop {
                let result = match &host {
                    Host::Local(carrier) => {
                        receive(Transport::Command { carrier, native: false }, &request, &mut typed, &mut view, &report, &notices).await
                    }
                    Host::Node(host) => {
                        let (carrier, route) = match host.attach().await {
                            Ok(route) => route,
                            Err(error) => break error,
                        };
                        let result = receive(Transport::Command { carrier: &carrier, native: route.native() }, &request, &mut typed, &mut view, &report, &notices).await;
                        if view.state.is_none()
                            && let Err(error) = &result
                            && host.attach_refused(route, error).await
                        {
                            continue;
                        }
                        result
                    }
                };
                break result.err().unwrap_or_else(|| "Attachment closed".into());
            };
            notices.send_replace(Notice::Empty(error.clone()));
            view.disconnected = error;
            view.forming.clear();
            report(&view);
        });
        Self {
            task,
            views,
            scratch,
            input,
        }
    }

    // `typed`: the interface whose keyboard the text was typed at, when a keyboard handler sends.
    pub fn send(&self, text: &str, typed: Option<&str>) -> Result<(), String> {
        self.submit(send_request(text, typed))
    }
    // A message with pictures, each (its type, e.g. "image/png", and its bytes). Only on an
    // attachment whose far side said it takes controls; an older one would drop the pictures.
    pub fn send_images(&self, text: &str, images: &[(String, Vec<u8>)], typed: Option<&str>) -> Result<(), String> {
        if images.len() > super::controls::MAX_IMAGES {
            return Err(format!("A message takes at most {} pictures.", super::controls::MAX_IMAGES));
        }
        let mut request = send_request(text, typed);
        request["images"] = images
            .iter()
            .map(|(mime_type, bytes)| json!({"mimeType": mime_type, "data": base64::Engine::encode(&base64::engine::general_purpose::STANDARD, bytes)}))
            .collect();
        self.submit(request)
    }
    pub fn stop(&self) -> Result<(), String> {
        self.submit(json!({"do": "stop"}))
    }
    // A session change (attach/controls.rs): "model", "thinking" or "name", and its value.
    pub fn setting(&self, name: &str, value: &str) -> Result<(), String> {
        self.submit(json!({"do": "setting", "name": name, "value": value}))
    }
    pub fn compact(&self, focus: Option<&str>) -> Result<(), String> {
        self.submit(json!({"do": "compact", "focus": focus}))
    }
    // Close the session (its run stops), or open it again.
    pub fn close(&self, closed: bool) -> Result<(), String> {
        self.submit(json!({"do": if closed { "close" } else { "reopen" }}))
    }
    fn submit(&self, request: Value) -> Result<(), String> {
        let line = request.to_string();
        // The bound includes the newline the reader writes after this line.
        if line.len() as u64 >= super::controls::MAX_INPUT {
            return Err("Message exceeds the attachment's input limit".into());
        }
        self.input.try_send(line).map_err(|error| error.to_string())
    }
}

async fn receive(
    transport: Transport<'_>,
    request: &Value,
    typed: &mut mpsc::Receiver<String>,
    view: &mut View,
    report: &(impl Fn(&View) + Sync),
    notices: &watch::Sender<Notice>,
) -> Result<(), String> {
    let mut wire = Connection::open(transport, request, Default::default()).await?;
    let (mut forming, mut receipt, mut dirty) = (Forming::default(), 0, false);
    let mut paint = tokio::time::interval(PAINT_INTERVAL);
    paint.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        tokio::select! {
            frame = wire.next() => {
                dirty = true;
                match frame? {
                    None => return Err(wire.why().await.err().unwrap_or_else(|| "Attachment closed".into())),
                    // The session's messages as its host sends them (attach/view.rs): the newest
                    // page, then each new one; a replacement when what came changed what was before.
                    Some(Frame::View(mut frame)) => {
                        let messages: Vec<AgentMessage> = serde_json::from_value(frame["messages"].take()).map_err(|error| format!("Invalid view: {error}"))?;
                        let held = Arc::make_mut(&mut view.messages);
                        match frame["mode"].as_str() {
                            Some("add") => held.extend(messages),
                            Some("prepend") => { held.splice(0..0, messages); }
                            _ => *held = messages,
                        }
                        view.title = frame["title"].as_str().map(str::to_string);
                        view.recorded_model = frame["model"].as_str().filter(|model| !model.is_empty()).map(str::to_string);
                        view.recorded_effort = frame["thinking"].as_str().map(str::to_string);
                        view.context_tokens = frame["contextTokens"].as_u64();
                    }
                    Some(Frame::Live(event)) => forming.event(event),
                    Some(Frame::Ordered(event)) if event["type"] == "error" => view.failure = event["message"].as_str().unwrap_or_default().into(),
                    Some(Frame::Baseline(..) | Frame::Skipped) => forming = Forming::default(),
                    Some(Frame::State(running, working, model, _)) => {
                        view.live_model = model;
                        view.state = Some((running, working));
                        if !working && forming.ended { forming = Forming::default(); }
                    }
                    Some(Frame::Failed(failed)) => view.failure = format!("Run ended without answering. {}", failed["tail"].as_str().unwrap_or_default()),
                    Some(Frame::Answer(answer)) => {
                        receipt += 1;
                        // Hold the last receipt across paint ticks so a busy window won't miss it.
                        view.answer = Some((receipt, if let Some(error) = answer["error"].as_str() { Err(error.into()) }
                            else { Ok(answer["sent"].as_str().or(answer["stopped"].as_str()).or(answer["when"].as_str()).unwrap_or("accepted").into()) }));
                    }
                    Some(Frame::Problem(error)) => return Err(error),
                    Some(Frame::Scratch(notice)) => { notices.send_replace(notice); }
                    Some(Frame::Controls) => view.controls = true,
                    Some(Frame::Ordered(_) | Frame::Other) => {}
                }
            }
            Some(line) = typed.recv(), if view.state.is_some() => wire.send(&line).await?,
            _ = paint.tick(), if dirty => {
                dirty = false;
                if forming.timestamp.is_some_and(|timestamp| view.messages.iter().rev().any(|message| {
                    matches!(message, AgentMessage::Assistant(reply) if reply.timestamp == timestamp)
                })) { forming = Forming::default(); }
                view.forming = forming.blocks.values().map(String::as_str).collect::<Vec<_>>().join("\n\n");
                report(view);
            }
        }
    }
}
