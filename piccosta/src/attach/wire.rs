// One reader of a session's attach stream (attach.rs) for every window, whatever carries it: this
// machine's session host's socket, or a command (a node's offered program or legacy ssh, or this
// machine's `piccosta remote --json`, which relays to the host there). The same request goes out on
// each and the same frames come back. A lost link names its last ordered event and the entries the
// messages it had start and end at (attach/view.rs), and carries on from them.
use super::{ATTACH_VERSION, HEARTBEAT};
use crate::runtime::Cursor;
use serde_json::Value;
use std::{ffi::OsString, process::Stdio, time::Duration};
use tokio::{io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader}, process::{Child, Command}, task::JoinHandle, time::{Instant, timeout_at}};

// Three missed heartbeats.
const SILENCE: Duration = HEARTBEAT.saturating_mul(3);
// A native carrier has to dial and OPEN before the first attachment frame.
const COMMAND_START: Duration = Duration::from_secs(35);
// The longest frame. Frames are text a window shows, a page or a screen of output at a time (a
// message is sent whole, nothing cut: Jack, 2026-11-24), so this bounds only a peer gone wrong.
const MAX_LINE: u64 = 256 * 1024 * 1024;

pub(crate) enum Frame { View(Value), Live(Value), Ordered(Value), Baseline(Value, bool), Skipped, State(bool, bool, Option<super::client::SessionModel>, Value), Failed(Value), Answer(Value), Problem(String), Scratch(crate::costa::scratch::Notice), Controls, Other }

// Where a reader stands: the last ordered runtime event it has, and the entries its view's messages
// start and end at.
#[derive(Clone, Default)]
pub(crate) struct Resume { pub(crate) ordered: Option<Cursor>, first: Option<String>, last: Option<String> }

impl Resume {
    // The entry the reader's first message is from: where an ask for older messages starts.
    pub(crate) fn first(&self) -> Option<&str> { self.first.as_deref() }

    // A view frame's messages, from entry `first` to `last`, as it changes what the reader has.
    fn view(&mut self, view: &Value) {
        let id = |key: &str| view[key].as_str().map(str::to_string);
        match view["mode"].as_str() {
            Some("add") => self.last = id("last").or(self.last.take()),
            Some("prepend") => self.first = id("first").or(self.first.take()),
            _ => (self.first, self.last) = (id("first"), id("last")),
        }
    }
}

// The frontend chooses the carrier, not the protocol. Both halves of a command attachment
// stay open: the same stdin that carried the request carries the session's input.
#[derive(Clone)]
pub struct Carrier(pub Vec<OsString>);
impl Carrier {
    pub(crate) fn start(&self) -> Result<(Child, crate::proc::Group), String> {
        let (program, arguments) = self.0.split_first().ok_or("no attachment command")?;
        let mut command = Command::new(program);
        command.args(arguments).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        crate::proc::Group::spawn(&mut command).map_err(|error| format!("{}: {error}", program.to_string_lossy()))
    }
}

// What carries an attachment: this machine's session host (service.rs), or a command.
pub(crate) enum Transport<'a> { Host, Command { carrier: &'a Carrier, native: bool } }

// When the reader is dropped, the command's process group ends with it.
struct Ends<T>(JoinHandle<T>);
impl<T> Drop for Ends<T> { fn drop(&mut self) { self.0.abort(); } }
enum Ending { Socket, Command(Box<Child>, crate::proc::Group, Ends<Vec<u8>>, OsString) }

type Output = Box<dyn AsyncRead + Unpin + Send>;
type Input = Box<dyn AsyncWrite + Unpin + Send>;
pub(crate) struct Connection {
    frames: BufReader<Output>, input: Input, ending: Ending, line: Vec<u8>, deadline: Instant,
    pub(crate) resume: Resume,
    greeted: bool,
}

impl Connection {
    // Open the carrier and send the attach request with the ordered cursor, before reading frames.
    pub(crate) async fn open(transport: Transport<'_>, request: &Value, resume: Resume) -> Result<Self, String> {
        let first_wait = if matches!(transport, Transport::Command { native: true, .. }) { COMMAND_START } else { SILENCE };
        let (frames, mut input, ending): (Output, Input, Ending) = match transport {
            Transport::Host => {
                let (frames, input) = tokio::io::split(crate::service::connect().await?);
                (Box::new(frames), Box::new(input), Ending::Socket)
            }
            Transport::Command { carrier, .. } => {
                let (mut child, group) = carrier.start()?;
                let (input, output, mut stderr) = (child.stdin.take().unwrap(), child.stdout.take().unwrap(), child.stderr.take().unwrap());
                // Drain stderr even if its beginning has filled the diagnostic buffer.
                let errors = Ends(tokio::spawn(async move {
                    let mut kept = Vec::new();
                    let _ = (&mut stderr).take(crate::proc::MAX_ERROR).read_to_end(&mut kept).await;
                    let _ = tokio::io::copy(&mut stderr, &mut tokio::io::sink()).await;
                    kept
                }));
                (Box::new(output), Box::new(input), Ending::Command(Box::new(child), group, errors, carrier.0[0].clone()))
            }
        };
        let mut request = request.clone();
        request["after"] = serde_json::to_value(resume.ordered).map_err(|error| error.to_string())?;
        if let (Some(first), Some(last)) = (&resume.first, &resume.last) { request["had"] = serde_json::json!({"first": first, "last": last}); }
        input.write_all(format!("{request}\n").as_bytes()).await.map_err(|error| error.to_string())?;
        Ok(Self { frames: BufReader::new(frames), input, ending, line: Vec::new(), deadline: Instant::now() + first_wait, resume, greeted: false })
    }

    // Losing a select to input or paint doesn't lose a partly read line or restart the deadline.
    pub(crate) async fn next(&mut self) -> Result<Option<Frame>, String> {
        let mut bounded = (&mut self.frames).take(MAX_LINE + 1 - self.line.len() as u64);
        let read = timeout_at(self.deadline, bounded.read_until(b'\n', &mut self.line)).await
            .map_err(|_| "the attachment did not answer in time".to_string())?.map_err(|error| error.to_string())?;
        if self.line.len() as u64 > MAX_LINE { return Err("it sent a line past the bound".into()); }
        if read == 0 || !self.line.ends_with(b"\n") { return Ok(None); }
        self.deadline = Instant::now() + SILENCE;
        let mut frame: Value = serde_json::from_slice(&self.line).map_err(|error| format!("it said something else: {error}"))?;
        self.line.clear();
        let frame = if let Some(error) = frame["error"].as_str() {
            Frame::Problem(crate::costa::escaped(error.as_bytes()))
        } else if !self.greeted {
            if frame["attach"].as_u64() != Some(ATTACH_VERSION) {
                return Err(if frame["attach"].is_null() { "The session host is an older piccosta build; update it to attach" } else { "The session host uses a different attach protocol; update both ends to the same build" }.into());
            }
            self.greeted = true;
            Frame::Other
        } else if let Some(view) = frame.get_mut("view") {
            self.resume.view(view);
            Frame::View(view.take())
        } else if let Some(ordered) = frame.get_mut("ordered") {
            if ordered["offline"] == true {
                Frame::Baseline(Value::Null, self.resume.ordered.take().is_some())
            } else {
                let cursor: Cursor = serde_json::from_value(ordered["cursor"].take()).map_err(|_| "missing ordered cursor".to_string())?;
                if let Some(baseline) = ordered.get_mut("baseline") {
                    Frame::Baseline(baseline.take(), self.resume.ordered.replace(cursor).is_some())
                } else {
                    if !self.resume.ordered.is_some_and(|previous| previous.epoch == cursor.epoch && previous.sequence.checked_add(1) == Some(cursor.sequence)) { return Err("its ordered events were out of step".into()); }
                    self.resume.ordered = Some(cursor);
                    Frame::Ordered(ordered["event"].take())
                }
            }
        } else if frame.get("live").is_some() { Frame::Live(frame["live"].take()) }
        else if frame.get("skipped").is_some() { Frame::Skipped }
        else if let Some(state) = frame.get_mut("state") {
            let model = state.get("sessionModel").and_then(|model| serde_json::from_value(model.clone()).ok());
            Frame::State(state["running"] == true, state["working"] == true, model, state.take())
        }
        else if frame["controls"]["version"].as_u64() == Some(super::controls::CONTROLS_VERSION) { Frame::Controls }
        else if frame.get("failed").is_some() { Frame::Failed(frame["failed"].take()) }
        else if frame.get("answer").is_some() { Frame::Answer(frame["answer"].take()) }
        else if frame["scratch"]["version"].as_u64() == Some(crate::costa::scratch::VERSION) {
            serde_json::from_value(frame["scratch"]["notice"].take()).map(Frame::Scratch).unwrap_or(Frame::Other)
        }
        else { Frame::Other };
        Ok(Some(frame))
    }

    pub(crate) async fn send(&mut self, line: &str) -> Result<(), String> {
        self.input.write_all(format!("{line}\n").as_bytes()).await.map_err(|error| error.to_string())
    }

    pub(crate) async fn why(self) -> Result<(), String> {
        drop(self.input);
        match self.ending {
            Ending::Socket => Ok(()),
            Ending::Command(mut child, _group, mut errors, program) => {
                let (status, errors) = tokio::time::timeout(SILENCE, async { (child.wait().await, (&mut errors.0).await.unwrap_or_default()) })
                    .await.map_err(|_| "the attachment command closed stdout but did not exit".to_string())?;
                let status = status.map_err(|error| error.to_string())?;
                if status.success() { Ok(()) } else { Err(format!("{} {status}: {}", program.to_string_lossy(), String::from_utf8_lossy(&errors).trim())) }
            }
        }
    }
}

// The session and options shared by each connection. `open` adds the current resume cursors.
pub(crate) fn request(id: &str, file: &str, args: &[String]) -> Value {
    serde_json::json!({"do": "attach", "id": id, "file": file, "attach": ATTACH_VERSION,
        "controls": super::controls::CONTROLS_VERSION, "scratch": crate::costa::scratch::VERSION, "errors": 1, "args": crate::cli::session_flags(args)})
}
