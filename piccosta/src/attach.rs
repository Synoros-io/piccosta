// Attaching to a session: one stream that every frontend reads the same way, wherever it is (a
// second piccosta on this machine reads it in-process, tui/attach.rs; another node's through a
// command's stdin and stdout), with its input going back on the same attachment.
//
// The stream is JSON lines of text, what the window shows (attach/view.rs), never the file:
// - the view: {"view": {mode, title, model, ..., messages}}, first the newest page of messages
//   ("replace"), then each message as the file gets it ("add", or "replace" when what came changed
//   what was before: a branch, a compaction), each naming the entries its messages start and end
//   at. {"do": "older", "before": entry} brings the page before the reader's first ("prepend");
//   {"do": "output", "id", "from", "rows"} a screen of one call's output. The file is the buffer: a
//   slow reader reads it later, and nothing grows meanwhile. A reader attaching again with "had":
//   {first, last} gets what came after its last, when both are still shown, else the newest page;
// - the live lane: the reply forming in the runtime that runs the session (runtime.rs subscribe
//   with events), each event as the window draws it as {"live": event}, never sent ahead of the
//   view of the file it follows. A preview only: the view brings each message whole. Held in a
//   bounded ring; a reader that falls LIVE_RING lines behind has them dropped ({"skipped": count}
//   says so) and is given what has formed so far again, as a reader that attaches partway first is;
// - the ordered runtime lane: {"ordered": {cursor, event}} after the view of the file through
//   where it was when the event happened. A cursor names the runtime epoch and last sequence
//   received. A missing/expired cursor gets a baseline at its own cursor, not a claim to have
//   replayed the lost transitions;
// - {"state": {running, working, ...}} reports current metadata and keeps an idle link alive.
//   These snapshots do not carry question, error, retry or compaction transitions;
// - {"scratch": {"version": 1, "notice": ...}} for a reader that requested scratch v1: the
//   current far file (absolute path, length, opaque revision) or its absence, then changes;
// - {"failed": {run, log, tail}} when a run started for a message ended without answering it, once
//   on each attachment, until the session answers;
// - {"answer": ...} for each input line, in order: {"do": "send", "text"} sends a message (to
//   whatever runs the session; the session host opens one that nobody runs) and {"do": "stop"} is
//   a hard stop of the session's runtime, leaving its journal in place. A send may carry
//   {"keyboard": {"version": 1, "interface"}}: its text was typed at that interface's keyboard
//   (client.rs KEYBOARD_VERSION), unless an agent's command asks (service.rs who_asks); without
//   it, the message is a frontend's. A reader that asked for controls gets {"controls":
//   {"version": 1}} first and may send pictures and change the session (controls.rs).
// It needs no runtime: an idle session's journal is read all the same, and its live lane starts
// when something runs it. Everything runs as the account that attached, with that account's
// sessions and models: the reader only reads the journal and adds messages.

pub mod client;
pub mod controls;
mod view;
pub(crate) mod wire;

use crate::message::{AgentMessage, InputOrigin, UserMessage};
use serde_json::{Value, json};
use sha2::Digest;
use std::collections::VecDeque;
use std::io::{BufRead, Read, Seek};
use view::View;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt};

// The most an input line may be: a message as long as the TUI lets a paste be (term.rs MAX_CLIP).
pub const MAX_REQUEST: u64 = 1024 * 1024;
pub(crate) const ATTACH_VERSION: u64 = 2;
// How often the journal is looked at for growth: an agent writes a message at a time, and a fifth
// of a second is well under what a reader notices, for one stat each time.
const POLL: Duration = Duration::from_millis(200);
// How often the runtime is asked whether it runs and works (its answer waits at most 250 ms), and
// looked for again to read the reply forming when none was there.
const STATUS_EVERY: Duration = Duration::from_secs(1);
// The state is said at least this often, changed or not; a reader gives up after three missed.
pub const HEARTBEAT: Duration = Duration::from_secs(5);
// How long a frame waits for its reader: as long as the reader itself waits on a silent stream.
const WRITE_WAIT: Duration = HEARTBEAT.saturating_mul(3);
// The most readers one session has at once (B2): a person's windows, here and on other machines,
// with room; one more is refused, saying so.
const MAX_READERS: usize = 16;
// How many sessions' summaries are kept for a tail's readers, each with the file's identity and
// length it was made from: a few pages' worth of sessions, a few KiB each.
const SUMMARIES: usize = 64;
// A session file's first line, its header, is a few hundred bytes; this bounds the read of one.
const MAX_HEAD: u64 = 64 * 1024;
// Live events held for a slow reader, a few seconds of a model's deltas, before it's given the whole
// reply forming again instead (Live heard).
const LIVE_RING: usize = 256;
// The most of a session's file the host reads for a view at once, here and never sent: about the
// last few hundred messages of a busy session (128 MiB journals exist), and what it reads again
// before that when a window scrolls past what it holds.
const TAIL_BYTES: u64 = 4 * 1024 * 1024;

// What a reader asked of its attachment, who it is, and the command line of the window it is (the
// flags a session it opens to answer a message runs with).
// `had`: the entries the messages it has start and end at, when it had a view of this session.
pub(crate) struct Asked { pub scratch: bool, pub controls: bool, pub caller: crate::service::Caller, pub args: Vec<String>, pub after: Option<crate::runtime::Cursor>, pub had: Option<(String, String)> }

pub(crate) fn anchor_hash(bytes: &[u8]) -> String { sha2::Sha256::digest(bytes).iter().map(|byte| format!("{byte:02x}")).collect() }

// A message: to whatever runs the session, else into it, with the session host opening the session
// to answer it (runtime.rs send). Typed at a keyboard, it's kept as the person's input under the
// interface it names; anything else is a frontend's message, unverified. A person's window opens a
// session nothing runs first, with its own command line (`args`), so it runs as that window asked.
fn send(agent_dir: &Path, file: &Path, text: &str, images: Vec<crate::message::Content>, typed: Option<&str>, caller: crate::service::Caller, args: &[String]) -> Result<Value, String> {
    if text.trim().is_empty() && images.is_empty() { return Err("nothing to send".into()); }
    // A message opens a closed session again, as a manager's does.
    crate::session::set_closed(agent_dir, file, false);
    if caller == crate::service::Caller::Person && !crate::runtime::running(file) { crate::service::open(file, None, args, caller)?; }
    let message = UserMessage::new(text, images, InputOrigin::frontend("remote"));
    let sent = match typed {
        Some(interface) => crate::runtime::send_keyboard(file, &message, interface)?,
        None => crate::runtime::send(file, &message, None, caller)?,
    };
    Ok(json!({"sent": sent.said()}))
}

// The interface a send says its text was typed at, when it says so in a form this build knows.
//
// What the claim is worth: the far side trusts a login as the same account (costa's certificate
// and sshd decided that), and nothing more. Any process of that account could set this field,
// as it could type into a TUI on this machine; the record says where the input came in, as the
// local keyboard's does, not who pressed the keys. Only the TUI's and the desktop's keyboard
// handlers set it (client.rs send_request); the CLI, scripts and agents send without it.
fn typed(asked: &Value) -> Option<&str> {
    // An interface is a short label for a person to read, like "desktop" or "tui on laptop".
    const INTERFACE_CHARS: usize = 64;
    let claim = &asked["keyboard"];
    let interface = claim["interface"].as_str()?;
    (claim["version"].as_u64() == Some(client::KEYBOARD_VERSION)
        && !interface.trim().is_empty()
        && interface.chars().count() <= INTERFACE_CHARS
        && !interface.chars().any(char::is_control))
    .then_some(interface)
}

// End the session's runtime without closing its journal or starting another turn.
fn stop(file: &Path) -> Result<Value, String> {
    Ok(json!({"stopped": if crate::runtime::end(file, "stop").transpose()?.is_some() { "stopped" } else { "nothing runs it" }}))
}

// Start at the first whole entry in the tail window. If none fits, return the start of
// the single oversized entry. The caller leaves its closing newline outside `end`.
fn tail_start(journal: &mut (impl Read + Seek), end: u64) -> std::io::Result<(u64, Vec<u8>)> {
    journal.seek(std::io::SeekFrom::Start(0))?;
    let mut head = Vec::new();
    std::io::BufReader::new((&mut *journal).take(MAX_HEAD)).read_until(b'\n', &mut head)?;
    let header_end = head.len() as u64;
    let from = end.saturating_sub(TAIL_BYTES);
    if from <= header_end { return Ok((header_end.min(end), head)); }

    let mut before = from - 1;
    journal.seek(std::io::SeekFrom::Start(before))?;
    let mut skipped = Vec::new();
    std::io::BufReader::new((&mut *journal).take(end - before)).read_until(b'\n', &mut skipped)?;
    if skipped.ends_with(b"\n") { return Ok((before + skipped.len() as u64, head)); }
    // Reuse the window's buffer. Search each earlier chunk from the end, not the start:
    // there may be many short entries before the oversized one in that chunk.
    while before > header_end {
        let start = before.saturating_sub(TAIL_BYTES).max(header_end);
        skipped.resize((before - start) as usize, 0);
        journal.seek(std::io::SeekFrom::Start(start))?;
        journal.read_exact(&mut skipped)?;
        if let Some(i) = skipped.iter().rposition(|&b| b == b'\n') {
            return Ok((start + i as u64 + 1, head));
        }
        before = start;
    }
    Ok((header_end, head))
}

#[test]
fn tail_starts_at_oversized_entry_not_header() {
    let mut journal = b"header\nolder\nprevious\n".to_vec();
    let start = journal.len();
    journal.resize(start + 2 * TAIL_BYTES as usize + 1, b'x');
    let end = journal.len() as u64;
    journal.push(b'\n');
    assert_eq!(tail_start(&mut std::io::Cursor::new(journal), end).unwrap(), (start as u64, b"header\n".to_vec()));
}

// The live lane between the runtime and the reader: the lines waiting for it, how many it was too
// slow for since it last heard, how many of those waiting came live rather than with what had
// formed, and a wake for the attachment.
#[derive(Default)]
struct Live { ring: Mutex<(VecDeque<String>, u64, usize)>, arrived: tokio::sync::Notify }

impl Live {
    // What had formed when this reader subscribed, all of it: it grows with the turn's steps
    // (runtime.rs keep), and a reader needs every one.
    fn formed(&self, formed: Vec<String>) {
        self.ring.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).0.extend(formed);
        self.arrived.notify_one();
    }

    // A live line for the reader. Output: false when the reader is LIVE_RING lines behind: what's
    // waiting is dropped and counted, and the caller takes the whole reply forming again rather
    // than leave the reader with a hole it could fill only from the journal, which for an ACP
    // agent's turn holds nothing of it until the turn ends.
    fn heard(&self, line: String) -> bool {
        let mut ring = self.ring.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if ring.2 == LIVE_RING {
            ring.1 += ring.0.len() as u64;
            (ring.0, ring.2) = (VecDeque::new(), 0);
            return false;
        }
        ring.0.push_back(line);
        ring.2 += 1;
        drop(ring);
        self.arrived.notify_one();
        true
    }
}

// Read the reply forming from whatever runs the session, for as long as the attachment lasts,
// looking for a runtime again when there's none or it ends: from memory when this process runs it
// (the session host's runtimes), else on its runtime's socket. A reader that falls behind
// subscribes again at once, which brings what has formed so far whole.
async fn read_live(file: PathBuf, live: Arc<Live>) {
    loop {
        let mut behind = false;
        if let Some((formed, mut lines)) = crate::runtime::live(&file) {
            live.formed(formed);
            while let Some(line) = lines.recv().await {
                if !live.heard(line) { behind = true; break; }
            }
        } else if let Ok(mut stream) = crate::ipc::connect_async(&file).await
            && stream.write_all(format!("{}\n", json!({"do": "subscribe", "events": true})).as_bytes()).await.is_ok()
        {
            let mut lines = tokio::io::BufReader::new(stream).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                // Its first line says it's subscribed; the rest are events of the reply forming.
                if !serde_json::from_str::<Value>(&line).is_ok_and(|said| said.get("ok").is_some()) && !live.heard(line) { behind = true; break; }
            }
        }
        if !behind { tokio::time::sleep(STATUS_EVERY).await; }
    }
}

// Ends a task when the attachment that started it ends, however it ends.
struct Ends(tokio::task::JoinHandle<()>);
impl Drop for Ends { fn drop(&mut self) { self.0.abort(); } }

// One frame, written now and flushed. A reader that hasn't taken it within WRITE_WAIT is cut (it
// attaches again from where its copy stands), so the stream never waits on it longer, and nothing
// here grows for it meanwhile. Output: false when the reader has gone or was cut.
async fn say(output: &mut (impl AsyncWrite + Unpin), frame: &str) -> bool {
    let written = async { output.write_all(format!("{frame}\n").as_bytes()).await.is_ok() && output.flush().await.is_ok() };
    tokio::time::timeout(WRITE_WAIT, written).await.unwrap_or(false)
}

// Attach a reader to the session in `file`: the view of it, above, on `output`, with input lines
// read from `input`, until the reader goes (a write fails). Each frame is written as it's made, and
// a slow reader paces the file's reading by its own. The file must already be known to be a
// session of this account's (whoever names it to here checks that).
// Output: Err when the session can't be read.
pub(crate) async fn attach(agent_dir: PathBuf, file: PathBuf, asked: Asked, mut input: impl AsyncBufRead + Unpin, mut output: impl AsyncWrite + Unpin) -> Result<(), String> {
    let Asked { scratch, controls, caller, args, mut after, had } = asked;
    let _reader = Reader::count(&file)?;
    let fail = |error: std::io::Error| format!("{}: {error}", file.display());
    let live = Arc::new(Live::default());
    let _reading = Ends(tokio::spawn(read_live(file.clone(), live.clone())));
    let journal = crate::session::open_reader(&file).map_err(fail)?;
    let identity = crate::platform::file_identity(&journal).map_err(fail)?;
    let scratch_path = if scratch {
        let (agent_dir, file) = (agent_dir.clone(), file.clone());
        tokio::task::spawn_blocking(move || {
            let header = crate::session::index::header(&file).map_err(|error| error.to_string())?;
            std::path::absolute(crate::scratchpad::path(Path::new(&header.cwd), &agent_dir)).map_err(|error| error.to_string())
        }).await.map_err(|error| error.to_string()).and_then(|result| result).map(Some)
    } else { Ok(None) };
    let mut last_scratch = None;
    let length = journal.metadata().map_err(fail)?.len();
    if !say(&mut output, &json!({"attach": ATTACH_VERSION}).to_string()).await { return Ok(()); }
    if controls && !say(&mut output, &json!({"controls": {"version": controls::CONTROLS_VERSION}}).to_string()).await { return Ok(()); }
    // A line with pictures in it is bigger than a message alone.
    let bound = if controls { controls::MAX_INPUT } else { MAX_REQUEST };
    // The view, read off the async threads (the end of the file, parsed), its newest page sent at
    // once. What the file before it says (its cost, title, model) is read whole in the background
    // and comes after, so the first screen never waits on a 128 MiB file.
    let opened = file.clone();
    let mut view = tokio::task::spawn_blocking(move || View::open(&opened, journal, length)).await.map_err(|error| error.to_string())?.map_err(fail)?;
    let first = view.first_frame(had.as_ref().map(|(first, last)| (first.as_str(), last.as_str())));
    if !say(&mut output, &first.to_string()).await { return Ok(()); }
    let mut summary = view.partial().then(|| {
        let (agent_dir, file, covered) = (agent_dir.clone(), file.clone(), view.read());
        tokio::task::spawn_blocking(move || summarized(&agent_dir, &file, covered))
    });
    // An input line as it arrives: read_until keeps what it read when the select below picks
    // another branch first, and each read takes no more than what's left of the bound. A line
    // past the bound is answered once with an error and dropped up to its newline (`dropping`);
    // the attachment goes on.
    let (mut line, mut dropping) = (Vec::new(), false);
    let (mut input_open, mut state, mut asked, mut said) = (true, Value::Null, Instant::now() - STATUS_EVERY, Instant::now());
    let mut tick = tokio::time::interval(POLL);
    let mut external_polled = Instant::now() - POLL;
    loop {
        // This lane is only metadata, once per status tick and before the first state frame.
        if asked.elapsed() >= STATUS_EVERY && scratch {
            use crate::costa::scratch::{self, Notice};
            let now = match &scratch_path {
                Ok(Some(path)) => scratch::notice(path),
                Err(error) => Notice::Empty(error.clone()),
                Ok(None) => unreachable!(),
            };
            if last_scratch.as_ref() != Some(&now) {
                let frame = json!({"scratch": {"version": scratch::VERSION, "notice": now}});
                if !say(&mut output, &frame.to_string()).await { return Ok(()); }
                last_scratch = Some(now);
            }
        }
        // A file replaced or cut short ends the attachment; the reader's next one starts on the new.
        let current = crate::session::open_reader(&file).map_err(fail)?;
        let length = current.metadata().map_err(fail)?.len();
        if crate::platform::file_identity(&current).map_err(fail)? != identity || length < view.read() { return Ok(()); }
        let ordered = match crate::runtime::replay(&file, after) {
            Some(events) => Some(events),
            None if external_polled.elapsed() >= POLL => {
                external_polled = Instant::now();
                remote_replay(&file, after).await?
            }
            None => None,
        };
        let backlog = ordered.as_ref().is_some_and(|events| events.len() == crate::runtime::ORDERED_BATCH);
        for mut event in ordered.into_iter().flatten() {
            // What the file had when it happened goes first.
            if let Some(frame) = view.grow(event["at"].as_u64().unwrap_or(0)).map_err(fail)? && !say(&mut output, &frame.to_string()).await { return Ok(()); }
            after = serde_json::from_value(event["cursor"].clone()).ok();
            if let Some(event) = event.as_object_mut() { event.remove("at"); }
            view.event(&mut event["event"]);
            if !say(&mut output, &json!({"ordered": event}).to_string()).await { return Ok(()); }
            said = Instant::now();
        }
        // Finish a numbered backlog before sending later messages or lossy previews past it.
        if backlog { external_polled = Instant::now() - POLL; continue; }
        if let Some(frame) = view.grow(length).map_err(fail)? {
            if !say(&mut output, &frame.to_string()).await { return Ok(()); }
            said = Instant::now();
        }
        // Then the live lane, each event as the window draws it.
        let (events, skipped, _) = std::mem::take(&mut *live.ring.lock().unwrap_or_else(|poisoned| poisoned.into_inner()));
        let skipped = (skipped > 0).then(|| json!({"skipped": skipped}));
        let events = events.into_iter().filter_map(|line| serde_json::from_str::<Value>(&line).ok()).filter_map(|mut event| view.event(&mut event).then(|| json!({"live": event})));
        for frame in skipped.into_iter().chain(events) {
            if !say(&mut output, &frame.to_string()).await { return Ok(()); }
            said = Instant::now();
        }
        if asked.elapsed() >= STATUS_EVERY {
            asked = Instant::now();
            let status = tokio::task::spawn_blocking({ let file = file.clone(); move || crate::runtime::status(&file) }).await.unwrap_or(None);
            let mut now = json!({"running": status.is_some(), "working": status.as_ref().is_some_and(|status| status["working"] == true)});
            let status = status.unwrap_or_default();
            for field in ["sessionModel", "workingMs", "phase", "queued", "jobs"] { now[field] = status[field].clone(); }
            // What only this host knows: its plan's usage for the session's model's provider, what
            // idle compaction did last, and its agent dir (/status).
            let provider = status["sessionModel"]["model"].as_str().and_then(|model| model.split('/').next()).unwrap_or_default().to_string();
            now["planUsage"] = crate::scale::plan_usage(&agent_dir, &provider);
            now["idleNote"] = json!(crate::runtime::idle_note(&crate::session::id_of(&file)));
            now["agentDir"] = json!(agent_dir);
            if now["running"] == false && after.take().is_some() && !say(&mut output, "{\"ordered\":{\"offline\":true}}").await { return Ok(()); }
            if (now != state || said.elapsed() >= HEARTBEAT) && !say(&mut output, &json!({"state": now}).to_string()).await { return Ok(()); }
            if now != state || said.elapsed() >= HEARTBEAT { said = Instant::now(); }
            state = now;
        }
        let mut bounded = (&mut input).take(bound + 1 - line.len() as u64);
        tokio::select! {
            _ = tick.tick() => {}
            () = live.arrived.notified() => {}
            // What the file before the view said, when it's read: the title, model and cost again.
            made = async { summary.as_mut().expect("guarded").await }, if summary.is_some() => {
                summary = None;
                if !say(&mut output, &view.summarized(made.unwrap_or_default()).to_string()).await { return Ok(()); }
            }
            read = bounded.read_until(b'\n', &mut line), if input_open => match read {
                Ok(_) if line.len() as u64 > bound => {
                    line.clear();
                    if !dropping && !say(&mut output, &json!({"answer": {"error": "an input line past the bound; dropped"}}).to_string()).await { return Ok(()); }
                    dropping = true;
                }
                Ok(_) if line.ends_with(b"\n") && dropping => (line, dropping) = (Vec::new(), false),
                Ok(_) if line.ends_with(b"\n") => {
                    let asked: Value = serde_json::from_slice(&std::mem::take(&mut line)).unwrap_or_default();
                    // The page before what the reader has, then the answer saying it's there; and a
                    // screen of a call's output, as the answer.
                    if asked["do"] == "older" {
                        if !say(&mut output, &view.older(asked["before"].as_str().unwrap_or_default()).map_err(fail)?.to_string()).await { return Ok(()); }
                        if !say(&mut output, &json!({"answer": {"older": true}}).to_string()).await { return Ok(()); }
                        continue;
                    }
                    if asked["do"] == "output" {
                        let shown = view.output(asked["id"].as_str().unwrap_or_default(), asked["from"].as_u64().unwrap_or(0) as usize, asked["rows"].as_u64().unwrap_or(1) as usize);
                        if !say(&mut output, &json!({"answer": shown}).to_string()).await { return Ok(()); }
                        continue;
                    }
                    let (agent_dir, file, args) = (agent_dir.clone(), file.clone(), args.clone());
                    // The interface label is metadata. Only the original connection's caller
                    // classification, not this request, allows it to be a keyboard input.
                    let keyboard = caller == crate::service::Caller::Person;
                    let answer = tokio::task::spawn_blocking(move || match asked["do"].as_str() {
                        Some("send") => {
                            let images = if controls { controls::images(&asked) } else { Ok(Vec::new()) };
                            images.and_then(|images| send(&agent_dir, &file, asked["text"].as_str().unwrap_or_default(), images, typed(&asked).filter(|_| keyboard), caller, &args))
                        }
                        Some("stop") => stop(&file),
                        _ if controls => controls::act(&agent_dir, &file, &asked, caller, if keyboard { &args } else { &[] }),
                        _ => Err("no such input".into()),
                    }).await.unwrap_or_else(|error| Err(error.to_string()));
                    if !say(&mut output, &json!({"answer": answer.unwrap_or_else(|error| json!({"error": error}))}).to_string()).await { return Ok(()); }
                    said = Instant::now();
                }
                // The reader has no more to say (its end, unfinished or not); it may still be reading.
                _ => input_open = false,
            },
        }
    }
}

// An ACP/rpc/print runtime is in another process. Pull the same bounded page through its socket;
// a missing runtime is normal, but an older runtime cannot substitute snapshots for this lane.
async fn remote_replay(file: &Path, after: Option<crate::runtime::Cursor>) -> Result<Option<Vec<Value>>, String> {
    let file = file.to_path_buf();
    let answer = tokio::task::spawn_blocking(move || crate::runtime::ask(&file, json!({"do": "ordered", "after": after}), STATUS_EVERY)).await.map_err(|error| error.to_string())?;
    match answer {
        crate::runtime::Asked::Answered(mut reply) if reply["ordered"].is_array() => Ok(serde_json::from_value(reply["ordered"].take()).ok()),
        crate::runtime::Asked::Answered(reply) if reply["error"] == "no such request" => Err("The session runtime is an older piccosta build; update it to attach".into()),
        _ => Ok(None),
    }
}

// The readers attached to each session now, for MAX_READERS; a reader leaves the count when it ends.
static READERS: std::sync::LazyLock<Mutex<std::collections::HashMap<PathBuf, usize>>> = std::sync::LazyLock::new(Default::default);
struct Reader(PathBuf);
impl Reader {
    fn count(file: &Path) -> Result<Self, String> {
        let mut readers = READERS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let count = readers.entry(file.to_path_buf()).or_default();
        if *count >= MAX_READERS { return Err(format!("{} has {MAX_READERS} readers already, the most it takes", file.display())); }
        *count += 1;
        Ok(Self(file.to_path_buf()))
    }
}
impl Drop for Reader {
    fn drop(&mut self) {
        let mut readers = READERS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(count) = readers.get_mut(&self.0) { *count -= 1; if *count == 0 { readers.remove(&self.0); } }
    }
}

// The summaries made lately (summary), each by its session's file with the identity and length of
// the file it was made from, so a reader of a session that hasn't changed since doesn't read it
// whole again.
type Summaries = std::collections::HashMap<PathBuf, ((u64, u64), u64, Value)>;
static MADE: std::sync::LazyLock<Mutex<Summaries>> = std::sync::LazyLock::new(Default::default);

// The summary of the session in `file` up to `length` bytes: the one kept, when the file is the
// same one and it was made to the same length, else made now (a read of all of it) and kept,
// another kept one giving way past SUMMARIES.
fn summarized(agent_dir: &Path, file: &Path, length: u64) -> Value {
    let Ok(handle) = crate::session::open_reader(file) else { return Value::Null };
    let identity = crate::platform::file_identity(&handle).ok();
    let made = |made: &Summaries| made.get(file).filter(|(kept, kept_length, _)| Some(*kept) == identity && *kept_length == length).map(|(.., summary)| summary.clone());
    if let Some(summary) = made(&MADE.lock().unwrap_or_else(|poisoned| poisoned.into_inner())) { return summary; }
    let mut bytes = Vec::new();
    if handle.take(length).read_to_end(&mut bytes).is_err() { return Value::Null; }
    let summary = summary(agent_dir, file, &String::from_utf8_lossy(&bytes));
    let mut kept = MADE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if kept.len() >= SUMMARIES && let Some(oldest) = kept.keys().next().cloned() { kept.remove(&oldest); }
    if let Some(identity) = identity { kept.insert(file.to_path_buf(), (identity, length, summary.clone())); }
    summary
}

// What a view starting from a tail can't work out from it, from the session's file up to the view's
// start (`text`): its title, kind, model, level and team, how much context its next request carries,
// and its cost, all as a view of the whole file works them out (attach/view.rs account). Null when
// it can't be read.
fn summary(agent_dir: &Path, file: &Path, text: &str) -> Value {
    use crate::session::SessionEntry;
    let Ok(session) = crate::session::Session::parse(file, text) else { return Value::Null };
    let (model, thinking) = session.state();
    let (projection, branch) = (session.projection(), session.path_to_leaf());
    let mut cost = crate::provider::responses::Tally::default();
    for message in projection.iter().flat_map(|entry| &entry.messages) {
        if let AgentMessage::Assistant(reply) = message { cost.add(&reply.usage, &reply.provider); }
    }
    for entry in &branch {
        if let SessionEntry::Usage { provider, usage, .. } = entry { cost.add(usage, provider); }
    }
    // The model's window and whether it runs fast here, from this host's models.
    let found = model.as_ref().and_then(|(provider, id)| crate::model::ModelRegistry::load(&agent_dir.join("models.json")).ok()?.resolve(&format!("{provider}/{id}")).ok().map(|found| (found.context_window, crate::agent::service_tier(&session, found).as_deref() == Some(crate::provider::FAST_TIER))));
    json!({"title": crate::host::title(&session), "model": model.map(|(provider, id)| format!("{provider}/{id}")), "thinking": thinking,
        "team": crate::host::team(&session), "contextTokens": crate::compaction::estimate_projected_context_tokens(&projection, &branch).tokens, "cost": cost,
        "contextWindow": found.map(|found| found.0), "fast": found.map(|found| found.1)})
}
