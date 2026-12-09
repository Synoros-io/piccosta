// A voice call: one session in the agent directory takes spoken turns. `piccosta voice run-call` is
// the call's one process. It starts the user's voice programs (listen, filler, speak), runs `capture`
// for each press of the button and one `play` for the whole call, and speaks the protocol in
// direction.md ("Voice call protocol") with them. The button (`voice start` / `voice stop`) and each
// `say` reach it on `voice.sock` in the agent directory. Transcripts go to the session through its
// durable delivery at once, so main never waits on a voice program.
//
// Every program a job's `use` list names starts at /call, and each job uses the first that answered
// `ready` offering it. A program misses with an `error`, by going away, or by staying silent past
// its job's `deadlineMs` (ANSWER_WAIT when the list has one program and no deadline): the request
// moves to the next program in the list. Past the last, listen fails the turn and says so, the
// filler leaves it quiet, and speech skips the utterance and main is told it wasn't heard. When
// one program does the next jobs too, their requests ride along in the one before (asking ahead).

use crate::message::{AgentMessage, Content, CustomMessage, InputOrigin, TextOrBlocks, UserMessage};
use crate::runtime::Asked;
use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::io::Write;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{mpsc, oneshot};
use tokio::time::Instant;

mod mic;
use mic::Microphone;

const LOCK_FILE: &str = "voice.lock";
const CALL_FILE: &str = "call.json";
const CALL_LOCK_FILE: &str = "voice.call.lock";
const LOG_FILE: &str = "voice.log";
// Programs' stderr goes to voice.log beside the timing lines (about 2 KB a turn), so 10 MiB holds
// thousands of turns. A call that starts past it moves the old log to voice.log.1: that bounds it
// across calls; a program that floods it within one call isn't stopped.
const LOG_LIMIT: u64 = 10 * 1024 * 1024;
// The call's socket is `voice.sock` in the agent directory: ipc names a socket after this stem.
const SOCKET_STEM: &str = "voice";
// Two minutes bounds a missed button release.
const MAX_HOLD_SECONDS: u64 = 120;
// Half a second bounds noticing a hangup nobody told the socket about.
const CALL_POLL: Duration = Duration::from_millis(500);
// Reap within an audio frame without reusing the group id too early.
const REAP_POLL: Duration = Duration::from_millis(20);
// A program gets a second to exit at the end of its input, and a capture to flush after release.
const CALL_EXIT_GRACE: Duration = Duration::from_secs(1);
// The bound on a program that stays connected and silent when its job sets no `deadlineMs` (allowed
// only for a list of one), from the old voice.rs LISTEN_FINISH ("batch recognizers get thirty
// seconds after release"): no transcript, phrase or sound that long is a miss.
const ANSWER_WAIT: Duration = Duration::from_secs(30);
// How long /call waits for the programs' `ready`: a program loading a model takes seconds. Past it
// the call is hung up.
const READY_WAIT: Duration = Duration::from_secs(60);
// End-to-end client budget for `/call` (admission + READY_WAIT + transport margin).
pub const CALL_WAIT: Duration = Duration::from_secs(75);
const READY_RETRY: Duration = Duration::from_millis(50);
// The owner asks for committed filler phrases before each request; a local socket answers in well
// under a millisecond, and a stuck call process mustn't hold main up longer than a status check.
const HEARD_WAIT: Duration = Duration::from_millis(250);
// Recognisers take 16 kHz mono (direction.md, "Wire format"); `play` defaults to 48 kHz, PipeWire's
// default clock, so nothing resamples twice.
const MIC_RATE: u64 = 16_000;
const PLAY_RATE: u64 = 48_000;
const SAMPLE_BYTES: usize = 2;
// At most 100 ms of 16 kHz audio goes to listen in one message.
const CAPTURE_READ: usize = 3_200;
// A short lead before hear's first word; leave two capture frames for loose word offsets.
const VOICE_LEAD: Duration = Duration::from_millis(200);
const HEAR_FALLBACK: &str = "No hear program is available; using button turns without voice interruption.";
// Keep filler responses ultra-brief (~1 short acknowledgement phrase) so the main model owns the answer.
const MAX_WORDS: usize = 15;
// Writing to `play` at most 200 ms ahead keeps what was heard knowable at a cut (direction.md,
// "Playback"); 20 ms slices keep the lead within one slice of that.
const PLAY_LEAD: Duration = Duration::from_millis(200);
const PLAY_SLICE: Duration = Duration::from_millis(20);
// The quiet between the filler's last phrase and main's first `say`. Without one, main's sentence
// ran straight on from the phrase's last sample, which Jack heard on his first call: "It kind of
// hitches a little bit when the main model kicks in" (2026-11-20). 150 ms keeps a natural breath
// without adding noticeable dead air.
const HANDOVER_PAUSE: Duration = Duration::from_millis(150);
// About 500 tokens of conversation for the filler, and the 2026-11-20 hint list of about 76 tokens
// that took hinted Qwen3-ASR from 12 to 28 of 30 names (direction.md).
const CONTEXT_CHARS: usize = 2_000;
const HINT_CHARS: usize = 300;
// An event names a tool "with its name and a few words" (direction.md): twelve words hold a
// command's program and first arguments, or a path. A lull's fill carries the newest 20 events,
// about the 2,000 characters the filler's context holds at that size.
const ABOUT_WORDS: usize = 12;
const LULL_EVENTS: usize = 20;

// The custom type of the note on spoken input; older sessions carry it under this name.
const TURN_KIND: &str = "voice-quick";
const CALL_KIND: &str = "voice-call";
const FILLER_KIND: &str = "voice-filler";

// Ephemeral voice harness notices appended beside a turn never represent consumed queued input.
pub(crate) fn is_voice_notice(custom_type: &str) -> bool {
    matches!(custom_type, TURN_KIND | CALL_KIND | FILLER_KIND)
}
// A pre-`say` owner accepts `voice-call` but speaks ordinary assistant text. Don't ask it.
pub(crate) const CALL_REQUEST: &str = "voice-say-call";
pub(crate) const HANGUP_NOTICE: &str = "voice-hangup";
// What the call process asks the owner to show on screen: a turn that failed.
pub(crate) const NOTE: &str = "voice-note";

const CALL_PROMPT: &str = "The user is on a voice call and may also type. Spoken words arrive as a speech-recognition transcript that may have errors.";
const MAIN_PROMPT: &str = "A smaller model is filling in for you while you think, and what it says will follow in a note. Pick up as if it was you: don't repeat it, and correct it naturally if it got something wrong.";
const SAY_PROMPT: &str = "You have three channels on a voice call: (1) `say`, which is spoken aloud—keep your FIRST `say` to one short plain sentence (<= 15 words) so speech starts immediately, then call `say` again if you need 1-2 more sentences, and pronounce math/symbols in English words, never raw LaTeX or markdown; (2) your normal assistant text, which renders TeX/LaTeX math, code blocks, tables and links in the terminal—put formulas, symbols and code there instead of reading them aloud, and don't repeat what you said; (3) the session scratchpad file for longer derivations or notes. Only `say` is heard. Now act on the user's instructions.";
// The filler only covers silence and leans toward mild agreement (its teacher does), so main is told
// that agreeing with or praising the user there was never its own position (Jack, 2026-11-21:
// "slight praise is fine as long as the main model doesnt skew on it").
const FILLED_PROMPT: &str = "The smaller model said this for you while you thought, and the user heard it. It only filled the silence and hadn't thought about the question, so any agreement or praise in it isn't your judgement: say what you actually think. What it said:";
const UNHEARD_PROMPT: &str = "These `say`s were not heard, or not in full, because speech failed:";
const CUT_PROMPT: &str = "The user interrupted speech. Do not keep answering from before the interruption. What happened to the `say`s:";

// A spoken turn's receipt, kept with its user entry. Projection removes it: main gets the exact
// transcript and a separate notice. Older receipts also carry `quick` and `recording`, which are
// read past.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Delivery {
    pub id: String,
    pub call: String,
    // The turn's number in its call: the stamp a request containing it carries. 0 in older receipts.
    #[serde(default)]
    pub turn: u64,
    // Whether a filler program speaks for this turn.
    pub playback: bool,
}

// The user's `command` through `sh -c`, in a process group of its own. On Linux it also dies with
// this process, since after a SIGKILL here nothing else stops it: a `connect` program and a capture
// that ignores a broken pipe may never see their input or output close. The signal follows the
// thread that started the child, so children are started from the call's own loop (the main thread,
// which lives as long as the process); the parent check covers this process dying before prctl.
fn shell(command: &str) -> Command {
    let mut shell = Command::new("sh");
    shell.arg("-c").arg(command).process_group(0).kill_on_drop(true);
    #[cfg(target_os = "linux")]
    {
        let parent = std::process::id() as i32;
        // Only async-signal-safe calls, and no allocation: this runs between fork and exec.
        unsafe { shell.pre_exec(move || if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 || libc::getppid() != parent { Err(std::io::Error::from_raw_os_error(libc::ESRCH)) } else { Ok(()) }) };
    }
    shell
}

// A child in a process group of its own, whose group is killed when it's stopped or dropped (an
// async future holding it may be cancelled). The leader stays unreaped until then, so its pid keeps
// the group number from being reused before the group is signalled.
struct Process {
    child: Child,
    group: Option<u32>,
}

impl Process {
    fn spawn(command: &mut Command) -> std::io::Result<Process> {
        let child = command.spawn()?;
        Ok(Process { group: child.id(), child })
    }

    fn signal(&self, signal: i32) { if let Some(group) = self.group { unsafe { libc::killpg(group as i32, signal) }; } }

    // Give it `grace` to exit by itself, watched without reaping it, then kill its group and reap it.
    async fn stop(mut self, grace: Duration) {
        let exited = async {
            let Some(pid) = self.group else { return };
            loop {
                let exited = {
                    let mut status = unsafe { std::mem::zeroed::<libc::siginfo_t>() };
                    unsafe { libc::waitid(libc::P_PID, pid, &mut status, libc::WEXITED | libc::WNOHANG | libc::WNOWAIT) != 0 || status.si_pid() != 0 }
                };
                if exited { return; }
                tokio::time::sleep(REAP_POLL).await;
            }
        };
        let _ = tokio::time::timeout(grace, exited).await;
        self.signal(libc::SIGKILL);
        self.group = None;
        let _ = self.child.wait().await;
    }
}

impl Drop for Process { fn drop(&mut self) { self.signal(libc::SIGKILL); } }

fn log() -> std::io::Result<std::fs::File> { std::fs::OpenOptions::new().create(true).append(true).open(crate::config::agent_dir().join(LOG_FILE)) }
fn log_output() -> Stdio { log().map_or(Stdio::null(), Stdio::from) }

pub(crate) fn note(text: &str) { if let Ok(mut file) = log() { let _ = writeln!(file, "piccosta voice: {text}"); } }

fn write_record(path: &Path, record: Value) -> std::io::Result<()> {
    let written = path.with_extension(format!("{}.tmp", std::process::id()));
    std::fs::write(&written, record.to_string())?;
    std::fs::rename(written, path)
}

// Failed reads are not hangups. Records are renamed whole, so malformed JSON is not a call.
fn reading(agent_dir: &Path) -> std::io::Result<Option<(PathBuf, String)>> {
    let text = match std::fs::read_to_string(agent_dir.join(CALL_FILE)) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        read => read?,
    };
    let record: Value = serde_json::from_str(&text).unwrap_or_default();
    Ok(record["session"].as_str().zip(record["id"].as_str()).map(|(file, id)| (PathBuf::from(file), id.to_string())))
}

// The record names one session file, even when several frontends share the same agent directory.
pub(crate) fn active_call(agent_dir: &Path, file: Option<&Path>) -> Option<String> {
    let (called, id) = reading(agent_dir).ok().flatten()?;
    (Some(called.as_path()) == file).then_some(id)
}

// Whether `file` has an active `--fast` voice call whose own spawned helper process is alive.
// Call-scoped: lives only in `call.json`, requires a live `Run` from the spawned helper (never
// accepting a previous helper's global lock/socket before spawn completes), and stops automatically
// on hangup, failed startup, or helper crash without mutating session entries.
pub(crate) fn active_call_fast(agent_dir: &Path, file: Option<&Path>) -> bool {
    let Some(file) = file else { return false };
    let Ok(text) = std::fs::read_to_string(agent_dir.join(CALL_FILE)) else { return false };
    let record: Value = serde_json::from_str(&text).unwrap_or_default();
    if record["session"].as_str().map(Path::new) != Some(file)
        || record["id"].as_str().is_none()
        || record["fast"] != true
    {
        return false;
    }
    record
        .get("run")
        .and_then(|value| serde_json::from_value::<crate::runtime::Run>(value.clone()).ok())
        .is_some_and(|run| run.alive())
}

// Whether `file` has an active voice call whose helper process is still alive. Used by idle
// eviction so a killed helper leaving a stale `call.json` behind cannot pin an owner indefinitely.
pub(crate) fn live_call(agent_dir: &Path, file: Option<&Path>) -> bool {
    let Some(file) = file else { return false };
    let Ok(text) = std::fs::read_to_string(agent_dir.join(CALL_FILE)) else { return false };
    let record: Value = serde_json::from_str(&text).unwrap_or_default();
    if record["session"].as_str().map(Path::new) != Some(file) || record["id"].as_str().is_none() {
        return false;
    }
    if let Some(run) = record.get("run").and_then(|value| serde_json::from_value::<crate::runtime::Run>(value.clone()).ok()) {
        return run.alive();
    }
    if let Ok(lock_file) = open_lock(agent_dir, CALL_LOCK_FILE)
        && matches!(lock_file.try_lock(), Err(std::fs::TryLockError::WouldBlock))
    {
        return true;
    }
    crate::runtime::running(&socket(agent_dir))
}

fn over(agent_dir: &Path, id: &str) -> bool { reading(agent_dir).is_ok_and(|call| call.is_none_or(|(_, now)| now != id)) }
async fn ended(agent_dir: &Path, id: &str) { while !over(agent_dir, id) { tokio::time::sleep(CALL_POLL).await; } }

fn open_lock(agent_dir: &Path, name: &str) -> Result<std::fs::File, String> {
    std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(agent_dir.join(name)).map_err(|error| error.to_string())
}

fn lock(agent_dir: &Path) -> Result<std::fs::File, String> {
    let file = open_lock(agent_dir, LOCK_FILE)?;
    file.lock().map_err(|error| error.to_string())?;
    Ok(file)
}

fn socket(agent_dir: &Path) -> PathBuf { agent_dir.join(SOCKET_STEM) }

// Ask the call's process; Nobody when no call runs.
fn ask_call(agent_dir: &Path, request: Value, wait: Duration) -> Asked { crate::runtime::ask(&socket(agent_dir), request, wait) }

// Voice is unattended ingress, even when a person holds the button. Refuse incompatible models
// and absent owners before starting any program, rather than promising a call. Output: the
// settings for the session's directory.
fn callable(agent_dir: &Path, file: &Path) -> Result<crate::config::Settings, String> {
    let session = crate::session::Session::read(file).map_err(|error| error.to_string())?;
    let settings = crate::config::Settings::load(agent_dir, Some(Path::new(&session.header().cwd)));
    let status = crate::runtime::status(file).ok_or("voice session is not running; open it before calling or speaking")?;
    if status.is_null() { return Err("voice session did not confirm its tools".into()); }
    if status["say"] != true { return Err(NO_SAY.into()); }
    let model = status
        .pointer("/sessionModel/model")
        .and_then(Value::as_str)
        .filter(|model| !model.is_empty())
        .map(str::to_string)
        .or_else(|| session.state().0.map(|(provider, id)| format!("{provider}/{id}")))
        .or_else(|| settings.default_model())
        .ok_or("voice session has no model")?;
    let registry = crate::model::ModelRegistry::load(&agent_dir.join("models.json"))?;
    call_model(registry.resolve(&model)?)?;
    Ok(settings)
}

const NO_SAY: &str = "voice calls require the say tool; open the session with say enabled";

fn call_model(model: &crate::model::Model) -> Result<(), String> {
    if model.interactive_only { return Err("voice calls cannot use an interactiveOnly main model; choose another model".into()); }
    Ok(())
}

// Remove the record, and tell the call's process so it hangs up now rather than at its next poll.
fn remove_call(agent_dir: &Path) -> std::io::Result<()> {
    std::fs::remove_file(agent_dir.join(CALL_FILE)).or_else(|error| if error.kind() == std::io::ErrorKind::NotFound { Ok(()) } else { Err(error) })?;
    ask_call(agent_dir, json!({"do": "hangup"}), HEARD_WAIT);
    Ok(())
}

#[derive(Clone, Copy, Default)]
pub struct CallOptions {
    pub hands_free: bool,
    pub no_filler: bool,
    pub fast: bool,
}

pub fn set_call(agent_dir: &Path, file: Option<&Path>, options: CallOptions) -> std::io::Result<Option<String>> {
    let Some(file) = file else {
        let _lock = lock(agent_dir).map_err(std::io::Error::other)?;
        return remove_call(agent_dir).map(|()| None);
    };
    // Only the owner knows the tool filters and can materialize a fresh session's header.
    let expires = crate::clock::now_ms().saturating_add(crate::runtime::ASK_WAIT.as_millis() as i64);
    match crate::runtime::ask(file, json!({"do": CALL_REQUEST, "expiresAt": expires, "handsFree": options.hands_free, "noFiller": options.no_filler, "fast": options.fast}), crate::runtime::ASK_WAIT) {
        Asked::Answered(answer) if answer["ok"] == true => match answer["call"].as_str() {
            Some(call) => wait_ready(agent_dir, call).map_err(std::io::Error::other),
            None => Err(std::io::Error::other("the session's piccosta is older than this one; restart it before calling")),
        },
        Asked::Answered(answer) if answer["error"] == "no such request" => Err(std::io::Error::other("session owner does not support say calls; reopen it with the current piccosta binary")),
        Asked::Answered(answer) => Err(std::io::Error::other(answer["error"].as_str().unwrap_or("call refused"))),
        Asked::Nobody => Err(std::io::Error::other("voice session is not running; open it before calling")),
        _ => Err(std::io::Error::other("the session did not confirm the call")),
    }
}

// A call is on only once each required job has a program that answered `ready`. Wait for the
// process of call `id`, the one this /call started, to say so, or why not; one that doesn't in
// READY_WAIT is hung up. A newer /call replacing it ends the wait: its own waiter reports on it.
fn wait_ready(agent_dir: &Path, id: &str) -> Result<Option<String>, String> {
    let deadline = std::time::Instant::now() + READY_WAIT;
    loop {
        if over(agent_dir, id) { return Err("the call ended or was replaced before its voice programs were ready; see voice.log".into()); }
        let left = deadline.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            let _lock = lock(agent_dir)?;
            if !over(agent_dir, id) { remove_call(agent_dir).map_err(|error| error.to_string())?; }
            return Err(format!("the voice programs did not answer ready in {} s; hung up", READY_WAIT.as_secs()));
        }
        // The process may not have bound its socket yet, or an old call's may still answer.
        match ask_call(agent_dir, json!({"do": "ready", "call": id}), left) {
            Asked::Answered(answer) if answer["ok"] == true => return Ok(answer["warning"].as_str().map(str::to_owned)),
            Asked::Answered(answer) if answer["error"].is_string() => return Err(answer["error"].as_str().unwrap_or_default().into()),
            _ => std::thread::sleep(READY_RETRY),
        }
    }
}

// Output: the new call's id.
pub(crate) fn start_call(agent_dir: &Path, agent: &mut crate::agent::Agent, expires: std::time::Instant, options: CallOptions) -> Result<String, String> {
    call_model(agent.model())?;
    if !agent.tools().iter().any(|tool| tool.name() == crate::tools::say::NAME) { return Err(NO_SAY.into()); }
    agent.session.persist_now().map_err(|error| error.to_string())?;
    let file = agent.session.file().ok_or("no saved session to call")?;
    let _lock = lock(agent_dir)?;
    if std::time::Instant::now() >= expires { return Err("call request expired".into()); }
    launch_call(agent_dir, file, options).map_err(|error| error.to_string())
}

// Remove the record only if it still names `id`, so a failed startup never hangs up a newer call.
fn remove_call_if(agent_dir: &Path, id: &str) -> std::io::Result<()> {
    if reading(agent_dir)?.is_some_and(|(_, now)| now == id) {
        remove_call(agent_dir)?;
    }
    Ok(())
}

// The record and its call process are published while the call lock is held. A call it replaces
// is told, so its process lets go of the devices at once.
fn launch_call(agent_dir: &Path, file: &Path, options: CallOptions) -> std::io::Result<String> {
    // Resolve fallible launch resources BEFORE publishing CALL_FILE so an error never leaves a
    // stale call record behind.
    // proc::exe, not current_exe: after a release is installed over this binary the running one
    // reads as "<path> (deleted)", and every `/call` from a session started before the install
    // failed to start its call process (2026-11-20, Jack: "call does not work").
    let exe = crate::proc::exe()?;
    let stderr = log()?;
    let record = agent_dir.join(CALL_FILE);
    let id = uuid::Uuid::now_v7().to_string();
    write_record(&record, json!({"session": file, "id": id, "fast": options.fast}))?;
    ask_call(agent_dir, json!({"do": "hangup"}), HEARD_WAIT);
    let mut call = std::process::Command::new(exe);
    call.arg("voice").arg("run-call").arg(&id).env("PICCOSTA_AGENT_DIR", agent_dir).stdin(Stdio::null()).stdout(Stdio::null()).stderr(stderr);
    if options.hands_free { call.arg("--hands-free"); }
    if options.no_filler { call.arg("--no-filler"); }
    if options.fast { call.arg("--fast"); }
    match std::os::unix::process::CommandExt::process_group(&mut call, 0).spawn() {
        Ok(mut child) => {
            if let Some(run) = crate::runtime::Run::of(child.id() as i32) {
                let _ = write_record(&record, json!({"session": file, "id": id, "fast": options.fast, "run": run}));
            }
            std::thread::spawn(move || child.wait());
            Ok(id)
        }
        Err(error) => {
            let _ = remove_call_if(agent_dir, &id);
            Err(error)
        }
    }
}

// Compare and remove under one lock, so closing an old session cannot hang up a newer call.
pub fn hang_up(agent_dir: &Path, file: &Path) -> bool {
    let Ok(_lock) = lock(agent_dir) else { return false };
    active_call(agent_dir, Some(file)).is_some() && remove_call(agent_dir).is_ok()
}

fn session_named(agent_dir: &Path, wanted: Option<&str>) -> Result<PathBuf, String> {
    match wanted {
        None | Some("assistant") => crate::manager::session_file(agent_dir).ok_or_else(|| "no assistant yet: start it with `piccosta assistant`".into()),
        Some(path) if path.contains('/') || path.ends_with(".jsonl") => std::path::absolute(path).map_err(|error| error.to_string()),
        Some(wanted) => {
            crate::host::all_sessions(agent_dir, usize::MAX).into_iter().find(|summary| summary.id.starts_with(wanted) || summary.title == wanted).map(|summary| summary.path).ok_or_else(|| format!("No session matches \"{wanted}\""))
        }
    }
}

pub(crate) fn call_args<'a>(arguments: impl IntoIterator<Item = &'a str>) -> Result<(Option<&'a str>, CallOptions), String> {
    let (mut session, mut options) = (None, CallOptions::default());
    for argument in arguments {
        match argument {
            "--hands-free" if !options.hands_free => options.hands_free = true,
            "--no-filler" if !options.no_filler => options.no_filler = true,
            "--fast" if !options.fast => options.fast = true,
            name if !name.starts_with('-') && session.is_none() => session = Some(name),
            _ => return Err(CALL_USAGE.into()),
        }
    }
    Ok((session, options))
}

const CALL_USAGE: &str = "usage: piccosta call [--hands-free] [--no-filler] [--fast] [session] | hangup | voice start | voice stop";

pub async fn run(arguments: &[String]) -> Result<(), String> {
    let agent_dir = crate::config::agent_dir();
    match arguments.first().map(String::as_str) {
        Some("call") => {
            let (session, options) = call_args(arguments[1..].iter().map(String::as_str))?;
            if let Some(warning) = set_call(&agent_dir, Some(&session_named(&agent_dir, session)?), options).map_err(|error| error.to_string())? { eprintln!("{warning}"); }
            Ok(())
        }
        Some("hangup") => set_call(&agent_dir, None, CallOptions::default()).map(|_| ()).map_err(|error| error.to_string()),
        Some("run-call") => {
            let id = arguments.get(1).ok_or("voice run-call needs an id")?;
            let flags = &arguments[2..];
            let options = CallOptions {
                hands_free: flags.iter().any(|arg| arg == "--hands-free"),
                no_filler: flags.iter().any(|arg| arg == "--no-filler"),
                fast: flags.iter().any(|arg| arg == "--fast"),
            };
            run_call(&agent_dir, id, options).await
        }
        // Press and release carry when they happened, so a release that arrives first still ends
        // its press. With no call running, the button does nothing; if a call record exists but
        // its helper did not answer, surface that failure.
        Some(button @ ("start" | "stop")) => {
            let active = reading(&agent_dir).ok().flatten().is_some();
            match ask_call(&agent_dir, json!({"do": button, "at": crate::clock::now_ms()}), crate::runtime::ASK_WAIT) {
                Asked::Answered(answer) if answer["ok"] == true => Ok(()),
                Asked::Nobody if !active => Ok(()),
                _ => Err("active voice call process did not answer button event".into()),
            }
        }
        _ => Err(CALL_USAGE.into()),
    }
}

// --- What the main model is told ---

// A voice delivery's note; typed input just needs the call instructions.
pub(crate) fn notice(delivery: &Delivery) -> CustomMessage {
    let content = if delivery.playback { format!("{CALL_PROMPT}\n\n{MAIN_PROMPT}\n\n{SAY_PROMPT}") } else { format!("{CALL_PROMPT} {SAY_PROMPT}") };
    call_note(TURN_KIND, content, json!({"id": delivery.id, "call": delivery.call, "turn": delivery.turn, "playback": delivery.playback}), false)
}

// Compaction can leave the note on the branch but take it out of what the model sees.
// A notice whose turn failed before reaching the model (`request_not_sent`, e.g. a rejected ACP
// image prompt) was never delivered on the wire, so keep emitting it until a turn actually sends.
pub(crate) fn missing_notice(session: &crate::session::Session) -> Option<CustomMessage> {
    let call = active_call(&crate::config::agent_dir(), session.file())?;
    let messages = session.context().messages;
    for (index, message) in messages.iter().enumerate() {
        let AgentMessage::Custom(note) = message else { continue };
        if !matches!(note.custom_type.as_str(), CALL_KIND | TURN_KIND)
            || !note.details.as_ref().is_some_and(|details| details["call"] == call)
        {
            continue;
        }
        let next_assistant = messages[index + 1..].iter().find_map(|msg| match msg {
            AgentMessage::Assistant(reply) => Some(reply),
            _ => None,
        });
        if next_assistant.is_none_or(|reply| !reply.request_not_sent) {
            return None;
        }
    }
    Some(call_note(CALL_KIND, format!("{CALL_PROMPT} {SAY_PROMPT}"), json!({"call": call}), false))
}

fn call_note(kind: &str, content: String, details: Value, display: bool) -> CustomMessage {
    CustomMessage { custom_type: kind.into(), origin: InputOrigin::Harness { name: kind.into() }, content: TextOrBlocks::Text(content), display, details: Some(details), timestamp: crate::clock::now_ms(), steer_id: None }
}

// What main reads from a call's answer: the filler phrases that started playing and the `say`s
// that weren't heard, each since main was last told. None when there's neither.
fn heard_text(answer: &Value) -> Option<String> {
    let parts: Vec<String> = [(FILLED_PROMPT, "heard"), (UNHEARD_PROMPT, "unheard"), (CUT_PROMPT, "cut")].into_iter().filter_map(|(prompt, key)| {
        let texts: Vec<&str> = answer[key].as_array()?.iter().filter_map(Value::as_str).collect();
        (!texts.is_empty()).then(|| format!("{prompt}\n{}", texts.join("\n")))
    }).collect();
    (!parts.is_empty()).then(|| parts.join("\n\n"))
}

// Before each model request on a call: the filler phrases committed since main was last told, as a
// notice. The call's process hands each phrase out once, here or in a `say`'s result.
pub(crate) fn filled(session: &crate::session::Session) -> Option<CustomMessage> {
    let agent_dir = crate::config::agent_dir();
    let call = active_call(&agent_dir, session.file())?;
    let Asked::Answered(answer) = ask_call(&agent_dir, json!({"do": "heard", "call": call}), HEARD_WAIT) else { return None };
    heard_text(&answer).map(|text| call_note(FILLER_KIND, text, json!({"call": call}), true))
}

// Instructions for a freshly rotated ACP conversation when a voice call is active on `file`.
pub(crate) fn active_call_instructions(agent_dir: &Path, file: Option<&Path>) -> Option<String> {
    active_call(agent_dir, file)?;
    Some(format!("{CALL_PROMPT} {SAY_PROMPT}"))
}

// The newest spoken turn of `call` incorporated into this session's branch (never counting merely
// queued interruptions). Scanning `path_to_leaf()` preserves the stamp across compaction so
// later `say` calls are not rejected against the call's interruption floor.
fn stamp(session: &crate::session::Session, call: &str) -> u64 {
    session
        .path_to_leaf()
        .into_iter()
        .filter_map(|entry| match entry {
            crate::session::SessionEntry::Message { message: AgentMessage::User(user), .. } => {
                user.voice.as_ref().filter(|delivery| delivery.call == call).map(|delivery| delivery.turn)
            }
            crate::session::SessionEntry::CustomMessage { custom_type, details: Some(details), .. }
                if custom_type == TURN_KIND && details["call"].as_str() == Some(call) =>
            {
                details["turn"].as_u64()
            }
            _ => None,
        })
        .max()
        .unwrap_or(0)
}

// Record the newest spoken turn stamp in `shared` before a model request or after ACP steering,
// so MCP `say` calls running outside the turn carry the current request's stamp.
pub(crate) fn record_stamp(session: &crate::session::Session, shared: &crate::tools::ToolShared) {
    let Some(call) = active_call(&crate::config::agent_dir(), session.file()) else { return };
    let current = stamp(session, &call);
    *shared.voice_stamp.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = (call, current);
}

// The `say` tool: queue `text` on the call with its request's stamp. Output: what the tool returns,
// with the filler phrases main hasn't been told about yet.
pub(crate) async fn say(context: &crate::tools::ToolContext<'_>, text: String) -> Result<String, String> {
    let agent_dir = crate::config::agent_dir();
    let call = active_call(&agent_dir, context.session_file.as_deref()).ok_or("not on a call")?;
    let current_stamp = context.session.map_or_else(
        || {
            let guard = context.shared.voice_stamp.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.0 == call { guard.1 } else { 0 }
        },
        |session| stamp(session, &call),
    );
    let request = json!({"do": "say", "call": call, "text": text, "stamp": current_stamp});
    match tokio::task::spawn_blocking(move || ask_call(&agent_dir, request, crate::runtime::ASK_WAIT)).await.map_err(|error| error.to_string())? {
        Asked::Answered(answer) if answer["ok"] == true => Ok(heard_text(&answer).map_or_else(|| "Queued for speech.".into(), |heard| format!("Queued for speech.\n\n{heard}"))),
        Asked::Answered(answer) => Err(answer["error"].as_str().unwrap_or("the call did not take it").into()),
        _ => Err("the call's voice process did not answer".into()),
    }
}

// Tell the call what main is doing, for its filler: the tools it starts, each with its name and a
// few words, or with none, that they've ended; and how many background jobs run, since a long
// command moves to one and main waits on it. Only on a call; a call process that doesn't answer
// within HEARD_WAIT is left behind, so main never waits on a stuck one.
pub(crate) async fn working(session: &crate::session::Session, tools: &[(&str, &serde_json::Map<String, Value>)], jobs: usize) {
    let agent_dir = crate::config::agent_dir();
    let Some(call) = active_call(&agent_dir, session.file()) else { return };
    let tools: Vec<Value> = tools.iter().map(|(name, arguments)| json!({"name": name, "about": about(arguments)})).collect();
    let request = json!({"do": "working", "call": call, "stamp": stamp(session, &call), "tools": tools, "jobs": jobs});
    let _ = tokio::task::spawn_blocking(move || ask_call(&agent_dir, request, HEARD_WAIT)).await;
}

// A few words on what a tool call does: its path, else its first text argument, cut to ABOUT_WORDS.
fn about(arguments: &serde_json::Map<String, Value>) -> String {
    let text = arguments.get("path").and_then(Value::as_str).or_else(|| arguments.values().find_map(Value::as_str)).unwrap_or_default();
    text.split_whitespace().take(ABOUT_WORDS).collect::<Vec<_>>().join(" ")
}

// --- The call's process ---

// What the call's main loop hears.
enum Event {
    // A request on the socket and where its answer goes.
    Asked(Value, oneshot::Sender<Value>),
    // A program's message, and its connection closing or failing to open, with why.
    Program(usize, Value),
    Gone(usize, String),
    // A turn's microphone audio, and its end with what ended it.
    Mic(u64, Vec<u8>),
    MicEnded(u64),
    // A transcript's delivery to the session.
    Delivered(u64, Result<(), String>),
    // The conversation for the filler and hints for listen; None when it couldn't be read.
    Conversation(Option<Conversation>),
}

// The settings read so far, from `voice` in the user's own settings (config.rs keeps a project's
// out). Settings for later passes are left alone.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Voice {
    programs: serde_json::Map<String, Value>,
    listen: Job,
    filler: Option<Job>,
    speak: Job,
    hear: Option<Job>,
    #[serde(default)]
    turns: Turns,
    #[serde(default = "start_words")]
    start_words: usize,
    #[serde(default = "interrupt_words")]
    interrupt_words: usize,
    #[serde(default)]
    button_interrupts: bool,
    capture: String,
    play: String,
    #[serde(default = "play_rate")]
    rate: u64,
    #[serde(default = "max_seconds")]
    max_seconds: u64,
}

// A job's programs, first choice first; how long one may stay silent before the request moves
// down the list (required for a list of more than one); and the filler's word limit.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Job {
    #[serde(rename = "use")]
    programs: Vec<String>,
    deadline_ms: Option<u64>,
    // The filler's: how long main must be silent, with a tool running, before it speaks again.
    // No default (direction.md: unset, never).
    lull_seconds: Option<u64>,
    #[serde(default = "max_words")]
    max_words: usize,
}

impl Job {
    fn bound(&self) -> Duration { self.deadline_ms.map_or(ANSWER_WAIT, Duration::from_millis) }
}

#[derive(Clone, Copy, Default, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Turns { #[default] Button, Voice }

fn play_rate() -> u64 { PLAY_RATE }
fn max_seconds() -> u64 { MAX_HOLD_SECONDS }
fn max_words() -> usize { MAX_WORDS }
// A one-word answer is a turn, but interrupting takes more than three words (direction.md).
fn start_words() -> usize { 1 }
fn interrupt_words() -> usize { 4 }

// One voice program: a command run with the protocol on its stdin and stdout, or one that prints a
// Unix socket path to connect to. `name` and `jobs` come from its `ready`; `jobs` is None until its
// first, and a program started again keeps them, so it serves the turn that started it.
struct Program {
    label: String,
    spec: Value,
    name: String,
    jobs: Option<Vec<String>>,
    alive: bool,
    send: mpsc::UnboundedSender<Value>,
    process: Option<Process>,
}

impl Program {
    fn new(label: &str, spec: Value) -> Program { Program { label: label.into(), spec, name: label.into(), jobs: None, alive: false, send: mpsc::unbounded_channel().0, process: None } }

    // Start it, from the call's loop (see shell), and queue `hello`. Messages wait in its queue
    // while a task of its own makes the connection, so loading or connecting never holds the call
    // up; its lines come back as Event::Program, and Event::Gone says when the connection closes or
    // can't be made. A process it replaces is killed.
    fn launch(&mut self, index: usize, rate: u64, events: &mpsc::UnboundedSender<Event>) {
        let (send, outgoing) = mpsc::unbounded_channel();
        (self.send, self.alive) = (send, true);
        self.tell(json!({"type": "hello", "protocol": 1, "rate": rate, "encodings": ["pcm16"]}));
        let gone = |why: String| { let _ = events.send(Event::Gone(index, why)); };
        let (command, connect) = match (self.spec["run"].as_str(), self.spec["connect"].as_str()) {
            (Some(command), None) => (command, false),
            (None, Some(command)) => (command, true),
            _ => return gone("needs exactly one of run or connect".into()),
        };
        match Process::spawn(shell(command).stdin(if connect { Stdio::null() } else { Stdio::piped() }).stdout(Stdio::piped()).stderr(log_output())) {
            Ok(mut process) => {
                let (output, input) = (process.child.stdout.take(), process.child.stdin.take());
                self.process = Some(process);
                tokio::spawn(connection(index, connect, output, input, outgoing, events.clone()));
            }
            Err(error) => gone(error.to_string()),
        }
    }

    // Whether anything sent now can reach it: it hasn't gone, and its writer hasn't stopped.
    fn reachable(&self) -> bool { self.alive && !self.send.is_closed() }

    fn offers(&self, job: &str) -> bool { self.reachable() && self.jobs.iter().flatten().any(|offered| offered == job) }

    fn tell(&self, message: Value) -> bool { self.reachable() && self.send.send(message).is_ok() }

    // Its `ready`: what it runs and the jobs it offers. Only pcm16 is built, so one using another
    // encoding offers nothing.
    fn ready(&mut self, message: &Value) -> Result<(), String> {
        self.name = message["name"].as_str().unwrap_or(&self.label).to_string();
        let pcm = message["encoding"] == "pcm16";
        self.jobs = Some(message["jobs"].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_string).filter(|_| pcm).collect());
        if pcm { Ok(()) } else { Err(format!("answered encoding {}, and only pcm16 is built", message["encoding"])) }
    }
}

// Program `index`'s connection: its stdin and stdout for a `run` program, else the Unix socket
// whose path a `connect` program prints first. Writing and reading run on their own, so a program
// slow to read never holds the call up.
async fn connection(index: usize, connect: bool, output: Option<tokio::process::ChildStdout>, input: Option<tokio::process::ChildStdin>, mut outgoing: mpsc::UnboundedReceiver<Value>, events: mpsc::UnboundedSender<Event>) {
    type Halves = (Box<dyn AsyncRead + Send + Unpin>, Box<dyn AsyncWrite + Send + Unpin>);
    let halves: Result<Halves, String> = async {
        let output = output.ok_or("no stdout")?;
        if !connect { return Ok((Box::new(output) as Box<dyn AsyncRead + Send + Unpin>, Box::new(input.ok_or("no stdin")?) as Box<dyn AsyncWrite + Send + Unpin>)); }
        let mut output = BufReader::new(output);
        let mut path = String::new();
        output.read_line(&mut path).await.map_err(|error| error.to_string())?;
        // Whatever it prints after the path is drained, so it never writes into a closed pipe.
        tokio::spawn(async move { tokio::io::copy(&mut output, &mut tokio::io::sink()).await });
        let (read, write) = tokio::net::UnixStream::connect(path.trim()).await.map_err(|error| format!("connecting to {:?}: {error}", path.trim()))?.into_split();
        Ok((Box::new(read), Box::new(write)))
    }.await;
    let (read, mut write) = match halves {
        Ok(halves) => halves,
        Err(why) => { let _ = events.send(Event::Gone(index, why)); return; }
    };
    tokio::spawn(async move {
        while let Some(message) = outgoing.recv().await {
            if write.write_all(format!("{message}\n").as_bytes()).await.is_err() { break; }
        }
    });
    let mut lines = BufReader::new(read).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        if let Ok(message) = serde_json::from_str(&line) && events.send(Event::Program(index, message)).is_err() { return; }
    }
    let _ = events.send(Event::Gone(index, "closed its connection".into()));
}

// Where a turn is: its transcript reaches the session only after every earlier turn's has.
#[derive(PartialEq)]
enum Stage { Capturing, Listening, Heard, Delivering, Settled }

// Sample offsets are in this call's kept audio, with gaps left out.
#[derive(Clone, Copy)]
enum TurnStart { Button, Voice { from: u64, words: usize } }

struct Turn {
    // The turn's timing line, filled in as it goes: times are ms after the press.
    line: Value,
    pressed: i64,
    start: TurnStart,
    // When the turn ended (release, maxSeconds or capture ending), epoch ms. The programs serving
    // its listen and filler, and the last moment each may answer: listen's `begun` (with a
    // deadline) or transcript, the filler's phrase.
    ended: Option<i64>,
    listen: Option<usize>,
    filler: Option<usize>,
    listen_due: Option<Instant>,
    fill_due: Option<Instant>,
    // The microphone audio, kept, and how much of it went to listen.
    audio: Vec<u8>,
    sent: usize,
    stage: Stage,
    transcript: String,
    words: Value,
    // Whether the filler is asked for more, when to ask after a quiet answer, when it was last
    // asked (ms after the press; None before the first), the speech id its next phrase's sound comes
    // under when it speaks too, what it said that started playing, and how many words it queued.
    filling: bool,
    ask_at: Option<Instant>,
    asked: Option<i64>,
    ahead: Option<String>,
    said: Vec<String>,
    words_queued: usize,
    // Main has said something since this turn reached it.
    answered: bool,
}

impl Turn {
    fn mark(&mut self, key: &str) { self.line[key] = json!(crate::clock::now_ms() - self.pressed); }

    // Add `entry` to the list `key` in the timing line. Output: its place there.
    fn push(&mut self, key: &str, entry: Value) -> usize {
        if !self.line[key].is_array() { self.line[key] = json!([]); }
        let list = self.line[key].as_array_mut().expect("set to an array above");
        list.push(entry);
        list.len() - 1
    }
}

// Something queued to speak: a filler phrase (with its turn and place in that turn's line) or a say.
// `play_ms` is when its first bytes were written to `play`: from then it is committed.
struct Utterance {
    id: String,
    text: String,
    turn: u64,
    phrase: Option<usize>,
    sound: Vec<u8>,
    written: usize,
    spoken: bool,
    sound_ms: Option<i64>,
    play_ms: Option<i64>,
    // When the bytes already written reach the end of the paced playback lead.
    play_until: Option<Instant>,
}

struct Call {
    agent_dir: PathBuf,
    id: String,
    target: PathBuf,
    started: i64,
    voice: Voice,
    events: mpsc::UnboundedSender<Event>,
    // Every program, each job's list as places in it, and the program speaking: chosen when the
    // call starts and changed only when it misses, so the voice doesn't change mid-call.
    programs: Vec<Program>,
    listeners: Vec<usize>,
    fillers: Vec<usize>,
    speakers: Vec<usize>,
    hearers: Vec<usize>,
    hear: Option<usize>,
    speak: usize,
    // `play`'s input, written without waiting (tick), and its process.
    player: std::fs::File,
    player_process: Process,
    // Capture belongs to the microphone, not a turn. A turn borrows live frames until it ends.
    // When the microphone closes, the turn still gets its flushed audio up to EOF.
    mic: Microphone,
    capturing: Option<u64>,
    turn_limit: Option<Instant>,
    flushing: Option<&'static str>,
    released: Option<i64>,
    turns: BTreeMap<u64, Turn>,
    latest: u64,
    // The speech queue; when what has gone to `play` will have played; utterances so far; when the
    // speak program last sent something, or the head of the queue started waiting on it.
    queue: VecDeque<Utterance>,
    play_clock: Instant,
    // The last utterance to finish was a filler phrase, so a `say` that follows owes the pause.
    after_phrase: bool,
    spoken: u64,
    speech_heard: Instant,
    // Completed `say`s still inside the playback lead may not have been heard when a cut lands.
    play_tail: VecDeque<Utterance>,
    // A cut immediately gates older requests; a turn without words removes only its own gate.
    cut_delivered: u64,
    cut_notes: Vec<String>,
    // Committed phrases main hasn't been told about (turn, place in its line, text), and `say`s it
    // hasn't been told weren't heard.
    unreported: Vec<(u64, usize, String)>,
    unheard: Vec<String>,
    // What the filler holds since its last `fresh` and its length, and every item it was ever sent;
    // the hints listen has.
    context: Vec<Value>,
    context_chars: usize,
    seen: HashSet<String>,
    hints: Vec<String>,
    // The conversation changed since it was last read, and a read is under way.
    stale: bool,
    reading: bool,
    // What main is doing, for the filler: whether a batch of its tools or a background job is
    // running, the events since it last spoke, when it last did (its latest `say`), and the turn a
    // lull was filled for since.
    tools_running: bool,
    happened: Vec<Value>,
    said_at: Option<Instant>,
    lull: Option<u64>,
}

async fn run_call(agent_dir: &Path, id: &str, options: CallOptions) -> Result<(), String> {
    let command_lock = open_lock(agent_dir, CALL_LOCK_FILE)?;
    // The old call's process lets go of its socket and devices before this one starts.
    command_lock.lock().map_err(|e| e.to_string())?;
    let Some((target, current)) = reading(agent_dir).map_err(|error| error.to_string())? else { return Ok(()) };
    if current != id {
        return Ok(());
    }
    let log_file = agent_dir.join(LOG_FILE);
    if std::fs::metadata(&log_file).is_ok_and(|metadata| metadata.len() > LOG_LIMIT) { let _ = std::fs::rename(&log_file, agent_dir.join(format!("{LOG_FILE}.1"))); }
    // A hangup or a signal ends the call from the start, while the programs load too.
    use tokio::signal::unix::{SignalKind, signal};
    let caught = |kind| signal(kind).map_err(|error| error.to_string());
    let (mut term, mut hangup, mut interrupt) = (caught(SignalKind::terminate())?, caught(SignalKind::hangup())?, caught(SignalKind::interrupt())?);
    let stop = async { tokio::select! { () = ended(agent_dir, id) => {}, _ = term.recv() => {}, _ = hangup.recv() => {}, _ = interrupt.recv() => {} } };
    tokio::pin!(stop);
    let listener = crate::ipc::bind(&socket(agent_dir)).map_err(|error| error.to_string())?;
    let (events, mut heard) = mpsc::unbounded_channel();
    let serving = tokio::spawn(serve(listener, events.clone()));
    let mut held = Vec::new();
    let opened = tokio::select! {
        opened = Call::open(agent_dir, id, &target, options, events, &mut heard, &mut held) => opened.map(Some),
        () = &mut stop => Ok(None),
    };
    let result = match opened {
        Ok(Some(mut call)) => {
            call.run(&mut heard, held, stop).await;
            call.close().await;
            Ok(())
        }
        Ok(None) => Ok(()),
        Err(why) => {
            note(&why);
            // Whoever waits on this /call hears why. A request about another call (a newer /call's
            // waiter reaching this socket before it closes) gets no answer, so it asks again.
            for event in held.into_iter().chain(std::iter::from_fn(|| heard.try_recv().ok())) {
                if let Event::Asked(request, answer) = event && request["call"] == id { let _ = answer.send(json!({"error": why})); }
            }
            Err(why)
        }
    };
    // However it ended, its record goes if it's still this call's, so nothing thinks it's on.
    if let Ok(_lock) = lock(agent_dir) && !over(agent_dir, id) { let _ = std::fs::remove_file(agent_dir.join(CALL_FILE)); }
    serving.abort();
    crate::ipc::remove(&socket(agent_dir));
    result
}

// Take requests on the call's socket: one line each, answered by the main loop.
async fn serve(listener: crate::ipc::Listener, events: mpsc::UnboundedSender<Event>) {
    while let Ok(stream) = crate::ipc::accept(&listener).await {
        let events = events.clone();
        tokio::spawn(async move {
            let (read, mut write) = stream.into_split();
            let mut line = String::new();
            if BufReader::new(read).read_line(&mut line).await.is_err() { return; }
            let (answer, answered) = oneshot::channel();
            if events.send(Event::Asked(serde_json::from_str(&line).unwrap_or_default(), answer)).is_err() { return; }
            if let Ok(reply) = answered.await { let _ = write.write_all(format!("{reply}\n").as_bytes()).await; }
        });
    }
}

// The time `play` takes for `bytes` of its audio.
fn play_time(bytes: usize, rate: u64) -> Duration { Duration::from_micros((bytes / SAMPLE_BYTES) as u64 * 1_000_000 / rate) }
fn sample_ms(samples: u64) -> u64 { samples * 1_000 / MIC_RATE }

fn base64(pcm: &[u8]) -> String { base64::engine::general_purpose::STANDARD.encode(pcm) }

impl Call {
    // Start every program the jobs' lists name, each once though one may serve several jobs, and
    // wait for each to answer `ready` or go. Requests that come meanwhile wait in `held`. Each job
    // needs one that offers it; without a filler the call goes on, silent until main's first `say`.
    // Then start `play`; the filler's context and listen's hints go out once the loop reads the
    // conversation.
    async fn open(agent_dir: &Path, id: &str, target: &Path, options: CallOptions, events: mpsc::UnboundedSender<Event>, heard: &mut mpsc::UnboundedReceiver<Event>, held: &mut Vec<Event>) -> Result<Call, String> {
        let settings = callable(agent_dir, target)?;
        let mut voice: Voice = serde_json::from_value(settings.get("voice").cloned().ok_or("set voice in settings")?).map_err(|error| format!("voice settings: {error}"))?;
        if options.hands_free { voice.turns = Turns::Voice; }
        if options.no_filler { voice.filler = None; }
        if voice.rate == 0 { return Err("voice.rate must be above 0".into()); }
        if voice.start_words == 0 { return Err("voice.startWords must be above 0".into()); }
        let mut programs: Vec<Program> = Vec::new();
        let mut lists = Vec::new();
        for (name, job) in [("listen", Some(&voice.listen)), ("filler", voice.filler.as_ref()), ("speak", Some(&voice.speak)), ("hear", voice.hear.as_ref())] {
            let labels = job.map_or(&[][..], |job| &job.programs);
            if labels.is_empty() && matches!(name, "listen" | "speak") { return Err(format!("voice.{name}.use is empty")); }
            // No default deadline until the working call has measured each stage (direction.md).
            if job.is_some_and(|job| job.deadline_ms == Some(0) || (name != "hear" && labels.len() > 1 && job.deadline_ms.is_none())) {
                return Err(format!("voice.{name}.deadlineMs: set it to a positive number of milliseconds; a use list of more than one program needs it"));
            }
            let mut list = Vec::new();
            for label in labels {
                let index = programs.iter().position(|program| &program.label == label).unwrap_or(programs.len());
                if index == programs.len() { programs.push(Program::new(label, voice.programs.get(label).cloned().ok_or(format!("voice.programs has no program named \"{label}\""))?)); }
                list.push(index);
            }
            lists.push(list);
        }
        for (index, program) in programs.iter_mut().enumerate() { program.launch(index, voice.rate, &events); }
        let mut failed = BTreeMap::new();
        // A silent optional program must not make a working call fail. Leave the caller one poll
        // interval to get the result before its own startup bound expires.
        let ready_by = Instant::now() + READY_WAIT - CALL_POLL;
        while programs.iter().any(|program| program.alive && program.jobs.is_none()) {
            let Ok(event) = tokio::time::timeout_at(ready_by, heard.recv()).await else { break };
            match event.ok_or("the call's event queue closed")? {
                Event::Program(index, message) if message["type"] == "ready" && programs[index].jobs.is_none() => {
                    if let Err(why) = programs[index].ready(&message) { failed.insert(index, why); }
                }
                Event::Gone(index, why) => {
                    if programs[index].jobs.is_none() { failed.insert(index, why); }
                    programs[index].alive = false;
                }
                Event::Program(..) => {}
                other => held.push(other),
            }
        }
        let [listeners, fillers, speakers, hearers] = <[Vec<usize>; 4]>::try_from(lists).expect("one list per job");
        let serving = |list: &[usize], job: &str| list.iter().copied().find(|&index| programs[index].offers(job)).ok_or_else(|| {
            let each: Vec<String> = list.iter().map(|&index| format!("\"{}\" {}", programs[index].label, failed.get(&index).map_or_else(|| if programs[index].jobs.is_none() { "did not answer ready" } else { "does not offer it" }, String::as_str))).collect();
            format!("no {job} program: {}", each.join("; "))
        });
        serving(&listeners, "listen")?;
        let speak = serving(&speakers, "speak")?;
        let hear = serving(&hearers, "hear").ok();
        // Said only when hear was wanted: a list for it, or a hands-free call.
        if hear.is_none() && (!hearers.is_empty() || voice.turns == Turns::Voice) { note(HEAR_FALLBACK); }
        if !fillers.is_empty() && let Err(why) = serving(&fillers, "filler") { note(&format!("{why}; the call has no filler")); }
        let mut player_process = Process::spawn(shell(&voice.play).env("PICCOSTA_VOICE_RATE", voice.rate.to_string()).stdin(Stdio::piped()).stdout(Stdio::null()).stderr(log_output())).map_err(|error| format!("voice.play: {error}"))?;
        // The call's loop writes `play` itself, so a phrase is committed the moment its first bytes
        // are written. It never waits: pacing keeps at most PLAY_LEAD in a pipe that holds far more,
        // so a write that would block means the player has stalled, and tick tries again later.
        let player = std::fs::File::from(player_process.child.stdin.take().ok_or("voice.play has no stdin")?.into_owned_fd().map_err(|error| error.to_string())?);
        unsafe { libc::fcntl(player.as_raw_fd(), libc::F_SETFL, libc::fcntl(player.as_raw_fd(), libc::F_GETFL) | libc::O_NONBLOCK) };
        Ok(Call {
            agent_dir: agent_dir.into(), id: id.into(), target: target.into(), started: crate::clock::now_ms(), voice, events, programs, listeners, fillers, speakers, hearers, hear, speak, player, player_process,
            mic: Microphone::default(), capturing: None, turn_limit: None, flushing: None, released: None, turns: BTreeMap::new(), latest: 0, queue: VecDeque::new(), after_phrase: false, play_clock: Instant::now(), spoken: 0, speech_heard: Instant::now(),
            play_tail: VecDeque::new(), cut_delivered: 0, cut_notes: Vec::new(),
            unreported: Vec::new(), unheard: Vec::new(), context: Vec::new(), context_chars: 0, seen: HashSet::new(), hints: Vec::new(), stale: true, reading: false,
            tools_running: false, happened: Vec::new(), said_at: None, lull: None,
        })
    }

    async fn run(&mut self, heard: &mut mpsc::UnboundedReceiver<Event>, held: Vec<Event>, mut stop: impl Future<Output = ()> + Unpin) {
        for event in held {
            if !self.handle(event) { return; }
        }
        loop {
            self.tick();
            let wake = self.wake();
            tokio::select! {
                event = heard.recv() => if !event.is_some_and(|event| self.handle(event)) { return },
                () = tokio::time::sleep_until(wake.unwrap_or_else(Instant::now)), if wake.is_some() => {}
                () = &mut stop => return,
            }
        }
    }

    // One event. Output: false when the call is over.
    fn handle(&mut self, event: Event) -> bool {
        match event {
            Event::Asked(request, answer) => {
                let ours = request["call"] == self.id.as_str();
                let reply = match request["do"].as_str().unwrap_or_default() {
                    "start" => { self.start_turn(TurnStart::Button, request["at"].as_i64().unwrap_or_else(crate::clock::now_ms), self.voice.button_interrupts); json!({"ok": true}) }
                    "stop" => { self.release(request["at"].as_i64().unwrap_or_else(crate::clock::now_ms)); json!({"ok": true}) }
                    "ready" if ours => json!({"ok": true, "warning": (self.hear.is_none() && (!self.hearers.is_empty() || self.voice.turns == Turns::Voice)).then_some(HEAR_FALLBACK)}),
                    "say" if ours => self.say(request["text"].as_str().unwrap_or_default(), request["stamp"].as_u64().unwrap_or(0)),
                    "heard" if ours => self.report("notice"),
                    "working" if ours => { self.working(request["stamp"].as_u64().unwrap_or(0), request["tools"].as_array().map_or(&[][..], Vec::as_slice), request["jobs"].as_u64().unwrap_or(0)); json!({"ok": true}) }
                    "hangup" => {
                        let _ = answer.send(json!({"ok": true}));
                        return !over(&self.agent_dir, &self.id);
                    }
                    _ => json!({"ok": false}),
                };
                let _ = answer.send(reply);
            }
            Event::Program(index, message) => self.answer(index, message),
            // A program gone is a miss for everything it owed, each moving down its list: the turns
            // it was listening to or filling, and speech whose sound isn't all here. Listen and
            // filler programs start again at the next turn; speech stays where it moved.
            Event::Gone(index, why) => {
                let program = &mut self.programs[index];
                if program.alive { note(&format!("voice program \"{}\": {why}", program.label)); }
                program.alive = false;
                let owed: Vec<(u64, bool, bool)> = self.turns.iter().map(|(number, turn)| (*number, turn.listen == Some(index), turn.filler == Some(index) && (turn.filling || turn.stage != Stage::Settled))).collect();
                for (number, listening, filling) in owed {
                    if listening { self.listen_missed(number, why.clone()); }
                    if filling { self.filler_missed(number, &why); }
                }
                if index == self.speak { self.speech_missed(None, &why); }
                if self.hear == Some(index) {
                    let next = self.next("hear", Some(index));
                    self.attach_hear(next);
                    if let Some(number) = self.capturing { self.moved(number, "hear", index, self.hear, &why); }
                    if self.capturing.is_some_and(|number| matches!(self.turns[&number].start, TurnStart::Voice { .. })) {
                        self.close_turn("hear", crate::clock::now_ms());
                    }
                    if self.hear.is_none() {
                        self.screen_note(HEAR_FALLBACK.into());
                    }
                }
            }
            Event::Mic(serial, pcm) if self.mic.current(serial) => self.mic_frame(pcm),
            Event::MicEnded(serial) if self.mic.current(serial) => {
                self.mic.finished();
                let why = self.flushing.take().unwrap_or("capture");
                self.finish_turn(why);
            }
            Event::Mic(..) | Event::MicEnded(..) => {}
            Event::Delivered(turn, result) => {
                match result {
                    Ok(()) => self.filling(turn),
                    Err(why) => self.fail(turn, why),
                }
                self.deliver_next();
            }
            Event::Conversation(read) => {
                self.reading = false;
                if let Some(read) = read { self.converse(read); }
            }
        }
        true
    }

    // A message from program `index`. Each kind is taken only from the program serving its job for
    // that turn (or the call's speech), so a program that missed and was cancelled is ignored.
    fn answer(&mut self, index: usize, message: Value) {
        if self.hear == Some(index) && matches!(message["type"].as_str(), Some("heard" | "stopped")) {
            self.hear_answer(&message);
            return;
        }
        let turn = message["turn"].as_u64().unwrap_or(0);
        let entry = self.turns.get_mut(&turn);
        match message["type"].as_str().unwrap_or_default() {
            // A program started again mid-call answers ready too.
            "ready" => {
                if let Err(why) = self.programs[index].ready(&message) { note(&format!("voice program \"{}\" {why}", self.programs[index].label)); }
                if self.hear.is_none() && self.hearers.contains(&index) && self.programs[index].offers("hear") {
                    let next = self.next("hear", None);
                    self.attach_hear(next);
                }
            }
            "begun" => if let Some(entry) = entry.filter(|entry| entry.listen == Some(index) && entry.stage == Stage::Capturing) { entry.listen_due = None },
            "transcript" => {
                let Some(entry) = entry.filter(|entry| entry.listen == Some(index) && entry.stage == Stage::Listening) else { return };
                entry.mark("transcriptMs");
                entry.listen_due = None;
                entry.transcript = message["text"].as_str().unwrap_or_default().to_string();
                entry.line["transcript"] = json!(entry.transcript);
                entry.words = message["words"].clone();
                // Nothing said ends the turn, and a filler asked ahead gives no phrase for it.
                // Also drop any speculative ahead phrase queued before the final empty transcript.
                if entry.transcript.trim().is_empty() {
                    let cancel_filler = entry.filler.filter(|_| entry.filling || entry.ahead.is_some());
                    let cancel_id = entry.ahead.take();
                    (entry.stage, entry.filling, entry.fill_due) = (Stage::Settled, false, None);
                    if let Some(filler) = cancel_filler {
                        if let Some(id) = cancel_id { self.programs[filler].tell(json!({"type": "cancel", "id": id})); }
                        self.programs[filler].tell(json!({"type": "cancel", "turn": turn, "fillerOnly": true}));
                    }
                    let (speak, turns) = (&self.programs[self.speak], &mut self.turns);
                    self.queue.retain(|utterance| {
                        let Some(place) = utterance.phrase.filter(|_| utterance.turn == turn && utterance.play_ms.is_none()) else { return true };
                        speak.tell(json!({"type": "cancel", "id": utterance.id}));
                        if let Some(entry) = turns.get_mut(&turn) { entry.line["phrases"][place]["dropped"] = json!(true); }
                        false
                    });
                } else {
                    entry.stage = Stage::Heard;
                }
                self.deliver_next();
            }
            "phrase" => {
                let max_words = self.voice.filler.as_ref().map_or(MAX_WORDS, |job| job.max_words);
                let Some(entry) = entry.filter(|entry| entry.filling && entry.filler == Some(index)) else { return };
                let text = message["text"].as_str().unwrap_or_default().trim().to_string();
                (entry.filling, entry.fill_due) = (message["last"] != true, None);
                // A phrase's sound asked ahead comes from this program only while it is the one speaking.
                let ahead = entry.ahead.take().filter(|_| index == self.speak);
                if text.is_empty() {
                    let quiet = Duration::from_millis(message["askAfterMs"].as_u64().unwrap_or(0));
                    entry.ask_at = entry.filling.then(|| Instant::now() + quiet);
                    if let Some(id) = ahead { self.programs[index].tell(json!({"type": "cancel", "id": id})); }
                    return;
                }
                entry.words_queued += text.split_whitespace().count();
                entry.filling &= entry.words_queued < max_words;
                let (asked, queued) = (entry.asked, crate::clock::now_ms() - entry.pressed);
                let place = entry.push("phrases", json!({"text": text, "askedMs": asked, "queuedMs": queued, "askedAhead": ahead.is_some()}));
                self.speak(text, turn, Some(place), ahead);
            }
            // The hang guard watches the head of the queue, what speech is waiting on: sound for a
            // later utterance doesn't keep a stalled head alive.
            "sound" if index == self.speak => {
                let Some(at) = self.queue.iter().position(|utterance| message["id"] == utterance.id.as_str()) else { return };
                if at == 0 { self.speech_heard = Instant::now(); }
                let utterance = &mut self.queue[at];
                let Ok(pcm) = base64::engine::general_purpose::STANDARD.decode(message["pcm"].as_str().unwrap_or_default()) else { return note("speak sent sound that isn't base64") };
                utterance.sound_ms.get_or_insert_with(crate::clock::now_ms);
                utterance.sound.extend(pcm);
            }
            "spoken" if index == self.speak => {
                let Some(at) = self.queue.iter().position(|utterance| message["id"] == utterance.id.as_str()) else { return };
                if at == 0 { self.speech_heard = Instant::now(); }
                self.queue[at].spoken = true;
            }
            // A miss, said at once, and the request moves down its list. One program can serve
            // several jobs, so the turn's stage says which of them missed: listen before its
            // transcript, else the filler. One naming nothing waiting is only logged.
            "error" => {
                let why = format!("{} ({}): {}", self.programs[index].label, self.programs[index].name, message["message"].as_str().unwrap_or("error"));
                let utterance = message["id"].as_str().and_then(|id| self.queue.iter().position(|utterance| utterance.id == id));
                match (utterance, entry) {
                    (Some(at), _) if index == self.speak => self.speech_missed(Some(at), &why),
                    (None, Some(entry)) if entry.listen == Some(index) && matches!(entry.stage, Stage::Capturing | Stage::Listening) => self.listen_missed(turn, why),
                    (None, Some(entry)) if entry.filler == Some(index) && entry.filling => self.filler_missed(turn, &why),
                    _ => note(&format!("an error for nothing waiting: {why}")),
                }
            }
            _ => {}
        }
    }

    fn speaking(&self) -> bool { self.play_clock > Instant::now() }

    // Keep one capture open for hands-free, or while there is sound to interrupt. A button turn
    // still works without hear; a voice turn keeps the mic after cutting the speaker.
    fn ambient_mic(&self) -> bool {
        self.hear.is_some() && (self.voice.turns == Turns::Voice || (self.voice.interrupt_words > 0 && self.speaking()))
    }

    fn sync_mic(&mut self, press: bool) {
        let wanted = self.capturing.is_some() || self.ambient_mic();
        if let Err(why) = self.mic.update(wanted, press, &self.voice.capture, &self.events) {
            if let Some(number) = self.capturing.take() { self.fail(number, why); } else { self.screen_note(why); }
        }
    }

    // Switch `hear` to `next` and suppress its recognition immediately if a button turn is open.
    fn attach_hear(&mut self, next: Option<usize>) {
        self.hear = next;
        self.mic.hear_base = self.mic.samples;
        self.mic.opened = true;
        if let (Some(hear), Some(number)) = (self.hear, self.capturing)
            && self.turns.get(&number).is_some_and(|turn| turn.stage == Stage::Capturing && matches!(turn.start, TurnStart::Button))
        {
            self.programs[hear].tell(json!({"type": "begin", "turn": number, "hearOnly": true}));
        }
    }

    // Every open-mic frame reaches hear. Listen gets only frames belonging to an active turn.
    fn mic_frame(&mut self, pcm: Vec<u8>) {
        let pcm = self.mic.frame(pcm, self.voice.max_seconds);
        if pcm.is_empty() { return; }
        if let Some(index) = self.hear {
            let mut frame = json!({"type": "mic", "pcm": base64(&pcm)});
            if std::mem::take(&mut self.mic.opened) { frame["opened"] = json!(true); }
            self.programs[index].tell(frame);
        }
        if let Some(number) = self.capturing { self.listen_audio(number, pcm); }
    }

    fn listen_audio(&mut self, number: u64, pcm: Vec<u8>) {
        let Some(turn) = self.turns.get_mut(&number).filter(|turn| turn.stage == Stage::Capturing) else { return };
        if pcm.is_empty() { return; }
        if turn.audio.is_empty() { turn.mark("firstAudioMs"); }
        turn.audio.extend(pcm);
        if let Some(index) = turn.listen {
            for pcm in turn.audio[turn.sent..].chunks(CAPTURE_READ) {
                self.programs[index].tell(json!({"type": "audio", "turn": number, "pcm": base64(pcm)}));
            }
            turn.sent = turn.audio.len();
        }
    }

    // Hear owns the endpoint. Offsets also keep an old recognition (e.g. from a held button or a
    // closed microphone) from starting a second turn. A button release never ends a voice turn.
    fn hear_answer(&mut self, message: &Value) {
        if !self.mic.is_open() { return; }
        let sample = |key: &str| message[key].as_u64().and_then(|offset| self.mic.hear_base.checked_add(offset)).filter(|&at| at <= self.mic.samples);
        if message["type"] == "stopped" {
            let Some(at) = sample("at").filter(|&at| at >= self.mic.floor) else { return };
            self.mic.floor = at;
            if let Some(turn) = self.capturing.and_then(|number| self.turns.get_mut(&number))
                && let TurnStart::Voice { from, .. } = turn.start && at >= from {
                turn.line["endpointWaitMs"] = json!(sample_ms(self.mic.samples - at));
                self.close_turn("voice", crate::clock::now_ms());
            }
            return;
        }
        let (Some(from), Some(to)) = (sample("from").filter(|&from| from >= self.mic.floor), sample("to")) else { return };
        if to <= from || self.capturing.is_some() { return; }
        let cut = self.speaking();
        let words = if cut { self.voice.interrupt_words } else if self.voice.turns == Turns::Voice { self.voice.start_words } else { 0 };
        let heard = message["text"].as_str().map_or(0, |text| text.split_whitespace().count());
        if words > 0 && heard >= words {
            self.start_turn(TurnStart::Voice { from, words: heard }, crate::clock::now_ms(), cut);
        }
    }

    // A new turn ends a missed release and starts listen at once. Only voice turns replay the
    // kept lead: a press must not include words said before it.
    fn start_turn(&mut self, start: TurnStart, at: i64, cut: bool) {
        if self.flushing.take().is_some() { self.mic.abort(); }
        self.finish_turn("replaced");
        let filling: Vec<u64> = self.turns.iter().filter(|(_, turn)| turn.filling).map(|(number, _)| *number).collect();
        for number in filling { self.stop_filling(number); }
        // Each turn starts again from the top of listen's and filler's lists: a program there that
        // died starts again, warm, and serves from now if it offered the job before.
        let mut dead: Vec<usize> = self.listeners.iter().chain(&self.fillers).copied().filter(|&index| !self.programs[index].alive).collect();
        dead.sort_unstable();
        dead.dedup();
        for index in dead { self.relaunch(index); }
        self.latest += 1;
        let number = self.latest;
        let (listen, filler) = (self.next("listen", None), self.next("filler", None));
        let names = |index: Option<usize>| index.map(|index| self.programs[index].name.clone());
        let button = matches!(start, TurnStart::Button);
        let mut line = json!({"turn": number, "start": if button { "button" } else { "voice" }, "pressedAt": at, "programs": {"listen": names(listen), "filler": names(filler), "speak": names(Some(self.speak)), "hear": names(self.hear)}});
        if cut {
            line["cut"] = json!({"atMs": crate::clock::now_ms() - at, "utterances": self.cut_speech()});
            if let TurnStart::Voice { words, .. } = start { line["cut"]["heardWords"] = json!(words); }
        }
        let listen_due = self.voice.listen.deadline_ms.map(|deadline| Instant::now() + Duration::from_millis(deadline));
        self.turns.insert(number, Turn { line, pressed: at, start, ended: None, listen, filler, listen_due, fill_due: None, audio: Vec::new(), sent: 0, stage: Stage::Capturing, transcript: String::new(), words: Value::Null, filling: false, ask_at: None, asked: None, ahead: None, said: Vec::new(), words_queued: 0, answered: false });
        let Some(listen) = listen else { return self.fail(number, "no listen program is up".into()) };
        self.capturing = Some(number);
        self.turn_limit = Some(Instant::now() + Duration::from_secs(self.voice.max_seconds));
        self.sync_mic(button);
        if self.capturing != Some(number) { return; }
        self.turns.get_mut(&number).expect("inserted above").line["captureSpawnMs"] = json!(self.mic.spawned_at - at);
        if self.hear == Some(listen) {
            self.programs[listen].tell(json!({"type": "begin", "turn": number}));
            if let Some(filler) = filler && filler != listen {
                self.programs[filler].tell(json!({"type": "begin", "turn": number, "fillerOnly": true}));
            }
        } else {
            self.programs[listen].tell(json!({"type": "begin", "turn": number, "listenOnly": true}));
            if let Some(filler) = filler {
                self.programs[filler].tell(json!({"type": "begin", "turn": number, "fillerOnly": true}));
            }
            if let Some(hear) = self.hear {
                self.programs[hear].tell(json!({"type": "begin", "turn": number, "hearOnly": true}));
            }
        }
        match start {
            TurnStart::Voice { from, .. } => self.listen_audio(number, self.mic.before_word(from)),
            TurnStart::Button => if let Some(released) = self.released.filter(|released| *released >= at) { self.release(released); },
        }
    }

    // Remember releases that arrive ahead of their press, without letting them end a voice turn.
    fn release(&mut self, at: i64) {
        self.released = Some(self.released.map_or(at, |previous| previous.max(at)));
        if let Some(turn) = self.capturing.and_then(|number| self.turns.get_mut(&number))
            && matches!(turn.start, TurnStart::Button) && turn.pressed <= at && turn.ended.is_none() {
            turn.line["releaseMs"] = json!(at - turn.pressed);
            self.close_turn("button", at);
        }
    }

    fn close_turn(&mut self, why: &'static str, at: i64) {
        let Some(turn) = self.capturing.and_then(|number| self.turns.get_mut(&number)) else { return };
        turn.ended.get_or_insert(at);
        self.turn_limit = None;
        if !self.ambient_mic() && self.mic.stop() { self.flushing = Some(why); } else { self.finish_turn(why); }
    }

    fn finish_turn(&mut self, why: &str) {
        let Some(number) = self.capturing.take() else { return };
        self.turn_limit = None;
        let turn = self.turns.get_mut(&number).expect("capturing turn exists");
        // Ignore a delayed recognition of button audio, but retain hear's endpoint for voice.
        if matches!(turn.start, TurnStart::Button) || why != "voice" { self.mic.floor = self.mic.samples; }
        turn.mark("captureEndMs");
        turn.ended.get_or_insert_with(crate::clock::now_ms);
        turn.line["end"] = json!(why);
        turn.line["audioMs"] = json!(sample_ms(turn.audio.len() as u64 / SAMPLE_BYTES as u64));
        if turn.stage == Stage::Capturing {
            turn.stage = Stage::Listening;
            self.end(number);
        }
    }

    // A turn that can't go on: say so on screen and in the log, and let later turns through.
    fn fail(&mut self, number: u64, why: String) {
        note(&format!("turn {number} failed: {why}"));
        if let Some(turn) = self.turns.get_mut(&number) {
            turn.line["error"] = json!(why);
            (turn.stage, turn.filling) = (Stage::Settled, false);
        }
        if self.capturing == Some(number) { self.close_turn("failed", crate::clock::now_ms()); }
        if let Some(hear) = self.hear {
            self.programs[hear].tell(json!({"type": "cancel", "turn": number}));
        }
        self.screen_note(format!("Voice: turn {number} failed: {why}"));
        self.deliver_next();
    }

    fn screen_note(&self, text: String) {
        let target = self.target.clone();
        tokio::task::spawn_blocking(move || crate::runtime::ask(&target, json!({"do": "voice-note", "text": text}), crate::runtime::ASK_WAIT));
    }

    // Send the oldest unsettled turn's transcript to the session if it has one: transcripts reach
    // it in the order their turns started.
    fn deliver_next(&mut self) {
        let Some((&number, turn)) = self.turns.iter_mut().find(|(_, turn)| turn.stage != Stage::Settled) else { return };
        if turn.stage != Stage::Heard { return; }
        turn.stage = Stage::Delivering;
        let mut message = UserMessage::new(&turn.transcript, Vec::new(), InputOrigin::frontend("voice"));
        message.voice = Some(Box::new(Delivery { id: uuid::Uuid::now_v7().to_string(), call: self.id.clone(), turn: number, playback: turn.filler.is_some() }));
        let (target, events) = (self.target.clone(), self.events.clone());
        tokio::task::spawn_blocking(move || {
            let result = match crate::runtime::send_voice(&target, &message) {
                Ok(crate::runtime::Sent::Delivered) => Ok(()),
                Ok(_) => Err("the session did not confirm the transcript; it may be queued".into()),
                Err(why) => Err(why),
            };
            let _ = events.send(Event::Delivered(number, result));
        });
    }

    // A transcript in the session: the filler starts on it, unless main has already spoken to it or
    // it was asked ahead.
    fn filling(&mut self, number: u64) {
        let Some(turn) = self.turns.get_mut(&number) else { return };
        turn.mark("deliveredMs");
        if !turn.line["cut"].is_null() { self.cut_delivered = self.cut_delivered.max(number); }
        turn.stage = Stage::Settled;
        self.stale = true;
        if turn.asked.is_none() && number >= self.cut_floor() {
            let turn = self.turns.get_mut(&number).expect("just delivered");
            turn.filling = turn.filler.is_some() && !turn.answered;
            self.fill(number);
        }
    }

    // Stop asking the filler for turn `number`, and tell it so.
    fn stop_filling(&mut self, number: u64) {
        let Some(turn) = self.turns.get_mut(&number).filter(|turn| turn.filling) else { return };
        (turn.filling, turn.ask_at, turn.fill_due) = (false, None, None);
        if let Some(filler) = turn.filler {
            let program = &self.programs[filler];
            if let Some(id) = turn.ahead.take() { program.tell(json!({"type": "cancel", "id": id})); }
            // A nested fill shares the listener's turn id. Leave that transcript alone.
            if turn.stage != Stage::Listening || turn.listen != Some(filler) { program.tell(json!({"type": "cancel", "turn": number, "fillerOnly": true})); }
        }
    }

    // The next program after `after` in `job`'s list (from the top for None) that is up and offers it.
    fn next(&self, job: &str, after: Option<usize>) -> Option<usize> {
        let list = match job { "listen" => &self.listeners, "filler" => &self.fillers, "hear" => &self.hearers, _ => &self.speakers };
        let start = after.and_then(|after| list.iter().position(|&index| index == after)).map_or(0, |at| at + 1);
        list[start..].iter().copied().find(|&index| self.programs[index].offers(job))
    }

    // Start program `index` again, warm from what its jobs have been told: `hello`, the filler's
    // context as `fresh`, listen's hints.
    fn relaunch(&mut self, index: usize) {
        note(&format!("starting voice program \"{}\" again", self.programs[index].label));
        self.programs[index].launch(index, self.voice.rate, &self.events);
        if self.fillers.contains(&index) && !self.context.is_empty() { self.programs[index].tell(json!({"type": "context", "items": self.context, "fresh": true})); }
        if self.listeners.contains(&index) && !self.hints.is_empty() { self.programs[index].tell(json!({"type": "hints", "terms": self.hints})); }
    }

    // Note in the log and the turn's line that `job` moved from program `from` to `to` (None: past
    // the last), and why.
    fn moved(&mut self, number: u64, job: &str, from: usize, to: Option<usize>, why: &str) {
        let (from, to) = (self.programs[from].name.clone(), to.map(|to| self.programs[to].name.clone()));
        note(&format!("turn {number}: {job} moved from {from} to {}: {why}", to.as_deref().unwrap_or("nothing")));
        if let Some(turn) = self.turns.get_mut(&number) { turn.push("moves", json!({"job": job, "from": from, "to": to, "why": why})); }
    }

    // The turn's listen program missed: it's cancelled for the turn, and the next one in the list
    // gets the turn from `begin`, warm from the same hints, with the kept audio and `end` if the
    // turn has ended. The filler moves too if it was the same program. Past the last, the turn fails.
    fn listen_missed(&mut self, number: u64, why: String) {
        let Some(missed) = self.turns.get(&number).filter(|turn| matches!(turn.stage, Stage::Capturing | Stage::Listening)).and_then(|turn| turn.listen) else { return };
        self.programs[missed].tell(json!({"type": "cancel", "turn": number, "listenOnly": true}));
        let next = self.next("listen", Some(missed));
        self.moved(number, "listen", missed, next, &why);
        let Some(next) = next else { return self.fail(number, why) };
        let begun = self.voice.listen.deadline_ms.map(|deadline| Instant::now() + Duration::from_millis(deadline));
        let Some(turn) = self.turns.get_mut(&number) else { return };
        (turn.listen, turn.listen_due) = (Some(next), begun);
        turn.sent = turn.audio.len() - turn.audio.len() % SAMPLE_BYTES;
        self.programs[next].tell(json!({"type": "begin", "turn": number, "listenOnly": true}));
        self.programs[next].tell(json!({"type": "audio", "turn": number, "pcm": base64(&turn.audio[..turn.sent])}));
        let (filler, listening) = (turn.filler, turn.stage == Stage::Listening);
        if filler == Some(missed) { self.filler_missed(number, &why); }
        if listening { self.end(number); }
    }

    // Tell the turn's listen program its audio is over, and wait for the transcript. When the
    // turn's filler is the same program its first `fill` rides along, and with it the phrase's
    // `speak` when that program is speaking too (direction.md, "Asking ahead").
    fn end(&mut self, number: u64) {
        let cut_floor = self.cut_floor();
        let (listen_bound, fill_bound) = (self.voice.listen.bound(), self.voice.filler.as_ref().map_or(ANSWER_WAIT, Job::bound));
        let Some(turn) = self.turns.get_mut(&number) else { return };
        let Some(listen) = turn.listen else { return };
        turn.listen_due = Some(Instant::now() + listen_bound);
        let mut end = json!({"type": "end", "turn": number});
        if turn.filler == Some(listen) && number >= cut_floor {
            turn.ahead = (listen == self.speak).then(|| { self.spoken += 1; format!("phrase-{}", self.spoken) });
            end["fill"] = turn.ahead.as_ref().map_or(json!({}), |id| json!({"speak": id}));
            (turn.filling, turn.asked, turn.fill_due) = (true, Some(crate::clock::now_ms() - turn.pressed), Some(Instant::now() + fill_bound));
        }
        if !self.programs[listen].tell(end) {
            self.listen_missed(number, "the listen program is gone".into());
        } else if let Some(hear) = self.hear && hear != listen {
            // When hear runs in a separate program from listen, give it a matching hear-only `end`
            // so its turn suppression always releases cleanly even if no filler cancel follows.
            self.programs[hear].tell(json!({"type": "end", "turn": number, "hearOnly": true}));
        }
    }

    // The turn's filler missed: it's cancelled for the turn, and the next filler program takes it
    // from `begin`, warm from the same context, with the same `fill` if the transcript is in (else
    // the delivery asks it). Past the last the turn stays quiet until `say`; the transcript has
    // already gone, or goes, to main.
    fn filler_missed(&mut self, number: u64, why: &str) {
        let Some((missed, cancel_turn, cancel_id)) = self.turns.get_mut(&number).and_then(|turn| {
            let missed = turn.filler?;
            // A nested fill shares the listener's turn id; don't cancel a listen still in flight.
            let cancel_turn = turn.listen != Some(missed) || !matches!(turn.stage, Stage::Capturing | Stage::Listening);
            Some((missed, cancel_turn, turn.ahead.take()))
        }) else { return };
        if let Some(id) = cancel_id { self.programs[missed].tell(json!({"type": "cancel", "id": id})); }
        if cancel_turn { self.programs[missed].tell(json!({"type": "cancel", "turn": number, "fillerOnly": true})); }
        let next = self.next("filler", Some(missed));
        self.moved(number, "filler", missed, next, why);
        let Some(turn) = self.turns.get_mut(&number) else { return };
        (turn.filler, turn.fill_due, turn.ahead, turn.ask_at) = (next, None, None, None);
        let Some(next) = next else {
            turn.filling = false;
            turn.line["fillerMiss"] = json!(why);
            return;
        };
        if turn.listen != Some(next) { self.programs[next].tell(json!({"type": "begin", "turn": number, "fillerOnly": true})); }
        if matches!(turn.stage, Stage::Capturing | Stage::Listening) { (turn.filling, turn.asked) = (false, None) } else { self.fill(number) }
    }

    // Ask the turn's filler for its next phrase, with the phrase's `speak` when it is speaking too.
    fn fill(&mut self, number: u64) {
        let bound = self.voice.filler.as_ref().map_or(ANSWER_WAIT, Job::bound);
        let Some(turn) = self.turns.get_mut(&number).filter(|turn| turn.filling) else { return };
        let Some(filler) = turn.filler else { return };
        let now = crate::clock::now_ms();
        (turn.ask_at, turn.asked, turn.fill_due) = (None, Some(now - turn.pressed), Some(Instant::now() + bound));
        let mut fill = json!({"type": "fill", "turn": number, "transcript": turn.transcript, "said": turn.said, "waitedMs": now - turn.ended.unwrap_or(turn.pressed)});
        if !turn.words.is_null() { fill["words"] = turn.words.clone(); }
        if self.lull == Some(number) { fill["events"] = json!(self.happened); }
        turn.ahead = (filler == self.speak).then(|| { self.spoken += 1; format!("phrase-{}", self.spoken) });
        if let Some(id) = &turn.ahead { fill["speak"] = json!(id); }
        if !self.programs[filler].tell(fill) { self.filler_missed(number, "the filler program is gone"); }
    }

    // Queue `text` for speech: `phrase` is its place in turn `number`'s line, None for a `say`;
    // `ahead`, the id its sound is already coming under. Output: whether it's still queued.
    fn speak(&mut self, text: String, number: u64, phrase: Option<usize>, ahead: Option<String>) -> bool {
        let asked = ahead.is_some();
        let id = ahead.unwrap_or_else(|| {
            self.spoken += 1;
            format!("{}-{}", if phrase.is_some() { "phrase" } else { "say" }, self.spoken)
        });
        if self.queue.is_empty() { self.speech_heard = Instant::now(); }
        self.queue.push_back(Utterance { id: id.clone(), text: text.clone(), turn: number, phrase, sound: Vec::new(), written: 0, spoken: false, sound_ms: None, play_ms: None, play_until: None });
        if !asked && !self.programs[self.speak].tell(json!({"type": "speak", "id": id, "text": text})) { self.speech_missed(Some(self.queue.len() - 1), "the speak program is gone"); }
        self.queue.iter().any(|utterance| utterance.id == id)
    }

    // The speak program missed: an `error` for the utterance at `at`, no sound for it within the
    // bound, or (None) its connection, which misses all it owed. Speech moves only before any of
    // an utterance has played: the call moves to the next speak program for good and every
    // utterance still waiting on sound is asked of it afresh. One partly played, or every one past
    // the last program, is skipped.
    fn speech_missed(&mut self, at: Option<usize>, why: &str) {
        let missed = self.speak;
        let unplayed = at.is_none_or(|at| self.queue[at].play_ms.is_none());
        let Some(next) = self.next("speak", Some(missed)).filter(|_| unplayed) else {
            match at {
                Some(at) => self.skip(at, why),
                None => while let Some(at) = self.queue.iter().position(|utterance| !utterance.spoken) { self.skip(at, why) },
            }
            return;
        };
        let owner = self.queue.get(at.unwrap_or(0)).map_or(self.latest, |utterance| utterance.turn);
        self.moved(owner, "speak", missed, Some(next), why);
        self.speak = next;
        self.speech_heard = Instant::now();
        let mut at = 0;
        while at < self.queue.len() {
            let utterance = &mut self.queue[at];
            if utterance.spoken { at += 1; continue; }
            self.programs[missed].tell(json!({"type": "cancel", "id": utterance.id}));
            if utterance.play_ms.is_some() { self.skip(at, why); continue; }
            (utterance.sound, utterance.sound_ms) = (Vec::new(), None);
            if self.programs[next].tell(json!({"type": "speak", "id": utterance.id, "text": utterance.text})) { at += 1 } else { self.skip(at, "the speak program is gone") }
        }
    }

    // Speech missed the utterance at `at` in the queue: it goes, its turn's line says so, and if it's
    // a `say` main hears it wasn't heard. When it was the head, the next one waits afresh.
    fn skip(&mut self, at: usize, why: &str) {
        let Some(utterance) = self.queue.remove(at) else { return };
        note(&format!("speech skipped ({}): {why}", utterance.id));
        if at == 0 { self.speech_heard = Instant::now(); }
        if utterance.phrase.is_none() { self.unheard.push(utterance.text); }
        if let Some(turn) = self.turns.get_mut(&utterance.turn) {
            let played = utterance.play_ms.map(|time| time - turn.pressed);
            turn.push("utterances", json!({"id": utterance.id, "playMs": played, "skipped": why}));
        }
    }

    // Main's `say`, from a request containing spoken turns up to `stamp`. It is main's first for
    // those turns not yet answered (one still being delivered too), and stops their filler. Every
    // phrase not yet playing is dropped, whichever turn it came from: the phrase playing finishes
    // and the `say` plays next; a newer turn's filler that lost one is asked again, behind it. The
    // `say` goes in the line of the turn it answers, else the newest. Output: the answer, with what
    // main hasn't been told yet.
    fn say(&mut self, text: &str, stamp: u64) -> Value {
        if text.trim().is_empty() { return json!({"error": "say requires non-blank text"}); }
        if stamp < self.cut_floor() { return json!({"error": "Speech was interrupted. This request does not contain the interrupting turn, so this say was not played."}); }
        // Queued first: speech no program can take is an error, not "queued", and main isn't also
        // told later that it wasn't heard. Phrases dropped below are ahead of it, so it still
        // plays next.
        let owner = if self.turns.contains_key(&stamp) { stamp } else { self.latest };
        if !self.speak(text.into(), owner, None, None) {
            self.unheard.pop();
            return json!({"error": "no speak program is left, so nothing can be spoken on this call; see voice.log"});
        }
        let now = crate::clock::now_ms();
        let first: Vec<u64> = self.turns.iter_mut().filter(|(number, turn)| **number <= stamp && !turn.answered && matches!(turn.stage, Stage::Delivering | Stage::Settled)).map(|(number, turn)| {
            turn.answered = true;
            turn.line["firstSayMs"] = json!(now - turn.pressed);
            turn.line["firstSayStamp"] = json!(stamp);
            *number
        }).collect();
        for number in first { self.stop_filling(number); }
        // Main spoke: a lull's filling stops, and the next lull waits for a new silence.
        if let Some(lull) = self.lull.take() { self.stop_filling(lull); }
        (self.said_at, self.happened) = (Some(Instant::now()), Vec::new());
        let (speak, turns, mut lost) = (&self.programs[self.speak], &mut self.turns, Vec::new());
        self.queue.retain(|utterance| {
            let Some(place) = utterance.phrase.filter(|_| utterance.play_ms.is_none()) else { return true };
            speak.tell(json!({"type": "cancel", "id": utterance.id}));
            if let Some(turn) = turns.get_mut(&utterance.turn) { turn.line["phrases"][place]["dropped"] = json!(true); }
            lost.push(utterance.turn);
            false
        });
        lost.sort_unstable();
        lost.dedup();
        for number in lost { self.fill(number); }
        self.stale = true;
        let mut answer = self.report("say");
        answer["ok"] = json!(true);
        answer
    }

    // Main started a batch of tools (`tools`, each with its name and a few words), or with none,
    // ended it or its run; `jobs` background jobs run. Either is a tool running. Each start goes to
    // every filler program as an `event` on the turn main is answering, so the next one down is
    // warm, and is kept for a lull's `fill`, the newest LULL_EVENTS of them.
    fn working(&mut self, stamp: u64, tools: &[Value], jobs: u64) {
        self.tools_running = !tools.is_empty() || jobs > 0;
        for tool in tools {
            let event = json!({"turn": stamp, "kind": "tool", "name": tool["name"], "about": tool["about"]});
            let mut message = event.clone();
            message["type"] = json!("event");
            for &index in &self.fillers { self.programs[index].tell(message.clone()); }
            self.happened.push(event);
        }
        let over = self.happened.len().saturating_sub(LULL_EVENTS);
        self.happened.drain(..over);
    }

    // When a lull may start, or None while one can't: main has said something and the newest turn
    // is answered, a tool is running, nothing is queued, no lull was filled since main last spoke,
    // and the turn has a filler not filling now. It starts lullSeconds after main's last `say` or the
    // end of what played, whichever is later.
    fn lull_at(&self) -> Option<Instant> {
        let wait = Duration::from_secs(self.voice.filler.as_ref()?.lull_seconds?);
        let turn = self.turns.get(&self.latest)?;
        let open = self.tools_running && self.lull.is_none() && self.queue.is_empty() && turn.answered && turn.stage == Stage::Settled && !turn.filling && turn.filler.is_some();
        self.said_at.filter(|_| open).map(|said| said.max(self.play_clock) + wait)
    }

    // Hand out the committed phrases main hasn't been told about, noting in each turn's line how
    // they reached it, and the `say`s that weren't heard.
    fn report(&mut self, how: &str) -> Value {
        let heard: Vec<String> = std::mem::take(&mut self.unreported).into_iter().map(|(number, place, text)| {
            if let Some(turn) = self.turns.get_mut(&number) { turn.line["phrases"][place]["reached"] = json!(how); }
            text
        }).collect();
        json!({"heard": heard, "unheard": std::mem::take(&mut self.unheard), "cut": std::mem::take(&mut self.cut_notes)})
    }

    // Before delivery, gate on the newest unresolved cut too. A silent or failed turn settles
    // without raising the delivered floor: there will never be a request stamped with its words.
    fn cut_floor(&self) -> u64 {
        self.turns.iter().rev().find(|(_, turn)| turn.stage != Stage::Settled && !turn.line["cut"].is_null()).map_or(self.cut_delivered, |(&number, _)| self.cut_delivered.max(number))
    }

    // Cancel every queued id and stop feeding play. Its command is kept open, so samples already
    // handed to it can drain; the lead gives us an estimate, not the device's actual position.
    fn cut_speech(&mut self) -> Vec<Value> {
        let now = Instant::now();
        self.after_phrase = false;
        let mut cut = Vec::new();
        for utterance in self.play_tail.drain(..).chain(self.queue.drain(..)) {
            if !utterance.spoken { self.programs[self.speak].tell(json!({"type": "cancel", "id": utterance.id})); }
            let heard_ms = play_time(utterance.written, self.voice.rate).saturating_sub(utterance.play_until.map_or(Duration::ZERO, |until| until.saturating_duration_since(now))).as_millis() as u64;
            if utterance.spoken && utterance.play_until.is_some_and(|until| until <= now) { continue; }
            let detail = json!({"id": utterance.id, "heardMs": heard_ms, "text": utterance.text, "played": utterance.play_ms.is_some()});
            if let Some(turn) = self.turns.get_mut(&utterance.turn) {
                if let Some(place) = utterance.phrase {
                    turn.line["phrases"][place][if utterance.play_ms.is_some() { "cut" } else { "dropped" }] = json!(true);
                }
                turn.push("speechCuts", detail.clone());
            }
            if utterance.phrase.is_none() {
                let heard = if heard_ms == 0 { "not heard before the cut".into() } else { format!("partly heard: about {heard_ms} ms before the cut") };
                self.cut_notes.push(format!("{:?} ({heard})", utterance.text));
            }
            cut.push(detail);
        }
        cut
    }

    // Everything that happens on time rather than on an event. A program past its job's bound has
    // missed: listen without `begun` or a transcript, a filler without a phrase, speech that sent
    // nothing while the head of the queue waits on it. A filler is asked again after a quiet wait.
    // `play` is fed at real time, at most PLAY_LEAD ahead, a slice at a time: an utterance is
    // committed when its first bytes are written, and one fully written and spoken leaves the
    // queue. Turns that are done get their line written, and the conversation is read when the
    // call is idle.
    fn tick(&mut self) {
        let now = Instant::now();
        let past = |due: Option<Instant>| due.is_some_and(|at| at <= now);
        if past(self.turn_limit) { self.close_turn("maxSeconds", crate::clock::now_ms()); }
        self.play_tail.retain(|utterance| !past(utterance.play_until));
        let late: Vec<(u64, bool, bool)> = self.turns.iter().map(|(number, turn)| (*number, matches!(turn.stage, Stage::Capturing | Stage::Listening) && past(turn.listen_due), turn.filling && past(turn.fill_due))).collect();
        for (number, listen, filler) in late {
            let waited = |bound: Duration| format!("no answer in {} ms", bound.as_millis());
            if listen { self.listen_missed(number, waited(self.voice.listen.bound())); }
            if filler { self.filler_missed(number, &waited(self.voice.filler.as_ref().map_or(ANSWER_WAIT, Job::bound))); }
        }
        if self.queue.front().is_some_and(|head| !head.spoken) && self.speech_heard + self.voice.speak.bound() <= now { self.speech_missed(Some(0), &format!("no sound in {} ms", self.voice.speak.bound().as_millis())); }
        let due: Vec<u64> = self.turns.iter().filter(|(_, turn)| turn.filling && past(turn.ask_at)).map(|(number, _)| *number).collect();
        for number in due { self.fill(number); }
        // Open the filler turn again before the first lull fill. Main's `say` may have cancelled
        // it, and a program remembers that cancellation until `begin`.
        if past(self.lull_at()) && let Some(turn) = self.turns.get_mut(&self.latest) && let Some(filler) = turn.filler {
            self.programs[filler].tell(json!({"type": "begin", "turn": self.latest, "lull": true}));
            (turn.filling, turn.words_queued) = (true, 0);
            turn.push("lulls", json!({"atMs": crate::clock::now_ms() - turn.pressed, "events": self.happened.len()}));
            self.lull = Some(self.latest);
            self.fill(self.latest);
        }
        while let Some(head) = self.queue.front_mut() {
            let whole = head.sound.len() - head.sound.len() % SAMPLE_BYTES;
            if head.written < whole {
                let now = Instant::now();
                if self.play_clock.saturating_duration_since(now) + PLAY_SLICE > PLAY_LEAD { break; }
                // Main taking over from the filler: silence first, as much of the pause as hasn't
                // already passed since the phrase's sound ended. Phrases don't pause between
                // themselves, nor do `say`s.
                if head.written == 0 && std::mem::take(&mut self.after_phrase) && head.phrase.is_none() {
                    let owed = (self.play_clock + HANDOVER_PAUSE).saturating_duration_since(now).min(HANDOVER_PAUSE);
                    let quiet = vec![0u8; (owed.as_micros() as u64 * self.voice.rate / 1_000_000) as usize * SAMPLE_BYTES];
                    if let Ok(wrote) = (&self.player).write(&quiet) { self.play_clock = self.play_clock.max(now) + play_time(wrote, self.voice.rate); }
                }
                let slice = (PLAY_SLICE.as_micros() as u64 * self.voice.rate / 1_000_000) as usize * SAMPLE_BYTES;
                let end = (head.written + slice).min(whole);
                let wrote = match (&self.player).write(&head.sound[head.written..end]) {
                    Ok(wrote) => wrote,
                    // A player that takes nothing has stalled: try again a slice from now.
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        self.play_clock = now + PLAY_LEAD;
                        break;
                    }
                    Err(error) => {
                        self.skip(0, &format!("voice.play: {error}"));
                        continue;
                    }
                };
                self.play_clock = self.play_clock.max(now) + play_time(wrote, self.voice.rate);
                head.written += wrote;
                head.play_until = Some(self.play_clock);
                if head.play_ms.is_none() {
                    head.play_ms = Some(crate::clock::now_ms());
                    let (number, phrase, text) = (head.turn, head.phrase, head.text.clone());
                    self.committed(number, phrase, text);
                }
            } else if head.spoken {
                let Some(mut done) = self.queue.pop_front() else { break };
                self.speech_heard = Instant::now();
                self.after_phrase = done.phrase.is_some();
                if let Some(turn) = self.turns.get_mut(&done.turn) {
                    let at = |time: Option<i64>| time.map(|time| time - turn.pressed);
                    let entry = json!({"id": done.id, "soundMs": at(done.sound_ms), "playMs": at(done.play_ms), "durationMs": play_time(done.sound.len(), self.voice.rate).as_millis() as u64});
                    turn.push("utterances", entry);
                }
                if done.phrase.is_none() && done.play_until.is_some_and(|until| until > Instant::now()) {
                    done.sound = Vec::new();
                    self.play_tail.push_back(done);
                }
            } else {
                break;
            }
        }
        self.sync_mic(false);
        // A turn is done once a newer one has started (until then main may still be answering it)
        // and none of its speech is left: no phrase or `say` of it queued, its filler stopped, and
        // main told of its phrases. Its line then covers all its playback.
        let done: Vec<u64> = self.turns.iter().filter(|(number, turn)| {
            **number < self.latest && turn.stage == Stage::Settled && !turn.filling && !self.queue.iter().chain(&self.play_tail).any(|utterance| utterance.turn == **number) && !self.unreported.iter().any(|(owner, ..)| owner == *number)
        }).map(|(number, _)| *number).collect();
        for number in done {
            if let (Some(turn), Ok(mut file)) = (self.turns.remove(&number), log()) { let _ = writeln!(file, "{}", turn.line); }
        }
        let busy = self.capturing.is_some() || !self.queue.is_empty() || self.turns.values().any(|turn| matches!(turn.stage, Stage::Listening | Stage::Heard | Stage::Delivering));
        if self.stale && !self.reading && !busy {
            (self.stale, self.reading) = (false, true);
            let (target, started, events) = (self.target.clone(), self.started, self.events.clone());
            tokio::task::spawn_blocking(move || {
                let read = conversation(&target, started).map_err(|why| note(&format!("could not read the conversation: {why}"))).ok();
                let _ = events.send(Event::Conversation(read));
            });
        }
    }

    // A phrase started playing: it is said, main hears of it once, and the filler is asked for more.
    fn committed(&mut self, number: u64, phrase: Option<usize>, text: String) {
        let Some(place) = phrase else { return };
        if let Some(turn) = self.turns.get_mut(&number) {
            turn.line["phrases"][place]["playedMs"] = json!(crate::clock::now_ms() - turn.pressed);
            turn.said.push(text.clone());
        }
        self.unreported.push((number, place, text));
        self.fill(number);
    }

    // When the loop must look again without an event: the player's next slice, the speech guard,
    // a filler's wait, listen's deadline or a lull.
    fn wake(&self) -> Option<Instant> {
        let head = self.queue.front();
        let play = head.filter(|head| head.written < head.sound.len() - head.sound.len() % SAMPLE_BYTES).map(|_| self.play_clock.checked_sub(PLAY_LEAD - PLAY_SLICE).unwrap_or_else(Instant::now));
        let speech = head.filter(|head| !head.spoken).map(|_| self.speech_heard + self.voice.speak.bound());
        let turns = self.turns.values().flat_map(|turn| [turn.ask_at.filter(|_| turn.filling), turn.fill_due.filter(|_| turn.filling), turn.listen_due.filter(|_| matches!(turn.stage, Stage::Capturing | Stage::Listening))]).flatten();
        let tail = (self.play_clock > Instant::now()).then_some(self.play_clock);
        play.into_iter().chain(speech).chain(turns).chain(tail).chain(self.turn_limit).chain(self.lull_at()).min()
    }

    // Send the filler what was said since it last heard, and listen its hints when they changed.
    // Each item goes once, known by its time and words: a delivery can join the session after newer
    // messages have gone out, and a reply's time is when its request started. Context only grows
    // until it passes CONTEXT_CHARS; then the older half goes and the rest is sent as `fresh`. No
    // item is longer than half (conversation), so some always remain.
    fn converse(&mut self, (items, hints): Conversation) {
        let added: Vec<Value> = items.into_iter().filter(|(time, item)| self.seen.insert(format!("{time} {item}"))).map(|(_, item)| item).collect();
        if !added.is_empty() {
            let length = |item: &Value| item["text"].as_str().map_or(0, str::len);
            self.context_chars += added.iter().map(length).sum::<usize>();
            self.context.extend(added.iter().cloned());
            let message = if self.context_chars <= CONTEXT_CHARS { json!({"type": "context", "items": added}) } else {
                while self.context_chars > CONTEXT_CHARS / 2 { self.context_chars -= length(&self.context.remove(0)); }
                json!({"type": "context", "items": self.context, "fresh": true})
            };
            // Every program in a job's list is told the same, so the next one down is warm.
            for &index in &self.fillers { self.programs[index].tell(message.clone()); }
        }
        if hints != self.hints {
            for &index in &self.listeners { self.programs[index].tell(json!({"type": "hints", "terms": hints})); }
            self.hints = hints;
        }
    }

    // Hang up: capture and playback stop at once, unplayed speech goes, the connections close and
    // each program gets a moment to exit at the end of its input before its group is killed.
    async fn close(mut self) {
        self.mic.abort();
        self.player_process.stop(Duration::ZERO).await;
        for turn in self.turns.values_mut() {
            if turn.line["end"].is_null() { turn.line["end"] = json!("hangup"); }
            if let Ok(mut file) = log() { let _ = writeln!(file, "{}", turn.line); }
        }
        // Dropping each program's sender first closes its input, so a `run` program can exit.
        let processes: Vec<Process> = self.programs.into_iter().filter_map(|program| program.process).collect();
        for process in processes { process.stop(CALL_EXIT_GRACE).await; }
    }
}

// The filler's items, each with its message's time, and listen's hints.
type Conversation = (Vec<(i64, Value)>, Vec<String>);

// The conversation the filler reads and the hints listen gets, from the session and the deliveries
// it hasn't taken yet (runtime::voice_context). Items are the user's words and what the assistant
// said: its `say`s, and its text replies from before the call started at `started`; never tool
// calls or their output; each cut to its last CONTEXT_CHARS / 2. Hints are terms a recogniser
// wouldn't know: the project's name, then file and directory names from tool calls and odd words
// (a capital, underscore, dot or digit inside, or a capital not starting a sentence), newest first,
// without repeats, cut to HINT_CHARS.
fn conversation(target: &Path, started: i64) -> Result<Conversation, String> {
    let (session, pending) = crate::runtime::voice_context(target)?;
    let (mut items, mut found) = (Vec::new(), Vec::new());
    for message in session.context().messages.into_iter().chain(pending.into_iter().map(AgentMessage::User)) {
        let (time, role, text) = match &message {
            AgentMessage::User(user) if !user.origin.is_notice() => {
                let text = user.content.text();
                odd_words(&text, &mut found);
                (user.timestamp, "user", text)
            }
            AgentMessage::Assistant(reply) => {
                let mut said = Vec::new();
                for block in &reply.content {
                    match block {
                        Content::Text { text, .. } => {
                            odd_words(text, &mut found);
                            if reply.timestamp < started { said.push(text.as_str()); }
                        }
                        Content::ToolCall { name, arguments, .. } => {
                            if let Some(path) = arguments.get("path").and_then(Value::as_str).map(Path::new) {
                                found.extend([path.parent().and_then(Path::file_name), path.file_name()].into_iter().flatten().map(|name| name.to_string_lossy().into_owned()));
                            }
                            if let Some(text) = arguments.get("text").and_then(Value::as_str).filter(|_| is_say_tool(name)) {
                                odd_words(text, &mut found);
                                said.push(text);
                            }
                        }
                        _ => {}
                    }
                }
                (reply.timestamp, "assistant", said.join("\n"))
            }
            _ => continue,
        };
        if !text.trim().is_empty() {
            let cut = text.ceil_char_boundary(text.len().saturating_sub(CONTEXT_CHARS / 2));
            items.push((time, json!({"role": role, "text": text[cut..]})));
        }
    }
    let mut terms: Vec<String> = Path::new(&session.header().cwd).file_name().map(|name| name.to_string_lossy().into_owned()).into_iter().collect();
    for term in found.into_iter().rev() {
        if !terms.contains(&term) { terms.push(term); }
    }
    let mut room = HINT_CHARS;
    let hints = terms.into_iter().take_while(|term| { let fits = term.len() <= room; room = room.saturating_sub(term.len() + 1); fits }).collect();
    Ok((items, hints))
}

// Match direct `say` tool calls and MCP `say` calls recorded by ACP clients.
fn is_say_tool(name: &str) -> bool {
    name == crate::tools::say::NAME
        || name == "Run mcp_piccosta_say"
        || name == "mcp__piccosta__say"
        || name.ends_with("_piccosta_say")
        || name.ends_with("__piccosta__say")
        || name.ends_with("/say")
}

// The words in `text` a recogniser might not know, in order.
fn odd_words(text: &str, found: &mut Vec<String>) {
    let mut starts_sentence = true;
    for raw in text.split_whitespace() {
        let word = raw.trim_matches(|letter: char| !letter.is_alphanumeric() && letter != '_');
        let inside = word.chars().skip(1).any(|letter| letter.is_uppercase() || letter.is_ascii_digit() || letter == '_' || letter == '.');
        let capital = !starts_sentence && word.chars().next().is_some_and(char::is_uppercase);
        let pronoun = word.starts_with("I'");
        if word.chars().count() > 1 && word.chars().any(char::is_alphabetic) && !pronoun && (inside || capital) { found.push(word.to_string()); }
        starts_sentence = raw.ends_with(['.', '!', '?', ':']);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn call_args_accepts_fast_flag() {
        let (session, opts) = call_args(["--fast", "--no-filler", "assistant"]).unwrap();
        assert_eq!(session, Some("assistant"));
        assert!(opts.fast && opts.no_filler && !opts.hands_free);
    }

    #[test]
    fn active_call_fast_requires_live_helper() {
        let dir = std::env::temp_dir().join(format!("piccosta-voice-fast-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let session = dir.join("s.jsonl");
        // Missing `run` (pre-spawn record) or dead PID MUST NOT activate `--fast`!
        write_record(&dir.join(CALL_FILE), json!({"session": &session, "id": "c1", "fast": true})).unwrap();
        assert!(!active_call_fast(&dir, Some(&session)));
        let dead_run = json!({"pid": 999_999_999, "start": 1, "boot": "dead-boot"});
        write_record(&dir.join(CALL_FILE), json!({"session": &session, "id": "c1", "fast": true, "run": dead_run})).unwrap();
        assert!(!active_call_fast(&dir, Some(&session)));
        // Live current process `Run` with `fast: true` activates `--fast`; `fast: false` does not!
        let live_run = crate::runtime::Run::of(std::process::id() as i32).unwrap();
        write_record(&dir.join(CALL_FILE), json!({"session": &session, "id": "c1", "fast": true, "run": live_run})).unwrap();
        assert!(active_call_fast(&dir, Some(&session)));
        write_record(&dir.join(CALL_FILE), json!({"session": &session, "id": "c1", "fast": false, "run": live_run})).unwrap();
        assert!(!active_call_fast(&dir, Some(&session)));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
