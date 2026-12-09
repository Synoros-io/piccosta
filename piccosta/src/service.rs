// The session host: one process for each account and agent dir on a machine, which runs every
// session of that machine that something asks for (a window's message, a lane's, a check-in, the
// assistant), its Claude Code children and background jobs included, and keeps them between turns.
// Windows only show sessions: each one reads a session's attach stream (attach.rs) and sends
// everything on it, whoever runs the session, so closing or restarting a window never stops a turn
// or loses a warm cache, and two windows on one session are the same.
//
// It's started and kept by the account's service manager where there is one (a systemd user unit),
// and runs without one too (a login with no user manager, a private agent dir): a window that finds
// no host starts it, and never becomes it. It listens on <agent dir>/service.sock (ipc.rs, owner
// only) for one JSON line a connection:
// - {"do": "open", "file", "wake"?, "args"?}: run the session (claimed here, as runtime.rs claims
//   one) and, with "wake" ("message" or "checkin"), have it answer what's queued for it.
//   "args" are the asking window's command line, for the session's settings (--yolo, --tools …);
// - the requests `piccosta remote` answers (remote.rs: attach, list, new, clear, close, models);
// - {"do": "status"}: its pid and the sessions it runs;
// - {"do": "assistant"}: run the assistant's session, made first when there's none (also done as
//   it starts, with `manager.autostart` on);
// - {"do": "restart"}: wait for every turn to end, up to `service.restartMinutes` (past it the
//   restart is refused, saying what still runs, and nothing is stopped); then hand the Claude Code
//   children, background jobs and their watcher to the binary now at its path, and become it (the
//   same pid);
// - {"do": "stop"}: as SIGTERM: wait for running turns up to its bound, then end.
// Each runtime is released once it's been idle and unread for a while (runtime.rs ReleaseIfIdle),
// keeping its Claude Code waiting with its cache (claude::make_room bounds how many wait), and no
// more than a bounded number stay in memory. One with lanes out never is: their reports message it.

use crate::agent::{Agent, Handle};
use crate::host::Host;
use crate::runtime::{Asked, Command};
use crate::tools::ToolShared;
use serde_json::{Value, json};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncReadExt};

// The host's socket is named as a session's is (ipc.rs), from this name in the agent dir.
const ENDPOINT: &str = "service";
// Held by the running host for its whole life, so there's never two for one agent dir; and held
// for a moment by whoever starts one, so two windows starting at once start one host.
const LOCK: &str = "service.lock";
const STARTING: &str = "service.start.lock";
// Where a host started without a service manager writes, and the keys file its environment reads.
const LOG: &str = "service.log";
const ENV_FILE: &str = "service.env";
// The systemd user unit it runs under, where there is a user manager.
const UNIT: &str = "piccosta-service.service";
// How long a start waits for the host to take connections: costa's own serve start waits 30 s
// (costa-fabric src/service/daemon.rs START_WAIT); a host binds before it reads anything.
const START_WAIT: Duration = Duration::from_secs(30);
const POLL: Duration = Duration::from_millis(100);
// How long an open waits for its runtime to be ready (its plugins found, runtime.rs spawn's
// answer). MCP-less plugin discovery takes a second or two. A timed-out request doesn't wake
// the session, so input already on disk stays there until the next wake.
pub const OPEN_WAIT: Duration = Duration::from_secs(20);
// A check-in or message can open a session without a window. Only the account's own
// settings.json can make that open skip provider approvals; ask by default.
const DEFAULT_YOLO: bool = false;
// How often runtimes are looked at for release, and the defaults of the settings that bound them:
// `service.idleMinutes`, how long one idle with no window reading it stays (its Claude Code stays
// warm past it), and `service.maxRuntimes`, how many stay at once (idle ones go first, longest
// idle first). First guesses for Jack to change: a runtime holds its session in memory, tens of
// MB for the largest (128 MiB journal, 2026-11-20). Past `service.maxRuntimes` a new one is refused,
// saying so (its message waits in its file), until idle ones have gone; none is let go early for it.
const TEND_EVERY: Duration = Duration::from_secs(30);
// How often the sessions nothing runs are looked at for queued messages past `service.queueDays`
// (sweep). The deadline is counted in days; an hour makes a drop at most that late, a 168th of the
// default week.
const SWEEP_EVERY: Duration = Duration::from_secs(60 * 60);
const IDLE_MINUTES: u64 = 10;
const MAX_RUNTIMES: u64 = 32;
// The most connections the host answers at once, each counted until it ends, an attachment's stream
// included: a person's windows, each attached to at most four panes, their scans, and the fabric's
// windows through `piccosta remote`. One past it is closed unanswered (B2), as control.rs's
// MAX_CLIENTS does for a window.
const MAX_CONNECTIONS: usize = 128;
// How long a stop waits for running turns before it stops them (`service.stopMinutes`), and how
// long the runtimes then get to write their last messages. The unit's TimeoutStopSec is both and
// a margin, so systemd never kills it first.
const STOP_MINUTES: u64 = 10;
// How long a restart waits for running turns to end before it's refused (`service.restartMinutes`):
// as long as a stop waits for them, the same reason. A refused restart stops nothing.
const RESTART_MINUTES: u64 = STOP_MINUTES;
// The margin a `piccosta service restart` waits past that for the answer.
const RESTART_ANSWER_MARGIN: Duration = Duration::from_secs(30);
const SHUTDOWN_WAIT: Duration = Duration::from_secs(10);
const STOP_MARGIN_SECONDS: u64 = 30;
// How long systemd waits before starting it again after it fails (a missing login would
// otherwise restart it in a tight loop), as the assistant's unit did.
pub(crate) const RESTART_SECONDS: u32 = 30;
// The most a request line may be: a message as long as a window lets one be (attach.rs).
const MAX_REQUEST: u64 = crate::remote::MAX_REQUEST;
const READ_WAIT: Duration = Duration::from_secs(1);
// Costa's inventory names a Unix socket directly: Linux's 108-byte sun_path includes a NUL.
const INVENTORY_SOCKET_BYTES: usize = 107;
// Registration is one local registry update. It must not hold up startup or outlive a stuck CLI.
const INVENTORY_WAIT: Duration = Duration::from_secs(2);

// Why the caller asks to wake a session: input in its durable queue, or its own check-in. This
// flag does not give the input an origin.
#[derive(Clone, Copy, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Wake { Message, Checkin }

// Who sent a request, from the socket's peer (who_asks).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Caller {
    // The host itself: a lane's report it delivered, a check-in it fired.
    Host,
    // An agent's command: a process under the host, or one whose environment names a session or a
    // subagent job. Never the person's: no keyboard claim.
    Agent,
    // A window the person started.
    Person,
}

// --- Asking the host ---

fn endpoint(agent_dir: &Path) -> PathBuf {
    agent_dir.join(ENDPOINT)
}

// Replace this account's entry once the default host listens. A private host must not replace
// the real host's record. The registry entry stays after stop so inventory can show it down.
async fn register(agent_dir: &Path) {
    if crate::manager::own_agent_dir() { return; }
    let Ok(exe) = crate::proc::exe() else { return };
    let costa = crate::costa::executable(agent_dir);
    let mut command = tokio::process::Command::new(&costa);
    command.args(["inventory", "runtime", "piccosta", "--about", "piccosta session host"]);
    if let Ok(socket) = crate::ipc::socket_address(&endpoint(agent_dir))
        && let Some(socket) = socket.to_str().filter(|socket| socket.len() <= INVENTORY_SOCKET_BYTES)
    {
        command.args(["--socket", socket]);
    }
    command.arg("--").arg(exe).args(["remote", "--json"])
        .stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null())
        .kill_on_drop(true);
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
        Err(error) => { eprintln!("piccosta service: {costa}: {error}"); return; }
    };
    match tokio::time::timeout(INVENTORY_WAIT, child.wait()).await {
        Ok(Ok(status)) if status.success() => {}
        Ok(Ok(status)) => eprintln!("piccosta service: {costa} inventory runtime: {status}"),
        Ok(Err(error)) => eprintln!("piccosta service: {costa} inventory runtime: {error}"),
        Err(_) => eprintln!("piccosta service: {costa} inventory runtime didn't finish in time"),
    }
}

// One request to this account's host, answered with one JSON line within `wait`; the host is
// started first when nothing answers. Output: its answer, or why there's none (its own error
// included). Blocking: never called on the host's own runtime thread, which answers it.
pub fn ask(request: Value, wait: Duration) -> Result<Value, String> {
    let agent_dir = crate::config::agent_dir();
    let file = endpoint(&agent_dir);
    if !crate::runtime::running(&file) {
        start(&agent_dir)?;
    }
    match crate::runtime::ask(&file, request, wait) {
        Asked::Answered(Value::Null) => Err("the session host ended without answering".into()),
        Asked::Answered(answer) => match answer["error"].as_str() {
            Some(error) => Err(error.to_string()),
            None => Ok(answer),
        },
        Asked::Silent(_) => Err(format!("the session host didn't answer in {} s", wait.as_secs())),
        Asked::Nobody | Asked::Unread => Err("the session host isn't taking requests".into()),
    }
}

// A connection to this account's host, for a stream (an attach), the host started first when
// nothing answers.
pub async fn connect() -> Result<tokio::net::UnixStream, String> {
    let agent_dir = crate::config::agent_dir();
    let file = endpoint(&agent_dir);
    if !crate::runtime::running(&file) {
        let starting = agent_dir.clone();
        tokio::task::spawn_blocking(move || start(&starting)).await.map_err(|error| error.to_string())??;
    }
    crate::ipc::connect_async(&file).await.map_err(|error| format!("the session host: {error}"))
}

// Have the host run the session in `file`, woken as `wake` says (None: only opened), with a
// window's command line `args` when one asks (its flags: --yolo, --tools …). Inside the host (an
// attachment's send, a message's wake) its own task does it, not a round trip through its socket,
// for `caller`: the person's window, an agent's message (whose session's turns nobody attends), or
// the host itself. Through the socket the host decides that from the peer (who_asks), not from this.
// Blocking: never called on the host's runtime thread, which does the opening.
pub fn open(file: &Path, wake: Option<Wake>, args: &[String], caller: Caller) -> Result<(), String> {
    let Some(opens) = OPENS.get() else { return ask(json!({"do": "open", "file": file, "wake": wake, "args": args}), OPEN_WAIT).map(drop) };
    let (answer, answered) = std::sync::mpsc::channel();
    opens.try_send((file.to_path_buf(), wake, args.to_vec(), caller, answer)).map_err(|_| "the session host has too many opens waiting, or is stopping".to_string())?;
    answered.recv_timeout(OPEN_WAIT + POLL).map_err(|_| format!("the session host didn't open it in {} s", OPEN_WAIT.as_secs()))?
}

// The opens asked from inside the host (open), for its task to do: the session, its wake and
// command line, and where the answer goes. Set while the host runs; at most MAX_CONNECTIONS wait.
type Opening = (PathBuf, Option<Wake>, Vec<String>, Caller, std::sync::mpsc::Sender<Result<(), String>>);
static OPENS: std::sync::OnceLock<tokio::sync::mpsc::Sender<Opening>> = std::sync::OnceLock::new();

// Start the host for `agent_dir` when nothing answers on its socket, and wait until it does.
// Where systemd runs the account's services and this is the account's own agent dir, it's the
// unit, written from this binary and the paths this process was started with, which systemd keeps
// running and brings back when it fails. Elsewhere (a login with no user manager, a private agent
// dir) it's a process of its own, apart from this one, writing to service.log.
pub fn start(agent_dir: &Path) -> Result<(), String> {
    let file = endpoint(agent_dir);
    std::fs::create_dir_all(agent_dir).map_err(|error| format!("{}: {error}", agent_dir.display()))?;
    let starting = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(agent_dir.join(STARTING)).map_err(|error| error.to_string())?;
    starting.lock().map_err(|error| error.to_string())?;
    // One is up, or starting, or between its images (a restart): its lock is held, so it's only
    // waited for.
    let held = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(agent_dir.join(LOCK)).map(|lock| lock.try_lock().is_err());
    if crate::runtime::running(&file) { return Ok(()); }
    let mut child = None;
    if !held.unwrap_or(false) {
        let exe = crate::proc::exe().map_err(|error| error.to_string())?;
        if crate::manager::own_agent_dir() || !systemd(&["show-environment"]) {
            let log = std::fs::File::create(agent_dir.join(LOG)).map_err(|error| error.to_string())?;
            let mut command = std::process::Command::new(exe);
            command.arg("service").stdin(std::process::Stdio::null()).stdout(log.try_clone().map_err(|error| error.to_string())?).stderr(log);
            child = Some(crate::proc::own_session(&mut command).spawn().map_err(|error| format!("couldn't start the session host: {error}"))?);
        } else {
            write_unit(agent_dir, &exe.to_string_lossy())?;
            if !systemd(&["enable", "--now", UNIT]) { return Err(format!("couldn't start {UNIT}; `systemctl --user status {UNIT}` says why")); }
        }
    }
    let deadline = Instant::now() + START_WAIT;
    while !crate::runtime::running(&file) {
        if let Some(status) = child.as_mut().and_then(|child| child.try_wait().ok().flatten()) {
            return Err(format!("the session host ended as it started ({status}); {} says why", agent_dir.join(LOG).display()));
        }
        if Instant::now() >= deadline { return Err(format!("the session host didn't start within {} s", START_WAIT.as_secs())); }
        std::thread::sleep(POLL);
    }
    // Waited for on a thread of its own, so it isn't left a zombie while this process lives.
    if let Some(mut child) = child { std::thread::spawn(move || child.wait()); }
    Ok(())
}

// `systemctl --user` with these words, quietly. Output: whether it succeeded.
fn systemd(words: &[&str]) -> bool {
    systemctl().args(words).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).status().is_ok_and(|status| status.success())
}

// `systemctl --user`, aimed at this account's user manager. systemctl finds the manager through
// $XDG_RUNTIME_DIR, which a PAM login sets; a login through costa or a user's own sshd has no PAM
// session and so no variable, though the account's manager runs for its desktop login. Without it
// a far window would start the host detached and unsupervised on a machine that has a manager, as
// costa's serve did on the laptop (2026-11-21; costa-fabric service/units.rs `manager`). So when the
// variable is missing, logind's directory for this account is named instead, when it's there and
// is this account's.
fn systemctl() -> std::process::Command {
    let mut command = std::process::Command::new("systemctl");
    command.arg("--user");
    if std::env::var_os("XDG_RUNTIME_DIR").is_none() && let Some(runtime) = logind_runtime() { command.env("XDG_RUNTIME_DIR", runtime); }
    command
}

// logind's runtime directory for this account, when it's there and is this account's.
fn logind_runtime() -> Option<PathBuf> {
    use std::os::unix::fs::MetadataExt;
    // SAFETY: getuid takes no pointers and has no preconditions.
    let uid = unsafe { libc::getuid() };
    let runtime = PathBuf::from(LOGIND_RUNTIME).join(uid.to_string());
    std::fs::metadata(&runtime).is_ok_and(|found| found.is_dir() && found.uid() == uid).then_some(runtime)
}
// Where logind keeps each account's runtime directory (systemd-logind's /run/user/UID).
const LOGIND_RUNTIME: &str = "/run/user";

// The paths the unit carries over from the process that writes it, where set, so the host finds
// `claude`, `codex` and the rest as that terminal does. Never a key: keys go in ENV_FILE.
const UNIT_PATHS: [&str; 5] = ["PATH", "XDG_DATA_HOME", "CODEX_HOME", "CLAUDE_CONFIG_DIR", "PICCOSTA_AGENT_DIR"];

// Write the unit when it isn't what this binary would write, then have systemd read it again.
fn write_unit(agent_dir: &Path, exe: &str) -> Result<(), String> {
    // A value as one quoted word of a unit file (systemd.syntax(7)): backslashes, quotes and
    // newlines escaped, and % doubled, since systemd reads %x as a specifier.
    let word = |value: &str| format!("\"{}\"", value.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n").replace('%', "%%"));
    let environment: String = UNIT_PATHS.iter().filter_map(|name| Some(format!("Environment={}\n", word(&format!("{name}={}", std::env::var(name).ok()?))))).collect();
    let stop = minutes(&crate::config::Settings::load(agent_dir, None), "service.stopMinutes", STOP_MINUTES) * 60 + SHUTDOWN_WAIT.as_secs() + STOP_MARGIN_SECONDS;
    // KillMode=process: a stop ends the host, which ends its runtimes and their jobs itself.
    let unit = format!(
        "# Written by piccosta, which keeps it up to date. Keys the session host needs that the terminal has only in its environment go in \"{}\", one NAME=value a line, readable by you alone (chmod 600).\n[Unit]\nDescription=piccosta session host\n\n[Service]\nExecStart={} service\n{environment}Restart=on-failure\nRestartSec={RESTART_SECONDS}\nKillMode=process\nTimeoutStopSec={stop}\n\n[Install]\nWantedBy=default.target\n",
        agent_dir.join(ENV_FILE).display().to_string().escape_debug(), word(exe)
    );
    let config = std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from).unwrap_or_else(|| crate::config::home().join(".config"));
    let path = config.join("systemd/user").join(UNIT);
    if std::fs::read_to_string(&path).ok().as_deref() != Some(unit.as_str()) {
        std::fs::create_dir_all(path.parent().unwrap_or(Path::new("."))).and_then(|()| std::fs::write(&path, unit)).map_err(|error| format!("{}: {error}", path.display()))?;
        systemd(&["daemon-reload"]);
    }
    Ok(())
}

fn minutes(settings: &crate::config::Settings, key: &str, default: u64) -> u64 {
    settings.get(key).and_then(Value::as_u64).unwrap_or(default)
}

// --- The host's environment ---

// What it takes from whoever started it: who and where it is, and the paths the unit carries.
const INHERITED: [&str; 6] = ["HOME", "USER", "LOGNAME", "LANG", "XDG_RUNTIME_DIR", "SHELL"];
// What it never keeps, from anywhere: a terminal's (tmux, the terminal type), an ssh login's (agy
// refuses its saved sign-in inside one, 2026-11-23), and a session's or a subagent job's, which
// would make every session in it look like an agent's (runtime.rs status, manager.rs).
const DROPPED: [&str; 4] = ["TMUX", "SSH_", "PICCOSTA_SESSION_", "PICCOSTA_SUBAGENT"];
const DROPPED_EXACT: [&str; 2] = ["TERM", "COLORTERM"];

// Set the host's environment, the same however it was started (by systemd or a window, from a
// desktop terminal or an ssh login): the account's user manager's environment where there is one
// (its display, its session bus, the PATH the desktop gave it), then who and where it is and the
// unit's paths from whoever started it, then ENV_FILE's NAME=value lines; never what DROPPED names.
// Called from main before any thread starts, since it changes this process's environment.
pub fn settle_environment() {
    let manager = systemctl().arg("show-environment").stderr(std::process::Stdio::null()).output().ok().filter(|output| output.status.success());
    let mut chosen: Vec<(String, String)> = manager.map(|output| String::from_utf8_lossy(&output.stdout).lines().filter_map(|line| line.split_once('=').map(|(name, value)| (name.to_string(), value.to_string()))).collect()).unwrap_or_default();
    for name in INHERITED.iter().chain(&UNIT_PATHS) {
        if let Ok(value) = std::env::var(name) { chosen.push((name.to_string(), value)); }
    }
    let agent_dir = crate::config::agent_dir();
    for line in std::fs::read_to_string(agent_dir.join(ENV_FILE)).unwrap_or_default().lines().map(str::trim).filter(|line| !line.is_empty() && !line.starts_with('#')) {
        if let Some((name, value)) = line.split_once('=') { chosen.push((name.trim().to_string(), value.trim().to_string())); }
    }
    let kept = |name: &str| !DROPPED.iter().any(|prefix| name.starts_with(prefix)) && !DROPPED_EXACT.contains(&name);
    let mut chosen: HashMap<String, String> = chosen.into_iter().filter(|(name, _)| kept(name)).collect();
    // The account's runtime directory, which a login without PAM doesn't set: tools find their
    // sockets through it (hyprctl, the session bus), as the host's own systemctl does (systemctl).
    if !chosen.contains_key("XDG_RUNTIME_DIR") && let Some(runtime) = logind_runtime() { chosen.insert("XDG_RUNTIME_DIR".into(), runtime.to_string_lossy().into_owned()); }
    // SAFETY: main calls this before the async runtime or any other thread starts.
    unsafe {
        for (name, _) in std::env::vars_os() { std::env::remove_var(name); }
        for (name, value) in &chosen { std::env::set_var(name, value); }
    }
}

// --- Who is asking ---

// Classify the kernel's same-UID peer for local UI policy. Ancestry and the session or job in
// /proc/<pid>/environ (set by tools/bash.rs) are hints, not proof of who is at the keyboard. A
// process can clear the environment before exec or reparent itself. Unknown peers are treated
// as agents; the security boundary is the OS account, not this classification (ontology R4).
pub fn who_asks(peer: Option<i32>) -> Caller {
    let Some(pid) = peer else { return Caller::Agent };
    let host = std::process::id() as i32;
    if pid == host { return Caller::Host; }
    #[cfg(target_os = "linux")]
    {
        // Up its parents to init, bounded so a loop of pids can't hold the host up.
        const MAX_DEPTH: usize = 64;
        let mut at = pid;
        for _ in 0..MAX_DEPTH {
            match crate::proc::parent(at) {
                Some(parent) if parent == host => return Caller::Agent,
                Some(parent) if parent > 0 => at = parent,
                _ => return Caller::Agent,
            }
            if at == 1 { break; }
        }
        if at != 1 { return Caller::Agent; }
        let Ok(environment) = std::fs::read(format!("/proc/{pid}/environ")) else { return Caller::Agent };
        let names = [crate::tools::subagent::SESSION_ENV, crate::tools::subagent::CHILD_ENV];
        let agent = environment.split(|byte| *byte == 0).any(|pair| names.iter().any(|name| pair.starts_with(format!("{name}=").as_bytes())));
        if agent { Caller::Agent } else { Caller::Person }
    }
    // Elsewhere a peer's ancestry and environment aren't read here, so nobody passes for the person.
    #[cfg(not(target_os = "linux"))]
    Caller::Agent
}

// --- The handover across an exec ---

// What a host restart passes to its next image on the same PID: the watcher's pipe and pid
// (tools/reaper.rs), each session's jobs, and the Claude Code processes waiting for input.
#[derive(serde::Serialize, Default)]
pub struct Handover {
    pub reaper: Option<(i32, u32)>,
    pub sessions: Vec<(PathBuf, Vec<crate::tools::jobs::HandedJob>)>,
    pub claude: Vec<crate::provider::claude::Handed>,
    // The host's starting lock, held across its restart's exec, so a window finding no socket
    // meanwhile waits for this image rather than starting a second host. Let go once it listens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub starting: Option<i32>,
    // As read back: each Claude Code record that couldn't be read but gives its pid and start time,
    // with its pipes' descriptors when those read too.
    #[serde(skip)]
    pub unread: Vec<(u32, u64, Vec<i32>)>,
}

// The children the image before this one left that this one doesn't take back (its jobs, the
// watcher and the Claude Code queries handed over), each waited on so none stays a zombie: an ACP
// agent whose pipes closed at the exec, say. A Claude Code whose record couldn't be read but whose
// pid and start time still match is ended first, after its grace, and its pipes close. Output: a
// line for the log about each.
fn reap_inherited_children(handover: &Handover) -> Vec<String> {
    let kept: Vec<u32> = handover.sessions.iter().flat_map(|(_, jobs)| jobs.iter().map(|job| job.pid)).chain(handover.reaper.map(|(_, pid)| pid)).chain(handover.claude.iter().map(|query| query.pid)).collect();
    let unread = |pid: i32| handover.unread.iter().find(|(named, ..)| *named == pid as u32);
    crate::tools::reaper::inherited_children().into_iter().filter(|&pid| !kept.contains(&(pid as u32))).map(|pid| {
        let ending = unread(pid).is_some_and(|&(_, start, _)| crate::proc::Process::started(pid, start).is_some());
        // One that already ended has no command line left, only its name.
        let read = |field: &str| String::from_utf8_lossy(&std::fs::read(format!("/proc/{pid}/{field}")).unwrap_or_default()).replace('\0', " ").trim().to_string();
        let command = Some(read("cmdline")).filter(|line| !line.is_empty()).unwrap_or_else(|| read("comm"));
        crate::tools::reaper::reap_inherited(pid, ending.then_some(crate::provider::claude::TERM_GRACE), unread(pid).map(|(.., pipes)| pipes.clone()).unwrap_or_default());
        format!("{} child {pid} the image before left ({command})", if ending { "ending" } else { "waiting on" })
    }).collect()
}

pub fn handover_file(agent_dir: &Path, pid: u32) -> PathBuf {
    agent_dir.join(format!("restart-{pid}.json"))
}

pub fn save_handover(agent_dir: &Path, handover: &Handover) -> std::io::Result<()> {
    std::fs::write(handover_file(agent_dir, std::process::id()), serde_json::to_string(handover)?)
}

// The handover this process's image before left (its file named for this pid), read in parts so
// one a different build wrote leaves the rest to take; empty when there's none. `remove`: the file
// goes once read whole, else it stays for whoever takes it next. Unreadable parts are noted, and
// the file is moved aside then, kept.
pub fn take_handover(agent_dir: &Path, remove: bool) -> (Handover, Option<String>) {
    use serde::Deserialize;
    let file = handover_file(agent_dir, std::process::id());
    let mut problems = Vec::new();
    let value = match std::fs::read_to_string(&file) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return (Handover::default(), None),
        text => text.map_err(|error| error.to_string()).and_then(|text| serde_json::from_str(&text).map_err(|error| error.to_string())),
    }.unwrap_or_else(|error| { problems.push(error); serde_json::Map::new() });
    // One part: its default when there's none, else what's there, or the default with the problem.
    fn part<T: serde::de::DeserializeOwned + Default>(value: &serde_json::Map<String, Value>, name: &str, problems: &mut Vec<String>) -> T {
        value.get(name).map_or(Ok(T::default()), T::deserialize).unwrap_or_else(|error| { problems.push(format!("{name}: {error}")); T::default() })
    }
    let mut handover = Handover { reaper: part(&value, "reaper", &mut problems), sessions: part(&value, "sessions", &mut problems), starting: part(&value, "starting", &mut problems), ..Handover::default() };
    for record in value.get("claude").and_then(Value::as_array).into_iter().flatten() {
        match crate::provider::claude::Handed::deserialize(record) {
            Ok(query) => handover.claude.push(query),
            Err(error) => { problems.push(format!("claude: {error}")); handover.unread.extend(record["pid"].as_u64().zip(record["start"].as_u64()).map(|(pid, start)| (pid as u32, start, Vec::deserialize(&record["fds"]).unwrap_or_default()))); }
        }
    }
    if problems.is_empty() {
        if remove { let _ = std::fs::remove_file(file); }
        return (handover, None);
    }
    let aside = file.with_extension(format!("unreadable-{}.json", crate::clock::now_ms()));
    let kept = std::fs::rename(&file, &aside).map_or_else(|error| format!("still at {} ({error})", file.display()), |()| format!("kept at {}", aside.display()));
    (handover, Some(format!("{}; the file is {kept}", problems.join("; "))))
}

// --- The host ---

// A session it runs: where its commands go, its task, its queue and jobs, since when it's been idle
// and unread, and the ticket its release is asked with.
struct Hosted {
    commands: tokio::sync::mpsc::UnboundedSender<Command>,
    task: tokio::task::JoinHandle<Agent>,
    handle: Handle,
    shared: Arc<ToolShared>,
    idle_since: Option<Instant>,
    release: Arc<()>,
}

#[derive(Default)]
struct Service {
    agent_dir: PathBuf,
    sessions: RefCell<HashMap<PathBuf, Hosted>>,
    // Sessions being opened, so a second open of one waits for the first.
    opening: RefCell<HashSet<PathBuf>>,
    opened: tokio::sync::Notify,
    // A stop or restart asked for, which the accept loop ends on; a restart waiting for turns; and
    // the connections being answered (one count each, held until the connection ends).
    leaving: Cell<Option<bool>>,
    restarting: Cell<bool>,
    restart_task: RefCell<Option<tokio::task::JoinHandle<()>>>,
    connections: Arc<()>,
    left: tokio::sync::Notify,
}

// `piccosta service`: run the host until SIGTERM, a stop, or a restart, which becomes the binary
// at its path. `args.restore`: the image a restart started, which takes back what was handed over.
pub async fn run(args: crate::cli::Args) -> Result<std::process::ExitCode, String> {
    tokio::task::LocalSet::new().run_until(serve(args)).await
}

async fn serve(args: crate::cli::Args) -> Result<std::process::ExitCode, String> {
    let agent_dir = crate::config::agent_dir();
    std::fs::create_dir_all(&agent_dir).map_err(|error| format!("{}: {error}", agent_dir.display()))?;
    let lock = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(agent_dir.join(LOCK)).map_err(|error| error.to_string())?;
    if lock.try_lock().is_err() { return Err(format!("a session host already runs for {}", agent_dir.display())); }
    let listener = crate::ipc::bind(&endpoint(&agent_dir)).map_err(|error| format!("{}: {error}", endpoint(&agent_dir).display()))?;
    let service = Rc::new(Service { agent_dir: agent_dir.clone(), ..Default::default() });
    // Lanes kept in managers' homes from before roles went move to their sessions' own, before any
    // runtime here starts watching them (manager.rs migrate_lanes).
    for moved in crate::manager::migrate_lanes(&agent_dir) { eprintln!("piccosta service: {moved}"); }
    // The plans' usage, which windows' headers and the scale read, kept fresh by the host.
    crate::scale::watch();
    let registering = agent_dir.clone();
    tokio::spawn(async move { register(&registering).await });
    if args.restore {
        let (mut handover, problem) = take_handover(&agent_dir, true);
        if let Some(problem) = problem { eprintln!("piccosta service: the handover couldn't all be read: {problem}"); }
        // Listening again: the starting lock the image before held across the exec goes.
        if let Some(fd) = handover.starting.take() { drop(crate::tools::reaper::inherited(fd)); }
        for line in reap_inherited_children(&handover) { eprintln!("piccosta service: {line}"); }
        service.take_over(handover).await;
    }
    // Opens asked from inside, each done as a socket's open would be, for the host itself.
    let (opens, mut asked) = tokio::sync::mpsc::channel(MAX_CONNECTIONS);
    let _ = OPENS.set(opens);
    let opening = tokio::task::spawn_local({
        let service = service.clone();
        async move {
            while let Some((file, wake, args, caller, answer)) = asked.recv().await {
                let service = service.clone();
                tokio::task::spawn_local(async move { let _ = answer.send(service.open(file, wake, &args, caller).await); });
            }
        }
    });
    // Every session's check-ins and timers fire from here, whoever runs the session.
    let checkins = tokio::task::spawn_local(crate::tools::checkin::watch(agent_dir.clone(), None));
    if crate::config::Settings::load(&agent_dir, None).get("manager.autostart").and_then(Value::as_bool) == Some(true) && !crate::manager::own_agent_dir() {
        let service = service.clone();
        tokio::task::spawn_local(async move { if let Err(error) = service.assistant().await { eprintln!("piccosta service: the assistant didn't open: {error}"); } });
    }
    let tending = tokio::task::spawn_local(service.clone().tend());
    let sweeping = tokio::task::spawn_local(sweep(agent_dir.clone()));
    let termination = crate::proc::termination(false);
    tokio::pin!(termination);
    loop {
        tokio::select! {
            stream = crate::ipc::accept(&listener) => if let Ok(stream) = stream {
                // One past the bound is told so, in the one write the socket's buffer takes now,
                // and closed: nothing waits on it and nothing is held for it (B2).
                if Arc::strong_count(&service.connections) > MAX_CONNECTIONS {
                    let _ = stream.try_write(format!("{}\n", json!({"error": format!("the session host is answering {MAX_CONNECTIONS} connections, its most; try again")})).as_bytes());
                    continue;
                }
                let counted = service.connections.clone();
                tokio::task::spawn_local({ let service = service.clone(); async move { service.answer(stream, counted).await; } });
            },
            _ = &mut termination => break,
            () = service.left.notified() => break,
        }
    }
    drop(listener);
    crate::ipc::remove(&endpoint(&agent_dir));
    tending.abort();
    sweeping.abort();
    checkins.abort();
    opening.abort();
    if let Some(task) = service.restart_task.borrow_mut().take() { task.abort(); }
    if service.leaving.get() == Some(true) {
        let mut handover = service.hand_over().await;
        // A window that finds no socket until the next image listens waits on this lock for it.
        let starting = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(agent_dir.join(STARTING)).map_err(|error| error.to_string())?;
        starting.lock().map_err(|error| error.to_string())?;
        crate::tools::reaper::keep_across_exec(std::os::fd::AsRawFd::as_raw_fd(&starting));
        handover.starting = Some(std::os::fd::AsRawFd::as_raw_fd(&starting));
        save_handover(&agent_dir, &handover).map_err(|error| format!("couldn't keep the handover: {error}"))?;
        drop(lock);
        let exe = crate::proc::exe().map_err(|error| error.to_string())?;
        let error = crate::proc::resume(std::process::Command::new(&exe).arg("service").arg("--restore"));
        let _ = std::fs::remove_file(handover_file(&agent_dir, std::process::id()));
        return Err(format!("couldn't start {} again: {error}", exe.display()));
    }
    service.stop().await;
    Ok(std::process::ExitCode::SUCCESS)
}

impl Service {
    // One connection: its request line, answered by this host (open, status, restart, stop) or as
    // `piccosta remote` answers (remote.rs), whose attach keeps the connection as its stream.
    // `counted`: its place in MAX_CONNECTIONS, held until the connection ends, wherever it's answered.
    async fn answer(self: Rc<Self>, stream: tokio::net::UnixStream, counted: Arc<()>) {
        let peer = crate::ipc::client_peer(&stream);
        let (read, mut write) = tokio::io::split(stream);
        let mut input = tokio::io::BufReader::new(read);
        let mut line = String::new();
        // Costa's inventory probe connects and closes without a request. A partial or oversized
        // line is not a request either. None of these needs a reply or a provenance lookup.
        if !matches!(tokio::time::timeout(READ_WAIT, (&mut input).take(MAX_REQUEST).read_line(&mut line)).await, Ok(Ok(1..))) || !line.ends_with('\n') { return; }
        let caller = who_asks(peer);
        let Ok(mut request @ Value::Object(_)) = serde_json::from_str::<Value>(&line) else { return };
        // A request relayed from another machine (remote.rs serve, which marks every one it
        // passes) never stops or restarts this host: that's the account's own, here.
        let relayed = request["relayed"] == true;
        let answer = match request["do"].as_str().unwrap_or_default() {
            "restart" | "stop" if relayed => Err("a request from another machine can't stop or restart the session host".into()),
            "open" => {
                let file = crate::remote::requested(&self.agent_dir, &request);
                let wake = serde_json::from_value(request["wake"].clone()).ok();
                let args: Vec<String> = serde_json::from_value(request["args"].clone()).unwrap_or_default();
                match file { Ok(file) => self.clone().open(file, wake, &args, caller).await.map(|()| json!({"ok": true})), Err(error) => Err(error) }
            }
            // Connections: those answered now, this one included (the host's own count isn't one).
            "status" => Ok(json!({"pid": std::process::id(), "sessions": self.sessions.borrow().keys().collect::<Vec<_>>(), "connections": Arc::strong_count(&self.connections) - 1, "maxConnections": MAX_CONNECTIONS})),
            "assistant" if caller != Caller::Agent => self.clone().assistant().await.map(|file| json!({"file": file, "cwd": crate::manager::home(&self.agent_dir), "title": crate::manager::ASSISTANT_NAME})),
            "restart" if self.leaving.get().is_some() => Err("the session host is stopping".into()),
            "restart" if self.restarting.replace(true) => Err("a restart is already waiting for running turns".into()),
            // An agent running inside a hosted session would deadlock in `drain()` waiting on its
            // own turn if restart blocked synchronously. Acknowledge first (bounded), then drain
            // and exec as soon as active turns finish; a failed write cancels the restart.
            "restart" if caller == Caller::Agent => {
                let reply = format!("{}\n", json!({"ok": true, "scheduled": true}));
                let written = matches!(
                    tokio::time::timeout(READ_WAIT, tokio::io::AsyncWriteExt::write_all(&mut write, reply.as_bytes())).await,
                    Ok(Ok(()))
                );
                if written && self.leaving.get().is_none() {
                    let service = self.clone();
                    let task = tokio::task::spawn_local(async move {
                        let drained = service.drain().await;
                        service.restarting.set(false);
                        match drained {
                            Ok(()) if service.leaving.get().is_none() => {
                                service.leaving.set(Some(true));
                                service.left.notify_one();
                            }
                            Ok(()) => {}
                            Err(error) => eprintln!("piccosta service: scheduled restart failed: {error}"),
                        }
                    });
                    *self.restart_task.borrow_mut() = Some(task);
                } else {
                    self.restarting.set(false);
                    if self.leaving.get().is_none() {
                        self.cancel_drain();
                    }
                }
                drop(counted);
                return;
            }
            "restart" => {
                let drained = self.drain().await;
                self.restarting.set(false);
                if self.leaving.get().is_some() {
                    Err("the session host is stopping".into())
                } else {
                    drained.map(|()| { self.leaving.set(Some(true)); self.left.notify_one(); json!({"ok": true}) })
                }
            }
            "stop" if caller != Caller::Agent => {
                self.leaving.set(Some(false));
                self.left.notify_one();
                Ok(json!({"ok": true}))
            }
            "stop" => Err("an agent's command can't stop the session host".into()),
            // The rest is `piccosta remote`'s, with its errors as lines, as a socket needs them,
            // answered off this thread, where the runtimes run: an attach reads files as it goes.
            _ => {
                request["errors"] = json!(1);
                tokio::spawn(async move {
                    if let Err(error) = crate::remote::answer(&request, input, &mut write, caller).await { eprintln!("piccosta service: {error}"); }
                    drop(counted);
                });
                return;
            }
        };
        let answer = answer.unwrap_or_else(|error| json!({"error": error}));
        let _ = tokio::io::AsyncWriteExt::write_all(&mut write, format!("{answer}\n").as_bytes()).await;
    }

    // Run the session in `file` here, opened with the asking window's command line `args`, unless it
    // runs here already; then wake it as `wake` says. A session another piccosta runs (an older
    // one, ACP, a hand-run -p) isn't taken: its claim fails, saying so. An automatic wake (a
    // check-in, an agent's message) doesn't open a closed one.
    async fn open(self: Rc<Self>, file: PathBuf, wake: Option<Wake>, args: &[String], caller: Caller) -> Result<(), String> {
        if self.leaving.get().is_some() { return Err("the session host is stopping".into()); }
        let deadline = tokio::time::Instant::now() + OPEN_WAIT;
        let timed_out = || format!("{} didn't open within {} s", file.display(), OPEN_WAIT.as_secs());
        while self.opening.borrow().contains(&file) {
            tokio::time::timeout_at(deadline, self.opened.notified()).await.map_err(|_| timed_out())?;
        }
        if self.leaving.get().is_some() { return Err("the session host is stopping".into()); }
        if let Some(hosted) = self.sessions.borrow_mut().get_mut(&file).filter(|hosted| !hosted.task.is_finished() && !hosted.commands.is_closed()) {
            hosted.idle_since = None;
            hosted.release = Arc::new(());
            if let Some(wake) = wake { let _ = hosted.commands.send(woken(wake)); }
            return Ok(());
        }
        if self.restarting.get() {
            return Err("the session host is restarting".into());
        }
        let most = minutes(&crate::config::Settings::load(&self.agent_dir, None), "service.maxRuntimes", MAX_RUNTIMES) as usize;
        if self.sessions.borrow().values().filter(|hosted| !hosted.task.is_finished()).count() + self.opening.borrow().len() >= most {
            return Err(format!("the session host runs {most} sessions, its most (service.maxRuntimes); idle ones go after service.idleMinutes"));
        }
        self.opening.borrow_mut().insert(file.clone());
        let ready = async {
            let ready = self.start_runtime(&file, args, caller, wake.is_some()).await?;
            ready.await.map_err(|_| "the runtime ended before it opened".to_string())?
        };
        let ready = tokio::time::timeout_at(deadline, ready).await;
        self.opening.borrow_mut().remove(&file);
        self.opened.notify_waiters();
        ready.map_err(|_| timed_out())??;
        // What waited in its file past its deadline (nothing ran it meanwhile) goes before anything
        // else is taken.
        if let Some(hosted) = self.sessions.borrow().get(&file) {
            let _ = hosted.commands.send(Command::ExpireQueue);
            if let Some(wake) = wake { let _ = hosted.commands.send(woken(wake)); }
        }
        Ok(())
    }

    // The assistant's session, made when there's none (in its home, on `manager.model` and
    // `manager.thinking` when they're set, else the defaults), and run here like any other: the
    // user's, so opened for the person.
    async fn assistant(self: Rc<Self>) -> Result<PathBuf, String> {
        use crate::session::SessionEntry;
        let agent_dir = &self.agent_dir;
        let file = match crate::manager::session_file(agent_dir) {
            Some(file) => file,
            None => {
                let home = crate::manager::home(agent_dir);
                std::fs::create_dir_all(&home).map_err(|error| format!("{}: {error}", home.display()))?;
                let settings = crate::config::Settings::load(agent_dir, Some(&home));
                let named = settings.get("manager.model").and_then(Value::as_str).map(str::to_string).or_else(|| settings.default_model()).ok_or("no model for the assistant: set manager.model or defaultModel")?;
                let model = crate::model::ModelRegistry::load(&agent_dir.join("models.json"))?.resolve(&named)?.clone();
                let thinking = settings.get("manager.thinking").and_then(Value::as_str).map_or_else(|| settings.default_thinking_level(), str::to_string);
                let mut session = crate::session::Session::create(&home, Some(&crate::session::default_session_dir(agent_dir, &home)));
                session.persist_now().map_err(|error| error.to_string())?;
                let written = |result: std::io::Result<String>| result.map(drop).map_err(|error| error.to_string());
                written(session.append(SessionEntry::ModelChange { base: session.next_base(), provider: model.provider, model_id: model.id }))?;
                written(session.append(SessionEntry::ThinkingLevelChange { base: session.next_base(), thinking_level: thinking }))?;
                written(session.append(SessionEntry::SessionInfo { base: session.next_base(), name: Some(crate::manager::ASSISTANT_NAME.into()) }))?;
                let file = session.file().ok_or("the assistant's session has no file")?.to_path_buf();
                crate::manager::set_assistant(agent_dir, &file).map_err(|error| error.to_string())?;
                file
            }
        };
        self.open(file.clone(), None, &[], Caller::Person).await?;
        Ok(file)
    }

    // Claim the session, read it and start its runtime on this thread, where every runtime runs.
    // Output: its answer to whether it opened.
    async fn start_runtime(&self, file: &Path, args: &[String], caller: Caller, automatic: bool) -> Result<tokio::sync::oneshot::Receiver<Result<(), String>>, String> {
        let header = crate::session::index::header(file).map_err(|error| error.to_string())?;
        let mut host = Host::for_args_at(&crate::cli::parse(args), PathBuf::from(&header.cwd));
        // Leave a window's opt-in on. Otherwise read only the account's settings, so a project's
        // settings cannot turn off approvals for the sessions it opens.
        host.yolo = host.yolo || crate::config::Settings::load(&self.agent_dir, None).get("yolo").and_then(Value::as_bool).unwrap_or(DEFAULT_YOLO);
        host.agent_caller = caller == Caller::Agent;
        let host = Arc::new(host);
        // Read and claimed off this thread, so a large session doesn't hold every other one up.
        let (preparing, file_owned) = (host.clone(), file.to_path_buf());
        let prepared = tokio::task::spawn_blocking(move || {
            let session = crate::session::Session::read(&file_owned).map_err(|error| error.to_string())?;
            preparing.prepare(session, None, None, false, automatic)
        }).await.map_err(|error| error.to_string())??;
        let (agent, shared) = prepared.finish(Box::new(|_| {}))?;
        let handle = agent.handle();
        let named = file.to_path_buf();
        let (commands, task, ready) = crate::runtime::spawn(host, agent, shared.clone(), true, false, move |done| {
            if let Err(error) = done.result { eprintln!("piccosta service: {}: {error}", named.display()); }
        });
        if self.restarting.get() {
            handle.set_draining(true);
        }
        self.sessions.borrow_mut().insert(file.to_path_buf(), Hosted { commands, task, handle, shared, idle_since: None, release: Arc::new(()) });
        Ok(ready)
    }

    // Every TEND_EVERY: forget runtimes that ended, have each drop what has waited in its queue past
    // `service.queueDays`, and release the ones idle and unread for `service.idleMinutes`, or the
    // longest idle while more than `service.maxRuntimes` run. One with lanes out (manager.rs
    // has_own_lanes) isn't released until they're closed, nor one working, with jobs or queued
    // input, or read by a window.
    async fn tend(self: Rc<Self>) {
        let mut tick = tokio::time::interval(TEND_EVERY);
        loop {
            tick.tick().await;
            let settings = crate::config::Settings::load(&self.agent_dir, None);
            let (idle_for, most) = (Duration::from_secs(minutes(&settings, "service.idleMinutes", IDLE_MINUTES) * 60), minutes(&settings, "service.maxRuntimes", MAX_RUNTIMES) as usize);
            self.sessions.borrow_mut().retain(|_, hosted| !hosted.task.is_finished());
            for hosted in self.sessions.borrow().values() { let _ = hosted.commands.send(Command::ExpireQueue); }
            let files: Vec<PathBuf> = self.sessions.borrow().keys().cloned().collect();
            // A session with lanes of its own out counts as busy, so its idle time starts over
            // once they're closed.
            let agent_dir = self.agent_dir.clone();
            let statuses = tokio::task::spawn_blocking(move || files.into_iter().map(|file| {
                let busy = crate::manager::has_own_lanes(&agent_dir, &file)
                    || crate::voice::live_call(&agent_dir, Some(&file));
                let status = (!busy).then(|| crate::runtime::status(&file)).flatten();
                (file, status)
            }).collect::<Vec<_>>()).await.unwrap_or_default();
            let mut sessions = self.sessions.borrow_mut();
            let mut idle: Vec<(Instant, PathBuf)> = Vec::new();
            for (file, status) in statuses {
                let Some(hosted) = sessions.get_mut(&file) else { continue };
                let quiet = status.as_ref().is_some_and(|status| status["working"] == false && status["jobs"] == 0 && status["readers"] == 0 && status["queued"].as_array().is_some_and(Vec::is_empty));
                if !quiet { hosted.idle_since = None; continue; }
                idle.push((*hosted.idle_since.get_or_insert_with(Instant::now), file));
            }
            // Longest idle first: those go when they've waited long enough, or to bring the count
            // under the bound.
            idle.sort();
            let count = sessions.len();
            for (at, (since, file)) in idle.iter().enumerate() {
                if (since.elapsed() >= idle_for || count.saturating_sub(at) > most) && let Some(hosted) = sessions.get(file) {
                    let _ = hosted.commands.send(Command::ReleaseIfIdle(Arc::downgrade(&hosted.release)));
                }
            }
        }
    }

    // A stop: nothing new opens; running turns get `service.stopMinutes` to end, then every
    // runtime stops its turn and keeps what it hadn't read; then the providers' children close.
    async fn stop(&self) {
        self.leaving.set(Some(false));
        let settings = crate::config::Settings::load(&self.agent_dir, None);
        let deadline = Instant::now() + Duration::from_secs(minutes(&settings, "service.stopMinutes", STOP_MINUTES) * 60);
        while Instant::now() < deadline {
            let files: Vec<PathBuf> = self.sessions.borrow().keys().cloned().collect();
            let working = tokio::task::spawn_blocking(move || files.iter().any(|file| crate::runtime::status(file).is_some_and(|status| status["working"] == true))).await.unwrap_or(false);
            if !working { break; }
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
        let sessions: Vec<Hosted> = self.sessions.borrow_mut().drain().map(|(_, hosted)| hosted).collect();
        let tasks: Vec<_> = sessions.into_iter().map(|hosted| { hosted.shared.jobs.shutdown("the session host stopped"); hosted.task }).collect();
        let _ = tokio::time::timeout(SHUTDOWN_WAIT, futures_util::future::join_all(tasks)).await;
        crate::provider::shutdown().await;
    }

    fn cancel_drain(&self) {
        // Each one woken, so what it queued meanwhile is taken.
        for hosted in self.sessions.borrow().values() {
            hosted.handle.set_draining(false);
            let (answer, _) = tokio::sync::oneshot::channel();
            let _ = hosted.commands.send(Command::Drain(answer));
        }
    }

    // Before a restart, while the host still answers: each runtime finishes its run and takes
    // nothing new, and each Claude Code query settles, within `service.restartMinutes`. Past it the
    // restart is refused and nothing is stopped: each runtime takes its queue again, and the answer
    // names the sessions still working. A turn is never thrown away for a restart.
    async fn drain(&self) -> Result<(), String> {
        let bound = minutes(&crate::config::Settings::load(&self.agent_dir, None), "service.restartMinutes", RESTART_MINUTES);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(bound * 60);
        // Stop existing idle sessions from starting new turns while we wait for any in-flight
        // `open()` to finish; `start_runtime()` also marks newly-inserted sessions draining.
        for hosted in self.sessions.borrow().values() {
            hosted.handle.set_draining(true);
        }
        // Any `open()` already in flight before `restarting` was set finishes here before we
        // snapshot `sessions`, so no new runtime can slip past `drain()` into `hand_over()`.
        while !self.opening.borrow().is_empty() {
            let notified = self.opened.notified();
            if tokio::time::timeout_at(deadline, notified).await.is_err() {
                let opening: Vec<String> = self.opening.borrow().iter().map(|file| file.display().to_string()).collect();
                self.cancel_drain();
                return Err(format!("sessions still opening after {bound} minutes ({}), so the session host didn't restart; nothing was stopped", opening.join(", ")));
            }
        }
        let mut draining: Vec<(PathBuf, tokio::sync::oneshot::Receiver<()>)> = self.sessions.borrow().iter().filter_map(|(file, hosted)| {
            hosted.handle.set_draining(true);
            let (answer, answered) = tokio::sync::oneshot::channel();
            hosted.commands.send(Command::Drain(answer)).ok().map(|()| (file.clone(), answered))
        }).collect();
        let runtimes = tokio::time::timeout_at(deadline, futures_util::future::join_all(draining.iter_mut().map(|(_, answered)| answered))).await.is_ok();
        if runtimes && tokio::time::timeout_at(deadline, futures_util::future::join_all(crate::provider::claude::drain())).await.is_ok() { return Ok(()); }
        let working: Vec<String> = draining.iter_mut().filter_map(|(file, answered)| matches!(answered.try_recv(), Err(tokio::sync::oneshot::error::TryRecvError::Empty)).then(|| file.display().to_string())).collect();
        self.cancel_drain();
        let what = if working.is_empty() { "a Claude Code reply".to_string() } else { working.join(", ") };
        Err(format!("turns still running after {bound} minutes ({what}), so the session host didn't restart; nothing was stopped"))
    }

    // A restart, once drained: each Claude Code query that's waiting hands its child over, and each
    // session its background jobs, for the next image.
    async fn hand_over(&self) -> Handover {
        // Drained already (drain), so these answer at once; the bound only keeps the exec's wait one.
        let draining: Vec<_> = self.sessions.borrow().values().filter_map(|hosted| {
            hosted.handle.set_draining(true);
            let (answer, answered) = tokio::sync::oneshot::channel();
            hosted.commands.send(Command::Drain(answer)).ok().map(|()| answered)
        }).collect();
        let _ = tokio::time::timeout(SHUTDOWN_WAIT, async {
            futures_util::future::join_all(draining).await;
            futures_util::future::join_all(crate::provider::claude::drain()).await;
            crate::provider::agy::shutdown().await;
            crate::provider::acp_client::shutdown().await;
        }).await;
        let sessions = self.sessions.borrow().iter().map(|(file, hosted)| (file.clone(), hosted.shared.jobs.hand_over())).collect();
        Handover { reaper: crate::tools::reaper::hand_over(), sessions, claude: crate::provider::claude::hand_over().await, ..Handover::default() }
    }

    // Take back what an image before left (a restart): the watcher, the Claude Code queries, and
    // each session it ran, opened again without waking (nothing queued is answered by this), with
    // its jobs. A session that won't open has its jobs' end noted, which the next runtime reads.
    async fn take_over(self: &Rc<Self>, mut handover: Handover) {
        if let Some((fd, pid)) = handover.reaper { crate::tools::reaper::adopt(fd, pid); }
        crate::provider::claude::adopt(std::mem::take(&mut handover.claude));
        for (file, jobs) in handover.sessions {
            if let Err(error) = self.clone().open(file.clone(), None, &[], Caller::Host).await {
                eprintln!("piccosta service: {} didn't open again after the restart: {error}", file.display());
                continue;
            }
            let Some(shared) = self.sessions.borrow().get(&file).map(|hosted| hosted.shared.clone()) else { continue };
            for job in jobs {
                if let Err(error) = crate::tools::bash::adopt(shared.clone(), job) { eprintln!("piccosta service: a background job of {} wasn't taken back: {error}", file.display()); }
            }
        }
    }
}

// Drop expired queues off the runtimes' thread. Remember journals with no pending entries until
// they change, but always look for an inbox: a sender can create one without touching the journal.
async fn sweep(agent_dir: PathBuf) {
    let mut clean = HashMap::new();
    let mut tick = tokio::time::interval(SWEEP_EVERY);
    loop {
        tick.tick().await;
        let agent_dir = agent_dir.clone();
        let swept = tokio::task::spawn_blocking(move || {
            let files: std::collections::HashSet<_> = crate::session::index::files(&agent_dir, true).into_iter().collect();
            clean.retain(|file, _| files.contains(file));
            for file in files {
                let Ok(handle) = crate::session::open_reader(&file) else { continue };
                let (Ok(identity), Ok(metadata)) = (crate::platform::file_identity(&handle), handle.metadata()) else { continue };
                let Ok(modified) = metadata.modified() else { continue };
                let stamp = (identity, metadata.len(), modified);
                let inbox = crate::runtime::inbox_path(&file).try_exists().unwrap_or(true);
                if !inbox && clean.get(&file) == Some(&stamp) { continue; }
                clean.remove(&file);
                let checked = (|| {
                    if !inbox && !journal_may_hold_queue(handle, metadata.len()).map_err(|error| error.to_string())? { return Ok(true); }
                    crate::runtime::expire_unrun(&file)
                })();
                match checked {
                    Ok(true) => { clean.insert(file, stamp); }
                    Ok(false) => {}
                    Err(error) => eprintln!("piccosta service: {error}"),
                }
            }
            clean
        }).await;
        match swept { Ok(kept) => clean = kept, Err(_) => clean = HashMap::new() }
    }
}

// Skip parsing journals with no queue marker. Read up to the observed end: following appends
// isn't needed, and looking only at the tail can miss a queue before a large reply or another
// branch. The journal writer emits the marker literally; the session parser decides on its leaf
// which entries were consumed or dropped.
fn journal_may_hold_queue(handle: std::fs::File, length: u64) -> std::io::Result<bool> {
    use std::io::{BufRead, Read};
    let mut journal = std::io::BufReader::new(handle.take(length));
    let mut line = Vec::new();
    while journal.read_until(b'\n', &mut line)? != 0 {
        if String::from_utf8_lossy(&line).contains(crate::session::QUEUED_TYPE) { return Ok(true); }
        line.clear();
    }
    Ok(false)
}

// What a wake becomes for the runtime: a nudge to read its queue, not a new message with
// authority of its own.
fn woken(wake: Wake) -> Command {
    use crate::message::{InputOrigin, UserMessage};
    match wake {
        Wake::Message => Command::Message(UserMessage::new("", Vec::new(), InputOrigin::Unknown)),
        Wake::Checkin => Command::Checkin,
    }
}

// `piccosta service restart|stop|status`: asked of the running host, its answer printed.
pub fn cli(words: &[String]) -> Result<(), String> {
    let usage = "Usage: piccosta service [restart | stop | status]";
    let [word] = words else { return Err(usage.into()) };
    if !matches!(word.as_str(), "restart" | "stop" | "status") { return Err(usage.into()); }
    let agent_dir = crate::config::agent_dir();
    let file = endpoint(&agent_dir);
    // A restart answers once running turns have ended, which it waits for up to its bound.
    let wait = if word == "restart" { Duration::from_secs(minutes(&crate::config::Settings::load(&agent_dir, None), "service.restartMinutes", RESTART_MINUTES) * 60) + RESTART_ANSWER_MARGIN } else { crate::runtime::ASK_WAIT };
    match crate::runtime::ask(&file, json!({"do": word}), wait) {
        Asked::Answered(answer) if answer.get("error").is_none() && !answer.is_null() => { println!("{answer}"); Ok(()) }
        Asked::Answered(answer) => Err(answer["error"].as_str().unwrap_or("the session host didn't answer").to_string()),
        Asked::Nobody => Err("no session host runs for this agent dir".into()),
        _ => Err("the session host didn't answer in time".into()),
    }
}
