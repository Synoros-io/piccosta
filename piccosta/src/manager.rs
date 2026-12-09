// Sessions working with sessions. Every session (but a subagent's) has the same two tools for it:
// `sessions`, which starts, messages, reads, stops and closes the sessions on this computer, and
// `ledger`, its project's record and desktop notifications. There are no kinds of session: the
// user works with one or two in a project, and those start the others they need.
//
// A session's lanes are the sessions it started or messaged, which it answers for until it closes
// them. They live in its own home, <agent dir>/lanes/<its id>, made when it takes its first lane:
// - `session`: the path of its session file, where its lanes' reports go;
// - `lanes.json`: its lanes (Lane), and `started`, the sessions it made, the ones it may delete.
// While its runtime runs, it watches them (watch) and hears from each as its turns end.
//
// A project's ledger is <agent dir>/projects/<the directory's session folder name>/ledger.md, one
// for every session working in that directory, appended an entry at a time and never edited; when
// it grows past LEDGER_ROLL_BYTES its older half moves to ledger-archive/<year-month>.md, so the
// whole ledger is kept and `ledger search` reads all of it. A session that has appended to it
// carries its newest LEDGER_VIEW_CHARS through its compactions (agent.rs), with the newest of the
// user's words verbatim (pintask.rs). Timed messages live with every session's check-ins in the
// agent dir, not in a ledger.
//
// The assistant is a session like any other, in <agent dir>/assistant, whose `session` file there
// is what `piccosta tell`, a call and /assistant reach.
//
// Earlier piccosta kept lanes in the homes of managers (the assistant's, a project's, an advisor's
// under it): migrate_lanes moves them once, as the session host starts.
//
// Messages for a session go through its runtime (runtime.rs send).

use crate::message::{AgentMessage, AssistantMessage, Content, StopReason};
use crate::session::{EntryBase, Session, SessionEntry};
use crate::runtime::{Command, Sent};
use crate::tools::{Tool, ToolContext, ToolFuture, ToolOutput};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

// What a session is told about the providers the user wants asked about (`manager.askFirst`, a
// list of providers; unset, auth::ACCOUNTS' ask_first ones, the Claude and ChatGPT plans): ask
// before spending them on its own, or use them as it judges best.
fn quota(settings: &crate::config::Settings, ask: bool) -> String {
    let default = || crate::auth::ACCOUNTS.iter().filter(|account| account.ask_first).map(|account| account.provider.to_string()).collect();
    let listed: Option<Vec<String>> = settings.get("manager.askFirst").and_then(|list| serde_json::from_value(list.clone()).ok());
    let paid = listed.unwrap_or_else(default);
    if paid.is_empty() {
        return "The user has let you use every model as you judge best, so watch `sessions usage`.".into();
    }
    let models = paid.iter().map(|provider| format!("{provider}/*")).collect::<Vec<_>>().join(" and ");
    let plans = paid.iter().map(|provider| crate::auth::account(provider).map_or(provider.as_str(), |account| account.plan_name)).collect::<Vec<_>>().join(" and ");
    if ask {
        format!("Models on {models} run on the user's own {plans} plans: that's how piccosta is meant to be used, and there's nothing about it to check. What they use counts against the plans' limits, so before you start or message one on such a model on your own, ask; when the user asked for the work or named the model, that is their go-ahead.")
    } else {
        format!("Models on {models} run on the user's own {plans} plans, as piccosta is meant to; the user has let you use them as you judge best, so watch `sessions usage`.")
    }
}

// The command `notify` runs with the message as its last argument, unless `manager.notifyCommand`
// names another (a list of words).
const DEFAULT_NOTIFY: [&str; 2] = ["notify-send", "piccosta"];
// Keep the ledger view to 8k bytes of whole entries so the checkpoint has more room
// (2026-11-14); older ledger entries are a search away.
const LEDGER_VIEW_CHARS: usize = 8_000;
// The ledger file's size past which its older half moves to the archive.
const LEDGER_ROLL_BYTES: u64 = 256 * 1024;
// How often a session looks at its lanes, and how many looks go between looks for quiet ones.
const POLL: Duration = Duration::from_secs(1);
const LANE_SCAN_SECONDS: u64 = 60;
// How long a lane not at work can go without a new entry before its session hears about it, unless
// `manager.inactiveMinutes` says otherwise: half an hour is long enough that a lane between steps
// isn't nagged, short enough that a forgotten one is noticed within the hour. A lane still quiet
// after a reminder gets the next one after twice the wait, so one left alone costs a few reminders
// a day, not one an hour.
pub const INACTIVE_MINUTES: u64 = 30;
// How often a session with lanes at work gets a check-in on them, unless `manager.checkMinutes`
// says otherwise (0: never): the same half hour, kept steady however long they run, since a
// session left alone with a lane that runs all day didn't look at it for hours. Each lane's line
// carries the end of its last line of text, up to CHECK_LINE_CHARS: enough to tell what it's at,
// the rest a `sessions read` away.
pub const CHECK_MINUTES: u64 = 30;
const CHECK_LINE_CHARS: usize = 200;
// How many sessions `sessions list` shows, how many messages `read` gives by default, and how
// many characters of each it keeps.
const LIST_LIMIT: usize = 40;
const READ_MESSAGES: usize = 6;
const READ_CHARS: usize = 3_000;
// How much of a finished turn's answer its news carries: all of an answer a session answers for,
// up to a size that can't crowd a smaller model's context out (64,000 characters, about 16k
// tokens; the review of 2026-11-10). Past it, the end goes, with a note that `sessions read` has
// the whole.
const NEWS_ANSWER_CHARS: usize = 64_000;
// The sessions a session started, one file path a line in its home: the ones it may delete.
const STARTED_FILE: &str = "started";
// How much `ledger search` returns.
const SEARCH_CHARS: usize = 12_000;
const DAY_MS: i64 = 86_400_000;

// --- Homes and their files ---

// Whether this piccosta was started by an agent's command: bash sets PICCOSTA_SESSION_ID for everything
// a command starts, and piccosta's own launches (a lane's run, the service, a terminal the user
// opens) don't have it, so a human's piccosta under another piccosta is still the user's.
// A command that unsets it on purpose is an escape, which this doesn't claim to stop.
pub fn started_by_agent() -> bool {
    std::env::var_os(crate::tools::subagent::SESSION_ENV).is_some()
}

// Whether this piccosta keeps its sessions in an agent dir of its own (PICCOSTA_AGENT_DIR: a second
// one, or a test's scratch one), where nothing starts the assistant or a user service on its own.
// A PICCOSTA_AGENT_DIR that is the user's own dir, by another path or a symlink, isn't one.
pub fn own_agent_dir() -> bool {
    let real = |dir: PathBuf| dir.canonicalize().unwrap_or(dir);
    std::env::var_os("PICCOSTA_AGENT_DIR").is_some_and(|dir| real(PathBuf::from(dir)) != real(crate::config::data_home().join("piccosta").join("agent")))
}

// The session entry that records the kind of work (the scale's) a session was started for, whose
// tools and readOnly it gets wherever it's opened (host.rs tool_list).
const WORK_ENTRY: &str = "piccosta-work";
// The session entry that records the subagent jobs the session that started a lane granted it at
// `sessions start` (its `subagents`: a list, or true for all), so it has those wherever it's opened
// (host.rs tool_list).
const GRANT_ENTRY: &str = "piccosta-subagents";
// The name the assistant's session is made with.
pub const ASSISTANT_NAME: &str = "assistant";
// An advisor's home, in its manager's, from before roles went: read only to move its lanes.
const ADVISOR_DIR: &str = "advisor";
// Where every session keeps its own home (lanes_home), by session id.
const LANES_DIR: &str = "lanes";

// Record the kind of work a session is for, whose tools and readOnly it gets wherever it's opened.
pub fn set_work(session: &mut crate::session::Session, kind: &str) -> std::io::Result<String> {
    session.append_custom(WORK_ENTRY, Some(json!({ "use": kind })))
}

// The kind of work a session was last given (the sessions tool's `use`, a subagent's job), if any.
pub fn work(session: &crate::session::Session) -> Option<String> {
    session.entries().iter().rev().find_map(|entry| match entry {
        crate::session::SessionEntry::Custom { custom_type, data, .. } if custom_type == WORK_ENTRY => Some(data.as_ref()?.get("use")?.as_str()?.to_string()),
        _ => None,
    })
}

// The subagent jobs a session may hand work to: None for all (no grant recorded, as in the user's
// own sessions, or true), else the ones the session that started it granted, and always search,
// since web search goes to that job.
pub fn granted(session: &crate::session::Session) -> Option<Vec<String>> {
    let jobs = session.entries().iter().rev().find_map(|entry| match entry {
        crate::session::SessionEntry::Custom { custom_type, data, .. } if custom_type == GRANT_ENTRY => data.as_ref()?.get("jobs").cloned(),
        _ => None,
    })?;
    let jobs = jobs.as_array()?.iter().filter_map(Value::as_str).map(str::to_string);
    Some(jobs.chain([crate::tools::web::openai_search::SEARCH_KIND.to_string()]).collect())
}

// The assistant's home.
pub fn home(agent_dir: &Path) -> PathBuf {
    agent_dir.join("assistant")
}

// A directory's project home, where its ledger is. The assistant's directory is its own home, where
// its ledger has always been.
pub fn project_home(agent_dir: &Path, cwd: &Path) -> PathBuf {
    if cwd == home(agent_dir) { return home(agent_dir); }
    let folder = crate::session::default_session_dir(agent_dir, cwd);
    agent_dir.join("projects").join(folder.file_name().unwrap_or_default())
}

// The session in `file`'s own home, where its lanes are listed beside the pointer back to it. Only
// a path: it's made when the session takes its first lane (take_lane).
pub fn lanes_home(agent_dir: &Path, file: &Path) -> PathBuf {
    agent_dir.join(LANES_DIR).join(session_id(file))
}

// Whether the session in `file` has lanes out. The host keeps its runtime while it does (service.rs
// tend): released, its lanes' reports would wait for something to open it again, and the person
// who left it working never hears.
pub fn has_own_lanes(agent_dir: &Path, file: &Path) -> bool {
    !load_lanes(&lanes_home(agent_dir, file)).is_empty()
}

// Every home that has or had lanes: each session's own, and the managers' homes from before roles
// went (the assistant's, the projects', their advisors'), for moving their lanes and timers and
// listing lanes under the session that started them.
pub fn homes(agent_dir: &Path) -> impl Iterator<Item = PathBuf> {
    manager_homes(agent_dir).chain(listed(agent_dir.join(LANES_DIR)))
}

// The managers' homes from before roles went, made or not.
fn manager_homes(agent_dir: &Path) -> impl Iterator<Item = PathBuf> {
    std::iter::once(home(agent_dir)).chain(listed(agent_dir.join("projects"))).flat_map(|home| [home.clone(), home.join(ADVISOR_DIR)])
}

fn listed(folder: PathBuf) -> impl Iterator<Item = PathBuf> {
    fs::read_dir(folder).into_iter().flatten().flatten().map(|entry| entry.path())
}

// Move the lanes a manager's home kept from before roles went (the assistant's, a project's, an
// advisor's) to the own home of the session it points at, so the lanes still running report to
// that session as they did: its lanes.json, joined with any the session has there already, and its
// `started`. Once, as the session host starts; a home whose session file is gone keeps its lanes,
// said only when it has some. Output: a line for each home, for the host's log.
pub fn migrate_lanes(agent_dir: &Path) -> Vec<String> {
    let mut said = Vec::new();
    for old in manager_homes(agent_dir).filter(|old| old.join("lanes.json").exists()) {
        let Some(own) = pointer(&old) else {
            let left = load_lanes(&old).len();
            if left > 0 { said.push(format!("left {left} lanes in {}: the session it points at is gone", old.display())); }
            continue;
        };
        let new = lanes_home(agent_dir, &own);
        let mut lanes = load_lanes(&new);
        let moving: Vec<Lane> = load_lanes(&old).into_iter().filter(|lane| !lanes.iter().any(|kept| kept.file == lane.file)).collect();
        let count = moving.len();
        lanes.extend(moving);
        // What it started is added to what the session has, then the old files go, so a move cut
        // short is made again whole at the next start (lanes already there aren't added twice).
        let started = fs::read_to_string(old.join(STARTED_FILE)).unwrap_or_default();
        let started_count = started.lines().filter(|line| !line.trim().is_empty()).count();
        let gone = |path: PathBuf| fs::remove_file(path).or_else(|error| if error.kind() == std::io::ErrorKind::NotFound { Ok(()) } else { Err(error) });
        let moved = open_home(&new, &own)
            .and_then(|()| fs::write(new.join("lanes.json"), serde_json::to_string_pretty(&lanes).unwrap_or_default()))
            .and_then(|()| fs::OpenOptions::new().create(true).append(true).open(new.join(STARTED_FILE))?.write_all(started.as_bytes()))
            .and_then(|()| gone(old.join("lanes.json")))
            .and_then(|()| gone(old.join(STARTED_FILE)));
        said.push(match moved {
            Ok(()) => format!("moved {count} lanes and {started_count} started from {} to {} ({})", old.display(), new.display(), own.display()),
            Err(error) => format!("could not move the lanes in {} to {}: {error}", old.display(), new.display()),
        });
    }
    said
}

// The session file a home points at, while the file is there.
pub(crate) fn pointer(home: &Path) -> Option<PathBuf> {
    let path = PathBuf::from(fs::read_to_string(home.join("session")).ok()?.trim());
    path.exists().then_some(path)
}

// The assistant's session file.
pub fn session_file(agent_dir: &Path) -> Option<PathBuf> {
    pointer(&home(agent_dir))
}

// Make the session in `file` the assistant: what `piccosta tell`, a call and /assistant reach.
pub fn set_assistant(agent_dir: &Path, file: &Path) -> std::io::Result<()> {
    fs::create_dir_all(home(agent_dir))?;
    fs::write(home(agent_dir).join("session"), file.as_os_str().as_encoded_bytes())
}

// --- The ledger ---

fn now_text() -> String {
    let (local, offset_seconds) = crate::clock::local_now();
    let sign = if offset_seconds < 0 { '-' } else { '+' };
    format!("{}{sign}{:02}:{:02}", &local[..16], offset_seconds.abs() / 3600, offset_seconds.abs() / 60 % 60)
}

// Append an entry to the ledger in `home`, made with its first.
fn ledger_append(home: &Path, text: &str) -> std::io::Result<()> {
    fs::create_dir_all(home)?;
    let path = home.join("ledger.md");
    let mut file = fs::OpenOptions::new().create(true).append(true).open(&path)?;
    writeln!(file, "## {}\n{}\n", now_text(), text.trim())?;
    if file.metadata()?.len() > LEDGER_ROLL_BYTES {
        roll_ledger(home)?;
    }
    Ok(())
}

// Move the ledger's older half (whole entries) to this month's archive file.
fn roll_ledger(home: &Path) -> std::io::Result<()> {
    let path = home.join("ledger.md");
    let text = fs::read_to_string(&path)?;
    let middle = text.len() / 2;
    let Some(cut) = text[middle..].find("\n## ").map(|at| middle + at + 1) else { return Ok(()) };
    let archive = home.join("ledger-archive");
    fs::create_dir_all(&archive)?;
    let month = &now_text()[..7];
    fs::OpenOptions::new().create(true).append(true).open(archive.join(format!("{month}.md")))?.write_all(&text.as_bytes()[..cut])?;
    fs::write(&path, &text[cut..])
}

// The ledger as a compaction carries it: its newest entries whole, and where the rest is.
pub fn ledger_view(home: &Path) -> String {
    let text = fs::read_to_string(home.join("ledger.md")).unwrap_or_default();
    let mut start = text.len().saturating_sub(LEDGER_VIEW_CHARS);
    while !text.is_char_boundary(start) { start += 1; }
    let start = if start == 0 {
        0
    } else {
        text[start..].find("\n## ").map_or_else(
            || text[..start].rfind("\n## ").map_or(start, |at| at + 1),
            |at| start + at + 1,
        )
    };
    let archived: Vec<String> = fs::read_dir(home.join("ledger-archive")).into_iter().flatten().flatten().map(|entry| entry.file_name().to_string_lossy().into_owned()).collect();
    let older = if start > 0 || !archived.is_empty() { "\n(Older entries: earlier in ledger.md and in ledger-archive/; ledger search finds them.)" } else { "" };
    if text.is_empty() { String::new() } else { format!("\n\n## Your ledger, newest entries\n\n{}{older}", &text[start..]) }
}

// Whether `session` has appended to its project's ledger: a direct `ledger` append call or a
// nested one inside a `python` cell/background job anywhere in its history.
pub fn keeps_ledger(session: &Session) -> bool {
    let is_ledger_name = |name: &str| {
        name == "ledger" || name.contains("piccosta_ledger") || name.contains("piccosta__ledger")
    };
    let nested_append = |details: Option<&Value>| {
        details
            .and_then(|details| details.get("calls"))
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .any(|call| {
                call.get("isError").and_then(Value::as_bool) != Some(true)
                    && call.get("name").and_then(Value::as_str).is_some_and(is_ledger_name)
                    && call.get("arguments").and_then(|args| args.get("action")).and_then(Value::as_str) == Some("append")
            })
    };
    session.entries().iter().any(|entry| match entry {
        SessionEntry::Message { message: AgentMessage::Assistant(reply), .. } => reply.content.iter().any(|block| {
            matches!(block, Content::ToolCall { name, arguments, .. } if is_ledger_name(name) && arguments.get("action").and_then(Value::as_str) == Some("append"))
        }),
        SessionEntry::Message { message: AgentMessage::ToolResult(result), .. } => nested_append(result.details.as_ref()),
        SessionEntry::CustomMessage { details, .. } => nested_append(details.as_ref()),
        _ => false,
    })
}

// Ledger entries, archived or not, and the user's own messages in the asking session, that
// contain every word of `query`, word for word, newest first.
fn ledger_search(home: &Path, session: Option<&Path>, query: &str) -> String {
    let words: Vec<String> = query.to_lowercase().split_whitespace().map(str::to_string).collect();
    let matches = |text: &str| words.iter().all(|word| text.to_lowercase().contains(word));
    let mut files: Vec<PathBuf> = fs::read_dir(home.join("ledger-archive")).into_iter().flatten().flatten().map(|entry| entry.path()).collect();
    files.sort();
    files.push(home.join("ledger.md"));
    let mut found: Vec<String> = Vec::new();
    for file in files.iter().rev() {
        let text = fs::read_to_string(file).unwrap_or_default();
        let entries: Vec<&str> = text.split("\n## ").collect();
        found.extend(entries.iter().rev().filter(|entry| matches(entry)).map(|entry| format!("ledger: ## {}", entry.trim_start_matches("## ").trim())));
    }
    if let Some(session) = session.and_then(|path| crate::session::Session::open(path, home).ok()) {
        for entry in session.entries().iter().rev() {
            if let crate::session::SessionEntry::Message { message: AgentMessage::User(user), .. } = entry {
                let text = user.content.text();
                if matches(&text) {
                    found.push(format!("{}, {}: {text}", user.origin.label(), entry.base().timestamp));
                }
            }
        }
    }
    let mut out = String::new();
    for item in found {
        if out.len() + item.len() > SEARCH_CHARS {
            out.push_str("\n(more matches; search with more words)");
            break;
        }
        out.push_str(&item);
        out.push_str("\n\n");
    }
    if out.is_empty() { format!("Nothing matches \"{query}\".") } else { out }
}

// --- Lanes: the sessions a session started or messaged, which it answers for until it closes them ---

#[derive(Serialize, Deserialize, Clone)]
struct Lane {
    file: PathBuf,
    title: String,
    // The file's last change (epoch seconds) when its reminders started, and how many it's had.
    quiet_since: u64,
    reminders: u32,
    // The entry id of the last finished turn persisted in the session's delivery queue.
    #[serde(default)]
    reported: String,
    // A session that answers for this one (this one is its lane), messaged by it: heard from once,
    // at its next finished turn, then dropped, and never reminded about or told to close, since it
    // isn't this one's to run. Two sessions that message each other would otherwise wake each
    // other at every turn.
    #[serde(default)]
    once: bool,
}

fn load_lanes(home: &Path) -> Vec<Lane> {
    fs::read_to_string(home.join("lanes.json")).ok().and_then(|text| serde_json::from_str(&text).ok()).unwrap_or_default()
}

// Which session started each session it still answers for, for a list that shows lanes under the
// session that started them. Output: lane file -> its session's file, both canonical. Sessions
// only heard from once aren't lanes of anyone, and a home whose session is gone has none.
pub fn lane_owners(agent_dir: &Path) -> std::collections::HashMap<PathBuf, PathBuf> {
    let canonical = |path: &Path| crate::tools::paths::canonical(path);
    homes(agent_dir)
        .filter_map(|home| Some((pointer(&home)?, load_lanes(&home))))
        .flat_map(|(manager, lanes)| {
            let manager = canonical(&manager);
            lanes.into_iter().filter(|lane| !lane.once).map(move |lane| (canonical(&lane.file), manager.clone()))
        })
        .collect()
}

fn save_lanes(home: &Path, lanes: &[Lane]) {
    let _ = fs::write(home.join("lanes.json"), serde_json::to_string_pretty(lanes).unwrap_or_default());
}

// When a file last changed, in epoch seconds.
fn changed(file: &Path) -> Option<u64> {
    file.metadata().ok()?.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok().map(|age| age.as_secs())
}

// Start answering for a lane, or carry on with one already listed; `heard` is the entry id of its
// last turn before the message, which a new lane's news starts after. The home of `own`, the
// session taking it, is made here when it's the first, with the pointer its reports follow.
fn take_lane(home: &Path, own: &Path, file: &Path, title: &str, heard: String, once: bool) {
    if let Err(error) = open_home(home, own) {
        eprintln!("piccosta: {}: {error}", home.display());
    }
    let mut lanes = load_lanes(home);
    match lanes.iter_mut().find(|lane| lane.file == file) {
        Some(lane) => lane.once = once,
        None => lanes.push(Lane { file: file.to_path_buf(), title: title.to_string(), quiet_since: 0, reminders: 0, reported: heard, once }),
    }
    save_lanes(home, &lanes);
}

// Make the session in `own`'s home, `home`, with the pointer back to it that its lanes' reports
// follow.
fn open_home(home: &Path, own: &Path) -> std::io::Result<()> {
    fs::create_dir_all(home)?;
    fs::write(home.join("session"), own.as_os_str().as_encoded_bytes())
}

// Stop answering for the lane in `file`, when the session has a home (`home`) to list it in.
fn drop_lane(home: Option<&Path>, file: &Path) {
    let Some(home) = home else { return };
    let mut lanes = load_lanes(home);
    lanes.retain(|lane| lane.file != file);
    save_lanes(home, &lanes);
}

// A session's id, from its file's name (<time>_<id>.jsonl). Whole, since ids are UUIDv7: their
// first 12 characters are the time in milliseconds, so sessions started together share a prefix.
fn session_id(file: &Path) -> String {
    file.file_stem().and_then(|stem| stem.to_str()).and_then(|stem| stem.rsplit('_').next()).unwrap_or_default().to_string()
}

// Finished turns after the durable entry cursor, oldest first. Read the whole branch, not just
// the current context: compaction mustn't hide an answer the session hasn't heard. Older lane
// files used a timestamp as their cursor; accept that once, then save an entry id.
fn finished_turns<'a>(session: &'a Session, reported: Option<&str>) -> impl DoubleEndedIterator<Item=(&'a EntryBase, &'a AssistantMessage)> {
    let path = session.path_to_leaf();
    let after = reported.and_then(|reported| path.iter().rposition(|entry| entry.id() == reported || entry.base().timestamp == reported)).map_or(0, |at| at + 1);
    let edits: std::collections::HashMap<_, _> = path.iter().filter_map(|entry| match entry {
        SessionEntry::ContextEdit { target_id, replacement, .. } => Some((target_id.as_str(), replacement.is_none())),
        _ => None,
    }).collect();
    path.into_iter().skip(after).filter_map(move |entry| match entry {
        SessionEntry::Message { base, message: AgentMessage::Assistant(reply) } if reply.stop_reason != StopReason::ToolUse && !edits.get(base.id.as_str()).copied().unwrap_or(false) => Some((base, reply)),
        _ => None,
    })
}

fn turns_after(file: &Path, reported: &str) -> Vec<(String, String)> {
    let Ok(session) = Session::read(file) else { return Vec::new() };
    finished_turns(&session, Some(reported)).map(|(base, reply)| {
        let text: Vec<&str> = reply.content.iter().filter_map(|block| if let Content::Text { text, .. } = block { Some(text.as_str()) } else { None }).collect();
        let failed = reply.error_message.as_ref().map_or(String::new(), |error| format!("\n(Its turn ended in an error: {error})"));
        (base.id.clone(), text.join("\n") + &failed)
    }).collect()
}

// A send needs only the last finished entry id, so leave every answer's text alone.
fn last_turn(session: &Session) -> Option<String> {
    finished_turns(session, None).next_back().map(|(base, _)| base.id.clone())
}

// A lane's line in a check-in: how long since its last reply, and the end of the last line of text
// it wrote.
fn check_line(lane: &Lane) -> String {
    let session = crate::session::Session::read(&lane.file).ok();
    let mut replies = session.iter().flat_map(|session| session.entries().iter().rev()).filter_map(|entry| match entry {
        crate::session::SessionEntry::Message { base, message: AgentMessage::Assistant(reply) } => Some((base.timestamp.as_str(), reply)),
        _ => None,
    });
    let since = replies.clone().next().and_then(|(stamp, _)| crate::clock::ms_from_iso(stamp)).map_or("no reply yet".into(), |at| format!("last reply {} minutes ago", (crate::clock::now_ms() - at) / 60_000));
    let line = replies.find_map(|(_, reply)| reply.content.iter().rev().find_map(|block| if let Content::Text { text, .. } = block { text.lines().rev().find(|line| !line.trim().is_empty()) } else { None }));
    let line: Vec<char> = line.unwrap_or_default().trim().chars().collect();
    format!("- Session {} \"{}\": {since}: {}", session_id(&lane.file), lane.title, line[line.len().saturating_sub(CHECK_LINE_CHARS)..].iter().collect::<String>())
}

// The last `limit` characters of a text.
fn ending(text: &str, limit: usize) -> String {
    let characters: Vec<char> = text.trim().chars().collect();
    characters[characters.len().saturating_sub(limit)..].iter().collect()
}

// News of every finished turn the session hasn't heard yet; `still`, that the lane's run
// goes on (a background job, or a partner's turn).
fn catch_up(lane: &mut Lane, still: bool) -> Vec<(String, String)> {
    let (id, title) = (session_id(&lane.file), lane.title.clone());
    let mut news = Vec::new();
    for (entry, said) in turns_after(&lane.file, &lane.reported) {
        lane.reported = entry.clone();
        let still = if still { " Its run is still going (a background job, or a partner's turn)." } else { "" };
        let next = if lane.once { "Tell the user what came of it." } else { "Its word isn't proof: read what it changed and run it, or start a fresh session to test it, before you tell the user what came of it. Close it (`sessions close`) once its work is done and nothing of it still runs; a new task goes to a fresh session, not this one, unless it needs what this one holds." };
        news.push((format!("lane:{id}:{entry}"), format!("[{}, a lane's turn ended] Session {id} \"{title}\" finished its turn.{still} What it said:\n{}{}\n\n{next}", now_text(), if said.trim().chars().count() > NEWS_ANSWER_CHARS { format!("[Its start is cut; `sessions read {id}` shows it whole.]\n…") } else { String::new() }, ending(&said, NEWS_ANSWER_CHARS))));
    }
    news
}

// A session's lanes (listed in `home`), watched while its session (in `own`) runs: its runtime
// starts this, whether or not it has lanes yet, so the first it takes is heard. Each turn a lane
// finishes, as it ends (a subscription to the lane's runtime, made whenever one runs it); a turn
// that ended while nobody listened, read from its file as the subscription starts, or when it's
// first looked at with nothing running it; a run it started that ended without finishing a turn;
// a lane someone else closed; every LANE_SCAN_SECONDS, each lane not at work that's been quiet for
// its wait (`wait_minutes`, doubled for each reminder since it last changed); and every
// `check_minutes`, once the session is `idle`, a check-in on the lanes at work then, when there are
// any. A lane whose file is gone, or that was closed, leaves the list. The news goes into `own`, as
// messages its runtime (`runtime`, while it's there) takes.
pub async fn watch(home: PathBuf, own: PathBuf, runtime: tokio::sync::mpsc::WeakUnboundedSender<Command>, (wait_minutes, check_minutes): (u64, u64), idle: impl Fn() -> bool) {
    let (heard_sender, mut heard) = tokio::sync::mpsc::unbounded_channel::<(PathBuf, Value)>();
    let mut listening = std::collections::HashSet::new();
    let mut tick = tokio::time::interval(POLL);
    let (mut ticks, mut due) = (0u64, false);
    loop {
        let (news, lanes) = tokio::select! {
            _ = tick.tick() => {
                ticks += 1;
                // A check-in waits for the session's turn to end, one at most: a message mid-turn
                // steers it and sends its commands to the background.
                due |= ticks.is_multiple_of(check_minutes.saturating_mul(60));
                // Which lanes are at work is asked off this thread, which may be a terminal UI's (a
                // stopped lane holds each ask up to its wait), and only with check-ins on: each
                // minute, so a lane at work gets check-ins rather than reminders, and for a digest,
                // after which the session is asked again whether it's idle, as the check-in goes.
                let ask = check_minutes > 0 && (ticks.is_multiple_of(LANE_SCAN_SECONDS) || due && idle());
                let files: Vec<PathBuf> = listening.iter().filter(|_| ask).cloned().collect();
                let at_work = if ask { Some(tokio::task::spawn_blocking(move || files.into_iter().filter(|file| crate::runtime::status(file).is_some_and(|status| status["working"] == true)).collect()).await.unwrap_or_default()) } else { None };
                let check = due && at_work.is_some() && idle();
                due &= !check;
                look(&home, &mut listening, &heard_sender, ticks, (wait_minutes, at_work.as_ref(), check))
            }
            Some((file, said)) = heard.recv() => {
                let mut lanes = load_lanes(&home);
                let Some(lane) = lanes.iter_mut().find(|lane| lane.file == file) else { continue };
                // The subscription's first line, then a line a turn, then its end.
                let news = match (said.get("turn_end"), said["ok"] == true) {
                    (Some(turn), _) => catch_up(lane, turn["jobs"].as_u64().unwrap_or(0) > 0),
                    (None, true) => catch_up(lane, false),
                    (None, false) => {
                        listening.remove(&file);
                        catch_up(lane, false)
                    }
                };
                if lane.once && !news.is_empty() {
                    lanes.retain(|lane| lane.file != file);
                    listening.remove(&file);
                }
                (news, lanes)
            }
        };
        let Some(_runtime) = runtime.upgrade() else { return };
        for (id, text) in news {
            if let Err(error) = crate::runtime::deliver(&own, &id, &crate::message::UserMessage::new(&text, Vec::new(), crate::message::InputOrigin::LaneReport { session: id.split(':').nth(1).unwrap_or_default().into() })) {
                eprintln!("piccosta: could not keep lane report: {error}");
                return;
            }
        }
        save_lanes(&home, &lanes);
    }
}

// One look at a session's lanes (watch), with the lanes at work when they were asked (`at_work`),
// and whether a check-in goes now (`check`). Output: the news and the lanes to save once it's sent.
fn look(home: &Path, listening: &mut std::collections::HashSet<PathBuf>, heard: &tokio::sync::mpsc::UnboundedSender<(PathBuf, Value)>, ticks: u64, (wait_minutes, at_work, check): (u64, Option<&std::collections::HashSet<PathBuf>>, bool)) -> (Vec<(String, String)>, Vec<Lane>) {
    let mut lanes = load_lanes(home);
    let (remind, first) = (ticks.is_multiple_of(LANE_SCAN_SECONDS), ticks == 1);
    let now = (crate::clock::now_ms() / 1000) as u64;
    let agent_dir = crate::config::agent_dir();
    let (mut news, mut working) = (Vec::new(), Vec::new());
    lanes.retain_mut(|lane| {
        let Some(last) = changed(&lane.file) else {
            return false;
        };
        let (id, title) = (session_id(&lane.file), lane.title.clone());
        if crate::session::is_closed(&agent_dir, &lane.file) {
            news.push((uuid::Uuid::new_v4().to_string(), format!("[{}, a lane was closed] Session {id} \"{title}\" was closed by the user or another session; it's no longer one of your lanes.", now_text())));
            return false;
        }
        if !listening.contains(&lane.file) {
            if crate::runtime::running(&lane.file) {
                listening.insert(lane.file.clone());
                let (file, heard) = (lane.file.clone(), heard.clone());
                tokio::task::spawn_local(async move {
                    let said_so = crate::runtime::subscribe(&file, |line| drop(heard.send((file.clone(), line)))).await;
                    let _ = heard.send((file, json!({"end": said_so})));
                });
            } else if first {
                // What ended while nobody listened, as this session's watch starts.
                let heard = catch_up(lane, false);
                if lane.once && !heard.is_empty() {
                    news.extend(heard);
                    return false;
                }
                news.extend(heard);
            }
        }
        // A lane at work (a turn, or a run of its own waiting on its jobs) is in the check-in
        // instead (below); one quiet and not at work gets reminders.
        let busy = at_work.is_some_and(|at_work| at_work.contains(&lane.file));
        working.extend((busy && check && !lane.once).then(|| check_line(lane)));
        if !remind || busy || lane.once {
            return true;
        }
        if last != lane.quiet_since {
            (lane.quiet_since, lane.reminders) = (last, 0);
        }
        let quiet_minutes = now.saturating_sub(last) / 60;
        if quiet_minutes >= wait_minutes << lane.reminders.min(16) {
            lane.reminders += 1;
            let running = if listening.contains(&lane.file) { at_work.map_or("it's open", |_| "it's open, not working") } else { "nothing is running it" };
            news.push((uuid::Uuid::new_v4().to_string(), format!("[{}, a quiet lane] Session {id} \"{title}\" has been inactive for {quiet_minutes} minutes, and {running}. Close it (`sessions close`) if it's done, or update it (`sessions message`), and tell the user if they should know.", now_text())));
        }
        true
    });
    if !working.is_empty() {
        news.push((uuid::Uuid::new_v4().to_string(), format!("[{}, a check-in] Your lanes at work:\n{}\n\nRead any that look stuck, off track or waiting (`sessions read`), act on what you see, and tell the user if they should know.", now_text(), working.join("\n"))));
    }
    (news, lanes)
}

// --- The manager's tools ---

fn text(output: impl Into<String>) -> Result<ToolOutput, String> {
    Ok(ToolOutput { content: vec![Content::text(output.into())], details: None, is_error: false })
}

fn string<'a>(arguments: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    arguments.get(key).and_then(Value::as_str).filter(|value| !value.trim().is_empty())
}


// The one session an id, the start of one, or a name picks. An exact id wins; otherwise more than
// one match is refused with the candidates named, since stopping or closing the wrong session (two
// made in the same minute share their first characters) can't be undone.
fn find(agent_dir: &Path, wanted: &str, index: &mut crate::session::index::Index, titles: bool) -> Result<crate::host::SessionSummary, String> {
    let files = crate::session::index::files(agent_dir, false);
    if uuid::Uuid::try_parse(wanted).is_ok() && let Some((path, header)) = crate::session::index::exact(&files, wanted, None) {
        let modified = path.metadata().and_then(|metadata| metadata.modified()).map_err(|error| error.to_string())?;
        return if titles { index.summary(&path, modified, crate::session::is_closed(agent_dir, &path)).map_err(|error| error.to_string()) }
            else { Ok(crate::host::SessionSummary { path, id: header.id, cwd: header.cwd.into(), title: String::new(), modified, closed: false }) };
    }
    let closed = crate::session::closed_sessions(agent_dir);
    let mut found: Vec<_> = crate::session::index::newest(files).into_iter().filter_map(|(modified, path)| index.summary(&path, modified, closed.contains_key(&crate::tools::paths::canonical(&path))).ok()).filter(|summary| summary.id.starts_with(wanted) || summary.title == wanted).collect();
    if let Some(exact) = found.iter().position(|summary| summary.id == wanted) {
        return Ok(found.swap_remove(exact));
    }
    match found.len() {
        0 => Err(format!("No session matches \"{wanted}\" (an id, the start of one, or a name)")),
        1 => Ok(found.remove(0)),
        _ => Err(format!("\"{wanted}\" matches {} sessions; give more of the id: {}", found.len(), found.iter().map(|summary| format!("{} \"{}\"", summary.id, summary.title)).collect::<Vec<_>>().join(", "))),
    }
}

// Stop or close a session's runtime (runtime.rs end), off this thread, since it answers once its
// turn has stopped.
async fn end(file: &Path, what: &'static str) -> Option<Result<(), String>> {
    let file = file.to_path_buf();
    tokio::task::spawn_blocking(move || crate::runtime::end(&file, what)).await.ok().flatten()
}

fn ago(modified: std::time::SystemTime) -> String {
    let minutes = modified.elapsed().map_or(0, |elapsed| elapsed.as_secs() / 60);
    match minutes {
        0..60 => format!("{minutes}m ago"),
        60..2880 => format!("{}h ago", minutes / 60),
        _ => format!("{}d ago", minutes / 1440),
    }
}

// A message as `read` shows it, each text cut at `limit` characters.
fn message_line(message: &AgentMessage, limit: usize) -> Option<String> {
    let cut = |text: String| if text.chars().count() > limit { format!("{}…", text.chars().take(limit).collect::<String>()) } else { text };
    match message {
        AgentMessage::User(user) => Some(format!("{}: {}", user.origin.label(), cut(user.content.text()))),
        AgentMessage::Assistant(assistant) => {
            let mut parts = Vec::new();
            for block in &assistant.content {
                match block {
                    Content::Text { text, .. } if !text.trim().is_empty() => parts.push(cut(text.clone())),
                    Content::ToolCall { name, arguments, .. } => parts.push(format!("[{name} {}]", crate::tools::jobs::command_preview(&Value::Object(arguments.clone()).to_string()))),
                    _ => {}
                }
            }
            let failed = assistant.error_message.as_ref().map(|error| format!(" (failed: {error})")).unwrap_or_default();
            Some(format!("{} ({}/{}){failed}: {}", "assistant", assistant.provider, assistant.model, parts.join(" ")))
        }
        AgentMessage::Custom(custom) if custom.display => Some(format!("note: {}", cut(custom.content.text()))),
        _ => None,
    }
}

#[derive(Clone)]
pub struct SessionsTool {
    agent_dir: PathBuf,
    // What the user wants asked before their plans are spent (quota).
    quota: String,
}

impl SessionsTool {
    fn list(&self) -> String {
        let mut index = crate::session::index::Index::open(&self.agent_dir);
        let closed = crate::session::closed_sessions(&self.agent_dir);
        let lines: Vec<String> = crate::session::index::newest(crate::session::index::files(&self.agent_dir, false)).into_iter().filter_map(|(modified, path)| {
                let metadata = index.metadata(&path).ok()?;
                let summary = index.summary(&path, modified, closed.contains_key(&crate::tools::paths::canonical(&path))).ok()?;
                Some((summary, metadata))
            }).take(LIST_LIMIT).map(|(summary, metadata)| {
                let state = Self::activity(&summary);
                let model = metadata.0.as_ref().map_or(String::new(), |(provider, id)| format!(" · {provider}/{id}"));
                let cost = metadata.1.get("cost").and_then(Value::as_f64).unwrap_or(0.0);
                let id = &summary.id;
                format!("{id} · {} · {}{model} · {state} · {} · ${cost:.2}", crate::tools::jobs::command_preview(&summary.title), summary.cwd.display(), ago(summary.modified))
            })
            .collect();
        index.save();
        if lines.is_empty() { "No sessions yet.".into() } else { lines.join("\n") }
    }

    // A resident runtime isn't an active turn. Distinguish work, jobs, and a host that didn't answer.
    fn activity(summary: &crate::host::SessionSummary) -> &'static str {
        match crate::runtime::status(&summary.path) {
            Some(status) if status["working"] == true => "working",
            Some(status) if status["jobs"].as_u64().unwrap_or(0) > 0 => "background jobs",
            Some(status) if status["working"] == false => "idle",
            Some(_) => "unresponsive",
            None if summary.closed => "closed",
            None => "idle",
        }
    }

    fn resolve(&self, wanted: &str, count: Option<usize>) -> Result<(crate::host::SessionSummary, Option<String>), String> {
        let mut index = crate::session::index::Index::open(&self.agent_dir);
        let mut summary = find(&self.agent_dir, wanted, &mut index, count.is_none())?;
        let read = if let Some(count) = count {
            let session = index.read(&summary.path).map_err(|error| error.to_string())?;
            summary.title = crate::host::title(&session);
            summary.cwd = session.header().cwd.clone().into();
            Some(self.read(&summary, &session, count))
        } else { None };
        index.save();
        Ok((summary, read))
    }

    fn read(&self, summary: &crate::host::SessionSummary, session: &crate::session::Session, count: usize) -> String {
        // The last message whole (a lane's report is what its session answers for), the others cut.
        let all = session.context().messages;
        let last = all.iter().rposition(|message| matches!(message, AgentMessage::Assistant(_)));
        let messages: Vec<String> = all.iter().enumerate().filter_map(|(at, message)| message_line(message, if Some(at) == last { usize::MAX } else { READ_CHARS })).collect();
        let shown = &messages[messages.len().saturating_sub(count)..];
        let state = Self::activity(summary);
        format!("{} · {} · {state} · {} messages\n\n{}", summary.title, summary.cwd.display(), messages.len(), shown.join("\n\n"))
    }

    // Send a message to a session (runtime.rs send): to whatever runs it, which reads it at its next
    // step, else in a run of its own. Either way it's one of the lanes of the session sending it
    // (`own`) from then on, unless that one has none to report to (an in-memory run). Sent off
    // this thread, which may be a terminal UI's, since a stopped runtime holds a send up by its
    // wait. Output: what happened, for the reply.
    async fn run(&self, file: &Path, message: &str, title: &str, own: Option<&Path>) -> Result<String, String> {
        // A message opens a closed session again, from now: the lane's own run did it only as it
        // took the message, and the watch, looking in between, dropped the lane as closed by
        // someone else, never to hear its turns (newC's and Yao's managers, 2026-11-06).
        let sender = own.map(Path::to_path_buf);
        let (to, message, agent_dir) = (file.to_path_buf(), crate::message::UserMessage::new(message, Vec::new(), crate::message::InputOrigin::frontend("sessions")), self.agent_dir.clone());
        let (sent, heard, answers) = tokio::task::spawn_blocking(move || {
            crate::session::set_closed(&agent_dir, &to, false);
            let mut index = crate::session::index::Index::open(&agent_dir);
            let heard = index.read(&to).ok().as_ref().and_then(last_turn).unwrap_or_default();
            index.save();
            // Whether the session messaged answers for this one (this one is its lane): it's
            // heard from once (Lane once), as a reply up to whoever started this one.
            let sender_file = sender.as_deref().map(crate::tools::paths::canonical);
            let answers = sender_file.is_some_and(|sender| load_lanes(&lanes_home(&agent_dir, &to)).iter().any(|lane| !lane.once && crate::tools::paths::canonical(&lane.file) == sender));
            (crate::runtime::send(&to, &message, sender.as_deref(), crate::service::Caller::Agent), heard, answers)
        }).await.map_err(|error| error.to_string())?;
        let after = "when its turn ends you get a message with what it said";
        let said = match sent.map_err(|error| format!("Couldn't send it: {error}"))? {
            Sent::Opened => format!("Nothing was running it, so the session host opened it to answer; {after}."),
            Sent::Delivered => format!("It's running, and reads it at its next step; {after}."),
            Sent::Unconfirmed => "It was sent, not confirmed: the piccosta running it didn't answer in time (stopped, or stuck), or its connection ended without an answer. It isn't sent again. Read the session later, or stop it (`sessions stop`).".to_string(),
            Sent::Queued => "It waits in the session for whatever opens it next; read the session later to see what came of it.".to_string(),
            Sent::NotOpened(why) => format!("It waits in the session: the session host couldn't open it ({why}). Read the session later, or try again."),
        };
        if let Some(own) = own {
            take_lane(&lanes_home(&self.agent_dir, own), own, file, title, heard, answers);
        }
        Ok(said)
    }

    // Write a session's model, level, partners and name into its file before anything runs it, so
    // it opens the same in a run, the terminal UI or an editor. `use` picks from the model scale
    // unless a model is named; its level goes in only for a `new` session, and `thinking` for any.
    // Input: a session nobody is running. Output: its model, when set, and a line saying so when
    // `use` found none of the kind's models served (it runs on the default).
    fn configure(&self, session: &mut crate::session::Session, arguments: &Map<String, Value>, new: bool) -> Result<(Option<String>, Option<String>), String> {
        use crate::session::SessionEntry;
        let registry = crate::model::ModelRegistry::load(&self.agent_dir.join("models.json"))?;
        let written = |result: std::io::Result<String>| result.map(drop).map_err(|error| error.to_string());
        let (model, scale_level, note) = match (string(arguments, "model"), string(arguments, "use")) {
            (Some(model), _) => (Some(model.to_string()), None, None),
            (None, Some(kind)) => crate::scale::pick(&self.agent_dir, kind)?,
            (None, None) => (None, None, None),
        };
        // The kind is kept in the session, so it runs with that kind's tools and readOnly.
        if let Some(kind) = string(arguments, "use") {
            written(set_work(session, kind))?;
        }
        let mut chosen = None;
        if let Some(model) = model {
            let found = registry.resolve(&model)?;
            chosen = Some(format!("{}/{}", found.provider, found.id));
            written(session.append(SessionEntry::ModelChange { base: session.next_base(), provider: found.provider.clone(), model_id: found.id.clone() }))?;
        }
        if let Some(level) = string(arguments, "thinking").map(str::to_string).or(scale_level.filter(|_| new)) {
            written(session.append(SessionEntry::ThinkingLevelChange { base: session.next_base(), thinking_level: level }))?;
        }
        // A pair or a trio with the model named (pair wins when both are).
        if let Some((partner, pair)) = string(arguments, "pair").map(|model| (model, true)).or(string(arguments, "trio").map(|model| (model, false))) {
            crate::host::record_team(&registry, session, &crate::host::Team { models: vec![partner.to_string()], pair })?;
        }
        if let Some(name) = string(arguments, "name") {
            written(session.append(SessionEntry::SessionInfo { base: session.next_base(), name: Some(name.to_string()) }))?;
        }
        Ok((chosen, note))
    }

    // The directories that have sessions, the latest used first: how many, and when last used.
    fn projects(&self) -> String {
        let mut projects = std::collections::HashMap::<PathBuf, (std::time::SystemTime, usize)>::new();
        for (modified, path) in crate::session::index::newest(crate::session::index::files(&self.agent_dir, false)) {
            let Ok(header) = crate::session::index::header(&path) else { continue };
            let cwd = PathBuf::from(header.cwd);
            if !cwd.is_dir() || cwd == home(&self.agent_dir) { continue; }
            let entry = projects.entry(cwd).or_insert((modified, 0));
            entry.1 += 1;
        }
        let mut found: Vec<_> = projects.into_iter().map(|(cwd, (modified, count))| (modified, format!("{} · {count} sessions · last used {}", cwd.display(), ago(modified)))).collect();
        found.sort_by_key(|(modified, _)| std::cmp::Reverse(*modified));
        if found.is_empty() { "No projects yet.".into() } else { found.into_iter().map(|(_, line)| line).collect::<Vec<_>>().join("\n") }
    }

    // What the sessions of the last day and week cost, by provider, from their own records.
    fn usage(&self) -> String {
        let now = crate::clock::now_ms();
        let mut index = crate::session::index::Index::open(&self.agent_dir);
        // The day's and the week's, by provider, from everything each session and subagent session
        // changed this week spent: its answers, its compactions and its other usage (a cache
        // warm-up), whether or not they're still in its context. Each session is tallied alone
        // first, so a turn settles only its own session's pending ones.
        let files = crate::session::index::files(&self.agent_dir, true);
        let this_week = |file: &PathBuf| file.extension().is_some_and(|extension| extension == "jsonl")
            && fs::metadata(file).and_then(|metadata| metadata.modified()).is_ok_and(|modified| modified.elapsed().is_ok_and(|age| age.as_millis() < 7 * DAY_MS as u128));
        let files = files.into_iter().filter(this_week).collect::<Vec<_>>();
        let totals = index.usage(&files, now, DAY_MS);
        index.save();
        let spent = totals.iter().filter(|(_, (_, week))| week.total > 0.0 || week.unknown());
        let mut lines: Vec<String> = spent.map(|(provider, (day, week))| format!("{provider}: {} in the last day, {} in the last week (the model's prices, or Claude Code's reckoning, for keys billed by the token; plans bill by quota, below)", day.dollars(2), week.dollars(2))).collect();
        if lines.is_empty() {
            lines.push("Nothing spent this week.".into());
        }
        lines.push(format!("The model scale now:\n{}", crate::scale::describe(&self.agent_dir)));
        lines.join("\n")
    }
}

impl Tool for SessionsTool {
    fn name(&self) -> &'static str {
        "sessions"
    }

    fn prompt_snippet(&self) -> Option<&str> {
        Some("start, message, read, stop and close the sessions on this computer, your lanes; the projects; what sessions cost, and the model scale")
    }

    fn definition(&self) -> crate::message::ToolDefinition {
        crate::message::ToolDefinition {
            name: "sessions".into(),
            description: format!("The sessions on this computer. action list: the latest, with their id, directory, model, whether they're running and what they've cost. projects: the directories that have sessions. read: a session's latest messages (session, count). start: a new session in a directory (dir; optional: message, its first message, which it starts on at once in a run of its own, else it waits for the user or you; use: the kind of work, from the model scale, or model; thinking, pair or trio, name; subagents: the subagent jobs it may use, or true for all; discussed: the first words of the user's message where this task began, to copy the discussion word for word before the first message, which should say what to do, not retell it). message: a message for an existing session, to correct or carry on its own task (a new task gets a fresh session unless it needs what this one holds) (session, message; use, model, thinking, pair, trio or name change it first), which it runs the same way. close: the session is done (session): its background run stops, it's marked closed and leaves the list, and a later message opens it again. stop: end a lane's run and its jobs now and keep it open (session). delete: stop a session you started and move it to the trash (session). usage: what sessions cost in the last day and week, and the model scale with each plan's usage now.
A session you start or message is one of your lanes: its run carries on in a process of its own, and you get a message with what it said when its turn ends; a message to the session that started you is heard from once. Messages reach you from the user, your lanes, other sessions and your check-ins, each saying which, with the time; the user's word decides. A turn that ended isn't proof the work was done: read it before you tell the user what happened and which session to open (`ledger notify` when they'd want to know now). Check in on lanes while they work, not only when they end (read them; `checkin` your next look), and act on one stuck, off track, repeating itself or waiting: message or stop it, and tell the user. Close a lane once its work is done: one left quiet keeps reminding you. A lane carries out its task itself: subagents flatten research and lose the structure the user gave it, and spend usage the user didn't start. Grant a lane subagents (which jobs) only when its task truly needs handing parts on; search is always there. When the user asks for a session and not for work in it, start it without a message; don't make up a first task. Choose models with use, the kind of work from the model scale (usage shows it): piccosta picks the model and moves on when a plan runs low. Say which use and why, and consider a second model for long or important lanes (trio: it checks each answer once; pair: the two work it through together). When something you read disagrees with the scale, ask the user. {}", self.quota),
            parameters: json!({
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": {"type": "string", "enum": ["list", "projects", "read", "start", "message", "stop", "close", "delete", "usage"]},
                    "session": {"type": "string", "description": "A session's id, the start of one, or its name"},
                    "count": {"type": "number", "description": "How many messages read shows"},
                    "dir": {"type": "string", "description": "The directory a new session works in"},
                    "message": {"type": "string", "description": "What to send the session; start can leave it out"},
                    "discussed": {"type": "string", "description": "For start: the first words of the user's message where this task was first discussed; piccosta copies the discussion from there, word for word, to the session"},
                    "use": {"type": "string", "description": "The kind of work, from the model scale: piccosta picks its model now"},
                    "model": {"type": "string", "description": "provider/id; else use"},
                    "thinking": {"type": "string"},
                    "pair": {"type": "string", "description": "A model to work with as a pair: the two answer each other in turn until one says it's done, then the user (or you) speaks"},
                    "trio": {"type": "string", "description": "A model to work with as a trio: it checks each answer once, then the user (or you) speaks"},
                    "name": {"type": "string"},
                    "subagents": {"type": ["array", "boolean"], "items": {"type": "string"}, "description": "For start: the subagent jobs the session may use (search it always has), or true for all; left out, none"}
                }
            }),
            constrained_sampling: None,
        }
    }

    fn execute<'a>(&'a self, arguments: Map<String, Value>, context: &'a ToolContext) -> ToolFuture<'a> {
        Box::pin(async move {
            let need = |key: &str| string(&arguments, key).ok_or_else(|| format!("{key} is needed"));
            let count = arguments.get("count").and_then(Value::as_u64).map_or(READ_MESSAGES, |count| count as usize);
            let action = string(&arguments, "action").unwrap_or_default();
            let targeted = matches!(action, "read" | "message" | "stop" | "close" | "delete");
            // This session, and its own home, where its lanes and the sessions it started are
            // listed; none for a run kept only in memory, which has nowhere for reports to go.
            let own = context.session_file.as_deref();
            let home = own.map(|own| lanes_home(&self.agent_dir, own));
            let mut resolved = if targeted {
                let wanted = string(&arguments, "session").ok_or("session is needed")?.to_string();
                let (this, read) = (self.clone(), (action == "read").then_some(count));
                Some(tokio::task::spawn_blocking(move || this.resolve(&wanted, read)).await.map_err(|error| error.to_string())??)
            } else { None };
            match action {
                "list" | "projects" | "usage" => {
                    let (this, action) = (self.clone(), action.to_string());
                    text(tokio::task::spawn_blocking(move || match action.as_str() { "list" => this.list(), "projects" => this.projects(), _ => this.usage() }).await.map_err(|error| error.to_string())?)
                }
                "read" => text(resolved.as_mut().unwrap().1.take().unwrap()),
                "start" => {
                    let dir = PathBuf::from(need("dir")?);
                    let dir = dir.canonicalize().map_err(|error| format!("{}: {error}", dir.display()))?;
                    // The lane's subagents: none but search unless granted, and only jobs the scale has. A
                    // session started without a task is the user's to work in, so it keeps them all.
                    let grant = match arguments.get("subagents") {
                        Some(Value::Bool(all)) => if *all { json!(true) } else { json!([]) },
                        Some(Value::Array(jobs)) => json!(jobs),
                        None if string(&arguments, "message").is_none() => json!(true),
                        None => json!([]),
                        Some(other) => return Err(format!("subagents is a list of jobs or true, not {other}")),
                    };
                    let jobs: Vec<String> = crate::scale::jobs(&self.agent_dir).into_iter().map(|(name, _)| name).collect();
                    if let Some(unknown) = grant.as_array().into_iter().flatten().find(|job| !job.as_str().is_some_and(|job| jobs.iter().any(|known| known == job))) {
                        return Err(format!("No subagent job {unknown}. Jobs: {}", jobs.join(", ")));
                    }
                    // Written whole now, so it's listed at once and a run opens this very session.
                    let folder = crate::session::default_session_dir(&self.agent_dir, &dir);
                    let mut session = crate::session::Session::create(&dir, Some(&folder));
                    session.persist_now().map_err(|error| error.to_string())?;
                    session.append_custom(GRANT_ENTRY, Some(json!({ "jobs": grant }))).map_err(|error| error.to_string())?;
                    let (model, note) = self.configure(&mut session, &arguments, true)?;
                    let file = session.file().ok_or("could not name the session's file")?.to_path_buf();
                    // Kept, so this session may delete it later: it deletes only what it made.
                    if let (Some(home), Some(own)) = (&home, own) {
                        let _ = open_home(home, own).and_then(|()| fs::OpenOptions::new().create(true).append(true).open(home.join(STARTED_FILE))).and_then(|mut list| writeln!(list, "{}", file.display()));
                    }
                    let (id, name) = (session_id(&file), crate::host::title(&session));
                    drop(session);
                    let started = format!("Made session {id}, a session in {}{}.{}", dir.display(), model.map_or(String::new(), |model| format!(", on {model}")), note.map_or(String::new(), |note| format!(" {note}.")));
                    match string(&arguments, "message") {
                        Some(message) => {
                            let title = string(&arguments, "name").map_or_else(|| message.lines().next().unwrap_or_default().chars().take(crate::host::TITLE_CHARS).collect(), str::to_string);
                            let message = crate::session::delegation_message(context, string(&arguments, "discussed"), message)?;
                            text(format!("{started} {}", self.run(&file, &message, &title, own).await?))
                        }
                        None => {
                            if let (Some(home), Some(own)) = (&home, own) { take_lane(home, own, &file, &name, String::new(), false); }
                            text(format!("{started} It has no message, so it waits: the user can open it in piccosta, where it's listed under its project, or you can message it."))
                        }
                    }
                }
                "message" => {
                    let summary = &resolved.as_ref().unwrap().0;
                    let changes = ["use", "model", "thinking", "pair", "trio", "name"].iter().any(|key| arguments.contains_key(*key));
                    // Changes go in only while nothing runs it, before the message starts a run.
                    let configured = if changes { crate::runtime::when_idle(&summary.path, |session| self.configure(session, &arguments, false))? } else { None };
                    let note = configured.transpose()?.and_then(|(_, note)| note).map(|note| format!("{note}. "));
                    text(format!("{}{}", note.unwrap_or_default(), self.run(&summary.path, need("message")?, &summary.title, own).await?))
                }
                // Stop the lane and its jobs without closing its view or throwing away its history.
                "stop" => {
                    let summary = &resolved.as_ref().unwrap().0;
                    let stopped = match end(&summary.path, "stop").await {
                        None => "isn't running".to_string(),
                        Some(Err(why)) => why,
                        Some(Ok(())) => "its turn stopped".to_string(),
                    };
                    text(format!("\"{}\": {stopped}.", summary.title))
                }
                // Close a session: it's done. Whatever runs it stops and ends, with its jobs; it's
                // marked closed for everyone (it leaves the sidebar), and it's no longer a lane.
                "close" => {
                    let summary = &resolved.as_ref().unwrap().0;
                    // A run that couldn't be stopped stays open and a lane, so it isn't left running unseen.
                    let stopped = match end(&summary.path, "close").await {
                        None => String::new(),
                        Some(Err(why)) => return Err(format!("\"{}\" is still running and stays open: {why}", summary.title)),
                        Some(Ok(())) => ", and its run ended, with everything it was running".to_string(),
                    };
                    crate::session::set_closed(&self.agent_dir, &summary.path, true);
                    drop_lane(home.as_deref(), &summary.path);
                    text(format!("Closed \"{}\"{stopped}. A message to it opens it again.", summary.title))
                }
                // Stop a session this one started before moving it to the trash, with its record.
                "delete" => {
                    let summary = &resolved.as_ref().unwrap().0;
                    let started = home.as_ref().and_then(|home| fs::read_to_string(home.join(STARTED_FILE)).ok()).unwrap_or_default();
                    if !started.lines().any(|line| Path::new(line) == summary.path) {
                        return Err(format!("\"{}\" wasn't started by you, and you delete only sessions you started; close it instead (`sessions close`).", summary.title));
                    }
                    if let Some(stopped) = end(&summary.path, "close").await { stopped?; }
                    // The lane goes only once its session is in the trash, so a failed delete keeps it.
                    let path = summary.path.clone();
                    tokio::task::spawn_blocking(move || crate::session::trash_session(&path)).await.map_err(|error| error.to_string())??;
                    drop_lane(home.as_deref(), &summary.path);
                    text(format!("Moved \"{}\" to the trash.", summary.title))
                }
                other => Err(format!("No action \"{other}\": list, projects, read, start, message, stop, close, delete or usage")),
            }
        })
    }
}

// The project's ledger, in `home`, shared by every session working in its directory, and the
// user's desktop notifications.
pub struct LedgerTool {
    home: PathBuf,
    notify: Vec<String>,
}

impl Tool for LedgerTool {
    fn name(&self) -> &'static str {
        "ledger"
    }

    fn prompt_snippet(&self) -> Option<&str> {
        Some("the project's persistent ledger (entries survive compaction — append key decisions, benchmarks, and user constraints mid-session; search past entries and user messages) and desktop notifications")
    }

    fn prompt_guidelines(&self) -> &'static [&'static str] {
        &[
            "Append key decisions, benchmarks, and user constraints to the ledger mid-session (`ledger(action=\"append\")`) so they survive compaction; use `ledger(action=\"search\")` to recover earlier details",
            "Keep a project's own files (AGENTS.md, direction.md, ledger.md) as its AGENTS.md says: write the ledger entries, and change AGENTS.md only when the user says so",
        ]
    }

    fn definition(&self) -> crate::message::ToolDefinition {
        crate::message::ToolDefinition {
            name: "ledger".into(),
            description: "Project ledger and desktop notifications. Entries appended to the ledger survive compaction and are injected into new and compacted sessions for this project. A project's own files (AGENTS.md, direction.md, ledger.md) are kept as its AGENTS.md says: write the ledger entries, and change its AGENTS.md only when the user says so. Actions: append (add a brief record of decisions, benchmarks, constraints, work done, and next steps), search (find ledger entries and past user messages matching all words), notify (desktop notification). Never write credentials or keys.".into(),
            parameters: json!({
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": {"type": "string", "enum": ["append", "search", "notify"]},
                    "text": {"type": "string"}
                }
            }),
            constrained_sampling: None,
        }
    }

    fn execute<'a>(&'a self, arguments: Map<String, Value>, context: &'a ToolContext) -> ToolFuture<'a> {
        Box::pin(async move {
            let need = |key: &str| string(&arguments, key).ok_or_else(|| format!("{key} is needed"));
            match string(&arguments, "action").unwrap_or_default() {
                "append" => ledger_append(&self.home, need("text")?).map_err(|error| error.to_string()).and_then(|()| text("Written to the ledger.")),
                "search" => text(ledger_search(&self.home, context.session_file.as_deref(), need("text")?)),
                "notify" => {
                    let status = std::process::Command::new(&self.notify[0]).args(&self.notify[1..]).arg(need("text")?).status();
                    match status {
                        Ok(status) if status.success() => text("Shown."),
                        Ok(status) => Err(format!("{} exited with {status}", self.notify[0])),
                        Err(error) => Err(format!("{}: {error}", self.notify[0])),
                    }
                }
                other => Err(format!("No action \"{other}\"")),
            }
        })
    }
}

pub(crate) fn notify_command(settings: &crate::config::Settings) -> Vec<String> {
    settings.get("manager.notifyCommand").and_then(Value::as_array).map(|words| words.iter().filter_map(Value::as_str).map(str::to_string).collect::<Vec<_>>()).filter(|words| !words.is_empty()).unwrap_or_else(|| DEFAULT_NOTIFY.map(str::to_string).to_vec())
}

// The tools every session (but a subagent's) gets for working with sessions: `sessions`, and
// `ledger` on the ledger of the project in `cwd`.
pub fn tools(agent_dir: &Path, settings: &crate::config::Settings, cwd: &Path) -> Vec<Arc<dyn Tool>> {
    let quota = quota(settings, settings.get("manager.askBeforePlanQuota").and_then(Value::as_bool).unwrap_or(true));
    vec![
        Arc::new(SessionsTool { agent_dir: agent_dir.to_path_buf(), quota }),
        Arc::new(LedgerTool { home: project_home(agent_dir, cwd), notify: notify_command(settings) }),
    ]
}
