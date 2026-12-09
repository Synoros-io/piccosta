// What a host lists of its sessions (remote.rs "list"): the same rows for every window that asks,
// whether it's on this machine or another. Scopes: the sidebar's ("sidebar"), /resume's of the
// asker's project ("resume"; with "query", the sessions an id, an id's start or a name matches,
// the asker's project first), every session with closed ones and what each said last ("all", the
// desktop's catalogue), and one session per project with the git repositories under home that /new
// offers ("projects"). One row shape for all (Row), with what only the host knows decided here: the
// session's directory, its model, whether something runs it and is working, whether it's closed,
// the session it's a lane of, and for a run another
// session's command started (a subagent, a `piccosta -p` run by hand) that session and its job.
// "also" names sessions (by id) the asker has open, which get rows whatever the scope.

use crate::session::index::{self, Index};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime};

// How many of the asker's project's sessions /resume lists.
const PICKER_SESSIONS: usize = 500;
// A catalogue row says what its session said last when it ran this recently (or runs now): long
// enough to span several of a desktop's busy refreshes (5 s) and one idle one (30 s).
const RECENT_MS: i64 = 3 * 60 * 1000;
// How much of a session's end is read for its last reply: a long reply's line is cut off and an
// earlier one is told instead, which is still what it last said in full.
const TAIL_BYTES: u64 = 256 * 1024;
// A reply's first line as told, in characters: what a notification shows of it.
const LAST_CHARS: usize = 200;
// The index of sessions is a cache any piccosta may rewrite, the last whole one winning
// (session/index.rs save). The host keeps it in memory between lists and writes it back at most
// this often: a running session changes it at every list, and the whole file is tens of MB.
const INDEX_SAVE_EVERY: Duration = Duration::from_secs(60);
// How deep under home to look for git repositories (~/projects/x/y is depth 3), and folders that
// never hold one worth starting a session in.
const REPOSITORY_DEPTH: usize = 3;
const NOT_PROJECTS: [&str; 6] = ["node_modules", "target", "build", "venv", "__pycache__", "dist"];

#[derive(Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Scope { Sidebar, Resume, All, Projects, Dirs }

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Row {
    pub id: String,
    pub file: PathBuf,
    pub title: String,
    pub cwd: PathBuf,
    // Windows that read a separate project folder still get one, the session's own directory.
    pub project: PathBuf,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub running: bool,
    #[serde(default)]
    pub working: bool,
    #[serde(default)]
    pub closed: bool,
    #[serde(default)]
    pub modified_ms: Option<i64>,
    // The session that started it as a lane, while it still answers for it ("all").
    #[serde(default)]
    pub parent: Option<PathBuf>,
    // A run another session's command started: that session's id, and the job it was started as.
    #[serde(default)]
    pub agent_of: Option<String>,
    #[serde(default)]
    pub job: Option<String>,
    // What it said last ("all": one running, or one that ran in the last RECENT_MS).
    #[serde(default)]
    pub last: Option<Value>,
}

// The host's index, kept between lists, and when it was last written back.
static INDEX: Mutex<Option<(Index, Instant)>> = Mutex::new(None);

// Answer a list request (above). Blocking: it reads the sessions folder and the index.
pub fn list(agent_dir: &Path, request: &Value) -> Result<Value, String> {
    let catalog = request["catalog"].as_u64() == Some(crate::attach::client::CATALOG_VERSION);
    let scope = if catalog { Scope::All } else { serde_json::from_value(request["scope"].clone()).unwrap_or(Scope::Sidebar) };
    let cwd = request["cwd"].as_str().map_or_else(crate::config::home, crate::remote::home_path);
    let query = request["query"].as_str().map(str::trim).filter(|query| !query.is_empty());
    // Completing a path does not touch the session index. The window can also ask whether an
    // exact directory exists, without enumerating its siblings.
    if scope == Scope::Dirs {
        let typed = query.unwrap_or(".");
        let resolved = resolve_directory(typed, &cwd);
        let dirs = if request["exact"] == true { Vec::new() } else { typed_folders(typed, &cwd, resolved.is_some()) };
        return Ok(json!({"dirs": dirs, "resolved": resolved, "home": crate::config::home()}));
    }
    let also: HashSet<&str> = request["also"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    let mut kept = INDEX.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (index, saved) = kept.get_or_insert_with(|| (Index::open(agent_dir), Instant::now()));
    let owners = if scope == Scope::All { crate::manager::lane_owners(agent_dir) } else { HashMap::new() };
    let rows = Listing { agent_dir, index, closed: crate::session::closed_sessions(agent_dir), owners }.rows(scope, &cwd, query, &also);
    if saved.elapsed() >= INDEX_SAVE_EVERY { index.save(); *saved = Instant::now(); }
    let home = crate::config::home();
    let mut answer = json!({"sessions": rows, "home": home});
    if scope == Scope::Projects {
        answer["dirs"] = json!(git_repositories(&home));
        // A host with no model to run a session on: /new offers the nodes' folders instead.
        answer["noModels"] = json!(crate::model::ModelRegistry::load(&agent_dir.join("models.json")).is_ok_and(|registry| registry.models().is_empty()));
    }
    if catalog { answer["catalog"] = json!(crate::attach::client::CATALOG_VERSION); }
    Ok(answer)
}

// A relative path can name a folder in the focused directory or in the host's home. Canonicalize
// on the host: the window need not have either directory mounted.
fn resolve_directory(typed: &str, base: &Path) -> Option<PathBuf> {
    let expanded = crate::tools::paths::expand_home(typed);
    [base.join(&expanded), crate::config::home().join(&expanded)].into_iter().find_map(|dir| dir.canonicalize().ok().filter(|dir| dir.is_dir()))
}

// Offer a screenful of matching folders, written as typed; show hidden folders only after a dot.
fn typed_folders(typed: &str, base: &Path, exact: bool) -> Vec<String> {
    const COMPLETIONS: usize = 40;
    let mut found: Vec<String> = exact.then(|| typed.to_string()).into_iter().collect();
    let (parents, start) = match typed.rsplit_once('/') {
        Some((parent, start)) => (vec![format!("{parent}/")], start),
        None => (vec![String::new(), "~/".to_string()], typed),
    };
    let start = start.to_lowercase();
    for parent in parents {
        let Some(dir) = resolve_directory(if parent.is_empty() { "." } else { &parent }, base) else { continue };
        let Ok(entries) = std::fs::read_dir(dir) else { continue };
        let mut names: Vec<_> = entries.flatten().filter(|entry| entry.path().is_dir()).filter_map(|entry| entry.file_name().into_string().ok())
            .filter(|name| name.to_lowercase().starts_with(&start) && (start.starts_with('.') || !name.starts_with('.'))).collect();
        names.sort_unstable();
        for name in names {
            let folder = format!("{parent}{name}");
            if !found.contains(&folder) { found.push(folder); }
            if found.len() >= COMPLETIONS { return found; }
        }
    }
    found
}

struct Listing<'a> {
    agent_dir: &'a Path,
    index: &'a mut Index,
    closed: HashMap<PathBuf, i64>,
    // The session each lane is one of ("all" only).
    owners: HashMap<PathBuf, PathBuf>,
}

impl Listing<'_> {
    // The rows for `scope`, asked from `cwd`, matching `query` when there's one, with a row for
    // each session in `also`.
    fn rows(&mut self, scope: Scope, cwd: &Path, query: Option<&str>, also: &HashSet<&str>) -> Vec<Row> {
        // A query that looks like a path (it has a `/`, or ends in .jsonl) names that file, from `cwd`.
        let named_file = query.filter(|query| query.contains('/') || query.ends_with(".jsonl")).map(|query| crate::tools::paths::canonical(&cwd.join(query)));
        let (mut rows, mut taken) = (Vec::new(), HashMap::<PathBuf, usize>::new());
        for (modified, path) in index::newest(index::files(self.agent_dir, false)) {
            let path = crate::tools::paths::canonical(&path);
            let Ok(header) = index::header(&path) else { continue };
            let project = Path::new(&header.cwd);
            let other = project != cwd;
            let closed = self.closed.contains_key(&path);
            // The sidebar lists every session that isn't closed, in every project: a window shows
            // all of them wherever it is. A closed one comes back when a message reopens it.
            let limit = match scope {
                Scope::Sidebar if closed => 0,
                Scope::Sidebar => usize::MAX,
                Scope::Resume if query.is_some() => usize::MAX,
                Scope::Resume if other => 0,
                Scope::Resume => PICKER_SESSIONS,
                Scope::All => usize::MAX,
                Scope::Projects => 1,
                Scope::Dirs => unreachable!("directory completion doesn't list sessions"),
            };
            let count = taken.get(project).copied().unwrap_or(0);
            if count >= limit { continue; }
            // A project offered or grouped from far must be there to start in; the homes in the
            // agent dir (the assistant's) aren't projects to start one in.
            if (scope == Scope::Projects || (scope == Scope::Sidebar && other)) && !project.is_dir() { continue; }
            if scope == Scope::Projects && project.starts_with(self.agent_dir) { continue; }
            let Some(row) = self.row(&path, modified, scope) else { continue };
            let matched = |query: &str| named_file.as_ref().map_or(row.id.starts_with(query) || row.title == query, |file| row.file == *file);
            if query.is_some_and(|query| !matched(query)) { continue; }
            taken.insert(project.to_path_buf(), count + 1);
            rows.push(row);
        }
        // A query's matches in the asker's project come first (an id or name there wins), newest
        // first in each.
        if query.is_some() { rows.sort_by_key(|row| row.cwd != cwd); }
        // The sessions the asker has open, wherever they'd fall.
        for id in also {
            if rows.iter().any(|row| row.id == *id) { continue; }
            let Ok(path) = crate::remote::session_by_id(self.agent_dir, id) else { continue };
            let modified = path.metadata().and_then(|metadata| metadata.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
            if let Some(row) = self.row(&path, modified, scope) { rows.push(row); }
        }
        if scope == Scope::Sidebar { self.agents(&mut rows); }
        rows
    }

    // The row of the session in `path`. None when it can't be read.
    fn row(&mut self, path: &Path, modified: SystemTime, scope: Scope) -> Option<Row> {
        self.row_with_status(path, modified, scope, crate::runtime::status(path))
    }

    fn row_with_status(&mut self, path: &Path, modified: SystemTime, scope: Scope, status: Option<Value>) -> Option<Row> {
        let closed = self.closed.contains_key(path);
        let summary = self.index.summary(path, modified, closed).ok()?;
        let model = self.index.metadata(path).ok().and_then(|metadata| metadata.0);
        let modified_ms = modified.duration_since(SystemTime::UNIX_EPOCH).ok().and_then(|age| i64::try_from(age.as_millis()).ok());
        let mut row = Row {
            id: summary.id, file: path.to_path_buf(), title: summary.title, project: summary.cwd.clone(), cwd: summary.cwd,
            model: model.map_or(String::new(), |(provider, id)| format!("{provider}/{id}")),
            running: status.is_some(), working: status.as_ref().is_some_and(|status| status["working"] == true), closed, modified_ms,
            agent_of: status.as_ref().and_then(|status| status["parent"].as_str().map(str::to_string)), job: status.as_ref().and_then(|status| status["job"].as_str().map(str::to_string)),
            ..Row::default()
        };
        if scope == Scope::All {
            row.parent = self.owners.get(path).cloned();
            if row.running || modified_ms.is_some_and(|at| crate::clock::now_ms() - at < RECENT_MS) { row.last = last_reply(path); }
        }
        Some(row)
    }

    // The runs going now that another session's command started. Their live status names the
    // parent and the job; on Linux the socket next to the journal saves asking every old file.
    fn agents(&mut self, rows: &mut Vec<Row>) {
        for file in index::files(self.agent_dir, true) {
            #[cfg(target_os = "linux")]
            if !crate::runtime::socket_path(&file).exists() { continue; }
            let file = crate::tools::paths::canonical(&file);
            if rows.iter().any(|row| row.file == file) { continue; }
            let Some(status) = crate::runtime::status(&file).filter(|status| status["parent"].is_string()) else { continue };
            let modified = file.metadata().and_then(|metadata| metadata.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
            if let Some(row) = self.row_with_status(&file, modified, Scope::Sidebar, Some(status)) { rows.push(row); }
        }
        for row in rows.iter_mut().filter(|row| row.agent_of.is_some()) {
            let model = row.model.rsplit('/').next().unwrap_or_default();
            row.title = format!("{} · {model}", row.job.as_deref().unwrap_or("agent"));
        }
    }
}

// The model the session in `file` runs on (provider/id), as the host's index has it.
pub fn model_of(agent_dir: &Path, file: &Path) -> Option<String> {
    let mut kept = INDEX.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (index, _) = kept.get_or_insert_with(|| (Index::open(agent_dir), Instant::now()));
    let (provider, id) = index.metadata(file).ok()?.0?;
    Some(format!("{provider}/{id}"))
}

// The session a command line names (-r, --session, --fork): a path (one with a `/`, or ending in
// .jsonl) is that file, from the asker's directory `cwd`; anything else is an id, an id's start or
// a session's name, the asker's project's sessions first (pi's resolveSessionPath; Claude Code
// resumes by name). Output: its file, or an error saying nothing matched.
pub fn find(agent_dir: &Path, cwd: Option<&str>, wanted: &str) -> Result<PathBuf, String> {
    let cwd = cwd.map_or_else(crate::config::home, crate::remote::home_path);
    if wanted.contains('/') || wanted.ends_with(".jsonl") {
        return crate::remote::session_file(agent_dir, &cwd.join(wanted).to_string_lossy());
    }
    let listed = list(agent_dir, &json!({"scope": "resume", "cwd": cwd, "query": wanted}))?;
    let first = listed["sessions"].as_array().and_then(|rows| rows.first()).and_then(|row| row["file"].as_str()).map(PathBuf::from);
    first.ok_or_else(|| format!("No session matches \"{wanted}\" (an id, the start of one, or a name)"))
}

// What the session in `file` said last: the first line of its last reply, whether its last line
// asks something, and how the turn ended ("stop", "error", "aborted", …). Only the file's end is
// read (TAIL_BYTES). None when no reply is there.
fn last_reply(file: &Path) -> Option<Value> {
    use std::io::{Read, Seek};
    let mut opened = std::fs::File::open(file).ok()?;
    let length = opened.metadata().ok()?.len();
    opened.seek(std::io::SeekFrom::Start(length.saturating_sub(TAIL_BYTES))).ok()?;
    let mut tail = Vec::new();
    opened.read_to_end(&mut tail).ok()?;
    let tail = String::from_utf8_lossy(&tail);
    tail.lines().rev().find_map(|line| {
        let entry: Value = serde_json::from_str(line).ok()?;
        let message = &entry["message"];
        if entry["type"] != "message" || message["role"] != "assistant" { return None; }
        let text: String = message["content"].as_array()?.iter().filter(|block| block["type"] == "text").filter_map(|block| block["text"].as_str()).collect::<Vec<_>>().join("\n");
        let lines: Vec<&str> = text.lines().map(str::trim).filter(|line| !line.is_empty()).collect();
        let first: String = lines.first().copied().unwrap_or_default().chars().take(LAST_CHARS).collect();
        Some(json!({"text": first, "asks": lines.last().is_some_and(|line| line.ends_with('?')), "stop": message["stopReason"], "at": message["timestamp"]}))
    })
}

// The git repositories under `dir`, down to REPOSITORY_DEPTH, by name; hidden folders skipped, and
// a repository's own folders not searched. Only folder names are read.
fn git_repositories(dir: &Path) -> Vec<PathBuf> {
    fn walk(dir: &Path, depth: usize, found: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        let entries: Vec<std::fs::DirEntry> = entries.flatten().collect();
        if entries.iter().any(|entry| entry.file_name() == ".git") {
            found.push(dir.to_path_buf());
            return;
        }
        if depth == 0 { return; }
        for entry in entries {
            let name = entry.file_name().to_string_lossy().into_owned();
            if entry.file_type().is_ok_and(|kind| kind.is_dir()) && !name.starts_with('.') && !NOT_PROJECTS.contains(&name.as_str()) {
                walk(&entry.path(), depth - 1, found);
            }
        }
    }
    let mut found = Vec::new();
    walk(dir, REPOSITORY_DEPTH, &mut found);
    found.sort();
    found
}
