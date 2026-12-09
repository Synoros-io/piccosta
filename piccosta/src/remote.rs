// `piccosta remote`: what another node reaches as piccosta.remote@1 or through legacy SSH
// (tui/remote.rs is that side), and what this machine's session host answers on its socket
// (service.rs) for its own windows: the same requests, the same code. `piccosta remote --json`
// relays any request to the host, marked as relayed; the host decides what it answers. One
// request line comes in on stdin (or the socket):
// - {"do": "attach", "id", "attach", "after"?, "had"?}: the session's attach stream
//   (attach.rs) on stdout, with the rest of stdin as its input: the session as text, its newest
//   page first, and the numbered runtime events after `after`. "scratch": 1 asks for scratch
//   metadata;
// - {"do": "list", "scope"?, "cwd"?, "query"?, "also"?}: this node's sessions, one row shape for
//   the sidebar, /resume, every session (the desktop's catalogue, also asked as "catalog": 1) and
//   /new's projects (listing.rs); "home" is this account's home, which the asker groups as its own `~`;
// - {"do": "new", "cwd", "model"?, "thinking"?, "use"?, "name"?, "team"?}: a new session in that
//   directory, written now so it can be attached to; its first message starts its first run;
// - {"do": "open", "file", "wake"?}: the session host runs it (service.rs open);
// - {"do": "clear", "file", "name"?}: the TUI's /clear of that session, done here: a new session
//   in its directory, on its model and level, takes its place (as the assistant, when it was), and
//   the one left is closed (named first when a name is given). The answer
//   is a new session's. An older piccosta answers that there's no such request;
// - {"do": "close", "file"}: the session's run stops and it's closed, as a window's /close of a
//   session does (attach/controls.rs close);
// - {"do": "models"}: the models this node can run and the one new sessions start on, for a
//   picker (attach/controls.rs models). An older piccosta answers that there's no such request;
// - optional "controls": 1 on an attach: the reader may send pictures and change the session
//   (attach/controls.rs).
// A file named here is checked to be one of this account's sessions before anything opens it,
// whoever sent the request. It all runs as the account that ran this command: a session's agent
// stays on this machine with its authority. A failed request is an error on stderr and exit 1, or
// with "errors": 1 (the socket's and an opted-in carrier's) an {"error"} line.

use crate::service::Caller;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt};

// A carrier has a 35-second allowance including local startup (costa/child.rs).
const CARRIER_WAIT: std::time::Duration = std::time::Duration::from_secs(35);
// The longest first line an answer has: a whole session list (a catalogue), the largest one-line
// answer; an attachment's first frame is a few dozen bytes.
const FIRST_LINE: u64 = crate::attach::client::LIST_REPLY;
// A full scratch edit is base64, plus its request fields. Attach inputs keep their own bound.
pub(crate) const MAX_REQUEST: u64 = (crate::scratchpad::MAX_BYTES as u64).div_ceil(3) * 4 + crate::attach::MAX_REQUEST;

// Relay the offered program's request and attachment to the account's host, whatever the request:
// the host decides what it answers. Each request is marked relayed, so the host knows it came from
// another machine through this program and never stops or restarts for it. The host sees this
// process as its socket peer; the JSON names no login or peer.
pub async fn serve() -> Result<(), String> {
    let deadline = tokio::time::Instant::now() + CARRIER_WAIT;
    // A carrier is allowed to keep stdin open while listening. A blocked Tokio stdin read
    // would pin the runtime at shutdown after the host closed its stream. Use a pipe fed by
    // an explicit stdin thread instead; the kernel bounds what it can read ahead.
    let (read, mut write) = std::io::pipe().map_err(|error| error.to_string())?;
    std::thread::Builder::new().name("remote stdin".into()).spawn(move || {
        let _ = std::io::copy(&mut std::io::stdin().lock(), &mut write);
    }).map_err(|error| error.to_string())?;
    let mut input = tokio::io::BufReader::new(crate::proc::pipe(read).map_err(|error| error.to_string())?);
    let mut line = String::new();
    tokio::time::timeout_at(deadline, (&mut input).take(MAX_REQUEST).read_line(&mut line)).await
        .map_err(|_| "no request in time".to_string())?.map_err(|error| error.to_string())?;
    if !line.ends_with('\n') { return Err("the request isn't one complete JSON line within the size limit".into()); }
    let mut request: Value = serde_json::from_str(&line).map_err(|error| format!("the request isn't one JSON line: {error}"))?;
    let mut output = tokio::io::stdout();
    if !request.is_object() { return Err("the request isn't a JSON object".into()); }
    request["relayed"] = true.into();
    let kind = request["do"].as_str().unwrap_or_default().to_string();
    let started = tokio::time::timeout_at(deadline, async {
        let socket = crate::service::connect().await?;
        let (read, mut write) = socket.into_split();
        write.write_all(format!("{request}\n").as_bytes()).await.map_err(|error| error.to_string())?;
        Ok((read, write))
    }).await.unwrap_or_else(|_| Err("the session host didn't take the request in time".into()));
    let (read, mut write) = match started {
        Ok(stream) => stream,
        Err(error) => return reply(&request, Err(error), &mut output).await,
    };
    // The host's first line whole, to tell an error (said on stderr with exit 1 to a caller from
    // before errors came as lines) from an answer or an attachment's first frame. Voice `/call`
    // waits up to READY_WAIT (60s) on the host, so give its first answer `CALL_WAIT` rather than
    // cutting it off at `CARRIER_WAIT` (35s).
    let mut replies = tokio::io::BufReader::new(read);
    let mut first = Vec::new();
    let reply_deadline = if kind == "call" {
        tokio::time::Instant::now() + crate::voice::CALL_WAIT
    } else {
        deadline
    };
    let start = tokio::time::timeout_at(reply_deadline, (&mut replies).take(FIRST_LINE).read_until(b'\n', &mut first)).await;
    let error = match start {
        Err(_) => Some("the session host didn't answer in time".into()),
        Ok(Err(error)) => Some(error.to_string()),
        Ok(Ok(_)) if first.is_empty() => Some("the session host ended without answering".into()),
        Ok(Ok(_)) if !first.ends_with(b"\n") => Some("the session host's answer was past the bound".into()),
        Ok(Ok(_)) => serde_json::from_slice::<Value>(&first).ok().and_then(|answer| answer["error"].as_str().map(str::to_owned)),
    };
    if let Some(error) = error { return reply(&request, Err(error), &mut output).await; }
    let upload = async {
        if kind == "attach" { tokio::io::copy(&mut input, &mut write).await?; }
        write.shutdown().await
    };
    let download = async {
        output.write_all(&first).await?;
        tokio::io::copy(&mut replies, &mut output).await?;
        output.flush().await
    };
    tokio::pin!(download);
    let result = tokio::select! {
        result = &mut download => result,
        result = upload => match result { Ok(()) => download.await, Err(error) => Err(error) },
    };
    result.map_err(|error| error.to_string())
}

// Answer one request: an attach's stream, or one JSON line, on `output`; `input` is the rest of
// what the asker sends (an attach's input). Output: Err for one that can't be answered, which with
// "errors": 1 has been said on `output` too.
pub async fn answer(request: &Value, input: impl AsyncBufRead + Unpin, mut output: impl AsyncWrite + Unpin, caller: Caller) -> Result<(), String> {
    let agent_dir = crate::config::agent_dir();
    let file = || requested(&agent_dir, request);
    let answered = match request["do"].as_str().unwrap_or_default() {
        "attach" => {
            let file = match file() {
                Ok(file) => file,
                Err(error) => return reply(request, Err(error), &mut output).await,
            };
            let scratch = request["scratch"].as_u64() == Some(crate::costa::scratch::VERSION);
            let controls = request["controls"].as_u64() == Some(crate::attach::controls::CONTROLS_VERSION);
            let args = serde_json::from_value(request["args"].clone()).unwrap_or_default();
            let after = serde_json::from_value(request["after"].clone()).ok();
            let had = request["had"]["first"].as_str().zip(request["had"]["last"].as_str()).map(|(first, last)| (first.to_string(), last.to_string()));
            let attached = crate::attach::attach(agent_dir, file, crate::attach::Asked { scratch, controls, caller, args, after, had }, input, &mut output).await;
            return match attached { Ok(()) => Ok(()), Err(error) => reply(request, Err(error), &mut output).await };
        }
        // Off the async threads: it reads the sessions folder and the index.
        "list" => {
            let (agent_dir, request) = (agent_dir.clone(), request.clone());
            tokio::task::spawn_blocking(move || crate::listing::list(&agent_dir, &request)).await.map_err(|error| error.to_string()).and_then(|listed| listed)
        }
        "new" if request.get("from").is_some() => fork(&agent_dir, request),
        "inspect" => {
            let (agent_dir, request) = (agent_dir.clone(), request.clone());
            tokio::task::spawn_blocking(move || requested(&agent_dir, &request).and_then(|file| crate::inspect::inspect(&agent_dir, &file, &request))).await.map_err(|error| error.to_string()).and_then(|inspected| inspected)
        }
        "new" => {
            let work = request["use"].as_str().filter(|kind| !kind.is_empty()).map(str::to_string);
            // --use: this host's scale picks the model and level a model named doesn't.
            let (model, thinking, note) = match (request["model"].as_str(), &work) {
                (None, Some(kind)) => crate::scale::pick(&agent_dir, kind)?,
                (model, _) => (model.map(str::to_string), None, None),
            };
            let thinking = request["thinking"].as_str().map(str::to_string).or(thinking);
            let made = new(&agent_dir, request["cwd"].as_str().unwrap_or("~"), model.as_deref(), thinking, work);
            made.and_then(|mut made| {
                let file = PathBuf::from(made["file"].as_str().unwrap_or_default());
                named(&agent_dir, &file, request)?;
                if let Some(note) = note { made["said"] = crate::scale::fell_back(&note, made["model"].as_str().unwrap_or_default()).into(); }
                Ok(made)
            })
        }
        "scratch" => {
            let request = request.clone();
            tokio::task::spawn_blocking(move || crate::scratchpad::answer(&agent_dir, &request)).await.map_err(|error| error.to_string()).and_then(|answer| answer)
        }
        // These wait on the session runtime off the async threads that serve other windows.
        "stop-session" => {
            let (agent_dir, request) = (agent_dir.clone(), request.clone());
            tokio::task::spawn_blocking(move || {
                let file = requested(&agent_dir, &request)?;
                let stopped = crate::runtime::end(&file, "stop");
                let running = stopped.is_some();
                stopped.transpose()?;
                Ok(json!({"said": if running { "Session stopped." } else { "Session isn't running." }}))
            }).await.map_err(|error| error.to_string()).and_then(|stopped| stopped)
        }
        "clear" => {
            let (agent_dir, request) = (agent_dir.clone(), request.clone());
            tokio::task::spawn_blocking(move || {
                let name = request["name"].as_str().map(str::trim).filter(|name| !name.is_empty());
                requested(&agent_dir, &request).and_then(|file| clear(&agent_dir, &file, name, caller))
            }).await.map_err(|error| error.to_string()).and_then(|cleared| cleared)
        }
        // Closed, and with "delete", its files moved to the trash (session.rs trash_session).
        "close" => {
            let (agent_dir, request) = (agent_dir.clone(), request.clone());
            tokio::task::spawn_blocking(move || {
                let file = requested(&agent_dir, &request)?;
                let closed = crate::attach::controls::act(&agent_dir, &file, &json!({"do": "close"}), caller, &[])?;
                if request["delete"] == true { crate::session::trash_session(&file)?; }
                Ok(closed)
            }).await.map_err(|error| error.to_string()).and_then(|closed| closed)
        }
        "reopen" => file().and_then(|file| crate::attach::controls::act(&agent_dir, &file, &json!({"do": "reopen"}), caller, &[])),
        "models" => crate::attach::controls::models(&agent_dir),
        // This host's own settings a window shows or changes: its model scale (with "set": a kind
        // of work and its models, first choice first; with "text64": the whole file a window
        // edited from "scale-file"), its subagent jobs, and its models (/models refresh, remove,
        // and add's probe and save, an Addition from model_add.rs each step).
        "host" => match request["what"].as_str().unwrap_or_default() {
            "scale-file" => crate::scale::write_out(&agent_dir).and_then(|path| std::fs::read_to_string(&path).map_err(|error| error.to_string()))
                .map(|text| json!({"revision": crate::attach::anchor_hash(text.as_bytes()), "text": text})),
            "scale" if request["text64"].is_string() => scale_written(&agent_dir, request),
            "models-refresh" => {
                let lines = crate::model::refresh_models(agent_dir.clone(), true).await;
                Ok(json!({"report": format!("The model lists, as each account serves them now:\n\n{}", lines.into_iter().map(|line| line.unwrap_or_else(|problem| problem)).collect::<Vec<_>>().join("\n"))}))
            }
            "models-remove" => crate::model_add::remove(&agent_dir, request["name"].as_str().unwrap_or_default()).await.map(|report| json!({"report": report})),
            "models-probe" => {
                let mut addition: crate::model_add::Addition = serde_json::from_value(request["addition"].clone()).map_err(|error| error.to_string())?;
                let probe = addition.probe(&agent_dir).await?;
                Ok(json!({"addition": addition, "keyNeeded": matches!(probe, crate::model_add::Probe::KeyNeeded)}))
            }
            "models-save" => {
                let addition: crate::model_add::Addition = serde_json::from_value(request["addition"].clone()).map_err(|error| error.to_string())?;
                addition.save(&agent_dir).await.map(|report| json!({"report": report}))
            }
            "scale" => match request["set"].as_array().map(|set| set.iter().filter_map(Value::as_str).map(str::to_string).collect::<Vec<_>>()) {
                Some(set) => match set.split_first() {
                    Some((name, models)) if !models.is_empty() => crate::scale::set_use(&agent_dir, name, models).map(|()| json!({"said": format!("{name} now runs on {}", models.join(", then "))})),
                    _ => Err("/scale <kind> <model[:level]> …: the models for that kind of work, first choice first".into()),
                },
                None => {
                    let problem = crate::scale::changes(&agent_dir).err().map_or(String::new(), |error| format!("\n\nIts file isn't valid, so it's left out: {error}"));
                    Ok(json!({"report": format!("The model scale: each kind of work, its models, and the subagent job of its name. It's one file, {} (/scale edit opens this machine's; /scale <kind> <model[:level]> … sets a kind's models).\n\n{}{problem}", crate::scale::path(&agent_dir).display(), crate::scale::describe(&agent_dir))}))
                }
            },
            "agents" => Ok(json!({"report": crate::tools::subagent::SubagentTool::load(&agent_dir, None).map_or_else(|| "No subagent jobs are enabled.".to_string(), |tool| tool.describe().join("\n"))})),
            other => Err(format!("no host setting \"{other}\"")),
        },
        // A user timer (/timer) or an alignment review (/align) of the session, set, listed or
        // cancelled here, where its check-ins fire (tools/checkin.rs user_timer): its report.
        "timer" => {
            let (agent_dir, request) = (agent_dir.clone(), request.clone());
            tokio::task::spawn_blocking(move || requested(&agent_dir, &request).and_then(|file| crate::tools::checkin::user_timer(&agent_dir, &file, request["arg"].as_str().unwrap_or_default(), request["review"] == true)))
                .await.map_err(|error| error.to_string()).and_then(|report| report).map(|report| json!({"report": report}))
        }
        // A voice call with the session (with "assistant": the assistant's), here where the voice
        // programs and the session run; with neither, the call ends. What it says when it's on.
        "call" => {
            let (agent_dir, request) = (agent_dir.clone(), request.clone());
            tokio::task::spawn_blocking(move || {
                let file = if request["assistant"] == true { crate::manager::session_file(&agent_dir).ok_or_else(|| "no assistant here".to_string()).map(Some) }
                    else if request.get("id").is_some() || request.get("file").is_some() { requested(&agent_dir, &request).map(Some) } else { Ok(None) };
                let file = file?;
                let options = crate::voice::CallOptions { hands_free: request["handsFree"] == true, no_filler: request["noFiller"] == true, fast: request["fast"] == true };
                crate::voice::set_call(&agent_dir, file.as_deref(), options).map_err(|error| error.to_string()).map(|warning| json!({"warning": warning}))
            }).await.map_err(|error| error.to_string()).and_then(|called| called)
        }
        other => Err(format!("no request \"{other}\"")),
    };
    reply(request, answered, &mut output).await
}

// The opted-in carrier forwards only stdout, so put errors there too. Legacy clients still
// get exactly their stderr diagnostic and exit status from main.
async fn reply(request: &Value, answer: Result<Value, String>, output: &mut (impl AsyncWrite + Unpin)) -> Result<(), String> {
    let line = match &answer {
        Err(error) if request["errors"].as_u64() == Some(1) => json!({"error": error}),
        Err(_) => return answer.map(drop),
        Ok(value) => value.clone(),
    };
    output.write_all(format!("{line}\n").as_bytes()).await.map_err(|error| error.to_string())?;
    let _ = output.flush().await;
    answer.map(drop)
}

// The scale a window edited (/scale edit): written when the file is still what the window read
// (its revision), then checked as the scale is read; one that isn't valid stays, left out.
fn scale_written(agent_dir: &Path, request: &Value) -> Result<Value, String> {
    use base64::{Engine, engine::general_purpose::STANDARD};
    let text = STANDARD.decode(request["text64"].as_str().unwrap_or_default()).map_err(|error| error.to_string())?;
    let path = crate::scale::path(agent_dir);
    let current = std::fs::read(&path).unwrap_or_default();
    if request["revision"].as_str() != Some(crate::attach::anchor_hash(&current).as_str()) {
        return Err("The scale changed since this edit opened; nothing was replaced.".into());
    }
    crate::tools::paths::replace(&path, &text).map_err(|error| error.to_string())?;
    Ok(json!({"said": match crate::scale::changes(agent_dir) {
        Ok(_) => format!("{} saved; new sessions and subagents use it", path.display()),
        Err(error) => format!("Not valid, so it's left out: {error}"),
    }}))
}

// A new session's name and team, as a window's /new --name and --pair set them, written into it
// before anything runs it.
fn named(agent_dir: &Path, file: &Path, request: &Value) -> Result<(), String> {
    if let Some(name) = request["name"].as_str().map(str::trim).filter(|name| !name.is_empty()) {
        crate::attach::controls::act(agent_dir, file, &json!({"do": "setting", "name": "name", "value": name}), Caller::Host, &[])?;
    }
    if let Ok(team) = serde_json::from_value::<crate::host::Team>(request["team"].clone()) {
        let registry = crate::model::ModelRegistry::load(&agent_dir.join("models.json"))?;
        if let Some(recorded) = crate::runtime::when_idle(file, |session| crate::host::record_team(&registry, session, &team).map(drop))? { recorded?; }
    }
    Ok(())
}

// A session file of this account's, as the asker named it: links resolved, a .jsonl file directly
// in one of the agent dir's sessions folders or in a subagents folder in one, which is where
// session::index::files finds sessions (its subagents too, since a reader here shows a session's
// agents as it shows the session). Nothing else the account can read, the copies of other nodes'
// sessions under remote/ included, where a message would start a run on a copy.
pub fn session_file(agent_dir: &Path, named: &str) -> Result<PathBuf, String> {
    let refused = || format!("{named} isn't one of this account's sessions");
    let file = Path::new(named).canonicalize().map_err(|error| format!("{named}: {error}"))?;
    let sessions = agent_dir.join("sessions").canonicalize().map_err(|_| refused())?;
    let folder = file.parent().ok_or_else(refused)?;
    let folder = if folder.file_name() == Some("subagents".as_ref()) { folder.parent().ok_or_else(refused)? } else { folder };
    if folder.parent() != Some(sessions.as_path()) || file.extension() != Some("jsonl".as_ref()) || !file.is_file() { return Err(refused()); }
    Ok(file)
}

// The session a request names: by its id; a reader from before ids names its file.
pub(crate) fn requested(agent_dir: &Path, request: &Value) -> Result<PathBuf, String> {
    match request["id"].as_str().filter(|id| !id.is_empty()) {
        Some(id) => session_by_id(agent_dir, id),
        None => session_file(agent_dir, request["file"].as_str().unwrap_or_default()),
    }
}

// A directory as an asker names it on this machine: ~ is this account's home, which the asker
// can't know.
pub(crate) fn home_path(typed: &str) -> PathBuf {
    match typed.strip_prefix('~') { Some(rest) => crate::config::home().join(rest.trim_start_matches('/')), None => PathBuf::from(typed) }
}

// The session whose id is `id`, among those session::index::files finds (its subagents too), then
// checked as session_file checks a named one. The sidebar uses the header's id, which may not
// match the name on disk.
pub fn session_by_id(agent_dir: &Path, id: &str) -> Result<PathBuf, String> {
    // A UUID's text is 36 characters.
    const ID_CHARS: usize = 36;
    if id.len() > ID_CHARS || !id.bytes().all(|byte| byte.is_ascii_hexdigit() || byte == b'-') { return Err(format!("{id} isn't a session's id")); }
    use crate::session::index;
    let (found, _) = index::exact(&index::files(agent_dir, true), id, None).ok_or_else(|| format!("no session {id} on this machine"))?;
    session_file(agent_dir, &found.to_string_lossy())
}

// A new session in `cwd` (~ is this account's home, which the asker can't know), on `model` when
// one is named, else on what this node's own settings name (defaultModel, defaultThinkingLevel;
// the directory's project settings included), recorded in it now with its level: its reader sees
// the model before the first message, and its first run opens on exactly that (attach.rs send).
// Written whole now, as a lane a session starts is. `thinking` is the level to record when the
// asker has one (a cleared session's), and `work` the kind of work it's for (--use, manager.rs
// set_work), when it's for one.
fn new(agent_dir: &Path, cwd: &str, model: Option<&str>, thinking: Option<String>, work: Option<String>) -> Result<Value, String> {
    use crate::session::SessionEntry;
    let dir = home_path(cwd).canonicalize().map_err(|error| format!("{cwd}: {error}"))?;
    if !dir.is_dir() { return Err(format!("{cwd} isn't a directory")); }
    let settings = crate::config::Settings::load(agent_dir, Some(&dir));
    let named = model.map(str::to_string).or_else(|| settings.default_model()).ok_or("no model: name one with --model, or set defaultModel in this node's settings")?;
    // provider/id as given; a bare id is looked up among the models this node's accounts serve.
    let registry = crate::model::ModelRegistry::load(&agent_dir.join("models.json"));
    let (provider, id) = match named.split_once('/') {
        Some((provider, id)) => (provider.to_string(), id.to_string()),
        None => {
            let found = registry.as_ref().map_err(String::clone)?.resolve(&named)?;
            (found.provider.clone(), found.id.clone())
        }
    };
    let interactive_only = registry.is_ok_and(|registry| registry.resolve(&format!("{provider}/{id}")).is_ok_and(|model| model.interactive_only));
    if work.is_some() && interactive_only { return Err("interactive-only providers cannot run work from the scale (--use); pick another model first".into()); }
    let mut session = crate::session::Session::create(&dir, Some(&crate::session::default_session_dir(agent_dir, &dir)));
    session.persist_now().map_err(|error| error.to_string())?;
    let written = |result: std::io::Result<String>| result.map(drop).map_err(|error| error.to_string());
    let full = format!("{provider}/{id}");
    written(session.append(SessionEntry::ModelChange { base: session.next_base(), provider, model_id: id }))?;
    written(session.append(SessionEntry::ThinkingLevelChange { base: session.next_base(), thinking_level: thinking.unwrap_or_else(|| settings.default_thinking_level()) }))?;
    if let Some(kind) = &work { written(crate::manager::set_work(&mut session, kind))?; }
    Ok(json!({"file": session.file(), "cwd": dir, "model": full}))
}

// A copy of a session up to just before the entry "before" names (null: its start; none: its
// end), in the copied session's directory: what /fork, /branch and /rewind make. "from" is its id,
// or, from a command line's --fork, an id's start or a name (the asker's project first). Named as
// "name" says. A copy with no conversation in it isn't written: the answer then has no file, and
// the asker starts a new session instead.
fn fork(agent_dir: &Path, request: &Value) -> Result<Value, String> {
    let from = request["from"].as_str().unwrap_or_default();
    let source = session_by_id(agent_dir, from).or_else(|_| crate::listing::find(agent_dir, request["cwd"].as_str(), from))?;
    let source = crate::session::Session::open(&source, source.parent().unwrap_or(Path::new("/"))).map_err(|error| error.to_string())?;
    let leaf = match request.get("before") { Some(before) => before.as_str().map(str::to_string), None => source.leaf_id().map(str::to_string) };
    let cwd = PathBuf::from(&source.header().cwd);
    let mut copy = source.branch(leaf.as_deref(), &crate::session::default_session_dir(agent_dir, &cwd)).map_err(|error| error.to_string())?;
    let file = copy.file().filter(|file| file.exists()).map(Path::to_path_buf);
    // --fork with --use: the copy goes on the model and level the scale picks, for that work.
    if let (Some(kind), Some(_)) = (request["use"].as_str().filter(|kind| !kind.is_empty()), &file) {
        use crate::session::SessionEntry;
        let written = |result: std::io::Result<String>| result.map(drop).map_err(|error| error.to_string());
        let (model, level, _) = crate::scale::pick(agent_dir, kind)?;
        if let Some((provider, model_id)) = model.as_deref().and_then(|model| model.split_once('/')) { written(copy.append(SessionEntry::ModelChange { base: copy.next_base(), provider: provider.into(), model_id: model_id.into() }))?; }
        if let Some(thinking_level) = level { written(copy.append(SessionEntry::ThinkingLevelChange { base: copy.next_base(), thinking_level }))?; }
        written(crate::manager::set_work(&mut copy, kind))?;
    }
    if let Some(file) = &file { named(agent_dir, file, request)?; }
    Ok(json!({"file": file, "cwd": cwd}))
}

// /clear, asked from another node, as the TUI does it for a session of its own: a new session in
// the same directory takes the place of the one in `file`, on its model and level, and as the
// assistant when it was. Stop and close the old session first, then read its final settings and
// name it if asked. Its history stays on disk. Output: the new session, as "new" answers.
fn clear(agent_dir: &Path, file: &Path, name: Option<&str>, caller: Caller) -> Result<Value, String> {
    crate::attach::controls::act(agent_dir, file, &json!({"do": "close"}), caller, &[])?;
    let made = (|| {
        let left = crate::session::Session::read(file).map_err(|error| error.to_string())?;
        let (model, thinking) = left.state();
        let model = model.map(|(provider, id)| format!("{provider}/{id}"));
        if let Some(name) = name {
            crate::attach::controls::act(agent_dir, file, &json!({"do": "setting", "name": "name", "value": name}), caller, &[])?;
        }
        new(agent_dir, &left.header().cwd, model.as_deref(), Some(thinking), None)
    })().inspect_err(|_| crate::session::set_closed(agent_dir, file, false))?;
    // The assistant's successor is the assistant.
    let assistant = crate::manager::session_file(agent_dir).is_some_and(|assistant| crate::tools::paths::canonical(&assistant) == crate::tools::paths::canonical(file));
    if assistant && let Some(successor) = made["file"].as_str() { crate::manager::set_assistant(agent_dir, Path::new(successor)).map_err(|error| error.to_string())?; }
    Ok(made)
}
