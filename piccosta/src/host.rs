// Opening sessions to run, for every frontend: print and json mode open one, the terminal UI
// keeps several live at once. A session is a file plus the agent that runs it; what an agent runs
// with (model, prompt sections, tools, settings) is resolved here the same way for all of them.

use crate::agent::{Agent, AgentConfig, EventSink};
use crate::message::AgentMessage;
use crate::model::{Model, ModelRegistry};
use crate::session::Session;
use crate::tools::ToolShared;
use crate::{auth, config, prompt, session, tools};
use indexmap::IndexMap;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::Arc;

// The pi release piccosta is based on and speaks the protocols of (session files, json and rpc
// mode).
pub const PI_VERSION: &str = "1.4.0";
// How many characters of a session's first prompt make its title in a list.
pub const TITLE_CHARS: usize = 80;

// Where piccosta runs: the directory, the agent dir and its settings, and this directory's
// session folder.
pub struct Host {
    pub cwd: PathBuf,
    pub agent_dir: PathBuf,
    pub settings: config::Settings,
    pub session_dir: PathBuf,
    // Whether AGENTS.md and CLAUDE.md go into the prompt (--no-context-files turns them off).
    pub context_files: bool,
    // Whether the model gets piccosta's tools (--no-tools turns them off), and which (--tools).
    pub tools: bool,
    pub tool_names: Option<Vec<String>>,
    pub exclude_tools: Vec<String>,
    // --append-system-prompt's text, in place of the agent dir's APPEND_SYSTEM.md.
    pub append_prompt: Option<String>,
    // --yolo: no approvals, whatever the frontend asks for.
    pub yolo: bool,
    // The session host opened this session for an agent's command (service.rs who_asks), not the
    // person: the same as this process having been started by one (manager::started_by_agent).
    pub agent_caller: bool,
}

// The models a session works with besides its own (provider/id, in the order they speak after
// it), and how. A pair answers back and forth in the one chat until every model says it's done or
// the round limit, then the user speaks; a trio is the session's model answering, the other
// checking that once, then the user.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Team {
    pub models: Vec<String>,
    pub pair: bool,
}

// The note that opens each model's turn with a team: what the model reads, and in the conversation
// one line saying whose turn it is.
pub const PAIR_TYPE: &str = "piccosta-pair";
// The session entry that records the team, so a reopened session still works with it.
pub const PAIR_SETTING: &str = "piccosta-pair-partner";
// How many rounds (every model speaking once) a pair goes before it's the user's turn without
// the models agreeing it's done; `pairRounds` in settings changes it. Jack: a pair
// "runs them until they reach a goal", so this is only a bound on two models that never agree,
// not how long a pair is meant to last. Ten is a guess, not measured; it was three until
// 2026-11-20, which with the old one-sided done line ended pairs after a turn or two.
const PAIR_ROUNDS: u64 = 10;
// What a model in a pair ends its reply with, alone on the last line, when the work is done and it
// has nothing to add. A line of its own is easy to ask for and to find, unlike a phrase in prose;
// the brackets keep a plain closing "Done." from ending it by accident. One model's done line
// doesn't end the pair: the other answers it first, and the pair ends when they all have said it,
// one after the other.
const DONE_LINE: &str = "[done]";

// The team a session last recorded (none when it works alone). Recordings before pairs answered
// back and forth (one `partner`, or a list of `partners` without `pair`) open as trios.
pub fn team(session: &Session) -> Team {
    let recorded = session.path_to_leaf().into_iter().rev().find_map(|entry| match entry {
        session::SessionEntry::Custom { custom_type, data, .. } if custom_type == PAIR_SETTING => Some(data.clone().unwrap_or_default()),
        _ => None,
    });
    let Some(recorded) = recorded else { return Team::default() };
    let models = match (recorded.get("partners").and_then(Value::as_array), recorded.get("partner").and_then(Value::as_str)) {
        (Some(list), _) => list.iter().filter_map(Value::as_str).map(str::to_string).collect(),
        (None, Some(one)) => vec![one.to_string()],
        _ => Vec::new(),
    };
    Team { models, pair: recorded.get("pair").and_then(Value::as_bool).unwrap_or(false) }
}

// Record a session's team, each model by its full provider/id so any model the registry has can
// join, whichever provider it's on. Output: the team as recorded.
pub fn record_team(registry: &ModelRegistry, session: &mut Session, team: &Team) -> Result<Team, String> {
    let models = team.models.iter().map(|name| registry.resolve(name).map(|model| format!("{}/{}", model.provider, model.id))).collect::<Result<Vec<_>, _>>()?;
    let data = serde_json::json!({ "partners": models, "pair": team.pair });
    session.append_custom(PAIR_SETTING, Some(data)).map_err(|error| format!("could not write the session: {error}"))?;
    Ok(Team { models, pair: team.pair })
}

// The note opening turn `turn` of an exchange: turn 0 is the session model's answer to the user's
// message, each turn after is the next speaker's reply to the one before. `speakers` are the
// session's model then its team's; `last` says the user speaks after this turn. It tells the model
// who it's working with, what this turn is for, and how the exchange ends.
fn team_note(team: &Team, speakers: &[String], turn: usize, rounds: u64, last: bool) -> crate::message::CustomMessage {
    let speaker = &speakers[turn % speakers.len()];
    let previous = turn.checked_sub(1).map(|before| speakers[before % speakers.len()].clone());
    let others: Vec<&str> = speakers.iter().map(String::as_str).filter(|other| other != speaker).collect();
    let next = if last { "the user" } else { &speakers[(turn + 1) % speakers.len()] };
    let (kind, how, check) = if team.pair {
        let how = format!("You take turns in this chat, back and forth, without waiting for the user. When the work is done and you have nothing to add, end your reply with a line that says only {DONE_LINE}. It goes back to the user once each of you has ended a reply that way, one after the other, or after {rounds} rounds each; if the other ends with {DONE_LINE} and you don't agree, carry on with the work and leave the line out.");
        ("pair", how, "Respond to it: check it against what the user asked, fix what is wrong, finish or build on what was left, and say plainly what you changed.")
    } else {
        ("trio", "One of you answers the user, the other checks that answer, then the user speaks.".to_string(), "Check the work against what the user asked: verify what it claims, fix what is wrong, finish what was left undone, and say plainly what you changed, or that it holds up.")
    };
    let task = match &previous {
        Some(previous) => format!("{previous} has just replied above. {check}"),
        None => "Answer the user's message below.".to_string(),
    };
    let text = format!("{speaker}: you're in a {kind} with {}, and the user reads you all. {how} {task} Then stop; {next} speaks next.", others.join(" and "));
    let details = serde_json::json!({ "mode": kind, "speaker": speaker, "after": previous });
    crate::message::CustomMessage { custom_type: PAIR_TYPE.into(), origin: crate::message::InputOrigin::Harness { name: PAIR_TYPE.into() }, content: crate::message::TextOrBlocks::Text(text), display: true, details: Some(details), timestamp: crate::clock::now_ms(), steer_id: None }
}

// Whether a reply's last line is the done line, give or take markdown around it.
fn ends_done(reply: &crate::message::AssistantMessage) -> bool {
    let text: String = reply.content.iter().filter_map(|block| if let crate::message::Content::Text { text, .. } = block { Some(text.as_str()) } else { None }).collect();
    let last_line = text.lines().rev().map(|line| line.trim_matches(|character: char| character.is_whitespace() || "*_`.".contains(character))).find(|line| !line.is_empty());
    last_line.is_some_and(|line| line.eq_ignore_ascii_case(DONE_LINE))
}

// Whether an exchange stops before the next turn: the last reply failed or was stopped, or (in a
// pair of `pair_of` models) each model's latest reply in this exchange ends with the done line.
// One model saying it's done isn't enough: on 2026-11-20 a checker's done line ended a pair
// before the first model had read what the checker changed.
//
// Input: the session, and for a pair how many models speak in it (None for a trio).
// Assumes each turn of an exchange opens with a pair note, the first one with no `after`.
fn exchange_over(session: &Session, pair_of: Option<usize>) -> bool {
    let path = session.path_to_leaf();
    let last_reply = path.iter().rev().find_map(|entry| match entry {
        session::SessionEntry::Message { message: AgentMessage::Assistant(reply), .. } => Some(reply),
        _ => None,
    });
    let Some(reply) = last_reply else { return true };
    if matches!(reply.stop_reason, crate::message::StopReason::Error | crate::message::StopReason::Aborted) {
        return true;
    }
    let Some(models) = pair_of else { return false };
    // Walk back turn by turn. A turn's closing reply is the last assistant message after its
    // note (the ones before it in the turn stopped to call tools), so going backwards it's the
    // first one met before the note.
    let mut closing_replies = 0;
    let mut turn_has_reply = false;
    for entry in path.iter().rev() {
        match entry {
            session::SessionEntry::Message { message: AgentMessage::Assistant(reply), .. } if !turn_has_reply => {
                if !ends_done(reply) { return false; }
                turn_has_reply = true;
                closing_replies += 1;
                if closing_replies == models { return true; }
            }
            session::SessionEntry::CustomMessage { custom_type, details, .. } if custom_type == PAIR_TYPE => {
                // The note without `after` opened this exchange; replies before it belong to an
                // earlier one and say nothing about this work.
                if details.as_ref().and_then(|details| details.get("after")).is_none_or(Value::is_null) { return false; }
                turn_has_reply = false;
            }
            _ => {}
        }
    }
    false
}

// A session file as a list shows it.
#[derive(Clone)]
pub struct SessionSummary {
    pub path: PathBuf,
    pub id: String,
    pub cwd: PathBuf,
    pub title: String,
    pub modified: std::time::SystemTime,
    // Someone said it's done (session.rs, closed sessions).
    pub closed: bool,
}

// Opening does the disk reads, claiming and prompt preparation before the thread-local agent
// is made. The TUI can prepare an automatic wake on its worker without blocking input.
pub(crate) struct Prepared {
    pub session: Session,
    config: AgentConfig,
    plugins: Option<tools::plugin::Discovery>,
}

impl Prepared {
    pub fn finish(self, emit: EventSink) -> Result<(Agent, Arc<ToolShared>), String> {
        let shared = self.config.tool_shared.clone();
        let mut agent = Agent::new(self.session, self.config, emit).map_err(|error| format!("could not write the session: {error}"))?;
        agent.pending_plugins = self.plugins;
        Ok((agent, shared))
    }
}

impl Host {
    pub fn load() -> Host {
        Host::at(std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/")))
    }

    // The host for a directory other than the process's own (an ACP client names one per session).
    pub fn at(cwd: PathBuf) -> Host {
        let agent_dir = config::agent_dir();
        let settings = config::Settings::load(&agent_dir, Some(&cwd));
        let session_dir = session::default_session_dir(&agent_dir, &cwd);
        let yolo = settings.get("yolo").and_then(serde_json::Value::as_bool).unwrap_or(false);
        Host { cwd, agent_dir, settings, session_dir, context_files: true, tools: true, tool_names: None, exclude_tools: Vec::new(), append_prompt: None, yolo, agent_caller: false }
    }

    // The host as a command line sets it up: --no-context-files, --no-tools, --tools,
    // --session-dir, --append-system-prompt (each one a file's contents when it names a file, as
    // pi's resolvePromptInput reads it, else the text itself).
    pub fn for_args(args: &crate::cli::Args) -> Host {
        Host::for_args_at(args, std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/")))
    }

    // The same for another directory (an ACP session's).
    pub fn for_args_at(args: &crate::cli::Args, cwd: PathBuf) -> Host {
        let host = Host::at(cwd);
        let session_dir = args.session_dir.as_ref().map(PathBuf::from).unwrap_or(host.session_dir);
        let read = |input: &String| std::fs::read_to_string(input).map(|text| text.trim_start_matches('\u{feff}').to_string()).unwrap_or_else(|_| input.clone());
        let append_prompt = (!args.append_prompt.is_empty()).then(|| args.append_prompt.iter().map(read).collect::<Vec<_>>().join("\n\n"));
        Host { context_files: !args.no_context_files, tools: !args.no_tools, tool_names: args.tools.clone(), exclude_tools: args.exclude_tools.clone(), append_prompt, session_dir, yolo: args.yolo || host.yolo, ..host }
    }

    pub fn registry(&self) -> Result<ModelRegistry, String> {
        ModelRegistry::load(&self.agent_dir.join("models.json"))
    }

    pub fn show_settings_errors(&self) {
        for error in &self.settings.load_errors {
            eprintln!("Warning: Invalid settings file {error}");
        }
    }

    // The models whose provider has a credential (pi's getAvailableSnapshot), in the registry's order.
    // A kept list still serves through a failed login check, but never through an explicit logout.
    pub async fn usable_models(&self) -> Result<Vec<Model>, String> {
        let registry = self.registry()?;
        let paths = auth::CredentialPaths::from_environment(&self.agent_dir);
        let mut usable: std::collections::HashMap<String, bool> = std::collections::HashMap::new();
        let mut models = Vec::new();
        for model in registry.models() {
            if !usable.contains_key(&model.provider) {
                let config = registry.provider_config(&model.provider);
                let found = match auth::credential_for(&model.provider, config, &paths).await {
                    Ok(_) => true,
                    Err(error) => !error.starts_with(auth::NO_CREDENTIAL) && !crate::model::listed(&self.agent_dir, &model.provider, config).is_empty(),
                };
                usable.insert(model.provider.clone(), found);
            }
            if usable[&model.provider] {
                models.push(model.clone());
            }
        }
        Ok(models)
    }

    // A session by path, this directory's latest (`latest`), or a new one, kept in memory only
    // when `persist` is false.
    pub fn session(&self, path: Option<&Path>, latest: bool, persist: bool) -> Result<Session, String> {
        let latest = if latest {
            session::index::newest(session::index::in_folder(&self.session_dir)).into_iter().find_map(|(_, path)| session::index::header(&path).ok().filter(|header| Path::new(&header.cwd) == self.cwd).map(|_| path))
        } else { None };
        match path.map(Path::to_path_buf).or(latest) {
            Some(path) => Session::open(&path, &self.cwd).map_err(|error| error.to_string()),
            None => Ok(Session::create(&self.cwd, persist.then_some(self.session_dir.as_path()))),
        }
    }

    // Up to `limit` of this directory's sessions, newest first: files whose header names this cwd
    // (pi's continueRecent), each titled by its name or its first prompt. Files are opened newest
    // first and only until the limit is met.
    pub fn sessions(&self, limit: usize) -> Vec<SessionSummary> {
        indexed_sessions(&self.agent_dir, session::index::in_folder(&self.session_dir), Some(&self.cwd), limit)
    }

    // The opening session a command line asks for: a new one in memory only (--no-session wins,
    // as in pi), a fork of one (--fork), one named (--session, --resume), this directory's latest
    // (-c), or a new one. `--resume` with no name is the TUI's picker, so it opens a new one here.
    pub fn opening(&self, args: &crate::cli::Args) -> Result<Session, String> {
        let mut session = if args.no_session {
            Session::create(&self.cwd, None)
        } else if let Some(source) = &args.fork {
            let source = Session::open(&self.find_session(source)?, &self.cwd).map_err(|error| error.to_string())?;
            let leaf = source.leaf_id().map(str::to_string);
            source.branch(leaf.as_deref(), &self.session_dir).map_err(|error| error.to_string())?
        } else {
            let named = args.session.iter().chain(args.resume.iter().filter(|name| !name.is_empty())).next();
            if let Some(path) = named.map(|name| self.find_session(name)).transpose()? {
                let parent = std::env::var_os(tools::subagent::CHILD_ENV).and_then(|_| std::env::var(tools::subagent::PARENT_FILE_ENV).ok());
                Session::open_with_parent(&path, &self.cwd, parent).map_err(|error| error.to_string())?
            } else {
                self.session(None, args.continue_recent, true)?
            }
        };
        // The kind must be recorded before tools and prompt are built, in every frontend.
        let child = std::env::var(tools::subagent::CHILD_ENV).ok().filter(|_| session.entries().is_empty());
        if let Some(kind) = args.use_scale.as_ref().or(child.as_ref()) {
            crate::manager::set_work(&mut session, kind).map_err(|error| error.to_string())?;
        }
        Ok(session)
    }

    // A session named on the command line. One that looks like a path (it has a `/` or ends in
    // .jsonl) is that file, made on first message when it doesn't exist yet. Anything else is an
    // id, an id's start or a session's name: this directory's sessions first, then every
    // project's (pi's resolveSessionPath; Claude Code resumes by name). Output: the file, or an
    // error saying nothing matched.
    pub fn find_session(&self, wanted: &str) -> Result<PathBuf, String> {
        if wanted.contains('/') || wanted.ends_with(".jsonl") {
            return Ok(self.cwd.join(wanted));
        }
        let mut index = session::index::Index::open(&self.agent_dir);
        // Host resolution deliberately differs from the manager: newest matching local session
        // first, even if another project's session has an exact id or a newer name match.
        for (files, local) in [(session::index::in_folder(&self.session_dir), true), (session::index::files(&self.agent_dir, false), false)] {
            for (modified, path) in session::index::newest(files) {
                let Ok(header) = session::index::header(&path) else { continue };
                if local && Path::new(&header.cwd) != self.cwd { continue; }
                if header.id.starts_with(wanted) || index.summary(&path, modified, false).is_ok_and(|summary| summary.title == wanted) {
                    index.save();
                    return Ok(path);
                }
            }
        }
        index.save();
        Err(format!("No session matches \"{wanted}\" (an id, the start of one, or a name)"))
    }

    // The model's tools: the built-in ones and, but in a subagent (which can't hand its task on),
    // the subagent tool (in a lane, with the jobs the session that started it granted), `sessions`
    // and `ledger` (manager.rs tools); cut to --tools when given.
    // A session that can hand work on leaves the tools a kind of work owns to that kind's job, so
    // searching (say) runs on the scale's search models; a subagent keeps them all, since it has no
    // one to hand them to. --tools naming one keeps it. A session started for a kind of work (a
    // subagent's job among them) gets exactly the tools its kind lists, owned or not, else all of
    // them. A read-only kind can't edit or write outside its commands' sandbox, or use `sessions`
    // to start work outside it. --exclude-tools still takes any away.
    fn tool_list(&self, session: &Session, plugins: Option<Vec<Arc<dyn tools::Tool>>>) -> Result<Vec<Arc<dyn tools::Tool>>, String> {
        let cwd = Path::new(&session.header().cwd);
        let (work_tools, work_read_only) = self.work(session);
        if !self.tools {
            return Ok(Vec::new());
        }
        let mut list = tools::builtin();
        let child = std::env::var_os(tools::subagent::CHILD_ENV).is_some();
        if child { list.retain(|tool| tool.name() != tools::say::NAME); }
        let granted = crate::manager::granted(session);
        let subagents = (!child).then(|| tools::subagent::SubagentTool::load(&self.agent_dir, granted.as_deref())).flatten();
        let owned: Vec<String> = match (&subagents, crate::manager::work(session)) {
            (Some(_), None) => crate::scale::owned(&self.agent_dir).into_iter().filter(|(_, kind)| granted.as_ref().is_none_or(|jobs| jobs.contains(kind))).map(|(tool, _)| tool).collect(),
            _ => Vec::new(),
        };
        list.extend(subagents.map(|tool| Arc::new(tool) as Arc<dyn tools::Tool>));
        if !child { list.extend(crate::manager::tools(&self.agent_dir, &self.settings, cwd)); }
        let Some(plugins) = plugins else { return Ok(list) };
        list.extend(plugins);
        for name in self.tool_names.iter().flatten().chain(&self.exclude_tools) {
            if !list.iter().any(|tool| tool.name() == name) {
                let known: Vec<_> = list.iter().map(|tool| tool.name()).collect();
                return Err(format!("Unknown tool \"{name}\". Tools available in this session: {}", known.join(", ")));
            }
        }
        let named = |tool: &Arc<dyn tools::Tool>| self.tool_names.as_ref().is_some_and(|names| names.iter().any(|name| name == tool.name()));
        let wanted = |tool: &Arc<dyn tools::Tool>| match &work_tools {
            // A kind's list keeps checkin and explicitly granted subagents, and --tools can
            // narrow it further.
            Some(names) => (tool.name() == "checkin" || (granted.is_some() && tool.name() == tools::subagent::NAME) || names.iter().any(|name| name == tool.name())) && (self.tool_names.is_none() || named(tool)),
            None => (self.tool_names.is_none() && !owned.iter().any(|name| name == tool.name())) || named(tool),
        };
        let outside_sandbox = |tool: &Arc<dyn tools::Tool>| work_read_only && matches!(tool.name(), "edit" | "write" | "sessions");
        let editable_context = self.settings.context().editable;
        Ok(list.into_iter().filter(|tool| wanted(tool) && !outside_sandbox(tool) && (editable_context || tool.name() != tools::context::NAME) && !self.exclude_tools.iter().any(|name| name == tool.name())).collect())
    }

    // The kind of work a session was started for (the sessions tool's `use`, manager.rs work): its
    // tools (None for all) and whether it's read-only. A session started for none gets (None,
    // false); one whose kind has since left the scale is read-only, so it doesn't gain rights.
    fn work(&self, session: &Session) -> (Option<Vec<String>>, bool) {
        let Some(kind) = crate::manager::work(session) else { return (None, false) };
        let Some(entry) = crate::scale::job(&self.agent_dir, &kind) else { return (None, true) };
        let tools: Vec<String> = entry.get("tools").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).map(str::to_string).collect();
        (Some(tools).filter(|tools| !tools.is_empty()), entry.get("readOnly").and_then(Value::as_bool) == Some(true))
    }

    // The prompt sections for a model (its constitution can differ by model). The instructions the
    // session holds stand in when a context file can't be read (prompt::sections).
    pub fn sections(&self, model: &Model, session: &Session, tool_list: &[Arc<dyn tools::Tool>], shared: &ToolShared) -> Result<IndexMap<String, String>, String> {
        let cwd = Path::new(&session.header().cwd);
        let messages = crate::message::to_model_messages(&session.context().messages, session.header().notice_token.as_deref());
        let held_context = crate::provider::transcript::current_system_message(&messages).and_then(|system| system.sections?.shift_remove("project_context")?);
        let constitution = prompt::constitution(&model.name, self.settings.get("constitution"))?;
        let (custom_prompt, discovered_append) = prompt::custom_prompts(&self.agent_dir);
        let append_prompt = self.append_prompt.clone().or(discovered_append);
        self.external_policy(model, session)?;
        let external = crate::provider::is_external_agent(&model.api).then(|| tools::for_mcp(tool_list, &self.settings, model, shared));
        let mut sections = prompt::sections(&prompt::PromptInputs { cwd, agent_dir: &self.agent_dir, tools: external.as_deref().unwrap_or(tool_list), external_tools: external.is_some(), custom_prompt, append_prompt, constitution, context_files: self.context_files, held_context });
        // Tokenless legacy sessions keep their old leading prompt and use plain notice attribution.
        if let Some(token) = &session.header().notice_token { sections.insert("notice_provenance".into(), crate::message::notice_rule(token)); }
        Ok(sections)
    }

    // An outside agent's tools cannot be narrowed by our executor. Refuse rather than promise
    // that --no-tools or a read-only lane constrains a process which runs its own commands.
    fn external_policy(&self, model: &Model, session: &Session) -> Result<(), String> {
        if !crate::provider::is_external_agent(&model.api) { return Ok(()); }
        if !self.tools || self.tool_names.is_some() || !self.exclude_tools.is_empty() || self.work(session).0.is_some() || self.work(session).1 {
            return Err("ACP agents own their tools; piccosta tool restrictions and read-only settings cannot constrain them.".into());
        }
        if model.interactive_only && (crate::manager::work(session).is_some() || std::env::var_os(tools::subagent::CHILD_ENV).is_some() || crate::manager::started_by_agent() || self.agent_caller) {
            return Err("This provider permits user-picked interactive sessions only (interactiveOnly in models.json); no lanes, scale or subagents.".into());
        }
        Ok(())
    }

    // The model a session (None: a new one) opens on: the one asked for, else the one it last used,
    // else the default, else the first a connected account serves.
    fn wanted(&self, session: Option<&Session>, model: Option<&str>, registry: &ModelRegistry) -> Option<String> {
        model
            .map(str::to_string)
            .or_else(|| session.and_then(|session| session.state().0).map(|(provider, id)| format!("{provider}/{id}")))
            .or_else(|| self.settings.default_model())
            .or_else(|| registry.models().iter().find(|model| !model.interactive_only).map(|first| format!("{}/{}", first.provider, first.id)))
    }

    // What to await before opening a session on a model, when the model it would open on isn't
    // listed yet and the lists piccosta started fetching are still coming (model::listing). open
    // never waits itself; its callers await this outside their input dispatch, then open.
    pub fn listing(&self, session: Option<&Session>, model: Option<&str>) -> Option<futures_util::future::BoxFuture<'static, ()>> {
        let registry = self.registry().ok()?;
        let wanted = self.wanted(session, model, &registry)?;
        registry.resolve(&wanted).is_err().then(|| crate::model::listing(&self.agent_dir))?
    }

    // A session ready to run. Input: the model and thinking level asked for, if any (else what
    // the session last used, else the level that model was last set to, else the settings'
    // defaults), where events go, and whether a run
    // waits for background jobs before it ends (print and json mode). The session is claimed first
    // and read again (runtime.rs claim), and everything after is made from it as it is then.
    // Output: the agent and the tools' shared state (background jobs, web results), which the
    // caller shuts down at the end.
    pub fn open(&self, session: Session, model: Option<&str>, thinking: Option<&str>, emit: EventSink, hold_for_jobs: bool) -> Result<(Agent, Arc<ToolShared>), String> {
        self.prepare(session, model, thinking, hold_for_jobs, false)?.finish(emit)
    }

    pub(crate) fn prepare(&self, mut session: Session, model: Option<&str>, thinking: Option<&str>, hold_for_jobs: bool, automatic: bool) -> Result<Prepared, String> {
        let claim = crate::runtime::claim(&mut session, automatic.then_some(self.agent_dir.as_path()))?;
        let registry = self.registry()?;
        let resumed = session.context();
        let picked = model.is_some();
        let wanted = self.wanted(Some(&session), model, &registry);
        let wanted = wanted.ok_or_else(|| format!("no model: no connected account serves one; log in to one, or pass --model or set defaultModel in {}", self.agent_dir.join("settings.json").display()))?;
        // A session whose model is no longer offered opens on the default model, and with that gone
        // too, on the first model a connected account serves, rather than not at all (the status
        // line shows which). A model asked for by name still has to exist.
        let fallback = || self.settings.default_model().and_then(|default| registry.resolve(&default).ok()).filter(|model| !model.interactive_only).or_else(|| registry.models().iter().find(|model| !model.interactive_only));
        let model = match (registry.resolve(&wanted), model) {
            (Ok(found), _) => found.clone(),
            (Err(error), Some(_)) if crate::model::listing(&self.agent_dir).is_some() => return Err(format!("{error} (the model lists are still being fetched; try again in a moment)")),
            (Err(error), Some(_)) => return Err(error),
            (Err(error), None) => fallback().ok_or(error)?.clone(),
        };
        if model.interactive_only && !picked && resumed.model.as_ref() != Some(&(model.provider.clone(), model.id.clone())) {
            return Err("An interactive-only provider cannot be an inherited or fallback model; pick it explicitly.".into());
        }
        let has_thinking = resumed.messages.iter().any(|message| matches!(message, AgentMessage::Assistant(_)));
        // The level asked for, else one set in the session since its last reply (a manager's
        // `sessions` call writes it before the run), else, for a session that has run on this
        // model, the level it ran at: reopening never changes it, since a new level is a new
        // Claude Code query and a cache written again. A new session, or one put on another model,
        // takes the level this model was last set to by hand (in any session, as Claude Code's
        // effort does), else the default.
        let since_reply = session.path_to_leaf().into_iter().rev().take_while(|entry| !matches!(entry, session::SessionEntry::Message { message: AgentMessage::Assistant(_), .. }));
        let set = since_reply.filter_map(|entry| if let session::SessionEntry::ThinkingLevelChange { thinking_level, .. } = entry { Some(thinking_level.clone()) } else { None }).next();
        let same_model = resumed.model.as_ref().is_some_and(|(provider, id)| *provider == model.provider && *id == model.id);
        let ran = (has_thinking && same_model).then(|| resumed.thinking_level.clone());
        let thinking_level = thinking.map(str::to_string).or(set).or(ran).or_else(|| self.remembered_thinking_level(&model)).unwrap_or_else(|| self.settings.default_thinking_level());
        let cwd = PathBuf::from(&session.header().cwd);
        let base = self.tool_list(&session, None)?;
        let pending_plugins = self.tools.then(|| tools::plugin::discover(&self.agent_dir, &cwd, crate::manager::work(&session), self.work(&session).1, base.clone())).flatten().map(tools::plugin::Discovery);
        let (notice_sender, notices) = tokio::sync::mpsc::unbounded_channel();
        let credentials = auth::CredentialPaths::from_environment(&self.agent_dir);
        let mut tool_shared = ToolShared::new(&self.settings, &self.agent_dir, notice_sender, &registry, credentials.clone());
        tool_shared.read_only |= self.work(&session).1;
        let tool_shared = Arc::new(tool_shared);
        let tool_list = if pending_plugins.is_some() { base } else { self.tool_list(&session, Some(Vec::new()))? };
        let allow_python = self.tool_names.as_ref().is_none_or(|names| names.iter().any(|n| n == tools::python::NAME))
            && !self.exclude_tools.iter().any(|n| n == tools::python::NAME);
        let tool_list = if allow_python { tools::python::bind(tool_list, &self.settings, &model, &tool_shared) } else { tool_list };
        let sections = self.sections(&model, &session, &tool_list, &tool_shared)?;
        // A reopened session's stored web results, so its responseIds still page.
        tool_shared.web.store.restore(session.path_to_leaf());
        let compaction = self.settings.compaction(&model.provider, &model.id);
        let ledger_home = crate::manager::project_home(&self.agent_dir, &cwd);
        let config = AgentConfig {
            model,
            registry,
            credentials,
            thinking_level,
            tools: tool_list,
            tool_shared: tool_shared.clone(),
            cwd,
            sections,
            context_files: self.context_files,
            recent_ledger: self.settings.recent_ledger(),
            retry: self.settings.retry(false),
            compaction,
            context: self.settings.context(),
            transport: self.settings.transport(),
            notices,
            interaction: None,
            interactive: false,
            elicitation: false,
            yolo: self.yolo,
            hold_for_jobs,
            ledger_home,
            claim,
        };
        Ok(Prepared { session, config, plugins: pending_plugins })
    }

    // The runtime waits here, not input dispatch. The installed paths were snapshotted at open;
    // after this one finalization, model switches reuse the same tools and prompt sections.
    pub async fn ready(&self, agent: &mut Agent) -> Result<(), String> {
        if let Some(mut pending) = agent.pending_plugins.take() {
            let plugins = (&mut pending.0).await.map_err(|e| format!("Plugin discovery: {e}"))?;
            let allow_python = self.tool_names.as_ref().is_none_or(|names| names.iter().any(|n| n == tools::python::NAME))
                && !self.exclude_tools.iter().any(|n| n == tools::python::NAME);
            let raw_tools = self.tool_list(&agent.session, Some(plugins))?;
            let tools = if allow_python { tools::python::bind(raw_tools, &self.settings, agent.model(), agent.tool_shared()) } else { raw_tools };
            let sections = self.sections(agent.model(), &agent.session, &tools, agent.tool_shared())?;
            agent.install_tools(tools, sections);
        }
        Ok(())
    }
}

impl Host {
    // The model and level a command line asks for: --model and --thinking as given, else what the
    // scale picks for --use (its level unless --thinking says otherwise), and a line for the user
    // when --use found none of its models served and leaves the model to the session's default.
    pub fn launch(&self, args: &crate::cli::Args) -> Result<crate::scale::Pick, String> {
        match (crate::cli::model_name(args), &args.use_scale) {
            (None, Some(name)) => {
                let (model, level, note) = crate::scale::pick(&self.agent_dir, name)?;
                // The scale's level is for a new session: one reopened keeps its own.
                let reopened = args.continue_recent || args.session.is_some() || args.resume.is_some();
                Ok((model, args.thinking.clone().or(level.filter(|_| !reopened)), note))
            }
            (model, _) => Ok((model, args.thinking.clone(), None)),
        }
    }

    // The thinking level `model` was last set to by hand, in any session.
    pub fn remembered_thinking_level(&self, model: &Model) -> Option<String> {
        config::remembered_thinking_level(&self.agent_dir, &format!("{}/{}", model.provider, model.id))
    }

    // Put the session on another model (provider/id). It brings the level it was last set to;
    // one never set keeps the session's.
    pub fn switch_model(&self, agent: &mut Agent, name: &str) -> Result<(), String> {
        let written = |result: std::io::Result<()>| result.map_err(|error| format!("could not write the session: {error}"));
        let registry = self.registry()?;
        let model = registry.resolve(name)?.clone();
        // The python tool's mode is the new model's (tools/python.rs).
        let allow_python = self.tool_names.as_ref().is_none_or(|names| names.iter().any(|n| n == tools::python::NAME))
            && !self.exclude_tools.iter().any(|n| n == tools::python::NAME);
        let raw_tools = agent.tool_shared().python.unbound();
        let tools = if allow_python { tools::python::bind(raw_tools, &self.settings, &model, agent.tool_shared()) } else { raw_tools };
        let has_say = tools.iter().any(|tool| tool.name() == tools::say::NAME);
        let interactive_only = model.interactive_only;
        let sections = self.sections(&model, &agent.session, &tools, agent.tool_shared())?;
        agent.install_tools(tools, sections.clone());
        let compaction = self.settings.compaction(&model.provider, &model.id);
        let level = self.remembered_thinking_level(&model).unwrap_or_else(|| agent.thinking_level().to_string());
        written(agent.set_model(model, registry, sections, compaction))?;
        if (interactive_only || !has_say) && agent.session.file().is_some_and(|file| crate::voice::hang_up(&self.agent_dir, file)) {
            let reason = if interactive_only {
                "Voice call ended: interactiveOnly models cannot run voice calls."
            } else {
                "Voice call ended: the selected model/session configuration has no say tool."
            };
            agent.record_custom(crate::voice::HANGUP_NOTICE, serde_json::json!({"text": reason}))?;
        }
        written(agent.set_thinking_level(&level))
    }

    // Answer the user's message, with the session's team when it has one. Alone it's one run. In
    // a trio the session model answers, then each other model checks once. In a pair they take
    // turns until each has ended a reply with the done line, one after the other, or the round limit. Each turn is the
    // speaker's model on the session for one run, opened by its note; the session model takes it
    // back for the user's next message. A failed or stopped turn ends the exchange.
    pub async fn answer(&self, agent: &mut Agent, team: &Team, message: crate::message::UserMessage) -> Result<(), String> {
        if message.is_empty() && agent.session.queued().is_empty() {
            return Ok(());
        }
        let lead = format!("{}/{}", agent.model().provider, agent.model().id);
        let speakers: Vec<String> = std::iter::once(lead.clone()).chain(team.models.iter().filter(|model| **model != lead).cloned()).collect();
        let rounds = self.settings.get("pairRounds").and_then(Value::as_u64).unwrap_or(PAIR_ROUNDS).max(1);
        let turns = match speakers.len() {
            1 => 1,
            count if team.pair => rounds as usize * count,
            count => count,
        };
        if turns > 1 {
            agent.unattended_allowed()?;
            for name in &speakers {
                if self.registry()?.resolve(name)?.interactive_only { return Err("Interactive-only providers cannot join automatic pairs or trios.".into()); }
            }
            agent.hold_notice(team_note(team, &speakers, 0, rounds, false));
        }
        agent.prompt(message).await?;
        let mut result = Ok(());
        for turn in 1..turns {
            if agent.aborted() || exchange_over(&agent.session, team.pair.then_some(speakers.len())) {
                break;
            }
            result = self.switch_model(agent, &speakers[turn % speakers.len()]);
            if result.is_err() {
                break;
            }
            result = agent.take_notice(team_note(team, &speakers, turn, rounds, turn + 1 == turns)).await;
            if result.is_err() {
                break;
            }
        }
        if turns > 1 {
            self.switch_model(agent, &lead)?;
        }
        result
    }
}

// Every session on this computer, newest first, stopping at `limit` valid summaries.
pub fn all_sessions(agent_dir: &Path, limit: usize) -> Vec<SessionSummary> {
    indexed_sessions(agent_dir, session::index::files(agent_dir, false), None, limit)
}

pub(crate) fn indexed_sessions(agent_dir: &Path, files: Vec<PathBuf>, cwd: Option<&Path>, limit: usize) -> Vec<SessionSummary> {
    let mut index = session::index::Index::open(agent_dir);
    let closed = session::closed_sessions(agent_dir);
    let mut found = Vec::new();
    for (modified, path) in session::index::newest(files) {
        if found.len() == limit { break; }
        if cwd.is_some_and(|cwd| !session::index::header(&path).is_ok_and(|header| Path::new(&header.cwd) == cwd)) { continue; }
        if let Ok(summary) = index.summary(&path, modified, closed.contains_key(&crate::tools::paths::canonical(&path))) { found.push(summary); }
    }
    index.save();
    found
}

// The name the session was last given (pi's session_info entries).
pub fn name(session: &Session) -> Option<String> {
    session.entries().iter().rev().find_map(|entry| match entry {
        session::SessionEntry::SessionInfo { name: Some(name), .. } => Some(name.clone()),
        _ => None,
    })
}

// A session's title: its last name, else the start of its first prompt, else "new session".
pub fn title(session: &Session) -> String {
    let named = name(session);
    let first_prompt = || {
        session.entries().iter().find_map(|entry| match entry {
            session::SessionEntry::Message { message: AgentMessage::User(user), .. } => Some(prompt_title(user)),
            _ => None,
        })
    };
    title_text(&named.or_else(first_prompt).unwrap_or_else(|| "new session".into()))
}

pub(crate) fn prompt_title(user: &crate::message::UserMessage) -> String {
    user.timer.as_ref().map_or_else(|| title_text(&user.content.text()), |timer| timer.title.clone())
}

pub(crate) fn title_text(text: &str) -> String {
    let line = text.lines().find(|line| !line.trim().is_empty()).unwrap_or("").trim();
    line.chars().take(TITLE_CHARS).collect()
}
