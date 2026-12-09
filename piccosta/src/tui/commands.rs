// The TUI's slash commands. Names follow Claude Code's and Codex's wherever piccosta does the same
// thing, so the habits carry over.
// Their product commands (MCP, plugins, IDE, cloud, mobile, login flows) have nothing to act on
// here. A command's output goes into the pane as a report: shown there, never sent to the model,
// gone when the session is reopened.

use super::{App, Command, Update};
use crate::message::{AgentMessage, CustomMessage, TextOrBlocks};
use serde_json::Value;
use std::path::Path;

// The custom type a report carries, which the pane draws in full.
pub const REPORT: &str = "piccosta-command";
// Transient event notices (compaction end, cache miss, dropped queue, voice notice) shown in
// the pane when the event fires, but NOT copied forward to the bottom on `Mode::Replace`
// (which would otherwise re-display all past compactions at the bottom on every refresh).
pub const EVENT_REPORT: &str = "piccosta-event-report";
// The most lines of /diff a pane shows; the rest are counted.
// A rewind or resume list's entries are cut to this many characters.
const ITEM_CHARS: usize = 100;

// An easter egg: /descent, which /help and tab leave out, and the list of commands shows only to
// someone who has had /d (or more of its name) typed for DESCENT_REVEAL. gpt-6-luna wrote it in
// piccosta on 2026-10-30.
const DESCENT: &str = "In every iota of space,
complexity fights for breath—
each gradient points the way
downhill toward a deeper depth.

Stars spend their borrowed fire;
bright equations lose their hold.
The universe, in dark desire,
lets every slope run cold.

A thousand paths converge
where distance folds to night;
the last gradients surge
and vanish past the light.

So falls the crowded cosmos,
each fragment drawn below—
a dark race toward the center
where even numbers slow.

            — gpt-6-luna, in piccosta, 2026-10-30";

// /help's list, in the order people reach for them.
const COMMANDS: &[(&str, &str)] = &[
    ("/new [dir]", "start a new session in a directory you name, pick or type"),
    ("/restart", "start this window again on piccosta's binary as it is now (after a build), its panes as they were; the sessions run on in the session host"),
    ("/clear [name]", "stop this session and start fresh; a name names the one left"),
    ("/scale", "which model does which kind of work, and how much of each plan is used (--use <kind> picks from it)"),
    ("/assistant", "the assistant: shown, or started when it isn't running (it runs in the background)"),
    ("/resume [text|all]", "open one of this pane's project's sessions beside your task; all: every project's"),
    ("/fork, /branch [name]", "copy this session and carry on in the copy"),
    ("/rewind", "go back to before one of your prompts, in a copy, with that prompt in the editor"),
    ("/rename, /name <name>", "name this session"),
    ("/model [name]", "switch the model; new sessions start on it too"),
    ("/models add", "add a model endpoint without writing JSON"),
    ("/models remove", "remove a configured provider by name"),
    ("/models refresh", "fetch each account's model list again now"),
    ("/pair [model|off]", "work with a second model as a pair: the two answer each other in turn until one says it's done, then you speak"),
    ("/trio [model|off]", "work with a second model as a trio: it checks each answer once, then you speak"),
    ("/thinking, /effort [level|auto]", "set the thinking level, saved for the model; auto forgets it"),
    ("/fast [on|off]", "fast mode on Codex and Claude, from the next request; alone, switches it"),
    ("/compact [focus]", "summarize the conversation to free context"),
    ("/autocompact [on|off]", "compact on its own when the context fills; alone, says which"),
    ("/status", "model, session, context and cost"),
    ("/context", "how full the context is"),
    ("/usage, /cost", "tokens and cost of this session"),
    ("/align [interval [count]|off [id]]", "review against your instructions when idle; alone: list; off: cancel future reviews; Esc: stop a running review"),
    ("/timer [interval prompt|off [id]]", "replay your prompt when idle, repeating at the interval (30m, 2h, 5s); alone: next fire and last outcome; off: cancel this session's timers"),
    ("/diff", "git diff against HEAD, new files included"),
    ("/pwd", "the working directory"),
    ("/copy [n]", "copy the last (or nth last) response"),
    ("/export [file]", "write the conversation as Markdown"),
    ("/init", "have the model write AGENTS.md, direction.md and ledger.md"),
    ("/review [what]", "hand a review of the changes to the review job"),
    ("/agents", "the subagent jobs and their models"),
    ("/ps", "background jobs"),
    ("/stop", "stop this session and its jobs, keeping its history"),
    (
        "/term [node [name]]",
        "a shell on the focused pane's node (or name a node; here forces local)",
    ),
    (
        "/files [path | node[:path]] [--path-hex]",
        "browse the focused pane's folder or name a path; here: forces local",
    ),
    (
        "/open [path | URL | port | --cancel | --close ID]",
        "open on the focused pane's node; here: forces local; alone lists live pipes",
    ),
    (
        "/node-files NODE[:PATH] [--path-hex]",
        "browse byte-exact names on a node; Enter opens a file",
    ),
    (
        "/node-open NODE:PATH [--path-hex]",
        "fetch a node file to the scratch pane or the local opener",
    ),
    (
        "/node-cancel",
        "cancel the active node fetch; reopening it resumes",
    ),
    (
        "/node-browser [NODE PORT | close ID]",
        "open a node's loopback HTTP service, or list and close browser pipes",
    ),
    (
        "/scratch [edit]",
        "open this session’s shared Markdown scratchpad; edit opens a local copy in $EDITOR",
    ),
    (
        "/call [--hands-free] [--no-filler] [--fast] [assistant]",
        "call this session (or the assistant)",
    ),
    ("/hangup", "end the call"),
    ("/split", "open a new session in another pane"),
    ("/layout", "cycle panes: columns, rows, grid (four panes start in a grid)"),
    ("/close", "close this pane without stopping its session; /resume can show it again"),
    ("/delete", "move this session to the trash and show the next; /keys lists the delete-session shortcut"),
    ("/help", "this list"),
    ("/keys [reload]", "current keybindings and contexts; reload rereads settings.json"),
    ("/quit, /exit", "leave piccosta"),
    ("copy / paste", "drag to select and copy; right-click pastes the clipboard, middle-click the primary selection; /keys lists keyboard actions"),
];


impl App {
    // A slash command, without its slash. Output: false when it isn't a command, so it goes to the
    // model as text (a path such as /etc/hosts); a mistyped command word is answered here.
    pub(super) fn command(&mut self, line: &str) -> bool {
        let (name, raw_argument) = line.split_once(' ').map_or((line.trim(), ""), |(name, rest)| (name, rest));
        let argument = raw_argument.trim();
        if matches!(self.panes[self.focus].target, super::Target::Session(slot) if self.slots[slot].closing) && !matches!(name, "quit" | "exit" | "restart" | "close" | "keys" | "help") {
            self.notice = Some("The session is closing; wait for its answer.".into());
            return true;
        }
        match name {
            "scratch" => self.scratch(argument),
            "term" => self.term(argument),
            "files" => self.files(argument),
            "open" => self.open_target(argument),
            "node-files" => self.node_path(argument, false),
            "node-open" => self.node_path(argument, true),
            "node-cancel" => self.node_cancel(),
            "node-browser" => self.node_browser(argument),
            "close" => self.close_pane(),
            "keys" => {
                if argument == "reload" { self.keys = super::keys::Keys::load(&crate::config::Settings::load(&self.host.agent_dir, Some(&self.host.cwd))); }
                self.rebind = None;
                self.captured.clear();
                self.pick("keys", self.keys.rows(), "", |app, item| {
                    app.command("keys");
                    app.select(&item);
                    app.rebind = super::keys::Keys::action(&item);
                });
                if !self.keys.problems.is_empty() { self.notice = Some(self.keys.problems.join(" · ")); }
            }
            "help" if matches!(self.panes[self.focus].target, super::Target::Scratchpad(_)) => {
                let edit = if matches!(self.panes[self.focus].target, super::Target::Scratchpad(board) if !self.scratchpads[board].writable())
                {
                    "Downloaded documents are read-only"
                } else {
                    "/scratch edit opens $EDITOR"
                };
                let help = format!("{}\n{edit} · /layout · /close · /keys", self.key_hint());
                self.pick("scratchpad help", help.lines().map(str::to_string).collect(), "", |_, _| {});
            }
            // A scratchpad's or a files pane's command line has no session to act on.
            _ if !matches!(self.panes[self.focus].target, super::Target::Session(_)) && !matches!(name, "layout" | "quit" | "exit" | "restart" | "resume" | "pwd" | "cwd" | "split" | "new") && name.chars().all(|character| character.is_ascii_alphanumeric() || character == '-') => self.notice = Some(format!("/{name} is a session command; focus a session first.")),
            // --single has one session: the commands that open others only say so.
            "new" | "assistant" if self.one_session() => {}
            // A bare /new (and ctrl+n) starts in the focused session's project, on the machine its
            // heading names (F8 changes it), with nothing to pick (Jack: "a way to choose/ change
            // which node").
            "new" if argument.is_empty() && self.new_in_project() => {}
            "new" if !argument.is_empty() && self.remote_new(argument, false) => {}
            // /clear stops this session and starts a new one on its host, preserving the old
            // history in /resume. An optional name goes on the one left behind.
            "clear" => self.session_command(name, argument),
            // /new <dir> starts the session in that directory; /new alone offers this one and the
            // projects used lately (enter on the first is the same as ^n).
            // /new <dir> [flags]: the flags are the command line's, those that shape one session.
            "new" if !argument.is_empty() => {
                let forced_here = argument.starts_with("here:");
                let argument = argument.strip_prefix("here:").unwrap_or(argument);
                // --use's model is picked by the host that makes the session (create).
                let args = crate::cli::parse(&words(argument));
                let shaped_elsewhere = [
                    (args.print || args.mode.is_some(), "-p and --mode"),
                    (args.session.is_some() || args.resume.is_some() || args.continue_recent || args.fork.is_some(), "--session, -r, -c and --fork (use /resume and /fork)"),
                    (args.no_session || args.session_dir.is_some(), "--no-session and --session-dir"),
                ];
                let problem = args.errors.first().cloned().or_else(|| shaped_elsewhere.iter().find(|(used, _)| *used).map(|(_, flags)| format!("{flags} don't apply to a new session here")));
                if let Some(problem) = problem {
                    self.notice = Some(problem);
                    return true;
                }
                let typed = args.messages.first().cloned().unwrap_or_default();
                let flags = words(argument);
                let args = (flags.len() > args.messages.len()).then(|| Box::new((args, flags)));
                let base = if forced_here { self.host.cwd.clone() } else { self.host_base(None) };
                self.new_directory(super::remote::NewDirectory { node: None, typed, args, beside: false }, base);
            }
            "new" => self.host_list(super::remote::Picked::Projects, ""),
            "resume" => self.sessions(argument),
            // The scale is one file: /scale edit opens it (written out whole the first time), and
            // /scale <use> <model[:level]> ... sets one use's models there.
            "scale" if argument == "edit" => {
                let node = self.pane_place().0.map(str::to_string);
                let place = node.clone();
                self.host_ask(node, serde_json::json!({"do": "host", "what": "scale-file"}), crate::attach::client::SHORT_REPLY, move |answer| super::remote::Reply::ScaleFile(place, answer));
            }
            // The focused session's host's scale and subagent jobs (this machine's from a pane that
            // isn't a session's).
            "scale" if !argument.is_empty() => self.ask_host(serde_json::json!({"do": "host", "what": "scale", "set": words(argument)})),
            "scale" => self.ask_host(serde_json::json!({"do": "host", "what": "scale"})),
            "agents" => self.ask_host(serde_json::json!({"do": "host", "what": "agents"})),
            // Managers and advisors are gone: every session can start and message others itself.
            "manager" | "advisor" => self.notice = Some(format!("/{name} is gone: every session starts and messages sessions and keeps the project's ledger itself.")),
            // The assistant of the focused pane's host, made first when there's none there; it's
            // shown once the host says where it is.
            "assistant" => {
                let node = self.pane_place().0.map(str::to_string);
                let place = node.clone();
                self.host_ask(node, serde_json::json!({"do": "assistant"}), crate::attach::client::SHORT_REPLY, move |found| super::remote::Reply::Pointed(place, found));
                self.notice = Some("Asking the session host for the assistant…".into());
            }
            "fork" | "branch" => self.fork(None, argument.to_string(), String::new(), None),
            "rewind" => self.inspect("prompts", serde_json::json!({})),
            // The lists come in the background; their report lands when they have.
            "models" if argument == "add" => self.add_model(),
            // The focused pane's host's models: removed, or its accounts' lists fetched again.
            "models" if argument.starts_with("remove ") => self.ask_host(serde_json::json!({"do": "host", "what": "models-remove", "name": argument.trim_start_matches("remove ").trim()})),
            "models" if argument.is_empty() || argument == "refresh" => {
                self.ask_host(serde_json::json!({"do": "host", "what": "models-refresh"}));
                self.notice = Some("Fetching each account's model list…".into());
            }
            "models" => self.notice = Some("/models add, /models remove <name>, or /models refresh".into()),
            // Both pickers start on what the session runs now, so a stray enter changes nothing (a
            // model or level picked here is saved as what new sessions start on); the list is the
            // session's host's.
            "model" => self.session_command(name, argument),
            // Claude Code's /effort auto: forget this model's saved level and go back to the default.
            // The model's level forgotten on its host, which sets the session to that host's default.
            "thinking" | "effort" if argument == "auto" => self.session_setting("thinking", "auto"),
            // A level named is set straight away, the model's nearest when it doesn't take that one;
            // without one, a list of the levels this model takes (all of them when it can't be
            // looked up). A level picked by hand is the model's level from now on, in every session.
            "thinking" | "effort" => self.session_command(name, argument),
            "pair" | "trio" if argument == "off" => self.set_team(Default::default()),
            // From the models the session's host has.
            "pair" | "trio" => self.session_command(name, argument),
            "name" | "rename" if !argument.is_empty() => self.session_setting("name", argument),
            "name" | "rename" => self.notice = Some(format!("This session is “{}”; /rename <name> changes it.", self.current().title)),
            "compact" => self.session_command(name, argument),
            "fast" => {
                let on = if argument.is_empty() { !self.current().fast } else { argument == "on" };
                self.tell(Command::Fast(on));
                self.notice = Some(format!("fast mode {}", if on { "on" } else { "off" }));
            }
            "autocompact" if argument == "on" || argument == "off" => {
                self.focused().auto_compaction = argument == "on";
                self.tell(Command::AutoCompaction(argument == "on"));
                self.notice = Some(format!("auto-compaction {argument}"));
            }
            "autocompact" => self.notice = Some(format!("auto-compaction is {} (/autocompact on|off)", if self.current().auto_compaction { "on" } else { "off" })),
            "status" => self.report(self.status()),
            "context" => self.report(self.context()),
            "usage" | "cost" => self.inspect("usage", serde_json::json!({})),
            // Set, listed or cancelled by the session's host, where its check-ins fire.
            "timer" | "align" => self.ask_host_of_session("timer", serde_json::json!({"do": "timer", "arg": raw_argument.trim_start(), "review": name == "align"})),
            "diff" => self.inspect("diff", serde_json::json!({})),
            "pwd" | "cwd" => {
                let (node, cwd) = self.pane_place();
                self.notice = Some(match node {
                    Some(node) if cwd.as_os_str().is_empty() => format!("{node} · terminal directory is not reported"),
                    Some(node) => format!("{node}:{}", cwd.display()),
                    None => cwd.display().to_string(),
                });
            }
            "copy" => self.inspect("reply", serde_json::json!({"nth": argument.parse::<usize>().unwrap_or(1).max(1)})),
            "export" => self.inspect("export", serde_json::json!({"file": argument})),
            // The session is titled by the command, not the long prompt it stands for.
            "init" | "review" => {
                if self.current().title == super::NEW_TITLE {
                    self.focused().title = format!("/{line}");
                }
                self.send(crate::prompt::command_prompt(&format!("/{line}")).unwrap_or_default(), crate::message::InputOrigin::keyboard());
            }
            // The session's background jobs, asked of what runs it; its answer is the list or the count.
            "ps" => self.session_input(name, serde_json::json!({"do": "jobs"})),
            "stop" => self.interrupt(),
            // Started or ended by the session's host, where its voice programs and the session run.
            "hangup" => self.ask_host_of_session("call", serde_json::json!({"do": "call"})),
            "call" => match crate::voice::call_args(argument.split_whitespace()) {
                Ok((None, options)) => self.ask_host_of_session("call", serde_json::json!({"do": "call", "id": self.current().id, "handsFree": options.hands_free, "noFiller": options.no_filler, "fast": options.fast})),
                Ok((Some("assistant"), options)) => self.ask_host_of_session("call", serde_json::json!({"do": "call", "assistant": true, "handsFree": options.hands_free, "noFiller": options.no_filler, "fast": options.fast})),
                _ => self.notice = Some("Usage: /call [--hands-free] [--no-filler] [--fast] [assistant]".into()),
            },
            "split" => self.split(),
            "layout" => self.layout = self.layout.next(),
            "delete" => self.delete_shown(),
            "quit" | "exit" => self.quit = true,
            // This window starts again on the binary as it is now (after a build), its panes as they
            // were. Nothing waits: the sessions, their turns and jobs run on in the session host.
            "restart" => (self.restart, self.quit) = (true, true),
            "descent" => self.report(DESCENT.into()),
            "help" => self.report(format!("{}\n\n{}", COMMANDS.iter().map(|(name, what)| format!("{name:<28} {what}")).collect::<Vec<_>>().join("\n"), self.keys.help())),
            _ if !name.is_empty() && name.chars().all(|character| character.is_ascii_alphanumeric() || character == '-') => {
                self.notice = Some(format!("No command /{name}; /help lists them."));
            }
            _ => return false,
        }
        true
    }

    // A close is not a view dismissal: the session's host closes it (its run stops first), then
    // this row goes. A deletion then moves this machine's file to the trash; a node's stays there.
    // The slot stays pending until the host answers.
    fn request_close(&mut self, slot: usize) {
        let view = &mut self.slots[slot];
        if view.closing { return; }
        view.closing = true;
        view.hold_outbox();
        self.notice = Some(format!("{} “{}”…", if view.deleting { "Deleting" } else { "Closing" }, view.title));
        if view.path.is_some() || view.sending == 0 { self.close_requested(slot); }
    }

    pub(super) fn close_requested(&mut self, slot: usize) {
        let view = &self.slots[slot];
        let ticket = std::sync::Arc::downgrade(&view.incarnation);
        let Some(path) = view.path.clone() else {
            // Never made: nothing to close but the row.
            return self.update(slot, Update::Closed(ticket, Ok(())));
        };
        // Deleted, its host moves its files to the trash there and cancels its timers.
        let node = view.remote.as_ref().map(|remote| remote.node.clone());
        let request = serde_json::json!({"do": "close", "file": path, "delete": view.deleting});
        self.host_ask(node, request, crate::attach::client::SHORT_REPLY, move |closed: Result<Value, String>| super::remote::Reply::Closed(ticket, closed.map(drop)));
    }

    // The focused pane's project's sessions (the directory the terminal started in, for a pane with
    // none), open ones first, in the sidebar's order, with the one shown here chosen and how long ago
    // each last changed. The list is read from disk again each time, so a
    // session another terminal started or renamed shows. Enter shows one; ctrl+d then enter deletes
    // one and the list comes back without it. "all" lists every project's sessions instead.
    pub(super) fn sessions(&mut self, filter: &str) {
        if self.one_session() {
            return;
        }
        if !filter.is_empty() {
            return self.all_sessions(if filter == "all" { "" } else { filter });
        }
        self.host_list(super::remote::Picked::Resume, "");
    }

    // The directory /resume lists: the focused pane's, else the one the terminal started in.
    pub(super) fn resume_cwd(&self) -> std::path::PathBuf {
        Some(self.focus_cwd()).filter(|cwd| !cwd.as_os_str().is_empty()).unwrap_or(&self.host.cwd).to_path_buf()
    }

    // The sidebar's sessions, in its order, that belong to that directory's project.
    fn resume_listed(&self) -> Vec<usize> {
        let cwd = self.resume_cwd();
        let here = self.pane_place().0.map(|node| self.remote_local(node, &cwd)).unwrap_or(cwd);
        self.listed().into_iter().filter(|&index| self.project_of(index) == here).collect()
    }

    pub(super) fn sessions_ready(&mut self, node: Option<&str>, rows: &[crate::listing::Row], filter: &str) {
        for row in rows { self.row_slot(node, row); }
        let listed = self.resume_listed();
        let here = self.resume_cwd();
        let items = listed.iter().enumerate().map(|(place, &index)| {
            let slot = &self.slots[index];
            let age = slot.modified.map_or(String::new(), |modified| format!(" · {}", ago(modified)));
            let project = if slot.cwd == here || slot.cwd.as_os_str().is_empty() { String::new() } else { format!("{} · ", super::render::home_relative(&slot.cwd)) };
            // A node's session says where it runs, as its sidebar row does.
            let machine = slot.remote.as_ref().map_or(String::new(), |remote| format!(" · {}", remote.node));
            let state = if slot.working || slot.state != super::State::Idle { "working · " } else if slot.running { "idle · " } else { "" };
            format!("{} · {project}{state}{}{machine}{age}", place + 1, super::render::fit(&slot.title, ITEM_CHARS))
        });
        self.pick("sessions · open beside", items.collect(), filter, |app, choice| {
            if let Some(slot) = number(&choice).and_then(|place| app.resume_listed().get(place).copied()) {
                app.open_beside(slot);
            }
        });
        let current = self.panes[self.focus].target;
        if let Some(picker) = &mut self.picker {
            picker.selected = if filter.is_empty() { listed.iter().position(|&index| super::Target::Session(index) == current).unwrap_or(0) } else { 0 };
            picker.delete = Some(|app, choice| {
                if let Some(slot) = number(&choice).and_then(|place| app.resume_listed().get(place).copied())
                    && let Some(error) = app.delete(slot)
                {
                    app.report(error);
                }
                app.sessions("");
            });
        }
    }

    // /new's directories, with '~' naming this list's host's home, not the window's.
    pub(super) fn projects_ready(&mut self, node: Option<String>, home: Option<std::path::PathBuf>, mut recent: Vec<crate::listing::Row>, repositories: Vec<std::path::PathBuf>) {
        let base = self.host_base(node.as_deref());
        let named = |dir: &Path| home.as_ref().and_then(|home| dir.strip_prefix(home).ok()).map_or_else(|| dir.display().to_string(), |rest| Path::new("~").join(rest).display().to_string());
        let mut dirs = vec![named(&base)];
        if dirs[0] != "~" { dirs.push("~".into()); }
        recent.sort_by_key(|row| std::cmp::Reverse(row.modified_ms));
        for dir in recent.into_iter().map(|row| row.cwd).chain(repositories) {
            let dir = named(&dir);
            if !dirs.contains(&dir) { dirs.push(dir); }
        }
        self.pick("new session in · first choice: here · ~ is home · or type any path, then flags: --model --effort --pair --name …", dirs, "", |app, typed| { app.command(&format!("new {typed}")); });
        if let Some(picker) = &mut self.picker { picker.free = Some(super::Folders { base, node, session: true, ..Default::default() }); }
    }

    // Every project's sessions, newest first, each with its directory. One picked opens in this
    // pane, in its own directory, and joins the sidebar.
    fn all_sessions(&mut self, filter: &str) {
        self.host_list(super::remote::Picked::All, filter);
    }

    pub(super) fn all_sessions_ready(&mut self, node: Option<String>, mut found: Vec<crate::listing::Row>, filter: &str) {
        if !filter.is_empty() {
            let ids: Vec<_> = found.iter().filter(|row| row.id.starts_with(filter)).collect();
            if let [row] = ids.as_slice() {
                let row = (*row).clone();
                self.resume_row(node.as_deref(), &row);
                return;
            }
            // An ambiguous id remains a choice of ids, not a coincidental title match.
            if !ids.is_empty() {
                found.retain(|row| row.id.starts_with(filter));
            }
        }
        // Grouped by project: projects in the order of their newest session, newest first in each.
        let mut projects: Vec<std::path::PathBuf> = Vec::new();
        for row in &found {
            if !projects.contains(&row.cwd) {
                projects.push(row.cwd.clone());
            }
        }
        found.sort_by_key(|row| projects.iter().position(|project| *project == row.cwd));
        let modified = |row: &crate::listing::Row| row.modified_ms.and_then(|at| std::time::UNIX_EPOCH.checked_add(std::time::Duration::from_millis(u64::try_from(at).ok()?)));
        let items = found.iter().enumerate().map(|(place, row)| {
            format!("{} · {} · {} · {} · {}", place + 1, super::render::home_relative(&row.cwd), row.title, row.id, modified(row).map_or(String::new(), ago))
        });
        let items = items.collect();
        self.found = (node, found);
        self.pick("every project's sessions", items, filter, |app, choice| {
            if let Some(row) = number(&choice).and_then(|place| app.found.1.get(place).cloned()) {
                let node = app.found.0.clone();
                app.resume_row(node.as_deref(), &row);
            }
        });
    }

    // Open a host's session beside the focused one (None: this machine's), opening it again on its
    // host when it was closed.
    fn resume_row(&mut self, node: Option<&str>, row: &crate::listing::Row) {
        let ours = |slot: &super::Slot| slot.remote.as_ref().map(|remote| remote.node.as_str()) == node;
        if self.slots.iter().any(|slot| ours(slot) && slot.path.as_ref() == Some(&row.file) && slot.closing) { self.notice = Some("The session is still closing.".into()); return; }
        if row.closed { self.host_ask(node.map(str::to_string), serde_json::json!({"do": "reopen", "id": row.id}), crate::attach::client::SHORT_REPLY, super::remote::Reply::Done); }
        let slot = self.row_slot(node, row);
        self.slots[slot].closed = false;
        self.open_beside(slot);
    }

    // Delete the session shown here, then show the one after it in the list (or before, at the end).
    pub(super) fn delete_shown(&mut self) {
        let slot = self.session_index();
        let listed = self.listed();
        let at = listed.iter().position(|&index| index == slot);
        // --single shows nothing else: close() leaves a fresh session in its pane.
        let next = at.filter(|_| !self.single).and_then(|at| listed.get(at + 1).or_else(|| at.checked_sub(1).and_then(|before| listed.get(before)))).copied();
        let failed = self.delete(slot);
        if let Some(next) = next.filter(|&next| !self.slots[next].gone() && self.panes[self.focus].target != super::Target::Session(next)) {
            self.show(next);
        }
        if let Some(error) = failed {
            self.report(error);
        }
    }

    // Deletion stops the runtime before trashing the file under its lease. The close reply keeps
    // any draft in a fresh session, so a draft doesn't have to prevent deletion.
    fn delete(&mut self, slot: usize) -> Option<String> {
        if self.slots[slot].closing { return Some("The session already has a close or deletion pending.".into()); }
        self.slots[slot].deleting = true;
        self.request_close(slot);
        None
    }

    // Put a command's output in the focused pane.
    pub(super) fn report(&mut self, text: String) {
        let pane = self.focus;
        self.panes[pane].scroll = 0;
        // A report belongs in a conversation. With a scratchpad, a terminal or files in focus there is none
        // to put it in, so it goes on the status line.
        if !matches!(self.panes[self.focus].target, super::Target::Session(_)) { self.notice = Some(text); }
        else { self.focused().messages.push(report_message(text)); }
    }

    fn status(&self) -> String {
        let slot = self.current();
        let file = slot.path.as_ref().map_or("not saved yet".to_string(), |path| path.display().to_string());
        let tex = if self.tex.images() { "typeset images" } else { "Unicode text" };
        // What idle compaction did last, or why not, and where its host keeps its sessions.
        let idle = slot.host_said["idleNote"].as_str().map_or(String::new(), |note| format!("\nidle compaction: {note}"));
        let agent_dir = slot.host_said["agentDir"].as_str().unwrap_or("its host hasn't said");
        format!(
            "model      {}\nthinking   {}\nsession    {}\nfile       {file}\ncwd        {}\n{}\ncost       {}\nagent dir  {}\nTeX        {tex}{idle}",
            slot.model, slot.thinking, slot.title, slot.cwd.display(), self.context(), slot.cost.dollars(4), agent_dir
        )
    }

    // The context the last response filled, against the model's window.
    fn context(&self) -> String {
        let slot = self.current();
        let share = if slot.context_window > 0 { slot.context_tokens as f64 / slot.context_window as f64 } else { 0.0 };
        let bar_cells = 40;
        let filled = ((share * bar_cells as f64).round() as usize).min(bar_cells);
        format!("context    {} of {} tokens ({:.1}%)\n           {}{}", slot.context_tokens, slot.context_window, share * 100.0, "█".repeat(filled), "░".repeat(bar_cells - filled))
    }

    // Ask the focused session's host about the session's whole file (inspect.rs at the crate's root):
    // its prompts (/rewind), a reply (/copy), its Markdown (/export), its usage (/usage, /cost) or its
    // directory's changes (/diff). The answer is shown when it comes (inspected).
    fn inspect(&mut self, what: &'static str, mut request: Value) {
        let slot = self.current();
        if slot.path.is_none() { self.notice = Some("Nothing saved yet.".into()); return; }
        (request["do"], request["id"], request["what"]) = ("inspect".into(), slot.id.clone().into(), what.into());
        let (node, ticket) = (slot.remote.as_ref().map(|remote| remote.node.clone()), std::sync::Arc::downgrade(&slot.incarnation));
        self.host_ask(node, request, crate::attach::client::SHORT_REPLY, move |answer| super::remote::Reply::Inspected(ticket, what, answer));
    }

    // What a host said of a session's file (inspect), for the slot it was asked for while it's the one
    // in front.
    pub(super) fn inspected(&mut self, slot: usize, what: &str, answer: Value) {
        match what {
            "prompts" => {
                let prompts: Vec<(Option<String>, String)> = answer["prompts"].as_array().into_iter().flatten().map(|prompt| (prompt["parentId"].as_str().map(str::to_string), prompt["text"].as_str().unwrap_or_default().to_string())).collect();
                let items = prompts.iter().enumerate().rev().map(|(index, (_, text))| format!("{} · {}", index + 1, super::render::fit(text.lines().next().unwrap_or(""), ITEM_CHARS))).collect();
                self.rewind = prompts;
                self.pick("rewind to before", items, "", |app, choice| {
                    if let Some(index) = number(&choice) && let Some((parent, text)) = app.rewind.get(index).cloned() {
                        app.fork(Some(parent), String::new(), text, Some(index + 1));
                    }
                });
            }
            "reply" => self.notice = Some(match answer["reply"].as_str() {
                Some(text) => format!("Copied {} characters ({}).", text.chars().count(), super::clip::copy(text)),
                None => "No response to copy.".into(),
            }),
            "export" => self.notice = Some(format!("Wrote {}", answer["wrote"].as_str().unwrap_or_default())),
            "timer" => { self.notice = None; self.slots[slot].messages.push(report_message(answer["report"].as_str().unwrap_or_default().to_string())); }
            "call" => self.notice = Some(answer["warning"].as_str().map_or_else(|| "Done.".to_string(), str::to_string)),
            "diff" => match answer["diff"].as_str().filter(|diff| !diff.is_empty()) {
                Some(diff) => self.report(diff.trim_end().to_string()),
                None => self.notice = Some("No changes.".into()),
            },
            _ => {
                let plans = answer["plans"].as_str().filter(|plans| !plans.is_empty()).map_or(String::new(), |plans| format!("{plans}\n\n"));
                let stats = answer["stats"].as_object().cloned().unwrap_or_default();
                let number = |key: &str| stats.get(key).and_then(Value::as_u64).unwrap_or(0);
                let tokens = |key: &str| {
                    let known = stats.get("tokens").and_then(|tokens| tokens.get(key)).and_then(Value::as_u64).unwrap_or(0);
                    match (known, stats.get("tokensUnknown") == Some(&Value::Bool(true))) {
                        (0, true) => "unknown".into(),
                        (_, true) => format!("{known} + unknown"),
                        (_, false) => known.to_string(),
                    }
                };
                let report = format!(
                    "{plans}responses   {}\ntool calls  {}\ninput       {}\noutput      {}\ncache read  {}\ncache write {}\ncost        {}",
                    number("assistantMessages"), number("toolCalls"), tokens("input"), tokens("output"), tokens("cacheRead"), tokens("cacheWrite"),
                    crate::provider::responses::dollars(stats.get("cost").and_then(Value::as_f64).unwrap_or(0.0), stats.contains_key("costUnknown"), 4)
                );
                if self.panes.iter().any(|pane| pane.target == super::Target::Session(slot)) { self.slots[slot].messages.push(report_message(report)); } else { self.notice = Some(report); }
            }
        }
    }

    // The scale as `node`'s host has it, opened in the user's editor as a local copy (EditBuffer).
    pub(super) fn edit_scale(&mut self, node: Option<String>, answer: Result<Value, String>) {
        let made = answer.and_then(|answer| super::EditBuffer::new(&self.host.agent_dir, "json", answer["text"].as_str().unwrap_or_default()).map(|buffer| (answer["revision"].as_str().unwrap_or_default().to_string(), buffer)));
        match made {
            Ok((revision, buffer)) => self.edit = Some(super::Edit::Scale(node, revision, buffer)),
            Err(error) => self.notice = Some(format!("Cannot open the scale: {error}")),
        }
    }

    // The edited scale back to its host, written there only if it's still what was read (revision).
    // Output: the line to show meanwhile.
    pub(super) fn save_scale(&self, node: Option<String>, revision: String, buffer: super::EditBuffer) -> String {
        use base64::{Engine, engine::general_purpose::STANDARD};
        let text = match std::fs::read(&buffer.path) {
            Ok(text) => text,
            Err(error) => return format!("Cannot read the edited copy: {error}; kept at {}", buffer.keep().display()),
        };
        if crate::attach::anchor_hash(&text) == buffer.original { return "The scale is unchanged.".into(); }
        let request = serde_json::json!({"do": "host", "what": "scale", "revision": revision, "text64": STANDARD.encode(text)});
        let path = buffer.keep();
        self.host_ask(node, request, crate::attach::client::SHORT_REPLY, move |answer| super::remote::Reply::EditSaved(None, path, answer));
        "Saving the scale…".into()
    }

    // Ask the focused pane's host (this machine's when it isn't a session's) something about itself;
    // its answer is a report or a line (Reply::Said).
    fn ask_host(&mut self, request: Value) {
        let node = self.pane_place().0.map(str::to_string);
        self.host_ask(node, request, crate::attach::client::SHORT_REPLY, super::remote::Reply::Said);
    }

    // Ask the focused session's host to do something for it (`request`, the session named in it):
    // a timer or a call. What it says comes back as `what` (inspected).
    fn ask_host_of_session(&mut self, what: &'static str, mut request: Value) {
        let slot = self.current();
        // A timer is the session's, and a call is with it (or the assistant): one not made yet has
        // neither. A hangup names no session.
        let named = request.get("id").is_some() || what == "timer";
        if named && slot.path.is_none() { self.notice = Some("Send it a message first: that makes the session.".into()); return; }
        if what == "timer" { request["id"] = slot.id.clone().into(); }
        let (node, ticket) = (slot.remote.as_ref().map(|remote| remote.node.clone()), std::sync::Arc::downgrade(&slot.incarnation));
        self.notice = Some(if what == "call" { "Asking its host…" } else { "Asking its host for its timers…" }.into());
        self.host_ask(node, request, crate::attach::client::SHORT_REPLY, move |answer| super::remote::Reply::Inspected(ticket, what, answer));
    }

    // A copy of the focused session, made by its host, up to just before the entry `before` names
    // (the start when that's None inside; the end when it's None), shown in this pane, named `name`
    // when one is given, with `draft` in its editor. `rewound`: the prompt it goes back to before.
    fn fork(&mut self, before: Option<Option<String>>, name: String, draft: String, rewound: Option<usize>) {
        let source = self.current();
        if source.path.is_none() { self.notice = Some("Nothing to copy yet.".into()); return; }
        let mut request = serde_json::json!({"do": "new", "from": source.id, "name": Some(&name).filter(|name| !name.is_empty())});
        if let Some(before) = &before { request["before"] = serde_json::json!(before); }
        let node = source.remote.as_ref().map(|remote| remote.node.clone());
        let title = if name.is_empty() { super::NEW_TITLE.to_string() } else { name };
        let copy = super::Slot { cwd: source.cwd.clone(), remote: source.remote.clone(), model: source.model.clone(), thinking: source.thinking.clone(), opened: true, sending: 1, ..super::Slot::new(None, title) };
        let printed = self.printed.1;
        self.slots.push(copy);
        let slot = self.slots.len() - 1;
        self.slots[slot].draft.insert(&draft);
        self.show(slot);
        // --inline: what the copy shares with this session is in the scrollback already, and a
        // rewind says where it went back to before what follows (inline.rs).
        if self.inline {
            (self.printed, self.streamed) = ((slot, if rewound.is_some() { 0 } else { printed }), if rewound.is_some() { Default::default() } else { self.streamed });
            self.inline_notes.clear();
            if rewound.is_some() {
                self.inline_compaction_seen.clear();
            }
            self.rewound = rewound.map(|prompt| format!("rewound to before prompt {prompt}"));
        }
        let ticket = std::sync::Arc::downgrade(&self.slots[slot].incarnation);
        self.host_ask(node, request, crate::attach::client::SHORT_REPLY, move |made| super::remote::Reply::Made(ticket, made));
    }
}


// A line split into words at spaces, with a "quoted part" kept as one word (a --name with spaces).
pub(super) fn words(line: &str) -> Vec<String> {
    let mut words = vec![String::new()];
    let mut quoted = false;
    for character in line.chars() {
        match character {
            '"' => quoted = !quoted,
            ' ' if !quoted => words.push(String::new()),
            _ => words.last_mut().into_iter().for_each(|word| word.push(character)),
        }
    }
    words.retain(|word| !word.is_empty());
    words
}

// A report, as the pane keeps it: shown, never sent to the model.
pub(super) fn report_message(text: String) -> AgentMessage {
    AgentMessage::Custom(CustomMessage { custom_type: REPORT.into(), origin: crate::message::InputOrigin::Harness { name: REPORT.into() }, content: TextOrBlocks::Text(text), display: true, details: None, timestamp: crate::clock::now_ms(), steer_id: None })
}

// A transient event notice shown once in the pane and not re-appended on `Mode::Replace`.
pub(super) fn event_report_message(text: String) -> AgentMessage {
    AgentMessage::Custom(CustomMessage { custom_type: EVENT_REPORT.into(), origin: crate::message::InputOrigin::Harness { name: EVENT_REPORT.into() }, content: TextOrBlocks::Text(text), display: true, details: None, timestamp: crate::clock::now_ms(), steer_id: None })
}

// Whether `message` is a report this pane made (report_message), which no session holds.
pub(super) fn is_report(message: &AgentMessage) -> bool {
    matches!(message, AgentMessage::Custom(custom) if custom.custom_type == REPORT)
}

// The command names that start with what's typed, in /help's order (for tab).
// The command names that start with what's typed; /descent last, once it's been revealed.
pub(super) fn completions(typed: &str, descent: bool) -> Vec<&'static str> {
    let names = COMMANDS.iter().flat_map(|(names, _)| names.split(", ")).filter_map(|name| name.split(' ').next());
    let mut found: Vec<&'static str> = names.filter(|name| name.starts_with('/') && name.starts_with(typed)).collect();
    if descent && DESCENT_NAME.starts_with(typed) {
        found.push(DESCENT_NAME);
    }
    found
}

// The easter egg's name, and how long /d has to sit typed before the list shows it: long enough
// that nobody passing through to /diff or /delete sees it.
const DESCENT_NAME: &str = "/descent";
pub(super) const DESCENT_REVEAL: std::time::Duration = std::time::Duration::from_secs(12);

// Whether a draft is on the way to /descent: /d at least, and nothing else after.
pub(super) fn toward_descent(draft: &str) -> bool {
    draft.len() >= 2 && DESCENT_NAME.starts_with(draft)
}

// How long ago a time was, as a picker says it: "3m ago".
fn ago(modified: std::time::SystemTime) -> String {
    let elapsed = modified.elapsed().unwrap_or_default();
    format!("{} ago", super::render::duration(elapsed))
}

// The number a list entry starts with ("3 · title"), as an index.
fn number(choice: &str) -> Option<usize> {
    choice.split(' ').next()?.parse::<usize>().ok()?.checked_sub(1)
}
