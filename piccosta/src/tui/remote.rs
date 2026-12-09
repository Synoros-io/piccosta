// The hosts of sessions: this machine's session host (service.rs), and the fabric's other nodes',
// asked the same things the same way (host_ask): to list, make, clear and give their models. Each
// host lists its sessions (listing.rs at the crate's root) and the sidebar shows every host's rows
// the same way (host_listed), a node's beside this machine's; a session pane shows any of them the
// same way (attach.rs).
// Each node's own piccosta answers `piccosta remote` (remote.rs at the crate's root) through an
// offered program or legacy SSH (`remote.command` wins). The nodes are what `remote.nodes` prints
// (`costa nodes --json` unless set). A session's agent runs on its node, as the account there.

use super::{App, Slot, Target, Update, render};
use crate::listing::Row;
use crate::{
    attach::client::{LIST_REPLY, Models, SHORT_REPLY},
    costa::{SessionHost, legacy, panes, terminals},
    provider::THINKING_LEVELS,
};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

// How often the nodes are asked for their sessions. Each ask opens a carrier, and one to a node
// that's asleep costs a connect timeout: twice a
// minute keeps the list fresh without either piling up. No round starts while one is out.
const LIST_EVERY: Duration = Duration::from_secs(30);
// How often this machine's host is asked: every tick (two seconds) while one of its sessions here
// works or has agents running, so their rows come and go as they do; else every fifth, which still
// finds what other piccostas start. One ask is out at a time.
const HERE_BUSY_EVERY: Duration = super::AGENT_SCAN;
const HERE_IDLE_EVERY: Duration = super::AGENT_SCAN.saturating_mul(5);
// How much of a node's error the sidebar keeps: the first line, as much as a wide sidebar shows.
const MAX_STATE: usize = 120;

// The fabric's other nodes, in the order the nodes command gave them, and when they were last asked.
#[derive(Default)]
pub(super) struct Fabric {
    pub nodes: Vec<Node>,
    // This machine's host as a node is: when it was last asked, whether an ask is out, and why its
    // last failed.
    here: Node,
    here_asked: Option<Instant>,
    pub terminals: terminals::Rows,
    asked: Option<Instant>,
    asking_terminals: bool,
    // Whether a round of terminal lists has come back since the start (it takes 20 to 35 s over
    // a relay), and a /term waiting for its node's list, tried again with each round: until a
    // node lists its tmux sessions, `/term archbox t2` can't tell the person's t2 from a new
    // terminal named t2.
    pub terminals_listed: bool,
    pub waiting_term: Option<String>,
    // The machine chosen for each project's new sessions and terminals (state.rs machines).
    pub machines: std::collections::BTreeMap<PathBuf, String>,
}
#[derive(Default)]
pub(super) struct Node {
    pub name: String,
    // Why its last ask for sessions failed; empty when it answered or hasn't yet.
    state: String,
    asking: bool,
    // Its home, as its last list said.
    home: Option<PathBuf>,
}

// A session on another node, as its slot keeps it besides its file there (the slot's path): the
// node, and the project its node groups it under (its directory until the node lists it).
#[derive(Clone)]
pub(super) struct Remote { pub node: String, pub project: PathBuf }
impl Remote {
    pub fn new(node: &str, project: PathBuf) -> Self { Self { node: node.into(), project } }
}

// A host's answers.
pub(super) enum Reply {
    Nodes(Result<Vec<String>, String>),
    // A host's rows (None: this machine's).
    Listed(Option<String>, Result<Listed, String>),
    Terminals(terminals::Rows),
    // A session made for a slot's first message (create): that slot's ticket, and the session.
    Made(Weak<()>, Result<Made, String>),
    // /clear, done by the session's host: the ticket of the slot left, and the session that took
    // its place.
    Cleared(Weak<()>, Result<Made, String>),
    // A session's host's models: that session's ticket, what they're chosen for, and what was typed
    // after the command.
    Models(Weak<()>, Chosen, String, Result<Models, String>),
    // A session closed by its host (and, deleted, its file moved to the trash here): its ticket.
    Closed(Weak<()>, Result<(), String>),
    // The assistant a host found (/assistant), made there when there was none: its host.
    Pointed(Option<String>, Result<Pointed, String>),
    // A picker's list (host_list): its ticket, the host, which list, and the filter typed.
    Picked(Weak<()>, Option<String>, Picked, String, Result<Listed, String>),
    Folders(Weak<()>, Result<Directories, String>),
    NewDirectory(NewDirectory, Result<Directories, String>),
    ScratchRead(usize, Weak<()>, Result<Value, String>),
    ScratchEdit(usize, Weak<()>, Result<crate::costa::scratch::Snapshot, String>),
    ScratchAppended(usize, String, Result<Value, String>),
    // An edit saved on its host: the scratchpad's (its board) or the scale's, and the local copy.
    EditSaved(Option<usize>, PathBuf, Result<Value, String>),
    // The scale as a host has it, for /scale edit, and that host.
    ScaleFile(Option<String>, Result<Value, String>),
    // A host's probe of an endpoint /models add names: the add's flow, and the addition as probed.
    ModelProbe(u64, Result<Value, String>),
    // An answer only shown when it's an error.
    Done(Result<Value, String>),
    // A host's answer about itself: a report for the focused pane, or a line.
    Said(Result<Value, String>),
    // The session a command line named (-r, --session; none: -c's latest here) as this machine's
    // host found it, for the slot it opens in.
    Found(Weak<()>, Option<String>, Result<Listed, String>),
    // What a host said of a session's file (commands.rs inspect): the slot's ticket, and what was asked.
    Inspected(Weak<()>, &'static str, Result<Value, String>),
}

// What a host's models are asked for: /model, /effort (its levels), /pair or /trio.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Chosen { Model, Effort, Pair, Trio }

// The lists a picker asks a host for (host_list).
#[derive(Clone, Copy)]
pub(super) enum Picked { Resume, All, Projects }

// What a loading picker says until its host's list comes.
pub(super) const LOADING_TITLE: &str = "loading sessions · esc cancels";

// `piccosta remote`'s answer to a list: the node's sidebar rows, and its home (a node from before
// it said so has none), so its sessions there group under `~` as this machine's do in this one's.
#[derive(Deserialize)]
pub(super) struct Listed { sessions: Vec<Row>, #[serde(default)] home: Option<PathBuf>, #[serde(default)] dirs: Vec<PathBuf>, #[serde(default, rename = "noModels")] no_models: bool }

#[derive(Deserialize)]
pub(super) struct Directories { dirs: Vec<String>, resolved: Option<PathBuf>, home: PathBuf }

pub(super) struct NewDirectory {
    pub node: Option<String>,
    pub typed: String,
    pub args: Option<Box<(crate::cli::Args, Vec<String>)>>,
    pub beside: bool,
}

// The assistant as its host names it (service.rs assistant): its file, directory and title.
#[derive(Deserialize)]
pub(super) struct Pointed { file: Option<PathBuf>, cwd: PathBuf, title: String }

// A host's answer to a session made: its file and folder there, and a line for the person when
// --use found none of its models served. A copy with nothing in it has no file (remote.rs fork).
#[derive(Deserialize)]
pub(super) struct Made { file: Option<String>, cwd: PathBuf, #[serde(default)] said: Option<String> }

impl App {
    // Ask the host of `node` (None: this machine's session host) one thing, off this thread: the
    // same request either way, through the socket here or the node's carrier there, its answer at
    // most `bound` bytes from a node. `reply` makes the update of what it said.
    pub(super) fn host_ask<T: DeserializeOwned + 'static>(&self, node: Option<String>, request: Value, bound: u64, reply: impl FnOnce(Result<T, String>) -> Reply + Send + 'static) {
        let (agent_dir, sender) = (self.host.agent_dir.clone(), self.sender.clone());
        tokio::spawn(async move {
            let said = match node {
                // A host that has to start first gets as long as an open does; `/call` gets its
                // full readiness budget so a cold voice start isn't falsely timed out.
                None => {
                    let wait = if request["do"] == "call" { crate::voice::CALL_WAIT } else { crate::service::OPEN_WAIT };
                    tokio::task::spawn_blocking(move || crate::service::ask(request, wait)).await.map_err(|error| error.to_string()).and_then(|answer| answer)
                        .and_then(|answer| serde_json::from_value(answer).map_err(|error| format!("the session host answered something else: {error}")))
                }
                Some(node) => SessionHost::new(&agent_dir, &node).request(request, bound).await
                    .and_then(|printed| serde_json::from_slice(&printed).map_err(|error| format!("the node's piccosta answered something else: {error}"))),
            };
            let _ = sender.send((0, Update::Remote(Box::new(reply(said)))));
        });
    }

    // The slot a ticket is for, while it holds that session.
    pub(super) fn slot_of(&self, ticket: &Weak<()>) -> Option<usize> {
        self.slots.iter().position(|slot| ticket.ptr_eq(&Arc::downgrade(&slot.incarnation)))
    }

    // A host's sidebar request (None: this machine's), asked from this terminal's directory (a
    // node's under its home, as ~), with the sessions open here from that host, whose rows come
    // back whatever the scope.
    fn list_request(&self, node: Option<&str>) -> Value {
        let kept = |slot: &Slot| slot.opened || !slot.draft.text.is_empty();
        let also: Vec<&str> = self.slots.iter().filter(|slot| slot.remote.as_ref().map(|remote| remote.node.as_str()) == node && slot.path.is_some() && !slot.id.is_empty() && kept(slot)).map(|slot| slot.id.as_str()).collect();
        let cwd = if node.is_some() { render::home_relative(&self.host.cwd) } else { self.host.cwd.to_string_lossy().into_owned() };
        json!({"do": "list", "scope": "sidebar", "cwd": cwd, "also": also})
    }

    // Each tick: this machine's host is asked for its rows when due, and a round of the nodes when
    // one is due.
    pub(super) fn list_tick(&mut self) {
        let busy = self.slots.iter().any(|slot| slot.remote.is_none() && (slot.busy() || !slot.agents.is_empty()));
        let every = if busy { HERE_BUSY_EVERY } else { HERE_IDLE_EVERY };
        if !self.remote.here.asking && self.remote.here_asked.is_none_or(|at| at.elapsed() >= every) {
            (self.remote.here_asked, self.remote.here.asking) = (Some(Instant::now()), true);
            self.host_ask(None, self.list_request(None), LIST_REPLY, |listed| Reply::Listed(None, listed));
        }
        if self.single || self.remote.asked.is_some_and(|at| at.elapsed() < LIST_EVERY) || self.remote.nodes.iter().any(|node| node.asking) || self.remote.asking_terminals { return; }
        self.remote.asked = Some(Instant::now());
        self.remote.asking_terminals = true;
        let (agent_dir, sender) = (self.host.agent_dir.clone(), self.sender.clone());
        tokio::spawn(async move {
            let catalog = legacy::catalog(&agent_dir).await;
            let (here, nodes) = catalog.as_ref().map_or((None, &[][..]), |(here, nodes)| (here.as_deref(), nodes.as_slice()));
            // Don't hold a journal listing up while costa inventories tmux on the nodes.
            let result = catalog.as_ref().map(|(_, nodes)| nodes.clone()).map_err(Clone::clone);
            if sender.send((0, Update::Remote(Box::new(Reply::Nodes(result))))).is_ok() {
                let rows = terminals::list(&agent_dir, here, nodes).await;
                let _ = sender.send((0, Update::Remote(Box::new(Reply::Terminals(rows)))));
            }
        });
    }

    pub(super) fn remote_reply(&mut self, reply: Reply) {
        match reply {
            Reply::Nodes(Ok(names)) => {
                self.remote.nodes.retain(|node| names.contains(&node.name));
                for name in names {
                    match self.remote.nodes.iter_mut().find(|node| node.name == name) {
                        Some(node) => node.asking = true,
                        None => self.remote.nodes.push(Node { name: name.clone(), asking: true, ..Node::default() }),
                    }
                    let request = self.list_request(Some(&name));
                    self.host_ask(Some(name.clone()), request, LIST_REPLY, move |listed| Reply::Listed(Some(name), listed));
                }
            }
            // The nodes stay as they were; a machine without costa has none, and so no fabric rows.
            Reply::Nodes(Err(_)) => {}
            Reply::Listed(node, result) => self.host_listed(node.as_deref(), result),
            Reply::Picked(ticket, node, kind, filter, result) => {
                if !ticket.ptr_eq(&Arc::downgrade(&self.picker_ticket)) || self.picker.is_none() { return; }
                let listed = match result {
                    Ok(listed) => listed,
                    Err(error) => { self.picker = None; self.notice = Some(format!("No list: {error}")); return; }
                };
                self.picker = None;
                match kind {
                    Picked::Resume => self.sessions_ready(node.as_deref(), &listed.sessions, &filter),
                    Picked::All => self.all_sessions_ready(node, listed.sessions, &filter),
                    // This machine's host has no model: the nodes' folders, when any node listed one.
                    Picked::Projects if listed.no_models && node.is_none() && self.offer_node_projects() => {}
                    Picked::Projects => self.projects_ready(node, listed.home, listed.sessions, listed.dirs),
                }
            }
            Reply::Folders(ticket, result) => {
                if !ticket.ptr_eq(&Arc::downgrade(&self.picker_ticket)) { return; }
                let Some(folders) = self.picker.as_mut().and_then(|picker| picker.free.as_mut()) else { return };
                folders.in_flight = false;
                folders.choices = result.map(|answer| answer.dirs).unwrap_or_default();
                self.folder_choices();
            }
            Reply::NewDirectory(place, result) => self.new_directory_ready(place, result),
            Reply::ScratchRead(board, ticket, result) => self.scratch_read(board, ticket, result),
            Reply::ScratchEdit(board, ticket, result) => self.edit_scratch(board, ticket, result),
            Reply::ScratchAppended(board, text, result) => self.appended(board, text, result),
            Reply::EditSaved(board, path, result) => self.edit_saved(board, path, result),
            Reply::ScaleFile(node, result) => self.edit_scale(node, result),
            Reply::ModelProbe(flow, result) => self.probed_model(flow, result),
            Reply::Done(Err(error)) => self.notice = Some(error),
            // The first row is the session; none named and none found is a new session here, which
            // what was typed meanwhile makes.
            Reply::Found(ticket, named, result) => {
                let Some(slot) = self.slot_of(&ticket) else { return };
                self.slots[slot].sending -= 1;
                match result.map(|listed| listed.sessions.into_iter().next()) {
                    Ok(Some(row)) => {
                        // --use shapes a session its host makes; one found opens as it is.
                        if self.slots[slot].flags.as_deref().is_some_and(|flags| crate::cli::parse(flags).use_scale.is_some()) {
                            self.notice = Some(format!("--use picks a new session's model and kind; “{}” opened as it was.", row.title));
                        }
                        let index = self.row_slot(None, &row);
                        for pane in self.panes.iter_mut().filter(|pane| pane.target == Target::Session(slot)) { pane.target = Target::Session(index); }
                        let (outbox, draft) = (std::mem::take(&mut self.slots[slot].outbox), std::mem::take(&mut self.slots[slot].draft));
                        let view = &mut self.slots[index];
                        (view.opened, view.outbox, view.draft) = (true, outbox, draft);
                        self.slots[slot].opened = false;
                    }
                    Ok(None) if named.is_none() => {}
                    Ok(None) => self.notice = Some(format!("No session matches \"{}\" (an id, the start of one, or a name); this is a new one.", named.unwrap_or_default())),
                    Err(error) => self.notice = Some(format!("The session host didn't find it: {error}; this is a new one.")),
                }
                if self.slots[slot].opened && !self.slots[slot].outbox.is_empty() { self.create(slot); }
                self.attach_shown();
            }
            Reply::Inspected(ticket, what, result) => {
                let Some(slot) = self.slot_of(&ticket) else { return };
                match result {
                    Ok(answer) => self.inspected(slot, what, answer),
                    Err(error) => self.notice = Some(error),
                }
            }
            Reply::Done(Ok(_)) => {}
            Reply::Said(Err(error)) => self.notice = Some(error),
            Reply::Said(Ok(answer)) => match answer["report"].as_str() {
                Some(report) => self.report(report.to_string()),
                None => self.notice = answer["said"].as_str().map(str::to_string),
            },
            Reply::Models(ticket, model, typed, result) => self.host_models(ticket, model, &typed, result),
            Reply::Closed(ticket, result) => if let Some(slot) = self.slot_of(&ticket) { self.update(slot, Update::Closed(ticket, result)); },
            Reply::Pointed(_, Err(error)) => self.notice = Some(format!("Not opened: {error}")),
            Reply::Pointed(node, Ok(pointed)) => {
                self.notice = None;
                let Some(file) = pointed.file else { self.notice = Some("The session host named no assistant.".into()); return };
                let ours = |slot: &Slot| slot.remote.as_ref().map(|remote| remote.node.as_str()) == node.as_deref();
                let found = self.slots.iter().position(|slot| ours(slot) && slot.path.as_ref() == Some(&file));
                let slot = found.unwrap_or_else(|| {
                    let remote = node.as_deref().map(|node| Remote::new(node, self.remote_local(node, &pointed.cwd)));
                    self.slots.push(Slot { cwd: pointed.cwd.clone(), saved: true, remote, ..Slot::new(Some(file), pointed.title) });
                    self.slots.len() - 1
                });
                self.open_beside(slot);
            }
            Reply::Terminals(rows) => {
                self.remote.asking_terminals = false;
                self.remote.terminals = rows;
                self.remote.terminals_listed = true;
                if let Some(argument) = self.remote.waiting_term.take() {
                    self.notice = None;
                    self.term(&argument);
                }
            }
            Reply::Made(ticket, result) => {
                let Some(slot) = self.slot_of(&ticket) else { return };
                self.slots[slot].sending -= 1;
                match result {
                    // A copy with nothing in it: it stays the new session it already is.
                    Ok(Made { file: None, .. }) => self.attach_shown(),
                    Ok(Made { file: Some(file), cwd, said }) => {
                        if let Some(said) = said { self.slots[slot].messages.push(super::commands::report_message(said)); }
                        let node = self.slots[slot].remote.as_ref().map(|remote| remote.node.clone());
                        let remote = node.map(|node| Remote::new(&node, self.remote_local(&node, &cwd)));
                        let view = &mut self.slots[slot];
                        if remote.is_some() { view.remote = remote; }
                        (view.id, view.path, view.cwd, view.saved, view.opened) = (crate::session::id_of(Path::new(&file)), Some(file.into()), cwd, true, true);
                        self.attach_shown();
                    }
                    // What was typed for it goes back into its draft.
                    Err(error) => {
                        let view = &mut self.slots[slot];
                        for text in std::mem::take(&mut view.outbox) { view.draft.insert(&text); }
                        self.notice = Some(format!("No session made for it: {error}. What you typed is back in the draft."));
                    }
                }
                if self.slots[slot].closing { self.close_requested(slot); }
            }
            // The new session is shown where the one left was, and the row of the one left goes (it's
            // closed on its host, which still has it for /resume).
            Reply::Cleared(ticket, result) => {
                let Some(left) = self.slot_of(&ticket) else { return };
                self.slots[left].closing = false;
                let made = match result {
                    Ok(made) => made,
                    Err(error) => { self.notice = Some(format!("Not cleared: {error}")); return; }
                };
                let node = self.slots[left].remote.as_ref().map(|remote| remote.node.clone());
                let slot = self.slots.len();
                let draft = std::mem::take(&mut self.slots[left].draft);
                self.slots.push(Slot { draft, cwd: made.cwd.clone(), remote: node.map(|node| Remote::new(&node, self.remote_local(&node, &made.cwd))), opened: true, saved: true, ..Slot::new(made.file.map(PathBuf::from), super::NEW_TITLE.into()) });
                for pane in self.panes.iter_mut().filter(|pane| pane.target == Target::Session(left)) { pane.target = Target::Session(slot); }
                if self.close(left) { self.slots[left].path = None; }
                self.notice = None;
                self.attach_shown();
            }
        }
    }

    // A host's rows (None: this machine's), each made a slot (one already here is brought up to
    // date, and back if it had gone), grouped under the project its host put it in; a run another
    // session started goes under that session's row. Rows it no longer lists go unless they're open
    // here; an open one closed or gone there is marked, and goes when it's off screen with nothing
    // typed or running. An error is kept for the sidebar's line of hosts that didn't answer, and the
    // rows stay as they were. An open row's title, directory and state come from its attachment,
    // which says them as they change.
    fn host_listed(&mut self, node: Option<&str>, result: Result<Listed, String>) {
        let known = match node { Some(node) => self.remote.nodes.iter_mut().find(|known| known.name == node), None => Some(&mut self.remote.here) };
        let Some(known) = known else { return };
        known.asking = false;
        let listed = match result {
            Ok(listed) => listed,
            Err(error) => { known.state = render::fit(error.lines().next().filter(|line| !line.is_empty()).unwrap_or("it failed"), MAX_STATE); return; }
        };
        known.state.clear();
        let Listed { sessions: rows, home, .. } = listed;
        if node.is_some() { known.home = home; }
        let ours = |slot: &Slot| slot.remote.as_ref().map(|remote| remote.node.as_str()) == node;
        // Install the parent rows before looking for them, whichever order the host sent them in.
        for row in rows.iter().filter(|row| row.agent_of.is_none()) {
            let index = self.row_slot(node, row);
            self.slots[index].parent = None;
        }
        for row in rows.iter().filter(|row| row.agent_of.is_some()) {
            if self.slots.iter().any(|slot| ours(slot) && !slot.gone() && Some(&slot.id) == row.agent_of.as_ref()) { self.row_slot(node, row); }
        }
        // Each row's runs going now, and each run's row under the session that started it.
        for index in 0..self.slots.len() {
            if !ours(&self.slots[index]) || self.slots[index].id.is_empty() { continue; }
            let id = self.slots[index].id.clone();
            self.slots[index].agents = rows.iter().filter(|row| row.agent_of.as_deref() == Some(id.as_str())).map(|row| (row.file.clone(), row.job.clone())).collect();
            for row in rows.iter().filter(|row| row.agent_of.as_deref() == Some(id.as_str())) {
                if let Some(child) = self.slots.iter().position(|slot| ours(slot) && slot.path.as_ref() == Some(&row.file)) { self.slots[child].parent = Some(index); }
            }
        }
        let files: Vec<&PathBuf> = rows.iter().map(|row| &row.file).collect();
        for index in 0..self.slots.len() {
            let on_screen = self.panes.iter().any(|pane| pane.target == Target::Session(index));
            let slot = &mut self.slots[index];
            if !ours(slot) || slot.path.as_ref().is_none_or(|path| files.contains(&path)) && !slot.closed { continue; }
            // Asked for and not there: deleted on its host.
            if (slot.opened || !slot.draft.text.is_empty()) && slot.path.as_ref().is_some_and(|path| !files.contains(&path)) { slot.closed = true; }
            if !slot.opened && !on_screen { slot.path = None; continue; }
            if slot.closed && !on_screen && !slot.busy() && slot.draft.text.is_empty() && self.close(index) { self.slots[index].path = None; }
        }
    }

    // The slot of a host's row (None: this machine's), made when there's none, brought up to date
    // with what the host says of it: where it is, its model, whether it's closed, and, while
    // nothing here is attached to it, its title, directory and state.
    pub(super) fn row_slot(&mut self, node: Option<&str>, row: &Row) -> usize {
        let ours = |slot: &Slot| slot.remote.as_ref().map(|remote| remote.node.as_str()) == node;
        let remote = node.map(|node| Remote::new(node, self.remote_local(node, &row.cwd)));
        let index = self.slots.iter().position(|slot| ours(slot) && slot.path.as_ref() == Some(&row.file)).unwrap_or_else(|| {
            self.slots.push(Slot::new(Some(row.file.clone()), String::new()));
            self.slots.len() - 1
        });
        let slot = &mut self.slots[index];
        (slot.path, slot.remote, slot.id) = (Some(row.file.clone()), remote, row.id.clone());
        slot.closed = row.closed;
        slot.modified = row.modified_ms.and_then(|at| std::time::UNIX_EPOCH.checked_add(Duration::from_millis(u64::try_from(at).ok()?)));
        if slot.model.is_empty() { slot.model = row.model.clone(); }
        if slot.attachment.is_none() {
            (slot.title, slot.cwd) = (row.title.clone(), row.cwd.clone());
            slot.running = row.running;
            slot.observe_work(row.working, &Value::Null);
        }
        index
    }

    // A picker's list from a host (None: this machine's): /resume of a project's sessions, every
    // session, or /new's projects. Asked of the focused session's host (/new: this machine's), from
    // the focused session's directory as that host names it; shown loading meanwhile. Dropped when
    // the picker has gone or another took its place.
    pub(super) fn host_list(&mut self, kind: Picked, filter: &str) {
        let node = self.pane_place().0.map(str::to_string);
        let cwd = self.host_base(node.as_deref());
        let scope = match kind { Picked::Resume => "resume", Picked::All => "all", Picked::Projects => "projects" };
        self.pick(LOADING_TITLE, Vec::new(), filter, |_, _| {});
        let (ticket, filter) = (Arc::downgrade(&self.picker_ticket), filter.to_string());
        let asked = node.clone();
        self.host_ask(node, json!({"do": "list", "scope": scope, "cwd": cwd}), LIST_REPLY, move |listed| Reply::Picked(ticket, asked, kind, filter, listed));
    }

    // Use the focused pane's path only for its own host. A different node starts from its home.
    pub(super) fn host_base(&self, node: Option<&str>) -> PathBuf {
        let (focused, cwd) = self.pane_place();
        if node == focused && !cwd.as_os_str().is_empty() { return cwd.to_path_buf(); }
        if node.is_none() { self.host.cwd.clone() } else { PathBuf::from("~") }
    }

    // Coalesce typing while the last completion is in flight. The picker hides an answer as soon
    // as its query no longer matches, and a ticket keeps it out of a replacement picker.
    pub(super) fn folder_choices(&mut self) {
        let Some(picker) = &mut self.picker else { return };
        let query = picker.folder_query().to_string();
        let Some(folders) = &mut picker.free else { return };
        if folders.in_flight || query.is_empty() || folders.asked == query { return; }
        folders.in_flight = true;
        folders.asked = query.clone();
        let (node, base) = (folders.node.clone(), folders.base.clone());
        let ticket = Arc::downgrade(&self.picker_ticket);
        self.host_ask(node, json!({"do": "list", "scope": "dirs", "cwd": base, "query": query}), SHORT_REPLY, move |answer| Reply::Folders(ticket, answer));
    }

    pub(super) fn new_directory(&mut self, place: NewDirectory, base: PathBuf) {
        self.host_ask(place.node.clone(), json!({"do": "list", "scope": "dirs", "cwd": base, "query": place.typed, "exact": true}), SHORT_REPLY, move |answer| Reply::NewDirectory(place, answer));
    }

    fn new_directory_ready(&mut self, place: NewDirectory, answer: Result<Directories, String>) {
        let answer = match answer {
            Ok(answer) => answer,
            Err(error) => { self.notice = Some(error); return; }
        };
        let Some(cwd) = answer.resolved else { self.notice = Some(format!("No directory {} on that host.", place.typed)); return; };
        let args = place.args.map(|args| *args);
        let slot = if let Some(node) = place.node {
            let local = cwd.strip_prefix(&answer.home).map_or_else(|_| cwd.clone(), |path| crate::config::home().join(path));
            let model = args.as_ref().and_then(|(args, _)| crate::cli::model_name(args)).unwrap_or_default();
            let thinking = args.as_ref().and_then(|(args, _)| args.thinking.clone()).unwrap_or_default();
            let team = args.as_ref().and_then(|(args, _)| args.team.clone()).unwrap_or_default();
            let title = args.as_ref().and_then(|(args, _)| args.name.clone()).unwrap_or_else(|| super::NEW_TITLE.into());
            self.slots.push(Slot { cwd, remote: Some(Remote::new(&node, local)), model, thinking, team, flags: args.map(|(_, words)| words), opened: true, ..Slot::new(None, title) });
            self.slots.len() - 1
        } else {
            let Some(slot) = self.new_session_in(Some(cwd), args, true) else { return };
            slot
        };
        if place.beside { self.open_beside(slot); } else { self.show(slot); }
    }

    // A path on `node` as this machine names the same place: one under the node's home is the same
    // path under this home (~/projects/x is one project on every machine); any other is as it is.
    pub(super) fn remote_local(&self, node: &str, path: &Path) -> PathBuf {
        let home = self.remote.nodes.iter().find(|known| known.name == node).and_then(|known| known.home.as_deref());
        home.and_then(|home| path.strip_prefix(home).ok()).map_or_else(|| path.to_path_buf(), |rest| crate::config::home().join(rest))
    }

    // The machine new sessions and terminals in `project` start on (None: this one): the one chosen
    // for it, else the machine of its newest session among `listed` (the sidebar's rows).
    pub(super) fn project_machine(&self, project: &Path, listed: &[usize]) -> Option<String> {
        if let Some(chosen) = self.remote.machines.get(project) { return (!chosen.is_empty()).then(|| chosen.clone()); }
        let newest = listed.iter().filter(|&&index| self.project_of(index) == project).max_by_key(|&&index| self.slots[index].modified)?;
        self.slots[*newest].remote.as_ref().map(|remote| remote.node.clone())
    }

    // The focused session's project: the machine its new sessions and terminals start on, and its
    // folder as /new takes it there (~ is the home of whichever machine it is). None when the
    // focused pane isn't a session.
    pub(super) fn project_place(&self) -> Option<(Option<String>, String)> {
        let Target::Session(slot) = self.panes[self.focus].target else { return None };
        let project = self.project_of(slot);
        Some((self.project_machine(project, &self.listed()), render::home_relative(project)))
    }

    // A bare /new in the focused session's project, made on the project's machine in its folder
    // there, as `/new MACHINE:"FOLDER"` makes it. Output: false when the project's machine is this
    // one and so is the focused session, which leaves /new its folder picker here.
    pub(super) fn new_in_project(&mut self) -> bool {
        let Some((machine, folder)) = self.project_place() else { return false };
        if machine.is_none() && self.slots[self.session_index()].remote.is_none() { return false; }
        self.command(&format!("new {}:\"{folder}\"", machine.as_deref().unwrap_or("here")))
    }

    // Step `project` to the next machine for its new sessions and terminals: this one, then the
    // fabric's others in costa's order, round again. A machine gone from the fabric steps to this one.
    pub(super) fn remote_next_machine(&mut self, project: &Path) {
        let machines: Vec<&str> = std::iter::once("").chain(self.remote.nodes.iter().map(|node| node.name.as_str())).collect();
        let current = self.project_machine(project, &self.listed()).unwrap_or_default();
        let next = machines[machines.iter().position(|machine| *machine == current).map_or(0, |at| at + 1) % machines.len()].to_string();
        let said = if next.is_empty() { "this machine" } else { next.as_str() };
        self.notice = Some(format!("New sessions and terminals in {} start on {said}.", render::home_relative(project)));
        self.remote.machines.insert(project.to_path_buf(), next);
    }

    // The hosts whose last ask for sessions failed, each with why, in one line; None when all answered.
    pub(super) fn remote_unanswered(&self) -> Option<String> {
        let here = Some(&self.remote.here).filter(|here| !here.state.is_empty()).map(|here| format!("this machine: {}", here.state));
        let failed: Vec<String> = here.into_iter().chain(self.remote.nodes.iter().filter(|node| !node.state.is_empty()).map(|node| format!("{}: {}", node.name, node.state))).collect();
        (!failed.is_empty()).then(|| failed.join(" · "))
    }

    // /new NODE:FOLDER (or a bare /new from a node's pane): a session on that node, made by its host
    // when its first message is sent (create), as one here is. Output: false for this machine, so
    // the local directory picker and all its options stay.
    pub(super) fn remote_new(&mut self, argument: &str, beside: bool) -> bool {
        let words = super::commands::words(argument);
        let positional = words.first().filter(|word| !word.starts_with('-'));
        let typed = positional.map_or("", String::as_str);
        let (node, base) = self.pane_place();
        let (node, base, dir) = if let Some((node, dir)) = panes::explicit(typed) {
            if node == "here" { return false; }
            (node, self.host_base(Some(node)), dir)
        } else if let Some(node) = node {
            (node, if base.as_os_str().is_empty() { PathBuf::from("~") } else { base.to_path_buf() }, typed)
        } else {
            return false;
        };
        let flags = words[usize::from(positional.is_some())..].to_vec();
        let args = crate::cli::parse(&flags);
        if let Some(error) = args.errors.first() {
            self.notice = Some(error.clone());
            return true;
        }
        let place = NewDirectory { node: Some(node.to_string()), typed: dir.to_string(), args: (!flags.is_empty()).then(|| Box::new((args, flags))), beside };
        self.new_directory(place, base);
        true
    }

    // A command that changes the focused session, the same for one here and one on a node: its
    // host does it. /compact takes what to keep, or nothing; /rename its name; /effort a level;
    // /clear is done whole by its host (remote.rs at the crate's root, "clear"), which answers with
    // the session that took its place. /model, and /effort without a level, choose from the list
    // its host gives (host_models). A session not made yet keeps its model, level and name for
    // when it's made (create).
    pub(super) fn session_command(&mut self, name: &str, argument: &str) {
        let slot = self.session_index();
        let view = &self.slots[slot];
        let (node, ticket) = (view.remote.as_ref().map(|remote| remote.node.clone()), Arc::downgrade(&view.incarnation));
        match name {
            "compact" => self.session_input(name, json!({"do": "compact", "focus": argument})),
            "clear" => {
                let Some(file) = view.path.clone() else { self.notice = Some("It's a new session already.".into()); return };
                let request = json!({"do": "clear", "file": file, "name": argument});
                self.slots[slot].closing = true;
                self.slots[slot].hold_outbox();
                self.host_ask(node, request, SHORT_REPLY, move |made| Reply::Cleared(ticket, made));
                self.notice = Some("Clearing it…".into());
            }
            "name" | "rename" if argument.is_empty() => self.notice = Some(format!("This session is “{}”; /rename <name> changes it.", view.title)),
            "name" | "rename" => self.session_setting("name", argument),
            "thinking" | "effort" if THINKING_LEVELS.contains(&argument) => self.session_setting("thinking", argument),
            _ => {
                let chosen = match name { "model" => Chosen::Model, "pair" => Chosen::Pair, "trio" => Chosen::Trio, _ => Chosen::Effort };
                let typed = argument.to_string();
                self.host_ask(node, json!({"do": "models"}), SHORT_REPLY, move |models| Reply::Models(ticket, chosen, typed, models));
                self.notice = Some("Asking for its models…".into());
            }
        }
    }

    // A host's models arrived for /model or /effort on one of its sessions: offered as a list (pick:
    // what was typed after the command picks at once when it names one), with the session's present
    // choice selected. Dropped when that session is no longer the one in front, since a choice made
    // then would land on another session.
    fn host_models(&mut self, ticket: Weak<()>, chosen: Chosen, typed: &str, result: Result<Models, String>) {
        let Target::Session(slot) = self.panes[self.focus].target else { return };
        if !ticket.ptr_eq(&Arc::downgrade(&self.slots[slot].incarnation)) { return; }
        let models = match result {
            Ok(models) => models.models,
            Err(error) => { self.notice = Some(format!("Its models didn't come: {error}")); return; }
        };
        self.notice = None;
        let (current_model, current_level) = (self.slots[slot].model.clone(), self.slots[slot].thinking.clone());
        if matches!(chosen, Chosen::Pair | Chosen::Trio) {
            // pick takes a plain function, so one for each.
            let (title, apply): (_, fn(&mut App, String)) = match chosen {
                Chosen::Pair => ("pair with", |app, model| app.set_team(crate::host::Team { models: vec![model], pair: true })),
                _ => ("trio with", |app, model| app.set_team(crate::host::Team { models: vec![model], pair: false })),
            };
            self.pick(title, models.into_iter().map(|model| model.name).collect(), typed, apply);
        } else if chosen == Chosen::Model {
            self.pick("model", models.into_iter().map(|model| model.name).collect(), typed, |app, model| app.session_setting("model", &model));
            self.select(&current_model);
        } else {
            // The levels the session's model takes there; all of them when the host doesn't list it.
            // A row not opened yet names its model without the provider.
            let named = |model: &crate::attach::client::ModelChoice| model.name == current_model || model.name.rsplit('/').next() == Some(current_model.as_str());
            let levels = models.into_iter().find(named).map(|model| model.levels);
            let levels = levels.unwrap_or_else(|| THINKING_LEVELS.iter().map(|level| level.to_string()).collect());
            self.pick("thinking", levels, typed, |app, level| app.session_setting("thinking", &level));
            self.select(&current_level);
        }
    }

    // Set the focused session's model, thinking level ("auto": its host's default) or name. Its host
    // also keeps a model or level picked as what its new sessions start on (as Claude Code's /model
    // and /effort save them). A session not made yet takes it
    // when it's made.
    pub(super) fn session_setting(&mut self, name: &str, value: &str) {
        let slot = self.session_index();
        let view = &mut self.slots[slot];
        if view.path.is_none() {
            match name { "model" => view.model = value.into(), "thinking" => view.thinking = value.into(), _ => view.title = value.into() }
            return;
        }
        if name == "name" { view.title = value.into(); }
        self.session_input(name, json!({"do": "setting", "name": name, "value": value, "remember": true}));
    }

    // Send the focused session one control input on its attachment (attach/controls.rs); its
    // host's answer is shown when it comes (attach.rs Frame::Answer).
    pub(super) fn session_input(&mut self, name: &str, request: Value) {
        let slot = self.session_index();
        let at = self.slots[slot].remote.as_ref().map_or_else(String::new, |remote| format!(" on {}", remote.node));
        self.notice = Some(match self.slots[slot].attachment.as_ref().and_then(|attachment| attachment.takes_controls()) {
            Some(true) if self.attach_input(slot, request, None) => format!("Asked{at}: /{name}…"),
            Some(false) => format!("The piccosta{at} is older than this one and takes no /{name} from here; update it there."),
            _ if self.slots[slot].path.is_none() => "Send it a message first: that makes the session.".into(),
            _ => format!("Not attached{at} right now, so /{name} didn't reach it."),
        });
    }

    // /new on a machine whose host has no model to run a session on: the directories the nodes'
    // listed sessions are in, as NODE:DIRECTORY in the order the nodes list them; the one picked
    // gets a new session there (remote_new). Output: false when no node has listed a session, so
    // /new offers this machine's own projects as it always has.
    pub(super) fn offer_node_projects(&mut self) -> bool {
        let mut places: Vec<String> = Vec::new();
        for slot in self.slots.iter().filter(|slot| !slot.cwd.as_os_str().is_empty()) {
            let Some(remote) = &slot.remote else { continue };
            let place = format!("{}:{}", remote.node, slot.cwd.display());
            if !places.contains(&place) { places.push(place); }
        }
        if places.is_empty() { return false; }
        self.pick("new session on a node", places, "", |app, place| { app.remote_new(&place, false); });
        true
    }
}
