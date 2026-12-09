// The terminal UI: a window onto sessions. A sidebar lists them (this directory's earlier ones
// under them), one to four panes show them side by side, and the focused pane has the editor. No
// session runs in it: this machine's session host runs them (service.rs), each pane reads its
// session's attach stream (attach.rs), and everything typed, a message or a command, goes back on
// it. Closing or restarting the window stops no turn, and two windows on a session are the same.

mod clip;
mod inline;
pub mod control;
pub(crate) mod commands;
pub(crate) mod render;
// The desktop window describes a tool call, a path and a running time the way the terminal does.
pub use render::{clean, duration, home_relative, summary as tool_summary};
// And typesets TeX with the same renderer, as images instead of terminal cells.
pub use tex::{TexColor, Typeset, typeset};
mod state;
mod model_add;
mod tex;
mod follow;
mod scratch;
mod term;
mod files;
mod attach;
mod remote;
mod node;
mod keys;

use crate::agent::Event;
use crate::host::Host;
use crate::runtime::Command;
use crate::message::AgentMessage;
use crossterm::event::{Event as Input, EventStream, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton, MouseEventKind};
use futures_util::StreamExt;
use ratatui::layout::{Constraint, Layout, Position, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Paragraph};
use ratatui::Frame;
use render::{Block as Part, Flags, Rows, ToolView};
use serde_json::Value;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};
use unicode_width::UnicodeWidthStr;

// The look: a few colors, used the same way everywhere.
pub mod theme {
    use ratatui::style::Color;
    pub const ACCENT: Color = Color::Rgb(0x5f, 0xb3, 0xa9);
    pub const USER: Color = Color::Rgb(0xe5, 0xa3, 0x5b);
    pub const DIM: Color = Color::Rgb(0x6c, 0x70, 0x80);
    pub const CODE: Color = Color::Rgb(0x9f, 0xc6, 0x8a);
    pub const MATH: Color = Color::Rgb(0xb8, 0xa1, 0xe3);
    pub const ERROR: Color = Color::Rgb(0xe8, 0x73, 0x6b);
    pub const OK: Color = Color::Rgb(0x7f, 0xbf, 0x7f);
    pub const ADDED: Color = Color::Rgb(0x7f, 0xbf, 0x7f);
    pub const REMOVED: Color = Color::Rgb(0xd9, 0x77, 0x6f);
}

const SINGLE: &str = "--single has one session; start piccosta without it for more";
const SIDEBAR_WIDTH: u16 = 30;
// A short title still fits at eighteen; twice the old width is enough for a long one.
const SIDEBAR_MIN_WIDTH: u16 = 18;
const SIDEBAR_MAX_WIDTH: u16 = 2 * SIDEBAR_WIDTH;
// Keep the space the panes had at the old sidebar's smallest screen.
const SIDEBAR_PANES_WIDTH: u16 = SIDEBAR_MIN_SCREEN - SIDEBAR_WIDTH;
// The widest a picker gets: room for a project, a title and an age.
const PICKER_MAX_WIDTH: u16 = 110;
// Below this screen width the sidebar steps aside for the panes.
const SIDEBAR_MIN_SCREEN: u16 = 90;
const MAX_PANES: usize = 4;
// A shared top border, a header, and the editor's two borders around one text row.
const PANE_MIN_HEIGHT: u16 = 5;
// Two marker cells, two title cells, the eight-cell close control and two margin cells.
// Keyboard resizing moves two cells at a time; thousandth weights keep wide-screen drags smooth.
const PANE_MIN_WIDTH: u16 = 14;
const PANE_TITLE_RESERVE: u16 = 6;
const PANE_RESIZE_STEP: u16 = 2;
const PANE_WEIGHT: u16 = 1000;
const EDITOR_MAX_ROWS: usize = 8;
// How often running sessions' spinners turn, and how many turns each of the working line's dots
// lasts (about 400 ms).
const FRAME: Duration = Duration::from_millis(80);
const WORKING_DOT_FRAMES: usize = 5;
const WHEEL_ROWS: usize = 3;
// Rows a pane scrolls each frame while a selection is dragged past its top or bottom edge (the
// wheel's three made the view jump past what was wanted; two still reads along).
const EDGE_ROWS: usize = 2;
// How long a first ctrl+c waits for the second while sessions are running.
const QUIT_CONFIRM: Duration = Duration::from_secs(2);
// How long quitting waits for the disk worker's asks still out: a scan asks each runtime for at
// most 250 ms, and an append is one write.
const QUIT_WAIT: Duration = Duration::from_secs(3);
// How long /restart waits for an outside asker (control.rs) to have read its answer before the exec.
const RESTART_ANSWER_WAIT: Duration = Duration::from_secs(2);
const NEW_TITLE: &str = "new session";
// How many undo steps the editor keeps.
const UNDO_STEPS: usize = 100;
// Spaces a pasted tab becomes (pi's editor turns tabs into four).
const TAB_SPACES: &str = "    ";
// Clicks this close together make a double or triple click (GTK's default gtk-double-click-time).
const MULTI_CLICK: Duration = Duration::from_millis(400);
// How often the hosts are looked at for their sessions' rows (remote.rs list_tick), scratchpads
// for changes, and this terminal's state saved.
const AGENT_SCAN: Duration = Duration::from_secs(2);

// What comes back to the UI's thread: a session's events (from its live lane), and what the workers
// and attachments found.
enum Update {
    Event(Box<Event>),
    // A command's output that came later, for the focused pane (/models refresh).
    Report(String),
    Clipboard(clip::Paste),
    Closed(std::sync::Weak<()>, Result<(), String>),
    // A question's answer chosen here: its id and the choice, for the session's attachment.
    Answered(String, String),
    Scratch(usize, std::sync::Weak<()>, Box<Option<scratch::View>>),
    Node(Box<crate::costa::panes::Reply>),
    // A files pane's reply (files.rs): its browser, the request's number and what it came to.
    Files(usize, u64, Box<Result<files::Done, String>>),
    // What a slot's attachment said (attach.rs), for the session it was made for.
    Attached(std::sync::Weak<()>, Box<attach::Frame>),
    // What a node said of its sessions (remote.rs).
    Remote(Box<remote::Reply>),
    Nothing,
    Asked(bool, Box<Update>),
}

impl Update {
    // Intermediate catalog steps only do bookkeeping. They still get handled promptly, but
    // repainting the unchanged loading picker for each file burns the UI thread.
    fn needs_draw(&self) -> bool {
        match self {
            Self::Asked(_, update) => update.needs_draw(),
            Self::Scratch(_, _, result) => result.is_some(),
            Self::Nothing => false,
            _ => true,
        }
    }
}

// Asking runtimes, which waits on their sockets (a stopped one's, up to its wait), so it's done off
// the UI's thread (asker): what it comes to, as an update for a slot.
type Ask = Box<dyn FnOnce() -> (usize, Update) + Send>;

// Count through result handling, not just worker execution: a returned preparation still owns
// a listening claim, and retiring it is another counted job. Zero means no claim can be stranded
// by exec. Delivery has its own queue so a full disk read can't hold a prompt behind it.
struct Asker {
    sender: std::sync::mpsc::Sender<Ask>,
    pending: usize,
}

impl Asker {
    fn send(&mut self, ask: Ask) -> Result<(), std::sync::mpsc::SendError<Ask>> {
        self.sender.send(ask)?;
        self.pending += 1;
        Ok(())
    }
}

fn asker(updates: UnboundedSender<(usize, Update)>, delivery: bool) -> Asker {
    let (asks, asked) = std::sync::mpsc::channel::<Ask>();
    let runtime = tokio::runtime::Handle::current();
    std::thread::spawn(move || {
        let _entered = runtime.enter();
        for ask in asked {
            let (slot, update) = ask();
            if updates.send((slot, Update::Asked(delivery, Box::new(update)))).is_err() {
                return;
            }
        }
    });
    Asker { sender: asks, pending: 0 }
}

#[derive(PartialEq)]
enum State {
    Idle,
    Running,
    Retrying(String),
    Compacting(String),
}

// One session as the UI keeps it: what its attach stream brought, from whatever node it's on, and
// what's typed for it.
struct Slot {
    title: String,
    path: Option<PathBuf>,
    cwd: PathBuf,
    incarnation: Arc<()>,
    closing: bool,
    deleting: bool,
    // Asks out for it not answered yet: its creation by the session host.
    sending: usize,
    restored: bool,
    // Kept in this UI until the user closes it.
    opened: bool,
    model: String,
    context_window: u64,
    thinking: String,
    transcript: follow::Transcript,
    // The response streaming in, built from its deltas, and the model writing it and when it began.
    partial: Option<Vec<Part>>,
    partial_model: Option<(String, i64)>,
    state: State,
    // Finished while nobody was looking.
    unread: bool,
    draft: Editor,
    // Its id, and the piccostas its commands started that run now (subagents, `piccosta -p` run by
    // hand): each one's session file and job.
    id: String,
    agents: Vec<(PathBuf, Option<String>)>,
    // When its current run started, for the working line under the conversation.
    working_since: Option<Instant>,
    // Whether its requests ask for fast mode (/fast).
    fast: bool,
    // Whether it compacts on its own (/autocompact), and the models it works with (/pair, /trio).
    auto_compaction: bool,
    team: crate::host::Team,
    // Whether something runs it (the session host, or another piccosta: ACP, a hand-run -p), and
    // whether that's working now, as its attachment or the last scan said.
    running: bool,
    working: bool,
    // A running subagent's session: the slot of the session that started it.
    parent: Option<usize>,
    // When its file last changed, as the last scan (or its node's list) saw it.
    modified: Option<std::time::SystemTime>,
    // For a new session not made yet, the command line it's made with (/new <dir> --tools …).
    flags: Option<Vec<String>>,
    // Its file has been seen on disk, so one missing now was deleted (a new session's isn't made
    // until its first message); and closed or deleted elsewhere while it holds a draft or runs, so
    // it stays, marked.
    saved: bool,
    closed: bool,
    // Its attachment, while it's shown here (attach.rs), and messages typed for it before that was
    // up, sent once it is.
    attachment: Option<attach::Attachment>,
    outbox: Vec<String>,
    // Messages in its file waiting for a run (follow.rs), and the ones its runtime holds for its
    // next step (its attachment's state).
    queued: Vec<String>,
    held: Vec<String>,
    // Whether its host has messages before what it has, and where from (follow.rs), and the last
    // place older ones were asked from; and the last runtime event it has, which a new attachment
    // carries on from.
    older: Option<u64>,
    older_asked: Option<u64>,
    resume: crate::attach::wire::Resume,
    // The node a session on another node is on (remote.rs), whose host its attachment reaches.
    remote: Option<remote::Remote>,
    // What its host said last of what only it knows (attach.rs state): its plan's usage for the
    // session's model, what idle compaction did last, and its agent dir.
    host_said: serde_json::Value,
}

impl Slot {
    fn new(path: Option<PathBuf>, title: String) -> Slot {
        Slot {
            title,
            // Known from the file's name before the file is read, so the agents of a session another
            // piccosta runs are found without opening it.
            id: path.as_deref().map_or_else(String::new, crate::session::id_of),
            saved: path.is_some(),
            closed: false,
            path,
            cwd: PathBuf::new(),
            incarnation: Arc::new(()),
            closing: false,
            deleting: false,
            sending: 0,
            restored: false,
            opened: false,
            model: String::new(),
            context_window: 0,
            thinking: String::new(),
            fast: false,
            transcript: Default::default(),
            partial: None,
            partial_model: None,
            state: State::Idle,
            unread: false,
            draft: Editor::default(),
            agents: Vec::new(),
            auto_compaction: true,
            working_since: None,
            team: Default::default(),
            running: false,
            working: false,
            parent: None,
            modified: None,
            flags: None,
            attachment: None,
            outbox: Vec::new(),
            queued: Vec::new(),
            held: Vec::new(),
            older: None,
            older_asked: None,
            resume: Default::default(),
            remote: None,
            host_said: serde_json::Value::Null,
        }
    }

    fn busy(&self) -> bool {
        self.closing || self.sending != 0 || self.state != State::Idle || self.working
    }

    // An idle snapshot clears a missed finish event. Older hosts don't include the phase in
    // snapshots, so keep the phase the ordered lane reported while those hosts are working.
    fn observe_work(&mut self, working: bool, status: &serde_json::Value) {
        self.working = working;
        if !working {
            self.state = State::Idle;
            self.working_since = None;
        } else {
            if let Some(phase) = status.get("phase") {
                self.state = match phase.as_str() {
                    Some(phase) if phase == "compacting" || phase.starts_with("compacting (") => State::Compacting(phase.into()),
                    Some(retry) => State::Retrying(retry.into()),
                    None => State::Running,
                };
            }
            if let Some(elapsed) = status["workingMs"].as_u64() {
                self.working_since = Instant::now().checked_sub(Duration::from_millis(elapsed));
            }
        }
    }

    // Commands that stop a run must not submit the messages still waiting for an attachment.
    fn hold_outbox(&mut self) {
        for text in self.outbox.drain(..) { self.draft.insert(&text); }
    }

    // A new session nobody has typed into yet: no message, no draft, no file (a new session's file
    // is made only with its first message).
    fn empty(&self) -> bool {
        self.path.is_none() && !self.busy() && self.messages.is_empty() && self.draft.text.is_empty() && self.outbox.is_empty()
    }

    // Closed without a file or draft: kept only so the slot numbers stay put.
    fn gone(&self) -> bool {
        self.path.is_none() && self.draft.text.is_empty() && self.outbox.is_empty() && !self.opened
    }

}

impl std::ops::Deref for Slot {
    type Target = follow::Transcript;
    fn deref(&self) -> &Self::Target { &self.transcript }
}
impl std::ops::DerefMut for Slot {
    fn deref_mut(&mut self) -> &mut Self::Target { &mut self.transcript }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Target {
    Session(usize),
    Scratchpad(usize),
    Terminal(usize),
    Files(usize),
}

#[derive(Clone, PartialEq, Eq)]
enum SidebarRow {
    Session(usize),
    Terminal(crate::costa::terminals::Row),
}

struct Pane {
    target: Target,
    // Rows scrolled up from the bottom; 0 follows the newest.
    scroll: usize,
    // While scrolled up: the message count and the rows below them (the answer being written, the
    // working line) at the last draw, so rows added under the view raise the scroll by as much and
    // the view stays on what the user was reading.
    anchor: Option<(usize, usize)>,
}

// A host's file the user edits as a local copy: its scale (that host, the revision read) or a
// scratchpad (its board, the revision read).
enum Edit {
    Scale(Option<String>, String, EditBuffer),
    Scratchpad(usize, String, EditBuffer),
}

impl Edit {
    fn path(&self) -> &Path { match self { Self::Scale(_, _, buffer) | Self::Scratchpad(_, _, buffer) => &buffer.path } }
}

// The editor can replace its temporary file, but never writes the host's original pathname.
// Until a changed copy is sent, dropping this removes it. A failed save keeps the copy for the user.
struct EditBuffer { path: PathBuf, original: String }
impl EditBuffer {
    fn new(agent_dir: &Path, extension: &str, text: &str) -> Result<Self, String> {
        use std::io::Write;
        let path = agent_dir.join("edits").join(format!("{}.{extension}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(path.parent().unwrap()).map_err(|error| error.to_string())?;
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        { use std::os::unix::fs::OpenOptionsExt; options.mode(0o600); }
        let mut file = options.open(&path).map_err(|error| error.to_string())?;
        let buffer = Self { path, original: crate::attach::anchor_hash(text.as_bytes()) };
        file.write_all(text.as_bytes()).map_err(|error| error.to_string())?;
        Ok(buffer)
    }

    fn keep(mut self) -> PathBuf { std::mem::take(&mut self.path) }
}
impl Drop for EditBuffer {
    fn drop(&mut self) { if !self.path.as_os_str().is_empty() { let _ = std::fs::remove_file(&self.path); } }
}

struct App {
    host: Arc<Host>,
    tex: tex::Tex,
    slots: Vec<Slot>,
    scratchpads: Vec<scratch::Scratchpad>,
    fetch_browser: Option<usize>,
    node_services: crate::costa::panes::Services,
    // Terminal panes (term.rs): the terminals, the count of programs started (each one's id), where
    // their readers report, and where each was drawn, for the wheel.
    terminals: Vec<term::Terminal>,
    term_ids: u64,
    term_sender: tokio::sync::mpsc::Sender<term::Output>,
    term_reports: tokio::sync::mpsc::Receiver<term::Output>,
    term_bodies: Vec<(usize, Rect)>,
    // The focused terminal has the keyboard, until its release key; enter or a click gives it back.
    // One switch for every terminal, so moving between panes afterwards never lands in a trap.
    term_typing: bool,
    // Files panes (files.rs): a folder here or on a node each.
    browsers: Vec<files::Browser>,
    // The fabric's other nodes, whose sessions the sidebar lists (remote.rs).
    remote: remote::Fabric,
    panes: Vec<Pane>,
    focus: usize,
    sidebar: bool,
    sidebar_width: u16,
    sidebar_drag: bool,
    layout: PaneLayout,
    pane_sizes: PaneSizes,
    pane_drag: Option<(bool, usize, usize)>,
    // --single: one pane on one session, no sidebar, and no other sessions looked for or listed.
    single: bool,
    // --inline: --single printed into the terminal's scrollback (inline.rs) instead of filling the
    // screen. Everything about printing finished messages only once hangs on this, not on single.
    inline: bool,
    flags: Flags,
    frame: usize,
    sender: UnboundedSender<(usize, Update)>,
    updates: UnboundedReceiver<(usize, Update)>,
    model: Option<String>,
    // The window's command line, which the session host makes its new sessions with (--yolo,
    // --tools …).
    args: Vec<String>,
    notice: Option<String>,
    quit_armed: Option<Instant>,
    // The Delete key was pressed once on this session; a second press soon after deletes it.
    delete_armed: Option<(Instant, usize)>,
    keys: keys::Keys,
    rebind: Option<&'static str>,
    captured: Vec<KeyEvent>,
    close_rects: Vec<(usize, Rect)>,
    // Where the UI's asks go off its thread (asker).
    asks: Asker,
    deliveries: Asker,
    // The picker open now, whose list a host's answer fills; a newer picker or a cancel drops it.
    picker_ticket: Arc<()>,
    // This terminal's snapshot, so other terminals can't replace it.
    state_file: PathBuf,
    saved_state: state::Saved,
    active: u64,
    // /restart: start again on the binary as it is now. Only the window restarts: its sessions run
    // on in the session host. Asked from outside (control.rs), once the answer is written.
    restart: bool,
    restart_written: Option<tokio::sync::oneshot::Receiver<()>>,
    // A file to open in the user's editor (/scale edit), with the screen handed over meanwhile.
    edit: Option<Edit>,
    // Since when the focused draft has been /d…, on the way to the easter egg (commands.rs).
    descent_since: Option<Instant>,
    // The sessions a host's /resume listed, by their number there, and the host (None: this machine).
    found: (Option<String>, Vec<crate::listing::Row>),
    // A mouse selection, and the last click (when, where, how many in a row).
    selection: Option<Selection>,
    last_click: Option<(Instant, Position, u8)>,
    quit: bool,
    picker: Option<Picker>,
    questions: VecDeque<Picker>,
    model_add: Option<crate::model_add::Addition>,
    model_flow: u64,
    // A /models add probe is out on its host (model_host), whose answer the flow drops when stale.
    model_probe: bool,
    model_host: Option<String>,
    // The prompts /rewind offered: each one's parent entry and its text.
    rewind: Vec<(Option<String>, String)>,
    history: Vec<String>,
    // Where things were drawn, for the mouse.
    sidebar_rows: Vec<(usize, SidebarRow)>,
    // Whether the next draw scrolls the sidebar to the focused row (next_sidebar).
    sidebar_follow: bool,
    sidebar_choices: Vec<SidebarRow>,
    sidebar_scroll: usize,
    pane_rects: Vec<Rect>,
    pane_layout: Option<(PaneLayout, PaneSizes, Rect, usize)>,
    body_rects: Vec<Rect>,
    // The focused pane's editor text and its first row in view, and whether the mouse is selecting in it.
    editor_area: (Rect, usize),
    editor_drag: bool,
    sidebar_rect: Rect,
    // --single (inline.rs): the slot whose messages went into the scrollback and how many, the rows
    // of the reply streaming in printed so far, a rewind's line still to print, the rows the last
    // frame's live part wanted, and where its typing cursor was.
    printed: (usize, usize),
    streamed: inline::Streamed,
    rewound: Option<String>,
    // One-shot compaction reports queued directly for --single scrollback: (slot, tokens_before, header, summary).
    inline_notes: Vec<(usize, u64, String, String)>,
    // Compactions (tokens_before, summary) already printed to --single scrollback for this slot.
    inline_compaction_seen: HashSet<(u64, String)>,
    live_rows: usize,
    typing_at: Option<Position>,
}

// Text being selected with the mouse in one pane's conversation, and the session it's of: where it
// started (found at the next draw) and where its end is now, each as the two ends of what a press
// there selects (a place, its word for a double click, its row for a triple one), in places that
// stay on their text as the pane scrolls or wraps again. Where the mouse last was, which the end
// goes to at the next draw once it `moved` and at every draw while the button's `held`; and whether
// to copy it when it's next drawn (the button came up, or ctrl+c).
struct Selection {
    pane: usize,
    target: Target,
    anchor: Option<(clip::Point, clip::Point)>,
    head: (clip::Point, clip::Point),
    clicks: u8,
    at: Position,
    moved: bool,
    held: bool,
    copy: bool,
}


// A list to choose from, filtered by what's typed.
struct Picker {
    title: String,
    items: Vec<String>,
    filter: String,
    selected: usize,
    apply: fn(&mut App, String),
    // What ctrl+d does to the chosen item, after enter confirms it.
    delete: Option<fn(&mut App, String)>,
    confirming: bool,
    // In a picker of directories, the directory typed paths start from: what's typed can then be
    // the choice itself (a path, or anything when no item matches).
    free: Option<Folders>,
    answer: Option<tokio::sync::oneshot::Sender<String>>,
    // A question from a session's turn: the slot whose turn stops when it's refused with esc, and
    // the question's id, which another window's answer settles here too.
    cancel: Option<usize>,
    question: Option<String>,
    text: bool,
    masked: bool,
}

#[derive(Default)]
struct Folders {
    base: PathBuf,
    node: Option<String>,
    asked: String,
    in_flight: bool,
    choices: Vec<String>,
    session: bool,
}

impl Picker {
    // The item picked, or, in a free picker, what's typed when nothing matches. A free picker
    // matches on what's typed up to its first space; the rest (flags) goes along with the item.
    fn chosen(&self) -> Option<String> {
        if self.text {
            return Some(self.filter.trim().to_string());
        }
        let shown = self.shown();
        let typed = self.filter.trim();
        if self.free.is_some() && shown.is_empty() {
            return (!typed.is_empty()).then(|| typed.to_string());
        }
        let item = shown.get(self.selected.min(shown.len().saturating_sub(1)))?;
        if self.free.as_ref().is_some_and(|folders| folders.session) {
            let (_, flags) = self.folder_parts();
            return Some(format!("\"{item}\"{flags}"));
        }
        Some(item.to_string())
    }

    // The items holding every word typed. In a picker of directories only the first word filters
    // (the rest are flags), and the folders on disk that what's typed could mean come first, so
    // any directory can be reached, not only the projects listed.
    fn shown(&self) -> Vec<String> {
        let filter = if self.free.is_some() { self.folder_query() } else { &self.filter };
        let words: Vec<String> = filter.to_lowercase().split_whitespace().map(str::to_string).collect();
        let mut shown: Vec<String> = self.items.iter().filter(|item| words.iter().all(|word| item.to_lowercase().contains(word))).cloned().collect();
        if let Some(folders) = &self.free && folders.asked == filter && !folders.in_flight {
            shown.retain(|item| !folders.choices.contains(item));
            shown.splice(0..0, folders.choices.iter().cloned());
        }
        shown
    }

    fn folder_parts(&self) -> (&str, &str) {
        let typed = self.filter.trim_start();
        if self.free.as_ref().is_some_and(|folders| !folders.session) { return (typed, ""); }
        if let Some(quoted) = typed.strip_prefix('"') { return quoted.split_once('"').unwrap_or((quoted, "")); }
        typed.split_at(typed.find(char::is_whitespace).unwrap_or(typed.len()))
    }

    fn folder_query(&self) -> &str { self.folder_parts().0 }

    // Tab in a picker of directories: the selected folder goes into the search, ending in a slash,
    // so its own folders show next; the flags typed after it stay.
    fn complete(&mut self) {
        if self.free.is_none() { return; }
        let shown = self.shown();
        let Some(item) = shown.get(self.selected.min(shown.len().saturating_sub(1))) else { return };
        let (_, flags) = self.folder_parts();
        let folder = format!("{}/", item.trim_end_matches('/'));
        self.filter = if folder.contains(' ') && self.free.as_ref().is_some_and(|folders| folders.session) { format!("\"{folder}\"{flags}") } else { format!("{folder}{flags}") };
        self.selected = 0;
    }
}

// Run the UI until the user quits. Input: the command line (its model, thinking level, session
// choice, and an opening message), whose flags the session host makes this window's new sessions
// with. Runs on a LocalSet, as the questions and listings it waits on are spawned there.
pub async fn run(args: crate::cli::Args) -> Result<std::process::ExitCode, String> {
    tokio::task::LocalSet::new().run_until(run_local(args)).await
}

async fn run_local(mut args: crate::cli::Args) -> Result<std::process::ExitCode, String> {
    let termination = crate::proc::termination(false);
    tokio::pin!(termination);
    // A window keeps no session of its own: one nothing saves has nowhere to run but here.
    if args.no_session { return Err("the terminal UI's sessions run in the session host, which keeps them; --no-session is for -p".into()); }
    // The window reads no session and no model list: its host makes, finds and runs them, and
    // picks --use's model from its own scale when it makes the session (remote.rs new).
    let host = Arc::new(Host::for_args(&args));
    args.model = crate::cli::model_name(&args);
    args.provider = None;
    // --single keeps its own file, so it never takes the place of this terminal's full UI's.
    let own = if args.single { host.agent_dir.join(format!("tui-state-single-{}.json", std::process::id())) } else { state::file(&host.agent_dir) };
    let state_file = if args.restore { std::env::var_os(state::RESTORE_FILE).map(PathBuf::from) } else { None }.unwrap_or(own);
    let mut control = control::Control::bind(&state_file)?;
    // The terminal goes back as it was however this returns, a setup that failed partway included.
    let _restore = Restore;
    let mut terminal = setup(args.inline).map_err(|error| format!("could not set up the terminal: {error}"))?;
    let mut inline = if args.inline { Some(inline::Inline::start().map_err(|error| format!("could not set up the terminal: {error}"))?) } else { None };
    let (sender, updates) = unbounded_channel();
    let (term_sender, term_reports) = term::channel();
    let service_sender = sender.clone();
    let mut app = App {
        host: host.clone(),
        tex: if args.inline { tex::Tex::detect().text_only() } else { tex::Tex::detect() },
        slots: Vec::new(),
        scratchpads: Vec::new(),
        fetch_browser: None,
        node_services: crate::costa::panes::Services::new(
            host.agent_dir.clone(),
            tokio::runtime::Handle::current(),
            move |reply| {
                let _ = service_sender.send((0, Update::Node(Box::new(reply))));
            },
        ),
        terminals: Vec::new(),
        term_ids: 0,
        term_sender,
        term_reports,
        term_bodies: Vec::new(),
        term_typing: false,
        browsers: Vec::new(),
        remote: Default::default(),
        panes: Vec::new(),
        focus: 0,
        sidebar: true,
        sidebar_width: SIDEBAR_WIDTH,
        sidebar_drag: false,
        layout: PaneLayout::default(),
        pane_sizes: PaneSizes::default(),
        pane_drag: None,
        single: args.single,
        inline: args.inline,
        flags: Flags::default(),
        frame: 0,
        asks: asker(sender.clone(), false),
        deliveries: asker(sender.clone(), true),
        picker_ticket: Arc::new(()),
        sender,
        updates,
        model: crate::cli::model_name(&args),
        args: std::env::args().skip(1).filter(|argument| argument != "--restore").collect(),
        notice: None,
        quit_armed: None,
        delete_armed: None,
        keys: keys::Keys::load(&host.settings),
        rebind: None,
        captured: Vec::new(),
        close_rects: Vec::new(),
        state_file,
        saved_state: state::Saved::default(),
        active: crate::clock::now_ms() as u64,
        restart: false,
        restart_written: None,
        edit: None,
        descent_since: None,
        found: (None, Vec::new()),
        selection: None,
        last_click: None,
        quit: false,
        picker: None,
        questions: VecDeque::new(),
        model_add: None,
        model_flow: 0,
        model_probe: false,
        model_host: None,
        rewind: Vec::new(),
        history: Vec::new(),
        sidebar_rows: Vec::new(),
        sidebar_follow: false,
        sidebar_choices: Vec::new(),
        sidebar_scroll: 0,
        pane_rects: Vec::with_capacity(MAX_PANES),
        pane_layout: None,
        body_rects: Vec::new(),
        editor_area: Default::default(),
        editor_drag: false,
        sidebar_rect: Rect::default(),
        printed: (0, 0),
        streamed: Default::default(),
        rewound: None,
        inline_notes: Vec::new(),
        inline_compaction_seen: HashSet::new(),
        live_rows: 0,
        typing_at: None,
    };
    if !args.single && !app.tex.images() && std::env::var_os("TMUX").is_some() && std::env::var_os("PICCOSTA_TEX").is_none() {
        app.notice = Some("TeX shows as text: for typeset images inside tmux, add `set -g allow-passthrough on` to tmux.conf".into());
    }
    let opened = app.start(&args);
    if let Err(error) = opened {
        restore();
        host.show_settings_errors();
        return Err(error);
    }
    if !host.settings.load_errors.is_empty() {
        app.report(format!("Invalid settings file:\n{}", host.settings.load_errors.join("\n")));
        app.notice = Some("Invalid settings; details are shown above.".into());
    }
    if !app.keys.problems.is_empty() {
        app.report(app.keys.problems.join("\n"));
        app.notice = Some(app.keys.problems.join(" · "));
    }
    // After a /restart the conversation is in the scrollback already.
    if args.restore && app.inline && let Target::Session(slot) = app.panes[0].target {
        app.printed = (slot, app.slots[slot].messages.len());
        app.slots[slot].restored = true;
    }
    let mut input = EventStream::new();
    let mut spinner = tokio::time::interval(FRAME);
    let mut agent_scan = tokio::time::interval(AGENT_SCAN);
    let mut edge = tokio::time::interval(FRAME);
    edge.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut stdout = std::io::stdout();
    let mut exit_code = 0;
    let mut redraw = true;
    while !app.quit {
        let drawn = if redraw { inline::draw(&mut terminal, &mut app, inline.as_mut()) } else { Ok(()) };
        if let Err(error) = drawn.and_then(|()| app.tex.flush(&mut stdout)) {
            restore();
            app.shutdown().await;
            return Err(format!("could not draw: {error}"));
        }
        redraw = true;
        tokio::select! {
            code = &mut termination => { exit_code = code; app.quit = true; },
            event = input.next() => match event {
                Some(Ok(event)) => app.input(event),
                _ => app.quit = true,
            },
            Some(request) = control.requests.recv() => redraw = app.control(request),
            Some((slot, update)) = app.updates.recv() => { redraw = update.needs_draw(); app.update(slot, update); },
            // A terminal's output, then whatever else it has ready, up to one queue's worth a frame, so a
            // program that prints without end can't keep the screen from being drawn or a key from being read.
            Some(report) = app.term_reports.recv() => {
                app.term_output(report);
                for _ in 0..term::QUEUE { let Ok(report) = app.term_reports.try_recv() else { break }; app.term_output(report); }
            },
            _ = spinner.tick(), if app.slots.iter().any(Slot::busy) => app.frame += 1,
            _ = agent_scan.tick() => { app.tick(); app.term_tick(); },
            _ = edge.tick(), if app.edge().is_some() => app.edge_scroll(),
        }
        // Everything else already waiting goes in before the next frame.
        while let Ok((slot, update)) = app.updates.try_recv() {
            redraw |= update.needs_draw();
            app.update(slot, update);
        }
        // Cancelled calls no longer need an answer. Questions wait behind an open picker, not
        // over it, and default to No so an unrelated Enter never grants desktop access.
        if app.picker.as_ref().is_some_and(|picker| picker.answer.as_ref().is_some_and(|answer| answer.is_closed())) { app.picker = None; redraw = true; }
        if app.picker.is_none() {
            while let Some(question) = app.questions.pop_front() {
                if question.answer.as_ref().is_some_and(|answer| !answer.is_closed()) { app.picker = Some(question); redraw = true; break; }
            }
        }
        // A file to edit: the user's editor gets the terminal ($VISUAL, else $EDITOR), and the
        // screen comes back when it exits. Sessions carry on meanwhile; their updates wait.
        if let Some(edit) = app.edit.take() {
            redraw = true;
            // A pending EventStream owns crossterm's reader. Leave it to the editor and setup's
            // cursor query; otherwise their reads contend with its blocked background poll.
            drop(input);
            let edited = external_editor(edit.path(), app.inline, &mut terminal, &mut inline)?;
            input = EventStream::new();
            app.lost_images();
            app.notice = Some(match edited {
                Err(error) => match edit { Edit::Scale(_, _, buffer) | Edit::Scratchpad(_, _, buffer) => format!("{error} Editor copy kept at {}", buffer.keep().display()) },
                Ok(()) => match edit {
                    Edit::Scale(node, revision, buffer) => app.save_scale(node, revision, buffer),
                    Edit::Scratchpad(board, revision, buffer) => app.save_scratch(board, revision, buffer),
                },
            });
        }
    }
    // /restart's launcher, found before anything is let go: when it can't be, this quits instead.
    let restart_exe = if app.restart { crate::proc::launcher().inspect_err(|error| eprintln!("piccosta: could not restart: {error}")).ok() } else { None };
    if let Some(written) = app.restart_written.take() { let _ = tokio::time::timeout(RESTART_ANSWER_WAIT, written).await; }
    let _ = app.save_state();
    let _ = app.tex.clear(&mut stdout);
    // --single leaves the conversation in the scrollback and the cursor under it (restore clears
    // the live part).
    if let Some(inline) = &mut inline {
        let _ = inline.frame(&mut terminal, &mut app);
    }
    restore();
    app.shutdown().await;
    // /restart: this process becomes the binary now at its path (a build replaces the file, which
    // the kernel then names "… (deleted)"), on the same command line, bringing its panes back. The
    // sessions never stopped: the session host runs them.
    drop(control);
    if let Some(exe) = restart_exe {
        let error = crate::proc::resume(std::process::Command::new(&exe).env(state::RESTORE_FILE, &app.state_file).args(std::env::args_os().skip(1).filter(|argument| argument != "--restore")).arg("--restore"));
        return Err(format!("could not start {} again: {error}", exe.display()));
    }
    Ok(std::process::ExitCode::from(exit_code))
}

// Hand the terminal to the user's editor, then rebuild its screen. The outer result is terminal
// setup (fatal); the inner one is an editor failure, which belongs in the requesting pane.
fn external_editor(path: &Path, inline_mode: bool, terminal: &mut ratatui::DefaultTerminal, inline: &mut Option<inline::Inline>) -> Result<Result<(), String>, String> {
    let Some(editor) = std::env::var_os("VISUAL").or_else(|| std::env::var_os("EDITOR")) else {
        return Ok(Err(format!("Set $EDITOR to edit it here; the file is {}", path.display())));
    };
    restore();
    let ran = std::process::Command::new(&editor).arg(path).status();
    *terminal = setup(inline_mode).map_err(|error| format!("could not set up the terminal again: {error}"))?;
    match inline {
        Some(inline) => *inline = inline::Inline::start().map_err(|error| error.to_string())?,
        // This is a fresh fullscreen buffer. Terminal::clear queries and preserves a cursor we
        // don't need, and that query can race the retiring EventStream's background reader.
        None => crossterm::execute!(std::io::stdout(), crossterm::terminal::Clear(crossterm::terminal::ClearType::All)).map_err(|error| error.to_string())?,
    }
    Ok(match ran {
        Ok(status) if status.success() => Ok(()),
        Ok(status) => Err(format!("{} exited {status}; check the file before retrying", editor.to_string_lossy())),
        Err(error) => Err(format!("{}: {error}", editor.to_string_lossy())),
    })
}

// Input: whether it's --single, which stays in the normal screen and leaves the mouse to the
// terminal, so its own scrolling, selection and copy work on the scrollback.
fn setup(single: bool) -> std::io::Result<ratatui::DefaultTerminal> {
    use crossterm::event::{EnableBracketedPaste, EnableFocusChange, EnableMouseCapture};
    crossterm::terminal::enable_raw_mode()?;
    SET_UP.store(true, std::sync::atomic::Ordering::Relaxed);
    INLINE.store(single, std::sync::atomic::Ordering::Relaxed);
    let entered = if single {
        crossterm::execute!(std::io::stdout(), EnableBracketedPaste, EnableFocusChange)
    } else {
        crossterm::execute!(std::io::stdout(), crossterm::terminal::EnterAlternateScreen, EnableBracketedPaste, EnableMouseCapture, EnableFocusChange)
    };
    // Keys like shift+enter get codes of their own through kitty's keyboard protocol. Windows'
    // console has nothing like it (crossterm refuses the request there), so it's asked for on Unix.
    #[cfg(unix)]
    let entered = entered.and_then(|()| {
        use crossterm::event::{KeyboardEnhancementFlags, PushKeyboardEnhancementFlags};
        crossterm::execute!(std::io::stdout(), PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES))?;
        KEYBOARD_PUSHED.store(true, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    });
    // A terminal that refused part of it goes back as it was, not left raw, by the caller's Restore.
    entered?;
    // tmux passes on keys like shift+enter and ctrl+enter only to a pane that asks in xterm's way
    // (modifyOtherKeys), and only with `extended-keys on` in tmux.conf; the kitty request above
    // doesn't reach it.
    if std::env::var_os("TMUX").is_some() {
        print!("{MODIFY_OTHER_KEYS_ON}");
    }
    // A panic on the terminal UI's own thread ends piccosta, so it puts the terminal back first
    // (except inside a typesetter, where it's caught). One on another thread ends only that task,
    // which tokio catches, so the screen stays as it is and the panic goes to PANIC_LOG in the
    // agent dir: a background job that fails can't take the terminal and its sessions down.
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if tex::DRAWING.with(std::cell::Cell::get) {
            return;
        }
        if std::thread::current().name() != Some("main") {
            use std::io::Write;
            let log = std::fs::OpenOptions::new().create(true).append(true).open(crate::config::agent_dir().join(PANIC_LOG));
            let _ = log.and_then(|mut log| writeln!(log, "{} {info}", crate::clock::now_ms()));
            return;
        }
        restore();
        previous(info);
    }));
    ratatui::Terminal::new(ratatui::backend::CrosstermBackend::new(std::io::stdout()))
}

// Puts the terminal back when it's dropped, so no early return leaves it raw.
struct Restore;

impl Drop for Restore {
    fn drop(&mut self) {
        restore();
    }
}

// Whether the terminal is set up and not yet put back, so restore runs once for each setup: a
// second LeaveAlternateScreen would move the cursor back to where the first saved it.
static SET_UP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// Whether setup asked for kitty's keyboard protocol, so restore takes back only what was asked for.
#[cfg(unix)]
static KEYBOARD_PUSHED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// Whether setup stayed in the normal screen (--single), so restore doesn't leave an alternate one.
static INLINE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// Where a background task's panic is written, in the agent dir.
const PANIC_LOG: &str = "panic.log";

// xterm's modifyOtherKeys, mode 1 (keys that have no code of their own get one), and off again.
const MODIFY_OTHER_KEYS_ON: &str = "\x1b[>4;1m";
const MODIFY_OTHER_KEYS_OFF: &str = "\x1b[>4m";

fn restore() {
    if !SET_UP.swap(false, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    if std::env::var_os("TMUX").is_some() {
        print!("{MODIFY_OTHER_KEYS_OFF}");
    }
    use crossterm::event::{DisableBracketedPaste, DisableFocusChange, DisableMouseCapture};
    // Its own command, so a terminal that refuses it can't stop the rest from running.
    #[cfg(unix)]
    if KEYBOARD_PUSHED.swap(false, std::sync::atomic::Ordering::Relaxed) {
        let _ = crossterm::execute!(std::io::stdout(), crossterm::event::PopKeyboardEnhancementFlags);
    }
    let _ = crossterm::execute!(
        std::io::stdout(),
        DisableFocusChange,
        DisableMouseCapture,
        DisableBracketedPaste,
        crossterm::cursor::Show
    );
    // --single's live part comes off the screen, so what's printed next (a panic, an error,
    // the shell) goes under the conversation, not into the input box.
    if INLINE.load(std::sync::atomic::Ordering::Relaxed) {
        inline::leave();
    } else {
        let _ = crossterm::execute!(std::io::stdout(), crossterm::terminal::LeaveAlternateScreen);
    }
    let _ = crossterm::terminal::disable_raw_mode();
}

impl App {
    // The first pane's session (named, this directory's latest, or new), and the sidebar's list
    // of earlier ones. This machine's session host is started off this thread, when it isn't up,
    // so its sessions' lanes and check-ins run whether or not a session here is shown yet.
    fn start(&mut self, args: &crate::cli::Args) -> Result<(), String> {
        if !self.single {
            let (agent_dir, sender) = (self.host.agent_dir.clone(), self.sender.clone());
            tokio::task::spawn_blocking(move || if let Err(error) = crate::service::start(&agent_dir) { let _ = sender.send((0, Update::Report(format!("The session host didn't start: {error}")))); });
        }
        // The machines chosen for projects stay chosen whether or not the panes come back.
        self.remote.machines = state::load(&self.host.agent_dir, &self.state_file, false).map(|state| state.machines).unwrap_or_default();
        // -c (and /restart) bring back what was open when piccosta last closed, when there's any;
        // --single's -c is only this directory's latest session.
        if !((args.restore || (args.continue_recent && !self.single)) && self.restore(args.restore && std::env::var_os(state::RESTORE_FILE).is_none())) {
            // The session named (-r, --session), a copy of one (--fork), or this directory's latest
            // (-c with nothing to bring back), found or made by this machine's host; else a new one
            // here, made with its first message. Until the host answers, what's typed waits.
            // With --use the host picks its model and level when it makes it (create), so the
            // command line goes with it as its flags.
            let (model, thinking) = (self.model.clone().unwrap_or_default(), args.thinking.clone().unwrap_or_default());
            let flags = args.use_scale.is_some().then(|| self.args.clone());
            self.slots.push(Slot { cwd: self.host.cwd.clone(), opened: true, model, thinking, flags, ..Slot::new(None, NEW_TITLE.into()) });
            let slot = self.slots.len() - 1;
            self.panes.push(Pane { target: Target::Session(slot), scroll: 0, anchor: None });
            let (ticket, cwd) = (Arc::downgrade(&self.slots[slot].incarnation), self.host.cwd.to_string_lossy().into_owned());
            let named = args.session.clone().or_else(|| args.resume.clone().filter(|name| !name.is_empty()));
            if let Some(source) = &args.fork {
                self.slots[slot].sending = 1;
                self.host_ask(None, serde_json::json!({"do": "new", "from": source, "cwd": cwd, "use": args.use_scale}), crate::attach::client::SHORT_REPLY, move |made| remote::Reply::Made(ticket, made));
            } else if named.is_some() || args.continue_recent {
                self.slots[slot].sending = 1;
                let request = serde_json::json!({"do": "list", "scope": "resume", "cwd": cwd, "query": named});
                self.host_ask(None, request, crate::attach::client::LIST_REPLY, move |listed| remote::Reply::Found(ticket, named, listed));
            }
        }
        // /restart keeps the restored pane as it was.
        if !args.restore && let Target::Session(first) = self.panes[self.focus].target {
            if let Some(name) = &args.name { self.slots[first].title = name.clone(); self.tell(Command::Name(name.clone())); }
            if let Some(team) = &args.team { self.set_team(team.clone()); }
        }
        // This directory's earlier sessions, then the latest few of the projects used most recently,
        // so the sidebar can group them by project. --single has no sidebar, so none.
        if !self.single { self.list_tick(); }
        // -r with no session named: the picker, over the new session it opened on. A restart
        // doesn't ask again, or send the opening message again.
        if args.resume.as_deref() == Some("") && !args.restore {
            self.sessions("");
        }
        let opening = args.messages.join("\n");
        if !opening.trim().is_empty() && !args.restore {
            self.send(opening, crate::message::InputOrigin::cli("tui startup"));
        }
        self.attach_shown();
        Ok(())
    }

    // Bring back the state saved last (state.rs): each pane's session, scrolled where it was and
    // holding its draft, which its attachment shows once it's up; then the other sessions that
    // were open, as rows. A file that can't open keeps its row and draft; only the user closes it.
    // Output: whether anything was saved to bring back.
    fn restore(&mut self, legacy: bool) -> bool {
        let Some(state) = state::load(&self.host.agent_dir, &self.state_file, legacy) else { return false };
        let on_screen = state.panes.len();
        for (index, kept) in state.panes.into_iter().chain(state.open).enumerate() {
            if let Some((node, name)) = kept.terminal {
                if index < on_screen && !self.single { let terminal = self.term_open(node, name, kept.terminal_kind, kept.terminal_here); self.panes.push(Pane { target: Target::Terminal(terminal), scroll: 0, anchor: None }); }
                continue;
            }
            if let Some((node, path)) = kept.files {
                use crate::costa::{Location, panes::Place};
                let place = if node.is_empty() {
                    Ok(Place::Here(path.into()))
                } else {
                    Location::restore(&node, &path).map(Place::Node)
                };
                if index < on_screen
                    && !self.single
                    && let Ok(place) = place
                {
                    let browser = self.files_open(place);
                    self.panes.push(Pane {
                        target: Target::Files(browser),
                        scroll: 0,
                        anchor: None,
                    });
                }
                continue;
            }
            if let Some(path) = kept.scratchpad {
                let board = self.scratch_index(path, kept.cwd, kept.scratch_host);
                self.scratchpads[board].draft = Editor::with(kept.draft);
                if index < on_screen { self.panes.push(Pane { target: Target::Scratchpad(board), scroll: kept.scroll, anchor: None }); }
                continue;
            }
            // Another node's session, by its node and its file there.
            let (remote, path) = match kept.remote {
                Some((node, file)) if !self.single => (Some(remote::Remote::new(&node, kept.cwd.clone())), Some(PathBuf::from(file))),
                Some(_) => continue,
                None => (None, kept.session),
            };
            // A new session has no file yet; its draft still belongs here, even off-screen.
            if path.is_none() && ((index >= on_screen && kept.draft.is_empty()) || !kept.cwd.is_dir()) {
                continue;
            }
            // Panes that showed one session come back on one slot, sharing its draft.
            if let Some(slot) = path.as_ref().and_then(|path| self.slots.iter().position(|slot| slot.path.as_ref() == Some(path))) {
                if index < on_screen {
                    self.panes.push(Pane { target: Target::Session(slot), scroll: kept.scroll, anchor: None });
                }
                continue;
            }
            let slot = self.slots.len();
            let title = if kept.title.is_empty() { path.as_deref().map_or_else(|| NEW_TITLE.into(), crate::session::id_of) } else { kept.title };
            self.slots.push(Slot { cwd: kept.cwd, opened: true, saved: path.is_some(), restored: true, remote, ..Slot::new(path, title) });
            self.slots[slot].draft.insert(&kept.draft);
            if index < on_screen {
                self.panes.push(Pane { target: Target::Session(slot), scroll: kept.scroll, anchor: None });
            }
        }
        // Off-screen drafts stay in the sidebar, never promoted into unexpected panes.
        // If all saved panes vanished, start a fresh pane without discarding those drafts.
        if self.panes.is_empty() { return false; }
        self.focus = state.focus.min(self.panes.len() - 1);
        self.sidebar = state.sidebar;
        self.sidebar_width = state.sidebar_width.clamp(SIDEBAR_MIN_WIDTH, SIDEBAR_MAX_WIDTH);
        self.layout = state.layout;
        self.pane_sizes = state.pane_sizes;
        true
    }

    // Save changed content; state::Saved keeps unchanged snapshots alive without rewriting them.
    // --single saves only for /restart, which reads it back as it starts; its file goes otherwise.
    fn save_state(&mut self) -> std::io::Result<()> {
        if self.single && !self.restart {
            let _ = std::fs::remove_file(&self.state_file);
            return Ok(());
        }
        // Even a missing or unreadable file stays named here until the user closes its row.
        let kept = |slot: &Slot, scroll: usize| match &slot.remote {
            Some(remote) => state::Kept { remote: slot.path.as_ref().map(|path| (remote.node.clone(), path.to_string_lossy().into_owned())), title: slot.title.clone(), cwd: slot.cwd.clone(), scroll, draft: slot.draft.text.clone(), ..Default::default() },
            None => state::Kept { session: slot.path.clone(), title: slot.title.clone(), cwd: slot.cwd.clone(), scroll, draft: slot.draft.text.clone(), ..Default::default() },
        };
        let saved = |pane: &Pane| match pane.target {
            Target::Scratchpad(board) => self.scratchpads[board].writable(),
            _ => true,
        };
        let panes = self
            .panes
            .iter()
            .filter(|pane| saved(pane))
            .map(|pane| match pane.target {
                Target::Session(slot) => kept(&self.slots[slot], pane.scroll),
                Target::Scratchpad(board) => {
                    let board = &self.scratchpads[board];
                    state::Kept {
                        scratchpad: Some(board.path.clone()),
                        scratch_host: board.node().map(str::to_string),
                        cwd: board.cwd.clone(),
                        scroll: pane.scroll,
                        draft: board.draft.text.clone(),
                        ..Default::default()
                    }
                }
                Target::Terminal(index) => {
                    let terminal = &self.terminals[index];
                    state::Kept {
                        terminal: Some((terminal.node.clone(), terminal.name.clone())),
                        terminal_kind: terminal.kind,
                        terminal_here: !terminal.far(),
                        ..Default::default()
                    }
                }
                Target::Files(index) => state::Kept {
                    files: Some(self.browsers[index].saved()),
                    ..Default::default()
                },
            })
            .collect();
        let elsewhere = |index: usize| {
            !self
                .panes
                .iter()
                .any(|pane| pane.target == Target::Session(index))
        };
        let mut open: Vec<_> = (0..self.slots.len())
            .filter(|&index| elsewhere(index) && (self.slots[index].opened || !self.slots[index].draft.text.is_empty()))
            .map(|index| kept(&self.slots[index], 0))
            .collect();
        open.extend(self.scratchpads.iter().enumerate().filter(|(index, board)| !board.draft.text.is_empty() && !self.panes.iter().any(|pane| pane.target == Target::Scratchpad(*index))).map(|(_, board)| state::Kept { scratchpad: Some(board.path.clone()), scratch_host: board.node().map(str::to_string), cwd: board.cwd.clone(), draft: board.draft.text.clone(), ..Default::default() }));
        let focus = self.panes[..self.focus].iter().filter(|pane| saved(pane)).count();
        let text = serde_json::to_string_pretty(&state::State { panes, focus, sidebar: self.sidebar, sidebar_width: self.sidebar_width, layout: self.layout, pane_sizes: self.pane_sizes, open, machines: self.remote.machines.clone() }).unwrap_or_default();
        self.saved_state.save(&self.state_file, &text)
    }

    // A slot for this machine's session in `path`, the one already showing it when there is one.
    fn open(&mut self, path: PathBuf) -> usize {
        self.slots.iter().position(|slot| slot.remote.is_none() && slot.path.as_ref() == Some(&path)).unwrap_or_else(|| {
            self.slots.push(Slot { saved: true, ..Slot::new(Some(path), NEW_TITLE.into()) });
            self.slots.len() - 1
        })
    }

    fn retire(&mut self, value: impl Send + 'static) {
        let _ = self.asks.send(Box::new(move || { drop(value); (0, Update::Nothing) }));
    }

    // A slot's session made by its host, for its first message (what's typed waits in its outbox
    // until the session is made and attached): on this machine or its node, in its folder, on the
    // model, level, name and team chosen for it. Its row shows it as it was meanwhile.
    pub(super) fn create(&mut self, slot: usize) {
        let view = &mut self.slots[slot];
        if view.sending != 0 { return; }
        view.sending += 1;
        let node = view.remote.as_ref().map(|remote| remote.node.clone());
        // This directory came from the session's own host. Don't remap it through our home.
        let cwd = &view.cwd;
        // --use (in its flags) has the host pick the model and level, unless --model or
        // --thinking name them.
        let asked = view.flags.as_deref().map(crate::cli::parse).unwrap_or_default();
        let picked = |given: String, named: Option<String>| if asked.use_scale.is_some() { named } else { Some(given).filter(|value| !value.is_empty()) };
        let (model, thinking) = (picked(view.model.clone(), crate::cli::model_name(&asked)), picked(view.thinking.clone(), asked.thinking.clone()));
        let named = Some(view.title.clone()).filter(|title| title != NEW_TITLE);
        let request = serde_json::json!({"do": "new", "cwd": cwd, "model": model, "thinking": thinking, "use": asked.use_scale,
            "name": named, "team": Some(&view.team).filter(|team| !team.models.is_empty())});
        let ticket = Arc::downgrade(&view.incarnation);
        self.host_ask(node, request, crate::attach::client::SHORT_REPLY, move |made| remote::Reply::Made(ticket, made));
    }

    fn session_index(&self) -> usize {
        let Target::Session(index) = self.panes[self.focus].target else { unreachable!("scratchpad input is not session input") };
        index
    }

    fn current(&self) -> &Slot {
        &self.slots[self.session_index()]
    }

    fn focused(&mut self) -> &mut Slot {
        let index = self.session_index();
        &mut self.slots[index]
    }

    // Which of `rows` the focused pane shows: its session, or its terminal.
    fn sidebar_at(&self, rows: &[(usize, SidebarRow)]) -> Option<usize> {
        rows.iter().position(|(_, row)| match (row, self.panes[self.focus].target) {
            (SidebarRow::Session(slot), Target::Session(focused)) => *slot == focused,
            (SidebarRow::Terminal(row), Target::Terminal(index)) => {
                let term = &self.terminals[index];
                term.kind == Some(row.kind) && term.node == row.node && term.name == row.name
            }
            _ => false,
        })
    }

    // Show the session or terminal before (`earlier`) or after the focused pane's in the sidebar's
    // list, at once, wrapping at the ends: the sessions and terminals a click reaches, with the
    // project headers passed over. The sidebar scrolls to keep it in view (draw_sidebar).
    fn next_sidebar(&mut self, earlier: bool) {
        let (_, rows) = self.sidebar_content(usize::from(self.sidebar_width));
        if rows.is_empty() { return; }
        let next = match self.sidebar_at(&rows) {
            Some(at) if earlier => (at + rows.len() - 1) % rows.len(),
            Some(at) => (at + 1) % rows.len(),
            None if earlier => rows.len() - 1,
            None => 0,
        };
        self.sidebar_follow = true;
        match rows[next].1.clone() {
            // From a terminal, back to the pane that shows sessions, not one more beside it.
            SidebarRow::Session(slot) => {
                if self.term_focused().is_some() && let Some(pane) = self.panes.iter().rposition(|pane| matches!(pane.target, Target::Session(_))) { self.focus = pane; }
                self.show(slot);
            }
            SidebarRow::Terminal(row) => self.step_terminal(row),
        }
    }

    fn choose_sidebar(&mut self, row: SidebarRow) {
        match row {
            SidebarRow::Session(slot) => self.show(slot),
            SidebarRow::Terminal(row) => self.choose_terminal(row),
        }
    }

    fn sidebar_picker(&mut self) {
        if self.one_session() { return; }
        let (lines, hits) = self.sidebar_content(usize::from(u16::MAX));
        let selected = self.sidebar_at(&hits).unwrap_or(0);
        let items = hits.iter().enumerate().map(|(at, (line, _))| {
            let text: String = lines[*line].spans.iter().map(|span| span.content.as_ref()).collect();
            format!("{} · {}", at + 1, text.trim())
        }).collect();
        self.sidebar_choices = hits.into_iter().map(|(_, row)| row).collect();
        self.pick("sidebar", items, "", |app, choice| {
            let at = choice.split_whitespace().next().and_then(|at| at.parse::<usize>().ok()).and_then(|at| at.checked_sub(1));
            if let Some(row) = at.and_then(|at| app.sidebar_choices.get(at)).cloned() { app.choose_sidebar(row); }
        });
        if let Some(picker) = &mut self.picker { picker.selected = selected; }
    }

    // Prepare a session's view without choosing its destination; its row stays open here until the
    // user closes it. Showing a session runs nothing: it's attached to (attach_shown).
    fn prepared_pane(&mut self, slot: usize) -> Pane {
        self.slots[slot].opened = true;
        self.slots[slot].unread = false;
        Pane { target: Target::Session(slot), scroll: 0, anchor: None }
    }

    fn show(&mut self, slot: usize) {
        let leaving = self.panes[self.focus].target;
        // A session picked while a terminal has the focus opens beside it: replacing the pane would
        // end a local shell.
        if matches!(leaving, Target::Terminal(_)) { return self.open_beside(slot); }
        // --single keeps no session open but the one shown (a /fork's or /clear's leaves it).
        if let Target::Session(leaving) = leaving { self.slots[leaving].opened &= !self.single; }
        self.panes[self.focus] = self.prepared_pane(slot);
        match leaving {
            Target::Session(_) | Target::Terminal(_) => {},
            Target::Scratchpad(board) => { self.invalidate_scratch(board); self.clear_scratch_images(board); },
            Target::Files(index) => self.files_close(index),
        }
        self.attach_shown();
    }

    // Resume beside the current task, never replacing its pane or stealing its editor.
    // Sidebar navigation still uses show(); restoration and closing choose focus separately.
    fn open_beside(&mut self, slot: usize) {
        if self.single { self.show(slot); return; }
        if self.panes.iter().any(|pane| pane.target == Target::Session(slot)) { return; }
        if self.panes.len() >= MAX_PANES { self.notice = Some("All four panes are occupied; close a pane first.".into()); return; }
        let pane = self.prepared_pane(slot);
        self.panes.push(pane);
        self.attach_shown();
    }

    // Text pasted into the picker's filter or the editor, with line ends and tabs evened out.
    fn paste_text(&mut self, text: &str) {
        // An early/repeated key paste must not reach an ordinary picker or the draft.
        if self.model_probe || self.model_add.is_some() && self.picker.as_ref().is_some_and(|picker| !picker.text) { return; }
        let text = text.replace("\r\n", "\n").replace('\r', "\n").replace('\t', TAB_SPACES);
        if let Some(picker) = &mut self.picker {
            picker.filter.push_str(&text);
            self.folder_choices();
        } else if let Some(index) = self.term_focused() {
            self.term_paste(index, &text);
        } else if !self.scratch_reading() {
            self.draft_mut().insert(&text);
        }
    }

    // Paste from the clipboard (or the primary selection), read through the desktop's tool.
    fn paste(&mut self, primary: bool) {
        clip::paste(self, primary);
    }

    // A new session on the focused one's model and level, or the focused one itself when it's an
    // empty one nobody has typed into yet, so ^n and /clear don't pile up empty rows.
    fn new_session(&mut self) -> Option<usize> {
        self.new_session_in(None, None, true)
    }

    // The same in another directory (None: the focused session's), with the command line's flags
    // when given (/new <dir> --model … --pair …): the model and level, its team and name, and
    // its own tools and prompt settings. Without flags it takes the focused session's model and
    // level. The session host makes it, in that directory, with its first message (create).
    fn new_session_in(&mut self, dir: Option<PathBuf>, args: Option<(crate::cli::Args, Vec<String>)>, reuse: bool) -> Option<usize> {
        let current = match self.panes[self.focus].target { Target::Session(slot) => Some(&self.slots[slot]), _ => None };
        let dir = dir.unwrap_or_else(|| if self.focus_cwd().as_os_str().is_empty() { self.host.cwd.clone() } else { self.focus_cwd().to_path_buf() });
        if reuse && current.is_some_and(|current| current.empty() && current.cwd == dir && current.remote.is_none()) && args.is_none() {
            return Some(self.session_index());
        }
        let flags = args.as_ref().map(|(args, _)| args);
        let local = current.filter(|current| current.remote.is_none());
        // With --use and no --model, its host picks the model when it makes it.
        let scaled = flags.is_some_and(|args| args.use_scale.is_some());
        let model = flags.and_then(crate::cli::model_name).or_else(|| local.filter(|_| !scaled).map(|current| current.model.clone()).filter(|model| !model.is_empty())).or_else(|| self.model.clone().filter(|_| !scaled)).unwrap_or_default();
        let thinking = flags.and_then(|args| args.thinking.clone()).or_else(|| local.map(|current| current.thinking.clone()).filter(|level| !level.is_empty())).unwrap_or_default();
        let title = flags.and_then(|args| args.name.clone()).unwrap_or_else(|| NEW_TITLE.into());
        let team = flags.and_then(|args| args.team.clone()).unwrap_or_default();
        self.slots.push(Slot { cwd: dir, model, thinking, team, flags: args.map(|(_, words)| words), opened: true, ..Slot::new(None, title) });
        Some(self.slots.len() - 1)
    }

    // The editor's text: a command, a prompt, or steering for a run in progress.
    fn submit(&mut self) {
        if self.reading() { return; }
        // A scratchpad's or a files pane's command line takes only commands.
        let command_only = matches!(self.panes[self.focus].target, Target::Scratchpad(board) if self.scratchpads[board].mode == scratch::Mode::Command) || self.files_focused().is_some();
        let text = self.draft_mut().take();
        if let Target::Scratchpad(board) = self.panes[self.focus].target { self.scratchpads[board].mode = scratch::Mode::Read; }
        self.files_leave_command();
        if text.trim().is_empty() {
            return;
        }
        if self.history.last() != Some(&text) {
            self.history.push(text.clone());
        }
        // A command is its name right after the slash; "/ something" is a message like any other.
        if let Some(command) = text.strip_prefix('/')
            && command.starts_with(|character: char| !character.is_whitespace())
            && self.command(command)
        {
            return;
        }
        if command_only {
            if let Target::Scratchpad(board) = self.panes[self.focus].target { self.scratchpads[board].mode = scratch::Mode::Command; }
            if let Some(index) = self.files_focused() { self.browsers[index].commanding = true; }
            self.draft_mut().insert(&text); self.notice = Some("Command not found; draft kept. /help lists commands.".into()); return;
        }
        if self.append_pending() { self.draft_mut().insert(&text); self.notice = Some("An append is still pending; draft kept.".into()); }
        else if matches!(self.panes[self.focus].target, Target::Scratchpad(_)) { self.append_scratch(text); }
        else { self.send(text, crate::message::InputOrigin::keyboard()); }
    }

    // A message for the focused session, on its attachment, whoever runs it and wherever (send_on).
    // One for a session not made yet waits in its outbox while its host makes it (create).
    fn send(&mut self, text: String, _origin: crate::message::InputOrigin) {
        if !matches!(self.panes[self.focus].target, Target::Session(_)) { self.notice = Some("Focus a session to send an agent a message.".into()); return; }
        if self.current().closing { self.focused().draft.insert(&text); self.notice = Some("The session is closing; draft kept.".into()); return; }
        let pane = self.focus;
        self.panes[pane].scroll = 0;
        let slot = self.session_index();
        let view = &mut self.slots[slot];
        if view.title == NEW_TITLE && view.path.is_none() { view.title = render::fit(text.lines().next().unwrap_or(""), crate::host::TITLE_CHARS); }
        if view.path.is_none() {
            view.outbox.push(text);
            self.create(slot);
            return;
        }
        self.send_on(slot, text);
    }

    // Work with other models in the focused session (none: alone again), and say how.
    fn set_team(&mut self, team: crate::host::Team) {
        let names = team.models.join(" and ");
        self.notice = Some(match (team.models.is_empty(), team.pair) {
            (true, _) => "Working alone again.".into(),
            (false, true) => format!("A pair with {names}: after you ask, the two answer each other in turn until one says it's done, then it's your turn. /pair off ends it."),
            (false, false) => format!("A trio with {names}: each answer is checked by {names}, then it's your turn. /trio off ends it."),
        });
        self.focused().team = team.clone();
        self.tell(Command::Team(team));
    }

    // A command for the focused session's runtime, on its attachment (attach/controls.rs): its
    // model, level and name as settings (which also hold when nothing runs it), the rest as runtime
    // commands. A session not made yet keeps what it can for when it's made (create).
    fn tell(&mut self, command: Command) {
        let slot = self.session_index();
        match command {
            Command::Model(model) => self.session_setting("model", &model),
            Command::Thinking(level) => self.session_setting("thinking", &level),
            Command::Name(name) => self.session_setting("name", &name),
            Command::Team(team) if self.slots[slot].path.is_none() => self.slots[slot].team = team,
            command => {
                let told = serde_json::to_value(&command).unwrap_or_default();
                let name = told["name"].as_str().unwrap_or("command").to_string();
                self.session_input(&name, serde_json::json!({"do": "command", "name": told["name"], "value": told["value"]}));
            }
        }
    }

    // Choose from a list; an argument that matches one item picks it at once.
    fn pick(&mut self, title: &'static str, items: Vec<String>, filter: &str, apply: fn(&mut App, String)) {
        self.picker_ticket = Arc::new(());
        let picker = Picker { title: title.to_string(), items, filter: filter.to_string(), selected: 0, apply, delete: None, confirming: false, free: None, answer: None, cancel: None, question: None, text: false, masked: false };
        let shown = picker.shown();
        if !filter.is_empty() && (shown.len() == 1 || shown.iter().any(|item| item.as_str() == filter)) {
            let choice = shown.iter().find(|item| item.as_str() == filter).unwrap_or(&shown[0]).to_string();
            apply(self, choice);
            return;
        }
        self.picker = Some(picker);
    }

    // Put an open picker's selection on `item` when it's listed, and leave it at the top when not.
    fn select(&mut self, item: &str) {
        if let Some(picker) = &mut self.picker {
            picker.selected = picker.shown().iter().position(|shown| *shown == item).unwrap_or(0);
        }
    }

    // In --single, say that there's only the one session. Output: whether it's --single.
    fn one_session(&mut self) -> bool {
        if self.single {
            self.notice = Some(SINGLE.into());
        }
        self.single
    }

    fn split(&mut self) {
        if self.one_session() {
            return;
        }
        if self.panes.len() >= MAX_PANES {
            self.notice = Some("All four panes are occupied; close a pane first.".into());
            return;
        }
        if self.remote_new("", true) {
            return;
        }
        if let Some(slot) = self.new_session_in(None, None, false) {
            self.panes.push(Pane { target: Target::Session(slot), scroll: 0, anchor: None });
        }
    }

    fn close_pane(&mut self) {
        if self.panes.len() > 1 {
            let target = self.panes.remove(self.focus).target;
            self.focus = self.focus.min(self.panes.len() - 1);
            match target {
                Target::Session(_) => {},
                Target::Scratchpad(board) => { self.invalidate_scratch(board); self.clear_scratch_images(board); },
                Target::Terminal(index) => self.term_close(index),
                Target::Files(index) => self.files_close(index),
            }
        } else if let Some(slot) = self.new_session_in(None, None, false) {
            // The last pane, closed, becomes a new session; a terminal's program ends with it.
            if let Some(index) = self.term_focused() { self.term_close(index); self.panes[self.focus] = self.prepared_pane(slot); } else { self.show(slot); }
        }
        if let Err(error) = self.save_state() { self.notice = Some(format!("Pane closed, but snapshot could not be saved: {error}")); }
    }

    // Stop on the session's host, independently of the attachment that carries its messages.
    // The session and the editor stay open; there is no prompt for the model to answer.
    fn interrupt(&mut self) {
        let Target::Session(slot) = self.panes[self.focus].target else { return };
        let view = &mut self.slots[slot];
        if view.closing { return; }
        view.hold_outbox();
        let Some(file) = &view.path else { return };
        let node = view.remote.as_ref().map(|remote| remote.node.clone());
        let request = serde_json::json!({"do": "stop-session", "file": file});
        self.host_ask(node, request, crate::attach::client::SHORT_REPLY, remote::Reply::Said);
        self.notice = Some("Stopping session…".into());
    }

    // Claude Code's "send now": the draft joins the queue and the model reads it all now. Commands
    // the turn is running move to the background, so the turn goes on to the queue at once; when
    // nothing can move (the model is writing), the run stops and the queue is the next prompt. With
    // nothing running it's enter.
    fn send_now(&mut self) {
        if !matches!(self.panes[self.focus].target, Target::Session(_)) || self.current().closing || !self.current().busy() {
            self.submit();
            return;
        }
        let slot = self.session_index();
        let text = self.focused().draft.take();
        if !text.trim().is_empty() {
            self.history.push(text.clone());
            self.send_on(slot, text);
        }
        if !self.attach_input(slot, serde_json::json!({"do": "hurry"}), None) { self.notice = Some("Not attached right now, so it wasn't hurried.".into()); }
    }

    // Take what's queued back into the editor, one per line ahead of the draft (its answer puts it
    // there, attach.rs). Output: whether there was anything.
    fn take_back(&mut self) -> bool {
        let slot = self.session_index();
        !self.slots[slot].held.is_empty() && self.attach_input(slot, serde_json::json!({"do": "take-back"}), None)
    }

    // Each tick: the hosts asked for their rows when due (remote.rs list_tick), the scratchpads
    // looked at, the shown sessions attached, and this terminal's state saved.
    fn tick(&mut self) {
        if self.quit { return; }
        self.scan_scratchpads();
        self.list_tick();
        self.attach_shown();
        let _ = self.save_state();
    }

    // The sessions in the sidebar's order: open ones, then earlier ones, the gone left out.
    // Grouped by project (the session's directory): this one's first, then the others in the order
    // they first come up; open sessions ahead of earlier ones in each, earlier ones newest first.
    // Open is open here or in a piccosta elsewhere, on this machine or the session's own.
    fn listed(&self) -> Vec<usize> {
        let mut listed: Vec<usize> = (0..self.slots.len()).filter(|&index| !self.slots[index].gone()).collect();
        let mut projects: Vec<&Path> = vec![&self.host.cwd];
        for &index in &listed {
            if !projects.contains(&self.project_of(index)) {
                projects.push(self.project_of(index));
            }
        }
        let project = |index: usize| projects.iter().position(|project| *project == self.project_of(index)).unwrap_or(projects.len());
        listed.sort_by_key(|&index| (project(index), !self.slots[index].running));
        // A subagent's row comes right after its parent's (and after its siblings').
        let (children, mut order): (Vec<usize>, Vec<usize>) = listed.into_iter().partition(|&index| self.slots[index].parent.is_some());
        for child in children {
            let parent = self.slots[child].parent.and_then(|parent| order.iter().position(|&index| index == parent));
            let mut at = parent.map_or(order.len(), |parent| parent + 1);
            while order.get(at).is_some_and(|&index| self.slots[index].parent.is_some()) {
                at += 1;
            }
            order.insert(at, child);
        }
        order
    }

    // A subagent follows its top parent's group. Bound the walk so a parent loop can't hang input.
    fn project_of(&self, mut index: usize) -> &Path {
        for _ in 0..self.slots.len() {
            match self.slots[index].parent {
                Some(parent) if parent < self.slots.len() => index = parent,
                _ => break,
            }
        }
        // A far session's directory under its home groups with the same path under ours.
        if let Some(remote) = &self.slots[index].remote { return &remote.project; }
        &self.slots[index].cwd
    }

    // Dismiss an already closed view. Trust the host's acknowledgement, not the last busy status
    // the attachment happened to deliver. Show another session when this was the only one visible.
    fn close(&mut self, slot: usize) -> bool {
        // Another session to show, needed only when every pane shows this one.
        let showing: Vec<usize> = (0..self.panes.len()).rev().filter(|&pane| self.panes[pane].target == Target::Session(slot)).collect();
        // In --single a fresh session takes the pane, or nothing closes (an empty one would be reused, and
        // with no model to start on there's none).
        let next = if showing.len() < self.panes.len() { None } else if self.single {
            match self.new_session().filter(|&next| next != slot) { Some(next) => Some(next), None => return false }
        } else { self.listed().into_iter().find(|&index| index != slot && self.slots[index].running).or_else(|| self.new_session()) };
        // A fresh view, so opening it again doesn't show its messages twice; never saved, it's gone.
        // A remote row stays its node's, copied here or not.
        let (remote, cwd) = (self.slots[slot].remote.clone(), self.slots[slot].cwd.clone());
        let path = self.slots[slot].path.clone();
        self.slots[slot] = Slot { remote, cwd, ..Slot::new(path, self.slots[slot].title.clone()) };
        for pane in showing {
            if self.panes.len() > 1 {
                self.panes.remove(pane);
            } else {
                self.panes[pane] = Pane { target: Target::Session(next.unwrap_or(slot)), scroll: 0, anchor: None };
            }
        }
        self.focus = self.focus.min(self.panes.len() - 1);
        if matches!(self.panes[self.focus].target, Target::Session(_)) { self.focused(); }
        true
    }

    fn update(&mut self, slot: usize, update: Update) {
        // Document results don't name session slots. Dispatch them before borrowing a Slot.
        let update = match update {
            Update::Asked(delivery, update) => {
                if delivery { self.deliveries.pending -= 1; } else { self.asks.pending -= 1; }
                self.update(slot, *update);
                return;
            }
            Update::Scratch(board, ticket, result) => { self.scratch_result(board, ticket, *result); return; }
            Update::Node(reply) => { self.node_reply(*reply); return; }
            Update::Files(index, id, result) => { self.files_done(index, id, *result); return; }
            Update::Attached(ticket, frame) => { self.attached(slot, ticket, *frame); return; }
            Update::Remote(reply) => { self.remote_reply(*reply); return; }
            Update::Closed(ticket, result) => {
                if !ticket.ptr_eq(&Arc::downgrade(&self.slots[slot].incarnation)) { return; }
                let deleting = std::mem::take(&mut self.slots[slot].deleting);
                self.slots[slot].closing = false;
                match result {
                    Ok(()) => {
                        if deleting { self.notice = Some(format!("Deleted “{}” (saved files go to the trash).", self.slots[slot].title)); }
                        self.slots[slot].state = State::Idle;
                        // Text typed while shutdown was pending belongs in a fresh session, not the trash.
                        if deleting && !self.slots[slot].draft.text.is_empty() {
                            let (draft, cwd) = (std::mem::take(&mut self.slots[slot].draft), self.slots[slot].cwd.clone());
                            self.slots[slot] = Slot { draft, cwd, opened: true, ..Slot::new(None, NEW_TITLE.into()) };
                            self.notice = Some(match self.save_state() {
                                Ok(()) => "Session deleted; pending draft kept in a new session.".into(),
                                Err(error) => format!("Session deleted; draft kept here, but saving it failed: {error}"),
                            });
                        } else if self.close(slot) { self.slots[slot].path = None; }
                    }
                    Err(error) => {
                        let text = format!("Couldn't {} “{}”: {error}", if deleting { "delete" } else { "close" }, self.slots[slot].title);
                        self.slots[slot].messages.push(commands::report_message(text.clone()));
                        self.notice = Some(text);
                    }
                }
                return;
            }
            Update::Report(text) => { self.report(text); return; }
            Update::Clipboard(paste) => { paste.apply(self); return; }
            Update::Nothing => return,
            update => update,
        };
        let visible = self.panes.iter().any(|pane| pane.target == Target::Session(slot));
        let view = &mut self.slots[slot];
        match update {
            // The answer to a question picked here goes to the session's runtime, which takes the
            // first answer from any window.
            Update::Answered(id, choice) => { self.attach_input(slot, serde_json::json!({"do": "answer", "id": id, "choice": choice}), None); }
            Update::Closed(..) | Update::Report(_) | Update::Clipboard(_) | Update::Scratch(..) | Update::Files(..) | Update::Attached(..) | Update::Remote(..) | Update::Node(..) => unreachable!(),
            Update::Asked(..) | Update::Nothing => unreachable!(),
            Update::Event(event) => match *event {
                Event::AgentStart | Event::AutoRetryEnd { .. } => {
                    view.state = State::Running;
                    view.working_since.get_or_insert_with(Instant::now);
                }
                // The reply that was forming stays until the view brings it (attach.rs settle).
                Event::AgentSettled { .. } => {
                    view.state = State::Idle;
                    view.working_since = None;
                    view.unread = !visible;
                }
                Event::MessageStart { message: AgentMessage::Assistant(assistant) } => {
                    (view.partial, view.partial_model) = (Some(Vec::new()), Some((format!("{}/{}", assistant.provider, assistant.model), assistant.timestamp)));
                }
                Event::MessageUpdate { assistant_message_event, .. } => {
                    if let Some(parts) = &mut view.partial {
                        apply_delta(parts, &assistant_message_event);
                    }
                }
                Event::MessageEnd { message } => {
                    if let AgentMessage::Assistant(reply) = &message {
                        // What --single printed of it while it streamed goes with it (inline.rs).
                        if view.partial_model.as_ref().is_some_and(|(_, started)| *started == self.streamed.0) {
                            self.streamed.0 = reply.timestamp;
                        }
                        view.partial = None;
                    }
                    view.remember(message);
                }
                Event::ToolExecutionStart { tool_call_id, .. } => {
                    view.tools.insert(tool_call_id.clone(), ToolView { running: true, ..Default::default() });
                    view.touch(&tool_call_id);
                }
                Event::ToolExecutionUpdate { tool_call_id, partial_result, .. } => {
                    view.tools.insert(tool_call_id.clone(), ToolView::counted(partial_result.get("details"), false, true));
                    view.touch(&tool_call_id);
                }
                // What it said comes with its result's message; until then, how much it said.
                Event::ToolExecutionEnd { tool_call_id, result, is_error, .. } => {
                    if view.tools.get(&tool_call_id).is_none_or(|tool| tool.running) { view.tools.insert(tool_call_id.clone(), ToolView::counted(result.get("details"), is_error, false)); }
                    view.touch(&tool_call_id);
                }
                Event::AutoRetryStart { attempt, max_attempts, delay_ms, error_message } => {
                    view.state = State::Retrying(format!("retry {attempt}/{max_attempts} in {}s: {}", delay_ms / 1000, render::fit(&error_message, 60)));
                }
                Event::CompactionStart { reason } => view.state = State::Compacting(format!("compacting ({})", reason.label())),
                // A compaction says what it did, and the context is the summary's size from now on.
                // Idle and manual compactions run standalone without a following AgentSettled event.
                Event::CompactionEnd { reason, error_message, result, .. } => {
                    let idle = reason == crate::compaction::Reason::Idle;
                    let standalone = matches!(reason, crate::compaction::Reason::Idle | crate::compaction::Reason::Manual);
                    view.state = if standalone { State::Idle } else { State::Running };
                    let mut inline_report = None;
                    if let Some(result) = result {
                        let before = result.get("tokensBefore").and_then(Value::as_u64).unwrap_or(0);
                        let after = result.get("estimatedTokensAfter").and_then(Value::as_u64).unwrap_or(0);
                        view.context_tokens = after;
                        let what = if idle { crate::compaction::IDLE_LINE.to_string() } else { format!("Compacted ({})", reason.label()) };
                        if self.inline {
                            let summary = result.get("summary").and_then(Value::as_str).map(str::trim).unwrap_or("").to_string();
                            let header = format!("{what}: {} → about {} tokens of context", crate::cache::tokens(before), crate::cache::tokens(after));
                            inline_report = Some((before, header, summary));
                        } else {
                            let text = format!("{what}: {} → about {} tokens of context (ctrl+o on summary above to inspect)", crate::cache::tokens(before), crate::cache::tokens(after));
                            view.messages.push(commands::event_report_message(text));
                        }
                    }
                    if let Some((before, header, summary)) = inline_report && slot == self.session_index() {
                        self.inline_notes.push((slot, before, header, summary));
                    }
                    if let Some(error) = error_message {
                        self.notice = Some(error);
                    }
                }
                Event::EntryAppended { entry: entry @ crate::session::SessionEntry::Usage { .. } } => view.account(&entry),
                Event::EntryAppended { entry: crate::session::SessionEntry::Custom { custom_type, data: Some(data), .. } } if custom_type == crate::intent_review::RECORD => {
                    view.messages.push(commands::event_report_message(crate::intent_review::line(&data)));
                }
                Event::EntryAppended { entry: crate::session::SessionEntry::Custom { custom_type, data: Some(miss), .. } } if custom_type == crate::cache::MISS_TYPE => {
                    view.messages.push(commands::event_report_message(crate::cache::line(&miss)));
                }
                Event::EntryAppended { entry: crate::session::SessionEntry::Custom { custom_type, data: Some(note), .. } } if matches!(custom_type.as_str(), crate::provider::claude::NOTICE_TYPE | crate::session::DROPPED_TYPE | crate::voice::HANGUP_NOTICE | crate::voice::NOTE) => {
                    view.messages.push(commands::event_report_message(note["text"].as_str().unwrap_or_default().to_string()));
                }
                _ => {}
            },
        }
    }

    fn input(&mut self, input: Input) {
        if matches!(input, Input::Key(_) | Input::Paste(_) | Input::FocusGained | Input::Mouse(_)) {
            self.active = crate::clock::now_ms() as u64;
        }
        match input {
            Input::Key(key) if key.kind != KeyEventKind::Release => self.key(key),
            Input::Paste(text) => self.paste_text(&text),
            Input::Mouse(mouse) => {
                let at = Position::new(mouse.column, mouse.row);
                let pane = self.pane_rects.iter().position(|rect| rect.contains(at));
                // Over a terminal the wheel is the terminal's, and a press there gives it the keyboard.
                if self.picker.is_none() && let Some(&(pane, body)) = self.term_bodies.iter().find(|(_, body)| body.contains(at)) && let Target::Terminal(index) = self.panes[pane].target {
                    match mouse.kind {
                        MouseEventKind::ScrollUp | MouseEventKind::ScrollDown => return self.term_wheel(index, mouse.kind == MouseEventKind::ScrollUp, at, body),
                        MouseEventKind::Down(MouseButton::Left) => { (self.focus, self.selection) = (pane, None); return self.term_resume(index); }
                        _ => {}
                    }
                }
                // Over a files pane the wheel moves its selection, or its preview.
                if self.picker.is_none() && matches!(mouse.kind, MouseEventKind::ScrollUp | MouseEventKind::ScrollDown) && let Some(Target::Files(index)) = pane.map(|pane| self.panes[pane].target) {
                    return self.files_move(index, if mouse.kind == MouseEventKind::ScrollUp { -(WHEEL_ROWS as isize) } else { WHEEL_ROWS as isize });
                }
                match mouse.kind {
                    // The wheel scrolls the pane under it, or while a selection is dragged its pane, the
                    // selection's end going with it.
                    MouseEventKind::ScrollUp | MouseEventKind::ScrollDown => {
                        if let Some(pane) = self.selection.as_ref().filter(|selection| selection.held).map_or(pane, |selection| Some(selection.pane)) {
                            let scroll = &mut self.panes[pane].scroll;
                            *scroll = if mouse.kind == MouseEventKind::ScrollUp { *scroll + WHEEL_ROWS } else { scroll.saturating_sub(WHEEL_ROWS) };
                        } else if self.picker.is_none() && self.sidebar_rect.contains(at) {
                            let scroll = &mut self.sidebar_scroll;
                            *scroll = if mouse.kind == MouseEventKind::ScrollDown { *scroll + WHEEL_ROWS } else { scroll.saturating_sub(WHEEL_ROWS) };
                        }
                    }
                    // A shared border owns its resize until release, even outside its pane.
                    MouseEventKind::Down(MouseButton::Left) if self.picker.is_none() && self.pane_border(at).is_some() => {
                        self.pane_drag = self.pane_border(at);
                        self.selection = None;
                        self.editor_drag = false;
                    }
                    MouseEventKind::Drag(MouseButton::Left) if self.pane_drag.is_some() => {
                        if let Some((vertical, split, pane)) = self.pane_drag { self.resize_panes(vertical, split, pane, if vertical { at.y } else { at.x }); }
                    }
                    MouseEventKind::Up(MouseButton::Left) if self.pane_drag.is_some() => {
                        if let Some((vertical, split, pane)) = self.pane_drag.take() { self.resize_panes(vertical, split, pane, if vertical { at.y } else { at.x }); }
                        let _ = self.save_state();
                    }
                    // The sidebar's border owns its drag, even once the pointer crosses a pane.
                    MouseEventKind::Down(MouseButton::Left) if self.picker.is_none() && self.sidebar_rect.contains(at) && at.x + 1 == self.sidebar_rect.right() => {
                        self.sidebar_drag = true;
                        self.selection = None;
                        self.editor_drag = false;
                    }
                    MouseEventKind::Drag(MouseButton::Left) if self.sidebar_drag => self.resize_sidebar(at.x.saturating_sub(self.sidebar_rect.x).saturating_add(1)),
                    MouseEventKind::Up(MouseButton::Left) if std::mem::take(&mut self.sidebar_drag) => self.resize_sidebar(at.x.saturating_sub(self.sidebar_rect.x).saturating_add(1)),
                    // A press on a pane's conversation starts a selection there; a second or third quick
                    // press on the same cell selects its word or its row. One in the editor puts its
                    // cursor there, and a drag from it selects in the editor.
                    MouseEventKind::Down(MouseButton::Left) if self.picker.is_none() && self.close_rects.iter().any(|(_, rect)| rect.contains(at)) => {
                        if let Some(&(pane, _)) = self.close_rects.iter().find(|(_, rect)| rect.contains(at)) {
                            self.focus = pane;
                            self.close_pane();
                        }
                    }
                    MouseEventKind::Down(MouseButton::Left) if self.editor_area.0.contains(at) => {
                        let cursor = self.editor_offset(at);
                        (self.selection, self.editor_drag) = (None, true);
                        let draft = self.draft_mut();
                        (draft.anchor, draft.cursor) = (Some(cursor), cursor);
                    }
                    MouseEventKind::Drag(MouseButton::Left) if self.editor_drag => self.draft_mut().cursor = self.editor_offset(at),
                    MouseEventKind::Up(MouseButton::Left) if std::mem::take(&mut self.editor_drag) => self.draft_mut().cursor = self.editor_offset(at),
                    MouseEventKind::Down(MouseButton::Left) => {
                        if let Some(pane) = pane {
                            self.focus = pane;
                            let clicks = match self.last_click {
                                Some((when, place, count)) if place == at && when.elapsed() < MULTI_CLICK => count % 3 + 1,
                                _ => 1,
                            };
                            self.last_click = Some((Instant::now(), at, clicks));
                            let target = self.panes[pane].target;
                            self.selection = self.body_rects.get(pane).is_some_and(|body| body.contains(at)).then_some(Selection { pane, target, anchor: None, head: Default::default(), clicks, at, moved: true, held: true, copy: false });
                        } else if self.sidebar_rect.contains(at) {
                            let line = self.sidebar_scroll + usize::from(mouse.row - self.sidebar_rect.y);
                            if let Some((_, row)) = self.sidebar_rows.iter().find(|(row, _)| *row == line) { self.choose_sidebar(row.clone()); }
                        }
                    }
                    MouseEventKind::Drag(MouseButton::Left) => {
                        if let Some(selection) = &mut self.selection {
                            (selection.at, selection.moved) = (at, true);
                        }
                    }
                    // Letting go copies what's selected, as Claude Code does; a plain click selects nothing.
                    MouseEventKind::Up(MouseButton::Left) => {
                        if let Some(selection) = &mut self.selection {
                            (selection.at, selection.moved, selection.held, selection.copy) = (at, true, false, true);
                        }
                    }
                    // A right click pastes the clipboard, a middle click the primary selection.
                    MouseEventKind::Down(MouseButton::Right) => self.paste(false),
                    MouseEventKind::Down(MouseButton::Middle) => self.paste(true),
                    _ => {}
                }
            }
            // A drag that leaves the window stops there, its selection kept.
            Input::FocusLost => {
                self.selection.iter_mut().for_each(|selection| selection.held = false);
                self.editor_drag = false;
                self.sidebar_drag = false;
                self.pane_drag = None;
            }
            // tmux drops images sent to a hidden pane; send them all again on coming back.
            Input::FocusGained => self.lost_images(),
            _ => {}
        }
    }

    fn lost_images(&mut self) {
        let _ = self.tex.clear(&mut std::io::stdout());
        self.slots.iter_mut().for_each(|slot| slot.cache.clear());
        self.scan_scratchpads();
    }

    fn picker_hint(&self) -> String {
        let (choose, cancel) = (self.keys.short("picker-choose"), self.keys.short("picker-cancel"));
        if let Some(action) = self.rebind { return format!("{action}: {} · press keys · {choose} confirms · {cancel} cancels", self.captured.iter().map(|key| keys::Keys::key_name(*key)).collect::<Vec<_>>().join(" ")); }
        let Some(picker) = &self.picker else { return String::new() };
        if picker.confirming { return format!("{choose} deletes · {cancel} keeps"); }
        if picker.title == "keys" { return format!("type to search · {choose} rebind · {} reset · {} disable · {cancel} close", self.keys.short("reset-binding"), self.keys.short("disable-binding")); }
        let complete = if picker.free.is_some() { format!(" · {} completes a folder", self.keys.short("picker-complete")) } else { String::new() };
        format!("type to search · {}/{} move{complete} · {choose} choose · {cancel} cancel{}", self.keys.short("picker-up"), self.keys.short("picker-down"), if picker.delete.is_some() { format!(" · {} deletes", self.keys.short("picker-delete")) } else { String::new() })
    }

    fn key_hint(&self) -> String {
        if self.picker.is_some() { return self.picker_hint(); }
        let pane_keys = if self.panes.len() > 1 { format!("{} switch · {} close · ", self.keys.short("cycle-focus"), self.keys.short("close-pane")) } else { String::new() };
        if self.term_focused().is_some() {
            return if self.term_typing { format!("Keys go to the terminal · {} gives them to piccosta", self.keys.short("term-release")) } else { format!("{pane_keys}{} types in the terminal · {} keys", self.keys.short("submit"), self.keys.short("show-keys")) };
        }
        if self.files_focused().is_some() && self.files_browsing().is_none() {
            return format!("{pane_keys}{} runs the command · {} back · {} keys", self.keys.short("submit"), self.keys.short("stop"), self.keys.short("show-keys"));
        }
        if let Some(index) = self.files_focused() {
            if matches!(
                self.browsers[index].place,
                crate::costa::panes::Place::Node(_)
            ) {
                return format!(
                    "{pane_keys}type to filter · {} commands · {} opens · {} goes up · {} copies · Esc cancels",
                    self.keys.short("files-command"),
                    self.keys.short("files-open"),
                    self.keys.short("files-parent"),
                    self.keys.short("files-copy")
                );
            }
            return format!(
                "{pane_keys}type to filter · {} commands · {} opens · {} goes up · {} refreshes · {} copies · {} keys",
                self.keys.short("files-command"),
                self.keys.short("files-open"),
                self.keys.short("files-parent"),
                self.keys.short("files-refresh"),
                self.keys.short("files-copy"),
                self.keys.short("show-keys")
            );
        }
        if let Target::Scratchpad(board) = self.panes[self.focus].target {
            if !self.scratchpads[board].writable() && self.scratch_reading() {
                return format!(
                    "{pane_keys}Verified copy · wheel scrolls · {} commands",
                    self.keys.short("scratch-command")
                );
            }
            return if self.scratch_reading() {
                format!(
                    "{pane_keys}Read only; wheel scrolls · {} append · {} edit · {} keys",
                    self.keys.short("scratch-append"),
                    self.keys.short("scratch-edit"),
                    self.keys.short("show-keys")
                )
            } else {
                format!(
                    "{pane_keys}{} submit · {} back (draft kept) · {} keys",
                    self.keys.short("submit"),
                    self.keys.short("stop"),
                    self.keys.short("show-keys")
                )
            };
        }
        format!("{pane_keys}{} send · {} {} · {} keys (/keys)", self.keys.short("submit"), self.keys.short(if self.focus_busy() { "stop" } else { "sessions" }), if self.focus_busy() { "stop" } else { "sessions" }, self.keys.short("show-keys"))
    }

    fn save_binding(&mut self, action: &str, binding: Value) {
        if let Err(error) = self.keys.validate(action, &binding) { self.notice = Some(error); self.captured.clear(); return; }
        match crate::config::remember_key(&self.host.agent_dir, &self.host.cwd, action, binding) {
            Ok(()) => {
                self.command("keys reload");
                self.notice = Some(format!("Saved {action}: {}{}", self.keys.label(action), if self.keys.problems.is_empty() { String::new() } else { format!(" · {}", self.keys.problems.join(" · ")) }));
            }
            Err(error) => self.notice = Some(format!("Binding not saved: {error}")),
        }
    }

    fn key_action(&mut self, contexts: &[keys::Context], key: KeyEvent) -> Option<&'static str> {
        match self.keys.resolve(contexts, key) {
            keys::Match::Action(action) => Some(action), keys::Match::None => Some(""),
            keys::Match::Prefix(notice) => { self.notice = Some(notice); None }
        }
    }

    fn key(&mut self, key: KeyEvent) {
        use keys::Context::{Pane, Picker, Scratch, Selection};
        if let Some(action) = self.rebind {
            self.captured.push(key);
            match self.key_action(&[Picker], key) {
                Some("picker-cancel") => { self.rebind = None; self.captured.clear(); self.notice = None; }
                Some("picker-choose") => {
                    self.captured.truncate(self.captured.len() - self.keys.suffix_len("picker-choose", &self.captured));
                    let binding = self.captured.iter().map(|key| keys::Keys::key_name(*key)).collect::<Vec<_>>().join(" ");
                    self.save_binding(action, binding.into());
                }
                Some(_) => self.notice = None,
                None => {},
            }
            return;
        }
        // The release key on a terminal holding a copy from another machine, or a failed history
        // read, asks about it, whether or not the terminal has the keys (term.rs term_key hands
        // them back first).
        if self.picker.is_none() && !self.term_typing && let Some(index) = self.term_focused() && self.term_asks(index) && self.term_releases(key) { return self.term_offer(index); }
        // A terminal that has the keyboard takes every key but the one that hands it back.
        if self.picker.is_none() && self.term_typing && let Some(index) = self.term_focused() { return self.term_key(index, key); }
        let contexts = if self.picker.is_some() {
            let mut contexts = vec![keys::Context::Global];
            if self.picker.as_ref().is_some_and(|picker| picker.title == "keys") { contexts.push(keys::Context::Keys); }
            contexts.push(Picker); contexts
        } else {
            let mut contexts = vec![keys::Context::Global];
            if self.selection.is_some() || (!self.reading() && self.draft().selection().is_some()) { contexts.push(Selection); }
            if self.scratch_reading() { contexts.push(Scratch); }
            if self.files_browsing().is_some() { contexts.push(keys::Context::Files); }
            contexts.push(Pane);
            if !self.reading() { contexts.push(keys::Context::Editor); }
            contexts
        };
        let Some(action) = self.key_action(&contexts, key) else { return; };
        if action == "show-keys" { self.command("keys"); return; }
        if matches!(action, "reset-binding" | "disable-binding") {
            if let Some(selected) = self.picker.as_ref().and_then(|picker| picker.chosen()).as_deref().and_then(keys::Keys::action) {
                self.save_binding(selected, if action == "reset-binding" { keys::Keys::defaults(selected) } else { serde_json::json!([]) });
            }
            return;
        }
        if self.picker.is_some() { self.picker_key(action, key); return; }
        match action {
            "previous-session" | "next-session" if !self.single => return self.next_sidebar(action == "previous-session"),
            "sessions" => return self.sidebar_picker(),
            _ => {}
        }
        if !matches!(action, "cancel" | "quit-empty") { self.quit_armed = None; }
        let delete_armed = self.delete_armed.take();
        self.notice = None;
        if let Some(selection) = &mut self.selection {
            let at = &mut selection.at;
            selection.moved = action.starts_with("select-");
            match action {
                "copy-selection" => return selection.copy = true,
                "select-left" => return at.x = at.x.saturating_sub(1),
                "select-right" => return at.x = at.x.saturating_add(1),
                "select-up" => return at.y = at.y.saturating_sub(1),
                "select-down" => return at.y = at.y.saturating_add(1),
                "select-home" => return at.x = 0,
                "select-end" => return at.x = u16::MAX,
                "previous-session" | "next-session" | "scroll-up" | "scroll-down" => {}
                _ => self.selection = None,
            }
        }
        if let Some(index) = self.files_browsing() && self.files_key(index, action, key) { return; }
        match action {
            "submit" if self.term_focused().is_some() => { let index = self.term_focused().unwrap_or_default(); self.term_resume(index); }
            // Text selected in the editor (shift+arrows): ctrl+c copies it.
            "copy-selection" if !self.reading() && self.draft().selection().is_some() => {
                let draft = self.draft();
                let text = draft.selection().map(|range| draft.text[range].to_string()).unwrap_or_default();
                let via = clip::copy(&text);
                self.notice = Some(format!("Copied {} characters with {via}", text.chars().count()));
            }
            "paste" => { if !self.reading() { self.paste(false); } },
            // Ctrl+Shift+Delete clears what's typed; ↑ brings it back from the history.
            "clear-draft" if !self.reading() => {
                let text = self.draft_mut().take();
                if !text.trim().is_empty() && self.history.last() != Some(&text) {
                    self.history.push(text);
                }
            }
            // The Delete key with nothing typed deletes the session shown here: the first press says
            // which, a second soon after moves it to the trash and shows the next one in the list.
            "delete-session" if matches!(self.panes[self.focus].target, Target::Scratchpad(_)) && self.scratch_reading() => self.close_pane(),
            "delete-session" if self.draft().text.is_empty() && matches!(self.panes[self.focus].target, Target::Session(_)) => {
                let slot = self.session_index();
                if delete_armed.is_some_and(|(when, armed)| armed == slot && when.elapsed() < QUIT_CONFIRM) {
                    self.delete_shown();
                } else {
                    self.delete_armed = Some((Instant::now(), slot));
                    self.notice = Some(format!("{} again moves “{}” to the trash", self.keys.label("delete-session"), render::fit(&self.current().title, 60)));
                }
            }

            // Claude Code's ctrl+c: stop the run here; else clear the draft; else a second press
            // within QUIT_CONFIRM quits. ctrl+d on an empty draft quits the same two-press way.
            "cancel" if self.focus_busy() => self.interrupt(),
            "cancel" if !self.reading() && !self.draft().text.is_empty() => {
                self.draft_mut().take();
            }
            "cancel" | "quit-empty" if action == "cancel" || self.reading() || self.draft().text.is_empty() => {
                if self.quit_armed.is_some_and(|armed| armed.elapsed() < QUIT_CONFIRM) {
                    self.quit = true;
                } else {
                    self.quit_armed = Some(Instant::now());
                    let running = if self.slots.iter().any(Slot::busy) { " (its sessions run on)" } else { "" };
                    let pressed = self.keys.label(action);
                    self.notice = Some(format!("{pressed} again quits this window{running} (delete a session: {})", self.keys.label("delete-session")));
                }
            }
            // Scrolling doesn't make a running session immune to the stop key.
            "stop" if self.focus_busy() => self.interrupt(),
            "stop" if self.panes[self.focus].scroll > 0 => self.panes[self.focus].scroll = 0,
            "stop" => {
                if let Target::Scratchpad(board) = self.panes[self.focus].target {
                    self.scratchpads[board].mode = scratch::Mode::Read;
                } else if self.files_focused().is_some() { self.files_leave_command(); } else { self.interrupt(); }
                self.panes[self.focus].scroll = 0;
            }
            "scratch-append" => {
                if let Target::Scratchpad(board) = self.panes[self.focus].target
                    && self.scratchpads[board].writable()
                {
                    self.scratchpads[board].mode = scratch::Mode::Append;
                }
            }
            "scratch-command" => self.scratch_command(),
            "scratch-edit" => {
                self.scratch("edit")
            }
            "send-now" if !self.reading() => self.send_now(),
            "newline" if !self.reading() => self.draft_mut().insert("\n"),
            "submit" if !self.reading() => self.submit(),
            // A new session: where, from a list that starts with this directory (enter keeps it).
            "new-session" => {
                self.command("new");
            }
            "focus-left" => self.focus = self.focus.saturating_sub(1),
            "focus-right" => self.focus = (self.focus + 1).min(self.panes.len() - 1),
            "cycle-focus" => self.focus = (self.focus + 1) % self.panes.len(),
            "cycle-layout" => self.layout = self.layout.next(),
            "next-machine" if !self.single => {
                if let Target::Session(slot) = self.panes[self.focus].target {
                    let project = self.project_of(slot).to_path_buf();
                    self.remote_next_machine(&project);
                }
            }
            "pane-wider" | "pane-narrower" | "pane-taller" | "pane-shorter" => self.resize_focused(action),
            "split" => self.split(),
            "close-pane" => self.close_pane(),
            "toggle-tools" => {
                self.flags.tools_open = !self.flags.tools_open;
            }
            "toggle-thinking" => {
                self.flags.thinking_open = !self.flags.thinking_open;
            }
            "toggle-sidebar" => {
                self.sidebar = !self.sidebar;
                self.sidebar_drag = false;
            }
            "narrow-sidebar" => self.resize_sidebar(self.sidebar_rect.width.saturating_sub(1)),
            "widen-sidebar" => self.resize_sidebar(self.sidebar_rect.width.saturating_add(1)),
            "history-previous" if self.reading() => self.panes[self.focus].scroll += WHEEL_ROWS,
            "history-next" if self.reading() => self.panes[self.focus].scroll = self.panes[self.focus].scroll.saturating_sub(WHEEL_ROWS),
            "scroll-up" | "previous-session" => {
                let step = self.pane_rects.get(self.focus).map_or(10, |rect| usize::from(rect.height / 2));
                self.panes[self.focus].scroll += step;
            }
            "scroll-down" | "next-session" => {
                let step = self.pane_rects.get(self.focus).map_or(10, |rect| usize::from(rect.height / 2));
                let scroll = &mut self.panes[self.focus].scroll;
                *scroll = scroll.saturating_sub(step);
            }
            // Tab finishes a command name from what's typed: the first that fits.
            "complete" if !self.reading() && self.draft().text.starts_with('/') && !self.draft().text.contains(char::is_whitespace) => {
                if let Some(name) = commands::completions(&self.draft().text, false).first() {
                    let text = format!("{name} ");
                    *self.draft_mut() = Editor::with(text);
                }
            }
            // Down from a recalled prompt steps to the newer one, and past the newest to empty.
            "history-next" if !self.reading() && self.history.contains(&self.draft().text) => {
                let current = self.draft().text.clone();
                let position = self.history.iter().rposition(|entry| *entry == current).unwrap_or(0);
                let text = self.history.get(position + 1).cloned().unwrap_or_default();
                *self.draft_mut() = Editor::with(text);
            }
            // Up from the editor's first line takes back what's queued, as in Claude Code.
            "history-previous" if !self.reading() && !self.draft().text[..self.draft().cursor].contains('\n') && matches!(self.panes[self.focus].target, Target::Session(_)) && self.take_back() => {}
            "history-previous" if !self.reading() && (self.draft().text.is_empty() || self.history.contains(&self.draft().text)) => {
                let current = self.draft().text.clone();
                let position = self.history.iter().rposition(|entry| *entry == current).unwrap_or(self.history.len());
                if let Some(previous) = position.checked_sub(1).and_then(|index| self.history.get(index)).cloned() {
                    *self.draft_mut() = Editor::with(previous);
                }
            }
            _ if !self.reading() => {
                // An inapplicable pane action yields the real key to the editor registry.
                // An editor sequence already resolved above must not be looked up a second time.
                let action = if self.keys.context == Some(keys::Context::Editor) { action } else {
                    let Some(action) = self.key_action(&[keys::Context::Editor], key) else { return; };
                    action
                };
                self.draft_mut().key(action, key);
            }
            _ => {},
        }
    }

    fn picker_key(&mut self, action: &str, key: KeyEvent) {
        if action == "picker-cancel" { self.picker_ticket = Arc::new(()); }
        // Probes accept cancellation only; textless model choices reject typing and paste.
        if self.model_probe && action != "picker-cancel" { return; }
        if self.model_add.is_some() && self.picker.as_ref().is_some_and(|picker| !picker.text)
            && (action == "picker-backspace" || action.is_empty()) { return; }
        if action == "picker-paste" { self.paste(false); return; }
        let Some(picker) = &mut self.picker else { return };
        if picker.confirming {
            match action {
                "picker-choose" => {
                    let (choice, delete) = (picker.chosen(), picker.delete);
                    self.picker = None;
                    if let (Some(choice), Some(delete)) = (choice, delete) {
                        delete(self, choice);
                    }
                }
                // Keeping it closes the list too: whoever asked to delete is done with it.
                "picker-cancel" => self.picker = None,
                _ => {}
            }
            return;
        }
        match action {
            "picker-delete" if picker.delete.is_some() => picker.confirming = true,
            "picker-cancel" => {
                // A session's question refused: no to its call, which the runtime takes from here as
                // it would from any window.
                if let (Some(slot), Some(id)) = (picker.cancel, picker.question.clone()) { self.attach_input(slot, serde_json::json!({"do": "answer", "id": id, "choice": ""}), None); }
                self.picker = None;
                self.model_add = None;
                self.model_probe = false;
                self.model_flow += 1;
            }
            "picker-clear" => picker.filter.clear(),
            "picker-complete" => picker.complete(),
            "picker-up" => picker.selected = picker.selected.saturating_sub(1),
            "picker-down" => picker.selected += 1,
            "picker-backspace" => {
                picker.filter.pop();
                picker.selected = 0;
            }
            "" if !key.modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) => {
                if let KeyCode::Char(character) = key.code { picker.filter.push(character); picker.selected = 0; }
            }
            "picker-choose" => {
                let (choice, apply, answer) = (picker.chosen(), picker.apply, picker.answer.take());
                self.picker = None;
                if let Some(answer) = answer { if let Some(choice) = choice { let _ = answer.send(choice); } }
                else if let Some(choice) = choice { apply(self, choice); }
            }
            _ => {}
        }
        self.folder_choices();
    }

    // Abort every run, let the sessions write their last messages, then stop what's left.
    // Quit: the node services opened here close, and the asks out (a scratchpad's append, a scan)
    // finish within QUIT_WAIT, so what they keep is saved. The sessions run on in the session host.
    async fn shutdown(&mut self) {
        self.quit = true;
        self.node_services.close().await;
        let deadline = tokio::time::Instant::now() + QUIT_WAIT;
        while self.asks.pending != 0 || self.deliveries.pending != 0 {
            let Ok(Some((slot, update))) = tokio::time::timeout_at(deadline, self.updates.recv()).await else { break };
            self.update(slot, update);
        }
        // An append can fail while quitting. Its recovered draft must reach the snapshot too,
        // including one whose pane the user closed while the disk worker was still out.
        if !self.scratchpads.is_empty() { let _ = self.save_state(); }
    }

    // One axis of visible panes, in reading order. Grid rows share their column weights;
    // a full-width third pane has no horizontal divider but still has a vertical neighbor.
    fn pane_axis(&self, vertical: bool, pane: usize) -> Vec<Rect> {
        let Some(focused) = self.pane_rects.get(pane) else { return Vec::new() };
        let mut axis: Vec<Rect> = Vec::new();
        for &rect in &self.pane_rects {
            if !vertical && rect.y != focused.y { continue; }
            if axis.last().is_none_or(|last| if vertical { last.y != rect.y } else { last.x != rect.x }) { axis.push(rect); }
        }
        axis
    }

    fn pane_border(&self, at: Position) -> Option<(bool, usize, usize)> {
        let first = self.pane_rects.first()?;
        for (pane, rect) in self.pane_rects.iter().enumerate().filter(|(_, rect)| rect.contains(at)) {
            let vertical = if at.y == rect.y && rect.y > first.y { true } else if at.x == rect.x && rect.x > first.x { false } else { continue };
            let axis = self.pane_axis(vertical, pane);
            let split = axis.iter().position(|item| if vertical { item.y == rect.y } else { item.x == rect.x })?;
            if split > 0 { return Some((vertical, split, pane)); }
        }
        None
    }

    // Move only the two neighbors' shared boundary. Preserve their combined weight so other
    // panes stay put; minimum sizes keep a drag from hiding an editor or a close control.
    fn resize_panes(&mut self, vertical: bool, split: usize, pane: usize, coordinate: u16) {
        let axis = self.pane_axis(vertical, pane);
        if split == 0 || split >= axis.len() { return; }
        let extent = if vertical { axis.last().unwrap().bottom() - axis[0].y } else { axis.last().unwrap().right() - axis[0].x };
        let minimum = (if vertical { PANE_MIN_HEIGHT } else { PANE_MIN_WIDTH }).min(extent / axis.len() as u16);
        let (before, after) = (axis[split - 1], axis[split]);
        let (start, end) = if vertical { (before.y, after.bottom()) } else { (before.x, after.right()) };
        let available = (end - start).saturating_sub(2 * minimum);
        if available == 0 { return; }
        let weights = if vertical { &mut self.pane_sizes.heights } else { &mut self.pane_sizes.widths };
        let total = u32::from(weights[split - 1].max(1)) + u32::from(weights[split].max(1));
        let length = coordinate.saturating_sub(start).clamp(minimum, end - start - minimum) - minimum;
        let left = (u64::from(length) * u64::from(total)).div_ceil(u64::from(available)) as u32;
        let left = left.clamp(1, total - 1);
        weights[split - 1] = left.min(u32::from(u16::MAX)) as u16;
        weights[split] = (total - left).min(u32::from(u16::MAX)) as u16;
    }

    fn resize_focused(&mut self, action: &str) {
        let vertical = matches!(action, "pane-taller" | "pane-shorter");
        let axis = self.pane_axis(vertical, self.focus);
        if axis.len() < 2 { self.notice = Some("No shared border on that axis; use the other resize direction or change /layout.".into()); return; }
        let focused = self.pane_rects[self.focus];
        let position = axis.iter().position(|rect| if vertical { rect.y == focused.y } else { rect.x == focused.x }).unwrap_or(0);
        let split = (position + 1).min(axis.len() - 1);
        let coordinate = if vertical { axis[split].y } else { axis[split].x };
        let grow = matches!(action, "pane-wider" | "pane-taller");
        let coordinate = if grow == (position < split) { coordinate.saturating_add(PANE_RESIZE_STEP) } else { coordinate.saturating_sub(PANE_RESIZE_STEP) };
        self.resize_panes(vertical, split, self.focus, coordinate);
        let _ = self.save_state();
    }

    // Resize the visible sidebar, leaving the panes their minimum room. Hidden and single UIs
    // keep their preference; a terminal shrinking only limits what gets drawn, not what is saved.
    fn resize_sidebar(&mut self, width: u16) {
        if self.sidebar_rect.width == 0 { return; }
        let screen = self.pane_rects.iter().map(|rect| rect.right()).max().unwrap_or_default().saturating_sub(self.sidebar_rect.x);
        self.sidebar_width = width.clamp(SIDEBAR_MIN_WIDTH, SIDEBAR_MAX_WIDTH.min(screen.saturating_sub(SIDEBAR_PANES_WIDTH)).max(SIDEBAR_MIN_WIDTH));
    }

    fn draw(&mut self, frame: &mut Frame) {
        // How long the focused draft has been on the way to /descent. The screen is drawn again at
        // least every agent scan, so the name shows up within one of the 12 s mark.
        let toward = commands::toward_descent(&self.draft().text);
        self.descent_since = if toward { self.descent_since.or_else(|| Some(Instant::now())) } else { None };
        let [main, status] = Layout::vertical([Constraint::Fill(1), Constraint::Length(1 + u16::from(self.notice.is_some()))]).areas(frame.area());
        let sidebar = self.sidebar && !self.single && main.width >= SIDEBAR_MIN_SCREEN;
        let [side, panes] = Layout::horizontal([Constraint::Length(if sidebar { self.sidebar_width.min(main.width.saturating_sub(SIDEBAR_PANES_WIDTH)) } else { 0 }), Constraint::Fill(1)]).areas(main);
        self.sidebar_rect = side;
        if sidebar {
            self.draw_sidebar(frame, side);
        }
        // Focus and transcript updates don't move panes. Reuse their rectangles until they do.
        let layout = (self.layout, self.pane_sizes, panes, self.panes.len());
        if self.pane_layout != Some(layout) {
            self.layout.areas(panes, self.panes.len(), self.pane_sizes, &mut self.pane_rects);
            self.pane_layout = Some(layout);
            self.scan_scratchpads();
        }
        self.body_rects.clear();
        self.term_bodies.clear();
        self.close_rects.clear();
        self.editor_area = Default::default();
        self.typing_at = None;
        // A selection goes once its pane loses the focus or shows another session.
        if self.selection.as_ref().is_some_and(|selection| selection.pane != self.focus || self.panes.get(selection.pane).is_none_or(|pane| pane.target != selection.target)) {
            self.selection = None;
        }
        for index in 0..self.pane_rects.len() {
            let rect = self.pane_rects[index];
            self.draw_pane(frame, index, rect);
            let close = format!(" [× {}] ", self.keys.short("close-pane"));
            let width = (close.width() as u16).min(rect.width.saturating_sub(PANE_TITLE_RESERVE));
            let area = Rect { x: rect.right().saturating_sub(width + 1), y: rect.y + u16::from(rect.y > self.pane_rects[0].y), width, height: u16::from(rect.height > 0) };
            frame.render_widget(Clear, area);
            frame.render_widget(Paragraph::new(close).style(Style::new().fg(if index == self.focus { theme::ACCENT } else { theme::DIM })), area);
            self.close_rects.push((index, area));
        }
        let line = self.notice.clone().unwrap_or_else(|| self.key_hint());
        let cwd = render::home_relative(self.focus_cwd());
        let room = usize::from(status.width).saturating_sub(cwd.width() + 2);
        let mut text = format!(" {:<room$} {cwd}", render::fit(&line, room));
        if status.height > 1 { text.push_str(&format!("\n {}", self.key_hint())); }
        frame.render_widget(Paragraph::new(text).style(Style::new().fg(theme::DIM)), status);
        if self.picker.is_some() {
            self.draw_picker(frame, main);
            self.live_rows = usize::MAX;
        }
    }

    fn draw_sidebar(&mut self, frame: &mut Frame, area: Rect) {
        let block = Block::new().borders(Borders::RIGHT).border_style(Style::new().fg(theme::DIM));
        let inner = block.inner(area);
        frame.render_widget(block, area);
        frame.render_widget(Paragraph::new("↔").style(Style::new().fg(theme::ACCENT)), Rect { x: area.right().saturating_sub(1), y: area.y + area.height / 2, width: 1, height: u16::from(area.height > 0) });
        let (mut lines, hits) = self.sidebar_content(usize::from(inner.width).saturating_sub(3));
        // After the keys moved to another row, scroll so it's in view, once: the wheel and the
        // scroll bar move the list freely again after.
        if std::mem::take(&mut self.sidebar_follow) && let Some(at) = self.sidebar_at(&hits) {
            let (line, height) = (hits[at].0, usize::from(inner.height).max(1));
            self.sidebar_scroll = self.sidebar_scroll.clamp((line + 1).saturating_sub(height), line);
        }
        self.sidebar_rows = hits;
        self.sidebar_scroll = self.sidebar_scroll.min(lines.len().saturating_sub(usize::from(inner.height)));
        frame.render_widget(Paragraph::new(lines.split_off(self.sidebar_scroll)), inner);
    }

    // The rows both the keyboard and the mouse choose from, even when the sidebar's hidden.
    fn sidebar_content(&self, room: usize) -> (Vec<Line<'static>>, Vec<(usize, SidebarRow)>) {
        let mut lines = vec![Line::from(Span::styled(" piccosta · drag ↔", Style::new().fg(theme::ACCENT).add_modifier(Modifier::BOLD))), Line::default()];
        let mut hits = Vec::new();
        let shown = self.panes[self.focus].target;
        let heading = Style::new().fg(theme::DIM).add_modifier(Modifier::BOLD);
        // Each terminal goes in the group of the project its directory is in, its machine's home
        // read as this one's: the deepest folder a listed session groups under, else `~`.
        let listed = self.listed();
        let home = crate::config::home();
        let terminals: Vec<(&Path, &crate::costa::terminals::Row)> = self.remote.terminals.values().flatten().map(|row| {
            let cwd = if row.here { PathBuf::from(&row.cwd) } else { self.remote_local(&row.node, Path::new(&row.cwd)) };
            let project = listed.iter().map(|&index| self.project_of(index)).filter(|project| cwd.starts_with(project))
                .max_by_key(|project| project.components().count());
            (project.unwrap_or(&home), row)
        }).collect();
        // A project's folder name, with the machine its new sessions and terminals start on if remote.
        let project_heading = |project: &Path| {
            let name = if project == home { "~".to_string() } else { project.file_name().map_or_else(|| project.display().to_string(), |name| name.to_string_lossy().into_owned()) };
            let node = self.project_machine(project, &listed).map_or(String::new(), |node| format!(" · {node}"));
            Line::from(format!(" {}{node}", render::fit(&name, (room + 2).saturating_sub(node.width())))).style(heading)
        };
        // A group's terminals, under its sessions. One on another machine says which, after its
        // name, which is what gets cut when the row is too long.
        let terminal_rows = |project: &Path, lines: &mut Vec<Line<'_>>, hits: &mut Vec<_>| {
            for (_, row) in terminals.iter().filter(|(group, _)| *group == project) {
                let kind = match row.kind { crate::costa::terminals::Kind::Personal => "tmux", crate::costa::terminals::Kind::Kept => "term" };
                let name = crate::costa::escaped(row.name.as_bytes());
                let node = if row.here { String::new() } else { format!(" · {}", row.node) };
                hits.push((lines.len(), SidebarRow::Terminal((*row).clone())));
                lines.push(Line::from(format!("   {kind} · {}{node}", render::fit(&name, room.saturating_sub(7 + node.width())))).style(Style::new().fg(theme::DIM)));
            }
        };
        // A heading over each project's sessions and terminals, from this machine and the others
        // alike; open sessions carry a mark, earlier ones are dim.
        let mut project: Option<PathBuf> = None;
        for &index in &listed {
            let slot = &self.slots[index];
            let cwd = self.project_of(index);
            if project.as_deref() != Some(cwd) {
                if let Some(previous) = &project {
                    terminal_rows(previous, &mut lines, &mut hits);
                    lines.push(Line::default());
                }
                project = Some(cwd.to_path_buf());
                lines.push(project_heading(cwd));
            }
            let (mark, color) = match &slot.state {
                State::Running => (render::SPINNER[self.frame % render::SPINNER.len()], theme::ACCENT),
                State::Retrying(_) => ("↻", theme::USER),
                State::Compacting(_) => ("◐", theme::ACCENT),
                State::Idle if slot.closed => ("×", theme::DIM),
                State::Idle if slot.working => (render::SPINNER[self.frame % render::SPINNER.len()], theme::ACCENT),
                State::Idle if slot.unread => ("●", theme::OK),
                State::Idle => (" ", theme::DIM),
            };
            let title_style = match (Target::Session(index) == shown, slot.running) {
                (true, _) => Style::new().fg(theme::ACCENT).add_modifier(Modifier::BOLD),
                (false, true) => Style::new(),
                (false, false) => Style::new().fg(theme::DIM),
            };
            hits.push((lines.len(), SidebarRow::Session(index)));
            let (mark, room) = if slot.parent.is_some() { (format!("  ↳ {mark} "), room.saturating_sub(3)) } else { (format!(" {mark} "), room) };
            // Another machine's session says which machine; a long title is cut before it.
            let node = slot.remote.as_ref().map_or(String::new(), |remote| format!(" · {}", remote.node));
            let title = format!("{}{node}", render::fit(&slot.title, room.saturating_sub(node.width())));
            lines.push(Line::from(vec![Span::styled(mark, Style::new().fg(color)), Span::styled(title, title_style)]));
        }
        if let Some(previous) = &project { terminal_rows(previous, &mut lines, &mut hits); }
        // Terminals in no project go under `~`, which needs a heading of its own when no session is there.
        if !listed.iter().any(|&index| self.project_of(index) == home) && terminals.iter().any(|(group, _)| *group == home) {
            if project.is_some() { lines.push(Line::default()); }
            lines.push(project_heading(&home));
            terminal_rows(&home, &mut lines, &mut hits);
        }
        // A node that didn't answer says so in one line at the end; nothing is drawn while all do.
        if let Some(unanswered) = self.remote_unanswered() {
            lines.push(Line::default());
            lines.push(Line::from(format!(" no answer from {}", render::fit(&unanswered, room.saturating_sub(13)))).style(Style::new().fg(theme::DIM)));
        }
        (lines, hits)
    }

    fn draw_pane(&mut self, frame: &mut Frame, index: usize, rect: Rect) {
        let focused = index == self.focus;
        // Only shared edges need borders. Text, selection and editor all use this same interior.
        let first = self.pane_rects[0];
        let borders = if rect.x > first.x { Borders::LEFT } else { Borders::NONE }
            | if rect.y > first.y { Borders::TOP } else { Borders::NONE };
        let block = Block::new().borders(borders).border_style(Style::new().fg(if focused { theme::ACCENT } else { theme::DIM }));
        let inner = block.inner(rect).inner(ratatui::layout::Margin { horizontal: 1, vertical: 0 });
        frame.render_widget(block, rect);
        if borders.contains(Borders::LEFT) { frame.render_widget(Paragraph::new("↔").style(Style::new().fg(theme::DIM)), Rect { x: rect.x, y: rect.y + rect.height / 2, width: 1, height: u16::from(rect.height > 0) }); }
        if borders.contains(Borders::TOP) { frame.render_widget(Paragraph::new("↕").style(Style::new().fg(theme::DIM)), Rect { x: rect.x + rect.width / 2, y: rect.y, width: u16::from(rect.width > 0), height: 1 }); }
        let slot_index = match self.panes[index].target {
            Target::Session(slot) => slot,
            Target::Scratchpad(board) => return self.draw_scratch(frame, index, board, inner),
            Target::Terminal(terminal) => return self.draw_term(frame, index, terminal, inner),
            Target::Files(browser) => return self.draw_files(frame, index, browser, inner),
        };
        let width = inner.width;

        // The editor (focused pane only) and what's queued above it.
        let queued: Vec<String> = self.slots[slot_index].held.iter().chain(&self.slots[slot_index].queued).cloned().collect();
        // While a command name is being typed, the ones it could be, on one line (tab takes the first).
        let draft = &self.slots[slot_index].draft.text;
        let descent = focused && self.descent_since.is_some_and(|since| since.elapsed() >= commands::DESCENT_REVEAL);
        let completions = if draft.starts_with('/') && !draft.contains(char::is_whitespace) { commands::completions(draft, descent) } else { Vec::new() };
        let ([header, body, queue, editor], editor_rows, cursor) = Self::editor_layout(&self.slots[slot_index].draft, inner, focused, queued.len().min(3) + usize::from(!completions.is_empty()));

        let slot = &self.slots[slot_index];
        // The header leads with the plan's usage, then the model, its effort and the context, then
        // what the session is doing; the title takes the room left at the end.
        let title_style = Style::new().fg(if focused { theme::ACCENT } else { theme::DIM }).add_modifier(Modifier::BOLD);
        let mut spans = vec![Span::styled(if focused { "▶ " } else { "  " }, title_style)];
        // The session's plan's windows, a window at the scale's lowUsagePercent or past it coloured.
        let plan = &slot.host_said["planUsage"];
        for window in plan["windows"].as_array().into_iter().flatten() {
            let style = if window["low"] == true { Style::new().fg(theme::USER) } else { Style::new().fg(theme::DIM) };
            spans.push(Span::styled(format!("{} {:.0}% · ", window["label"].as_str().unwrap_or_default(), window["usedPercent"].as_f64().unwrap_or_default()), style));
        }
        let mut facts = format!("{} · {}{} · {}/{} context", slot.model, slot.thinking, if slot.fast { " · fast" } else { "" }, crate::cache::tokens(slot.context_tokens), crate::cache::tokens(slot.context_window));
        if !slot.team.models.is_empty() {
            let names: Vec<&str> = slot.team.models.iter().map(|model| model.rsplit('/').next().unwrap_or(model)).collect();
            facts.push_str(&format!(" · {} with {}", if slot.team.pair { "pair" } else { "trio" }, names.join(" and ")));
        }
        if let Some(remote) = &slot.remote {
            facts.push_str(&format!(" · on {}", remote.node));
        }
        if let Some(attachment) = slot.attachment.as_ref().filter(|attachment| !attachment.state.is_empty()) {
            facts.push_str(&format!(" · {}", attachment.state));
        }
        if slot.cost.total > 0.0 || slot.cost.unknown() {
            facts.push_str(&format!(" · {}", slot.cost.dollars(2)));
        }
        spans.push(Span::styled(facts, Style::new().fg(theme::DIM)));
        match &slot.state {
            State::Running => spans.push(Span::styled(format!("  {} working", render::SPINNER[self.frame % render::SPINNER.len()]), Style::new().fg(theme::ACCENT))),
            State::Idle if slot.working => spans.push(Span::styled(format!("  {} working", render::SPINNER[self.frame % render::SPINNER.len()]), Style::new().fg(theme::ACCENT))),
            State::Retrying(text) => spans.push(Span::styled(format!("  ↻ {text}"), Style::new().fg(theme::USER))),
            State::Compacting(label) => spans.push(Span::styled(format!("  ◐ {label}"), Style::new().fg(theme::ACCENT))),
            State::Idle if slot.running && slot.attachment.as_ref().is_some_and(|attachment| attachment.up) => {
                spans.push(Span::styled("  idle", Style::new().fg(theme::DIM)));
            }
            State::Idle => {}
        }
        let used: usize = spans.iter().map(Span::width).sum();
        spans.push(Span::styled(format!("  {}", render::fit(&slot.title, usize::from(width).saturating_sub(used + 2))), title_style));
        frame.render_widget(Paragraph::new(Line::from(spans)), header);

        let height = usize::from(body.height);
        // Scrolled up, the rows added below the view since the last draw (the answer being written,
        // new messages, the working line) raise the scroll by as much, and the rows gone from there
        // (a call that ended folding into its run's line) lower it, before the transcript is cut to
        // the window, so the view stays on what the user was reading. At the bottom it follows.
        let busy_rows = usize::from(self.slots[slot_index].busy()) * 2;
        let mut below = None;
        if let Some((count, before)) = self.panes[index].anchor
            && self.panes[index].scroll > 0
        {
            let now = self.transcript(slot_index, width, 0, count).1 + busy_rows;
            self.panes[index].scroll = (self.panes[index].scroll + now).saturating_sub(before);
            below = (count == self.slots[slot_index].messages.len()).then_some(now);
        }
        // --single's live part takes as many rows as it has (inline.rs), so all of them are counted.
        let wanted = if self.inline { usize::MAX } else { height + self.panes[index].scroll };
        let (mut rows, _, mut messages) = self.transcript(slot_index, width, wanted, usize::MAX);
        // Scrolled to the top of what the slot has: the page before is asked for, once from each
        // place, and comes in above (attach/view.rs older).
        let slot = &self.slots[slot_index];
        if !self.inline && rows.len() < wanted && slot.older.is_some() && slot.older_asked != slot.older && let Some(first) = slot.resume.first().map(str::to_string) {
            self.slots[slot_index].older_asked = slot.older;
            self.attach_input(slot_index, attach::older_request(&first), None);
        }
        // While it works, a line under the conversation says so, its dots moving and its time
        // counting, so it's plain the model is still at it.
        let slot = &self.slots[slot_index];
        if slot.busy() {
            let what = match &slot.state {
                State::Compacting(label) => label.as_str(),
                State::Retrying(_) => "waiting to retry",
                _ => "working",
            };
            let dots = ".".repeat(1 + self.frame / WORKING_DOT_FRAMES % 3);
            let seconds = slot.working_since.map_or(String::new(), |since| format!(" · {}", render::duration(since.elapsed())));
            messages.push((slot.messages.len() + 1, 2));
            rows.push(Line::default());
            rows.push(Line::from(Span::styled(format!("{} {what}{dots:<3}{seconds}", render::SPINNER[self.frame % render::SPINNER.len()]), Style::new().fg(theme::ACCENT))));
        }
        let scroll = self.panes[index].scroll.min(rows.len().saturating_sub(height));
        self.panes[index].scroll = scroll;
        // Counted from the last reply on, since a reply joining a run moves that one's line to it.
        let history = &self.slots[slot_index].messages;
        let count = history.iter().rposition(|message| matches!(message, AgentMessage::Assistant(_))).unwrap_or(history.len());
        let tail = match below {
            Some(now) => now,
            None if scroll > 0 => self.transcript(slot_index, width, 0, count).1 + busy_rows,
            None => 0,
        };
        self.panes[index].anchor = (scroll > 0).then_some((count, tail));
        let end = rows.len() - scroll;
        self.live_rows = 2 + rows.len() + usize::from(queue.height + editor.height);
        let start = end.saturating_sub(height);
        self.ask_outputs(slot_index, &rows, &messages, start..end, height);
        // Rows sit at the bottom, as a chat does, until they fill the pane.
        let top = body.y + (height - (end - start)) as u16;
        let shown = Rect { y: top, height: (end - start) as u16, ..body };
        frame.render_widget(Paragraph::new(rows[start..end].to_vec()), shown);
        self.body_rects.push(body);
        // A selection here: the rows in view, with their characters' places, counted from the top of
        // each one's message (the transcript holds whole messages). Its end goes where the mouse is
        // (to the row at the edge when the mouse is past it), grown to a word or a row for a double
        // or triple click; copied when due (before the status line, which says so), else shown
        // reversed. A plain click selects nothing.
        if self.selection.as_ref().is_some_and(|selection| selection.pane == index && end > start) {
            let mut view = Vec::new();
            let mut first = 0;
            for &(message, length) in &messages {
                let mut count = 0;
                for number in (0..length).take_while(|number| first + number < end && first + length > start) {
                    if first + number >= start {
                        view.push((first + number, (message, number, count)));
                    }
                    count += clip::solid(&rows[first + number]);
                }
                first += length;
            }
            if let Some((from, to)) = self.select_rows(frame, index, shown, &rows, &view) {
                let text = self.selected_text(slot_index, width, &rows, &messages, from, to);
                self.copied(text);
            }
        }
        if scroll > 0 {
            let note = format!(" ↓ {scroll} more ");
            let at = Rect { x: body.right().saturating_sub(note.width() as u16), y: body.bottom().saturating_sub(1), width: note.width() as u16, height: 1 };
            frame.render_widget(Paragraph::new(note).style(Style::new().fg(theme::USER)), at);
        }

        if focused {
            let mut lines: Vec<Line> = queued.iter().take(3).map(|text| Line::from(Span::styled(format!("↳ {}", render::fit(text.lines().next().unwrap_or(""), usize::from(width.saturating_sub(2)))), Style::new().fg(theme::DIM)))).collect();
            if !completions.is_empty() {
                lines.push(Line::from(Span::styled(render::fit(&completions.join("  "), usize::from(width)), Style::new().fg(theme::ACCENT))));
            }
            frame.render_widget(Paragraph::new(lines), queue);
            self.draw_editor(frame, editor, &editor_rows, cursor);
        }
    }

    // Header first, then the editor, then the queue; both pane targets use the same tiny-screen budget.
    fn editor_layout(draft: &Editor, inner: Rect, focused: bool, queued: usize) -> ([Rect; 4], Vec<String>, (usize, usize)) {
        let (rows, cursor, _) = draft.layout(usize::from(inner.width.saturating_sub(4)).max(1));
        let height = if focused { (rows.len().clamp(1, EDITOR_MAX_ROWS) as u16 + 2).min(inner.height.saturating_sub(1)) } else { 0 };
        let queue = if focused { (queued as u16).min(inner.height.saturating_sub(1 + height)) } else { 0 };
        (Layout::vertical([Constraint::Length(1), Constraint::Fill(1), Constraint::Length(queue), Constraint::Length(height)]).areas(inner), rows, cursor)
    }

    // Only row mappings and the source of copied text differ between document and session panes.
    fn select_rows(&mut self, frame: &mut Frame, pane: usize, shown: Rect, rows: &[Line<'static>], places: &[(usize, clip::Row)]) -> Option<(clip::Point, clip::Point)> {
        let selection = self.selection.as_mut().filter(|selection| selection.pane == pane && !shown.is_empty())?;
        if (std::mem::replace(&mut selection.moved, false) || selection.held)
            && let Some(&(row, at)) = places.get(usize::from(selection.at.y.clamp(shown.y, shown.bottom() - 1) - shown.y))
        { selection.head = clip::word(&clip::cells(&rows[row], at), selection.at.x.saturating_sub(shown.x), selection.clicks); }
        let (anchor, head) = (*selection.anchor.get_or_insert(selection.head), selection.head);
        let (from, to) = if anchor.0 <= head.0 { (anchor.0, head.1) } else { (head.0, anchor.1) };
        let copy = std::mem::take(&mut selection.copy);
        if copy && from == to && selection.clicks == 1 { self.selection = None; return None; }
        clip::highlight(frame.buffer_mut(), shown, |y| places.get(usize::from(y)).and_then(|&(row, at)| clip::span(&rows[row], at, from, to)));
        copy.then_some((from, to))
    }
    fn copied(&mut self, text: String) {
        let via = clip::copy(&text);
        self.notice = Some(format!("Copied {} characters with {via}", text.chars().count()));
    }

    // The same editor and height/cursor rules for a session prompt and a document paragraph.
    fn draw_editor(&mut self, frame: &mut Frame, editor: Rect, editor_rows: &[String], cursor: (usize, usize)) {
        let border = Block::bordered().border_type(BorderType::Rounded).border_style(Style::new().fg(if self.focus_busy() { theme::DIM } else { theme::ACCENT }));
        let text_area = border.inner(editor).inner(ratatui::layout::Margin { horizontal: 1, vertical: 0 });
        frame.render_widget(border, editor);
        let visible = usize::from(text_area.height);
        let first = (cursor.0 + 1).saturating_sub(visible);
        // An empty box says nothing, except the two keys that matter while a turn runs.
        if self.draft().text.is_empty() {
            if self.focus_busy() {
                frame.render_widget(Paragraph::new(format!("{} stops · {} sends now", self.keys.label("stop"), self.keys.label("send-now"))).style(Style::new().fg(theme::DIM)), text_area);
            }
        } else {
            let shown: Vec<Line> = editor_rows.iter().skip(first).take(visible).map(|row| Line::from(row.clone())).collect();
            frame.render_widget(Paragraph::new(shown), text_area);
            // Text selected with shift+arrows, from its first character to its last.
            let draft = self.draft();
            if let Some(range) = draft.selection() {
                let last = draft.text[..range.end].char_indices().last().map_or(range.start, |(at, _)| at);
                let width = usize::from(text_area.width).max(1);
                let (from, to) = (draft.spot(width, range.start), draft.spot(width, last));
                let row = |y: u16| first + usize::from(y);
                clip::highlight(frame.buffer_mut(), text_area, |y| (from.0..=to.0).contains(&row(y)).then(|| (if row(y) == from.0 { from.1 as u16 } else { 0 }, if row(y) == to.0 { to.1 as u16 } else { u16::MAX })));
            }
        }
        self.editor_area = (text_area, first);
        self.typing_at = (self.picker.is_none() && !text_area.is_empty()).then(|| Position::new(text_area.x + cursor.1 as u16, text_area.y + (cursor.0 - first) as u16));
        if let Some(at) = self.typing_at {
            frame.set_cursor_position(at);
        }
    }

    // While a selection's button is held past its pane's conversation's top or bottom: its pane,
    // and whether it's the top.
    fn edge(&self) -> Option<(usize, bool)> {
        let selection = self.selection.as_ref().filter(|selection| selection.held)?;
        let body = self.body_rects.get(selection.pane)?;
        (selection.at.y < body.y || selection.at.y >= body.bottom()).then_some((selection.pane, selection.at.y < body.y))
    }

    // Then the pane scrolls that way, and the selection's end goes with it at the next draw.
    fn edge_scroll(&mut self) {
        if let Some((pane, up)) = self.edge() {
            let scroll = &mut self.panes[pane].scroll;
            *scroll = if up { *scroll + EDGE_ROWS } else { scroll.saturating_sub(EDGE_ROWS) };
        }
    }

    // The text selected from `from` to `to`: each message's rows as drawn (`rows`, made of
    // `messages`), or drawn now for one out of view.
    fn selected_text(&mut self, slot_index: usize, width: u16, rows: &[Line<'static>], messages: &[(usize, usize)], from: clip::Point, to: clip::Point) -> String {
        let starts: Vec<usize> = messages.iter().scan(0, |at, (_, length)| Some(std::mem::replace(at, *at + length))).collect();
        let picked: Vec<(usize, Rows)> = (from.0..=to.0)
            .filter_map(|message| match messages.iter().position(|(index, _)| *index == message) {
                Some(drawn) => Some((message, rows[starts[drawn]..starts[drawn] + messages[drawn].1].to_vec())),
                None => (message < self.slots[slot_index].messages.len()).then(|| (message, self.rows_of(slot_index, message, width, self.flags))),
            })
            .collect();
        let cells = picked.iter().flat_map(|(message, rows)| {
            let mut count = 0;
            rows.iter().enumerate().map(move |(number, row)| {
                let cells = clip::cells(row, (*message, number, count));
                count += clip::solid(row);
                (cells, clip::wrapped(row))
            })
        });
        clip::text(cells, from, to)
    }

    // The byte offset in the focused editor's text drawn at a screen cell, or at the nearest one.
    fn editor_offset(&self, at: Position) -> usize {
        let (area, first) = self.editor_area;
        let place = (first + usize::from(at.y.saturating_sub(area.y).min(area.height.saturating_sub(1))), usize::from(at.x.saturating_sub(area.x)));
        self.draft().offset_at(usize::from(area.width).max(1), place)
    }

    // A session's rows, drawn from the bottom up until `wanted` are there (or the session's start).
    // The last `wanted` rows of a slot's conversation, and how many rows come from the answer being
    // written and the messages from index `since` on.
    // And each message's index and row count, in order, the answer being written counted as the next one.
    fn transcript(&mut self, slot_index: usize, width: u16, wanted: usize, since: usize) -> (Rows, usize, Vec<(usize, usize)>) {
        let mut chunks: Vec<(usize, Rows)> = Vec::new();
        let mut count = 0;
        let mut below = 0;
        if let Some(rows) = self.streaming(slot_index, width) {
            count += rows.len();
            below += rows.len();
            chunks.push((self.slots[slot_index].messages.len(), rows));
        }
        // --single's printed messages are in the scrollback, not here.
        let slot = &self.slots[slot_index];
        let first = if self.inline && self.printed.0 == slot_index { self.printed.1.min(slot.messages.len()) } else { 0 };
        for index in (first..self.slots[slot_index].messages.len()).rev() {
            if count >= wanted && index < since {
                break;
            }
            let rows = self.unprinted(slot_index, index, width, self.flags);
            count += rows.len();
            if index >= since {
                below += rows.len();
            }
            chunks.push((index, rows));
        }
        let messages = chunks.iter().rev().map(|(index, rows)| (*index, rows.len())).collect();
        (chunks.into_iter().rev().flat_map(|(_, rows)| rows).collect(), below, messages)
    }

    // With tools open, a screen more of each call's output whose row saying there's more is in view
    // (rows `shown` of `rows`, made of `messages`), asked of its host once from each place
    // (attach/view.rs output). A message's marked rows are its calls with more, in order: an ACP
    // agent's calls draw none.
    fn ask_outputs(&mut self, slot_index: usize, rows: &[Line<'static>], messages: &[(usize, usize)], shown: std::ops::Range<usize>, height: usize) {
        if !self.flags.tools_open || self.inline { return; }
        let slot = &self.slots[slot_index];
        let mut wanted = Vec::new();
        let mut at = 0;
        for (index, count) in messages {
            let marked = (at..at + count).filter(|row| rows[*row].style.sub_modifier.contains(render::MORE));
            at += count;
            let Some(AgentMessage::Assistant(reply)) = slot.messages.get(*index) else { continue };
            let calls = reply.content.iter().filter_map(|block| match block {
                crate::message::Content::ToolCall { id, external: false, .. } if slot.tools.get(id).is_some_and(|tool| tool.more) => Some(id),
                _ => None,
            });
            wanted.extend(marked.zip(calls).filter(|(row, _)| shown.contains(row)).map(|(_, id)| id.clone()));
        }
        for id in wanted {
            let Some(tool) = self.slots[slot_index].tools.get_mut(&id) else { continue };
            let from = tool.text.len();
            if tool.asked == Some(from) { continue; }
            if self.attach_input(slot_index, serde_json::json!({"do": "output", "id": id, "from": from, "rows": height}), None)
                && let Some(tool) = self.slots[slot_index].tools.get_mut(&id) { tool.asked = Some(from); }
        }
    }

    // One message's rows, `width` wide, kept for the next draw unless a tool of its is still running.
    fn rows_of(&mut self, slot_index: usize, index: usize, width: u16, flags: Flags) -> Rows {
        let frame = self.frame;
        let slot = &mut self.slots[slot_index];
        if let Some((_, _, rows)) = slot.cache.get(&index).filter(|(cached_width, cached_flags, _)| *cached_width == width && *cached_flags == flags) {
            return rows.clone();
        }
        // While tools are folded, a run of calls over several messages draws on its last one, so its
        // ended calls fold into one line. --single prints its calls open instead.
        let run = (!flags.tools_open && !self.inline).then(|| run_of(&slot.messages, index, flags)).flatten();
        // One that draws nothing of a run still names a switched-to model where the switch was.
        let mut rows = model_row(&slot.messages[..index], model_of(&slot.messages[index]));
        rows.extend(match (&run, &slot.messages[index]) {
            (Some(calls), _) if calls.is_empty() => Vec::new(),
            (Some(calls), AgentMessage::Assistant(reply)) => render::assistant(calls, Some((&reply.stop_reason, None)), &slot.tools, flags, frame, width, &mut self.tex),
            _ => message_rows(&slot.messages[index], &slot.tools, flags, frame, width, &mut self.tex),
        });
        // A message with a tool still running keeps redrawing for its spinner. A run's members are
        // kept too: a reply after one clears the one before it (remember), the only one that changes.
        let running = slot.call_owner.iter().any(|(id, owner)| *owner == index && slot.tools.get(id).is_some_and(|tool| tool.running));
        if !running {
            slot.cache.insert(index, (width, flags, rows.clone()));
        }
        rows
    }

    fn draw_picker(&mut self, frame: &mut Frame, area: Rect) {
        let Some(picker) = &self.picker else { return };
        let shown = picker.shown();
        let width = area.width.min(PICKER_MAX_WIDTH);
        // A question is the reason for permission, not a heading that can be clipped by the
        // session's name. Wrap all of it above the choices, which still start on No.
        let mut lines = if picker.answer.is_some() { render::report(&picker.title, width.saturating_sub(2), &mut self.tex) } else { Vec::new() };
        let question_rows = lines.len() as u16;
        // As tall as its items, up to the whole area less a row each side, and moved up as far as it
        // needs so its last row stays on screen.
        let height = (question_rows + shown.len() as u16 + 3).min(area.height.saturating_sub(2)).max(4).min(area.height);
        let rect = if picker.title == "keys" { area } else { Rect { x: area.x + (area.width - width) / 2, y: area.y + (area.height / 5).min(area.height - height), width, height } };
        frame.render_widget(Clear, rect);
        let title = format!("{} · {}", if picker.answer.is_some() { "allow this call?" } else { &picker.title }, self.picker_hint());
        let block = Block::bordered().border_type(BorderType::Rounded).border_style(Style::new().fg(theme::ACCENT)).title(format!(" {title} "));
        let inner = block.inner(rect);
        frame.render_widget(block, rect);
        let selected = picker.selected.min(shown.len().saturating_sub(1));
        let visible = usize::from(inner.height.saturating_sub(question_rows + 1));
        let first = (selected + 1).saturating_sub(visible);
        lines.push(Line::from(vec![Span::styled("› ", Style::new().fg(theme::ACCENT)), Span::raw(if picker.masked { "•".repeat(picker.filter.chars().count()) } else { picker.filter.clone() })]));
        for (index, item) in shown.iter().enumerate().skip(first).take(visible) {
            let style = match (index == selected, picker.confirming) {
                (true, true) => Style::new().fg(theme::REMOVED).add_modifier(Modifier::BOLD),
                (true, false) => Style::new().fg(theme::ACCENT).add_modifier(Modifier::BOLD),
                _ => Style::new(),
            };
            lines.push(Line::from(Span::styled(format!("  {item}"), style)));
        }
        frame.render_widget(Paragraph::new(lines), inner);
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PaneLayout {
    Columns,
    Rows,
    #[default]
    Grid,
}

#[derive(Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PaneSizes { widths: [u16; MAX_PANES], heights: [u16; MAX_PANES] }
impl Default for PaneSizes {
    fn default() -> Self { Self { widths: [PANE_WEIGHT; MAX_PANES], heights: [PANE_WEIGHT; MAX_PANES] } }
}
impl PaneSizes {
    // Reserve each pane's minimum first, then divide the remaining cells by saved weights.
    // On tiny terminals the minimum shrinks rather than overflowing the screen.
    fn split(self, area: Rect, vertical: bool, count: usize) -> Vec<Rect> {
        let extent = if vertical { area.height } else { area.width };
        let minimum = (if vertical { PANE_MIN_HEIGHT } else { PANE_MIN_WIDTH }).min(extent / count as u16);
        let weights = if vertical { self.heights } else { self.widths };
        let total: u32 = weights[..count].iter().map(|weight| u32::from((*weight).max(1))).sum();
        let available = extent - minimum * count as u16;
        let mut used = 0;
        let constraints: Vec<_> = weights[..count].iter().enumerate().map(|(index, weight)| {
            let length = if index + 1 == count { extent - used } else { minimum + (u32::from(available) * u32::from((*weight).max(1)) / total) as u16 };
            used += length;
            Constraint::Length(length)
        }).collect();
        if vertical { Layout::vertical(constraints).split(area).to_vec() } else { Layout::horizontal(constraints).split(area).to_vec() }
    }
}

impl PaneLayout {
    // Rectangles stay in reading order, so the existing pane keys and mouse lookup agree.
    // Two panes share one row; three give the last pane the whole lower row; four make a quad.
    fn areas(self, area: Rect, count: usize, sizes: PaneSizes, rects: &mut Vec<Rect>) {
        rects.clear();
        // Columns need no horizontal separators. Use them when stacking would hide the editor;
        // keep the preference so growing the terminal brings its rows or grid back.
        let rows = match self { Self::Rows => count, Self::Grid => count.div_ceil(2), Self::Columns => 1 };
        let layout = if area.height / (rows as u16) < PANE_MIN_HEIGHT { Self::Columns } else { self };
        match layout {
            Self::Rows => rects.extend(sizes.split(area, true, count)),
            Self::Grid if count > 2 => {
                for (row, area) in sizes.split(area, true, rows).into_iter().enumerate() {
                    rects.extend(sizes.split(area, false, (count - row * 2).min(2)));
                }
            }
            _ => rects.extend(sizes.split(area, false, count)),
        }
    }

    fn next(self) -> Self {
        match self { Self::Columns => Self::Rows, Self::Rows => Self::Grid, Self::Grid => Self::Columns }
    }
}

// A response from a different model than the one before it (in `earlier`) says whose it is (a
// pair's turns, a /model switch): a row naming it, else none.
fn model_row(earlier: &[AgentMessage], model: Option<String>) -> Rows {
    match model {
        Some(model) if earlier.iter().rev().find_map(model_of).is_some_and(|previous| previous != model) => vec![Line::from(Span::styled(format!("  {model}"), Style::new().fg(theme::DIM).add_modifier(Modifier::ITALIC)))],
        _ => Vec::new(),
    }
}

// The run of calls a message is in: the calls ending a reply (after its text, or all of it), the
// replies after it that are only calls (and folded thinking), and the tool results between them.
// Input: a slot's messages and one of them. Output: None outside a run; for a message a later one in
// the run draws for, what of it comes before its calls; for the run's last, all of the run's calls.
fn run_of(messages: &[AgentMessage], index: usize, flags: Flags) -> Option<Vec<Part>> {
    // A reply split into what's shown before its last calls, and those calls.
    let split = |message: &AgentMessage| match message {
        AgentMessage::Assistant(reply) if !matches!(reply.stop_reason, crate::message::StopReason::Error | crate::message::StopReason::Aborted) => {
            let blocks = render::blocks(reply);
            let shown = |block: &Part| match block {
                Part::Call { .. } => false,
                Part::Text(text) => !text.trim().is_empty(),
                Part::Thinking(text) => flags.thinking_open && !text.trim().is_empty(),
            };
            let at = blocks.iter().rposition(shown).map_or(0, |at| at + 1);
            Some((blocks[..at].to_vec(), blocks[at..].iter().filter(|block| matches!(block, Part::Call { .. })).cloned().collect::<Vec<_>>()))
        }
        AgentMessage::ToolResult(_) => Some((Vec::new(), Vec::new())),
        _ => None,
    };
    let (before, own) = split(&messages[index]).filter(|(_, own)| !own.is_empty())?;
    if messages[index + 1..].iter().map_while(split).take_while(|(before, _)| before.is_empty()).any(|(_, later)| !later.is_empty()) {
        return Some(before);
    }
    if !before.is_empty() {
        return None;
    }
    let mut run = own;
    for (before, calls) in messages[..index].iter().rev().map_while(split) {
        run.splice(0..0, calls);
        if !before.is_empty() {
            break;
        }
    }
    Some(run)
}

fn model_of(message: &AgentMessage) -> Option<String> {
    if let AgentMessage::Assistant(assistant) = message { Some(format!("{}/{}", assistant.provider, assistant.model)) } else { None }
}

fn message_rows(message: &AgentMessage, tools: &HashMap<String, ToolView>, flags: Flags, frame: usize, width: u16, tex: &mut tex::Tex) -> Rows {
    match message {
        AgentMessage::User(user) if user.is_notice() => render::news(&user.content.text(), width, tex, flags),
        AgentMessage::User(user) if user.origin.unverified_interface().is_some() => render::user(&format!("[{}, interface {}]\n{}", user.origin.label(), user.origin.unverified_interface().unwrap_or_default(), user.content.text()), width, tex),
        AgentMessage::User(user) => render::user(&user.content.text(), width, tex),
        AgentMessage::Assistant(assistant) => {
            render::assistant(&render::blocks(assistant), Some((&assistant.stop_reason, assistant.error_message.as_deref())), tools, flags, frame, width, tex)
        }
        AgentMessage::Custom(custom) if matches!(custom.custom_type.as_str(), commands::REPORT | commands::EVENT_REPORT | crate::provider::acp_client::NOTE) => render::report(&custom.content.text(), width, tex),
        // A pair's or trio's turn: one line saying whose turn it is, not the note the model reads.
        // Notes from before pairs went back and forth name a `partner` checking a `lead`.
        AgentMessage::Custom(custom) if custom.custom_type == crate::host::PAIR_TYPE => {
            let name = |key: &str| custom.details.as_ref().and_then(|details| details.get(key)?.as_str()).map(|model| model.rsplit('/').next().unwrap_or(model).to_string());
            let pair = name("mode").as_deref() == Some("pair");
            let text = match (name("speaker").or(name("partner")), name("after").or(name("lead"))) {
                (Some(speaker), Some(after)) if pair => format!("⇄ {speaker} answers {after}"),
                (Some(speaker), Some(after)) => format!("⇄ {speaker} checks {after}'s answer"),
                (Some(speaker), None) if pair => format!("⇄ pair: {speaker} answers first"),
                (Some(speaker), None) => format!("⇄ trio: {speaker} answers first"),
                _ => "⇄ the second model checks the answer".into(),
            };
            vec![Line::default(), Line::from(Span::styled(text, Style::new().fg(theme::ACCENT).add_modifier(Modifier::BOLD)))]
        }
        AgentMessage::Custom(custom) if custom.display => render::news(&custom.content.text(), width, tex, flags),
        AgentMessage::CompactionSummary(summary) => render::news(&compaction_summary_text(summary), width, tex, flags),
        AgentMessage::BranchSummary(summary) => render::news(&branch_summary_text(summary), width, tex, flags),
        _ => Vec::new(),
    }
}

fn compaction_summary_text(summary: &crate::message::CompactionSummaryMessage) -> String {
    let header = if summary.tokens_before > 0 {
        format!("Context before compaction: {} tokens", crate::cache::tokens(summary.tokens_before))
    } else {
        "Earlier context compacted into a summary".into()
    };
    let body = summary.summary.trim();
    if body.is_empty() { header } else { format!("{header}\n{body}") }
}

fn branch_summary_text(summary: &crate::message::BranchSummaryMessage) -> String {
    let body = summary.summary.trim();
    if body.is_empty() { "Branch summary".into() } else { format!("Branch summary\n{body}") }
}


// A streaming response's delta, applied to its parts (pi's assistant message events).
fn apply_delta(parts: &mut Vec<Part>, event: &Value) {
    let index = event.get("contentIndex").and_then(Value::as_u64).unwrap_or(0) as usize;
    let mut set = |part: Part| {
        while parts.len() <= index {
            parts.push(Part::Text(String::new()));
        }
        parts[index] = part;
    };
    let text = |key: &str| event.get(key).and_then(Value::as_str).unwrap_or("").to_string();
    match event.get("type").and_then(Value::as_str).unwrap_or("") {
        "text_start" => set(Part::Text(String::new())),
        "thinking_start" => set(Part::Thinking(String::new())),
        // Whether an ACP agent runs it comes with the whole call, at its end.
        "toolcall_start" => set(Part::Call { id: text("id"), name: text("toolName"), arguments: Default::default(), external: false }),
        "toolcall_end" => {
            let call = event.get("toolCall");
            let field = |key: &str| call.and_then(|call| call.get(key)).and_then(Value::as_str).unwrap_or("").to_string();
            let arguments = call.and_then(|call| call.get("arguments")).and_then(Value::as_object).cloned().unwrap_or_default();
            let external = call.and_then(|call| call.get("external")).and_then(Value::as_bool).unwrap_or(false);
            set(Part::Call { id: field("id"), name: field("name"), arguments, external });
        }
        "text_delta" | "thinking_delta" => {
            if let Some(Part::Text(body) | Part::Thinking(body)) = parts.get_mut(index) {
                body.push_str(&text("delta"));
            }
        }
        _ => {}
    }
}

// Each character of an editor's text by byte offset, and the row and column it's drawn at.
type Places = Vec<(usize, (usize, usize))>;

// The prompt being written. `cursor` is a byte offset into `text`.
#[derive(Default)]
struct Editor {
    text: String,
    cursor: usize,
    // Earlier states, newest last, for ctrl+_ (Claude Code's undo).
    undo: Vec<(String, usize)>,
    // Where a shift+arrow selection began; the selection runs from here to the cursor.
    anchor: Option<usize>,
}

impl Editor {
    // An editor holding `text`, the cursor at its end.
    fn with(text: String) -> Editor {
        Editor { cursor: text.len(), text, undo: Vec::new(), anchor: None }
    }

    // What's typed or pasted replaces the selection, if there is one.
    fn insert(&mut self, text: &str) {
        self.save();
        self.remove_selection();
        self.text.insert_str(self.cursor, text);
        self.cursor += text.len();
    }

    // The selected text's byte range, when something is selected.
    fn selection(&self) -> Option<std::ops::Range<usize>> {
        let anchor = self.anchor?;
        (anchor != self.cursor).then(|| anchor.min(self.cursor)..anchor.max(self.cursor))
    }

    // Take the selected text out, the cursor where it began.
    fn remove_selection(&mut self) {
        if let Some(range) = self.selection() {
            self.cursor = range.start;
            self.text.drain(range);
        }
        self.anchor = None;
    }

    // The row and column `at` (a byte offset) is drawn at, wrapped at `width`.
    fn spot(&self, width: usize, at: usize) -> (usize, usize) {
        self.layout(width).2.iter().find(|(offset, _)| *offset >= at).map_or((0, 0), |place| place.1)
    }

    // The byte offset of the last character drawn at or before a row and column, wrapped at `width`.
    fn offset_at(&self, width: usize, place: (usize, usize)) -> usize {
        self.layout(width).2.iter().rev().find(|(_, spot)| *spot <= place).map_or(0, |found| found.0)
    }

    // Keep the state before an edit, for undo.
    fn save(&mut self) {
        if self.undo.len() == UNDO_STEPS {
            self.undo.remove(0);
        }
        self.undo.push((self.text.clone(), self.cursor));
    }

    // Cut a range out of the text, the cursor at its start.
    fn cut(&mut self, range: std::ops::Range<usize>) {
        self.save();
        self.anchor = None;
        self.cursor = range.start;
        self.text.drain(range);
    }

    // The start of the word before the cursor, and the end of the one after it. A word is a run of
    // letters and digits, so `/` and `.` part words, as Claude Code's alt+b and alt+f treat them.
    fn word_back(&self) -> usize {
        let before = self.text[..self.cursor].trim_end_matches(|character: char| !character.is_alphanumeric());
        before.char_indices().rev().take_while(|(_, character)| character.is_alphanumeric()).last().map_or(before.len(), |(index, _)| index)
    }

    fn word_forward(&self) -> usize {
        let after = &self.text[self.cursor..];
        let start = after.len() - after.trim_start_matches(|character: char| !character.is_alphanumeric()).len();
        self.cursor + after[start..].find(|character: char| !character.is_alphanumeric()).map_or(after.len(), |index| start + index)
    }

    fn take(&mut self) -> String {
        self.cursor = 0;
        self.undo.clear();
        self.anchor = None;
        std::mem::take(&mut self.text)
    }

    fn previous(&self) -> Option<usize> {
        self.text[..self.cursor].char_indices().last().map(|(index, _)| index)
    }

    fn next(&self) -> Option<usize> {
        self.text[self.cursor..].chars().next().map(|character| self.cursor + character.len_utf8())
    }

    fn line_start(&self) -> usize {
        self.text[..self.cursor].rfind('\n').map_or(0, |index| index + 1)
    }

    fn line_end(&self) -> usize {
        self.text[self.cursor..].find('\n').map_or(self.text.len(), |index| self.cursor + index)
    }

    // Move to the same column of the line above or below.
    fn vertical(&mut self, up: bool) {
        let start = self.line_start();
        let column = self.text[start..self.cursor].chars().count();
        let target = if up {
            if start == 0 {
                return;
            }
            self.text[..start - 1].rfind('\n').map_or(0, |index| index + 1)
        } else {
            let end = self.line_end();
            if end == self.text.len() {
                return;
            }
            end + 1
        };
        let line = &self.text[target..];
        let line = &line[..line.find('\n').unwrap_or(line.len())];
        self.cursor = target + line.char_indices().nth(column).map_or(line.len(), |(index, _)| index);
    }

    // The readline keys Claude Code and pi share. Alt+letter is a key, never a typed letter. A
    // movement with shift held selects from where it started; one without lets the selection go.
    fn key(&mut self, action: &str, key: KeyEvent) {
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);
        let moves = matches!(action, "cursor-left" | "cursor-right" | "cursor-up" | "cursor-down" | "word-back" | "word-forward" | "line-start" | "line-end");
        if moves {
            self.anchor = if shift { Some(self.anchor.unwrap_or(self.cursor)) } else { None };
        }
        match action {
            "backspace" | "delete-character" if self.selection().is_some() => {
                self.save();
                self.remove_selection();
            }
            "line-start" => self.cursor = self.line_start(),
            "line-end" => self.cursor = self.line_end(),
            "cut-line-start" => self.cut(self.line_start()..self.cursor),
            "cut-line-end" => self.cut(self.cursor..self.line_end()),
            // Ctrl+w goes back to whitespace (a whole path); alt+backspace to the word's start.
            "cut-whitespace-word" => {
                let start = self.text[..self.cursor].trim_end().rfind([' ', '\n']).map_or(0, |index| index + 1);
                self.cut(start..self.cursor);
            }
            // Terminals that don't report ctrl+backspace as such send it as ctrl+h.
            "cut-word-back" => self.cut(self.word_back()..self.cursor),
            "cut-word-forward" => self.cut(self.cursor..self.word_forward()),
            "word-back" => self.cursor = self.word_back(),
            "word-forward" => self.cursor = self.word_forward(),
            "undo" => {
                if let Some((text, cursor)) = self.undo.pop() {
                    (self.text, self.cursor, self.anchor) = (text, cursor, None);
                }
            }
            "" if !key.modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) => {
                if let KeyCode::Char(character) = key.code { self.insert(&character.to_string()); }
            }
            "backspace" => {
                if let Some(previous) = self.previous() {
                    self.cut(previous..self.cursor);
                }
            }
            // Delete, and ctrl+d with text in the editor: the character after the cursor.
            "delete-character" => {
                if let Some(next) = self.next() {
                    self.cut(self.cursor..next);
                }
            }
            "cursor-left" => self.cursor = self.previous().unwrap_or(0),
            "cursor-right" => self.cursor = self.next().unwrap_or(self.cursor),
            "cursor-up" => self.vertical(true),
            "cursor-down" => self.vertical(false),
            _ => {}
        }
    }

    // The text cut into rows of `width` columns, the cursor's row and column, and each character's
    // (and the end's) by byte offset.
    fn layout(&self, width: usize) -> (Vec<String>, (usize, usize), Places) {
        let mut rows = vec![String::new()];
        let mut used = 0;
        let mut cursor = (0, 0);
        let mut places = Vec::new();
        for (index, character) in self.text.char_indices() {
            places.push((index, (rows.len() - 1, used)));
            if index == self.cursor {
                cursor = (rows.len() - 1, used);
            }
            if character == '\n' {
                rows.push(String::new());
                used = 0;
                continue;
            }
            let character_width = unicode_width::UnicodeWidthChar::width(character).unwrap_or(0);
            if used + character_width > width {
                rows.push(String::new());
                used = 0;
            }
            rows.last_mut().into_iter().for_each(|row| row.push(character));
            used += character_width;
        }
        if self.cursor >= self.text.len() {
            if used >= width {
                rows.push(String::new());
                used = 0;
            }
            cursor = (rows.len() - 1, used);
        }
        places.push((self.text.len(), (rows.len() - 1, used)));
        (rows, cursor, places)
    }
}
