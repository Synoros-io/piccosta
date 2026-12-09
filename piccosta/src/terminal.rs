// A terminal piccosta owns: a program on a pseudo-terminal, its screen kept by vt100, and the
// bytes keys, pastes and the mouse become. The TUI's terminal pane (tui/term.rs) and the desktop
// app's terminal view both run on this; each only draws the screen. The program never sees
// piccosta's own terminal or window, so nothing it prints can take them over. Local it's the
// user's shell; on a node it's the fabric's command (`costa session attach` for personal tmux,
// `costa term` for kept terminals, or the `terminal.command` setting). Dropping a terminal drops
// only this client of a terminal kept elsewhere. Looking back through what scrolled off is the
// same in every kind (history.rs).
// Ported from costa-fabric's tui (pty.rs, terminals.rs, keys.rs, live.rs), same author and license.

mod asked;
mod history;
mod keys;
mod pty;

use crate::costa::{
    self,
    terminals::{self, Kind},
};
use asked::{Asked, MAX_CLIP, OscGuard};
pub use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use history::{ALL_LINES, Back};
pub use keys::{Button, Pointer, key_bytes, mouse_bytes};
// The screen model, for a frontend that draws its cells.
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
pub use vt100;

// The terminal type the program is told it draws on. vt100 emulates an xterm subset, and
// xterm-256color's terminfo is on every host, unlike the outer terminal's own TERM.
const INNER_TERM: &str = "xterm-256color";
// Output chunks waiting for the UI, and keystrokes waiting for the pty. A full output queue makes
// the reader wait, which is the backpressure a terminal gives a program printing faster than it
// draws; a full input queue drops the key, since typing can't outrun a pty that takes 4 KiB at once.
pub const QUEUE: usize = 64;
// Rows kept above the screen for the wheel. A row is a few hundred bytes; four panes of two thousand
// stay within a few megabytes.
const SCROLLBACK: usize = 2000;
// A node's terminal that ended badly (the link dropped: ssh exits 255) is opened again after this
// long, doubling to the ceiling, so a node that is away costs one attempt a minute. An attachment
// (tui/attach.rs) waits the same way.
pub const RETRY_FIRST: Duration = Duration::from_secs(1);
pub const RETRY_CEILING: Duration = Duration::from_secs(60);
// A terminal that stayed up this long was connected, so its next loss starts the waits over; one
// that printed an error and ended sooner keeps doubling.
pub const STEADY: Duration = Duration::from_secs(10);
// Rows the wheel moves per notch, in piccosta's scrollback or as arrow keys: what xterm and
// most terminals scroll per notch. A program that asked for the mouse gets one report a notch.
pub const WHEEL_ROWS: usize = 3;
// The screen a terminal starts with, before its view knows its size: the VT100's own.
const FIRST_SIZE: (u16, u16) = (24, 80);
// The tmux client of a personal session must use the server the inventory listed (the account's
// default one), not one inherited from a tmux that happens to host piccosta (costa/terminals.rs).
const PERSONAL_UNSET: &[&str] = &["TMUX", "TMUX_PANE"];

// What comes back to a terminal's view, tagged with the spawn it is about.
pub type Output = (u64, Report);
pub enum Report {
    // The program printed this.
    Bytes(Vec<u8>),
    // It ended, with its exit code (None: by a signal).
    Ended(Option<i32>),
    // History read number n's answer (history.rs); only the newest read's counts.
    History(u64, Result<history::Read, costa::terminals::Unread>),
}

pub fn channel() -> (mpsc::Sender<Output>, mpsc::Receiver<Output>) {
    mpsc::channel(QUEUE)
}

// How the program asked its cursor to be drawn (DECSCUSR, `CSI Ps SP q`: 0-2 block, 3-4
// underline, 5-6 bar; odd ones blink, which isn't drawn).
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum CursorShape {
    #[default]
    Block,
    Underline,
    Bar,
}

// What a report asks of the person's view, beyond drawing the screen again.
pub enum Taken {
    // A copy (OSC 52) from a program on this machine, made while the person was in its
    // terminal: onto the clipboard, as any program here could put it.
    Copy(String),
    // One from a program on another machine: held until the person says yes or no (offer_line,
    // answer_offer). A far program could otherwise fill this machine's clipboard with what the
    // person's next paste carries somewhere else.
    Offered,
    // A history read failed: history_line says why, history_choice what may be tried.
    Unread,
}

pub struct Terminal {
    // Empty for this machine's shell; else the fabric node and the terminal's name there.
    pub node: String,
    pub name: String,
    pub kind: Option<Kind>,
    // Whether the program runs on another machine, whose copies wait for the person's yes.
    far: bool,
    // Such a copy, waiting; a newer one takes its place.
    offer: Option<String>,
    parser: vt100::Parser<Asked>,
    osc: OscGuard,
    pty: Option<pty::Pty>,
    // The spawn whose output this terminal listens to; output tagged otherwise is dropped.
    id: u64,
    // Why it isn't running, when it isn't, and when to try again (with the wait after that).
    ended: Option<String>,
    retry: Option<(Instant, Duration)>,
    started: Instant,
    // Looking back through a kept terminal: its history being read, shown, or why not
    // (history.rs). None is the live screen, or a shell here scrolled into its own rows.
    back: Option<Back>,
    // How many rows are above what's shown, how many reads were started (only the newest one's
    // answer counts), and how many lines the next read asks for.
    back_total: usize,
    reads: u64,
    lines: u32,
    // costa said a full-screen program has this kept terminal: the wheel is the program's until
    // the next key, which may end it.
    full_screen: bool,
    // The program printed while the person was looking back.
    new_below: bool,
    // What a read needs: the agent directory (for the costa setting), where its answer goes,
    // and the runtime it runs on; known once the program has started.
    agent_dir: PathBuf,
    output: Option<mpsc::Sender<Output>>,
    runtime: Option<tokio::runtime::Handle>,
}

impl Terminal {
    // Not started yet: `start` runs its program. `here`: the node is this machine (an inventory
    // row of this machine's own terminals carries its real node name); an empty node always is.
    pub fn new(node: String, name: String, kind: Option<Kind>, here: bool) -> Self {
        Self {
            far: !here && !node.is_empty(),
            node,
            name,
            kind,
            offer: None,
            osc: OscGuard::default(),
            parser: vt100::Parser::new_with_callbacks(
                FIRST_SIZE.0,
                FIRST_SIZE.1,
                SCROLLBACK,
                Asked::default(),
            ),
            pty: None,
            id: 0,
            ended: None,
            retry: None,
            started: Instant::now(),
            back: None,
            back_total: 0,
            reads: 0,
            lines: ALL_LINES,
            full_screen: false,
            new_below: false,
            agent_dir: PathBuf::new(),
            output: None,
            runtime: None,
        }
    }

    pub fn label(&self) -> String {
        if self.node.is_empty() {
            "this machine".into()
        } else {
            format!("{}/{}", self.node, costa::escaped(self.name.as_bytes()))
        }
    }

    // What runs it: costa's attach for an inventory row (names stay argv words, even if the
    // terminal command is set to a shell template), the user's shell here, else the configured
    // terminal command on the node.
    fn argv(&self, agent_dir: &Path) -> Result<Vec<String>, String> {
        Ok(match self.kind {
            Some(kind) => terminals::attach(agent_dir, kind, &self.node, &self.name)
                .ok_or("invalid node or terminal name")?,
            None if self.node.is_empty() => vec![
                std::env::var("SHELL")
                    .ok()
                    .filter(|shell| !shell.is_empty())
                    .unwrap_or_else(|| "/bin/sh".into()),
            ],
            None => costa::legacy::terminal(agent_dir, &self.node, &self.name)
                .ok_or("invalid node or terminal name")?,
        })
    }

    // Start the program on a fresh pty the size its screen has now, as spawn `id`, its output
    // going to `output`. `cwd` is where a shell here starts (None: piccosta's own directory).
    // Must run inside a tokio runtime.
    pub fn start(
        &mut self,
        agent_dir: &Path,
        cwd: Option<&Path>,
        id: u64,
        output: mpsc::Sender<Output>,
    ) {
        (self.id, self.ended, self.pty, self.started) = (id, None, None, Instant::now());
        // A new spawn shows the live screen; a read for the last one is dropped with its view.
        self.live();
        self.full_screen = false;
        (self.agent_dir, self.output) = (agent_dir.to_owned(), Some(output.clone()));
        self.runtime = Some(tokio::runtime::Handle::current());
        let argv = match self.argv(agent_dir) {
            Ok(argv) => argv,
            Err(why) => {
                self.ended = Some(why);
                return;
            }
        };
        let unset = if self.kind == Some(Kind::Personal) {
            PERSONAL_UNSET
        } else {
            &[]
        };
        match pty::Pty::spawn(&argv, cwd, unset, self.parser.screen().size(), id, output) {
            Ok(pty) => self.pty = Some(pty),
            Err(error) => self.ended = Some(format!("{}: {error}", argv[0])),
        }
    }

    pub fn id(&self) -> u64 {
        self.id
    }
    pub fn far(&self) -> bool {
        self.far
    }
    pub fn running(&self) -> bool {
        self.pty.is_some()
    }
    // Why it isn't running ("exit 1", "ended by a signal"), and when it is tried again.
    pub fn ended(&self) -> Option<&str> {
        self.ended.as_deref()
    }
    pub fn retry_at(&self) -> Option<Instant> {
        self.retry.map(|(at, _)| at)
    }
    // A node's terminal whose wait after losing its link is over.
    pub fn due(&self) -> bool {
        self.pty.is_none() && self.retry.is_some_and(|(at, _)| Instant::now() >= at)
    }

    // A report of this terminal's current spawn: bytes for the screen, its end, or a history
    // read's answer. `typing`: the person is in this terminal now; a copy asked for while they
    // aren't is dropped, since copying is their action in the terminal they're working in.
    // Output: the copy the program asked for (OSC 52), for the view to put on the clipboard now
    // or to offer; or a failed read, for the view to offer what may be tried.
    pub fn take(&mut self, report: Report, typing: bool) -> Option<Taken> {
        let bytes = match report {
            Report::Bytes(bytes) => bytes,
            Report::History(number, answer) => {
                return self.history_answer(number, answer).then_some(Taken::Unread);
            }
            Report::Ended(code) => return self.ended_with(code),
        };
        // Output while the person looks back: their place is kept, and they're told.
        let looking = self.back_rows().is_some();
        self.parser.process(&self.osc.pass(&bytes));
        if looking {
            self.new_below = true;
            self.recount();
        }
        let copy = self.parser.callbacks_mut().copy.take().filter(|_| typing)?;
        let bytes =
            base64::Engine::decode(&base64::engine::general_purpose::STANDARD, copy).ok()?;
        let text = String::from_utf8(bytes).ok()?;
        if !self.far {
            return Some(Taken::Copy(text));
        }
        self.offer = Some(text);
        Some(Taken::Offered)
    }

    // The program ended with `code` (None: a signal).
    fn ended_with(&mut self, code: Option<i32>) -> Option<Taken> {
        self.pty = None;
        // A node's terminal that ended badly lost its link: the terminal is still there, so
        // it's opened again. A clean end, or a local shell's, is the program's own exit.
        let lost = !self.node.is_empty() && code != Some(0);
        let wait = self
            .retry
            .filter(|_| self.started.elapsed() < STEADY)
            .map_or(RETRY_FIRST, |(_, wait)| wait);
        self.retry = lost.then(|| (Instant::now() + wait, (wait * 2).min(RETRY_CEILING)));
        self.ended =
            Some(code.map_or_else(|| "ended by a signal".into(), |code| format!("exit {code}")));
        None
    }

    // The question about a held copy from a program on another machine, in words ("foundry
    // wants to copy 212 characters: “…”"); None when nothing waits.
    pub fn offer_line(&self) -> Option<String> {
        Some(asked::offer_line(&self.node, self.offer.as_deref()?))
    }

    // The person's answer to it. Output: the text to put on the clipboard when they said copy.
    pub fn answer_offer(&mut self, copy: bool) -> Option<String> {
        self.offer.take().filter(|_| copy)
    }

    // The program ends (a node's terminal only loses this client), and isn't tried again.
    pub fn stop(&mut self) {
        (self.pty, self.retry) = (None, None);
    }

    pub fn send(&self, bytes: Vec<u8>) {
        if let Some(pty) = &self.pty {
            pty.send(bytes);
        }
    }

    // A key for the program. Typing shows the live screen again, as a terminal does; while
    // looking back, Escape and Shift+PageUp/PageDown are the view's (history.rs key_back).
    pub fn key(&mut self, key: KeyEvent) {
        if self.key_back(key) {
            return;
        }
        self.full_screen = false;
        self.send(key_bytes(key, self.parser.screen()));
    }

    // A paste is bracketed when the program asked for that (shells and vim do), so it's taken as
    // text and not as typed commands. Newlines go as Enter, as terminals send them.
    pub fn paste(&mut self, text: &str) -> Result<(), String> {
        if text.len() > MAX_CLIP {
            return Err("Paste too large for a terminal (1 MiB).".into());
        }
        let text = text.replace("\r\n", "\r").replace('\n', "\r");
        self.live();
        self.full_screen = false;
        self.send(
            if self.parser.screen().bracketed_paste() {
                format!("\x1b[200~{text}\x1b[201~")
            } else {
                text
            }
            .into_bytes(),
        );
        Ok(())
    }

    // One notch of the wheel at a cell. While the person looks back it moves the view; else it's
    // the program's when it asked for the mouse, and otherwise it looks back in whatever way this
    // kind of terminal can (history.rs wheel_live).
    pub fn wheel(&mut self, up: bool, at: (u16, u16), modifiers: KeyModifiers) {
        if self.wheel_back(up) {
            return;
        }
        match mouse_bytes(self.parser.screen(), Pointer::Wheel { up }, at, modifiers) {
            Some(report) => self.send(report),
            None => self.wheel_live(up),
        }
    }

    // A click or drag the program asked to be told of. Output: false when it didn't ask, or the
    // person is looking back, whose screen isn't the program's (the UI selects text instead).
    pub fn mouse(&self, pointer: Pointer, at: (u16, u16), modifiers: KeyModifiers) -> bool {
        self.back_rows().is_none()
            && mouse_bytes(self.parser.screen(), pointer, at, modifiers)
                .map(|report| self.send(report))
                .is_some()
    }

    // The screen and the pty follow the view's size; the kernel tells the program (SIGWINCH).
    pub fn resize(&mut self, rows: u16, cols: u16) {
        if rows == 0 || cols == 0 || self.parser.screen().size() == (rows, cols) {
            return;
        }
        self.parser.screen_mut().set_size(rows, cols);
        if let Some(pty) = &self.pty {
            pty.resize(rows, cols);
        }
        // A history drawn at the old width is no longer what the person saw: the view closes.
        if matches!(self.back, Some(Back::Shown(_))) {
            self.live();
        }
    }

    // The screen to draw: a history being looked at, else the live one.
    pub fn screen(&self) -> &vt100::Screen {
        self.shown()
    }
    pub fn cursor_shape(&self) -> CursorShape {
        self.parser.callbacks().cursor
    }
    pub fn title(&self) -> &str {
        &self.parser.callbacks().title
    }
}

// A name for a new kept terminal: short, its own, and valid for `costa term`.
pub fn fresh_name() -> String {
    format!("p-{}", &uuid::Uuid::new_v4().simple().to_string()[..6])
}
