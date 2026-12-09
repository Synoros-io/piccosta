// A terminal in a pane: the shared terminal core (terminal.rs: a program on a pty piccosta owns,
// its screen kept by vt100) copied into the frame cell by cell. The program never sees
// piccosta's own terminal, so nothing it prints can take the screen over. Closing a pane drops
// only this client of a terminal kept elsewhere.

use super::{App, Editor, Pane, Picker, Target, theme};
use crate::costa::terminals::{Kind, Row};
use crate::terminal::{self, KeyModifiers, Taken};
use crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Position, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use std::time::Instant;

pub(super) use crate::terminal::{Output, QUEUE, RETRY_CEILING, RETRY_FIRST, STEADY, channel};

// The answers to a copy a program on another machine asked for.
const IGNORE: &str = "Ignore";
const COPY: &str = "Copy to this machine's clipboard";
// The other answer to a history read that failed, beside what may be tried.
const BACK: &str = "Back to the terminal";

// A pane's terminal: the shared core, whether its pane is gone (its place is used again), and an
// editor that is never shown but lets code that asks the focused pane for its editor work unchanged.
pub(super) struct Terminal {
    core: terminal::Terminal,
    closed: bool,
    pub draft: Editor,
}
impl std::ops::Deref for Terminal {
    type Target = terminal::Terminal;
    fn deref(&self) -> &Self::Target { &self.core }
}
impl std::ops::DerefMut for Terminal {
    fn deref_mut(&mut self) -> &mut Self::Target { &mut self.core }
}

impl App {
    pub(super) fn term_focused(&self) -> Option<usize> { match self.panes[self.focus].target { Target::Terminal(index) => Some(index), _ => None } }
    // No editor in this pane: a scratchpad being read, a terminal, or a files pane.
    pub(super) fn reading(&self) -> bool { self.scratch_reading() || self.term_focused().is_some() || self.files_browsing().is_some() }

    // /term [node [name]]: without a node, the machine the focused session's project starts its
    // terminals on (remote.rs project_machine), in that project's folder; from another pane, the
    // node it shows.
    pub(super) fn term(&mut self, argument: &str) {
        if self.single { self.notice = Some("Terminals need the full TUI; start without --single or --inline.".into()); return; }
        let mut words = argument.split_whitespace();
        let (typed, project) = (words.next(), self.project_place());
        let (node, name) = (
            typed.or(project.as_ref().map_or(self.pane_place().0, |(machine, _)| machine.as_deref())).unwrap_or_default(),
            words.next(),
        );
        let node = if node == "here" { "" } else { node }.to_owned();
        // Checked here as well as by the command that takes them: neither may read as an option or a path.
        let plain = |word: &str, more: &str| {
            !word.starts_with('-')
                && word.chars().all(|character| {
                    character.is_ascii_alphanumeric()
                        || "-_".contains(character)
                        || more.contains(character)
                })
        };
        if words.next().is_some() || !plain(&node, "@.") || !name.is_none_or(|name| plain(name, ""))
        {
            self.notice = Some("/term [node [name]]: letters, digits, dash and underscore (a node may be account@node)".into());
            return;
        }
        // A name the node lists as one of the person's own tmux sessions opens that session, as
        // its row in the sidebar does: /term archbox t2 is the t2 that's there, with what runs
        // in it, not a new empty terminal of the same name.
        // Until that node's list of terminals is back (the first round's, or the next one's when
        // the node didn't answer), that can't be told yet: it waits for the list (remote_reply),
        // rather than making a new terminal of the same name. A newer /term replaces the wait.
        self.remote.waiting_term = None;
        let known = self.remote.nodes.iter().any(|known| known.name == node);
        let unlisted = !self.remote.terminals_listed || (known && !self.remote.terminals.contains_key(&node));
        if let Some(name) = name.filter(|_| !node.is_empty() && unlisted) {
            self.remote.waiting_term = Some(format!("{node} {name}"));
            self.notice = Some(format!("Waiting for {node}'s list of terminals, which takes a moment after a start; {name} opens when it's here."));
            return;
        }
        let listed = |row: &Row| row.kind == Kind::Personal && Some(row.name.as_str()) == name;
        // This machine's rows are listed under no name, each carrying its real one, which may be typed.
        let rows = if self.remote.terminals.get("").into_iter().flatten().any(|row| row.node == node) { "" } else { node.as_str() };
        if let Some(row) = self.remote.terminals.get(rows).into_iter().flatten().find(|row| listed(row)).cloned() {
            return self.choose_terminal(row);
        }
        // An unnamed terminal on a node gets a short name of its own, kept so it can be found again.
        let name = name.map_or_else(|| if node.is_empty() { String::new() } else { terminal::fresh_name() }, str::to_string);
        let here = node.is_empty();
        self.show_terminal(node, name, None, here);
        // costa's term takes no folder, and a shell here starts in piccosta's, so the project's
        // folder is the shell's first line; ~ stays outside the quotes, the home of its machine.
        if let Some((_, folder)) = project.filter(|_| typed.is_none()) && let Some(index) = self.term_focused() {
            let (home, rest) = folder.strip_prefix('~').map_or(("", folder.as_str()), |rest| ("~/", rest.trim_start_matches('/')));
            if !rest.contains('\'') { self.terminals[index].send(format!("cd {home}'{rest}'\r").into_bytes()); }
        }
    }

    pub(super) fn choose_terminal(&mut self, row: Row) {
        self.show_terminal(row.node, row.name, Some(row.kind), row.here);
    }

    // The sidebar keys' step onto a terminal row: shown without the keyboard, so the next press moves
    // on down the list, and enter gives it the keys (term_resume). In the pane already showing it;
    // else in place of the sidebar terminal the focused pane shows, whose view only loses this
    // client (term_close: a tmux session or a kept terminal, never a local shell); else beside, as
    // a click opens it.
    pub(super) fn step_terminal(&mut self, row: Row) {
        let shown = self.panes.iter().any(|pane| matches!(pane.target, Target::Terminal(index) if {
            let terminal = &self.terminals[index];
            terminal.kind == Some(row.kind) && terminal.node == row.node && terminal.name == row.name
        }));
        match self.term_focused().filter(|&index| !shown && self.terminals[index].kind.is_some()) {
            Some(old) => {
                self.term_close(old);
                let index = self.term_open(row.node, row.name, Some(row.kind), row.here);
                self.panes[self.focus] = Pane { target: Target::Terminal(index), scroll: 0, anchor: None };
            }
            None => self.show_terminal(row.node, row.name, Some(row.kind), row.here),
        }
        self.term_typing = false;
    }

    fn show_terminal(&mut self, node: String, name: String, kind: Option<Kind>, here: bool) {
        if kind.is_some() && let Some(pane) = self.panes.iter().position(|pane| match pane.target {
            Target::Terminal(index) => {
                let terminal = &self.terminals[index];
                terminal.kind == kind && terminal.node == node && terminal.name == name
            }
            _ => false,
        }) {
            self.focus = pane;
            if let Some(index) = self.term_focused() { self.term_resume(index); }
            return;
        }
        if self.panes.len() >= super::MAX_PANES {
            self.notice = Some("All four panes are occupied; close a pane before opening a terminal.".into());
            return;
        }
        let index = self.term_open(node, name, kind, here);
        self.panes.push(Pane { target: Target::Terminal(index), scroll: 0, anchor: None });
        (self.focus, self.term_typing) = (self.panes.len() - 1, true);
    }

    // A terminal on `node` named `name` (`here`: on this machine), started; a closed one's place
    // is used again.
    pub(super) fn term_open(&mut self, node: String, name: String, kind: Option<Kind>, here: bool) -> usize {
        let terminal = Terminal { core: terminal::Terminal::new(node, name, kind, here), closed: false, draft: Editor::default() };
        let index = self.terminals.iter().position(|terminal| terminal.closed).unwrap_or(self.terminals.len());
        if index == self.terminals.len() { self.terminals.push(terminal); } else { self.terminals[index] = terminal; }
        self.term_start(index);
        index
    }

    // Start the terminal's program on a fresh pty the size its screen has now.
    fn term_start(&mut self, index: usize) {
        self.term_ids += 1;
        self.terminals[index].start(&self.host.agent_dir, None, self.term_ids, self.term_sender.clone());
    }

    // A reader's report. Output for a terminal since restarted or closed is dropped.
    pub(super) fn term_output(&mut self, (id, report): Output) {
        let Some(index) = self.terminals.iter().position(|terminal| terminal.id() == id && !terminal.closed) else { return };
        // A copy is the user's action in the terminal they're working in; one from a pane nobody
        // is typing in is dropped.
        let typing = self.panes[self.focus].target == Target::Terminal(index);
        match self.terminals[index].take(report, typing) {
            Some(Taken::Copy(text)) => {
                let via = super::clip::copy(&text);
                self.notice = Some(format!("Copied {} characters with {via}", text.chars().count()));
            }
            // While the keys go to the program, a list popping up would take what's being typed
            // (a typed "c" and Enter could pick Copy), so it's only said, and the release key
            // opens the list; with the keys already with piccosta, it opens now. A history read
            // that failed is offered the same way, its line in the pane's header.
            Some(Taken::Offered) if self.term_typing || self.picker.is_some() => {
                let release = self.keys.short("term-release");
                self.notice = self.terminals[index].offer_line().map(|line| format!("{line} · {release} answers"));
            }
            Some(Taken::Offered | Taken::Unread) if !self.term_typing && self.picker.is_none() && typing => self.term_offer(index),
            Some(Taken::Offered | Taken::Unread) | None => {}
        }
    }

    // Ask about terminal `index`'s held copy (terminal.rs `Taken::Offered`): Ignore first, so a
    // stray Enter never copies. Escape leaves it held, as its header says. With no copy held,
    // ask what to do about a history read that failed, when something may be tried.
    pub(super) fn term_offer(&mut self, index: usize) {
        let terminal = &self.terminals[index];
        let (title, items, apply): (_, _, fn(&mut App, String)) = match (terminal.offer_line(), terminal.history_line(), terminal.history_choice()) {
            (Some(title), _, _) => (title, vec![IGNORE.into(), COPY.into()], |app, choice| app.term_answer(&choice)),
            (None, Some(title), Some(choice)) => (title, vec![choice, BACK.into()], |app, choice| app.term_history(&choice)),
            _ => return,
        };
        self.picker = Some(Picker { title, items, filter: String::new(), selected: 0, apply, delete: None, confirming: false, free: None, answer: None, cancel: None, question: None, text: false, masked: false });
    }

    // Whether terminal `index` has something to ask the person (term_offer).
    pub(super) fn term_asks(&self, index: usize) -> bool {
        self.terminals[index].offer_line().is_some() || self.terminals[index].history_choice().is_some()
    }

    // The person's choice about the focused terminal's failed history read.
    fn term_history(&mut self, choice: &str) {
        let Some(index) = self.term_focused() else { return };
        if choice == BACK { self.terminals[index].live(); } else { self.terminals[index].history_retry(); }
    }

    // The person's answer about the focused terminal's held copy.
    fn term_answer(&mut self, choice: &str) {
        let Some(index) = self.term_focused() else { return };
        if let Some(text) = self.terminals[index].answer_offer(choice == COPY) {
            let via = super::clip::copy(&text);
            self.notice = Some(format!("Copied {} characters with {via}", text.chars().count()));
        }
    }

    // Whether `key` is the one that hands a terminal's keys back to piccosta (and answers a held copy).
    pub(super) fn term_releases(&mut self, key: KeyEvent) -> bool {
        matches!(self.keys.resolve(&[super::keys::Context::Terminal], key), super::keys::Match::Action("term-release"))
    }

    // Each agent scan: open again the node terminals whose wait is over, while they're on screen.
    pub(super) fn term_tick(&mut self) {
        for index in 0..self.terminals.len() {
            let shown = self.panes.iter().any(|pane| pane.target == Target::Terminal(index));
            if shown && self.terminals[index].due() { self.term_start(index); }
        }
    }

    // The pane is gone: end the program (a node's terminal only loses this client).
    pub(super) fn term_close(&mut self, index: usize) {
        self.terminals[index].stop();
        self.terminals[index].closed = true;
    }

    // A key while the terminal has the keyboard: the one that hands it back, or the program's.
    pub(super) fn term_key(&mut self, index: usize, key: KeyEvent) {
        if self.term_releases(key) { self.term_typing = false; self.term_offer(index); return; }
        // Nothing runs to take the key: enter starts it again, as the header says.
        if !self.terminals[index].running() { if key.code == KeyCode::Enter { self.term_resume(index); } return; }
        self.terminals[index].key(key);
    }

    // Enter in a terminal piccosta has the keys of: back to typing, starting it again if it ended.
    pub(super) fn term_resume(&mut self, index: usize) {
        self.term_typing = true;
        if !self.terminals[index].running() { self.terminals[index].stop(); self.term_start(index); }
    }

    pub(super) fn term_paste(&mut self, index: usize, text: &str) {
        if let Err(why) = self.terminals[index].paste(text) { self.notice = Some(why); }
    }

    // The wheel over a terminal, at the cell under the pointer.
    pub(super) fn term_wheel(&mut self, index: usize, up: bool, at: Position, body: Rect) {
        self.terminals[index].wheel(up, (at.y.saturating_sub(body.y), at.x.saturating_sub(body.x)), KeyModifiers::NONE);
        // The wheel over a terminal whose history read failed asks what to do about it.
        if self.picker.is_none() && self.term_focused() == Some(index) && self.terminals[index].history_choice().is_some() { self.term_offer(index); }
    }

    pub(super) fn draw_term(&mut self, frame: &mut ratatui::Frame, pane: usize, index: usize, inner: Rect) {
        let focused = pane == self.focus;
        let (header, body) = (Rect { height: inner.height.min(1), ..inner }, Rect { y: inner.y + 1, height: inner.height.saturating_sub(1), ..inner });
        // One (empty) body per pane keeps the mouse's pane-indexed rectangles in step; a terminal's
        // text isn't selected by piccosta, the program or the outer terminal does that.
        self.body_rects.push(Rect::default());
        self.term_bodies.push((pane, body));
        let (release, typing) = (self.keys.short("term-release").to_string(), self.term_typing);
        let terminal = &mut self.terminals[index];
        // The screen and the pty follow the pane.
        terminal.resize(body.height, body.width);
        let offer = terminal.offer_line().filter(|_| focused);
        let history = terminal.history_line().map(|line| if terminal.history_choice().is_some() { format!("{line} · {release} chooses") } else { line });
        let state = match (terminal.ended(), terminal.retry_at(), offer, history) {
            (None, _, Some(line), _) => format!("{line} · {release} answers"),
            (_, _, _, Some(line)) => line,
            (Some(why), Some(at), _, _) => format!("{why} · reconnecting in {}s", at.saturating_duration_since(Instant::now()).as_secs() + 1),
            (Some(why), None, _, _) => format!("{why} · enter starts it again"),
            (None, _, _, _) if typing && focused => format!("{release} gives the keys to piccosta"),
            (None, _, _, _) if focused => "enter or a click types here".into(),
            (None, _, _, _) => String::new(),
        };
        let color = if focused { theme::ACCENT } else { theme::DIM };
        // Looking back, the line about it needs the room more than the word "terminal".
        let kind = if terminal.history_line().is_some() { "" } else { "terminal · " };
        frame.render_widget(Paragraph::new(Line::from(vec![Span::styled(format!("{}{kind}{}", if focused { "▶ " } else { "  " }, terminal.label()), Style::new().fg(color).add_modifier(Modifier::BOLD)), Span::styled(format!("  {state}"), Style::new().fg(theme::DIM))])), header);
        let screen = terminal.screen();
        let faded = !terminal.running();
        let buffer = frame.buffer_mut();
        for row in 0..screen.size().0.min(body.height) {
            for col in 0..screen.size().1.min(body.width) {
                let (Some(cell), Some(target)) = (screen.cell(row, col), buffer.cell_mut(Position::new(body.x + col, body.y + row))) else { continue };
                // The wide character to its left already covers this column.
                if cell.is_wide_continuation() { target.set_symbol(""); continue; }
                let contents = cell.contents();
                // The program's text is data: a control character never reaches the real terminal.
                let symbol = if contents.is_empty() { " " } else if contents.chars().any(char::is_control) { "\u{fffd}" } else { contents };
                let shade = |color| match color { vt100::Color::Default => Color::Reset, vt100::Color::Idx(index) => Color::Indexed(index), vt100::Color::Rgb(red, green, blue) => Color::Rgb(red, green, blue) };
                let mut style = Style::new().fg(shade(cell.fgcolor())).bg(shade(cell.bgcolor()));
                for (on, modifier) in [(cell.bold(), Modifier::BOLD), (cell.dim() || faded, Modifier::DIM), (cell.italic(), Modifier::ITALIC), (cell.underline(), Modifier::UNDERLINED), (cell.inverse(), Modifier::REVERSED)] {
                    if on { style = style.add_modifier(modifier); }
                }
                target.set_symbol(symbol).set_style(style);
            }
        }
        let (row, col) = screen.cursor_position();
        if focused && typing && !faded && !screen.hide_cursor() && screen.scrollback() == 0 && row < body.height && col < body.width {
            frame.set_cursor_position(Position::new(body.x + col, body.y + row));
        }
    }
}
