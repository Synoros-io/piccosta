// Looking back through a terminal's history, the same way in every kind of terminal. A shell on
// this machine keeps its own rows above the screen in vt100. A terminal costa keeps on a machine
// is a tmux client that tmux redraws in place, so nothing ever scrolls off into piccosta's rows:
// its history is asked of costa (`costa term read`) and drawn by a parser of piccosta's own at
// the pane's size, so colours and wrapping are what the person saw. A personal tmux session keeps
// tmux's own scrolling (the wheel reaches it as mouse reports when its mouse is on). The live
// terminal goes on underneath; what was read is dropped when the view closes. Reading and
// parsing, and their bounds across terminals, are read.rs.

mod read;

use super::{Report, Terminal, WHEEL_ROWS};
use crate::costa::terminals::{self, Kind};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
pub use read::Read;
use read::{Task, View};

// How many rows of history a read asks for at first: all costa keeps (HISTORY_LINES in
// costa-fabric's src/term.rs).
pub(super) const ALL_LINES: u32 = 5000;
// A read too large to take is offered again at a fifth of its lines: 1,000, then 200, then 40,
// each a fifth of the bytes of the one before, down to FEWEST.
const FEWER: u32 = 5;
const FEWEST: u32 = 40;

pub(super) enum Back {
    // costa is asked; meanwhile more notches add rows to show, and keys for the program in case
    // it turns out to have the whole screen.
    Reading {
        _task: Task,
        rows: usize,
        keys: Vec<u8>,
    },
    Shown(Box<View>),
    // Why it couldn't be read, in one line, and the lines to ask for when the person tries again.
    Failed {
        why: String,
        again: Option<u32>,
    },
}

impl Terminal {
    // A terminal costa keeps: an inventory row of that kind, or a node's terminal opened through
    // the `terminal.command` setting (costa's `term` unless the person changed it).
    fn kept(&self) -> bool {
        self.kind == Some(Kind::Kept) || (self.kind.is_none() && !self.node.is_empty())
    }

    // How far back the person is looking and of how many rows, when they are.
    pub(super) fn back_rows(&self) -> Option<(usize, usize)> {
        let rows = match &self.back {
            Some(Back::Shown(parser)) => parser.screen().scrollback(),
            Some(_) => return None,
            None => self.parser.screen().scrollback(),
        };
        (rows > 0).then_some((rows, self.back_total))
    }

    // Count the rows above what's shown (back_total). vt100 doesn't say how many it holds, only
    // where it is, held to what it holds: so it's moved past the end, asked, and put back.
    pub(super) fn recount(&mut self) {
        let screen = match &mut self.back {
            Some(Back::Shown(parser)) => parser.screen_mut(),
            _ => self.parser.screen_mut(),
        };
        let now = screen.scrollback();
        screen.set_scrollback(usize::MAX);
        self.back_total = screen.scrollback();
        screen.set_scrollback(now);
    }

    // Whether a key is about the history view rather than for the program.
    pub(super) fn looking_back(&self) -> bool {
        self.back.is_some() || self.parser.screen().scrollback() > 0
    }

    // Back to the live terminal: the view and what it read are dropped, a read is stopped.
    pub fn live(&mut self) {
        (self.back, self.new_below) = (None, false);
        self.parser.screen_mut().set_scrollback(0);
    }

    // The screen being looked at: the history read, while it's shown, else the live one.
    pub(super) fn shown(&self) -> &vt100::Screen {
        match &self.back {
            Some(Back::Shown(parser)) => parser.screen(),
            _ => self.parser.screen(),
        }
    }

    // Move what's shown `rows` back (up) or forward; reaching the bottom is the live terminal.
    fn scroll(&mut self, up: bool, rows: usize) {
        let screen = match &mut self.back {
            Some(Back::Shown(parser)) => parser.screen_mut(),
            _ => self.parser.screen_mut(),
        };
        let now = screen.scrollback();
        screen.set_scrollback(if up {
            now + rows
        } else {
            now.saturating_sub(rows)
        });
        if screen.scrollback() == 0 {
            self.live();
        } else {
            self.recount();
        }
    }

    // Look `rows` back in a kept terminal: a read of its history starts, or a running one shows
    // that much further back when it lands. `keys`: what the program reads instead if it turns
    // out to have the whole screen. One read at a time; one that failed waits for the person's
    // choice, unless there was nothing to choose (nothing had scrolled off yet).
    fn read_back(&mut self, rows: usize, keys: Vec<u8>) {
        match &mut self.back {
            Some(Back::Reading {
                rows: waiting,
                keys: held,
                ..
            }) => {
                *waiting += rows;
                held.extend(keys);
                return;
            }
            Some(Back::Shown(_) | Back::Failed { again: Some(_), .. }) => return,
            Some(Back::Failed { again: None, .. }) | None => {}
        }
        let (Some(output), Some(runtime)) = (self.output.clone(), self.runtime.clone()) else {
            return;
        };
        self.reads += 1;
        let (id, number, lines, size) =
            (self.id, self.reads, self.lines, self.parser.screen().size());
        let (agent_dir, node, name) =
            (self.agent_dir.clone(), self.node.clone(), self.name.clone());
        let task = Task::start(&runtime, |left| async move {
            let answer = read::read(&agent_dir, &node, &name, lines, size, left).await;
            let _ = output.send((id, Report::History(number, answer))).await;
        });
        self.back = Some(Back::Reading {
            _task: task,
            rows,
            keys,
        });
    }

    // costa's answer to read `number`. Output: true when it failed, so the view can offer the
    // person their choice now (history_choice).
    pub(super) fn history_answer(
        &mut self,
        number: u64,
        answer: Result<Read, terminals::Unread>,
    ) -> bool {
        if number != self.reads || !matches!(self.back, Some(Back::Reading { .. })) {
            return false;
        }
        let Some(Back::Reading { rows, keys, .. }) = self.back.take() else {
            return false;
        };
        match answer {
            // Too large is said in piccosta's words: costa's speak of its command line.
            Err(unread) if unread.too_large => {
                let fewer = self.lines / FEWER;
                let why = format!(
                    "The last {} lines are too large to read at once",
                    self.lines
                );
                self.back = Some(Back::Failed {
                    why,
                    again: (fewer >= FEWEST).then_some(fewer),
                });
                true
            }
            Err(unread) => {
                self.back = Some(Back::Failed {
                    why: unread.why,
                    again: Some(self.lines),
                });
                true
            }
            // The program has the whole screen: the wheel is its own, as for one here.
            Ok(read) if read.alternate_screen => {
                self.full_screen = true;
                self.send(keys);
                false
            }
            Ok(Read { mut view, .. }) => {
                // The pane changed size while costa answered: drawn as it is, cut or padded (the
                // rows above the screen keep the width they were drawn at, and so their cost).
                let (rows_now, cols_now) = self.parser.screen().size();
                if view.screen().size() != (rows_now, cols_now) {
                    view.screen_mut().set_size(rows_now, cols_now);
                }
                view.screen_mut().set_scrollback(rows);
                // Nothing above the screen: there is nothing to look back at.
                self.back = Some(if view.screen().scrollback() > 0 {
                    Back::Shown(view)
                } else {
                    Back::Failed {
                        why: "Nothing has scrolled off this terminal yet".into(),
                        again: None,
                    }
                });
                self.recount();
                false
            }
        }
    }

    // The wheel while looking back: it moves the view, whatever the program asked for; a notch
    // up while costa is asked shows three rows further back when it answers. Output: false
    // when the person isn't looking back.
    pub(super) fn wheel_back(&mut self, up: bool) -> bool {
        match self.back {
            Some(Back::Shown(_)) => self.scroll(up, WHEEL_ROWS),
            Some(Back::Reading { .. } | Back::Failed { .. }) if up => {
                let arrows = self.arrows(up);
                self.read_back(WHEEL_ROWS, arrows);
            }
            Some(_) => {}
            None if self.parser.screen().scrollback() > 0 => self.scroll(up, WHEEL_ROWS),
            None => return false,
        }
        true
    }

    // The wheel when nobody is looking back and the program didn't ask for the mouse: a
    // full-screen program takes it as arrow keys (xterm's alternate scroll); a kept terminal's
    // history is read; a shell here scrolls its own rows. A tmux client is always on the
    // alternate screen whatever runs in it, so a personal session whose mouse is off is left to
    // tmux, and a kept terminal's program is full screen only when costa says so.
    pub(super) fn wheel_live(&mut self, up: bool) {
        let alternate = self.parser.screen().alternate_screen();
        let here = self.kind.is_none() && self.node.is_empty();
        if self.full_screen || (alternate && here) {
            self.send(self.arrows(up));
        } else if self.kept() {
            if up {
                let arrows = self.arrows(up);
                self.read_back(WHEEL_ROWS, arrows);
            }
        } else if !alternate && up {
            self.scroll(up, WHEEL_ROWS);
        }
    }

    // Arrow keys for a notch of the wheel.
    fn arrows(&self, up: bool) -> Vec<u8> {
        let arrow = KeyEvent::new(
            if up { KeyCode::Up } else { KeyCode::Down },
            KeyModifiers::NONE,
        );
        super::key_bytes(arrow, self.parser.screen()).repeat(WHEEL_ROWS)
    }

    // A key while looking back, or Shift+PageUp/PageDown, which page through the history.
    // Output: whether the key was taken here; else the view has closed and the program has it.
    pub(super) fn key_back(&mut self, key: KeyEvent) -> bool {
        let page = key.modifiers == KeyModifiers::SHIFT
            && matches!(key.code, KeyCode::PageUp | KeyCode::PageDown);
        let up = key.code == KeyCode::PageUp;
        let rows = usize::from(self.parser.screen().size().0);
        if self.looking_back() {
            if key.code == KeyCode::Esc {
                // Escape only leaves the view: the program never sees it.
                self.live();
            } else if !page {
                // Typing goes back to the live terminal, as a terminal does, and to the program.
                self.live();
                return false;
            } else if matches!(self.back, Some(Back::Reading { .. })) {
                // A read under way shows a page further back when it lands.
                if up {
                    self.read_back(rows, Vec::new());
                }
            } else if !matches!(self.back, Some(Back::Failed { .. })) {
                self.scroll(up, rows);
            }
            return true;
        }
        // Shift+PageUp opens the history, unless the program has the screen (a full-screen
        // program here, or one costa said has it), which takes the key itself; a personal tmux
        // session keeps its own keys. There's nothing below the live screen to page down to.
        if !page || !up || self.full_screen || self.kind == Some(Kind::Personal) {
            return false;
        }
        if self.kept() {
            let keys = super::key_bytes(key, self.parser.screen());
            self.read_back(rows, keys);
        } else if !self.parser.screen().alternate_screen() {
            self.scroll(true, rows);
        } else {
            return false;
        }
        true
    }

    // Where the person is in the history, or what happened to a read, in one line for either
    // face's header, short enough for a narrow pane, what matters first; None while the live
    // terminal is shown.
    pub fn history_line(&self) -> Option<String> {
        match &self.back {
            Some(Back::Reading { .. }) => Some(format!(
                "Reading this terminal's history from {}…",
                self.node
            )),
            Some(Back::Failed { why, .. }) => {
                Some(why.lines().next().unwrap_or_default().to_owned())
            }
            _ => {
                let (rows, total) = self.back_rows()?;
                let below = if self.new_below {
                    " · new output below"
                } else {
                    ""
                };
                Some(format!("{rows} of {total} rows back{below} · Esc returns"))
            }
        }
    }

    // What the person may do about a failed read, in words: fewer lines when it was too large,
    // else the same read again; None when there's nothing to try (history_retry does it).
    pub fn history_choice(&self) -> Option<String> {
        let Some(Back::Failed {
            again: Some(lines), ..
        }) = self.back
        else {
            return None;
        };
        Some(if lines < self.lines {
            format!("Read the last {lines} lines")
        } else {
            "Try again".into()
        })
    }

    // The person chose history_choice: read again, with fewer lines if that's what it offered.
    pub fn history_retry(&mut self) {
        let Some(Back::Failed {
            again: Some(lines), ..
        }) = self.back
        else {
            return;
        };
        (self.lines, self.back) = (lines, None);
        self.read_back(WHEEL_ROWS, Vec::new());
    }
}
