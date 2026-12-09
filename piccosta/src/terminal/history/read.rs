// Reading a kept terminal's history: costa is asked for its text, and a parser of piccosta's own
// draws it at the pane's size off the threads that move every terminal's bytes. What one
// terminal's read may cost is bounded by the view (VIEW_ROWS); what all of them cost together
// is bounded here: how many are parsed at once (PARSES) and how many cells every view holds
// (HELD_CELLS). A read the person leaves (Escape, typing) stops its parse within one chunk.

use super::ALL_LINES;
use crate::costa::terminals::{self, Unread};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use tokio::sync::Semaphore;

// The most rows a history view holds above its screen. A read is at most ALL_LINES rows at the
// width it was written at; this is twice that, so one drawn at half that width still fits whole.
const VIEW_ROWS: usize = 2 * ALL_LINES as usize;
// Every row a view holds is its width in vt100 cells of 32 bytes (vt100's Cell asserts it);
// rows stay the width they were drawn at. A view's cost is rows × columns, so the bound across
// views is in cells.
//
// How many views can hold a history at once: in the TUI one per terminal it has opened, not only
// the four on screen (a terminal out of its pane keeps its place); in the app one per terminal
// opened since it started, shown or not. Nothing bounds that count, and one full view of a wide
// pane (480 columns, a 4K window at 8 px a cell) is 10,000 × 480 × 32 = 154 MB, so a person who
// looked back in a handful of terminals could hold gigabytes. The total is four full views at
// 200 columns (the TUI's four panes on a 1080p screen): 256 MB, which still holds the widest
// single view whole. A read when others hold most of it keeps its newest rows that fit.
const PANES_HELD: usize = 4;
const PANE_COLUMNS: usize = 200;
const HELD_CELLS: usize = PANES_HELD * VIEW_ROWS * PANE_COLUMNS;
// How many histories are parsed at once, all terminals together. A parse is one CPU busy for
// the length of a 16 MiB history and holds that text and the view it builds; two lets a read in
// a second pane go on while the first one finishes, and a window with many terminals can't
// multiply it. A read waiting its turn holds only costa's answer.
const PARSES: usize = 2;
static PARSING: Semaphore = Semaphore::const_new(PARSES);
// The text is parsed this many bytes at a time, and a read the person left stops between two.
// On foundry a debug build parses 13 MB of lines with a 24-bit colour in every cell in about
// 0.6 s, so a chunk is about 3 ms there; a release build is several times faster.
const PARSE_CHUNK: usize = 64 * 1024;
// The cells every history view holds now, in leases.
static HELD: AtomicUsize = AtomicUsize::new(0);

// A share of HELD_CELLS, given back when the view holding it is dropped.
struct Lease(usize);
impl Lease {
    // Take up to `cells` of what's left; the lease says how many it got.
    fn take(cells: usize) -> Self {
        let mut granted = 0;
        let _ = HELD.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |held| {
            granted = cells.min(HELD_CELLS.saturating_sub(held));
            Some(held + granted)
        });
        Self(granted)
    }
    // Keep only `cells` of it, giving the rest back.
    fn keep(&mut self, cells: usize) {
        let back = self.0.saturating_sub(cells);
        HELD.fetch_sub(back, Ordering::SeqCst);
        self.0 -= back;
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        HELD.fetch_sub(self.0, Ordering::SeqCst);
    }
}

// A drawn history and the share of HELD_CELLS it holds; it reads as its parser.
pub(in crate::terminal) struct View {
    parser: vt100::Parser,
    _held: Lease,
}
impl std::ops::Deref for View {
    type Target = vt100::Parser;
    fn deref(&self) -> &vt100::Parser {
        &self.parser
    }
}
impl std::ops::DerefMut for View {
    fn deref_mut(&mut self) -> &mut vt100::Parser {
        &mut self.parser
    }
}

// What a history read came back as: the view holding it, and whether a full-screen program had
// the screen (then the view isn't shown).
pub struct Read {
    pub(super) alternate_screen: bool,
    pub(super) view: Box<View>,
}

// A read under way. Dropping it stops the parse at its next chunk, then ends the task and so the
// costa it runs (costa/child.rs): a parse already on its blocking thread can't be aborted, only
// told.
pub(in crate::terminal) struct Task {
    handle: tokio::task::JoinHandle<()>,
    left: Arc<AtomicBool>,
}
impl Task {
    // Run `read` (given the flag it watches) on `runtime`.
    pub(super) fn start<F>(
        runtime: &tokio::runtime::Handle,
        read: impl FnOnce(Arc<AtomicBool>) -> F,
    ) -> Self
    where
        F: Future<Output = ()> + Send + 'static,
    {
        let left = Arc::new(AtomicBool::new(false));
        let handle = runtime.spawn(read(left.clone()));
        Self { handle, left }
    }
}
impl Drop for Task {
    fn drop(&mut self) {
        self.left.store(true, Ordering::Relaxed);
        self.handle.abort();
    }
}

// Ask costa for `lines` rows of `name`'s history on `node` and draw it at `size` (rows, cols),
// unless `left` is set first. Output: the drawn read, or why not and whether fewer lines might
// fit.
pub(super) async fn read(
    agent_dir: &Path,
    node: &str,
    name: &str,
    lines: u32,
    size: (u16, u16),
    left: Arc<AtomicBool>,
) -> Result<Read, Unread> {
    let history = terminals::history(agent_dir, node, name, lines).await?;
    let unread = |why: String| Unread {
        why,
        too_large: false,
    };
    // Its turn among every terminal's parses; the permit goes with the parse, so it counts the
    // parse until that really stops, not until this task is dropped.
    let turn = PARSING
        .acquire()
        .await
        .map_err(|error| unread(format!("reading the history: {error}")))?;
    tokio::task::spawn_blocking(move || {
        let _turn = turn;
        let (rows, cols) = (usize::from(size.0), usize::from(size.1));
        // The view's share of what all views may hold: its screen and VIEW_ROWS above it, or the
        // newest rows that fit in what the others left, at least a screen's worth.
        let mut held = Lease::take((rows + VIEW_ROWS) * cols);
        let above = (held.0 / cols.max(1)).saturating_sub(rows);
        if above < rows {
            return Err(unread(
                "Other terminals' histories hold all piccosta keeps; go back to the live \
                 screen in one of them"
                    .into(),
            ));
        }
        let mut parser = vt100::Parser::new(size.0, size.1, above);
        // costa ends each line in a lone `\n`; a terminal goes to the next line's start on CR LF.
        // The last line is the screen's bottom row, and ending it too would scroll it off. A
        // chunk boundary may fall inside a line or an escape sequence: vt100's parser keeps its
        // place between calls, and only a `\n` inside a chunk becomes CR LF.
        let text = history.text.strip_suffix('\n').unwrap_or(&history.text);
        for chunk in text.as_bytes().chunks(PARSE_CHUNK) {
            if left.load(Ordering::Relaxed) {
                return Err(unread("the person left the history".into()));
            }
            for (index, line) in chunk.split(|&byte| byte == b'\n').enumerate() {
                if index > 0 {
                    parser.process(b"\r\n");
                }
                parser.process(line);
            }
        }
        // What wasn't filled goes back for other views.
        let screen = parser.screen_mut();
        screen.set_scrollback(usize::MAX);
        held.keep((rows + screen.scrollback()) * cols);
        screen.set_scrollback(0);
        Ok(Read {
            alternate_screen: history.alternate_screen,
            view: Box::new(View {
                parser,
                _held: held,
            }),
        })
    })
    .await
    .map_err(|error| unread(format!("reading the history: {error}")))?
}
