// The host owns the project board and its pictures. The window owns drafts, the temporary editor
// copy, and the layout of the last document it received.
use super::{App, Editor, Pane, Target, Update, render, tex};
use crate::costa::{Document, scratch::{Notice, Snapshot}};
use crate::attach::client::{LIST_REPLY, SHORT_REPLY};
use base64::{Engine, engine::general_purpose::STANDARD};
use pulldown_cmark::{Event, Parser, Tag};
use serde_json::{Value, json};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Weak};
use std::time::Instant;

// Eight 512² RGBA previews per board keep four panes' decoded previews within 32 MiB.
const MAX_ASSETS: usize = crate::costa::scratch::IMAGE_COUNT;
const PREVIEW_PIXELS: u64 = 512 * 512;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Fit { width: u16, columns: u16, rows: u16, cell: (u32, u32), images: bool }

#[derive(Default)]
pub(super) struct View {
    document: Option<Arc<Document>>,
    fit: Fit,
    epoch: u64,
    blocks: Vec<Arc<render::DocumentBlock>>,
    graphics: Vec<u8>,
    owned: Vec<u32>,
    created: Vec<u32>,
}
impl View {
    fn rows(&self) -> impl Iterator<Item = &ratatui::text::Line<'static>> { self.blocks.iter().flat_map(|block| &block.rows) }
}

#[derive(Default, PartialEq, Eq)]
pub(super) enum Mode { #[default] Read, Append, Command }

pub(super) struct Scratchpad {
    pub path: PathBuf,
    pub cwd: PathBuf,
    pub draft: Editor,
    pub mode: Mode,
    command: Editor,
    view: Arc<View>,
    document: Arc<Document>,
    ticket: Arc<()>,
    pending: bool,
    fetching: bool,
    appending: bool,
    fit: Fit,
    node: Option<String>,
    // Downloads share the renderer, but don't point at a writable board.
    live: bool,
    id: Option<String>,
    revision: Option<String>,
    notices: Option<tokio::sync::watch::Receiver<Notice>>,
    asked: Option<Instant>,
}

impl Scratchpad {
    pub(super) fn node(&self) -> Option<&str> { self.node.as_deref() }
    pub(super) fn writable(&self) -> bool { self.live }

    fn request(&self, action: &str) -> Value {
        let mut request = json!({"do": "scratch", "action": action, "cwd": self.cwd});
        if let Some(id) = &self.id { request["id"] = json!(id); }
        request
    }
}

// Decode only bytes the host chose to include; a Markdown URL is never opened by the window.
fn scan(document: Arc<Document>, previous: &View, fit: Fit, mut tex: tex::Tex) -> Option<View> {
    let epoch = tex.epoch();
    let changed = previous.document.as_ref().is_none_or(|old| !Arc::ptr_eq(old, &document));
    if !changed && fit == previous.fit && epoch == previous.epoch { return None; }
    let mut created = Vec::new();
    let mut images = HashMap::new();
    let mut pixels_left = crate::tools::image::MAX_PLUGIN_RESPONSE_PIXELS;
    if fit.images {
        let references = Parser::new_ext(&document.markdown, render::MARKDOWN).filter_map(|event| match event { Event::Start(Tag::Image { dest_url, .. }) => Some(dest_url.into_string()), _ => None });
        for reference in references {
            if images.len() == MAX_ASSETS { break; }
            if images.contains_key(&reference) { continue; }
            let Some(bytes) = document.images.get(&reference) else { continue };
            let Ok(image) = crate::tools::image::decode_guarded(bytes, &mut pixels_left) else { continue };
            let scale = (f64::from(fit.columns) * f64::from(fit.cell.0) / f64::from(image.width()))
                .min(f64::from(fit.rows) * f64::from(fit.cell.1) / f64::from(image.height()))
                .min((PREVIEW_PIXELS as f64 / (f64::from(image.width()) * f64::from(image.height()))).sqrt()).min(1.0);
            let image = image.thumbnail((f64::from(image.width()) * scale).max(1.0) as u32, (f64::from(image.height()) * scale).max(1.0) as u32);
            let columns = image.width().div_ceil(fit.cell.0).max(1).min(u32::from(fit.columns)) as u16;
            let rows = image.height().div_ceil(fit.cell.1).max(1).min(u32::from(fit.rows)) as u16;
            let Some(png) = crate::tools::image::encode_png(&image) else { continue };
            let formula = tex.upload(&png, columns, rows);
            if let tex::Formula::Image { id, .. } = formula { created.push(id); }
            images.insert(reference, formula);
        }
    }
    let graphics = tex.pending();
    let previous_blocks = if fit.width == previous.fit.width && epoch == previous.epoch { previous.blocks.as_slice() } else { &[] };
    let (blocks, formulas) = render::document(&document.markdown, fit.width, &mut tex, &images, previous_blocks);
    created.extend(formulas);
    let owned: HashSet<_> = blocks.iter().flat_map(|block| block.ids.iter().copied()).chain(images.values().filter_map(|formula| match formula { tex::Formula::Image { id, .. } => Some(*id), _ => None })).collect();
    Some(View { document: Some(document), fit, epoch, blocks, graphics, owned: owned.into_iter().collect(), created })
}

impl App {
    pub(super) fn scratch_reading(&self) -> bool { matches!(self.panes[self.focus].target, Target::Scratchpad(board) if self.scratchpads[board].mode == Mode::Read) }
    pub(super) fn scratch_command(&mut self) {
        if let Target::Scratchpad(board) = self.panes[self.focus].target {
            self.scratchpads[board].mode = Mode::Command;
            self.scratchpads[board].command = Editor::with("/".into());
        }
    }
    pub(super) fn draft(&self) -> &Editor { match self.panes[self.focus].target { Target::Session(slot) => &self.slots[slot].draft, Target::Scratchpad(board) if self.scratchpads[board].mode == Mode::Command => &self.scratchpads[board].command, Target::Scratchpad(board) => &self.scratchpads[board].draft, Target::Files(index) => &self.browsers[index].draft, Target::Terminal(index) => &self.terminals[index].draft } }
    pub(super) fn draft_mut(&mut self) -> &mut Editor { match self.panes[self.focus].target { Target::Session(_) => &mut self.focused().draft, Target::Scratchpad(board) if self.scratchpads[board].mode == Mode::Command => &mut self.scratchpads[board].command, Target::Scratchpad(board) => &mut self.scratchpads[board].draft, Target::Files(index) => &mut self.browsers[index].draft, Target::Terminal(index) => &mut self.terminals[index].draft } }
    pub(super) fn focus_cwd(&self) -> &std::path::Path { self.pane_place().1 }
    pub(super) fn focus_busy(&self) -> bool { matches!(self.panes[self.focus].target, Target::Session(slot) if self.slots[slot].busy()) }
    pub(super) fn append_pending(&self) -> bool { matches!(self.panes[self.focus].target, Target::Scratchpad(board) if self.scratchpads[board].appending) }

    pub(super) fn scratch_index(&mut self, path: PathBuf, cwd: PathBuf, node: Option<String>) -> usize {
        if let Some(index) = self.scratchpads.iter().position(|board| board.live && board.node == node && board.cwd == cwd) { return index; }
        self.add_board(path, cwd, node, true, Document::status("Waiting for the session host…"))
    }

    fn add_board(&mut self, path: PathBuf, cwd: PathBuf, node: Option<String>, live: bool, document: Document) -> usize {
        self.scratchpads.push(Scratchpad { path, cwd, node, live, document: Arc::new(document), draft: Editor::default(), mode: Mode::Read, command: Editor::default(), view: Arc::default(), ticket: Arc::new(()), pending: false, fetching: false, appending: false, fit: Fit::default(), id: None, revision: None, notices: None, asked: None });
        self.scratchpads.len() - 1
    }

    // A downloaded file stays a read-only document, and can replace only another download.
    pub(super) fn scratch_document(&mut self, (node, cwd): (String, PathBuf), label: String, document: Document) {
        let pane = self.panes.iter().position(|pane| matches!(pane.target, Target::Scratchpad(index) if !self.scratchpads[index].live));
        if pane.is_none() && self.panes.len() >= super::MAX_PANES { self.notice = Some("All panes are occupied; close one before opening a node document.".into()); return; }
        let board = self.add_board(label.into(), cwd, Some(node), false, document);
        if let Some(pane) = pane {
            if let Target::Scratchpad(old) = self.panes[pane].target { self.invalidate_scratch(old); }
            self.panes[pane] = Pane { target: Target::Scratchpad(board), scroll: 0, anchor: None };
            self.focus = pane;
        } else { self.show_board(board); }
        self.scan_scratchpads();
    }

    fn show_board(&mut self, board: usize) {
        if let Some(pane) = self.panes.iter().position(|pane| pane.target == Target::Scratchpad(board)) { self.focus = pane; }
        else { self.panes.push(Pane { target: Target::Scratchpad(board), scroll: 0, anchor: None }); self.focus = self.panes.len() - 1; }
    }

    pub(super) fn scratch(&mut self, argument: &str) {
        if self.single { self.notice = Some("Scratchpad needs the full TUI; start without --single or --inline.".into()); return; }
        if !matches!(argument, "" | "edit") { self.notice = Some("/scratch or /scratch edit".into()); return; }
        let board = if let Target::Scratchpad(board) = self.panes[self.focus].target { board } else {
            let (node, cwd) = self.pane_place();
            let node = node.map(str::to_string);
            let cwd = if cwd.as_os_str().is_empty() { self.host_base(node.as_deref()) } else { cwd.to_path_buf() };
            let board = self.scratch_index(PathBuf::new(), cwd, node);
            if self.panes.len() >= super::MAX_PANES && !self.panes.iter().any(|pane| pane.target == Target::Scratchpad(board)) { self.notice = Some("All panes are occupied; close one before /scratch.".into()); return; }
            if let Target::Session(slot) = self.panes[self.focus].target {
                let slot = &self.slots[slot];
                self.scratchpads[board].id = (!slot.id.is_empty()).then(|| slot.id.clone());
                self.scratchpads[board].notices = slot.attachment.as_ref().map(|attachment| attachment.scratch.clone());
            }
            self.show_board(board);
            board
        };
        if argument == "edit" {
            let view = &self.scratchpads[board];
            if !view.live { self.notice = Some("Downloaded documents are read-only.".into()); return; }
            let ticket = Arc::downgrade(&view.ticket);
            self.host_ask(view.node.clone(), view.request("read"), LIST_REPLY, move |answer| super::remote::Reply::ScratchEdit(board, ticket, answer));
        }
        self.scan_scratchpads();
    }

    pub(super) fn append_scratch(&mut self, text: String) {
        let Target::Scratchpad(index) = self.panes[self.focus].target else { return };
        let board = &mut self.scratchpads[index];
        if !board.live { self.notice = Some("Downloaded documents are read-only.".into()); return; }
        board.appending = true;
        let (node, mut request) = (board.node.clone(), board.request("append"));
        request["text64"] = json!(STANDARD.encode(&text));
        self.host_ask(node, request, SHORT_REPLY, move |answer| super::remote::Reply::ScratchAppended(index, text, answer));
    }

    pub(super) fn appended(&mut self, index: usize, text: String, result: Result<Value, String>) {
        let board = &mut self.scratchpads[index];
        board.appending = false;
        board.asked = None;
        self.notice = Some(match result {
            Ok(_) => "Paragraph appended.".into(),
            Err(error) => { let draft = board.draft.take(); board.draft = Editor::with(if draft.is_empty() { text } else { format!("{text}\n\n{draft}") }); format!("Scratchpad append failed: {error}; draft kept.") }
        });
        self.scan_scratchpads();
    }

    pub(super) fn edit_scratch(&mut self, index: usize, ticket: Weak<()>, result: Result<Snapshot, String>) {
        if !ticket.ptr_eq(&Arc::downgrade(&self.scratchpads[index].ticket)) { return; }
        let made = result.and_then(|snapshot| super::EditBuffer::new(&self.host.agent_dir, "md", &snapshot.text).map(|buffer| (snapshot.revision, buffer)));
        match made {
            Ok((revision, buffer)) => self.edit = Some(super::Edit::Scratchpad(index, revision, buffer)),
            Err(error) => self.notice = Some(format!("Cannot open scratchpad editor: {error}")),
        }
    }

    pub(super) fn save_scratch(&self, index: usize, revision: String, buffer: super::EditBuffer) -> String {
        let text = match crate::scratchpad::read(&buffer.path) {
            Ok(text) => text,
            Err(error) => return format!("Cannot read edited copy: {error}; kept at {}", buffer.keep().display()),
        };
        if crate::attach::anchor_hash(text.as_bytes()) == buffer.original { return "Scratchpad unchanged.".into(); }
        let board = &self.scratchpads[index];
        let mut request = board.request("write");
        request["revision"] = json!(revision);
        request["text64"] = json!(STANDARD.encode(text));
        let path = buffer.keep();
        self.host_ask(board.node.clone(), request, SHORT_REPLY, move |answer| super::remote::Reply::EditSaved(Some(index), path, answer));
        "Saving scratchpad…".into()
    }

    // A host's answer to an edit saved (a scratchpad's, `board`, or the scale's): the local copy
    // goes once it's written there, and stays, named, when it wasn't.
    pub(super) fn edit_saved(&mut self, board: Option<usize>, path: PathBuf, result: Result<Value, String>) {
        self.notice = Some(match result {
            Ok(answer) => { let _ = std::fs::remove_file(path); answer["said"].as_str().unwrap_or("Saved.").to_string() }
            Err(error) => format!("{error} Edited copy kept at {}", path.display()),
        });
        if let Some(index) = board {
            self.scratchpads[index].asked = None;
            self.scan_scratchpads();
        }
    }

    pub(super) fn scan_scratchpads(&mut self) {
        if self.quit { return; }
        for index in 0..self.scratchpads.len() {
            let Some(pane) = self.panes.iter().position(|pane| pane.target == Target::Scratchpad(index)) else { self.clear_scratch_images(index); continue };
            self.fetch_scratch(index);
            let rect = self.pane_rects.get(pane).copied().unwrap_or_default();
            let width = rect.width.saturating_sub(2 + u16::from(rect.x > self.pane_rects.first().map_or(0, |rect| rect.x)));
            let fit = Fit { width, columns: width.saturating_sub(2).max(1).min(tex::max_cells()), rows: rect.height.saturating_sub(super::PANE_MIN_HEIGHT).max(1).min(tex::max_cells()), cell: self.tex.cell(), images: self.tex.images() };
            let board = &mut self.scratchpads[index];
            board.fit = fit;
            if board.pending || (board.view.document.as_ref().is_some_and(|old| Arc::ptr_eq(old, &board.document)) && board.view.fit == fit && board.view.epoch == self.tex.epoch()) { continue; }
            let (document, previous, ticket, painter) = (board.document.clone(), board.view.clone(), Arc::downgrade(&board.ticket), self.tex.fork());
            board.pending = self.asks.send(Box::new(move || { let result = scan(document, &previous, fit, painter); (0, Update::Scratch(index, ticket, Box::new(result))) })).is_ok();
        }
    }

    fn fetch_scratch(&mut self, index: usize) {
        let board = &mut self.scratchpads[index];
        if !board.live || board.fetching { return; }
        // The attachment signals edits, but a board can outlive its session pane or be opened
        // before a session exists. Without notices, ask on the normal sidebar tick instead.
        if board.notices.as_ref().is_some_and(|notices| notices.has_changed().is_err()) { board.notices = None; }
        let changed = board.notices.as_mut().is_some_and(|notices| {
            if !notices.has_changed().unwrap_or(false) { return false; }
            notices.borrow_and_update();
            true
        });
        if !changed && board.asked.is_some_and(|asked| board.notices.is_some() || asked.elapsed() < super::AGENT_SCAN) { return; }
        board.asked = Some(Instant::now());
        board.fetching = true;
        let (node, ticket, mut request) = (board.node.clone(), Arc::downgrade(&board.ticket), board.request("read"));
        request["pictures"] = true.into();
        if !changed { request["unchanged"] = json!(board.revision); }
        self.host_ask(node, request, LIST_REPLY, move |answer| super::remote::Reply::ScratchRead(index, ticket, answer));
    }

    pub(super) fn scratch_read(&mut self, index: usize, ticket: Weak<()>, result: Result<Value, String>) {
        let board = &mut self.scratchpads[index];
        if !ticket.ptr_eq(&Arc::downgrade(&board.ticket)) { return; }
        board.fetching = false;
        match result.and_then(|answer| if answer["unchanged"] == true { Ok(None) } else { serde_json::from_value::<Snapshot>(answer).map(Some).map_err(|error| error.to_string()) }) {
            Ok(Some(snapshot)) => { board.path = snapshot.path.clone(); board.revision = Some(snapshot.revision.clone()); board.document = Arc::new(snapshot.document()); }
            Ok(None) => {}
            Err(error) => { self.notice = Some(format!("Scratchpad: {error}")); }
        }
        self.scan_scratchpads();
    }

    pub(super) fn scratch_result(&mut self, index: usize, ticket: Weak<()>, result: Option<View>) {
        let board = &mut self.scratchpads[index];
        let current = ticket.ptr_eq(&Arc::downgrade(&board.ticket));
        if current { board.pending = false; }
        if let Some(mut view) = result {
            if current && view.fit == board.fit && view.epoch == self.tex.epoch() && view.document.as_ref().is_some_and(|document| Arc::ptr_eq(document, &board.document)) {
                for id in board.view.owned.iter().filter(|id| !view.owned.contains(id)) { self.tex.discard(*id); }
                self.tex.receive(std::mem::take(&mut view.graphics));
                let old = std::mem::replace(&mut board.view, Arc::new(view));
                self.retire(old);
            } else { self.tex.recycle(&view.created); self.retire(view); }
        }
        self.scan_scratchpads();
    }

    pub(super) fn invalidate_scratch(&mut self, index: usize) {
        let board = &mut self.scratchpads[index];
        board.ticket = Arc::new(());
        board.pending = false;
        board.fetching = false;
        board.asked = None;
        board.notices = None;
        if !board.live { board.document = Arc::new(Document::status("")); }
        self.clear_scratch_images(index);
    }

    pub(super) fn clear_scratch_images(&mut self, index: usize) {
        if self.scratchpads[index].view.document.is_none() { return; }
        let old = std::mem::take(&mut self.scratchpads[index].view);
        for &id in &old.owned { self.tex.discard(id); }
        self.retire(old);
    }

    pub(super) fn draw_scratch(&mut self, frame: &mut ratatui::Frame, pane: usize, index: usize, inner: ratatui::layout::Rect) {
        use ratatui::{layout::Rect, style::{Modifier, Style}, text::{Line, Span}, widgets::{Paragraph, Wrap}};
        use unicode_width::UnicodeWidthStr;
        let board = &self.scratchpads[index];
        let editing = pane == self.focus && board.mode != Mode::Read;
        let draft = if board.mode == Mode::Command { &board.command } else { &board.draft };
        let ([header, mut body, _, editor], editor_rows, cursor) = Self::editor_layout(draft, inner, editing, 0);
        let mode = match board.mode { Mode::Read => format!("read · {} commands", self.keys.short("scratch-command")), Mode::Append => "append".into(), Mode::Command => "command".into() };
        let label = if board.path.as_os_str().is_empty() { Cow::Borrowed(board.node().unwrap_or("this host")) } else { board.path.to_string_lossy() };
        // Leave at least one line for the document even when the wrapped status is long.
        const STATUS_ROWS: usize = 3;
        if !board.document.note.is_empty() && body.height > 1 {
            let rows = board.document.note.width().div_ceil(usize::from(body.width.max(1))).min(STATUS_ROWS).min(usize::from(body.height - 1)) as u16;
            frame.render_widget(Paragraph::new(board.document.note.as_str()).style(Style::new().fg(super::theme::DIM)).wrap(Wrap { trim: false }), Rect { height: rows, ..body });
            body.y += rows;
            body.height -= rows;
        }
        frame.render_widget(Paragraph::new(Line::from(vec![Span::styled(format!("{}scratchpad · {mode}{}", if pane == self.focus { "▶ " } else { "  " }, if board.mode == Mode::Read && !board.draft.text.is_empty() { " · draft kept" } else { "" }), Style::new().fg(if pane == self.focus { super::theme::ACCENT } else { super::theme::DIM }).add_modifier(Modifier::BOLD)), Span::styled(format!("  {label}"), Style::new().fg(super::theme::DIM))])), header);
        let view = board.view.clone();
        let length: usize = view.blocks.iter().map(|block| block.rows.len()).sum();
        let scroll = self.panes[pane].scroll.min(length.saturating_sub(usize::from(body.height)));
        if view.document.is_some() { self.panes[pane].scroll = scroll; }
        let end = length - scroll;
        let start = end.saturating_sub(usize::from(body.height));
        let shown = Rect { height: (end - start) as u16, ..body };
        // Only visible placeholder IDs take their prepared image uploads.
        let mut first = 0;
        for block in &view.blocks {
            let next = first + block.rows.len();
            if first < end && next > start {
                let mut graphics = block.graphics.lock().unwrap();
                for row in &block.rows[start.saturating_sub(first)..(end - first).min(block.rows.len())] {
                    for id in tex::row_ids(row) { if let Some(bytes) = graphics.remove(&id) { self.tex.receive(bytes); } }
                }
            }
            first = next;
        }
        let rows: render::Rows = view.rows().skip(start).take(end - start).cloned().collect();
        frame.render_widget(Paragraph::new(rows.clone()), shown);
        self.body_rects.push(body);
        if self.selection.as_ref().is_some_and(|selection| selection.pane == pane) {
            let mut count = 0;
            let places: Vec<_> = view.rows().take(end).enumerate().filter_map(|(row, line)| { let place = (0, row, count); count += super::clip::solid(line); (row >= start).then_some((row - start, place)) }).collect();
            if let Some((from, to)) = self.select_rows(frame, pane, shown, &rows, &places) {
                let mut count = 0;
                let cells = view.rows().enumerate().map(|(row, line)| { let cells = super::clip::cells(line, (0, row, count)); count += super::clip::solid(line); (cells, super::clip::wrapped(line)) });
                self.copied(super::clip::text(cells, from, to));
            }
        }
        if editing { self.draw_editor(frame, editor, &editor_rows, cursor); }
    }
}
