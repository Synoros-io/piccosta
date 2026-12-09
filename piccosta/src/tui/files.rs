use super::{App, Editor, Pane, Target, Update, render, theme};
use crate::costa::{
    Location, escaped,
    panes::{self, Folder, Place, Row},
};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::{
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Wrap},
};
use std::{
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

static ASKED: AtomicU64 = AtomicU64::new(1);
const HEADER_TAIL: usize = 20; // focus marker, pane type, gaps and close button

pub(super) enum Done {
    Listed(Folder),
    Previewed(String, crate::costa::Document),
    Copied(PathBuf),
}

pub(super) struct Browser {
    pub place: Place,
    rows: Vec<Row>,
    truncated: bool,
    filter: String,
    selected: usize,
    top: usize,
    preview: Option<(String, crate::costa::Document, usize)>,
    loading: Option<(u64, &'static str)>,
    error: Option<String>,
    pub transfer: Option<String>,
    task: Option<tokio::task::JoinHandle<()>>,
    closed: bool,
    pub commanding: bool,
    pub draft: Editor,
}

impl Browser {
    fn shown(&self) -> Vec<&Row> {
        let filter = self.filter.to_lowercase();
        self.rows
            .iter()
            .filter(|entry| entry.name.to_lowercase().contains(&filter))
            .collect()
    }
    fn chosen(&self) -> Option<&Row> {
        self.shown().get(self.selected).copied()
    }
    pub fn saved(&self) -> (String, String) {
        match &self.place {
            Place::Here(path) => (String::new(), path.to_string_lossy().into_owned()),
            Place::Node(path) => (path.node.clone(), path.state_path()),
        }
    }
}

impl App {
    pub(super) fn files_focused(&self) -> Option<usize> {
        match self.panes[self.focus].target {
            Target::Files(index) => Some(index),
            _ => None,
        }
    }
    pub(super) fn files_browsing(&self) -> Option<usize> {
        self.files_focused()
            .filter(|&index| !self.browsers[index].commanding)
    }
    pub(super) fn files_leave_command(&mut self) {
        if let Some(index) = self.files_focused() {
            self.browsers[index].commanding = false;
        }
    }

    // A bare known node still means its home; other paths start in the focused pane's folder.
    pub(super) fn files(&mut self, argument: &str) {
        let words = super::commands::words(argument);
        let (text, hex) = match words.as_slice() {
            [] => ("", false),
            [text] => (text.as_str(), false),
            [text, flag] | [flag, text] if flag == "--path-hex" => (text.as_str(), true),
            _ => {
                self.notice = Some("/files [path | node[:path]] [--path-hex]".into());
                return;
            }
        };
        let (node, cwd) = self.pane_place();
        let result = if !hex && self.remote.nodes.iter().any(|node| node.name == text) {
            Location::parse(text, false).map(Place::Node)
        } else if text.is_empty()
            && let Some(index) = self.files_focused()
        {
            Ok(self.browsers[index].place.clone())
        } else {
            panes::place(node, cwd, text, hex)
        };
        match result {
            Ok(place) => self.files_show(place),
            Err(error) => self.notice = Some(error),
        }
    }

    pub(super) fn files_node(&mut self, location: Location) {
        self.files_show(Place::Node(location));
    }
    fn files_show(&mut self, place: Place) {
        if self.single {
            self.notice =
                Some("Files need the full TUI; start without --single or --inline.".into());
            return;
        }
        if self.panes.len() >= super::MAX_PANES {
            self.notice = Some("All four panes are occupied; close a pane before /files.".into());
            return;
        }
        let index = self.files_open(place);
        self.panes.push(Pane {
            target: Target::Files(index),
            scroll: 0,
            anchor: None,
        });
        self.focus = self.panes.len() - 1;
    }

    pub(super) fn files_open(&mut self, place: Place) -> usize {
        let browser = Browser {
            place: place.clone(),
            rows: Vec::new(),
            truncated: false,
            filter: String::new(),
            selected: 0,
            top: 0,
            preview: None,
            loading: None,
            error: None,
            transfer: None,
            task: None,
            closed: false,
            commanding: false,
            draft: Editor::default(),
        };
        let index = self
            .browsers
            .iter()
            .position(|browser| browser.closed)
            .unwrap_or(self.browsers.len());
        if index == self.browsers.len() {
            self.browsers.push(browser);
        } else {
            self.browsers[index] = browser;
        }
        self.files_list(index, place);
        index
    }

    pub(super) fn files_close(&mut self, index: usize) {
        if self.fetch_browser == Some(index) {
            self.fetch_browser = None;
            self.node_cancel();
        }
        let browser = &mut self.browsers[index];
        if let Some(task) = browser.task.take() {
            task.abort();
        }
        (browser.closed, browser.loading) = (true, None);
        browser.rows.clear();
        browser.preview = None;
    }

    fn files_ask(
        &mut self,
        index: usize,
        doing: &'static str,
        work: impl Future<Output = Result<Done, String>> + Send + 'static,
    ) {
        let browser = &mut self.browsers[index];
        if browser.loading.is_some() {
            return;
        }
        let id = ASKED.fetch_add(1, Ordering::Relaxed);
        (browser.loading, browser.error, browser.transfer) = (Some((id, doing)), None, None);
        let sender = self.sender.clone();
        browser.task = Some(tokio::spawn(async move {
            let _ = sender.send((0, Update::Files(index, id, Box::new(work.await))));
        }));
    }

    fn files_list(&mut self, index: usize, place: Place) {
        let agent_dir = self.host.agent_dir.clone();
        self.files_ask(index, "listing", async move {
            panes::folder(&agent_dir, place).await.map(Done::Listed)
        });
    }

    fn files_enter(&mut self, index: usize) {
        let browser = &self.browsers[index];
        if browser.loading.is_some() {
            return;
        }
        let Some(row) = browser.chosen() else { return };
        let place = match row.place.clone() {
            Ok(place) => place,
            Err(error) => {
                self.browsers[index].error = Some(error);
                return;
            }
        };
        if row.kind == "dir" || row.kind == "link" && matches!(place, Place::Node(_)) {
            self.files_list(index, place);
        } else if row.kind != "other" {
            match place {
                Place::Node(location) => self.node_fetch(location, Some(row.size)),
                Place::Here(path) => {
                    let (name, directory) = (row.name.clone(), self.host.agent_dir.clone());
                    self.files_ask(index, "opening", async move {
                        if tokio::fs::metadata(&path)
                            .await
                            .is_ok_and(|meta| meta.is_dir())
                        {
                            return panes::folder(&directory, Place::Here(path))
                                .await
                                .map(Done::Listed);
                        }
                        tokio::task::spawn_blocking(move || {
                            Done::Previewed(name, panes::preview_here(&path))
                        })
                        .await
                        .map_err(|error| error.to_string())
                    });
                }
            }
        }
    }

    fn files_copy_ask(&mut self, index: usize) {
        let browser = &self.browsers[index];
        if browser.chosen().is_none_or(|entry| entry.kind != "file") {
            self.notice = Some("Select a regular file to copy.".into());
            return;
        }
        let base = match &browser.place {
            Place::Here(path) => path.clone(),
            Place::Node(_) => self.host.cwd.clone(),
        };
        self.pick(
            "copy into which local folder · type any path",
            vec![render::home_relative(&base), "~".into()],
            "",
            |app, typed| app.files_copy(&typed),
        );
        if let Some(picker) = &mut self.picker {
            picker.free = Some(super::Folders { base, ..Default::default() });
        }
    }

    fn files_copy(&mut self, typed: &str) {
        let Some(index) = self.files_focused() else {
            return;
        };
        let browser = &self.browsers[index];
        let Some(entry) = browser.chosen() else {
            return;
        };
        let Ok(place) = entry.place.clone() else {
            return;
        };
        let base = match &browser.place {
            Place::Here(path) => path,
            Place::Node(_) => &self.host.cwd,
        };
        let Ok(Place::Here(folder)) = panes::place(None, base, typed, false) else {
            self.notice = Some("Copy needs a local folder.".into());
            return;
        };
        match place {
            Place::Node(location) => self.node_copy(index, location, entry.size, folder),
            Place::Here(path) => self.files_ask(index, "copying", async move {
                tokio::task::spawn_blocking(move || {
                    panes::copy_here(&path, &folder).map(Done::Copied)
                })
                .await
                .map_err(|error| error.to_string())?
            }),
        }
    }

    pub(super) fn files_done(&mut self, index: usize, id: u64, result: Result<Done, String>) {
        let browser = &mut self.browsers[index];
        if browser.closed || browser.loading.is_none_or(|(asked, _)| asked != id) {
            return;
        }
        (browser.loading, browser.task) = (None, None);
        match result {
            Ok(Done::Listed(folder)) => {
                if folder.place.display() != browser.place.display() {
                    (browser.filter, browser.selected, browser.top) = (String::new(), 0, 0);
                }
                (
                    browser.place,
                    browser.rows,
                    browser.truncated,
                    browser.preview,
                ) = (folder.place, folder.rows, folder.truncated, None);
            }
            Ok(Done::Previewed(name, preview)) => browser.preview = Some((name, preview, 0)),
            Ok(Done::Copied(to)) => self.notice = Some(format!("Copied to {}", to.display())),
            Err(error) => browser.error = Some(error),
        }
    }

    pub(super) fn files_move(&mut self, index: usize, rows: isize) {
        let browser = &mut self.browsers[index];
        let last = browser.shown().len().saturating_sub(1);
        match &mut browser.preview {
            Some((_, preview, top)) => {
                *top = top
                    .saturating_add_signed(rows)
                    .min(preview.markdown.lines().count().saturating_sub(1))
            }
            None => browser.selected = browser.selected.saturating_add_signed(rows).min(last),
        }
    }

    pub(super) fn files_key(&mut self, index: usize, action: &str, key: KeyEvent) -> bool {
        let page = self
            .pane_rects
            .get(self.focus)
            .map_or(10, |rect| rect.height.saturating_sub(2).max(1) as isize);
        let browser = &mut self.browsers[index];
        let previewing = browser.preview.is_some();
        let typed = match key.code {
            KeyCode::Char(character)
                if !key
                    .modifiers
                    .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
            {
                Some(character)
            }
            _ => None,
        };
        match action {
            "files-up" => self.files_move(index, -1),
            "files-down" => self.files_move(index, 1),
            "files-page-up" => self.files_move(index, -page),
            "files-page-down" => self.files_move(index, page),
            "files-back" if self.fetch_browser == Some(index) => self.node_cancel(),
            "files-parent" | "files-back" if previewing => browser.preview = None,
            "files-parent" if key.code == KeyCode::Backspace && !browser.filter.is_empty() => {
                browser.filter.pop();
                browser.selected = 0;
            }
            "files-back" if !browser.filter.is_empty() => browser.filter.clear(),
            "files-parent" => {
                if let Some(parent) = browser.place.parent() {
                    self.files_list(index, parent);
                }
            }
            "files-open" if !previewing => self.files_enter(index),
            "files-refresh" => {
                let place = browser.place.clone();
                self.files_list(index, place);
            }
            "files-copy" => self.files_copy_ask(index),
            "files-command" => {
                (browser.commanding, browser.draft) = (true, Editor::with("/".into()))
            }
            "" if !previewing && typed.is_some() => {
                browser.filter.extend(typed);
                browser.selected = 0;
            }
            _ => return false,
        }
        true
    }

    pub(super) fn draw_files(
        &mut self,
        frame: &mut ratatui::Frame,
        pane: usize,
        index: usize,
        inner: Rect,
    ) {
        let focused = pane == self.focus;
        let editing = focused && self.browsers[index].commanding;
        let ([header, mut body, _, editor], editor_rows, cursor) =
            Self::editor_layout(&self.browsers[index].draft, inner, editing, 0);
        self.body_rects.push(Rect::default());
        let browser = &mut self.browsers[index];
        let shown = browser.shown();
        let (node, path) = match &browser.place {
            Place::Here(path) => (
                String::new(),
                escaped(render::home_relative(path).as_bytes()),
            ),
            Place::Node(path) => (format!("{}:", path.node), path.path_display()),
        };
        let capped = if !browser.truncated {
            String::new()
        } else if matches!(browser.place, Place::Node(_)) {
            format!(" · cap {}", crate::costa::LIST_LIMIT)
        } else {
            " (the listing was cut short)".into()
        };
        let state = match (&browser.loading, &browser.preview) {
            (Some((_, doing)), _) => format!("{doing}…"),
            (None, Some((name, preview, _))) => {
                format!("{name} · {}", escaped(preview.note.as_bytes()))
            }
            _ => format!(
                "{} of {}{capped}{}",
                shown.len(),
                browser.rows.len(),
                if browser.filter.is_empty() {
                    String::new()
                } else {
                    format!(" · filter {}", escaped(browser.filter.as_bytes()))
                }
            ),
        };
        let room = usize::from(header.width)
            .saturating_sub(state.chars().count() + node.chars().count() + HEADER_TAIL)
            .max(1);
        let place = if path.chars().count() <= room {
            format!("{node}{path}")
        } else {
            format!(
                "{node}…{}",
                path.chars()
                    .skip(path.chars().count() + 1 - room)
                    .collect::<String>()
            )
        };
        let color = if focused { theme::ACCENT } else { theme::DIM };
        frame.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled(
                    format!("{}files · {place}", if focused { "▶ " } else { "  " }),
                    Style::new().fg(color).add_modifier(Modifier::BOLD),
                ),
                Span::styled(format!("  {state}"), Style::new().fg(theme::DIM)),
            ])),
            header,
        );
        if let Some(status) = browser.error.as_ref().or(browser.transfer.as_ref()) {
            let style = Style::new().fg(if browser.error.is_some() {
                theme::ERROR
            } else {
                theme::DIM
            });
            let height = (status
                .chars()
                .count()
                .div_ceil(usize::from(body.width.max(1))) as u16)
                .max(1)
                .min(body.height.min(3));
            frame.render_widget(
                Paragraph::new(escaped(status.as_bytes()))
                    .style(style)
                    .wrap(Wrap { trim: false }),
                Rect { height, ..body },
            );
            body.y += height;
            body.height -= height;
        }
        let height = usize::from(body.height);
        let mut top = browser.top;
        let mut rows = Vec::new();
        if let Some((_, preview, first)) = &browser.preview {
            rows.extend(
                preview
                    .markdown
                    .lines()
                    .skip(*first)
                    .take(height)
                    .map(|line| Line::raw(escaped(line.replace('\t', "    ").as_bytes()))),
            );
        } else {
            let selected = browser.selected.min(shown.len().saturating_sub(1));
            top = top.min(selected).max((selected + 1).saturating_sub(height));
            for (row, entry) in shown.iter().enumerate().skip(top).take(height) {
                let mark = match entry.kind.as_str() {
                    "dir" => "/",
                    "link" => "@",
                    "other" => "?",
                    _ => "",
                };
                let size = if entry.kind == "file" {
                    crate::tools::truncate::format_size(entry.size as usize)
                } else {
                    String::new()
                };
                let width = usize::from(body.width).saturating_sub(size.len() + 1);
                let mut style = Style::new().fg(if entry.kind == "dir" {
                    theme::ACCENT
                } else {
                    ratatui::style::Color::Reset
                });
                if row == selected {
                    style = style.add_modifier(if focused {
                        Modifier::REVERSED
                    } else {
                        Modifier::UNDERLINED
                    });
                }
                rows.push(Line::styled(
                    format!(
                        "{:<width$} {size}",
                        render::fit(&format!("{}{mark}", entry.name), width)
                    ),
                    style,
                ));
            }
            if shown.is_empty() && browser.loading.is_none() {
                rows.push(Line::styled("(nothing here)", Style::new().fg(theme::DIM)));
            }
        }
        browser.top = top;
        frame.render_widget(Paragraph::new(rows), body);
        if editing {
            self.draw_editor(frame, editor, &editor_rows, cursor);
        }
    }
}
