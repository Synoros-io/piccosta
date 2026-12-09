use super::{App, Target, commands};
use crate::costa::{
    Location,
    panes::{Open, Output, Place, Reply},
};
use std::path::Path;

impl App {
    // The focused pane owns its node. In particular, a journal's mirror is never its working dir.
    pub(super) fn pane_place(&self) -> (Option<&str>, &Path) {
        match self.panes[self.focus].target {
            Target::Session(slot) => {
                let slot = &self.slots[slot];
                (
                    slot.remote.as_ref().map(|remote| remote.node.as_str()),
                    &slot.cwd,
                )
            }
            Target::Files(index) => match &self.browsers[index].place {
                Place::Here(path) => (None, path),
                Place::Node(location) => (Some(&location.node), location.path()),
            },
            Target::Scratchpad(board) => {
                (self.scratchpads[board].node(), &self.scratchpads[board].cwd)
            }
            Target::Terminal(index) => match self.terminals[index].node.as_str() {
                "" => (None, &self.host.cwd),
                node => (Some(node), Path::new("")),
            },
        }
    }

    pub(super) fn node_path(&mut self, argument: &str, fetch: bool) {
        let words = commands::words(argument);
        let (path, hex) = match words.as_slice() {
            [path] => (path, false),
            [flag, path] | [path, flag] if flag == "--path-hex" => (path, true),
            _ => {
                self.notice = Some(
                    if fetch {
                        "/node-open NODE:PATH [--path-hex]"
                    } else {
                        "/node-files NODE[:PATH] [--path-hex]"
                    }
                    .into(),
                );
                return;
            }
        };
        if fetch && path.split_once(':').is_none_or(|(_, path)| path.is_empty()) {
            self.notice = Some("/node-open needs NODE:PATH".into());
            return;
        }
        match Location::parse(path, hex) {
            Ok(location) if fetch => self.node_fetch(location, None),
            Ok(location) => self.files_node(location),
            Err(error) => self.notice = Some(error),
        }
    }

    pub(super) fn open_target(&mut self, argument: &str) {
        let words = commands::words(argument);
        let (text, hex) = match words.as_slice() {
            [] => return self.node_pipes(),
            [cancel] if cancel == "--cancel" => return self.node_cancel(),
            [close, id] if close == "--close" => return self.node_pipe_close(id.parse().ok()),
            [text] => (text, false),
            [flag, text] | [text, flag] if flag == "--path-hex" => (text, true),
            _ => {
                self.notice = Some("/open [PATH | URL | PORT | --cancel | --close ID]".into());
                return;
            }
        };
        let (node, cwd) = self.pane_place();
        let cwd = if node.is_none() && cwd.as_os_str().is_empty() {
            &self.host.cwd
        } else {
            cwd
        };
        match Open::parse(node, cwd, text, hex) {
            Ok(Open::Path(Place::Node(path), size)) => self.node_fetch(path, size),
            Ok(target) => self.notice = Some(self.node_services.start(target)),
            Err(error) => self.notice = Some(error),
        }
    }

    pub(super) fn node_fetch(&mut self, location: Location, size: Option<u64>) {
        if self.single {
            self.notice = Some("Node files need the full TUI.".into());
            return;
        }
        self.file_transfer(
            Open::Path(Place::Node(location), size),
            self.files_focused(),
        );
    }

    pub(super) fn node_copy(
        &mut self,
        index: usize,
        location: Location,
        size: u64,
        folder: std::path::PathBuf,
    ) {
        self.file_transfer(Open::Copy(location, size, folder), Some(index));
    }

    fn file_transfer(&mut self, target: Open, browser: Option<usize>) {
        if !self.node_services.fetching() {
            self.fetch_browser = browser;
        }
        self.notice = Some(self.node_services.start(target));
        if let Some(index) = browser {
            self.browsers[index].transfer = self.notice.clone();
        }
    }

    pub(super) fn node_cancel(&mut self) {
        self.notice = Some(self.node_services.cancel());
    }

    pub(super) fn node_browser(&mut self, argument: &str) {
        let words = commands::words(argument);
        let target = match words.as_slice() {
            [] => return self.node_pipes(),
            [close, id] if close == "close" => return self.node_pipe_close(id.parse().ok()),
            [node, port] if crate::costa::valid_node(node) => port
                .parse()
                .ok()
                .and_then(|port| Open::port(Some(node), port).ok())
                .ok_or("Use a node TCP port from 1 to 65535."),
            _ => Err("/node-browser [NODE PORT | close ID]"),
        };
        self.notice =
            Some(target.map_or_else(str::to_string, |target| self.node_services.start(target)));
    }

    fn node_pipe_close(&mut self, id: Option<u64>) {
        self.notice = Some(
            id.and_then(|id| self.node_services.close_pipe(id))
                .unwrap_or_else(|| {
                    "No browser pipe with that ID; /node-browser lists them.".into()
                }),
        );
    }

    fn node_pipes(&mut self) {
        let rows = self
            .node_services
            .pipes
            .iter()
            .map(|(id, pipe)| format!("{id}  {} → {}", pipe.target, pipe.state()))
            .collect::<Vec<_>>();
        if rows.is_empty() {
            self.notice = Some("No live browser pipes.".into());
            return;
        }
        self.pick(
            "node browser pipes · other local accounts can connect · choose one to close",
            rows,
            "",
            |app, row| {
                app.node_pipe_close(row.split_whitespace().next().and_then(|id| id.parse().ok()));
            },
        );
    }

    pub(super) fn node_reply(&mut self, reply: Reply) {
        if self.quit {
            return;
        }
        let browser = self.fetch_browser.filter(|_| {
            matches!(
                reply,
                Reply::Progress(..) | Reply::Fetched(..) | Reply::Copied(..)
            )
        });
        if matches!(reply, Reply::Fetched(..) | Reply::Copied(..)) {
            self.fetch_browser = None;
        }
        match self.node_services.reply(reply) {
            Output::Status(status) => {
                if let Some(index) = browser {
                    self.browsers[index].transfer = Some(status.clone());
                }
                self.notice = Some(crate::costa::escaped(status.as_bytes()));
            }
            Output::Preview(location, document) => {
                if let Some(index) = browser {
                    self.browsers[index].transfer = None;
                }
                let cwd = location
                    .parent()
                    .map(|dir| dir.path().into())
                    .unwrap_or_default();
                let label = location.display();
                self.scratch_document((location.node, cwd), label, document);
            }
            Output::Ignore => (),
        }
    }
}
