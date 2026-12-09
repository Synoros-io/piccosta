// The terminal UI's state, kept so it comes back as it was: what each pane shows, how far it's scrolled
// and what's typed in it and not sent, their layout, which pane has focus, the sidebar's width
// and whether it shows, and the sessions open besides, until the user closes them. `piccosta -c` and
// /restart bring it back (the sessions themselves run on in the session host meanwhile).
//
// One file per terminal, written when it changes (at each agent scan, so a crash loses a couple
// of seconds at most) and as piccosta quits. Without a terminal identity, each UI gets its own
// file, never another UI's. /restart passes its file explicitly, even without a terminal.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

// Internal to /restart: its children ignore this unless started with --restore.
pub const RESTORE_FILE: &str = "PICCOSTA_TUI_STATE";

// The 30-day retention window. A daily mtime refresh keeps an unchanged live UI well inside
// it; pruning daily too avoids scanning every terminal's snapshots on each agent scan.
const SNAPSHOT_RETENTION: std::time::Duration = std::time::Duration::from_secs(30 * 24 * 60 * 60);
const SNAPSHOT_MAINTENANCE: std::time::Duration = std::time::Duration::from_secs(24 * 60 * 60);

#[derive(Default)]
pub struct Saved {
    text: Option<String>,
    refreshed: Option<std::time::Instant>,
    pruned: Option<std::time::Instant>,
}

pub fn file(agent_dir: &Path) -> PathBuf {
    use sha2::Digest;
    // A tmux pane survives its process (and even a replacement tty after SIGKILL).
    let terminal = std::env::var("TMUX").ok().zip(std::env::var("TMUX_PANE").ok())
        .map(|(server, pane)| format!("{}:{pane}", server.split(',').next().unwrap_or(&server)))
        .or_else(|| std::env::var("WT_SESSION").ok());
    #[cfg(unix)]
    let terminal = terminal.or_else(|| {
        let name = unsafe { libc::ttyname(libc::STDIN_FILENO) };
        (!name.is_null()).then(|| unsafe { std::ffi::CStr::from_ptr(name) }.to_string_lossy().into_owned())
    });
    let id = terminal.map_or_else(|| uuid::Uuid::new_v4().to_string(), |name| sha2::Sha256::digest(name.as_bytes()).iter().map(|byte| format!("{byte:02x}")).collect());
    agent_dir.join(format!("tui-state-{id}.json"))
}

#[derive(Serialize, Deserialize)]
pub struct State {
    pub panes: Vec<Kept>,
    pub focus: usize,
    pub sidebar: bool,
    #[serde(default = "sidebar_width")]
    pub sidebar_width: u16,
    #[serde(default = "pane_layout")]
    pub layout: super::PaneLayout,
    #[serde(default)]
    pub pane_sizes: super::PaneSizes,
    pub open: Vec<Kept>,
    // The machine each project's new sessions and terminals start on, where one was chosen
    // (remote.rs remote_next_machine): its folder as this machine names it, and the node (empty
    // for this machine).
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub machines: std::collections::BTreeMap<PathBuf, String>,
}

fn sidebar_width() -> u16 { super::SIDEBAR_WIDTH }
// Fresh and older snapshots share the grid default; an explicit /layout choice stays saved.
fn pane_layout() -> super::PaneLayout { super::PaneLayout::Grid }

// A session as it was left: its file (None for a new one never saved, which starts again in its
// directory), its directory, how far its pane was scrolled, and what was typed and not sent.
#[derive(Serialize, Deserialize, Default)]
pub struct Kept {
    pub session: Option<PathBuf>,
    // Missing means a session, so snapshots from before document panes keep their meaning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scratchpad: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scratch_host: Option<String>,
    // A terminal pane: its node (empty for a local /term shell) and its name there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terminal: Option<(String, String)>,
    // No kind means /term; a listed terminal keeps its own attach verb on restart.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terminal_kind: Option<crate::costa::terminals::Kind>,
    // A terminal pane's node is this machine (copies its program asks for aren't held).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub terminal_here: bool,
    // A files pane: its node (empty for this machine) and the folder's path there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub files: Option<(String, String)>,
    // A session on another node (remote.rs): the node and the session file's path there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote: Option<(String, String)>,
    #[serde(default)]
    pub title: String,
    pub cwd: PathBuf,
    #[serde(default)]
    pub scroll: usize,
    #[serde(default)]
    pub draft: String,
}

pub fn load(agent_dir: &Path, own: &Path, legacy: bool) -> Option<State> {
    // An older /restart didn't pass a private file. Read exactly what it saved, not another UI.
    // An existing own snapshot never falls back to another UI, even if it can't be read.
    // A new terminal must not inherit another terminal's panes just because its snapshot is
    // newest. Only explicit legacy restoration or this terminal's own identity can restore it.
    let path = if legacy { agent_dir.join("tui-state.json") } else { own.to_path_buf() };
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
}

impl Saved {
    // Write changed content whole, so a piccosta starting meanwhile never reads half of one.
    pub fn save(&mut self, path: &Path, text: &str) -> std::io::Result<()> {
        if self.text.as_deref() != Some(text) || !path.exists() {
            let partial = path.with_extension("json.partial");
            std::fs::write(&partial, text)?;
            std::fs::rename(partial, path)?;
            self.text = Some(text.to_string());
            self.refreshed = Some(std::time::Instant::now());
        } else if self.refreshed.is_none_or(|time| time.elapsed() >= SNAPSHOT_MAINTENANCE) {
            std::fs::File::options().write(true).open(path)?.set_modified(std::time::SystemTime::now())
                .map_err(|error| std::io::Error::new(error.kind(), format!("could not refresh UI snapshot: {error}")))?;
            self.refreshed = Some(std::time::Instant::now());
        }
        if self.pruned.is_some_and(|time| time.elapsed() < SNAPSHOT_MAINTENANCE) { return Ok(()); }
        // Never prune the newest recovery point or the old shared state. Check the age at removal,
        // not while listing: another UI may have restored and rewritten an old snapshot meanwhile.
        let files = path.parent().into_iter().flat_map(std::fs::read_dir).flatten().flatten();
        let mut snapshots: Vec<_> = files.filter_map(|entry| {
            let file = entry.path();
            let name = file.file_name()?.to_str()?;
            if !name.starts_with("tui-state-") || !name.ends_with(".json") { return None; }
            Some((entry.metadata().ok()?.modified().ok()?, file))
        }).collect();
        snapshots.sort_by_key(|(time, _)| std::cmp::Reverse(*time));
        for (_, file) in snapshots.into_iter().skip(1) {
            if file.metadata().and_then(|metadata| metadata.modified()).ok().and_then(|time| time.elapsed().ok()).is_some_and(|age| age >= SNAPSHOT_RETENTION) {
                let _ = std::fs::remove_file(file);
            }
        }
        self.pruned = Some(std::time::Instant::now());
        Ok(())
    }
}
