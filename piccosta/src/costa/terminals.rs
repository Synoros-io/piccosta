//! The two terminal inventories describe different tmux servers; never pass a personal name to `costa term`.
use super::{LIST_LIMIT, child, valid_node};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{collections::BTreeMap, path::Path};

// Match costa's kept-terminal limit, per kind per node; many panes can name the same session.
const PER_NODE: usize = 64;
const NAME_BYTES: usize = 64;
// The session inventory carries pane metadata too, which the sidebar doesn't keep.
const REPLY_BYTES: u64 = 16 * 1024 * 1024;
// The most `costa term read --json` may answer. costa refuses a history past 16 MiB of text
// (READ_BYTES in costa-fabric's src/term/read.rs); JSON writes each ESC as the six bytes
// `\u001b`, and every ESC tmux writes starts a sequence of at least three (`ESC [ m`), so the
// answer stays under three times the text, plus its few other fields.
const READ_REPLY: u64 = 3 * 16 * 1024 * 1024 + 4096;
// costa's words when a history is past its bound (costa-fabric src/term/read.rs).
const READ_TOO_LARGE: &str = "ask for fewer";

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Personal,
    Kept,
}

#[derive(Clone, PartialEq, Eq)]
pub struct Row {
    pub node: String,
    pub name: String,
    pub kind: Kind,
    // What the inventory says runs in it (the foreground program of its first listed pane) and
    // in which directory; empty when it doesn't say.
    pub command: String,
    pub cwd: String,
    // Listed as this machine's own (its real node name is still in `node`, for attach).
    pub here: bool,
}

// Empty key is this machine. Its rows still carry the real node name for attach.
pub type Rows = BTreeMap<String, Vec<Row>>;

fn node_name(node: &str) -> bool {
    node.len() <= NAME_BYTES && valid_node(node)
}

fn personal_name(name: &str) -> bool {
    !name.is_empty() && name.len() <= NAME_BYTES && !name.chars().any(char::is_control)
}

// Costa owns the grouped view and its lifetime. The session target is one argv word, not a
// shell template or a tmux command. Check names here too, since they can come from a saved pane.
pub(crate) fn attach(agent_dir: &Path, kind: Kind, node: &str, name: &str) -> Option<Vec<String>> {
    if !node_name(node) {
        return None;
    }
    match kind {
        Kind::Personal if personal_name(name) => Some(vec![
            child::executable(agent_dir),
            "session".into(),
            "attach".into(),
            format!("{node}/{name}"),
        ]),
        Kind::Kept if kept_name(name) => Some(kept_command(agent_dir, node, name)),
        _ => None,
    }
}

fn kept_name(name: &str) -> bool {
    name.len() <= NAME_BYTES
        && name.starts_with(|ch: char| ch.is_ascii_alphanumeric())
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"-_".contains(&byte))
}

// A node and a kept terminal's name that stay what they are wherever they're put: neither can
// read as an option, and neither holds a space, a quote or anything else a shell reads.
pub(super) fn kept_target(node: &str, name: &str) -> bool {
    node_name(node) && kept_name(name)
}

// The command that ends kept terminal `name` on `node` and what runs in it (`costa term close`).
pub fn close_command(agent_dir: &Path, node: &str, name: &str) -> Option<Vec<String>> {
    kept_target(node, name).then(|| {
        vec![
            child::executable(agent_dir),
            "term".into(),
            "close".into(),
            node.into(),
            name.into(),
        ]
    })
}

pub(crate) fn kept_command(agent_dir: &Path, node: &str, name: &str) -> Vec<String> {
    vec![
        child::executable(agent_dir),
        "term".into(),
        node.into(),
        name.into(),
    ]
}

// A kept terminal's history and screen, as `costa term read --json` gives it (costa-fabric's
// src/term/read.rs says what each field means); the fields piccosta doesn't use are left out.
#[derive(Deserialize)]
pub struct History {
    // A full-screen program has the screen: the wheel is its own.
    pub alternate_screen: bool,
    // The history then the screen, oldest first, each line ending in `\n`, colours kept.
    pub text: String,
}

// Why a history read failed, in one line for the person, and whether fewer lines could fit.
pub struct Unread {
    pub why: String,
    pub too_large: bool,
}

// Read kept terminal `name` on `node`: `lines` rows of history (0 is the screen alone) and the
// screen. Output: Err when the names aren't a kept terminal's, costa failed or didn't answer
// within START_WAIT, or the history was past its bound or ours (too_large).
pub async fn history(agent_dir: &Path, node: &str, name: &str, lines: u32) -> Result<History, Unread> {
    let unread = |why: String| Unread { too_large: why.contains(READ_TOO_LARGE) || why.contains("reply exceeds"), why };
    if !kept_target(node, name) {
        return Err(unread(format!("{name} on {node} isn't a kept terminal's name")));
    }
    let mut command = child::command(agent_dir, "term");
    command.args(["read", node, name, "--lines", &lines.to_string(), "--json"]);
    let printed = tokio::time::timeout(child::START_WAIT, child::output(command, READ_REPLY, "term read", None))
        .await
        .map_err(|_| unread("costa term read did not answer".into()))?
        .map_err(unread)?;
    serde_json::from_slice(&printed).map_err(|error| unread(format!("costa term read: {error}")))
}

// One inventory, as costa prints it. Output: Err with costa's words when it failed or didn't
// answer within START_WAIT (a node that is away).
async fn inventory<T: DeserializeOwned>(agent_dir: &Path, verb: &str, args: &[&str]) -> Result<T, String> {
    let mut command = child::command(agent_dir, verb);
    // Just like the far login, ask the default personal server, not a private socket
    // inherited from whatever tmux happens to be hosting piccosta.
    command
        .args(args)
        .env_remove("TMUX")
        .env_remove("TMUX_PANE");
    let printed = tokio::time::timeout(child::START_WAIT, child::output(command, REPLY_BYTES, verb, None))
        .await
        .map_err(|_| format!("costa {verb} did not answer"))??;
    serde_json::from_slice(&printed).map_err(|error| format!("costa {verb}: {error}"))
}

// One machine's terminals: the person's tmux sessions and the terminals costa keeps there,
// asked of that node alone, so a machine that is away holds up no other. Input: its node name,
// and whether it's this machine (whose tmux is read directly, not through a login). Output: its
// rows, personal ones first, then by name (tmux's own order moves as sessions are used); Err
// when neither inventory answered.
pub async fn list_node(agent_dir: &Path, node: &str, here: bool) -> Result<Vec<Row>, String> {
    #[derive(Deserialize)]
    struct Sessions {
        panes: Vec<Session>,
        #[serde(default)]
        errors: Vec<serde_json::Value>,
    }
    #[derive(Deserialize)]
    struct Session {
        node: String,
        session: String,
        #[serde(default)]
        command: String,
        #[serde(default)]
        cwd: String,
    }
    #[derive(Deserialize)]
    struct Kept {
        terminals: Vec<Terminal>,
    }
    #[derive(Deserialize)]
    struct Terminal {
        node: String,
        name: String,
        #[serde(default)]
        command: String,
        #[serde(default)]
        cwd: String,
    }
    if !node_name(node) {
        return Err(format!("{node} isn't a node name"));
    }
    let personal_args: &[&str] = if here { &["--json", "--local"] } else { &["--json", node] };
    let kept_args = ["ls", node, "--json"];
    let (personal, kept) = tokio::join!(
        inventory::<Sessions>(agent_dir, "sessions", personal_args),
        inventory::<Kept>(agent_dir, "term", &kept_args),
    );
    // The person's own sessions are what a name typed for /term is told apart by, so a node whose
    // list of them failed, or came with costa's errors, hasn't answered, whatever its kept
    // terminals did: until it has, `/term archbox t2` can't tell t2 from a new terminal.
    let personal = personal.and_then(|listed| match listed.errors.first() {
        Some(error) => Err(format!("costa sessions: {error}")),
        None => Ok(listed.panes),
    })?;
    let mut rows: Vec<Row> = Vec::new();
    let mut insert = |row: Row| {
        // A session with several panes is listed once, with its first pane's program.
        let same_kind = rows.iter().filter(|known| known.kind == row.kind).count();
        let listed = rows.iter().any(|known| (known.kind, &known.name) == (row.kind, &row.name));
        if same_kind < PER_NODE && !listed && row.node == node {
            rows.push(row);
        }
    };
    for pane in personal {
        if personal_name(&pane.session) {
            insert(Row { node: pane.node, name: pane.session, kind: Kind::Personal, command: pane.command, cwd: pane.cwd, here });
        }
    }
    for term in kept.map(|listed| listed.terminals).unwrap_or_default() {
        if kept_name(&term.name) {
            insert(Row { node: term.node, name: term.name, kind: Kind::Kept, command: term.command, cwd: term.cwd, here });
        }
    }
    rows.sort_by(|left, right| (left.kind, &left.name).cmp(&(right.kind, &right.name)));
    Ok(rows)
}

// Every machine's terminals, each asked at once on its own (list_node). Input: this machine's
// node name and the other nodes listed in the sidebar. Output: rows for this machine under the
// empty key, others under their node, a node that answered with none included (an empty list);
// a node that couldn't be asked has no entry, so its list is still to come.
pub async fn list(agent_dir: &Path, here: Option<&str>, nodes: &[String]) -> Rows {
    let asked = here.map(|here| (String::new(), here, true)).into_iter().chain(nodes.iter().filter(|node| Some(node.as_str()) != here).map(|node| (node.clone(), node.as_str(), false)));
    let listed = futures_util::future::join_all(asked.map(|(key, node, this)| async move { (key, list_node(agent_dir, node, this).await) })).await;
    let mut rows = Rows::new();
    let mut total = 0;
    for (key, found) in listed {
        let Ok(found) = found else { continue };
        let found: Vec<Row> = found.into_iter().take(LIST_LIMIT - total).collect();
        total += found.len();
        rows.insert(key, found);
    }
    rows
}
