// The older command templates stay usable with released costa and with user-supplied commands.
use serde::Deserialize;
use std::{ffi::OsStr, path::Path, process::Stdio, time::Duration};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

pub const DEADLINE: Duration = Duration::from_secs(20);
// The old listing cap: 10,000 rows, with names and controls escaped in JSON. The bound on a
// session list (a catalogue) and on the node list, here or from another machine.
pub const LIST_REPLY: u64 = 16 * 1024 * 1024;

// A login shell finds piccosta on the other node; --json keeps a pre-remote piccosta from
// taking the request as a model prompt.
pub(super) fn session(agent_dir: &Path, node: &str) -> (Vec<String>, bool) {
    let custom = template(agent_dir, "remote.command");
    let configured = custom.is_some();
    let argv = custom.unwrap_or_else(|| {
        // A named install owns a different SSH suffix. Follow a symlink the way costa's
        // executable lookup does; an arbitrary wrapper can set remote.command explicitly.
        let binary = super::child::executable(agent_dir);
        let resolved = crate::proc::find_executable(std::ffi::OsStr::new(&binary))
            .and_then(|path| path.canonicalize().ok());
        let suffix = resolved
            .as_deref()
            .and_then(Path::file_name)
            .and_then(|name| name.to_str())
            .filter(|name| {
                name.strip_prefix("costa-").is_some_and(|word| {
                    !word.is_empty() && word.bytes().all(|ch| ch.is_ascii_lowercase())
                })
            })
            .unwrap_or("costa");
        vec![
            "ssh".into(),
            format!("{{node}}.{suffix}"),
            "sh -lc 'exec piccosta remote --json'".into(),
        ]
    });
    (substitute(&argv, &[("{node}", node)]), configured)
}

// The session selector only needs other nodes; the terminal lists also need this one's name.
pub async fn nodes(agent_dir: &Path) -> Result<Vec<String>, String> {
    catalog(agent_dir).await.map(|(_, other)| other)
}

pub async fn catalog(agent_dir: &Path) -> Result<(Option<String>, Vec<String>), String> {
    #[derive(Deserialize)]
    struct Node {
        name: String,
        #[serde(rename = "self", default)]
        this: bool,
    }
    let argv = user_command(
        agent_dir,
        "remote.nodes",
        &[&super::child::executable(agent_dir), "nodes", "--json"],
        &[],
    );
    let printed = tokio::time::timeout(DEADLINE, run(&argv, Vec::new(), LIST_REPLY))
        .await
        .unwrap_or_else(|_| Err("no answer".into()))?;
    let nodes: Vec<Node> = serde_json::from_slice(&printed).map_err(|error| error.to_string())?;
    let (here, other): (Vec<_>, Vec<_>) = nodes.into_iter().partition(|node| node.this);
    Ok((
        here.into_iter().next().map(|node| node.name),
        other.into_iter().map(|node| node.name).collect(),
    ))
}

// The old terminal carrier still attaches to the tmux session kept by costa. The node and name
// fill the user's `terminal.command` in place, each inside the word it's written in, so neither
// adds a word; and only a plain node and name are taken (terminals::kept_target), so neither
// becomes an option, nor shell syntax in a template that hands its words to a shell. Output:
// None for any other node or name.
pub fn terminal(agent_dir: &Path, node: &str, name: &str) -> Option<Vec<String>> {
    if !super::terminals::kept_target(node, name) {
        return None;
    }
    Some(template(agent_dir, "terminal.command").map_or_else(
        || super::terminals::kept_command(agent_dir, node, name),
        |argv| substitute(&argv, &[("{node}", node), ("{name}", name)]),
    ))
}

// Take executables only from the user's settings. Substitute each named placeholder once, so
// a value holding the name of another placeholder is still itself.
fn user_command(
    agent_dir: &Path,
    key: &str,
    default: &[&str],
    values: &[(&str, &str)],
) -> Vec<String> {
    let argv = template(agent_dir, key)
        .unwrap_or_else(|| default.iter().map(|word| word.to_string()).collect());
    substitute(&argv, values)
}

fn template(agent_dir: &Path, key: &str) -> Option<Vec<String>> {
    crate::config::Settings::load(agent_dir, None)
        .get(key)
        .and_then(|value| serde_json::from_value(value.clone()).ok())
        .filter(|words: &Vec<String>| !words.is_empty())
}

fn substitute(template: &[String], values: &[(&str, &str)]) -> Vec<String> {
    template
        .iter()
        .map(|word| {
            let (mut filled, mut rest) = (String::new(), word.as_str());
            while let Some(character) = rest.chars().next() {
                match values
                    .iter()
                    .find(|(placeholder, _)| rest.starts_with(placeholder))
                {
                    Some((placeholder, value)) => {
                        filled.push_str(value);
                        rest = &rest[placeholder.len()..];
                    }
                    None => {
                        filled.push(character);
                        rest = &rest[character.len_utf8()..];
                    }
                }
            }
            filled
        })
        .collect()
}

// Run one short request in its own process group: `input` on its stdin, written beside reading
// stdout and stderr, since a command that answers first mustn't make either pipe wait for the
// other. Output: what it printed, at most `bound` bytes; one that prints more is refused, and
// its group is ended as this returns. Its stderr is kept to MAX_ERROR for the error, the rest
// read and dropped. The caller bounds the time.
pub async fn run(
    argv: &[impl AsRef<OsStr>],
    input: Vec<u8>,
    bound: u64,
) -> Result<Vec<u8>, String> {
    let program = argv[0].as_ref().to_string_lossy().into_owned();
    let mut command = tokio::process::Command::new(&argv[0]);
    command
        .args(&argv[1..])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let (mut child, _group) =
        crate::proc::Group::spawn(&mut command).map_err(|error| format!("{program}: {error}"))?;
    let mut stdin = child.stdin.take().unwrap();
    tokio::spawn(async move {
        let _ = stdin.write_all(&input).await;
    });
    let (mut stdout, mut stderr) = (
        child.stdout.take().unwrap().take(bound + 1),
        child.stderr.take().unwrap(),
    );
    let (mut out, mut error) = (Vec::new(), Vec::new());
    {
        let mut drain = std::pin::pin!(async {
            let _ = (&mut stderr)
                .take(crate::proc::MAX_ERROR)
                .read_to_end(&mut error)
                .await;
            let _ = tokio::io::copy(&mut stderr, &mut tokio::io::sink()).await;
        });
        let mut read = std::pin::pin!(stdout.read_to_end(&mut out));
        let (mut read_done, mut drained) = (false, false);
        while !(read_done && drained) {
            tokio::select! {
                count = &mut read, if !read_done => {
                    if count.unwrap_or(0) as u64 > bound { return Err(format!("{program} printed more than the {bound} bytes such an answer may be")); }
                    read_done = true;
                }
                () = &mut drain, if !drained => drained = true,
            }
        }
    }
    let status = child.wait().await.map_err(|error| error.to_string())?;
    if status.success() {
        Ok(out)
    } else {
        Err(format!(
            "{program} {status}: {}",
            String::from_utf8_lossy(&error).trim()
        ))
    }
}
