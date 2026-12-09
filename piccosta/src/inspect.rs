// What a window asks of a session's whole file, done by the host the session is on (remote.rs
// "inspect"), so a window here and one on another machine ask the same thing: its prompts, for
// /rewind; its nth latest reply's text, for /copy (the window puts it on its own clipboard); the
// conversation as Markdown written into the session's directory there, for /export; its usage
// with the host's plans, for /usage and /cost; and its directory's working-tree changes, for /diff.

use crate::message::{AgentMessage, Content, TextOrBlocks};
use crate::session::{Session, SessionEntry};
use serde_json::{Value, json};
use std::path::Path;

// The most of a diff an answer carries, in lines and in bytes: a long one is cut, saying how much
// more there was. Under the window's bound on a short answer (attach/client.rs SHORT_REPLY, 1 MiB).
const DIFF_MAX_LINES: usize = 2000;
const DIFF_MAX_BYTES: usize = 512 * 1024;

// Answer `{"what": ...}` (above) for the session in `file`. Blocking: it reads the whole file.
pub fn inspect(agent_dir: &Path, file: &Path, request: &Value) -> Result<Value, String> {
    let read = || Session::read(file).map_err(|error| error.to_string());
    match request["what"].as_str().unwrap_or_default() {
        // Each prompt on the session's path, with the entry it follows: a copy ending there is the
        // session as it was before that prompt.
        "prompts" => {
            let session = read()?;
            let prompts: Vec<Value> = session.path_to_leaf().into_iter().filter_map(|entry| match entry {
                SessionEntry::Message { base, message: AgentMessage::User(user) } => Some(json!({"parentId": base.parent_id, "text": user.content.text()})),
                _ => None,
            }).collect();
            Ok(json!({"prompts": prompts}))
        }
        "reply" => {
            let nth = request["nth"].as_u64().unwrap_or(1).max(1) as usize;
            let messages = read()?.context().messages;
            let text = messages.iter().rev().filter_map(|message| match message {
                AgentMessage::Assistant(assistant) => Some(text_of(&assistant.content)),
                _ => None,
            }).filter(|text| !text.is_empty()).nth(nth - 1);
            Ok(json!({"reply": text}))
        }
        // To the file named, in the session's directory, else beside the work named after the
        // session; the default name is never written over, a name given is what was asked for.
        "export" => {
            let session = read()?;
            let cwd = Path::new(&session.header().cwd);
            let named = request["file"].as_str().filter(|name| !name.is_empty());
            let stem = file.file_stem().map_or("piccosta-session".to_string(), |stem| stem.to_string_lossy().into_owned());
            let path = named.map_or_else(|| cwd.join(format!("{stem}.md")), |name| cwd.join(name));
            if named.is_none() && path.exists() { return Err(format!("{} exists; /export <file> to write somewhere else", path.display())); }
            std::fs::write(&path, markdown(&session.context().messages)).map_err(|error| format!("Could not write {}: {error}", path.display()))?;
            Ok(json!({"wrote": path}))
        }
        "usage" => Ok(json!({"stats": crate::rpc::session_stats(&read()?), "plans": crate::scale::report(agent_dir)})),
        "diff" => diff(Path::new(&crate::session::index::header(file).map_err(|error| error.to_string())?.cwd)),
        other => Err(format!("nothing to inspect called \"{other}\"")),
    }
}

// The working tree's changes in `cwd`, as `git diff` shows them against HEAD (so staged changes
// show too; a repository with no commit yet has only the index), then the untracked files with
// their contents, as Codex's /diff shows them. Output: {"diff": text}, empty when nothing changed.
fn diff(cwd: &Path) -> Result<Value, String> {
    let git = |args: &[&str]| std::process::Command::new("git").arg("-C").arg(cwd).args(args).output();
    let has_head = git(&["rev-parse", "--verify", "--quiet", "HEAD"]).is_ok_and(|out| out.status.success());
    let changes = match git(if has_head { &["--no-pager", "diff", "--no-color", "HEAD"] } else { &["--no-pager", "diff", "--no-color"] }) {
        Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout).into_owned(),
        Ok(out) => return Err(String::from_utf8_lossy(&out.stderr).lines().next().unwrap_or("git diff failed").to_string()),
        Err(error) => return Err(format!("git: {error}")),
    };
    let untracked = git(&["ls-files", "--others", "--exclude-standard"]).map(|out| String::from_utf8_lossy(&out.stdout).into_owned()).unwrap_or_default();
    // diff --no-index exits 1 when the files differ, which they always do here.
    let mut lines: Vec<String> = changes.lines().map(str::to_string).collect();
    for path in untracked.lines() {
        let added = git(&["--no-pager", "diff", "--no-color", "--no-index", "--", crate::platform::NULL, path]).map(|out| String::from_utf8_lossy(&out.stdout).into_owned()).unwrap_or_default();
        lines.extend(added.lines().map(str::to_string));
    }
    let total = lines.len();
    let (mut text, mut kept) = (String::new(), 0);
    for line in lines.iter().take(DIFF_MAX_LINES) {
        if text.len() + line.len() + 1 > DIFF_MAX_BYTES { break; }
        text.push_str(line);
        text.push('\n');
        kept += 1;
    }
    if kept < total { text.push_str(&format!("… {} more lines\n", total - kept)); }
    Ok(json!({"diff": text}))
}

fn text_of(content: &[Content]) -> String {
    content.iter().filter_map(|block| if let Content::Text { text, .. } = block { Some(text.as_str()) } else { None }).collect::<Vec<_>>().join("")
}

// The conversation as Markdown: prompts, responses, each tool call and what it returned.
fn markdown(messages: &[AgentMessage]) -> String {
    let mut out = String::new();
    for message in messages {
        match message {
            AgentMessage::User(user) => out.push_str(&format!("## You\n\n{}\n\n", user.content.text())),
            AgentMessage::Assistant(assistant) => {
                out.push_str("## Assistant\n\n");
                for block in &assistant.content {
                    match block {
                        Content::Text { text, .. } => out.push_str(&format!("{text}\n\n")),
                        Content::ToolCall { name, arguments, .. } => out.push_str(&format!("`{name}` {}\n\n", Value::Object(arguments.clone()))),
                        _ => {}
                    }
                }
            }
            AgentMessage::ToolResult(result) => out.push_str(&format!("```\n{}\n```\n\n", TextOrBlocks::Blocks(result.content.clone()).text())),
            _ => {}
        }
    }
    out
}
