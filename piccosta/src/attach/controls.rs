// What a reader that asked for controls (attach request "controls": 1) may do to the session
// besides sending text and stopping: send pictures with a message, set its model, thinking level
// and name, compact it, close it and open it again. The server says it understands with one
// {"controls": {"version": 1}} frame at the start of the stream; a reader that never sees it
// talks to an older piccosta and offers none of this. The inputs, each answered in order like a
// send:
// - {"do": "send", "text", "images": [{"data": base64, "mimeType"}]}: a message with pictures;
// - {"do": "setting", "name": "model"|"thinking"|"name", "value"}: as the TUI's /model, /effort and
//   /rename. To whatever runs the session (runtime.rs "command"), which takes it after its turn
//   (a level at its next request); when nothing runs it, written into its file now, under its lock;
// - {"do": "compact", "focus"?}: to whatever runs it; compacting needs its model, so a session
//   nothing runs says so (it compacts on its own when its next run fills the context);
// - {"do": "close"} and {"do": "reopen"}: as the TUI's /close of a session and a message reopening
//   it. Close stops its run first, as a manager closes a lane;
// - {"do": "command", "name", "value"}: any other setting the runtime takes (runtime.rs Command:
//   fast, auto_compaction, auto_retry, team), the session host opening it when nothing runs it;
// - {"do": "take-back"}, {"do": "hurry"}, {"do": "jobs"}, {"do": "jobs-stop"}, {"do":
//   "stop-review"} and {"do": "answer", "id", "choice"}: asked of the runtime running it as they
//   are (runtime.rs), for a window's ctrl+t, send-now, /ps, /stop, esc while idle and its answer to
//   a question.

use crate::message::Content;
use crate::runtime::{self, Asked};
use crate::service::Caller;
use crate::session::SessionEntry;
use serde_json::{Value, json};
use std::path::Path;

pub const CONTROLS_VERSION: u64 = 1;
// The most pictures one message may carry; more are refused before any is decoded.
pub const MAX_IMAGES: usize = 4;
// The most one input line may be once controls are on: a message and its pictures in base64.
// MAX_IMAGES pictures at the size cap below, with room for the text.
pub const MAX_INPUT: u64 = MAX_IMAGES as u64 * MAX_IMAGE_BYTES * 4 / 3 + super::MAX_REQUEST;
// The largest picture a message may carry: Anthropic's API refuses images over 5 MB, the
// strictest of the providers piccosta sends to.
pub const MAX_IMAGE_BYTES: u64 = 5 * 1000 * 1000;
// The picture types every provider piccosta sends to reads.
pub const IMAGE_TYPES: [&str; 4] = ["image/png", "image/jpeg", "image/gif", "image/webp"];

// The pictures a send carries, checked: no more than MAX_IMAGES, each a known type, base64 that
// decodes, under the size cap. Output: Err saying what is wrong.
pub(super) fn images(asked: &Value) -> Result<Vec<Content>, String> {
    let Some(listed) = asked["images"].as_array() else { return Ok(Vec::new()) };
    if listed.len() > MAX_IMAGES {
        return Err(format!("a message takes at most {MAX_IMAGES} pictures, not {}", listed.len()));
    }
    listed
        .iter()
        .enumerate()
        .map(|(at, image)| {
            let (data, mime_type) = (image["data"].as_str().unwrap_or_default(), image["mimeType"].as_str().unwrap_or_default());
            if !IMAGE_TYPES.contains(&mime_type) {
                return Err(format!("picture {} isn't PNG, JPEG, GIF or WebP", at + 1));
            }
            let bytes = base64::Engine::decode(&base64::engine::general_purpose::STANDARD, data).map_err(|error| format!("picture {}: {error}", at + 1))?;
            if bytes.len() as u64 > MAX_IMAGE_BYTES {
                return Err(format!("picture {} is past the {} MB a model takes", at + 1, MAX_IMAGE_BYTES / 1_000_000));
            }
            Ok(Content::Image { data: data.into(), mime_type: mime_type.into() })
        })
        .collect()
}

// Answer one control input for the session in `file`; `args` is a person's window's command line
// (attach.rs send says why), for a command that opens the session. Output: the answer's value, or
// why not.
pub(crate) fn act(agent_dir: &Path, file: &Path, asked: &Value, caller: Caller, args: &[String]) -> Result<Value, String> {
    match asked["do"].as_str() {
        Some("setting") => setting(agent_dir, file, asked["name"].as_str().unwrap_or_default(), asked["value"].as_str().unwrap_or_default(), asked["remember"] == true),
        Some("compact") => {
            let focus = asked["focus"].as_str().filter(|focus| !focus.trim().is_empty());
            let when = when(file);
            opened(file, json!({"name": "compact", "value": focus}), caller, args).map(|()| json!({"compact": when}))
        }
        Some("command") => {
            let told = json!({"name": asked["name"], "value": asked["value"]});
            serde_json::from_value::<runtime::Command>(told.clone()).map_err(|error| error.to_string())?;
            let when = when(file);
            opened(file, told, caller, args).map(|()| json!({asked["name"].as_str().unwrap_or("command"): asked["value"], "when": when}))
        }
        Some(kind @ ("take-back" | "hurry" | "jobs" | "jobs-stop" | "answer" | "stop-review")) => match runtime::ask(file, json!({"do": kind, "id": asked["id"], "choice": asked["choice"]}), runtime::ASK_WAIT) {
            Asked::Nobody => Ok(json!({kind: "nothing runs it"})),
            Asked::Answered(reply) if reply["error"] == "no such request" => Err("the piccosta running it is older and doesn't take that; it does once it runs on this build".into()),
            Asked::Answered(reply) if reply["ok"] == true => Ok(json!({kind: reply})),
            _ => Err("the piccosta running it didn't answer".into()),
        },
        Some("close") => {
            if let Some(Err(error)) = runtime::end(file, "close") {
                return Err(error);
            }
            runtime::close_by_user(agent_dir, file)?;
            Ok(json!({"closed": true}))
        }
        Some("reopen") => {
            crate::session::set_closed(agent_dir, file, false);
            Ok(json!({"reopened": true}))
        }
        _ => Err("no such input".into()),
    }
}

// A command for the session's runtime, the session host opening the session first when nothing runs
// it (opening answers nothing by itself), with a person's window's `args`, as a message opens it: a
// runtime keeps the --yolo it opened with, so a /model before the first message would lose it.
// When a command given now takes hold, as the person's notice says it: after the turn the session
// is working on, else now. Asked before the command is given, since a compaction it starts counts
// as work too.
fn when(file: &Path) -> &'static str {
    if runtime::status(file).is_some_and(|status| status["working"] == true) { "after its current turn" } else { "now" }
}

fn opened(file: &Path, told: Value, caller: Caller, args: &[String]) -> Result<(), String> {
    if let Some(answer) = command(file, told.clone()) { return answer; }
    crate::service::open(file, None, args, caller)?;
    command(file, told).unwrap_or_else(|| Err("the session host opened it, and it ended again".into()))
}

// Ask the runtime running the session to take a command. Output: None when nothing runs it.
fn command(file: &Path, command: Value) -> Option<Result<(), String>> {
    match runtime::ask(file, json!({"do": "command", "command": command}), runtime::ASK_WAIT) {
        Asked::Nobody => None,
        Asked::Answered(reply) if reply["ok"] == true => Some(Ok(())),
        Asked::Answered(reply) => Some(Err(reply["error"].as_str().unwrap_or("the piccosta running it refused it").to_string())),
        Asked::Unread => Some(Err("the piccosta running it isn't taking requests (it's stopped, or stuck)".into())),
        // It has it whole and may still take it; saying so is all that's certain.
        Asked::Silent(_) => Some(Ok(())),
    }
}

// A model (provider/id or a bare id this node knows), a thinking level or a name. A level is
// clamped to what the session's model takes, as the runtime clamps it.
//
// With `remember` (a person picking it at a window), this host also keeps it: a model as the one
// its new sessions start on, a level as the one this session's model starts at in every session,
// "auto" forgetting that level so the model starts at the host's default (which the session is set
// to now).
fn setting(agent_dir: &Path, file: &Path, name: &str, value: &str, remember: bool) -> Result<Value, String> {
    let value = value.trim();
    if value.is_empty() {
        return Err(format!("no {name} given"));
    }
    let registry = || crate::model::ModelRegistry::load(&agent_dir.join("models.json"));
    let model = || crate::listing::model_of(agent_dir, file).ok_or_else(|| "its model isn't known here".to_string());
    // What the runtime is told: the model by its full name, so it opens on exactly that.
    let told = match name {
        "model" => {
            let registry = registry()?;
            let model = registry.resolve(value)?;
            if remember { crate::config::remember_model(agent_dir, &model.provider, &model.id)?; }
            format!("{}/{}", model.provider, model.id)
        }
        "thinking" if remember && value == "auto" => {
            crate::config::remember_thinking_level(agent_dir, &model()?, None)?;
            crate::config::Settings::load(agent_dir, None).default_thinking_level()
        }
        "thinking" if !crate::provider::THINKING_LEVELS.contains(&value) => return Err(format!("{value} isn't a thinking level")),
        "thinking" => {
            if remember { crate::config::remember_thinking_level(agent_dir, &model()?, Some(value))?; }
            value.to_string()
        }
        "name" => value.to_string(),
        other => return Err(format!("no setting \"{other}\"")),
    };
    // A runtime that starts between the two tries is asked on the second.
    for _ in 0..2 {
        let when = if name == "thinking" { "from its next request" } else { when(file) };
        if let Some(answer) = command(file, json!({"name": name, "value": told})) {
            return answer.map(|()| json!({name: told, "when": when}));
        }
        let written = runtime::when_idle(file, |session| -> Result<(), String> {
            let written = |result: std::io::Result<String>| result.map(drop).map_err(|error| error.to_string());
            let base = session.next_base();
            match name {
                "model" => {
                    let (provider, model_id) = told.split_once('/').map(|(provider, id)| (provider.to_string(), id.to_string())).unwrap_or_default();
                    written(session.append(SessionEntry::ModelChange { base, provider, model_id }))
                }
                "thinking" => {
                    // Clamped to the session's model when this node knows it, as the runtime would.
                    let (model, _) = session.state();
                    let level = model.and_then(|(provider, id)| registry().ok()?.resolve(&format!("{provider}/{id}")).ok().map(|model| crate::provider::clamp_thinking_level(model, &told).to_string())).unwrap_or(told.clone());
                    written(session.append(SessionEntry::ThinkingLevelChange { base, thinking_level: level }))
                }
                _ => written(session.append(SessionEntry::SessionInfo { base, name: Some(told.clone()) })),
            }
        })?;
        if let Some(result) = written {
            return result.map(|()| json!({name: told, "when": "now"}));
        }
    }
    Err("a run started and ended while this was set; try again".into())
}

// The models this node can run, for a picker: each by its full name with the thinking levels it
// takes, and the one a new session starts on (defaultModel). The same list as the TUI's /model.
pub fn models(agent_dir: &Path) -> Result<Value, String> {
    let registry = crate::model::ModelRegistry::load(&agent_dir.join("models.json"))?;
    let listed: Vec<Value> = registry
        .models()
        .iter()
        .map(|model| json!({"name": format!("{}/{}", model.provider, model.id), "levels": crate::provider::thinking_levels(model)}))
        .collect();
    let settings = crate::config::Settings::load(agent_dir, None);
    Ok(json!({"models": listed, "default": settings.default_model(), "defaultThinking": settings.default_thinking_level()}))
}
