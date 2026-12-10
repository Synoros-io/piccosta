// Google Antigravity CLI (`agy`) headless stream-json bridge: the "agy-stream" provider.
//
// Runs unmodified `agy --input-format stream-json --output-format stream-json` as a persistent
// multi-turn child per piccosta session, using the user's own Antigravity subscription login.
// Each session owns a serialized `SessionSlot` (single-flight send/close/respawn fenced through
// full reap) and a durable `.agy.json` sidecar that commits `in_flight` BEFORE writing to stdin
// so interrupted turns are never silently resent.

use super::child::Child;
use super::{new_output, Request, StreamEvent};
use crate::clock;
use crate::message::{AssistantMessage, Content, Message, StopReason, TextOrBlocks, ToolResultMessage, Usage};
use crate::model::ProviderConfig;
use crate::session::{Session, SessionEntry};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;
use tokio::sync::{mpsc, Mutex as AsyncMutex};
use tokio::time::timeout;
use uuid::Uuid;

pub const API: &str = "agy-stream";
pub const SIDECAR_SUFFIX: &str = ".agy.json";
pub const HOOK_SUFFIX: &str = ".agy-hook.json";
pub const DEFAULT_COMPACT_AT: u64 = 320_000;
// Hard upper bound for agy-stream compaction/rotation so a global 500k compactAt for 1M native
// models never lets any agy model walk into agy's internal ~400k auto-wipe.
pub const MAX_SAFE_COMPACT_AT: u64 = 360_000;
pub const MCP_BRIDGE_ENV: &str = "PICCOSTA_MCP_BRIDGE";
pub const MCP_SESSION_ENV: &str = "PICCOSTA_SESSION_FILE";
pub const HOOK_FILE_ENV: &str = "PICCOSTA_AGY_HOOK_FILE";

const RECORD_VERSION: u32 = 1;
const MAX_FRAME_BYTES: usize = 8 * 1024 * 1024;
// Measured empirically on agy CLI (`transcript_full.jsonl`): agy hard-truncates any single user
// message at 192,000 UTF-8 bytes and any single PreInvocation `injectSteps` element at ~48 KiB
// (49,152 bytes), while accepting multiple `injectSteps` elements in one turn (verified 480 KB
// across 12 x 40 KB steps with zero truncation). Deliver system prompt, compaction seeds, and
// post-curate history via chunked `injectSteps` so `<USER_REQUEST>` carries only the user's turn.
const AGY_SAFE_PROMPT_BYTES: usize = 180_000;
const MAX_HOOK_STEP_BYTES: usize = 40_000;
const MAX_HOOK_MIGRATION_BYTES: usize = 1_200_000;
// Matches `compaction.rs` TOOL_RESULT_MAX_CHARS so giant tool outputs never crowd out turns.
const TOOL_RESULT_MAX_BYTES: usize = 2_000;
const MAX_MIGRATION_HISTORY_BYTES: usize = 128 * 1024;
const MAX_SEED_BYTES: usize = 512 * 1024;
const INTERRUPT_GRACE: Duration = Duration::from_secs(3);
const DEFAULT_CONTEXT_WINDOW: u64 = 1_000_000;
const DEFAULT_MAX_TOKENS: u64 = 65_536;
const EFFORTS: [&str; 5] = ["low", "medium", "high", "xhigh", "max"];
const STRIP_ENV: [&str; 6] = [
    "SSH_CONNECTION",
    "SSH_CLIENT",
    "SSH_TTY",
    "CLAUDECODE",
    "CLAUDE_CODE_ENTRYPOINT",
    "CLAUDE_CODE_SESSION_ID",
];

#[derive(Clone, Default)]
struct SessionEntrySlot {
    slot: Arc<AsyncMutex<SessionSlot>>,
    memory: Arc<Mutex<Record>>, // fileless sessions use the same acknowledgement and rotation protocol
    // Monotonic generation bumped synchronously on `close()`/`stop()` so a reopened runtime can
    // never reuse a retiring child and a delayed close task can never kill a newer replacement.
    generation: Arc<AtomicU64>,
}

// One serialized slot per piccosta session, retained across closes so a reopened runtime waits on
// the same mutex until the old child finishes reaping before spawning a replacement.
static SESSIONS: LazyLock<Mutex<HashMap<String, SessionEntrySlot>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
// Track background close tasks spawned from sync `close()`/`stop()` so `shutdown()` joins them.
static CLOSING: LazyLock<Mutex<Vec<tokio::task::JoinHandle<()>>>> =
    LazyLock::new(|| Mutex::new(Vec::new()));

struct LiveChild {
    child: Child,
    generation: u64,
    provider_key: String,
    conversation_id: String,
    model_id: String,
    effort: Option<String>,
    yolo: bool,
    cwd: PathBuf,
    hook_file: Option<PathBuf>,
}

#[derive(Default)]
struct SessionSlot {
    live: Option<LiveChild>,
}

impl SessionSlot {
    async fn close_live(&mut self) {
        if let Some(mut live) = self.live.take() {
            if let Some(path) = live.hook_file.take() {
                let _ = fs::remove_file(&path);
                let _ = fs::remove_file(hook_ack_file_for(&path));
            }
            let _ = live.child.close().await;
        }
    }

    async fn close_live_before(&mut self, target_gen: u64) {
        if self.live.as_ref().is_some_and(|l| l.generation < target_gen) {
            self.close_live().await;
        }
    }
}

fn slot_for(session_id: &str) -> SessionEntrySlot {
    let mut map = SESSIONS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    map.entry(session_id.to_string()).or_default().clone()
}

impl SessionEntrySlot {
    // Detach the fileless record under the map lock, together with the generation bump.
    // An old send or checkpoint can finish writing its copy, never the reopened session's.
    fn retire(&mut self) -> (Arc<AsyncMutex<SessionSlot>>, u64) {
        self.memory = Arc::default();
        (self.slot.clone(), self.generation.fetch_add(1, Ordering::AcqRel) + 1)
    }
}

pub fn sidecar(session_file: &Path) -> PathBuf {
    PathBuf::from(format!("{}{SIDECAR_SUFFIX}", session_file.display()))
}

pub fn hook_file_for(session_file: &Path) -> PathBuf {
    PathBuf::from(format!("{}{HOOK_SUFFIX}", session_file.display()))
}

pub fn hook_ack_file_for(hook_file: &Path) -> PathBuf {
    PathBuf::from(format!("{}.ack", hook_file.display()))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HookPayload {
    nonce: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    expected_conversation_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    expected_cwd: Option<String>,
    steps: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HookAck {
    nonce: String,
    conversation_id: String,
}

fn uses_real_agy(config: Option<&ProviderConfig>) -> bool {
    let (program, _) = base_command(config);
    program == "agy" || Path::new(&program).file_name().and_then(|n| n.to_str()) == Some("agy")
}

fn shell_quote(arg: &str) -> String {
    format!("'{}'", arg.replace('\'', "'\\''"))
}

fn canonical_cwd_string(path: &Path) -> String {
    fs::canonicalize(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .into_owned()
}

fn parse_single_shell_word(s: &str) -> Option<String> {
    if let Some(rest) = s.strip_prefix('\'') {
        let mut out = String::new();
        let mut rest = rest;
        loop {
            let quote = rest.find('\'')?;
            out.push_str(&rest[..quote]);
            rest = &rest[quote + 1..];
            if rest.is_empty() {
                return Some(out);
            }
            if let Some(after) = rest.strip_prefix("\\''") {
                out.push('\'');
                rest = after;
            } else {
                // Multiple quoted tokens (e.g. `'/opt/runner' '/opt/piccosta'`) or stray chars.
                return None;
            }
        }
    } else if s.is_empty()
        || s.chars().any(|c| {
            c.is_whitespace()
                || matches!(
                    c,
                    '\'' | '"' | ';' | '&' | '|' | '<' | '>' | '(' | ')' | '$' | '`' | '\\'
                        | '*' | '?' | '[' | ']' | '#' | '~' | '=' | '!' | '{' | '}'
                )
        })
    {
        None
    } else {
        Some(s.to_string())
    }
}

fn is_piccosta_hook_command(cmd: &str, current_command: &str) -> bool {
    if cmd == current_command {
        return true;
    }
    let Some(prefix) = cmd.strip_suffix(" agy-hook") else {
        return false;
    };
    let Some(exe) = parse_single_shell_word(prefix.trim()) else {
        return false;
    };
    Path::new(&exe).file_name().and_then(|n| n.to_str()) == Some("piccosta")
}

// Register piccosta's PreInvocation hook in `~/.gemini/config/hooks.json` (right beside
// `mcp_config.json`) under an exclusive lock, preserving any sibling hooks under `"piccosta"`
// and any unrelated groups. Standalone `agy` runs without `PICCOSTA_AGY_HOOK_FILE` and gets `{}`.
fn ensure_agy_hook_registered() -> bool {
    let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) else {
        return false;
    };
    let hooks_path = PathBuf::from(home).join(".gemini/config/hooks.json");
    let Some(parent) = hooks_path.parent() else {
        return false;
    };
    if fs::create_dir_all(parent).is_err() {
        return false;
    }
    let lock_path = parent.join(".hooks.json.lock");
    let Ok(lock_file) = OpenOptions::new().create(true).truncate(false).write(true).open(&lock_path) else {
        return false;
    };
    if lock_file.lock().is_err() {
        return false;
    }

    let exe = crate::proc::exe().unwrap_or_else(|_| PathBuf::from("piccosta"));
    let command = format!("{} agy-hook", shell_quote(&exe.to_string_lossy()));

    let mut root = match fs::read_to_string(&hooks_path) {
        Ok(raw) if !raw.trim().is_empty() => match serde_json::from_str::<Value>(&raw) {
            Ok(Value::Object(map)) => map,
            _ => return false,
        },
        Ok(_) => Map::new(),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Map::new(),
        Err(_) => return false,
    };

    let piccosta_group = match root.entry("piccosta".to_string()) {
        serde_json::map::Entry::Occupied(entry) => {
            if !entry.get().is_object() {
                return false;
            }
            entry.into_mut().as_object_mut().expect("object checked")
        }
        serde_json::map::Entry::Vacant(entry) => {
            entry.insert(Value::Object(Map::new())).as_object_mut().expect("object inserted")
        }
    };
    let pre_list = match piccosta_group.entry("PreInvocation".to_string()) {
        serde_json::map::Entry::Occupied(entry) => {
            if !entry.get().is_array() {
                return false;
            }
            entry.into_mut().as_array_mut().expect("array checked")
        }
        serde_json::map::Entry::Vacant(entry) => {
            entry.insert(Value::Array(Vec::new())).as_array_mut().expect("array inserted")
        }
    };

    let hook_entry = json!({
        "type": "command",
        "command": command,
        "timeout": 5
    });
    if let Some(existing) = pre_list.iter_mut().find(|item| {
        item.get("command")
            .and_then(Value::as_str)
            .is_some_and(|cmd| is_piccosta_hook_command(cmd, &command))
    }) {
        if existing.get("command").and_then(Value::as_str) == Some(command.as_str()) {
            return true;
        }
        *existing = hook_entry;
    } else {
        pre_list.push(hook_entry);
    }

    let Ok(bytes) = serde_json::to_vec_pretty(&Value::Object(root)) else {
        return false;
    };
    let tmp = hooks_path.with_extension(format!("json.tmp.{}", Uuid::now_v7()));
    let mut opts = OpenOptions::new();
    opts.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let write_ok = opts
        .open(&tmp)
        .and_then(|mut f| {
            f.write_all(&bytes)?;
            f.write_all(b"\n")?;
            f.sync_all()
        })
        .is_ok();
    if !write_ok {
        let _ = fs::remove_file(&tmp);
        return false;
    }
    if fs::rename(&tmp, &hooks_path).is_err() {
        let _ = fs::remove_file(&tmp);
        return false;
    }
    true
}

fn write_json_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Could not create hook dir: {e}"))?;
    }
    let tmp = path.with_extension(format!("tmp.{}", Uuid::now_v7()));
    let mut opts = OpenOptions::new();
    opts.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts
        .open(&tmp)
        .map_err(|e| format!("Could not create agy hook file: {e}"))?;
    if let Err(err) = file.write_all(bytes).and_then(|()| file.sync_all()) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("Could not write agy hook file: {err}"));
    }
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("Could not publish agy hook file: {err}"));
    }
    Ok(())
}

fn push_hook_chunks(steps: &mut Vec<String>, text: &str) {
    let mut rest = text;
    while !rest.is_empty() {
        if rest.len() <= MAX_HOOK_STEP_BYTES {
            steps.push(rest.to_string());
            break;
        }
        let end = rest.floor_char_boundary(MAX_HOOK_STEP_BYTES);
        let split = rest[..end]
            .rfind('\n')
            .filter(|&pos| pos >= MAX_HOOK_STEP_BYTES / 2)
            .map(|pos| pos + 1)
            .unwrap_or(end);
        let split = split.max(rest.ceil_char_boundary(1));
        steps.push(rest[..split].to_string());
        rest = &rest[split..];
    }
}

fn write_hook_payload(path: &Path, payload: &HookPayload) -> Result<(), String> {
    let bytes = serde_json::to_vec(payload).map_err(|e| e.to_string())?;
    write_json_atomic(path, &bytes)
}

fn hook_acked(ack_path: &Path, expected_nonce: &str, observed_conv: Option<&str>) -> bool {
    let Some(conv) = observed_conv.filter(|s| !s.is_empty()) else {
        return false;
    };
    let Ok(bytes) = fs::read(ack_path) else {
        return false;
    };
    let Ok(ack) = serde_json::from_slice::<HookAck>(&bytes) else {
        return false;
    };
    ack.nonce == expected_nonce && ack.conversation_id == conv
}

// Entry point for `piccosta agy-hook` (registered under PreInvocation in `~/.gemini/config/hooks.json`).
// Fails closed for standalone `agy`, follow-up invocations (`invocationNum != 0`), internal
// subagents (`conversationId != rootConversationId`), missing metadata, or cwd/conv mismatches.
// Writes the delivery ack ONLY AFTER stdout flush succeeds, proving agy actually received the steps.
pub fn run_hook() -> Result<(), String> {
    use std::io::Read as _;
    let Some(hook_path) = std::env::var_os(HOOK_FILE_ENV).filter(|v| !v.is_empty()) else {
        println!("{{}}");
        return Ok(());
    };
    let mut raw = String::new();
    let _ = io::stdin().read_to_string(&mut raw);
    let input: Value = serde_json::from_str(&raw).unwrap_or(Value::Null);
    if input.get("invocationNum").and_then(Value::as_u64) != Some(0) {
        println!("{{}}");
        return Ok(());
    }
    let conv_id = input.get("conversationId").and_then(Value::as_str).unwrap_or("");
    let root_conv_id = input.get("rootConversationId").and_then(Value::as_str).unwrap_or("");
    if conv_id.is_empty() || root_conv_id.is_empty() || conv_id != root_conv_id {
        println!("{{}}");
        return Ok(());
    }
    let path = PathBuf::from(hook_path);
    let Ok(bytes) = fs::read(&path) else {
        println!("{{}}");
        return Ok(());
    };
    let Ok(payload) = serde_json::from_slice::<HookPayload>(&bytes) else {
        println!("{{}}");
        return Ok(());
    };
    if let Some(expected) = payload.expected_conversation_id.as_deref().filter(|s| !s.is_empty())
        && conv_id != expected
    {
        println!("{{}}");
        return Ok(());
    }
    if let Some(expected_cwd) = payload.expected_cwd.as_deref().filter(|s| !s.is_empty()) {
        let Some(actual_cwd) = input.get("cwd").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
            println!("{{}}");
            return Ok(());
        };
        if canonical_cwd_string(Path::new(actual_cwd)) != expected_cwd {
            println!("{{}}");
            return Ok(());
        }
    }
    let inject_steps: Vec<Value> = payload
        .steps
        .into_iter()
        .filter(|s| !s.is_empty())
        .map(|s| json!({ "systemMessage": { "systemMessage": s } }))
        .collect();
    let out = if inject_steps.is_empty() {
        "{}".to_string()
    } else {
        json!({ "injectSteps": inject_steps }).to_string()
    };
    let mut stdout = io::stdout().lock();
    writeln!(stdout, "{out}").map_err(|e| e.to_string())?;
    stdout.flush().map_err(|e| e.to_string())?;
    if !payload.nonce.is_empty() {
        let ack = HookAck {
            nonce: payload.nonce,
            conversation_id: conv_id.to_string(),
        };
        if let Ok(ack_bytes) = serde_json::to_vec(&ack) {
            let _ = write_json_atomic(&hook_ack_file_for(&path), &ack_bytes);
        }
    }
    let _ = fs::remove_file(&path);
    Ok(())
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
struct InFlight {
    #[serde(default)]
    compacted: bool,
    #[serde(default)]
    harness_delivered: bool,
    #[serde(default)]
    verified_tools: bool,
    #[serde(default)]
    warm_summary_safe: bool,
    #[serde(default)]
    sent_tool_results_hash: String,
    turn_id: String,
    prints: Vec<String>,
    #[serde(default)]
    conversation_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct PendingRotation {
    compaction_id: String,
    prints: Vec<String>,
    #[serde(default)]
    tool_results_hash: String,
    #[serde(default)]
    warm_summary_safe: bool,
    seed: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct Record {
    version: u32,
    #[serde(default)]
    system_prompt_hash: String,
    #[serde(default)]
    provider_key: String,
    #[serde(default)]
    conversation_id: String,
    // Ordered canonical fingerprints of all acknowledged non-rejected User and non-request_not_sent
    // Assistant messages up through the last synced agy turn.
    #[serde(default)]
    prints: Vec<String>,
    // Hash of every projected `Message::ToolResult` at the last acknowledged checkpoint so
    // resume/recovery detects `ContextEdit`/pruning changes.
    #[serde(default)]
    tool_results_hash: String,
    // True ONLY when agy actually received the full conversation/tool outputs verbatim (no
    // migration omission/truncation, no clipped kept tool result or truncated seed, no legacy
    // unhashed sidecar) so warm `--conversation` compaction cannot miss local facts.
    #[serde(default)]
    warm_summary_safe: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    in_flight: Option<InFlight>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    seed: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pending_rotation: Option<PendingRotation>,
    #[serde(default)]
    compacted: bool,
    #[serde(default)]
    used: Option<u64>,
}

impl Default for Record {
    fn default() -> Self {
        Self {
            version: RECORD_VERSION,
            system_prompt_hash: String::new(),
            provider_key: String::new(),
            conversation_id: String::new(),
            prints: Vec::new(),
            tool_results_hash: String::new(),
            warm_summary_safe: false,
            in_flight: None,
            seed: None, pending_rotation: None, compacted: false, used: None,
        }
    }
}

// Distinguish a missing sidecar (new session) from corrupt JSON, unsupported version, or IO error.
fn load_record(session_file: Option<&Path>) -> Result<Record, String> {
    let Some(file) = session_file else {
        return Ok(Record::default());
    };
    let path = sidecar(file);
    let raw = match fs::read_to_string(&path) {
        Ok(raw) => raw,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(Record::default()),
        Err(err) => return Err(format!("Could not read agy sidecar {}: {err}", path.display())),
    };
    let record: Record = serde_json::from_str(&raw)
        .map_err(|err| format!("Corrupt agy sidecar {}: {err}", path.display()))?;
    if record.version != RECORD_VERSION {
        return Err(format!(
            "Unsupported agy sidecar version {} in {} (expected {RECORD_VERSION})",
            record.version,
            path.display()
        ));
    }
    Ok(record)
}

// Write sidecar atomically with private 0600 file permissions and fsync of file + parent dir,
// NEVER modifying permissions on an existing parent directory.
fn save_record(session_file: Option<&Path>, record: &Record) -> Result<(), String> {
    let Some(file) = session_file else {
        return Ok(());
    };
    let path = sidecar(file);
    let parent = path.parent().ok_or_else(|| format!("Invalid sidecar path {}", path.display()))?;
    if !parent.exists() {
        fs::create_dir_all(parent).map_err(|e| format!("Could not create sidecar dir: {e}"))?;
    }
    let tmp = PathBuf::from(format!("{}.{}.tmp", path.display(), Uuid::now_v7()));
    let bytes = serde_json::to_vec_pretty(record).map_err(|e| e.to_string())?;
    let write_res = (|| -> io::Result<()> {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut out = opts.open(&tmp)?;
        out.write_all(&bytes)?;
        out.sync_all()?;
        drop(out);
        fs::rename(&tmp, &path)?;
        #[cfg(unix)]
        {
            let dir = File::open(parent)?;
            dir.sync_all()?;
        }
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(format!("Could not save agy sidecar {}: {err}", path.display()));
    }
    Ok(())
}

// The disk record is authoritative when there is a journal. Otherwise keep it beside the child.
fn persist(memory: &Mutex<Record>, file: Option<&Path>, record: &Record) -> Result<(), String> {
    if file.is_none() {
        *memory.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = record.clone();
        return Ok(());
    }
    save_record(file, record)
}

fn load(memory: &Mutex<Record>, file: Option<&Path>) -> Result<Record, String> {
    if file.is_none() {
        return Ok(memory.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone());
    }
    let mut record = load_record(file)?;
    if let Some(pending) = record.pending_rotation.take() {
        let path = file.expect("disk record");
        let session = Session::read(path).map_err(|e| e.to_string())?;
        if matches!(session.entry(&pending.compaction_id), Some(SessionEntry::Compaction { .. })) {
            Session::sync_path(path).map_err(|e| e.to_string())?;
            record = pending.promote();
        }
        save_record(file, &record)?;
    }
    Ok(record)
}

impl PendingRotation {
    fn promote(self) -> Record {
        Record {
            prints: self.prints,
            tool_results_hash: self.tool_results_hash,
            warm_summary_safe: self.warm_summary_safe,
            seed: Some(self.seed),
            ..Record::default()
        }
    }
}

fn seed_transcript_complete(messages: &[Message]) -> bool {
    messages.iter().all(|msg| match msg {
        Message::System(_) => true,
        Message::User(user) => match &user.content {
            TextOrBlocks::Text(_) => true,
            TextOrBlocks::Blocks(blocks) => !blocks.iter().any(|b| matches!(b, Content::Image { .. })),
        },
        Message::Assistant(asst) => !asst.content.iter().any(|b| matches!(b, Content::Image { .. })),
        Message::ToolResult(res) => {
            !res.content.iter().any(|b| matches!(b, Content::Image { .. }))
                && res.content.iter().all(|b| match b {
                    Content::Text { text, .. } => text.len() <= TOOL_RESULT_MAX_BYTES,
                    _ => true,
                })
        }
    })
}

// Hold the stream slot across the journal append and fsync. Until both land the old record
// remains recoverable; once they land even a failed promotion rolls forward on the next open.
pub(crate) struct StagedRotation {
    slot: tokio::sync::OwnedMutexGuard<SessionSlot>,
    entry: SessionEntrySlot,
    file: Option<PathBuf>,
    old: Record,
    pending: PendingRotation,
}

pub(crate) async fn stage_rotate(session: &Session, compaction_id: String, messages: &[Message], seed: String) -> Result<StagedRotation, String> {
    let entry = slot_for(session.id());
    let slot = entry.slot.clone().lock_owned().await;
    let old = load(&entry.memory, session.file())?;
    let warm_summary_safe = !seed.ends_with("\n[checkpoint truncated]")
        && seed_transcript_complete(messages);
    let pending = PendingRotation {
        compaction_id,
        prints: canonical_history_prints(messages, &HashSet::new()),
        tool_results_hash: tool_results_hash(messages),
        warm_summary_safe,
        seed,
    };
    save_record(session.file(), &Record { pending_rotation: Some(pending.clone()), ..old.clone() })?;
    Ok(StagedRotation { slot, entry, file: session.file().map(Path::to_owned), old, pending })
}

impl StagedRotation {
    pub(crate) fn rollback(self) -> Result<(), String> { save_record(self.file.as_deref(), &self.old) }

    pub(crate) async fn commit(mut self) -> Result<(), String> {
        let generation = self.entry.generation.fetch_add(1, Ordering::AcqRel) + 1;
        self.slot.close_live_before(generation).await;
        persist(&self.entry.memory, self.file.as_deref(), &self.pending.promote())
    }
}

// Read at most one character past the preview, even for a multi-block paste.
fn user_preview<'a>(parts: impl Iterator<Item = &'a str>) -> String {
    const MAX_USER_CHARS: usize = 500;
    let mut chars = parts.flat_map(|part| std::iter::once('\n').chain(part.chars())).skip(1);
    let mut text: String = chars.by_ref().take(MAX_USER_CHARS).collect();
    if chars.next().is_some() { text.pop(); text.push('…'); }
    text
}

fn recent_users(session: &Session, excluded: &HashSet<i64>) -> Option<String> {
    let mut users: Vec<_> = session.path_to_leaf().into_iter().rev().filter_map(|entry| match entry {
        SessionEntry::Message { message: crate::message::AgentMessage::User(user), .. }
            if !user.is_notice() && user.timer.is_none() && !excluded.contains(&user.timestamp) => {
                let text = match &user.content {
                    TextOrBlocks::Text(text) => user_preview(std::iter::once(text.as_str())),
                    TextOrBlocks::Blocks(blocks) => user_preview(blocks.iter().filter_map(|block| match block {
                        Content::Text { text, .. } => Some(text.as_str()), _ => None,
                    })),
                };
                (!text.is_empty()).then(|| format!("[{}]\n{text}", user.origin.label()))
            }
        _ => None,
    }).take(6).collect();
    users.reverse();
    (!users.is_empty()).then(|| format!("### Recent user message previews\n{}", users.join("\n\n")))
}

// Hash the exact text we send, after applying the request's system section updates.
pub(super) fn system_prompt(request: &Request<'_>) -> (String, String) {
    let text = super::transcript::current_system_message(request.messages).as_ref().map(super::transcript::system_message_text).unwrap_or_default();
    let hash = hash_str(&text);
    (text, hash)
}

// Trusted harness instructions only (eligible for PreInvocation SYSTEM_MESSAGE). Never includes
// checkpoints, user previews, or tool outputs.
fn harness_header(request: &Request<'_>, system: &str) -> Option<String> {
    let mut parts = Vec::new();
    if !system.is_empty() {
        parts.push(format!("<piccosta_system_prompt>\n{system}\n</piccosta_system_prompt>"));
    }
    if let Some(file) = request.session_file {
        parts.push(format!("Immutable session log: {}", file.display()));
    }
    (!parts.is_empty()).then(|| parts.join("\n\n"))
}

pub(super) fn grounding(request: &Request<'_>, system: &str, seed: Option<&str>, after_compaction: bool, new_times: impl Iterator<Item = i64>) -> String {
    let mut parts = Vec::new();
    if let Some(header) = harness_header(request, system) {
        parts.push(header);
    }
    parts.extend(seed.map(str::to_owned));
    if after_compaction && let Some(session) = request.session_file.and_then(|file| Session::read(file).ok()) {
        parts.extend(recent_users(&session, &new_times.collect()));
    }
    parts.join("\n\n")
}

fn hash_str(input: &str) -> String {
    use std::fmt::Write as _;
    let digest = Sha256::digest(input.as_bytes());
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

fn provider_identity(provider: &str, config: Option<&ProviderConfig>) -> String {
    let (program, args) = base_command(config);
    let yolo_args: &[String] = config.map(|c| c.yolo_args.as_slice()).unwrap_or(&[]);
    hash_str(&json!({ "provider": provider, "program": program, "args": args, "yolo": yolo_args }).to_string())
}

fn user_text_and_check_attachments(user: &crate::message::UserMessage, allow_omit_images: bool) -> Result<String, String> {
    match &user.content {
        TextOrBlocks::Text(text) => Ok(text.clone()),
        TextOrBlocks::Blocks(blocks) => {
            let mut parts: Vec<&str> = Vec::new();
            for block in blocks {
                match block {
                    Content::Text { text, .. } => parts.push(text.as_str()),
                    Content::Image { .. } => {
                        if allow_omit_images {
                            parts.push("[image attachment omitted — unsupported in agy-stream]");
                        } else {
                            return Err("agy-stream does not support image attachments yet; reference the image file path in text or switch providers.".into());
                        }
                    }
                    _ => {}
                }
            }
            Ok(parts.join("\n"))
        }
    }
}

fn user_print(user: &crate::message::UserMessage) -> String {
    let text = match &user.content {
        TextOrBlocks::Text(t) => t.clone(),
        TextOrBlocks::Blocks(blocks) => blocks
            .iter()
            .filter_map(|b| match b {
                Content::Text { text, .. } => Some(text.as_str()),
                Content::Image { mime_type, data } => {
                    Some(if !mime_type.is_empty() || !data.is_empty() { "[image]" } else { "" })
                }
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n"),
    };
    let payload = json!({
        "role": "user",
        "ts": user.timestamp,
        "steer": user.steer_id,
        "text": text,
    });
    hash_str(&payload.to_string())
}

fn assistant_print(asst: &AssistantMessage) -> String {
    let text: String = asst
        .content
        .iter()
        .filter_map(|b| match b {
            Content::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    let calls: Vec<(&str, &str)> = asst
        .content
        .iter()
        .filter_map(|b| match b {
            Content::ToolCall { id, name, .. } => Some((id.as_str(), name.as_str())),
            _ => None,
        })
        .collect();
    let payload = json!({
        "role": "assistant",
        "api": asst.api,
        "provider": asst.provider,
        "ts": asst.timestamp,
        "stop": format!("{:?}", asst.stop_reason),
        "text": text,
        "calls": calls,
    });
    hash_str(&payload.to_string())
}

// Every user message in a contiguous user-only run immediately followed by a local
// `request_not_sent` Error assistant (e.g. a batched `[image, text]` turn rejected before send)
// was never delivered and must not wedge subsequent plain-text turns.
fn is_locally_rejected_user(messages: &[Message], idx: usize) -> bool {
    if !matches!(messages.get(idx), Some(Message::User(_))) {
        return false;
    }
    for next in &messages[idx + 1..] {
        match next {
            Message::System(_) | Message::User(_) => continue,
            Message::Assistant(asst) => return asst.request_not_sent && asst.stop_reason == StopReason::Error,
            Message::ToolResult(_) => return false,
        }
    }
    false
}

#[derive(Debug, Clone)]
enum HistoryItem<'a> {
    User { msg_index: usize, user: &'a crate::message::UserMessage, print: String },
    Assistant { msg_index: usize, print: String },
}

impl<'a> HistoryItem<'a> {
    fn print(&self) -> &str {
        match self {
            HistoryItem::User { print, .. } | HistoryItem::Assistant { print, .. } => print,
        }
    }
    fn msg_index(&self) -> usize {
        match self {
            HistoryItem::User { msg_index, .. } | HistoryItem::Assistant { msg_index, .. } => *msg_index,
        }
    }
}

fn canonical_history<'a>(messages: &'a [Message], protected_prints: &HashSet<&str>) -> Vec<HistoryItem<'a>> {
    let mut out = Vec::new();
    for (idx, msg) in messages.iter().enumerate() {
        match msg {
            Message::User(user) => {
                let print = user_print(user);
                if protected_prints.contains(print.as_str()) || !is_locally_rejected_user(messages, idx) {
                    out.push(HistoryItem::User {
                        msg_index: idx,
                        user,
                        print,
                    });
                }
            }
            Message::Assistant(asst) => {
                if !asst.request_not_sent {
                    out.push(HistoryItem::Assistant {
                        msg_index: idx,
                        print: assistant_print(asst),
                    });
                }
            }
            Message::System(_) | Message::ToolResult(_) => {}
        }
    }
    out
}

fn canonical_history_prints(messages: &[Message], protected_prints: &HashSet<&str>) -> Vec<String> {
    canonical_history(messages, protected_prints).into_iter().map(|item| item.print().to_string()).collect()
}

fn tool_results_hash(messages: &[Message]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"piccosta-agy-tool-results-v1\n");
    for msg in messages {
        if let Message::ToolResult(result) = msg {
            hasher.update(result.tool_call_id.as_bytes());
            hasher.update(b"\0");
            hasher.update(result.tool_name.as_bytes());
            hasher.update(b"\0");
            hasher.update([u8::from(result.is_error)]);
            for block in &result.content {
                match block {
                    Content::Text { text, .. } => {
                        hasher.update(b"T:");
                        hasher.update(text.as_bytes());
                        hasher.update(b"\0");
                    }
                    Content::Image { mime_type, data } => {
                        hasher.update(b"I:");
                        hasher.update(mime_type.as_bytes());
                        hasher.update(b":");
                        hasher.update(data.as_bytes());
                        hasher.update(b"\0");
                    }
                    _ => {}
                }
            }
            hasher.update(b"\n");
        }
    }
    use std::fmt::Write as _;
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

fn has_acknowledged_assistant_for_turn(messages: &[Message], user_msg_index: usize, turn_id: &str) -> bool {
    messages.iter().skip(user_msg_index + 1).any(|msg| match msg {
        Message::Assistant(asst) => {
            !asst.request_not_sent && asst.response_id.as_deref() == Some(turn_id)
        }
        _ => false,
    })
}

fn truncate_utf8_bytes(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    &text[..text.floor_char_boundary(max_bytes)]
}

fn format_message_for_seed(messages: &[Message], idx: usize, allow_omit_images: bool) -> Result<(Option<String>, bool), String> {
    match &messages[idx] {
        Message::System(_) => Ok((None, true)),
        Message::User(user) => {
            if is_locally_rejected_user(messages, idx) {
                return Ok((None, true));
            }
            let has_image = matches!(&user.content, TextOrBlocks::Blocks(blocks) if blocks.iter().any(|b| matches!(b, Content::Image { .. })));
            let text = user_text_and_check_attachments(user, allow_omit_images)?;
            Ok(((!text.is_empty()).then(|| format!("### User\n{text}")), !has_image))
        }
        Message::Assistant(asst) => {
            if asst.request_not_sent {
                return Ok((None, true));
            }
            let has_image = asst.content.iter().any(|b| matches!(b, Content::Image { .. }));
            let text: String = asst
                .content
                .iter()
                .filter_map(|b| match b {
                    Content::Text { text, .. } if !text.is_empty() => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n");
            let calls: Vec<String> = asst
                .content
                .iter()
                .filter_map(|b| match b {
                    Content::ToolCall { name, .. } => Some(name.clone()),
                    _ => None,
                })
                .collect();
            if text.is_empty() && calls.is_empty() {
                return Ok((None, !has_image));
            }
            let mut out = String::from("### Assistant\n");
            if !text.is_empty() {
                out.push_str(&text);
                out.push('\n');
            }
            if !calls.is_empty() {
                out.push_str(&format!("[called tools: {}]\n", calls.join(", ")));
            }
            Ok((Some(out.trim_end().to_string()), !has_image))
        }
        Message::ToolResult(res) => {
            let has_non_text = res.content.iter().any(|b| !matches!(b, Content::Text { .. }));
            let body: String = res
                .content
                .iter()
                .filter_map(|b| match b {
                    Content::Text { text, .. } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n");
            if body.is_empty() {
                return Ok((None, !has_non_text));
            }
            let truncated = body.len() > TOOL_RESULT_MAX_BYTES;
            let preview = if truncated {
                let cut = truncate_utf8_bytes(&body, TOOL_RESULT_MAX_BYTES);
                format!("{cut}... [{} bytes truncated]", body.len() - cut.len())
            } else {
                body
            };
            Ok((
                Some(format!("### Tool result ({})\n{preview}", res.tool_name)),
                !has_non_text && !truncated,
            ))
        }
    }
}

// Render ONLY the active unsent user message(s) at the tail of a fresh conversation.
fn render_live_tail(messages: &[Message], live_tail_start_idx: usize) -> Result<String, String> {
    let mut parts = Vec::new();
    for idx in live_tail_start_idx..messages.len() {
        if let Message::User(user) = &messages[idx] {
            if is_locally_rejected_user(messages, idx) {
                continue;
            }
            let text = user_text_and_check_attachments(user, false)?;
            if !text.is_empty() {
                parts.push(text);
            }
        }
    }
    Ok(parts.join("\n\n"))
}

// Render historical turns in `range_start..live_tail_start_idx` within `max_bytes`, keeping any
// leading compaction summary plus the most recent turns working backwards from the live tail so
// recent context is never lost when migrating a long session into a fresh agy conversation.
// Returns `(rendered_history, complete)` where `complete` is true ONLY when every entry in the
// range was delivered verbatim with zero omission and zero truncation.
fn render_migration_history_inner(messages: &[Message], range_start: usize, live_tail_start_idx: usize, max_bytes: usize) -> Result<(Option<String>, bool, bool), String> {
    if range_start >= live_tail_start_idx {
        return Ok((None, true, true));
    }
    let mut entries = Vec::new();
    let mut all_entries_complete = true;
    for idx in range_start..live_tail_start_idx {
        let (entry, entry_complete) = format_message_for_seed(messages, idx, true)?;
        all_entries_complete &= entry_complete;
        if let Some(entry) = entry {
            entries.push(entry);
        }
    }
    if entries.is_empty() {
        return Ok((None, all_entries_complete, true));
    }
    if max_bytes < 256 {
        return Ok((None, false, false));
    }
    const INTRO: &str = "[Continuing a piccosta session in a fresh agy conversation. Earlier conversation history follows; continue seamlessly from the user's message.]";
    let mut budget = max_bytes.saturating_sub(INTRO.len() + 4);
    let mut leading_pinned: Vec<String> = Vec::new();
    let mut summary_truncated = false;
    let mut pin_budget = (budget / 2).min(48_000);
    const CONDENSED_ACK: &str = "Acknowledged. Continuing from the condensed state above.";
    let is_pinned_chapter = |item: &str| -> bool {
        let body = item
            .strip_prefix("### User\n")
            .or_else(|| item.strip_prefix("### Assistant\n"))
            .unwrap_or(item)
            .trim_start();
        body.starts_with(crate::message::COMPACTION_SUMMARY_PREFIX)
            || body.starts_with("[condensed ")
    };
    let is_condensed_ack = |item: &str| -> bool {
        item.strip_prefix("### Assistant\n").is_some_and(|b| b.trim() == CONDENSED_ACK)
    };
    // Pin EVERY summary / `[condensed ...]` chapter across the history (by prefix-anchored match,
    // never substring matching inside ordinary prose, and without stopping at intervening turns)
    // while dropping synthetic condensed-span ack lines and preserving remaining turns as tail.
    let mut tail_vec: Vec<String> = Vec::with_capacity(entries.len());
    let mut prev_was_pinned = false;
    for item in &entries {
        if prev_was_pinned && is_condensed_ack(item) {
            prev_was_pinned = false;
            continue;
        }
        if is_pinned_chapter(item) {
            prev_was_pinned = true;
            if pin_budget >= 256 {
                let kept = if item.len() > pin_budget {
                    summary_truncated = true;
                    let cut = truncate_utf8_bytes(item, pin_budget.saturating_sub(32));
                    format!("{cut}\n[earlier summary truncated]")
                } else {
                    item.clone()
                };
                let used_pin = kept.len() + 2;
                pin_budget = pin_budget.saturating_sub(used_pin);
                budget = budget.saturating_sub(used_pin);
                leading_pinned.push(kept);
            } else {
                summary_truncated = true;
            }
            continue;
        }
        prev_was_pinned = false;
        tail_vec.push(item.clone());
    }
    let tail_entries = &tail_vec[..];
    let mut kept_rev: Vec<String> = Vec::new();
    let mut used = 0usize;
    let mut omitted = 0usize;
    let mut tail_truncated = false;
    for entry in tail_entries.iter().rev() {
        let need = entry.len() + 2;
        if used + need + 160 <= budget {
            used += need;
            kept_rev.push(entry.clone());
        } else if kept_rev.is_empty() && budget > 256 {
            tail_truncated = true;
            let cut = truncate_utf8_bytes(entry, budget.saturating_sub(160));
            kept_rev.push(format!("{cut}\n[truncated]"));
            omitted = tail_entries.len().saturating_sub(1);
            break;
        } else {
            omitted = tail_entries.len() - kept_rev.len();
            break;
        }
    }
    kept_rev.reverse();
    // When earlier turns had to be omitted to fit the migration budget, never silently drop the
    // user's own messages from that span (standing rules and constraints given after the last
    // compaction summary live there). Preserve them in chronological order using any spare room,
    // trimming only the oldest non-user entries at the start of `kept_rev` if needed.
    let mut preserved_users: Option<String> = None;
    if omitted > 0 {
        const USER_HEADER: &str = "### Earlier user messages preserved verbatim (from omitted span)";
        let user_cap = (budget / 5).min(24_000);
        let mut user_lines: Vec<String> = Vec::new();
        let mut user_bytes = USER_HEADER.len() + 2;
        for entry in &tail_entries[..omitted] {
            let recovered = entry
                .strip_prefix("### User\n")
                .or_else(|| entry.contains("[condensed ").then(|| entry.strip_prefix("### Assistant\n").unwrap_or(entry.as_str())));
            if let Some(body) = recovered {
                let body = body.trim();
                if body.is_empty() { continue; }
                let clipped = if body.len() > 1_200 {
                    format!("{}...", truncate_utf8_bytes(body, 1_200))
                } else {
                    body.to_string()
                };
                let line = format!("- {clipped}");
                if user_bytes + line.len() + 1 > user_cap {
                    // Keep the newest user messages if the omitted span alone exceeds user_cap.
                    while !user_lines.is_empty() && user_bytes + line.len() + 1 > user_cap {
                        user_bytes = user_bytes.saturating_sub(user_lines.remove(0).len() + 1);
                    }
                }
                if user_bytes + line.len() + 1 <= user_cap {
                    user_bytes += line.len() + 1;
                    user_lines.push(line);
                }
            }
        }
        if !user_lines.is_empty() {
            let block = format!("{USER_HEADER}\n{}", user_lines.join("\n"));
            let need = block.len() + 2;
            while used + need + 160 > budget && kept_rev.len() > 1 {
                let dropped = kept_rev.remove(0);
                used = used.saturating_sub(dropped.len() + 2);
                omitted += 1;
            }
            if used + need + 160 <= budget {
                preserved_users = Some(block);
            }
        }
    }
    let mut parts = vec![INTRO.to_string()];
    parts.extend(leading_pinned);
    if let Some(users) = preserved_users {
        parts.push(users);
    }
    if omitted > 0 {
        parts.push(format!(
            "[... {omitted} earlier entries omitted; full history is in the immutable session log ...]"
        ));
    }
    parts.extend(kept_rev);
    let no_omissions = omitted == 0 && !summary_truncated && !tail_truncated;
    Ok((Some(parts.join("\n\n")), all_entries_complete && no_omissions, no_omissions))
}

fn render_migration_history(messages: &[Message], range_start: usize, live_tail_start_idx: usize, max_bytes: usize) -> Result<(Option<String>, bool), String> {
    let (rendered, complete, _) = render_migration_history_inner(messages, range_start, live_tail_start_idx, max_bytes)?;
    Ok((rendered, complete))
}

// Whether a post-prune transcript fits cleanly into a fresh agy conversation seed without
// omitting any turns. Tier 1 `curate` uses this in-memory check before committing edits on agy.
// Clear the agy conversation binding after Tier 1 `curate` commits `ContextEdit` entries so the
// next live turn rotates cleanly into a fresh agy conversation carrying the curated transcript.
pub(crate) async fn invalidate_after_prune(session: &Session) -> Result<(), String> {
    let entry = slot_for(session.id());
    let mut slot = entry.slot.lock().await;
    slot.close_live().await;
    let mut record = load(&entry.memory, session.file()).unwrap_or_default();
    record.conversation_id.clear();
    record.prints.clear();
    record.tool_results_hash.clear();
    record.warm_summary_safe = false;
    record.used = None;
    record.system_prompt_hash.clear();
    record.compacted = false;
    record.seed = None;
    record.pending_rotation = None;
    record.in_flight = None;
    persist(&entry.memory, session.file(), &record)
}

fn base_command(config: Option<&ProviderConfig>) -> (String, Vec<String>) {
    if let Some(cmd) = config.map(|c| &c.command).filter(|c| !c.is_empty()) {
        (cmd[0].clone(), cmd[1..].to_vec())
    } else {
        ("agy".into(), Vec::new())
    }
}

fn split_slug_effort(slug: &str) -> (&str, Option<&str>) {
    for effort in EFFORTS {
        if let Some(base) = slug.strip_suffix(&format!("-{effort}"))
            && !base.is_empty()
        {
            return (base, Some(effort));
        }
    }
    (slug, None)
}

fn strip_ansi(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            if chars.peek() == Some(&'[') {
                let _ = chars.next();
                while let Some(n) = chars.next() {
                    if n.is_ascii_alphabetic() || n == 'm' {
                        break;
                    }
                }
            }
        } else if c != '\r' {
            out.push(c);
        }
    }
    out
}

// Parse `agy models` stdout into normalized piccosta model definitions, applying
// `config.accepts_model(&exact_slug)` BEFORE normalizing into base slug + effort map.
pub fn parse_offered_models(stdout: &str, config: &ProviderConfig) -> Result<Vec<Value>, String> {
    let mut order: Vec<String> = Vec::new();
    let mut names: HashMap<String, String> = HashMap::new();
    let mut efforts: HashMap<String, Vec<String>> = HashMap::new();
    let mut has_plain: HashSet<String> = HashSet::new();

    for raw_line in stdout.lines() {
        // Spinner redraws overwrite the same terminal line with `\r`; keep only the final segment.
        let segment = raw_line.rsplit('\r').find(|s| !s.trim().is_empty()).unwrap_or("");
        let cleaned = strip_ansi(segment);
        let line = cleaned.trim();
        if line.is_empty() || line.starts_with("Fetching") || line.contains("Fetching available models") {
            continue;
        }
        let mut parts = line.splitn(2, |c: char| c.is_whitespace());
        let Some(slug) = parts.next().filter(|s| !s.is_empty()) else { continue };
        if !slug.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')) {
            continue;
        }
        let display = parts.next().map(str::trim).unwrap_or(slug);
        if !config.accepts_model(slug)? {
            continue;
        }
        let (base, effort) = split_slug_effort(slug);
        if !efforts.contains_key(base) && !has_plain.contains(base) {
            order.push(base.to_string());
        }
        if let Some(effort) = effort {
            let entry = efforts.entry(base.to_string()).or_default();
            if !entry.iter().any(|e| e == effort) {
                entry.push(effort.to_string());
            }
            names.entry(base.to_string()).or_insert_with(|| {
                if let Some(pos) = display.rfind(" (") && display.ends_with(')') {
                    display[..pos].trim().to_string()
                } else {
                    display.to_string()
                }
            });
        } else {
            has_plain.insert(base.to_string());
            names.entry(base.to_string()).or_insert_with(|| display.to_string());
        }
    }

    let mut out = Vec::with_capacity(order.len());
    for base in order {
        let display = names.remove(&base).unwrap_or_else(|| base.clone());
        let supported_efforts = efforts.remove(&base).unwrap_or_default();
        let reasoning = !supported_efforts.is_empty();
        let mut model = json!({
            "id": base,
            "name": display,
            "api": API,
            "reasoning": reasoning,
            "input": ["text"],
            "contextWindow": DEFAULT_CONTEXT_WINDOW,
            "maxTokens": DEFAULT_MAX_TOKENS,
            "interactiveOnly": config.interactive_only,
            "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
        });
        if reasoning {
            let mut map = Map::new();
            for level in super::THINKING_LEVELS {
                if supported_efforts.iter().any(|e| e == level) {
                    map.insert(level.to_string(), Value::String(level.to_string()));
                } else {
                    map.insert(level.to_string(), Value::Null);
                }
            }
            model["thinkingLevelMap"] = Value::Object(map);
        }
        out.push(model);
    }
    Ok(out)
}

pub async fn offered_models(config: &ProviderConfig) -> Result<Vec<Value>, String> {
    let (program, base_args) = base_command(Some(config));
    let mut cmd = tokio::process::Command::new(&program);
    cmd.args(&base_args).arg("models");
    for var in STRIP_ENV {
        cmd.env_remove(var);
    }
    cmd.env_remove(MCP_BRIDGE_ENV);
    cmd.env_remove(MCP_SESSION_ENV);
    let output = cmd
        .output()
        .await
        .map_err(|e| format!("Could not run {program} models: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("{program} models failed ({}): {}", output.status, stderr.trim()));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_offered_models(&stdout, config)
}

fn effective_effort(request: &Request<'_>) -> Option<String> {
    if !request.model.reasoning {
        return None;
    }
    let clamped = super::clamp_thinking_level(request.model, request.thinking_level);
    if clamped == "off" {
        return None;
    }
    request
        .model
        .provider_thinking_level(clamped)
        .or_else(|| Some(clamped.to_string()))
}

fn check_dispatch_filter(request: &Request<'_>, effort: Option<&str>) -> Result<(), String> {
    let Some(config) = request.provider_config else {
        return Ok(());
    };
    let variant = match effort {
        Some(e) => format!("{}-{e}", request.model.id),
        None => request.model.id.clone(),
    };
    if !config.accepts_model(&variant)? {
        return Err(format!("Model variant `{variant}` is excluded by provider modelFilter."));
    }
    Ok(())
}

enum Conversation<'a> { Live(Option<&'a str>), Summary(Option<&'a str>) }

fn validate_summary_args(config: Option<&ProviderConfig>) -> Result<(), String> {
    let (_, base_args) = base_command(config);
    // Never inherit provider arguments here: they can select a conversation, an agent or
    // permission overrides. Refuse wrappers with arguments rather than guess their semantics.
    if base_args.iter().any(|arg| !matches!(arg.as_str(), "-p" | "-p=" | "--print" | "--print=")) {
        return Err("Isolated agy compaction requires a provider executable without custom arguments".into());
    }
    Ok(())
}

fn spawn_agy_child(
    request: &Request<'_>,
    conversation: Conversation<'_>,
    effort: Option<&str>,
    hook_file: Option<&Path>,
) -> Result<Child, String> {
    let (program, base_args) = base_command(request.provider_config);
    let mut cmd = Command::new(&program);
    let isolated = matches!(conversation, Conversation::Summary(_));
    let warm_isolated = matches!(conversation, Conversation::Summary(Some(_)));
    if isolated {
        validate_summary_args(request.provider_config)?;
        const DENY_ALL_TOOLS: &str = r#"{"permissions":{"deny":["command(*)","unsandboxed(*)","write_file(*)","read_file(*)","read_url(*)","execute_url(*)","mcp(*)"]}}"#;
        if warm_isolated {
            // Warm `--conversation <old_id>` maintenance: match the live conversation's exact mode
            // (no `-p=`, `--mode plan`, or `--sandbox`, all of which alter agy's system prompt and
            // bust 100% of the prompt cache — empirically verified 0% -> 88%+ on gemini-4-hydrogen),
            // while denying every tool at agy's permission layer (`--settings deny`) AND aborting
            // immediately on any tool event in `run_isolated_maintenance`.
            cmd.args(["--settings", DENY_ALL_TOOLS]);
        } else {
            cmd.args(["-p=", "--mode", "plan", "--sandbox", "--settings", DENY_ALL_TOOLS]);
        }
    } else { cmd.args(base_args); }
    cmd.args(["--input-format", "stream-json", "--output-format", "stream-json"]);
    cmd.args(["--model", &request.model.id]);
    if let Some(effort) = effort {
        cmd.args(["--effort", effort]);
    }
    match conversation {
        Conversation::Live(Some(conv)) | Conversation::Summary(Some(conv)) => {
            cmd.args(["--conversation", conv]);
        }
        _ => {}
    }
    // Match the live conversation's standard `--dangerously-skip-permissions` flag on warm
    // `--conversation <old_id>` maintenance so `agy`'s system prompt stays token-for-token
    // identical (empirically verified: omitting yolo busts 100% of cache, while `--yolo --settings
    // deny` preserves ~88-99% cache AND blocks all tools `tools=[]`). Never pass unvalidated custom
    // `yolo_args` into maintenance, and never pass yolo on cold fallback (`!warm_isolated`).
    if !isolated && request.yolo {
        if let Some(yolo_args) = request.provider_config.map(|c| &c.yolo_args).filter(|a| !a.is_empty()) {
            cmd.args(yolo_args);
        } else {
            cmd.arg("--dangerously-skip-permissions");
        }
    } else if warm_isolated && request.yolo {
        cmd.arg("--dangerously-skip-permissions");
    }
    cmd.current_dir(request.cwd);
    for var in STRIP_ENV {
        cmd.env_remove(var);
    }
    cmd.env_remove(crate::mcp::DENY_ALL_ENV);
    if (!isolated || warm_isolated) && let Some(session_file) = request.session_file {
        let abs = fs::canonicalize(session_file).unwrap_or_else(|_| session_file.to_path_buf());
        cmd.env(MCP_BRIDGE_ENV, "1");
        cmd.env(MCP_SESSION_ENV, abs);
        if warm_isolated {
            // Independent piccosta-side MCP gate: `piccosta mcp` still serves `tools/list`
            // verbatim (preserving cache) while unconditionally refusing every `tools/call`.
            cmd.env(crate::mcp::DENY_ALL_ENV, "1");
        }
    } else {
        cmd.env_remove(MCP_BRIDGE_ENV);
        cmd.env_remove(MCP_SESSION_ENV);
    }
    if let Some(path) = hook_file {
        cmd.env(HOOK_FILE_ENV, path);
    } else {
        cmd.env_remove(HOOK_FILE_ENV);
    }
    Child::start(cmd, true)
}

#[derive(Debug, Clone)]
struct ToolTrack {
    call_id: String,
    name: String,
    arguments: Map<String, Value>,
    started: bool,
}

struct TurnReducer {
    turn_id: String,
    expected_conversation: Option<String>,
    observed_conversation: Option<String>,
    permission_error: Option<String>,
    yolo: bool,
    context_window: u64,
    pending_text: String,
    segment_started: bool,
    segment_had_delta: bool,
    text_index: usize,
    active_tools: BTreeMap<u64, ToolTrack>,
    done_tools: HashSet<u64>,
    turn_input: u64,
    turn_cache_read: u64,
    turn_output: u64,
    last_step_context: Option<u64>,
    prior_context: Option<u64>,
    compacted: bool,
    result_status: Option<String>,
    result_error: Option<String>,
    result_response: Option<String>,
    conversation_mismatch: Option<String>,
}

pub(super) fn context_dropped(before: u64, after: u64) -> bool {
    before.saturating_sub(after) >= 20_000 && after <= before - before.div_ceil(4)
}

impl TurnReducer {
    fn new(turn_id: String, expected_conversation: Option<String>, yolo: bool, context_window: u64) -> Self {
        Self {
            turn_id,
            expected_conversation: expected_conversation.filter(|c| !c.is_empty()),
            observed_conversation: None,
            permission_error: None,
            yolo,
            context_window,
            pending_text: String::new(),
            segment_started: false,
            segment_had_delta: false,
            text_index: 0,
            active_tools: BTreeMap::new(),
            done_tools: HashSet::new(),
            turn_input: 0,
            turn_cache_read: 0,
            turn_output: 0,
            last_step_context: None,
            prior_context: None,
            compacted: false,
            result_status: None,
            result_error: None,
            result_response: None,
            conversation_mismatch: None,
        }
    }

    fn observe_context(&mut self, step_ctx: u64, emit: &mut impl FnMut(StreamEvent)) {
        if let Some(prev) = self.last_step_context.or(self.prior_context)
            && context_dropped(prev, step_ctx)
        {
            self.compacted = true;
            emit(StreamEvent::AcpNote(json!({
                "kind": "compacted",
                "before": prev,
                "after": step_ctx,
                "text": format!("Agent compacted: {}k → {}k", prev / 1000, step_ctx / 1000),
            })));
        }
        self.last_step_context = Some(step_ctx);
    }

    fn record_conversation(&mut self, conv: &str) {
        if conv.is_empty() {
            return;
        }
        if let Some(expected) = &self.expected_conversation
            && expected != conv
        {
            self.conversation_mismatch = Some(format!(
                "agy returned conversation_id `{conv}` instead of expected `{expected}`"
            ));
            return;
        }
        if let Some(prev) = &self.observed_conversation
            && prev != conv
        {
            self.conversation_mismatch = Some(format!(
                "agy switched conversation_id mid-turn from `{prev}` to `{conv}`"
            ));
            return;
        }
        self.observed_conversation = Some(conv.to_string());
    }

    fn push_text_delta(&mut self, delta: &str, emit: &mut impl FnMut(StreamEvent)) {
        if delta.is_empty() {
            return;
        }
        if !self.segment_started {
            self.segment_started = true;
            emit(StreamEvent::TextStart { index: self.text_index });
        }
        self.segment_had_delta = true;
        self.pending_text.push_str(delta);
        emit(StreamEvent::TextDelta {
            index: self.text_index,
            delta: delta.to_string(),
        });
    }

    fn flush_tool_step(
        &mut self,
        call_id: String,
        name: String,
        arguments: Map<String, Value>,
        output_text: String,
        is_error: bool,
        emit: &mut impl FnMut(StreamEvent),
    ) {
        let mut content = Vec::new();
        if !self.pending_text.is_empty() {
            let text = std::mem::take(&mut self.pending_text);
            emit(StreamEvent::TextEnd {
                index: self.text_index,
                content: text.clone(),
            });
            content.push(Content::text(text));
            self.text_index += 1;
        }
        self.segment_started = false;
        self.segment_had_delta = false;
        content.push(Content::ToolCall {
            external: true,
            id: call_id.clone(),
            name: name.clone(),
            arguments,
            namespace: None,
            arguments_error: None,
            thought_signature: None,
        });
        let result = ToolResultMessage {
            tool_call_id: call_id,
            tool_name: name,
            content: vec![Content::text(output_text)],
            details: None,
            usage: None,
            is_error,
            timestamp: clock::now_ms(),
            duration_ms: None,
        };
        emit(StreamEvent::ExternalStep {
            content,
            results: vec![result],
        });
    }

    fn apply(&mut self, event: &Value, emit: &mut impl FnMut(StreamEvent)) -> bool {
        match event["event"].as_str().unwrap_or_default() {
            "init" => {
                if let Some(conv) = event["conversation_id"].as_str() {
                    self.record_conversation(conv);
                }
                if let Some(mode) = event["init"]["permission_mode"].as_str()
                    && !self.yolo
                    && mode == "always-proceed"
                {
                    self.permission_error = Some(
                        "agy started with always-proceed permissions despite yolo=false; refusing to continue.".into(),
                    );
                }
                false
            }
            "step_update" => {
                let su = &event["step_update"];
                if let Some(conv) = su["conversation_id"].as_str() {
                    self.record_conversation(conv);
                }
                let step_index = su["step_index"].as_u64().unwrap_or(0);
                let state = su["state"].as_str().unwrap_or_default();
                let step_type = su["step_type"].as_str().unwrap_or_default();
                match step_type {
                    "agent_response" => {
                        if let Some(delta) = su["text_delta"].as_str() {
                            self.push_text_delta(delta, emit);
                        }
                        if state == "DONE"
                            && let Some(u) = su.get("usage").filter(|v| v.is_object())
                        {
                            let inp = u["input_tokens"].as_u64().unwrap_or(0);
                            let cr = u["cache_read_tokens"].as_u64().unwrap_or(0);
                            let out = u["output_tokens"].as_u64().unwrap_or(0);
                            self.turn_input = self.turn_input.saturating_add(inp);
                            self.turn_cache_read = self.turn_cache_read.saturating_add(cr);
                            self.turn_output = self.turn_output.saturating_add(out);
                            let step_ctx = inp.saturating_add(cr);
                            if step_ctx > 0 {
                                self.observe_context(step_ctx, emit);
                            }
                        }
                    }
                    "tool" => {
                        if self.done_tools.contains(&step_index) {
                            return false;
                        }
                        let info = &su["tool_info"];
                        let name = info["name"]
                            .as_str()
                            .or_else(|| su["tool_name"].as_str())
                            .unwrap_or("tool")
                            .to_string();
                        let args = info["parameters"].as_object().cloned().unwrap_or_default();
                        let call_id = format!("agy-{}-s{step_index}", self.turn_id);
                        if state == "ACTIVE" {
                            let entry = self.active_tools.entry(step_index).or_insert_with(|| ToolTrack {
                                call_id: call_id.clone(),
                                name: name.clone(),
                                arguments: args.clone(),
                                started: false,
                            });
                            if !entry.started {
                                entry.started = true;
                                emit(StreamEvent::ExternalStart {
                                    id: entry.call_id.clone(),
                                    name: entry.name.clone(),
                                    arguments: entry.arguments.clone(),
                                });
                            } else {
                                emit(StreamEvent::ExternalUpdate {
                                    id: entry.call_id.clone(),
                                    name: entry.name.clone(),
                                    arguments: entry.arguments.clone(),
                                    result: info.clone(),
                                });
                            }
                        } else if state == "DONE" {
                            self.done_tools.insert(step_index);
                            let tracked = self.active_tools.remove(&step_index);
                            let (id, tool_name, tool_args) = match tracked {
                                Some(t) => {
                                    let final_args = if args.is_empty() { t.arguments } else { args };
                                    (t.call_id, t.name, final_args)
                                }
                                None => {
                                    emit(StreamEvent::ExternalStart {
                                        id: call_id.clone(),
                                        name: name.clone(),
                                        arguments: args.clone(),
                                    });
                                    (call_id, name, args)
                                }
                            };
                            let (output_text, is_error) = if let Some(err) = info.get("error").filter(|e| !e.is_null()) {
                                let msg = err["message"]
                                    .as_str()
                                    .map(str::to_string)
                                    .unwrap_or_else(|| err.to_string());
                                (msg, true)
                            } else if let Some(out) = info["output"].as_str() {
                                (out.to_string(), false)
                            } else {
                                (String::new(), false)
                            };
                            self.flush_tool_step(id, tool_name, tool_args, output_text, is_error, emit);
                        }
                    }
                    _ => {}
                }
                false
            }
            "result" => {
                let res = &event["result"];
                if let Some(conv) = res["conversation_id"].as_str() {
                    self.record_conversation(conv);
                }
                // Some CLI versions send usage only in the final result. Never add it to
                // per-step usage, or treat a multi-step billing total as the live context.
                if self.last_step_context.is_none() && let Some(usage) = res.get("usage") {
                    self.turn_input = usage["input_tokens"].as_u64().unwrap_or(0);
                    self.turn_cache_read = usage["cache_read_tokens"].as_u64().unwrap_or(0);
                    self.turn_output = usage["output_tokens"].as_u64().unwrap_or(0);
                    let used = self.turn_input.saturating_add(self.turn_cache_read);
                    if used > 0 && res["num_turns"].as_u64().unwrap_or(1) == 1 { self.observe_context(used, emit); }
                }
                self.result_status = res["status"].as_str().map(str::to_string);
                self.result_error = res["error"].as_str().filter(|s| !s.is_empty()).map(str::to_string);
                self.result_response = res["response"].as_str().filter(|s| !s.is_empty()).map(str::to_string);
                if !self.segment_had_delta
                    && let Some(resp) = self.result_response.clone()
                {
                    self.push_text_delta(&resp, emit);
                }
                true
            }
            _ => false,
        }
    }

    fn finish(
        mut self,
        output: &mut AssistantMessage,
        local_cancelled: bool,
        save_error: Option<String>,
        emit: &mut impl FnMut(StreamEvent),
    ) {
        let unfinished: Vec<ToolTrack> = self.active_tools.values().cloned().collect();
        self.active_tools.clear();
        for tool in unfinished {
            self.flush_tool_step(
                tool.call_id,
                tool.name,
                tool.arguments,
                "[tool call interrupted: outcome unknown]".into(),
                true,
                emit,
            );
        }
        if !self.pending_text.is_empty() {
            let text = std::mem::take(&mut self.pending_text);
            emit(StreamEvent::TextEnd {
                index: self.text_index,
                content: text.clone(),
            });
            output.content.push(Content::text(text));
        }

        let mut usage = Usage {
            input: self.turn_input,
            output: self.turn_output,
            cache_read: self.turn_cache_read,
            cache_write: 0,
            cache_write_1h: None,
            total_tokens: self.turn_input.saturating_add(self.turn_cache_read).saturating_add(self.turn_output),
            ..Usage::default()
        };
        if let Some(used) = self.last_step_context {
            usage.reported = Some(json!({
                "used": used,
                "size": self.context_window,
            }));
        }
        output.usage = usage;

        if let Some(err) = save_error {
            output.stop_reason = StopReason::Error;
            output.error_message = Some(err);
            return;
        }
        if let Some(err) = self.conversation_mismatch {
            output.stop_reason = StopReason::Error;
            output.error_message = Some(err);
            return;
        }
        if let Some(err) = self.permission_error {
            output.stop_reason = StopReason::Error;
            output.error_message = Some(err);
            return;
        }

        match self.result_status.as_deref() {
            Some("SUCCESS") => {
                output.stop_reason = StopReason::Stop;
            }
            Some("INTERRUPTED" | "CANCELED") => {
                output.stop_reason = StopReason::Aborted;
            }
            Some("WAITING") => {
                output.stop_reason = StopReason::Error;
                output.error_message = Some(
                    "agy paused waiting for tool permission approval (use --yolo or add allow rules in ~/.gemini/antigravity-cli/settings.json).".into(),
                );
            }
            Some("ERROR") => {
                let err = self.result_error.unwrap_or_else(|| "agy returned status ERROR".into());
                let lower = err.to_ascii_lowercase();
                if local_cancelled && (lower.contains("interrupted") || lower.contains("cancel")) {
                    output.stop_reason = StopReason::Aborted;
                } else {
                    output.stop_reason = StopReason::Error;
                    output.error_message = Some(err);
                }
            }
            Some(other) => {
                output.stop_reason = StopReason::Error;
                output.error_message = Some(format!("agy ended with status {other}"));
            }
            None => {
                if local_cancelled {
                    output.stop_reason = StopReason::Aborted;
                } else {
                    output.stop_reason = StopReason::Error;
                    output.error_message = Some("agy stream ended without a result event".into());
                }
            }
        }
    }
}

fn interrupt_group(child: &Child) {
    #[cfg(unix)]
    {
        crate::proc::kill_group(child.pid, libc::SIGINT);
    }
    #[cfg(not(unix))]
    {
        child.signal(crate::proc::TERM);
    }
}

// Only the text transcript crosses into the isolated process, never a system message, a
// resume ID, opaque reasoning signatures or base64 image data. Tool results are bounded to
// TOOL_RESULT_MAX_BYTES (matching compaction.rs) so one large file read never crowds out turns.
fn write_transcript(out: &mut impl Write, messages: &[Message]) -> io::Result<()> {
    let mut first = true;
    for msg in messages {
        if matches!(msg, Message::System(_)) { continue; }
        if !first { out.write_all(b"\n\n")?; }
        first = false;
        let is_tool_result = matches!(msg, Message::ToolResult(_));
        let blocks = match msg {
            Message::System(_) => unreachable!(),
            Message::User(user) => {
                out.write_all(b"### User\n")?;
                match &user.content {
                    TextOrBlocks::Text(text) => { out.write_all(text.as_bytes())?; continue; }
                    TextOrBlocks::Blocks(blocks) => blocks,
                }
            }
            Message::Assistant(reply) => { out.write_all(b"### Assistant\n")?; &reply.content }
            Message::ToolResult(result) => { writeln!(out, "### Tool result ({})", result.tool_name)?; &result.content }
        };
        let mut first_block = true;
        for block in blocks {
            if matches!(block, Content::Thinking { .. }) { continue; }
            if !first_block { out.write_all(b"\n")?; }
            first_block = false;
            match block {
                Content::Text { text, .. } => {
                    if is_tool_result && text.len() > TOOL_RESULT_MAX_BYTES {
                        let cut = truncate_utf8_bytes(text, TOOL_RESULT_MAX_BYTES);
                        out.write_all(cut.as_bytes())?;
                        write!(out, "... [{} bytes truncated]", text.len() - cut.len())?;
                    } else {
                        out.write_all(text.as_bytes())?;
                    }
                }
                Content::ToolCall { name, arguments, .. } => {
                    write!(out, "Tool call: {name} ")?;
                    serde_json::to_writer(&mut *out, arguments)?;
                }
                Content::Image { .. } => out.write_all(b"[image omitted]")?,
                Content::Thinking { .. } => unreachable!(),
            }
        }
    }
    Ok(())
}

// Build a fallback isolated summary prompt (used only when no warm agy conversation exists to
// summarize in-place). Always keeps `role` and `template` intact and stays under `max_bytes` so
// agy's 192,000-byte single-message cap can never chop off instructions or recent turns.
fn build_isolated_summary_prompt(
    role: &str,
    previous: Option<&str>,
    messages: &[Message],
    template: &str,
    max_bytes: usize,
) -> String {
    let framing = role.len() + template.len() + 8;
    let total_budget = max_bytes.saturating_sub(framing);
    let prev_section = match previous {
        Some(prev) if !prev.is_empty() && total_budget > 1024 => {
            let cap = (total_budget / 4).min(32_000);
            let body = if prev.len() > cap {
                let cut = truncate_utf8_bytes(prev, cap.saturating_sub(40));
                format!("{cut}\n[earlier checkpoint truncated]")
            } else {
                prev.to_string()
            };
            format!("### Earlier checkpoint\n{body}\n\n")
        }
        _ => String::new(),
    };
    let tx_budget = total_budget.saturating_sub(prev_section.len());
    let mut entries: Vec<String> = Vec::new();
    for msg in messages {
        if matches!(msg, Message::System(_)) {
            continue;
        }
        let mut buf = Vec::new();
        if write_transcript(&mut buf, std::slice::from_ref(msg)).is_ok()
            && let Ok(text) = String::from_utf8(buf)
            && !text.is_empty()
        {
            entries.push(text);
        }
    }
    let total_tx: usize = entries.iter().map(|e| e.len() + 2).sum();
    let transcript = if total_tx <= tx_budget {
        entries.join("\n\n")
    } else if tx_budget < 256 || entries.is_empty() {
        String::new()
    } else {
        // Keep up to 15% from the head (original task/goal) and 85% from the tail (most recent
        // work) with an explicit omission marker between them.
        const MARKER_RESERVE: usize = 128;
        let usable = tx_budget.saturating_sub(MARKER_RESERVE);
        let head_budget = usable * 15 / 100;
        let mut head_count = 0usize;
        let mut head_used = 0usize;
        for entry in &entries {
            let need = entry.len() + 2;
            if head_used + need <= head_budget {
                head_used += need;
                head_count += 1;
            } else {
                break;
            }
        }
        let tail_budget = usable.saturating_sub(head_used);
        let remaining = &entries[head_count..];
        let mut tail_rev: Vec<&str> = Vec::new();
        let mut tail_used = 0usize;
        for entry in remaining.iter().rev() {
            let need = entry.len() + 2;
            if tail_used + need <= tail_budget {
                tail_used += need;
                tail_rev.push(entry.as_str());
            } else {
                break;
            }
        }
        tail_rev.reverse();
        let omitted = remaining.len().saturating_sub(tail_rev.len());
        let mut parts: Vec<String> = entries[..head_count].to_vec();
        if omitted > 0 {
            parts.push(format!("[... {omitted} middle transcript entries omitted to stay within agy's prompt limit ...]"));
        }
        if tail_rev.is_empty() && !remaining.is_empty() && tail_budget > 64 {
            let last = remaining.last().unwrap();
            let cut = truncate_utf8_bytes(last, tail_budget.saturating_sub(32));
            parts.push(format!("{cut}\n[truncated]"));
        } else {
            parts.extend(tail_rev.into_iter().map(str::to_string));
        }
        parts.join("\n\n")
    };
    format!("{role}\n\n{prev_section}{transcript}\n\n{template}")
}

// Bound the entire checkpoint before it goes to the sidecar or the wire, preserving the kept
// recent turns FIRST so active work at the tail is never clipped by a long pinned summary.
pub(crate) fn rotation_seed(session: &Session, summary: &str, kept: &[Message]) -> String {
    const HEADER: &str = "[piccosta checkpoint — continue from this state.]\n";
    const KEPT_HEADER: &str = "\n\n### Kept turns after the cut\n";
    const SUMMARY_CUT: &str = "\n[earlier summary truncated]";
    const CUT: &str = "\n[checkpoint truncated]";
    let json_len = |text: &str| serde_json::to_string(text).expect("strings serialize").len();
    let fit_json = |text: &str, max_json_bytes: usize| -> String {
        if json_len(text) <= max_json_bytes {
            return text.to_string();
        }
        let (mut low, mut high) = (0, text.len().min(max_json_bytes));
        while low < high {
            let mid = (low + high).div_ceil(2);
            if json_len(&text[..text.floor_char_boundary(mid)]) <= max_json_bytes {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        text[..text.floor_char_boundary(low)].to_string()
    };

    // 1. Render kept recent turns first, reserving up to half of MAX_SEED_BYTES and keeping the
    //    newest tail when kept turns themselves are huge.
    let kept_section = if kept.is_empty() {
        String::new()
    } else {
        let kept_budget = MAX_SEED_BYTES / 2;
        let mut entries: Vec<String> = Vec::new();
        for msg in kept {
            let mut buf = Vec::new();
            if write_transcript(&mut buf, std::slice::from_ref(msg)).is_ok()
                && let Ok(text) = String::from_utf8(buf)
                && !text.is_empty()
            {
                entries.push(text);
            }
        }
        let mut rev: Vec<String> = Vec::new();
        let mut used = json_len(KEPT_HEADER);
        for entry in entries.iter().rev() {
            let need = json_len(entry) + 2;
            if used + need <= kept_budget {
                used += need;
                rev.push(entry.clone());
            } else if rev.is_empty() && kept_budget > used + 64 {
                rev.push(fit_json(entry, kept_budget.saturating_sub(used + 32)));
                break;
            } else {
                break;
            }
        }
        rev.reverse();
        if rev.is_empty() { String::new() } else { format!("{KEPT_HEADER}{}", rev.join("\n\n")) }
    };

    // 2. Give the remaining budget to summary (never clipping kept_section), and append recent_users
    //    only if space remains.
    let reserved = json_len(HEADER) + json_len(&kept_section) + 16;
    let summary_budget = MAX_SEED_BYTES.saturating_sub(reserved);
    let bounded_summary = if json_len(summary) <= summary_budget {
        summary.to_string()
    } else {
        let cut = fit_json(summary, summary_budget.saturating_sub(json_len(SUMMARY_CUT)));
        format!("{cut}{SUMMARY_CUT}")
    };

    let mut seed = format!("{HEADER}{bounded_summary}");
    let excluded = kept.iter().filter_map(|msg| match msg { Message::User(user) => Some(user.timestamp), _ => None }).collect();
    if let Some(users) = recent_users(session, &excluded) {
        let candidate = format!("{seed}\n\n{users}{kept_section}");
        if json_len(&candidate) <= MAX_SEED_BYTES {
            return candidate;
        }
    }
    seed.push_str(&kept_section);
    if json_len(&seed) > MAX_SEED_BYTES {
        let budget = MAX_SEED_BYTES.saturating_sub(json_len(CUT));
        let mut clipped = fit_json(&seed, budget);
        clipped.push_str(CUT);
        return clipped;
    }
    seed
}

fn cut_boundary_anchor(message: &Message) -> Option<String> {
    let mut buf = Vec::new();
    write_transcript(&mut buf, std::slice::from_ref(message)).ok()?;
    let text = String::from_utf8(buf).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    const MAX_ANCHOR_BYTES: usize = 320;
    if trimmed.len() > MAX_ANCHOR_BYTES {
        Some(format!("{}…", truncate_utf8_bytes(trimmed, MAX_ANCHOR_BYTES)))
    } else {
        Some(trimmed.to_string())
    }
}

async fn run_isolated_maintenance(
    request: &Request<'_>,
    warm_conv: Option<String>,
    hook_steps: Vec<String>,
    text: String,
    effort: Option<String>,
    label: &str,
) -> Result<AssistantMessage, String> {
    if text.len() > AGY_SAFE_PROMPT_BYTES {
        return Err(format!("{label} prompt exceeds agy's 192,000-byte single-message limit."));
    }
    let hook_file = (!hook_steps.is_empty()).then(|| {
        crate::config::agent_dir().join(format!(".agy-hook-maint-{}.json", Uuid::now_v7()))
    });
    if let Some(path) = &hook_file {
        let payload = HookPayload {
            nonce: Uuid::now_v7().to_string(),
            expected_conversation_id: warm_conv.clone(),
            expected_cwd: Some(canonical_cwd_string(request.cwd)),
            steps: hook_steps,
        };
        write_hook_payload(path, &payload)?;
    }
    let spawn_res = spawn_agy_child(request, Conversation::Summary(warm_conv.as_deref()), effort.as_deref(), hook_file.as_deref());
    let mut child = match spawn_res {
        Ok(child) => child,
        Err(err) => {
            if let Some(path) = &hook_file {
                let _ = fs::remove_file(path);
                let _ = fs::remove_file(hook_ack_file_for(path));
            }
            return Err(err);
        }
    };
    let input = json!({"event":"user", "message":{"content":text}});
    let allow_warm_yolo = warm_conv.is_some() && request.yolo;
    let mut reducer = TurnReducer::new(Uuid::now_v7().to_string(), warm_conv, allow_warm_yolo, request.model.context_window);
    let read = async {
        child.write(&input).await?;
        child.stdin.take();
        while let Some(line) = child.next_line(Some(MAX_FRAME_BYTES)).await {
            if line.trim().is_empty() { continue; }
            let event: Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
            if event.pointer("/step_update/step_type").and_then(Value::as_str) == Some("tool") {
                return Err(format!("Isolated agy {label} attempted a tool call"));
            }
            if reducer.apply(&event, &mut |_| {}) || reducer.permission_error.is_some() { break; }
        }
        Ok::<(), String>(())
    };
    let result = tokio::select! { biased; () = request.cancel.cancelled() => Err(format!("{label} cancelled")), result = read => result };
    if result.is_err() { interrupt_group(&child); }
    child.close().await;
    if let Some(path) = &hook_file {
        let _ = fs::remove_file(path);
        let _ = fs::remove_file(hook_ack_file_for(path));
    }
    let mut output = new_output(request.model, API);
    output.provider_thinking_level = effort;
    reducer.finish(&mut output, request.cancel.is_cancelled(), result.err(), &mut |_| {});
    if output.stop_reason == StopReason::Error {
        let tail = child.stderr_so_far();
        if !tail.is_empty() { output.error_message.get_or_insert_with(String::new).push_str(&format!(" ({tail})")); }
    }
    Ok(output)
}

// Cold isolated maintenance processes have no warm prompt cache (`cacheRead: 0`); cap them to
// `low` effort when supported so curation and cold fallback finish in seconds instead of burning
// 25k+ `xhigh` reasoning tokens. Warm `--conversation` summaries keep `effective_effort` to
// preserve the existing prompt cache.
fn cold_maintenance_effort(request: &Request<'_>) -> Option<String> {
    if request.model.reasoning && super::clamp_thinking_level(request.model, "low") == "low" {
        Some("low".into())
    } else {
        effective_effort(request)
    }
}

// Retire and return the session's active warm agy conversation id when it matches `history`
// (`record.prints` and `record.tool_results_hash`), so read-only maintenance (sync `curate` or
// `summarize`) runs warm on `--conversation <old_id>` with 99% cache hit before rotating to a
// fresh conversation. Retiring `old_id` from the sidecar first guarantees a cancelled or failed
// maintenance call can never pollute the next live turn.
async fn take_warm_conversation(request: &Request<'_>, history: &[Message]) -> Option<String> {
    // Only run warm maintenance when provider `yolo_args` is default or exact
    // `["--dangerously-skip-permissions"]`; custom wrappers fall back to cold sandboxed isolation.
    if request.yolo
        && let Some(yolo_args) = request.provider_config.map(|c| c.yolo_args.as_slice()).filter(|a| !a.is_empty())
        && yolo_args != ["--dangerously-skip-permissions"]
    {
        return None;
    }
    let provider_key = provider_identity(&request.model.provider, request.provider_config);
    let entry = request.session_id.map(slot_for)?;
    let mut slot = entry.slot.lock().await;
    let rec = load(&entry.memory, request.session_file).ok()?;
    if rec.conversation_id.is_empty()
        || rec.provider_key != provider_key
        || rec.in_flight.is_some()
        || rec.seed.is_some()
        || rec.pending_rotation.is_some()
        || !rec.warm_summary_safe
        || rec.tool_results_hash.is_empty()
    {
        return None;
    }
    let protected: HashSet<&str> = rec.prints.iter().map(String::as_str).collect();
    let current_prints = canonical_history_prints(history, &protected);
    let current_tools_hash = tool_results_hash(history);
    if current_prints != rec.prints || current_tools_hash != rec.tool_results_hash {
        return None;
    }
    slot.close_live().await;
    let mut rec = rec;
    let old_id = std::mem::take(&mut rec.conversation_id);
    rec.prints.clear();
    rec.tool_results_hash.clear();
    rec.warm_summary_safe = false;
    rec.used = None;
    rec.system_prompt_hash.clear();
    rec.compacted = false;
    persist(&entry.memory, request.session_file, &rec).ok().map(|()| old_id)
}

// Isolated Tier 1 `curate` pass for agy-stream: prefers running WARM on `--conversation <old_id>`
// (preserving `effective_effort` for ~99% cache hit right before rotation discards `<old_id>`),
// falling back to a cold `low`-effort isolated pass with chunked PreInvocation history when no
// matching warm conversation exists.
pub(crate) async fn curate(request: &Request<'_>) -> Result<AssistantMessage, String> {
    validate_summary_args(request.provider_config)?;
    if request.cancel.is_cancelled() { return Err("Curation cancelled".into()); }
    let Some((Message::User(prompt_user), history)) = request.messages.split_last() else {
        return Err("Curation request missing prompt message".into());
    };
    let instructions = prompt_user.content.text();
    let warm_conv = if instructions.len() <= AGY_SAFE_PROMPT_BYTES {
        take_warm_conversation(request, history).await
    } else {
        None
    };
    if warm_conv.is_some() {
        let effort = effective_effort(request);
        check_dispatch_filter(request, effort.as_deref())?;
        return run_isolated_maintenance(request, warm_conv, Vec::new(), instructions, effort, "Curation").await;
    }
    let effort = cold_maintenance_effort(request);
    check_dispatch_filter(request, effort.as_deref())?;
    let use_hook = uses_real_agy(request.provider_config) && ensure_agy_hook_registered();
    if use_hook {
        let mut hook_steps = Vec::new();
        let tx = build_isolated_summary_prompt(
            "Conversation transcript for piccosta Tier 1 context curation (read-only):",
            None,
            history,
            "",
            MAX_HOOK_MIGRATION_BYTES,
        );
        push_hook_chunks(&mut hook_steps, &tx);
        run_isolated_maintenance(request, None, hook_steps, instructions, effort, "Curation").await
    } else {
        let prompt = build_isolated_summary_prompt(
            "Review the conversation below and answer ONLY with the JSON object requested at the end.",
            None,
            history,
            &instructions,
            AGY_SAFE_PROMPT_BYTES,
        );
        run_isolated_maintenance(request, None, Vec::new(), prompt, effort, "Curation").await
    }
}

pub(crate) async fn summarize(
    request: &Request<'_>,
    current_messages: &[Message],
    previous: Option<&str>,
    instructions: &str,
) -> Result<AssistantMessage, String> {
    let effort = effective_effort(request);
    check_dispatch_filter(request, effort.as_deref())?;
    validate_summary_args(request.provider_config)?;
    if request.cancel.is_cancelled() { return Err("Compaction cancelled".into()); }

    let role = crate::compaction::SUMMARIZATION_SYSTEM_PROMPT;
    let template = instructions.split_once(role).map_or(instructions, |(_, rest)| rest.trim_start());
    // Validate framing size BEFORE retiring `old_id` or spawning agy so an oversized `/compact`
    // focus never silently drops conversation state or hits agy's 192,000-byte limit.
    let current_non_sys: Vec<&Message> = current_messages.iter().filter(|m| !matches!(m, Message::System(_))).collect();
    let kept_start = usize::from(previous.is_some()) + request.messages.len();
    let cut_note = current_non_sys
        .get(kept_start)
        .and_then(|msg| cut_boundary_anchor(msg))
        .map(|anchor| {
            format!(
                "\n\nBoundary: stop summarizing BEFORE the following kept turn — it and all later turns are preserved verbatim right after this summary and must NOT be repeated:\n{anchor}"
            )
        })
        .unwrap_or_default();
    let warm_text = format!("{role}\n\n{template}{cut_note}");
    if role.len() + template.len() + 256 > AGY_SAFE_PROMPT_BYTES || warm_text.len() > AGY_SAFE_PROMPT_BYTES {
        return Err("Compaction instructions exceed agy's 192,000-byte single-message limit.".into());
    }

    let warm_conv = take_warm_conversation(request, current_messages).await;

    let use_hook = uses_real_agy(request.provider_config) && ensure_agy_hook_registered();
    if warm_conv.is_some() {
        run_isolated_maintenance(request, warm_conv, Vec::new(), warm_text, effort, "Compaction").await
    } else {
        let cold_effort = cold_maintenance_effort(request);
        check_dispatch_filter(request, cold_effort.as_deref())?;
        if use_hook {
            let mut hook_steps = Vec::new();
            let tx = build_isolated_summary_prompt(role, previous, request.messages, "", MAX_HOOK_MIGRATION_BYTES);
            push_hook_chunks(&mut hook_steps, &tx);
            run_isolated_maintenance(request, None, hook_steps, template.to_string(), cold_effort, "Compaction").await
        } else {
            let text = build_isolated_summary_prompt(role, previous, request.messages, template, AGY_SAFE_PROMPT_BYTES);
            run_isolated_maintenance(request, None, Vec::new(), text, cold_effort, "Compaction").await
        }
    }
}

pub async fn stream(request: &Request<'_>, events: &mpsc::UnboundedSender<StreamEvent>) -> AssistantMessage {
    let mut output = new_output(request.model, API);
    let mut emit = |ev: StreamEvent| {
        let _ = events.send(ev);
    };

    let effort = effective_effort(request);
    output.provider_thinking_level = effort.clone();
    if let Err(err) = check_dispatch_filter(request, effort.as_deref()) {
        output.stop_reason = StopReason::Error;
        output.request_not_sent = true;
        output.error_message = Some(err);
        return output;
    }
    if request.cancel.is_cancelled() {
        output.stop_reason = StopReason::Aborted;
        output.request_not_sent = true;
        return output;
    }

    let provider_key = provider_identity(&request.model.provider, request.provider_config);
    let entry = request.session_id.map(slot_for).unwrap_or_default();
    let mut slot = entry.slot.lock().await;
    let current_gen = entry.generation.load(Ordering::Acquire);
    // Fence against a synchronous `close()` that hasn't acquired the mutex yet: retire stale child now.
    slot.close_live_before(current_gen).await;

    let mut record = match load(&entry.memory, request.session_file) {
        Ok(record) => record,
        Err(err) => {
            output.stop_reason = StopReason::Error;
            output.request_not_sent = true;
            output.error_message = Some(err);
            return output;
        }
    };

    let protected: HashSet<&str> = record
        .prints
        .iter()
        .chain(record.in_flight.iter().flat_map(|inf| inf.prints.iter()))
        .map(String::as_str)
        .collect();
    let history = canonical_history(request.messages, &protected);
    let all_prints: Vec<String> = history.iter().map(|item| item.print().to_string()).collect();
    let mut resumed_from_in_flight = false;

    // Reconcile any prior crash-interrupted in_flight turn in memory BEFORE sending anything new.
    // Never write an intermediate "cleared in_flight" state to disk: either keep the old marker
    // untouched on refusal, or atomically replace it with the follow-up's `in_flight` marker in
    // one single `save_record` right before writing to stdin.
    let mut pending_journal_sync = false;
    if let Some(inflight) = record.in_flight.clone() {
        let combined_len = record.prints.len() + inflight.prints.len();
        let old_committed_end = history
            .get(record.prints.len())
            .map_or(request.messages.len(), HistoryItem::msg_index);
        let pre_inflight_tools_ok = record.tool_results_hash.is_empty()
            || tool_results_hash(&request.messages[..old_committed_end]) == record.tool_results_hash;
        let sent_tools_ok = combined_len > 0
            && all_prints.len() >= combined_len
            && (inflight.sent_tool_results_hash.is_empty()
                || tool_results_hash(&request.messages[..=history[combined_len - 1].msg_index()])
                    == inflight.sent_tool_results_hash);
        let matches_prefix = all_prints.len() >= combined_len
            && all_prints[..record.prints.len()] == record.prints[..]
            && all_prints[record.prints.len()..combined_len] == inflight.prints[..]
            && pre_inflight_tools_ok
            && sent_tools_ok;
        if matches_prefix {
            let last_inflight_msg_idx = history[combined_len - 1].msg_index();
            let tail_has_reply = has_acknowledged_assistant_for_turn(
                request.messages,
                last_inflight_msg_idx,
                &inflight.turn_id,
            );
            let tail_has_new_input = all_prints.len() > combined_len;
            if tail_has_reply || tail_has_new_input {
                // If no assistant bound to `inflight.turn_id` landed yet AND we have no saved
                // conversation_id to resume (first-turn crash before `init` persisted), we cannot
                // safely re-seed the uncertain first prompt into a fresh conversation — keep
                // `in_flight` intact on disk and refuse (`request_not_sent = true`, `response_id = None`).
                let can_safely_promote = tail_has_reply
                    || (!record.conversation_id.is_empty() && record.provider_key == provider_key);
                if !can_safely_promote {
                    output.stop_reason = StopReason::Error;
                    output.request_not_sent = true;
                    output.error_message = Some(
                        "The interrupted first turn was sent to agy before its conversation ID was saved; its outcome is unknown and it cannot be safely re-seeded. Start a fresh session or branch.".into(),
                    );
                    return output;
                }
                // A synced reply can retire its seed even if we crashed before checkpoint().
                if request.messages[last_inflight_msg_idx + 1..].iter().any(|msg| matches!(msg,
                    Message::Assistant(reply) if reply.response_id.as_deref() == Some(&inflight.turn_id)
                        && reply.stop_reason == StopReason::Stop && !reply.request_not_sent)) {
                    record.seed = None;
                    record.compacted = inflight.compacted || (record.compacted && !inflight.harness_delivered);
                }
                pending_journal_sync = true;
                // Keep the original staged compaction print boundary while a seed remains
                // unacknowledged (e.g. crash after a failed seeded turn without a bound conv ID),
                // so the next turn still includes the intervening failed exchange alongside the seed.
                if record.seed.is_none() {
                    let mut promote_until = combined_len;
                    while promote_until < history.len() && matches!(history[promote_until], HistoryItem::Assistant { .. }) {
                        promote_until += 1;
                    }
                    record.prints = all_prints[..promote_until].to_vec();
                    let promoted_end = history
                        .get(promote_until)
                        .map_or(request.messages.len(), HistoryItem::msg_index);
                    if inflight.verified_tools {
                        record.tool_results_hash = tool_results_hash(&request.messages[..promoted_end]);
                    } else {
                        record.tool_results_hash.clear();
                    }
                    record.warm_summary_safe = inflight.warm_summary_safe;
                }
                if !tail_has_reply && !record.conversation_id.is_empty() {
                    // First-turn crash after `init` persisted: `request.fresh_conversation` is still
                    // true because no assistant is in the journal yet, so allow resuming
                    // `record.conversation_id` to deliver ONLY the follow-up message. The old
                    // `in_flight` stays on disk until atomically replaced by the follow-up's marker.
                    resumed_from_in_flight = true;
                }
            } else {
                // Exact same unacknowledged turn retried after a hard crash: refuse to resend and
                // leave `record.in_flight` intact (`response_id` stays None).
                output.stop_reason = StopReason::Error;
                output.request_not_sent = true;
                output.error_message = Some(
                    "The previous turn was already written to agy before an interruption; its outcome is unknown and it was not resent. Send a new message to continue or branch cleanly.".into(),
                );
                return output;
            }
        } else {
            // History branched/rewound away from the interrupted turn -> start fresh cleanly
            // (reset committed atomically with the new turn's `in_flight` marker).
            record = Record::default();
            slot.close_live().await;
        }
    }

    // Decide incremental resume vs fresh seeded conversation.
    // Incremental resume requires: same provider identity, existing conversation_id, record.prints
    // is an exact prefix of canonical history, AND every unsent item after record.prints is purely
    // a User message (no intervening assistant from another provider!).
    let suffix = if all_prints.len() >= record.prints.len() && all_prints[..record.prints.len()] == record.prints[..] {
        Some(&history[record.prints.len()..])
    } else {
        None
    };
    let suffix_is_pure_users = suffix.is_some_and(|s| !s.is_empty() && s.iter().all(|item| matches!(item, HistoryItem::User { .. })));
    // Older sidecars could retain a seed through an abort after saving the ID. That
    // conversation already has the checkpoint and the first input; send only the suffix.
    if !record.conversation_id.is_empty() { record.seed = None; }
    let committed_end = history
        .get(record.prints.len())
        .map_or(request.messages.len(), HistoryItem::msg_index);
    let tool_results_match = record.tool_results_hash.is_empty()
        || tool_results_hash(&request.messages[..committed_end]) == record.tool_results_hash;
    let seeded = record.seed.is_some() && suffix_is_pure_users && tool_results_match;
    let can_resume = !seeded && (!request.fresh_conversation || resumed_from_in_flight)
        && !record.conversation_id.is_empty()
        && record.provider_key == provider_key
        && suffix_is_pure_users
        && tool_results_match;

    let (system, system_prompt_hash) = system_prompt(request);
    let use_hook = uses_real_agy(request.provider_config) && ensure_agy_hook_registered();
    let mut hook_steps: Vec<String> = Vec::new();
    let mut system_prompt_fully_delivered = true;
    let mut migration_complete = true;
    let (prompt_text, sending_prints, resuming_conv): (String, Vec<String>, Option<String>) = if can_resume || seeded {
        let unsent = suffix.expect("suffix checked");
        let mut texts = Vec::with_capacity(unsent.len());
        let mut prints = Vec::with_capacity(unsent.len());
        let mut unsent_times = HashSet::new();
        for item in unsent {
            let HistoryItem::User { user, print, .. } = item else { unreachable!() };
            match user_text_and_check_attachments(user, false) {
                Ok(t) => texts.push(t),
                Err(err) => {
                    output.stop_reason = StopReason::Error;
                    output.request_not_sent = true;
                    output.error_message = Some(err);
                    return output;
                }
            }
            unsent_times.insert(user.timestamp);
            prints.push(print.clone());
        }
        let user_text = texts.join("\n\n");
        if user_text.len() > AGY_SAFE_PROMPT_BYTES {
            output.stop_reason = StopReason::Error;
            output.request_not_sent = true;
            output.error_message = Some(format!(
                "User message ({} bytes) exceeds agy's 192,000-byte single-message limit; write large content to a file and reference its path instead.",
                user_text.len()
            ));
            return output;
        }
        if seeded {
            record.used = None;
            record.compacted = false;
        }
        let required_seed = seeded.then(|| record.seed.as_deref()).flatten();
        let seed_cost = if use_hook { 0 } else { required_seed.map_or(0, |s| s.len() + 2) };
        if user_text.len() + seed_cost > AGY_SAFE_PROMPT_BYTES {
            output.stop_reason = StopReason::Error;
            output.request_not_sent = true;
            output.error_message = Some("Prompt is too large to deliver alongside the post-compaction checkpoint without agy truncation.".into());
            return output;
        }
        let mut remaining = AGY_SAFE_PROMPT_BYTES.saturating_sub(user_text.len() + seed_cost);
        let mut inline_parts: Vec<String> = Vec::new();
        let need_harness = seeded || record.compacted || (!system.is_empty() && system_prompt_hash != record.system_prompt_hash);
        if need_harness && let Some(harness) = harness_header(request, &system) {
            if use_hook {
                push_hook_chunks(&mut hook_steps, &harness);
            } else if harness.len() + 2 <= remaining {
                remaining = remaining.saturating_sub(harness.len() + 2);
                inline_parts.push(harness);
            } else if remaining > 256 {
                let cut = truncate_utf8_bytes(&harness, remaining.saturating_sub(32));
                let clipped = format!("{cut}\n[system prompt truncated]");
                remaining = remaining.saturating_sub(clipped.len() + 2);
                inline_parts.push(clipped);
                system_prompt_fully_delivered = false;
            } else {
                system_prompt_fully_delivered = false;
            }
        }
        if let Some(seed) = required_seed {
            if use_hook {
                push_hook_chunks(&mut hook_steps, seed);
            } else {
                inline_parts.push(seed.to_string());
            }
        }
        if record.compacted
            && !seeded
            && let Some(session) = request.session_file.and_then(|file| Session::read(file).ok())
            && let Some(previews) = recent_users(&session, &unsent_times)
        {
            if use_hook {
                push_hook_chunks(&mut hook_steps, &previews);
            } else if previews.len() + 2 <= remaining {
                inline_parts.push(previews);
            }
        }
        inline_parts.push(user_text);
        (inline_parts.join("\n\n"), prints, can_resume.then(|| record.conversation_id.clone()))
    } else {
        // Fresh conversation: split strictly after the last non-user message (Assistant OR
        // ToolResult) so trailing tool results before a new user turn stay in migration history.
        let live_tail_start_idx = request
            .messages
            .iter()
            .rposition(|m| !matches!(m, Message::User(_) | Message::System(_)))
            .map(|pos| pos + 1)
            .unwrap_or(0);
        let live_tail_users: Vec<_> = history
            .iter()
            .filter_map(|item| match item {
                HistoryItem::User { msg_index, user, .. } if *msg_index >= live_tail_start_idx => Some((*msg_index, *user)),
                _ => None,
            })
            .collect();
        if live_tail_users.is_empty() {
            output.stop_reason = StopReason::Error;
            output.request_not_sent = true;
            output.error_message = Some("No unsent user message to send to agy-stream.".into());
            return output;
        }
        let live_tail = match render_live_tail(request.messages, live_tail_start_idx) {
            Ok(t) => t,
            Err(err) => {
                output.stop_reason = StopReason::Error;
                output.request_not_sent = true;
                output.error_message = Some(err);
                return output;
            }
        };
        if live_tail.len() > AGY_SAFE_PROMPT_BYTES {
            output.stop_reason = StopReason::Error;
            output.request_not_sent = true;
            output.error_message = Some(format!(
                "User message ({} bytes) exceeds agy's 192,000-byte single-message limit; write large content to a file and reference its path instead.",
                live_tail.len()
            ));
            return output;
        }
        // Preserve an unacknowledged post-compaction seed even if a prior attempt failed and
        // left a journaled error assistant before the next prompt (provided the branch has not
        // rewound past `record.prints`).
        let carried_seed = (record.seed.is_some() && record.conversation_id.is_empty() && suffix.is_some() && tool_results_match)
            .then(|| record.seed.clone())
            .flatten();
        let seed_cost = if use_hook { 0 } else { carried_seed.as_deref().map_or(0, |s| s.len() + 2) };
        if live_tail.len() + seed_cost > AGY_SAFE_PROMPT_BYTES {
            output.stop_reason = StopReason::Error;
            output.request_not_sent = true;
            output.error_message = Some("Prompt is too large to deliver alongside the post-compaction checkpoint without agy truncation.".into());
            return output;
        }
        let mut remaining = AGY_SAFE_PROMPT_BYTES.saturating_sub(live_tail.len() + seed_cost);
        let mut inline_parts = Vec::new();
        if let Some(harness) = harness_header(request, &system) {
            if use_hook {
                push_hook_chunks(&mut hook_steps, &harness);
            } else if harness.len() + 2 <= remaining {
                remaining = remaining.saturating_sub(harness.len() + 2);
                inline_parts.push(harness);
            } else if remaining > 256 {
                let cut = truncate_utf8_bytes(&harness, remaining.saturating_sub(32));
                let clipped = format!("{cut}\n[system prompt truncated]");
                remaining = remaining.saturating_sub(clipped.len() + 2);
                inline_parts.push(clipped);
                system_prompt_fully_delivered = false;
            } else {
                system_prompt_fully_delivered = false;
            }
        }
        let migration_start_idx = if let Some(seed) = &carried_seed {
            if use_hook {
                push_hook_chunks(&mut hook_steps, seed);
            } else {
                inline_parts.push(seed.clone());
            }
            history.get(record.prints.len()).map_or(live_tail_start_idx, HistoryItem::msg_index)
        } else {
            0
        };
        let migration_budget = if use_hook {
            MAX_HOOK_MIGRATION_BYTES
        } else {
            remaining.saturating_sub(2).min(MAX_MIGRATION_HISTORY_BYTES)
        };
        let migration = if migration_start_idx >= live_tail_start_idx {
            None
        } else {
            match render_migration_history(request.messages, migration_start_idx, live_tail_start_idx, migration_budget) {
                Ok((m, complete)) => {
                    migration_complete = complete;
                    m
                }
                Err(err) => {
                    output.stop_reason = StopReason::Error;
                    output.request_not_sent = true;
                    output.error_message = Some(err);
                    return output;
                }
            }
        };
        if let Some(migration) = migration {
            if use_hook {
                push_hook_chunks(&mut hook_steps, &migration);
            } else {
                inline_parts.push(migration);
            }
        }
        inline_parts.push(live_tail);
        let prompt = inline_parts.join("\n\n");
        let (kept_prints, kept_tools_hash, kept_warm_safe, unsent_prints) = if carried_seed.is_some() {
            let base_len = record.prints.len();
            (record.prints, record.tool_results_hash, record.warm_summary_safe, all_prints[base_len..].to_vec())
        } else {
            (Vec::new(), String::new(), false, all_prints.clone())
        };
        record = Record {
            prints: kept_prints,
            tool_results_hash: kept_tools_hash,
            warm_summary_safe: kept_warm_safe,
            seed: carried_seed,
            ..Record::default()
        };
        slot.close_live().await;
        (prompt, unsent_prints, None)
    };

    if prompt_text.len() > AGY_SAFE_PROMPT_BYTES {
        output.stop_reason = StopReason::Error;
        output.request_not_sent = true;
        output.error_message = Some(format!(
            "Assembled prompt ({} bytes) exceeds agy's 192,000-byte single-message limit.",
            prompt_text.len()
        ));
        return output;
    }

    if request.cancel.is_cancelled() {
        output.stop_reason = StopReason::Aborted;
        output.request_not_sent = true;
        return output;
    }

    let target_hook_file = use_hook.then(|| {
        if let Some(file) = request.session_file {
            hook_file_for(file)
        } else if let Some(id) = request.session_id {
            crate::config::agent_dir().join(format!(".agy-hook-{id}.json"))
        } else {
            crate::config::agent_dir().join(format!(".agy-hook-ephemeral-{}.json", Uuid::now_v7()))
        }
    });

    // Ensure live child matches (generation, provider_key, conversation_id, model, effort, yolo, cwd, hook_file).
    let reuse_live = slot.live.as_ref().is_some_and(|live| {
        live.generation == current_gen
            && live.child.stdin.is_some()
            && live.child.status.is_none()
            && live.provider_key == provider_key
            && resuming_conv.as_deref() == Some(live.conversation_id.as_str())
            && live.model_id == request.model.id
            && live.effort == effort
            && live.yolo == request.yolo
            && live.cwd == request.cwd
            && live.hook_file == target_hook_file
    });
    if !reuse_live {
        slot.close_live().await;
        match spawn_agy_child(request, Conversation::Live(resuming_conv.as_deref()), effort.as_deref(), target_hook_file.as_deref()) {
            Ok(child) => {
                slot.live = Some(LiveChild {
                    child,
                    generation: current_gen,
                    provider_key: provider_key.clone(),
                    conversation_id: resuming_conv.clone().unwrap_or_default(),
                    model_id: request.model.id.clone(),
                    effort: effort.clone(),
                    yolo: request.yolo,
                    cwd: request.cwd.to_path_buf(),
                    hook_file: target_hook_file.clone(),
                });
            }
            Err(err) => {
                output.stop_reason = StopReason::Error;
                output.request_not_sent = true;
                output.error_message = Some(format!("Could not start agy: {err}"));
                return output;
            }
        }
    }

    // Publish or clear the PreInvocation hook payload and any stale ack BEFORE committing
    // `in_flight` / writing to stdin.
    let hook_injected = !hook_steps.is_empty();
    let hook_nonce = hook_injected.then(|| Uuid::now_v7().to_string());
    let hook_ack_file = target_hook_file.as_deref().map(hook_ack_file_for);
    if let Some(ack_path) = &hook_ack_file {
        let _ = fs::remove_file(ack_path);
    }
    if let Some(hook_path) = &target_hook_file {
        if let Some(nonce) = &hook_nonce {
            let payload = HookPayload {
                nonce: nonce.clone(),
                expected_conversation_id: resuming_conv.clone(),
                expected_cwd: Some(canonical_cwd_string(request.cwd)),
                steps: hook_steps,
            };
            if let Err(err) = write_hook_payload(hook_path, &payload) {
                output.stop_reason = StopReason::Error;
                output.request_not_sent = true;
                output.error_message = Some(err);
                return output;
            }
        } else {
            let _ = fs::remove_file(hook_path);
        }
    }

    // Sync the session journal BEFORE replacing any recovered `in_flight` marker on disk, then
    // atomically commit the new turn's `in_flight` marker in ONE single `save_record` call right
    // before writing the first byte to child stdin.
    if pending_journal_sync
        && let Some(file) = request.session_file
        && let Err(err) = File::open(file).and_then(|f| f.sync_all())
    {
        if let Some(hook_path) = &target_hook_file {
            let _ = fs::remove_file(hook_path);
        }
        output.stop_reason = StopReason::Error;
        output.request_not_sent = true;
        output.error_message = Some(format!("Could not sync session journal during agy recovery: {err}"));
        return output;
    }
    let turn_id = Uuid::now_v7().to_string();
    record.provider_key = provider_key;
    let verified_tools = if can_resume {
        !record.tool_results_hash.is_empty()
    } else if seeded {
        !record.tool_results_hash.is_empty()
    } else {
        record.seed.is_none() || !record.tool_results_hash.is_empty()
    };
    let warm_summary_safe = if can_resume || seeded {
        record.warm_summary_safe && !record.tool_results_hash.is_empty()
    } else {
        migration_complete && (record.seed.is_none() || record.warm_summary_safe)
    };
    record.in_flight = Some(InFlight {
        compacted: false,
        harness_delivered: false,
        verified_tools,
        warm_summary_safe,
        sent_tool_results_hash: tool_results_hash(request.messages),
        turn_id: turn_id.clone(),
        prints: sending_prints,
        conversation_id: resuming_conv.clone().unwrap_or_default(),
    });
    if let Err(err) = persist(&entry.memory, request.session_file, &record) {
        if let Some(hook_path) = &target_hook_file {
            let _ = fs::remove_file(hook_path);
        }
        output.stop_reason = StopReason::Error;
        output.request_not_sent = true;
        output.error_message = Some(err);
        return output;
    }
    output.response_id = Some(turn_id.clone());

    let wire_msg = json!({
        "event": "user",
        "message": { "content": prompt_text }
    });
    let live = slot.live.as_mut().expect("live child present");
    let mut local_cancelled = false;
    let write_outcome = tokio::select! {
        biased;
        () = request.cancel.cancelled() => {
            local_cancelled = true;
            Err("cancelled while writing prompt to agy".to_string())
        }
        res = live.child.write(&wire_msg) => res,
    };
    if let Err(err) = write_outcome {
        // Delivery is uncertain (partial write possible): interrupt/reap child and preserve
        // uncertain-delivery semantics (`request_not_sent = false`).
        interrupt_group(&live.child);
        let tail = live.child.stderr_so_far();
        slot.close_live().await;
        output.request_not_sent = false;
        if local_cancelled {
            output.stop_reason = StopReason::Aborted;
        } else {
            output.stop_reason = StopReason::Error;
            output.error_message = Some(if tail.is_empty() {
                format!("Failed writing prompt to agy: {err}")
            } else {
                format!("Failed writing prompt to agy: {err} ({tail})")
            });
        }
        return output;
    }

    emit(StreamEvent::Start);
    let mut reducer = TurnReducer::new(
        turn_id,
        resuming_conv.clone(),
        request.yolo,
        request.model.context_window,
    );
    reducer.prior_context = record.used;
    let mut should_close_child = false;
    let mut save_error: Option<String> = None;

    let persist_progress = |record: &mut Record, live: &mut LiveChild, reducer: &TurnReducer, done: bool| -> Result<(), String> {
        let inflight = record.in_flight.as_mut().expect("turn was staged");
        let new_drop = reducer.compacted && !inflight.compacted;
        let hook_confirmed = match (&hook_nonce, &hook_ack_file) {
            (Some(nonce), Some(ack)) => hook_acked(ack, nonce, reducer.observed_conversation.as_deref()),
            _ => true,
        };
        // Never bind a fresh/seeded conversation ID or retire `record.seed` before the hook ack
        // proves agy actually received the injected system prompt / compaction checkpoint.
        let changed_id = reducer
            .observed_conversation
            .as_ref()
            .filter(|conv| *conv != &record.conversation_id && hook_confirmed);
        let changed_usage = done && reducer.last_step_context.is_some() && reducer.last_step_context != record.used;
        let accepted = done && reducer.result_status.as_deref() == Some("SUCCESS") && reducer.conversation_mismatch.is_none() && reducer.permission_error.is_none();
        // Once the PreInvocation hook `.ack` confirms agy injected SYSTEM_MESSAGE into this
        // conversation, persist `system_prompt_hash` immediately so aborting and resuming the
        // same conversation does not re-inject the system prompt on every resumed turn.
        let harness_now_delivered = if hook_injected {
            hook_confirmed && system_prompt_fully_delivered && reducer.observed_conversation.is_some()
        } else {
            accepted && system_prompt_fully_delivered
        };
        let changed_harness = harness_now_delivered && !inflight.harness_delivered;
        let changed_prompt = harness_now_delivered && system_prompt_hash != record.system_prompt_hash;
        if new_drop || changed_id.is_some() || changed_usage || changed_prompt || changed_harness {
            if changed_harness { inflight.harness_delivered = true; }
            if changed_prompt { record.system_prompt_hash.clone_from(&system_prompt_hash); }
            if let Some(conv) = changed_id {
                record.conversation_id.clone_from(conv);
                record.seed = None;
                live.conversation_id.clone_from(conv);
                inflight.conversation_id.clone_from(conv);
            }
            record.used = reducer.last_step_context.or(record.used);
            inflight.compacted |= new_drop;
            record.compacted |= new_drop;
            persist(&entry.memory, request.session_file, record)?;
        }
        Ok(())
    };

    loop {
        let next = tokio::select! {
            biased;
            () = request.cancel.cancelled() => {
                local_cancelled = true;
                None
            }
            line = live.child.next_line(Some(MAX_FRAME_BYTES)) => Some(line),
        };
        match next {
            None => {
                interrupt_group(&live.child);
                let deadline = tokio::time::Instant::now() + INTERRUPT_GRACE;
                while let Ok(Some(line)) = timeout(
                    deadline.saturating_duration_since(tokio::time::Instant::now()),
                    live.child.next_line(Some(MAX_FRAME_BYTES)),
                )
                .await
                {
                    if let Ok(val) = serde_json::from_str::<Value>(&line) {
                        let done = reducer.apply(&val, &mut emit);
                        if let Err(err) = persist_progress(&mut record, live, &reducer, done)
                        {
                            save_error = Some(err);
                            break;
                        }
                        if done {
                            break;
                        }
                    }
                }
                should_close_child = true;
                break;
            }
            Some(None) => {
                should_close_child = true;
                break;
            }
            Some(Some(line)) => {
                if line.trim().is_empty() {
                    continue;
                }
                let Ok(val) = serde_json::from_str::<Value>(&line) else {
                    continue;
                };
                let done = reducer.apply(&val, &mut emit);
                if let Err(err) = persist_progress(&mut record, live, &reducer, done)
                {
                    save_error = Some(err);
                    should_close_child = true;
                    break;
                }
                if reducer.permission_error.is_some() || reducer.conversation_mismatch.is_some() {
                    should_close_child = true;
                    break;
                }
                if done {
                    if !matches!(reducer.result_status.as_deref(), Some("SUCCESS")) {
                        should_close_child = true;
                    }
                    break;
                }
            }
        }
    }

    let final_hook_confirmed = match (&hook_nonce, &hook_ack_file) {
        (Some(nonce), Some(ack)) => hook_acked(ack, nonce, reducer.observed_conversation.as_deref()),
        _ => true,
    };
    if let Some(hook_path) = &target_hook_file {
        let _ = fs::remove_file(hook_path);
    }
    if let Some(ack_path) = &hook_ack_file {
        let _ = fs::remove_file(ack_path);
    }
    if hook_injected
        && !final_hook_confirmed
        && !local_cancelled
        && save_error.is_none()
        && reducer.result_status.as_deref() == Some("SUCCESS")
    {
        should_close_child = true;
        save_error = Some("agy completed the turn without invoking piccosta's PreInvocation hook; system prompt/checkpoint was not delivered.".into());
    }
    let stderr_tail = if should_close_child {
        live.child.stderr_so_far()
    } else {
        String::new()
    };
    if should_close_child {
        slot.close_live().await;
    }

    reducer.finish(&mut output, local_cancelled, save_error, &mut emit);
    if local_cancelled && output.stop_reason == StopReason::Stop { output.stop_reason = StopReason::Aborted; }
    if output.stop_reason == StopReason::Error
        && !stderr_tail.is_empty()
        && let Some(msg) = output.error_message.as_mut()
        && !msg.contains(&stderr_tail)
    {
        msg.push_str(&format!(" ({stderr_tail})"));
    }
    output
}

// Called by `agent.rs` AFTER the journal appends the turn's assistant + external results.
// Strictly bound to `in_flight.turn_id`: a local `request_not_sent` refusal that never wrote
// `in_flight` has `response_id == None` and leaves any earlier crash marker completely untouched.
// Syncs the journal BEFORE updating the sidecar so crash ordering is durable.
pub fn checkpoint(session: &Session, assistant: &AssistantMessage) -> Result<(), String> {
    let file = session.file();
    let Some(turn_id) = assistant.response_id.as_deref() else {
        return Ok(());
    };
    let entry = slot_for(session.id());
    let mut record = load(&entry.memory, file)?;
    let Some(inflight) = record.in_flight.as_ref() else {
        return Ok(());
    };
    if inflight.turn_id != turn_id {
        return Ok(());
    }
    session
        .sync()
        .map_err(|err| format!("Could not sync session journal before agy checkpoint: {err}"))?;
    let verified_tools = inflight.verified_tools;
    let warm_summary_safe = inflight.warm_summary_safe;
    let inflight_compacted = inflight.compacted;
    let harness_delivered = inflight.harness_delivered;
    if assistant.stop_reason == StopReason::Stop && !assistant.request_not_sent {
        record.seed = None;
        record.compacted = inflight_compacted || (record.compacted && !harness_delivered);
    }
    record.in_flight = None;
    if !assistant.request_not_sent && record.seed.is_none() {
        let model_messages = crate::message::to_model_messages(
            &session.context().messages,
            session.header().notice_token.as_deref(),
        );
        let protected: HashSet<&str> = record.prints.iter().map(String::as_str).collect();
        record.prints = canonical_history_prints(&model_messages, &protected);
        if verified_tools {
            record.tool_results_hash = tool_results_hash(&model_messages);
        } else {
            record.tool_results_hash.clear();
        }
        record.warm_summary_safe = warm_summary_safe && verified_tools;
    }
    persist(&entry.memory, file, &record)
}

fn retire(session_id: &str) -> Option<(Arc<AsyncMutex<SessionSlot>>, u64)> {
    SESSIONS.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
        .get_mut(session_id).map(SessionEntrySlot::retire)
}

pub async fn close_async(session_id: &str) {
    if let Some((slot, target_gen)) = retire(session_id) {
        slot.lock().await.close_live_before(target_gen).await;
    }
}

pub fn close(session_id: &str) {
    if let Some((slot, target_gen)) = retire(session_id) {
        let handle = tokio::spawn(async move {
            let mut guard = slot.lock().await;
            guard.close_live_before(target_gen).await;
        });
        let mut closing = CLOSING.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        closing.retain(|h| !h.is_finished());
        closing.push(handle);
    }
}

pub fn stop(session_id: &str) {
    close(session_id);
}

pub async fn shutdown() {
    let pending: Vec<tokio::task::JoinHandle<()>> = {
        let mut closing = CLOSING.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        std::mem::take(&mut *closing)
    };
    for handle in pending {
        let _ = handle.await;
    }
    let slots: Vec<_> = SESSIONS.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
        .values_mut().map(SessionEntrySlot::retire).collect();
    for (slot, target_gen) in slots {
        slot.lock().await.close_live_before(target_gen).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::{AgentMessage, InputOrigin, UserMessage};

    fn test_model(provider: &str, id: &str) -> crate::model::Model {
        crate::model::Model {
            id: id.into(),
            name: id.into(),
            api: API.into(),
            provider: provider.into(),
            base_url: String::new(),
            interactive_only: false,
            reasoning: true,
            input: vec!["text".into()],
            cost: crate::model::ModelCost::default(),
            context_window: 1_000_000,
            max_tokens: 65_536,
            max_input_tokens: None,
            input_limits: None,
            headers: None,
            compat: None,
            thinking_level_map: None,
            service_tier: None,
        }
    }

    #[test]
    fn parse_offered_models_filters_before_normalizing_and_preserves_efforts() {
        let stdout = "\
\r⠋ Fetching available models...\rgemini-4-neon-high             Gemini 4 Neon (High)
gemini-4-neon-xhigh            Gemini 4 Neon (XHigh)
gemini-4-neon-low              Gemini 4 Neon (Low)
gemini-pro-orchestrator-neon   Orchestrator (Neon)
claude-opus-5-5-high           Claude Opus 5.5 (High)
";
        let cfg = ProviderConfig {
            model_filter: Some("^gemini-4-neon-(high|xhigh)$".into()),
            interactive_only: true,
            ..ProviderConfig::default()
        };
        let models = parse_offered_models(stdout, &cfg).unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0]["id"], "gemini-4-neon");
        assert_eq!(models[0]["name"], "Gemini 4 Neon");
        assert_eq!(models[0]["api"], API);
        assert_eq!(models[0]["interactiveOnly"], true);
        let map = models[0]["thinkingLevelMap"].as_object().unwrap();
        assert_eq!(map["high"], "high");
        assert_eq!(map["xhigh"], "xhigh");
        assert!(map["low"].is_null());
        assert!(map["off"].is_null());
    }

    #[test]
    fn reducer_flushes_pre_tool_text_reconciles_final_only_response_and_tracks_usage() {
        let mut reducer = TurnReducer::new("t1".into(), None, true, 1_000_000);
        let mut events = Vec::new();
        let mut emit = |ev: StreamEvent| events.push(ev);

        reducer.apply(&json!({"event":"init","conversation_id":"conv-1","init":{"permission_mode":"always-proceed"}}), &mut emit);
        reducer.apply(&json!({"event":"step_update","step_update":{"conversation_id":"conv-1","step_index":1,"state":"ACTIVE","step_type":"agent_response","text_delta":"Checking..."}}), &mut emit);
        reducer.apply(&json!({"event":"step_update","step_update":{"conversation_id":"conv-1","step_index":1,"state":"DONE","step_type":"agent_response","usage":{"input_tokens":10000,"output_tokens":40,"thinking_tokens":20,"cache_read_tokens":0}}}), &mut emit);
        reducer.apply(&json!({"event":"step_update","step_update":{"conversation_id":"conv-1","step_index":2,"state":"DONE","step_type":"tool","tool_name":"run_command","tool_info":{"name":"run_command","parameters":{"CommandLine":"echo ok"},"output":"ok\n"}}}), &mut emit);
        reducer.apply(&json!({"event":"step_update","step_update":{"conversation_id":"conv-1","step_index":2,"state":"DONE","step_type":"tool","tool_name":"run_command","tool_info":{"name":"run_command","parameters":{},"output":"dup"}}}), &mut emit);
        reducer.apply(&json!({"event":"step_update","step_update":{"conversation_id":"conv-1","step_index":3,"state":"DONE","step_type":"agent_response","usage":{"input_tokens":2000,"output_tokens":10,"thinking_tokens":0,"cache_read_tokens":9000}}}), &mut emit);
        let done = reducer.apply(&json!({"event":"result","result":{"conversation_id":"conv-1","status":"SUCCESS","response":"FINAL ANSWER"}}), &mut emit);
        assert!(done);

        let model = test_model("antigravity", "gemini-4-neon");
        let mut out = new_output(&model, API);
        reducer.finish(&mut out, false, None, &mut emit);

        assert_eq!(out.stop_reason, StopReason::Stop);
        assert_eq!(out.content, vec![Content::text("FINAL ANSWER")]);
        let steps: Vec<_> = events.iter().filter(|e| matches!(e, StreamEvent::ExternalStep { .. })).collect();
        assert_eq!(steps.len(), 1);
        assert_eq!(out.usage.input, 12_000);
        assert_eq!(out.usage.cache_read, 9_000);
        assert_eq!(out.usage.output, 50);
        assert_eq!(out.usage.reported.as_ref().unwrap()["used"], 11_000);
    }

    #[test]
    fn reducer_preserves_provider_error_and_rejects_unexpected_yolo() {
        let mut reducer = TurnReducer::new("t2".into(), None, false, 1_000_000);
        let mut emit = |_| {};
        reducer.apply(&json!({"event":"init","conversation_id":"c2","init":{"permission_mode":"always-proceed"}}), &mut emit);
        assert!(reducer.permission_error.is_some());

        let model = test_model("antigravity", "m");
        let mut r2 = TurnReducer::new("t3".into(), None, true, 1_000_000);
        r2.apply(&json!({"event":"result","result":{"conversation_id":"c3","status":"ERROR","error":"interrupted"}}), &mut emit);
        let mut out_err = new_output(&model, API);
        r2.finish(&mut out_err, false, None, &mut emit);
        assert_eq!(out_err.stop_reason, StopReason::Error);

        let mut r3 = TurnReducer::new("t4".into(), None, true, 1_000_000);
        r3.apply(&json!({"event":"result","result":{"conversation_id":"c4","status":"ERROR","error":"interrupted"}}), &mut emit);
        let mut out_abort = new_output(&model, API);
        r3.finish(&mut out_abort, true, None, &mut emit);
        assert_eq!(out_abort.stop_reason, StopReason::Aborted);
    }

    #[test]
    fn sidecar_distinguishes_corrupt_preserves_parent_mode_and_protects_in_flight() {
        let dir = std::env::temp_dir().join(format!("agy-unit-{}", Uuid::now_v7()));
        fs::create_dir_all(&dir).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
        }
        let session_path = dir.join("sess.jsonl");
        let mut session = Session::create(&dir, Some(&session_path));
        session
            .append_message(AgentMessage::User(UserMessage::new("hi", vec![], InputOrigin::keyboard())))
            .unwrap();

        // Missing sidecar -> Ok(default).
        assert_eq!(load_record(Some(&session_path)).unwrap(), Record::default());

        // Save with in_flight and verify parent directory mode stays 0755 (not 0700!).
        let rec = Record {
            version: RECORD_VERSION,
            provider_key: "pk1".into(),
            conversation_id: "conv-1".into(),
            prints: vec![],
            in_flight: Some(InFlight {
                compacted: false,
                turn_id: "turn-orig".into(),
                prints: vec!["p1".into()],
                conversation_id: "conv-1".into(),
                ..InFlight::default()
            }),
            ..Record::default()
        };
        save_record(Some(&session_path), &rec).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o755, "save_record must not chmod existing parent dir");
            let file_mode = fs::metadata(sidecar(&session_path)).unwrap().permissions().mode() & 0o777;
            assert_eq!(file_mode, 0o600, "sidecar file itself must be private 0600");
        }

        // Local refusal (`response_id == None`, `request_not_sent == true`) MUST NOT clear in_flight!
        let model = test_model("antigravity", "gemini-4-neon");
        let mut local_refusal = new_output(&model, API);
        local_refusal.stop_reason = StopReason::Error;
        local_refusal.request_not_sent = true;
        checkpoint(&session, &local_refusal).unwrap();
        let after_refusal = load_record(Some(&session_path)).unwrap();
        assert!(after_refusal.in_flight.is_some(), "local refusal must never erase earlier in_flight marker");

        // Corrupt sidecar -> Err (never treated as missing/fresh!).
        fs::write(sidecar(&session_path), "{not valid json").unwrap();
        assert!(load_record(Some(&session_path)).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn canonical_history_skips_locally_rejected_image_turns_and_detects_intervening_provider() {
        let model_agy = test_model("antigravity", "gemini-4-neon");
        let mut model_codex = test_model("openai-codex", "gpt-6.2-sol");
        model_codex.api = "openai-codex-responses".into();

        let u1 = Message::User(UserMessage::new("turn 1", vec![], InputOrigin::keyboard()));
        let mut a1 = new_output(&model_agy, API);
        a1.stop_reason = StopReason::Stop;
        a1.content = vec![Content::text("ok 1")];
        // Rejected batched turn: [image user, text user] + request_not_sent error assistant.
        let mut u_img = UserMessage::new("", vec![], InputOrigin::keyboard());
        u_img.content = TextOrBlocks::Blocks(vec![Content::Image { data: "AA==".into(), mime_type: "image/png".into() }]);
        let u_batched_text = Message::User(UserMessage::new("batched with image", vec![], InputOrigin::keyboard()));
        let mut a_rej = new_output(&model_agy, API);
        a_rej.stop_reason = StopReason::Error;
        a_rej.request_not_sent = true;
        let u2 = Message::User(UserMessage::new("turn 2 text", vec![], InputOrigin::keyboard()));

        let empty = HashSet::new();
        let msgs = vec![u1.clone(), Message::Assistant(a1.clone()), Message::User(u_img), u_batched_text, Message::Assistant(a_rej), u2.clone()];
        let hist = canonical_history(&msgs, &empty);
        // Should contain [u1, a1, u2] — BOTH user messages in the rejected batch skipped!
        assert_eq!(hist.len(), 3);
        assert!(matches!(hist[2], HistoryItem::User { .. }));

        // Intervening other-provider turn adds an Assistant in the suffix -> detected!
        let mut a2_codex = new_output(&model_codex, "openai-codex-responses");
        a2_codex.stop_reason = StopReason::Stop;
        a2_codex.content = vec![Content::text("codex reply")];
        let u3 = Message::User(UserMessage::new("turn 3 back to agy", vec![], InputOrigin::keyboard()));
        let mixed = vec![u1, Message::Assistant(a1), u2, Message::Assistant(a2_codex), u3];
        let hist_mixed = canonical_history(&mixed, &empty);
        assert_eq!(hist_mixed.len(), 5);
        assert!(matches!(hist_mixed[3], HistoryItem::Assistant { .. }));
    }

    #[test]
    fn migration_history_and_isolated_summary_stay_under_agy_limit_and_keep_recent_tail() {
        let model = test_model("antigravity", "gemini-4-neon");
        let mut msgs = Vec::new();
        let summary_user = UserMessage::new(
            &format!("{}Baseline goal: keep neon fast{}", crate::message::COMPACTION_SUMMARY_PREFIX, crate::message::COMPACTION_SUMMARY_SUFFIX),
            vec![],
            InputOrigin::Unknown,
        );
        msgs.push(Message::User(summary_user));
        for i in 0..80 {
            msgs.push(Message::User(UserMessage::new(&format!("old turn {i} {}", "x".repeat(4000)), vec![], InputOrigin::keyboard())));
            let mut reply = new_output(&model, API);
            reply.stop_reason = StopReason::Stop;
            reply.content = vec![Content::text(format!("reply {i}"))];
            msgs.push(Message::Assistant(reply));
            msgs.push(Message::ToolResult(ToolResultMessage {
                tool_call_id: format!("c{i}"),
                tool_name: "bash".into(),
                content: vec![Content::text("T".repeat(12_000))],
                details: None,
                usage: None,
                is_error: false,
                timestamp: 1000 + i as i64,
                duration_ms: None,
            }));
        }
        msgs.push(Message::User(UserMessage::new("RECENT_HIST_MARKER", vec![], InputOrigin::keyboard())));
        let mut last_reply = new_output(&model, API);
        last_reply.stop_reason = StopReason::Stop;
        last_reply.content = vec![Content::text("RECENT_ASSISTANT_MARKER")];
        msgs.push(Message::Assistant(last_reply));
        let live_tail_start = msgs.len();
        msgs.push(Message::User(UserMessage::new("LIVE_USER_PROMPT_NOW", vec![], InputOrigin::keyboard())));

        let live = render_live_tail(&msgs, live_tail_start).unwrap();
        assert_eq!(live, "LIVE_USER_PROMPT_NOW");

        let (mig, complete) = render_migration_history(&msgs, 0, live_tail_start, MAX_MIGRATION_HISTORY_BYTES).unwrap();
        let mig = mig.unwrap();
        assert!(!complete, "truncated migration history must report complete=false");
        assert!(mig.len() <= MAX_MIGRATION_HISTORY_BYTES, "migration len {} > {}", mig.len(), MAX_MIGRATION_HISTORY_BYTES);
        assert!(mig.contains("Baseline goal: keep neon fast"));
        assert!(mig.contains("RECENT_HIST_MARKER"));
        assert!(mig.contains("RECENT_ASSISTANT_MARKER"));
        assert!(!mig.contains("LIVE_USER_PROMPT_NOW"));

        let role = crate::compaction::SUMMARIZATION_SYSTEM_PROMPT;
        let template = "WRITE_CHECKPOINT_TEMPLATE_END";
        let sum = build_isolated_summary_prompt(role, Some("earlier checkpoint"), &msgs, template, AGY_SAFE_PROMPT_BYTES);
        assert!(sum.len() <= AGY_SAFE_PROMPT_BYTES, "summary len {} > {}", sum.len(), AGY_SAFE_PROMPT_BYTES);
        assert!(sum.starts_with(role));
        assert!(sum.ends_with(template));
        assert!(sum.contains("LIVE_USER_PROMPT_NOW"));
        assert!(sum.contains("RECENT_ASSISTANT_MARKER"));
    }
}
