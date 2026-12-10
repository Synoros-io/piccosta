// The cache monitor. After each response piccosta compares what the provider read from its prompt
// cache with the context the turn before had; a turn that had to write most of it again is a miss,
// recorded in the session with the cause it can name, and shown as one line. `piccosta cache`
// lists the recorded misses across every session for the last day (or the hours given).

use crate::message::{AgentMessage, AssistantMessage};
use crate::session::{Session, SessionEntry};
use serde_json::{json, Value};
use std::path::Path;

// The custom entry a miss is recorded as.
pub const MISS_TYPE: &str = "piccosta-cache-miss";
// What counts as a miss, as measured on 2026-11-01: a turn that wrote more than 20K tokens while
// reading less than half of the context the turn before had. Smaller writes are a turn's own new
// tokens; a read that big means the cache held up to some point late in the context.
const MISS_MIN_TOKENS: u64 = 20_000;
const MISS_READ_SHARE: f64 = 0.5;
// The window `piccosta cache` looks at when no hours are given.
const DEFAULT_REPORT_HOURS: i64 = 24;

// A token count the short way: 25.3M, 412k, 980.
pub fn tokens(count: u64) -> String {
    match count {
        1_000_000.. => format!("{:.1}M", count as f64 / 1e6),
        1_000.. => format!("{}k", count / 1_000),
        _ => count.to_string(),
    }
}

// The whole context a response was asked with: what it read from cache, wrote to it, and sent
// uncached.
fn context(message: &AssistantMessage) -> u64 {
    message.usage.input + message.usage.cache_read + message.usage.cache_write
}

// Whether the response in entry `id` missed the cache, and why. Input: the session, the entry, and
// the Claude bridge's reason when that call started a new Claude Code query. Output: the miss as
// the custom entry's data (written, read, before, cause, detail), or None when the turn read at
// least half of the context before it, wrote little, or has no turn before. The cause is what
// changed the request's prefix: a compaction since the turn before, another model, a new system
// message; on the Claude bridge, a gap longer than a query waits for its next message (the cache
// had lapsed), else the new query it started, with why; else it's unknown.
pub fn check(session: &Session, id: &str, current: &AssistantMessage, bridge: Option<String>) -> Option<Value> {
    let entry = session.entry(id)?;
    let written = context(current) - current.usage.cache_read;
    if written <= MISS_MIN_TOKENS {
        return None;
    }
    // Multi-step external agents (agy-stream) report cumulative token sums across all internal
    // tool steps in a turn, so a short 2-step turn after a 20-step turn can have `cache_read`
    // smaller than `before` even when 98%+ of the current turn hit cache.
    if current.usage.cache_read >= written.saturating_mul(4) {
        return None;
    }
    // Walk back to the last response that had a context (one stopped before any usage came has
    // none), noting what came between.
    let (mut compacted, mut pruned, mut context_edited, mut prompt_changed) = (false, false, false, false);
    let mut parent = entry.parent_id();
    let previous = loop {
        let entry = session.entry(parent?)?;
        match entry {
            SessionEntry::Message { message: AgentMessage::Assistant(previous), .. } if context(previous) > 0 => break previous,
            SessionEntry::Compaction { .. } => compacted = true,
            SessionEntry::Custom { custom_type, .. } if custom_type == crate::prune::RECORD_TYPE => pruned = true,
            SessionEntry::ContextEdit { .. } => context_edited = true,
            SessionEntry::Message { message: AgentMessage::System(_), .. } => prompt_changed = true,
            _ => {}
        }
        parent = entry.parent_id();
    };
    let before = context(previous);
    if current.usage.cache_read as f64 >= before as f64 * MISS_READ_SHARE {
        return None;
    }
    let gap_ms = current.timestamp - previous.timestamp;
    let bridged = current.provider == crate::provider::claude::PROVIDER;
    let (cause, detail) = if compacted {
        ("compaction", None)
    } else if (&previous.provider, &previous.model) != (&current.provider, &current.model) {
        ("model change", None)
    } else if pruned {
        ("prune", None)
    } else if context_edited {
        ("context edit", None)
    } else if prompt_changed {
        ("prompt change", None)
    } else if bridged && gap_ms > crate::provider::claude::hold_time().as_millis() as i64 {
        ("cache expired", Some(format!("idle {} min", gap_ms / 60_000)))
    } else {
        (if bridge.is_some() { "query restart" } else { "unknown" }, bridge)
    };
    Some(json!({"written": written, "read": current.usage.cache_read, "before": before, "cause": cause, "detail": detail}))
}

// A miss as one line: "cache miss: 412k written, 4k read of 430k (cache expired: idle 72 min)".
pub fn line(miss: &Value) -> String {
    let number = |key: &str| miss[key].as_u64().unwrap_or(0);
    let detail = miss["detail"].as_str().map(|detail| format!(": {detail}")).unwrap_or_default();
    format!("cache miss: {} written, {} read of {} ({}{detail})", tokens(number("written")), tokens(number("read")), tokens(number("before")), miss["cause"].as_str().unwrap_or("unknown"))
}

// `piccosta cache [hours]`: every miss recorded in the last `hours` (24 when not given) across
// sessions, subagents' included, totals by cause first, then each one, oldest first.
pub fn report(agent_dir: &Path, hours: Option<&str>) -> String {
    let hours = hours.and_then(|hours| hours.parse().ok()).unwrap_or(DEFAULT_REPORT_HOURS);
    let since = crate::clock::now_ms() - hours * 60 * 60 * 1000;
    let changed_since = std::time::UNIX_EPOCH + std::time::Duration::from_millis(since.max(0) as u64);
    let files = crate::session::index::folders(agent_dir).into_iter().flat_map(|folder| [crate::session::index::in_folder(&folder), crate::session::index::in_folder(&folder.join("subagents"))]).flatten()
        .filter(|path| path.metadata().and_then(|metadata| metadata.modified()).is_ok_and(|modified| modified >= changed_since)).collect::<Vec<_>>();
    let mut index = crate::session::index::Index::open(agent_dir);
    let mut misses = index.misses(&files, since);
    index.save();
    misses.sort_by_key(|(time, ..)| *time);
    let written = |miss: &Value| miss["written"].as_u64().unwrap_or(0);
    let mut causes: Vec<(&str, u64, usize)> = Vec::new();
    for (_, _, miss) in &misses {
        let cause = miss["cause"].as_str().unwrap_or("unknown");
        match causes.iter_mut().find(|(name, ..)| *name == cause) {
            Some((_, total, count)) => (*total, *count) = (*total + written(miss), *count + 1),
            None => causes.push((cause, written(miss), 1)),
        }
    }
    causes.sort_by_key(|(_, total, _)| std::cmp::Reverse(*total));
    let total: u64 = misses.iter().map(|(_, _, miss)| written(miss)).sum();
    let mut lines = vec![format!("cache misses in the last {hours} h (times UTC): {} turns, {} tokens written again", misses.len(), tokens(total))];
    lines.extend(causes.iter().map(|(cause, total, count)| format!("  {cause:<16} {:>7}  {count} turns", tokens(*total))));
    lines.push(String::new());
    for (time, project, miss) in &misses {
        let when = crate::clock::iso_from_ms(*time);
        lines.push(format!("{} {project:<20} {}", when[..16.min(when.len())].replace('T', " "), line(miss).trim_start_matches("cache miss: ")));
    }
    lines.join("\n") + "\n"
}
