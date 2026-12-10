// Fleet-wide session telemetry for context estimation, Tier 1 pruning, and Tier 2 compaction.
//
// `piccosta telemetry [hours] [--json]` scans every session JSONL under `<agent dir>/sessions/`
// modified within the window (default 168 h / 7 days) and aggregates per provider:
// - peak context composition (toolCall arguments, large/small tool results, assistant text, thinking)
// - context-meter accuracy vs provider-reported input tokens (pre-edit and post-edit percentiles)
// - Tier 1 curate/prune funnel (ok/error breakdown, commits, skips/insufficients, predicted vs actual)
// - Tier 2 compaction counts and average pre-compaction size.

use regex::Regex;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::LazyLock;
use std::time::{Duration, SystemTime};

const DEFAULT_REPORT_HOURS: u64 = 168;
// Minimum reported context size for meter-drift sampling, avoiding small-turn tokenization noise.
const METER_SAMPLE_MIN_TOKENS: u64 = 30_000;
// Thresholds for peak-context reporting and big vs small tool-result buckets (600 est tok ~ 2400 chars).
const BIG_SESSION_TOKENS: u64 = 150_000;
const LARGE_SESSION_TOKENS: u64 = 300_000;
const BIG_RESULT_CHARS: usize = 2_400;

static METER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\[context: ([0-9]+(?:\.[0-9]+)?k?)/([0-9]+(?:\.[0-9]+)?k?) \(").expect("valid meter regex")
});

fn parse_meter_tokens(raw: &str) -> Option<f64> {
    if let Some(prefix) = raw.strip_suffix('k') {
        prefix.parse::<f64>().ok().map(|v| v * 1_000.0)
    } else {
        raw.parse::<f64>().ok()
    }
}

#[derive(Default)]
struct ProviderStats {
    sessions: u64,
    sessions_ge_150k: u64,
    sessions_ge_300k: u64,
    prunes: u64,
    prune_spans: u64,
    prune_span_steps: u64,
    prune_dropped: u64,
    prune_noted: u64,
    prune_calls_trimmed: u64,
    prune_diag: BTreeMap<String, u64>,
    curate_ok: u64,
    curate_err: u64,
    curate_err_notes: BTreeMap<String, u64>,
    compactions: u64,
    compaction_before_sum: u64,
    // (tokens_before, predicted_after, actual_next_reported)
    prune_outcomes: Vec<(u64, u64, Option<u64>)>,
    meter_err_pre: Vec<f64>,
    meter_err_post: Vec<f64>,
    // Composition shares across sessions >= 150k: (toolcall, tr_big, tr_small, asst_text, thinking, sig_chars)
    peak_comp: Vec<(f64, f64, f64, f64, f64, f64)>,
}

fn collect_jsonl(dir: &Path, cutoff: Option<SystemTime>, out: &mut Vec<std::path::PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_jsonl(&path, cutoff, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("jsonl") {
            let keep = match (cutoff, entry.metadata().and_then(|m| m.modified()).ok()) {
                (Some(limit), Some(modified)) => modified >= limit,
                _ => true,
            };
            if keep {
                out.push(path);
            }
        }
    }
}

fn percentiles(values: &[f64]) -> Option<(f64, f64, f64, f64, f64)> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let at = |frac: f64| -> f64 {
        let idx = ((sorted.len() - 1) as f64 * frac).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    };
    Some((sorted[0], at(0.10), at(0.50), at(0.90), *sorted.last().unwrap()))
}

fn scan_session(path: &Path, by_provider: &mut BTreeMap<String, ProviderStats>) {
    let Ok(text) = fs::read_to_string(path) else { return };
    let mut provider = String::from("unknown");
    let mut max_reported: u64 = 0;
    // Pending meter reading emitted at the end of a tool turn, paired against the NEXT assistant
    // response's reported input tokens (since the meter estimates that next request's size).
    let mut pending_meter: Option<(f64, bool)> = None;
    let mut seen_edit_since_usage = false;
    let mut pending_prune: Option<(u64, u64)> = None;

    // Live per-entry char buckets in the current compaction era so ContextEdits update the active
    // mix and `peak_snapshot` captures the mix at `max_reported`, not after a later compaction.
    let mut toolcall_chars: usize = 0;
    let mut tr_big_chars: usize = 0;
    let mut tr_small_chars: usize = 0;
    let mut asst_text_chars: usize = 0;
    let mut thinking_chars: usize = 0;
    let mut thinking_sig_chars: usize = 0;
    let mut user_chars: usize = 0;
    // Per-entry char contributions `(toolcall, tr_big, tr_small, asst_text, thinking, sig, user)`
    // so ContextEdit omissions/replacements accurately update peak composition for ALL roles.
    let mut entry_chars: std::collections::HashMap<String, (usize, usize, usize, usize, usize, usize, usize)> = std::collections::HashMap::new();
    let mut peak_snapshot: Option<(f64, f64, f64, f64, f64, f64)> = None;

    let mut had_any_entry = false;

    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let Ok(entry) = serde_json::from_str::<Value>(line) else { continue };
        had_any_entry = true;
        let kind = entry.get("type").and_then(Value::as_str).unwrap_or_default();
        match kind {
            "model_change" => {
                if let Some(p) = entry.get("provider").and_then(Value::as_str) {
                    provider = p.to_string();
                }
            }
            "compaction" => {
                let stats = by_provider.entry(provider.clone()).or_default();
                stats.compactions += 1;
                if let Some(before) = entry.get("tokensBefore").and_then(Value::as_u64) {
                    stats.compaction_before_sum += before;
                }
                pending_meter = None;
                seen_edit_since_usage = false;
                toolcall_chars = 0;
                tr_big_chars = 0;
                tr_small_chars = 0;
                asst_text_chars = 0;
                thinking_chars = 0;
                thinking_sig_chars = 0;
                user_chars = 0;
                entry_chars.clear();
            }
            "context_edit" => {
                seen_edit_since_usage = true;
                if let Some(tid) = entry.get("targetId").and_then(Value::as_str)
                    && let Some((tc, tb, ts, at, th, sig, us)) = entry_chars.remove(tid)
                {
                    toolcall_chars = toolcall_chars.saturating_sub(tc);
                    tr_big_chars = tr_big_chars.saturating_sub(tb);
                    tr_small_chars = tr_small_chars.saturating_sub(ts);
                    asst_text_chars = asst_text_chars.saturating_sub(at);
                    thinking_chars = thinking_chars.saturating_sub(th);
                    thinking_sig_chars = thinking_sig_chars.saturating_sub(sig);
                    user_chars = user_chars.saturating_sub(us);
                    let new_len = entry
                        .pointer("/replacement/content")
                        .map_or(0, |c| c.to_string().len());
                    if new_len > 0 {
                        let next = if us > 0 {
                            user_chars += new_len;
                            (0, 0, 0, 0, 0, 0, new_len)
                        } else if tb > 0 || ts > 0 {
                            if new_len >= BIG_RESULT_CHARS {
                                tr_big_chars += new_len;
                                (0, new_len, 0, 0, 0, 0, 0)
                            } else {
                                tr_small_chars += new_len;
                                (0, 0, new_len, 0, 0, 0, 0)
                            }
                        } else {
                            asst_text_chars += new_len;
                            (0, 0, 0, new_len, 0, 0, 0)
                        };
                        entry_chars.insert(tid.to_string(), next);
                    }
                }
            }
            "custom" => {
                let ct = entry.get("customType").and_then(Value::as_str).unwrap_or_default();
                if ct == crate::prune::RECORD_TYPE
                    && let Some(data) = entry.get("data")
                {
                    let stats = by_provider.entry(provider.clone()).or_default();
                    stats.prunes += 1;
                    stats.prune_spans += data.get("condensedSpans").and_then(Value::as_u64).unwrap_or(0);
                    stats.prune_span_steps += data.get("condensedSteps").and_then(Value::as_u64).unwrap_or(0);
                    stats.prune_dropped += data.get("dropped").and_then(Value::as_u64).unwrap_or(0);
                    stats.prune_noted += data.get("noted").and_then(Value::as_u64).unwrap_or(0);
                    stats.prune_calls_trimmed += data.get("toolCallsTrimmed").and_then(Value::as_u64).unwrap_or(0);
                    if let Some((b, pa)) = pending_prune.take() {
                        stats.prune_outcomes.push((b, pa, None));
                    }
                    let before = data.get("tokensBefore").and_then(Value::as_u64).unwrap_or(0);
                    let after = data.get("tokensAfter").and_then(Value::as_u64).unwrap_or(0);
                    if before > 0 {
                        pending_prune = Some((before, after));
                    }
                } else if ct == crate::prune::DIAG_TYPE
                    && let Some(outcome) = entry.pointer("/data/outcome").and_then(Value::as_str)
                {
                    let stats = by_provider.entry(provider.clone()).or_default();
                    *stats.prune_diag.entry(outcome.to_string()).or_default() += 1;
                }
            }
            "usage" => {
                if entry.get("kind").and_then(Value::as_str) == Some(crate::prune::CURATE_USAGE_KIND) {
                    let p = entry.get("provider").and_then(Value::as_str).unwrap_or(&provider);
                    let stats = by_provider.entry(p.to_string()).or_default();
                    if let Some(note) = entry.get("note").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                        stats.curate_err += 1;
                        *stats.curate_err_notes.entry(note.to_string()).or_default() += 1;
                    } else {
                        stats.curate_ok += 1;
                    }
                }
            }
            "message" => {
                let Some(msg) = entry.get("message") else { continue };
                let role = msg.get("role").and_then(Value::as_str).unwrap_or_default();
                if role == "assistant" {
                    if let Some(p) = msg.get("provider").and_then(Value::as_str) {
                        provider = p.to_string();
                    }
                    let stop = msg.get("stopReason").and_then(Value::as_str).unwrap_or_default();
                    let input = msg.pointer("/usage/input").and_then(Value::as_u64).unwrap_or(0);
                    let cache_read = msg.pointer("/usage/cacheRead").and_then(Value::as_u64).unwrap_or(0);
                    let cache_write = msg.pointer("/usage/cacheWrite").and_then(Value::as_u64).unwrap_or(0);
                    let reported = input + cache_read + cache_write;
                    if reported > 0 && stop != "error" && stop != "aborted" {
                        if let Some((mt, was_post_edit)) = pending_meter.take()
                            && reported >= METER_SAMPLE_MIN_TOKENS
                        {
                            let rel = (mt - reported as f64) / reported as f64;
                            let stats = by_provider.entry(provider.clone()).or_default();
                            if was_post_edit {
                                stats.meter_err_post.push(rel);
                            } else {
                                stats.meter_err_pre.push(rel);
                            }
                        }
                        if reported >= max_reported {
                            max_reported = reported;
                            if max_reported >= BIG_SESSION_TOKENS {
                                let tot = (toolcall_chars + tr_big_chars + tr_small_chars + asst_text_chars + thinking_chars + user_chars).max(1) as f64;
                                peak_snapshot = Some((
                                    toolcall_chars as f64 / tot,
                                    tr_big_chars as f64 / tot,
                                    tr_small_chars as f64 / tot,
                                    asst_text_chars as f64 / tot,
                                    thinking_chars as f64 / tot,
                                    thinking_sig_chars as f64,
                                ));
                            }
                        }
                        if let Some((b, pa)) = pending_prune.take() {
                            by_provider.entry(provider.clone()).or_default().prune_outcomes.push((b, pa, Some(reported)));
                        }
                        seen_edit_since_usage = false;
                    } else {
                        pending_meter = None;
                    }
                    let (mut e_tc, mut e_at, mut e_th, mut e_sig) = (0usize, 0usize, 0usize, 0usize);
                    for block in msg.get("content").and_then(Value::as_array).into_iter().flatten() {
                        match block.get("type").and_then(Value::as_str).unwrap_or_default() {
                            "text" => e_at += block.get("text").and_then(Value::as_str).map_or(0, str::len),
                            "thinking" => {
                                e_th += block.get("thinking").and_then(Value::as_str).map_or(0, str::len);
                                e_sig += block.get("thinkingSignature").and_then(Value::as_str).map_or(0, str::len);
                            }
                            "toolCall" => {
                                e_tc += block.get("arguments").map_or(0, |a| a.to_string().len());
                            }
                            _ => {}
                        }
                    }
                    toolcall_chars += e_tc;
                    asst_text_chars += e_at;
                    thinking_chars += e_th;
                    thinking_sig_chars += e_sig;
                    if let Some(id) = entry.get("id").and_then(Value::as_str) {
                        entry_chars.insert(id.to_string(), (e_tc, 0, 0, e_at, e_th, e_sig, 0));
                    }
                } else if role == "toolResult" {
                    let mut len = 0usize;
                    let mut meter_tok = None;
                    for block in msg.get("content").and_then(Value::as_array).into_iter().flatten() {
                        if let Some(t) = block.get("text").and_then(Value::as_str) {
                            len += t.len();
                            if let Some(cap) = METER_RE.captures(t) {
                                meter_tok = parse_meter_tokens(&cap[1]);
                            }
                        }
                    }
                    let is_big = len >= BIG_RESULT_CHARS;
                    if is_big {
                        tr_big_chars += len;
                    } else {
                        tr_small_chars += len;
                    }
                    if let Some(id) = entry.get("id").and_then(Value::as_str) {
                        entry_chars.insert(id.to_string(), (0, if is_big { len } else { 0 }, if is_big { 0 } else { len }, 0, 0, 0, 0));
                    }
                    if let Some(mt) = meter_tok {
                        pending_meter = Some((mt, seen_edit_since_usage));
                    }
                } else if role == "user" {
                    let ulen = msg.get("content").map_or(0, |c| c.to_string().len());
                    user_chars += ulen;
                    if let Some(id) = entry.get("id").and_then(Value::as_str) {
                        entry_chars.insert(id.to_string(), (0, 0, 0, 0, 0, 0, ulen));
                    }
                }
            }
            _ => {}
        }
    }

    if !had_any_entry {
        return;
    }
    let stats = by_provider.entry(provider).or_default();
    if let Some((b, pa)) = pending_prune {
        stats.prune_outcomes.push((b, pa, None));
    }
    stats.sessions += 1;
    if max_reported >= BIG_SESSION_TOKENS {
        stats.sessions_ge_150k += 1;
        if let Some(snap) = peak_snapshot {
            stats.peak_comp.push(snap);
        }
    }
    if max_reported >= LARGE_SESSION_TOKENS {
        stats.sessions_ge_300k += 1;
    }
}

// Render the fleet-wide context, pruning, and compaction telemetry report for `args`
// (`[hours] [--json]`).
pub fn report(agent_dir: &Path, args: &[String]) -> String {
    let as_json = args.iter().any(|a| a == "--json");
    let hours = args
        .iter()
        .find(|a| !a.starts_with('-'))
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|h| *h > 0)
        .unwrap_or(DEFAULT_REPORT_HOURS);
    let cutoff = SystemTime::now().checked_sub(Duration::from_secs(hours.saturating_mul(3600)));

    let mut files = Vec::new();
    collect_jsonl(&agent_dir.join("sessions"), cutoff, &mut files);
    let mut by_provider: BTreeMap<String, ProviderStats> = BTreeMap::new();
    for path in &files {
        scan_session(path, &mut by_provider);
    }

    if as_json {
        let mut providers_json = serde_json::Map::new();
        for (prov, s) in &by_provider {
            let pct_obj = |vals: &[f64]| {
                percentiles(vals).map(|(min, p10, p50, p90, max)| {
                    json!({"n": vals.len(), "min": min, "p10": p10, "p50": p50, "p90": p90, "max": max})
                })
            };
            let avg_reclaimed = if !s.prune_outcomes.is_empty() {
                let sum: f64 = s.prune_outcomes.iter().map(|(b, pa, _)| 1.0 - (*pa as f64 / (*b).max(1) as f64)).sum();
                Some(sum / s.prune_outcomes.len() as f64)
            } else {
                None
            };
            let pred_errors: Vec<f64> = s
                .prune_outcomes
                .iter()
                .filter_map(|(_, pa, na)| na.filter(|n| *n > 0).map(|n| (*pa as f64 - n as f64) / n as f64))
                .collect();
            providers_json.insert(
                prov.clone(),
                json!({
                    "sessions": s.sessions,
                    "sessionsGe150k": s.sessions_ge_150k,
                    "sessionsGe300k": s.sessions_ge_300k,
                    "prunes": s.prunes,
                    "pruneCondensedSpans": s.prune_spans,
                    "pruneCondensedSteps": s.prune_span_steps,
                    "pruneDropped": s.prune_dropped,
                    "pruneNoted": s.prune_noted,
                    "pruneToolCallsTrimmed": s.prune_calls_trimmed,
                    "pruneDiag": s.prune_diag,
                    "curateOk": s.curate_ok,
                    "curateErr": s.curate_err,
                    "curateErrNotes": s.curate_err_notes,
                    "compactions": s.compactions,
                    "avgCompactionBefore": (s.compactions > 0).then(|| s.compaction_before_sum / s.compactions),
                    "avgPruneReclaimedShare": avg_reclaimed,
                    "prunePredRelErr": pct_obj(&pred_errors),
                    "meterRelErrPreEdit": pct_obj(&s.meter_err_pre),
                    "meterRelErrPostEdit": pct_obj(&s.meter_err_post),
                }),
            );
        }
        return serde_json::to_string_pretty(&json!({
            "hours": hours,
            "sessionsScanned": files.len(),
            "providers": providers_json,
        }))
        .unwrap_or_default()
            + "\n";
    }

    let mut out = format!("piccosta telemetry (last {hours}h, {} sessions scanned)\n", files.len());
    if by_provider.is_empty() {
        out.push_str("No sessions found in this window.\n");
        return out;
    }
    for (prov, s) in &by_provider {
        out.push_str(&format!(
            "\n{prov}: {} sessions (>=150k: {}, >=300k: {}) · prunes: {} (spans {} / {}t, drop {}, note {}, calls {}) · curate: {} ok / {} err · compactions: {}\n",
            s.sessions,
            s.sessions_ge_150k,
            s.sessions_ge_300k,
            s.prunes,
            s.prune_spans,
            s.prune_span_steps,
            s.prune_dropped,
            s.prune_noted,
            s.prune_calls_trimmed,
            s.curate_ok,
            s.curate_err,
            s.compactions,
        ));
        if !s.curate_err_notes.is_empty() {
            let errs: Vec<String> = s.curate_err_notes.iter().map(|(k, v)| format!("{k}×{v}")).collect();
            out.push_str(&format!("  curate errors: {}\n", errs.join(", ")));
        }
        if !s.prune_diag.is_empty() {
            let diags: Vec<String> = s.prune_diag.iter().map(|(k, v)| format!("{k}×{v}")).collect();
            out.push_str(&format!("  prune skips/insufficients: {}\n", diags.join(", ")));
        }
        if !s.prune_outcomes.is_empty() {
            let avg_save = s.prune_outcomes.iter().map(|(b, pa, _)| (1.0 - (*pa as f64 / (*b).max(1) as f64)) * 100.0).sum::<f64>()
                / s.prune_outcomes.len() as f64;
            let pred_errs: Vec<f64> = s
                .prune_outcomes
                .iter()
                .filter_map(|(_, pa, na)| na.filter(|n| *n > 0).map(|n| (*pa as f64 - n as f64) / n as f64))
                .collect();
            let err_part = percentiles(&pred_errs)
                .map(|(_, _, p50, _, _)| format!(", pred-vs-actual p50 {:+.1}% (n={})", p50 * 100.0, pred_errs.len()))
                .unwrap_or_default();
            out.push_str(&format!("  prune savings: avg {avg_save:.1}% across {}{err_part}\n", s.prune_outcomes.len()));
        }
        if let Some((min, p10, p50, p90, max)) = percentiles(&s.meter_err_pre) {
            out.push_str(&format!(
                "  meter error pre-edit  (n={}): min {:+.0}% p10 {:+.0}% p50 {:+.0}% p90 {:+.0}% max {:+.0}%\n",
                s.meter_err_pre.len(), min * 100.0, p10 * 100.0, p50 * 100.0, p90 * 100.0, max * 100.0
            ));
        }
        if let Some((min, p10, p50, p90, max)) = percentiles(&s.meter_err_post) {
            out.push_str(&format!(
                "  meter error post-edit (n={}): min {:+.0}% p10 {:+.0}% p50 {:+.0}% p90 {:+.0}% max {:+.0}%\n",
                s.meter_err_post.len(), min * 100.0, p10 * 100.0, p50 * 100.0, p90 * 100.0, max * 100.0
            ));
        }
        if !s.peak_comp.is_empty() {
            let n = s.peak_comp.len() as f64;
            let avg = |f: fn(&(f64, f64, f64, f64, f64, f64)) -> f64| s.peak_comp.iter().map(f).sum::<f64>() / n;
            out.push_str(&format!(
                "  >=150k char mix (n={}): toolCall {:.0}% · toolRes-big {:.0}% · toolRes-small {:.0}% · asstText {:.0}% · thinking {:.0}% · avg sig {} chars\n",
                s.peak_comp.len(),
                avg(|x| x.0) * 100.0,
                avg(|x| x.1) * 100.0,
                avg(|x| x.2) * 100.0,
                avg(|x| x.3) * 100.0,
                avg(|x| x.4) * 100.0,
                crate::cache::tokens(avg(|x| x.5) as u64),
            ));
        }
        if s.compactions > 0 {
            out.push_str(&format!(
                "  compactions: {} (avg before: {})\n",
                s.compactions,
                crate::cache::tokens(s.compaction_before_sum / s.compactions),
            ));
        }
    }
    out
}
