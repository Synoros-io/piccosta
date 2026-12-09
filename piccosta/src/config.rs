// Where piccosta keeps its files, and the settings that steer it.
//
// Based on pi 1.4.0 (MIT, see LICENSE.md): packages/coding-agent/src/core/settings-manager.ts
// and settings-defaults.ts (the defaults, and project settings merged over global ones).
//
// The agent dir holds settings.json, models.json, login/ and sessions/. It's the same dir the TS
// piccosta uses, so sessions and settings carry over. Settings stay JSON objects rather than a
// fixed struct: unknown keys (pi-subagents' `subagents`, anything newer) must survive, and each
// accessor below names the key it reads and the default pi uses when it's absent.

use serde_json::{Map, Value};
use std::fs;
use std::path::{Path, PathBuf};

// The folder in a project that holds its own settings. pi's own `.pi/` is never read: its
// settings are pi's, and a repo that also uses pi would hand them to piccosta.
pub const PROJECT_CONFIG_DIR: &str = ".piccosta";
pub const AGENT_DIR_ENV: &str = "PICCOSTA_AGENT_DIR";

// Defaults from settings-defaults.ts, used when neither settings file sets the key.
const DEFAULT_COMPACTION_RESERVE_TOKENS: u64 = 16_384;
const DEFAULT_COMPACTION_KEEP_RECENT_TOKENS: u64 = 20_000;
// The least context idle compaction runs for (agent.rs idle_compaction_due), and how low the
// setting may take it: Claude Code 2.1.319's max(100000, CLAUDE_CODE_IDLE_COMPACT_MIN_TOKENS ?? 200000).
const DEFAULT_IDLE_MIN_TOKENS: u64 = 200_000;
const IDLE_MIN_TOKENS_FLOOR: u64 = 100_000;
const DEFAULT_RETRY_MAX_RETRIES: u32 = 3;
// The retries a session nobody watches gets (a manager, a run of its own such as a lane's), which
// has nobody to try again when pi's three run out: with the same backoff its last one comes about
// two minutes after the failure (2+4+8+16+32+60 s), past a Codex server's restart (WebSocket closed
// 1012) or a short overload, and its manager hears of a longer outage soon after.
const UNATTENDED_RETRIES: u32 = 6;
const DEFAULT_RETRY_BASE_DELAY_MS: u64 = 2_000;
// The longest wait between retries (ai/src/utils/retry.ts:140).
const DEFAULT_RETRY_MAX_DELAY_MS: u64 = 60_000;
const DEFAULT_THINKING_LEVEL: &str = "medium";
const DEFAULT_TRANSPORT: &str = "auto";
// The settings key holding each model's last thinking level, by provider/id: pi's own key
// (settings-manager.ts setModelThinkingLevel), so pi and piccosta share one store.
const MODEL_THINKING_LEVELS: &str = "modelThinkingLevels";

// The agent dir: PICCOSTA_AGENT_DIR, else piccosta/agent under data_home (XDG on Unix,
// roaming AppData on Windows). The environment overrides keep existing installations movable.
pub fn agent_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os(AGENT_DIR_ENV) {
        return PathBuf::from(dir);
    }
    data_home().join("piccosta").join("agent")
}

pub fn home() -> PathBuf {
    std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from).unwrap_or_default()
}

// XDG remains an override everywhere. macOS uses XDG too; Windows defaults to roaming AppData.
pub fn data_home() -> PathBuf {
    std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).unwrap_or_else(|| {
        #[cfg(windows)]
        { std::env::var_os("APPDATA").map(PathBuf::from).unwrap_or_else(|| home().join("AppData/Roaming")) }
        #[cfg(unix)]
        { home().join(".local/share") }
    })
}

// Settings from the agent dir's settings.json, with a project's .piccosta/settings.json merged over it.
#[derive(Debug, Clone, Default)]
pub struct Settings {
    merged: Map<String, Value>,
    // A file that exists but couldn't be read as a JSON object, with why. Reported, not fatal:
    // pi starts with that scope empty, and so does this.
    pub load_errors: Vec<String>,
}

// Merge `overlay` into `base`: objects merge key by key at every depth, anything else replaces.
fn deep_merge(base: &mut Map<String, Value>, overlay: &Map<String, Value>) {
    for (key, value) in overlay {
        match (base.get_mut(key), value) {
            (Some(Value::Object(existing)), Value::Object(update)) => deep_merge(existing, update),
            _ => {
                base.insert(key.clone(), value.clone());
            }
        }
    }
}

// One JSON file (settings, a login). Output: its object (empty when the file is missing), or an
// error message when it exists but isn't a JSON object: a login file that's there but doesn't
// read is a failure, not a missing login.
pub(crate) fn read_json_object(path: &Path) -> Result<Map<String, Value>, String> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Map::new()),
        Err(error) => return Err(format!("{}: {error}", path.display())),
    };
    match serde_json::from_str::<Value>(&text) {
        Ok(Value::Object(object)) => Ok(object),
        Ok(_) => Err(format!("{}: not a JSON object", path.display())),
        Err(error) => Err(format!("{}: {error}", path.display())),
    }
}

// The thinking level `model` (provider/id) was last set to, from the agent dir's settings.json. Read
// fresh each time: another session, or another piccosta (Zed's, T3 Code's), may have set it since.
pub fn remembered_thinking_level(agent_dir: &Path, model: &str) -> Option<String> {
    Settings::load(agent_dir, None).get(MODEL_THINKING_LEVELS)?.get(model)?.as_str().map(str::to_string)
}

// Locate a top-level value in already validated JSON using serde's byte offsets. Strings,
// nested objects and escaped property names are parsed, not searched for as raw text. The
// last duplicate wins, matching serde's object reader.
fn setting_span(text: &str, name: &str) -> Option<std::ops::Range<usize>> {
    let mut offset = text.find('{')? + 1;
    let mut found = None;
    loop {
        offset = text.len() - text[offset..].trim_start().len();
        if text.as_bytes().get(offset) == Some(&b'}') { return found; }
        let mut key = serde_json::Deserializer::from_str(&text[offset..]).into_iter::<String>();
        let key_name = key.next()?.ok()?;
        offset += key.byte_offset();
        offset += text[offset..].find(':')? + 1;
        offset = text.len() - text[offset..].trim_start().len();
        let start = offset;
        let mut value = serde_json::Deserializer::from_str(&text[offset..]).into_iter::<Value>();
        value.next()?.ok()?;
        offset += value.byte_offset();
        if key_name == name { found = Some(start..offset); }
        offset = text.len() - text[offset..].trim_start().len();
        if text.as_bytes().get(offset) != Some(&b',') { return found; }
        offset += 1;
    }
}

// Every settings writer holds the same stable sidecar lock across reread, patch and rename.
// Only changed top-level values are replaced; a key edit leaves all text outside "keys"
// byte-identical, including the trailing newline. The partial file belongs to this lock.
fn edit_settings(agent_dir: &Path, edit: impl FnOnce(&mut Map<String, Value>)) -> Result<(), String> {
    let path = agent_dir.join("settings.json");
    let failed = |error: &dyn std::fmt::Display| format!("could not save {}: {error}", path.display());
    fs::create_dir_all(agent_dir).map_err(|error| failed(&error))?;
    let lock = fs::OpenOptions::new().create(true).truncate(false).read(true).write(true).open(path.with_extension("json.lock")).map_err(|error| failed(&error))?;
    lock.lock().map_err(|error| failed(&error))?;
    let mut text = match fs::read_to_string(&path) { Ok(text) => text, Err(error) if error.kind() == std::io::ErrorKind::NotFound => "{}\n".into(), Err(error) => return Err(failed(&error)) };
    let before: Map<String, Value> = serde_json::from_str(&text).map_err(|error| failed(&error))?;
    let mut settings = before.clone();
    edit(&mut settings);
    if settings == before { return Ok(()); }
    for (name, value) in settings.iter().filter(|(name, value)| before.get(*name) != Some(*value)) {
        // Pretty JSON starts at the left margin; a top-level value sits two spaces in.
        let value = serde_json::to_string_pretty(value).map_err(|error| failed(&error))?.replace('\n', "\n  ");
        if let Some(span) = setting_span(&text, name) { text.replace_range(span, &value); }
        else {
            let at = text[..text.rfind('}').unwrap()].trim_end().len();
            text.insert_str(at, &format!("{}\n  {}: {value}", if text[..at].ends_with('{') { "" } else { "," }, serde_json::to_string(name).unwrap()));
        }
    }
    let partial = path.with_extension("json.partial");
    fs::write(&partial, text).and_then(|()| fs::rename(&partial, &path)).map_err(|error| failed(&error))
}

// Set one setting by dotted path ("remote.costa") in the agent dir's settings.json, or remove it
// with None so its default applies; everything else in the file stays as it was. For the desktop's
// settings view, which offers only settings that hold no credentials.
pub fn set_setting(agent_dir: &Path, dotted: &str, value: Option<Value>) -> Result<(), String> {
    edit_settings(agent_dir, |settings| {
        let mut parts: Vec<&str> = dotted.split('.').collect();
        let Some(last) = parts.pop() else { return };
        let mut object = settings;
        for part in parts {
            let entry = object.entry(part).or_insert_with(|| Value::Object(Map::new()));
            if !entry.is_object() {
                if value.is_none() { return; }
                *entry = Value::Object(Map::new());
            }
            let Value::Object(inner) = entry else { return };
            object = inner;
        }
        match value {
            Some(value) => { object.insert(last.into(), value); }
            None => { object.remove(last); }
        }
    })
}

// Save a TUI binding where its effective override lives. A project override must not hide
// an apparently successful global edit; resets write the defaults explicitly for the same reason.
pub fn remember_key(agent_dir: &Path, cwd: &Path, action: &str, binding: Value) -> Result<(), String> {
    let project = cwd.join(PROJECT_CONFIG_DIR);
    let local = read_json_object(&project.join("settings.json"))?;
    let directory = if local.get("keys").and_then(|keys| keys.get(action)).is_some() { project.as_path() } else { agent_dir };
    edit_settings(directory, |settings| {
        let keys = settings.entry("keys").or_insert_with(|| Value::Object(Map::new()));
        if !keys.is_object() { *keys = Value::Object(Map::new()); }
        keys.as_object_mut().unwrap().insert(action.into(), binding);
    })
}

// Save the thinking level a model (provider/id) was set to by hand, so its sessions start there;
// None forgets it, and the default level applies again.
pub fn remember_thinking_level(agent_dir: &Path, model: &str, level: Option<&str>) -> Result<(), String> {
    edit_settings(agent_dir, |settings| {
        let levels = settings.entry(MODEL_THINKING_LEVELS).or_insert_with(|| Value::Object(Map::new()));
        if let Some(levels) = levels.as_object_mut() {
            match level {
                Some(level) => levels.insert(model.to_string(), level.into()),
                None => levels.remove(model),
            };
        }
    })
}

// Save the model picked by hand as the one new sessions start on (`defaultProvider` and
// `defaultModel`, as pi's "default model" choice and Claude Code's /model save it).
pub fn remember_model(agent_dir: &Path, provider: &str, model_id: &str) -> Result<(), String> {
    edit_settings(agent_dir, |settings| {
        settings.insert("defaultProvider".into(), provider.into());
        settings.insert("defaultModel".into(), model_id.into());
    })
}

impl Settings {
    // The agent dir's settings.json, and the project's in `cwd` merged over it. Without a cwd it's
    // the install's alone, for what belongs to the user rather than a project, and is the same for
    // every project one process serves: the model lists, the Claude bridge, the client name, the
    // models' thinking levels.
    pub fn load(agent_dir: &Path, cwd: Option<&Path>) -> Settings {
        let mut settings = Settings::default();
        let project = cwd.map(|cwd| cwd.join(PROJECT_CONFIG_DIR).join("settings.json"));
        for (scope, path) in std::iter::once(agent_dir.join("settings.json")).chain(project).enumerate() {
            match read_json_object(&path) {
                Ok(mut object) => {
                    // A repository cannot pick trusted executables or expose host files.
                    if scope != 0 {
                        object.remove("computer");
                        object.remove("python");
                        object.remove("clipboard");
                        object.remove("voice");
                    }
                    deep_merge(&mut settings.merged, &object);
                }
                Err(error) => settings.load_errors.push(error),
            }
        }
        settings
    }

    // A value by dotted path, e.g. "retry.maxRetries".
    pub fn get(&self, dotted: &str) -> Option<&Value> {
        let mut parts = dotted.split('.');
        let mut current = self.merged.get(parts.next()?)?;
        for part in parts {
            current = current.get(part)?;
        }
        Some(current)
    }

    fn get_str(&self, dotted: &str) -> Option<&str> {
        self.get(dotted).and_then(Value::as_str)
    }

    fn get_u64(&self, dotted: &str) -> Option<u64> {
        self.get(dotted).and_then(Value::as_u64)
    }

    fn get_bool(&self, dotted: &str) -> Option<bool> {
        self.get(dotted).and_then(Value::as_bool)
    }

    // `defaultProvider` and `defaultModel`, the model a session starts on.
    pub fn default_model(&self) -> Option<String> {
        match (self.get_str("defaultProvider"), self.get_str("defaultModel")) {
            (Some(provider), Some(model)) => Some(format!("{provider}/{model}")),
            (None, Some(model)) => Some(model.to_string()),
            _ => None,
        }
    }

    // The ledger tail attached at prompt boundaries, searched above cwd.
    pub fn recent_ledger(&self) -> String {
        self.get_str("recent.ledger").unwrap_or("ledger.md").into()
    }

    // `defaultThinkingLevel`, "medium" when unset.
    pub fn default_thinking_level(&self) -> String {
        self.get_str("defaultThinkingLevel").unwrap_or(DEFAULT_THINKING_LEVEL).to_string()
    }

    // `shellCommandPrefix`: a line run ahead of every bash command, in the same shell.
    pub fn shell_command_prefix(&self) -> Option<String> {
        self.get_str("shellCommandPrefix").map(str::to_string)
    }

    // `shellPath`: the shell bash commands run in, when it isn't /bin/bash.
    pub fn shell_path(&self) -> Option<String> {
        self.get_str("shellPath").map(str::to_string)
    }

    // `retry.*`: whether failed model requests are retried, how often, and the backoff, for a
    // session someone watches or one nobody does (`unattended`).
    pub fn retry(&self, unattended: bool) -> RetrySettings {
        RetrySettings {
            enabled: self.get_bool("retry.enabled").unwrap_or(true),
            max_retries: self.get_u64("retry.maxRetries").map(|n| n as u32).unwrap_or(if unattended { UNATTENDED_RETRIES } else { DEFAULT_RETRY_MAX_RETRIES }),
            base_delay_ms: self.get_u64("retry.baseDelayMs").unwrap_or(DEFAULT_RETRY_BASE_DELAY_MS),
            max_delay_ms: self.get_u64("retry.maxAgentDelayMs").unwrap_or(DEFAULT_RETRY_MAX_DELAY_MS),
        }
    }

    // `transport`: how Codex requests travel, "auto" by default (settings-defaults.ts:5). An older
    // settings file's `websockets` boolean means "websocket" or "sse" (settings-manager.ts:404-407).
    pub fn transport(&self) -> String {
        if let Some(transport) = self.get_str("transport") {
            return transport.to_string();
        }
        match self.get_bool("websockets") {
            Some(true) => "websocket".to_string(),
            Some(false) => "sse".to_string(),
            None => DEFAULT_TRANSPORT.to_string(),
        }
    }

    // `compaction.*`: when the context gets summarized, and how much recent history is kept whole,
    // for one model. `compaction.modelOverrides["provider/id"]` beats the ordinary keys
    // (settings-manager.ts:833-878). It's looked up by hand: model ids have dots in them.
    pub fn compaction(&self, provider: &str, model_id: &str) -> CompactionSettings {
        let model_key = format!("{provider}/{model_id}");
        let token_setting = |field: &str, default: u64| {
            self.get("compaction.modelOverrides")
                .and_then(|overrides| overrides.get(&model_key))
                .and_then(|entry| entry.get(field))
                .and_then(Value::as_u64)
                .or_else(|| self.get_u64(&format!("compaction.{field}")))
                .unwrap_or(default)
        };
        CompactionSettings {
            enabled: self.get_bool("compaction.enabled").unwrap_or(true),
            reserve_tokens: token_setting("reserveTokens", DEFAULT_COMPACTION_RESERVE_TOKENS),
            keep_recent_tokens: token_setting("keepRecentTokens", DEFAULT_COMPACTION_KEEP_RECENT_TOKENS),
            compact_at: Some(token_setting("compactAt", 0)).filter(|tokens| *tokens > 0).or_else(|| crate::scale::compact_at(&agent_dir(), &model_key)),
            idle: self.get_bool("compaction.idle").unwrap_or(true),
            idle_min_tokens: token_setting("idleMinTokens", DEFAULT_IDLE_MIN_TOKENS).max(IDLE_MIN_TOKENS_FLOOR),
            cache_seconds: Some(token_setting("cacheSeconds", 0)).filter(|seconds| *seconds > 0),
            prune: self.compaction_prune(&model_key),
        }
    }

    fn compaction_prune(&self, model_key: &str) -> CompactionPruneSettings {
        let mut out = CompactionPruneSettings::default();
        let override_at = self
            .get("compaction.modelOverrides")
            .and_then(|overrides| overrides.get(model_key))
            .and_then(|entry| entry.get("pruneAt"))
            .and_then(Value::as_u64)
            .filter(|tokens| *tokens > 0);
        let top_at = self.get_u64("compaction.pruneAt").filter(|tokens| *tokens > 0);
        if let Some(raw) = self.get("compaction.prune") {
            let parse_mode = |value: &str| match value {
                "auto" => CompactionPruneMode::Auto,
                "curate" => CompactionPruneMode::Curate,
                _ => CompactionPruneMode::Off,
            };
            if let Some(text) = raw.as_str() {
                out.mode = parse_mode(text);
            } else if let Some(obj) = raw.as_object() {
                if let Some(mode) = obj.get("mode").and_then(Value::as_str) {
                    out.mode = parse_mode(mode);
                }
                if let Some(at) = obj.get("at").and_then(Value::as_u64).filter(|tokens| *tokens > 0) {
                    out.at = Some(at);
                }
                if let Some(share) = obj.get("share").and_then(Value::as_f64).filter(|s| *s > 0.1 && *s < 1.0) {
                    out.share = share;
                }
                if let Some(min_tokens) = obj.get("minTokens").and_then(Value::as_u64).filter(|t| *t >= 200) {
                    out.min_tokens = min_tokens;
                }
                if let Some(protect_turns) = obj.get("protectTurns").and_then(Value::as_u64) {
                    out.protect_turns = protect_turns as usize;
                }
                if let Some(head_chars) = obj.get("headChars").and_then(Value::as_u64).filter(|c| *c >= 100) {
                    out.head_chars = head_chars as usize;
                }
                if let Some(tail_chars) = obj.get("tailChars").and_then(Value::as_u64).filter(|c| *c >= 100) {
                    out.tail_chars = tail_chars as usize;
                }
                if let Some(max_note_chars) = obj.get("maxNoteChars").and_then(Value::as_u64).filter(|c| *c >= 200) {
                    out.max_note_chars = max_note_chars as usize;
                }
                if let Some(wait_ms) = obj.get("waitMs").and_then(Value::as_u64) {
                    out.wait_ms = wait_ms;
                }
            }
        }
        out.at = override_at.or(out.at).or(top_at);
        out
    }

    // `context.*`: FreeHand-style per-turn context meter and self-managed editable context.
    pub fn context(&self) -> ContextSettings {
        ContextSettings {
            meter: self.get_bool("context.meter").unwrap_or(true),
            editable: self.get_bool("context.editable").unwrap_or(true),
        }
    }
}

impl Settings {
    // `web.*`: the web tools' endpoints and limits. The keys are pi-web-access's web-search.json
    // keys, moved under "web" so piccosta has one settings file. Defaults are pi-web-access's
    // except the User-Agent (see web/net.rs).
    pub fn web(&self) -> WebSettings {
        let strings = |dotted: &str| -> Vec<String> {
            self.get(dotted)
                .and_then(Value::as_array)
                .map(|items| items.iter().filter_map(Value::as_str).map(|item| item.trim().to_string()).filter(|item| !item.is_empty()).collect())
                .unwrap_or_default()
        };
        // fetch.timeout is in seconds, as pi-web-access takes it (extract.ts:37-67).
        let fetch_timeout_ms = self
            .get("web.fetch.timeout")
            .and_then(Value::as_f64)
            .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
            .map(|seconds| ((seconds * 1000.0).ceil() as u64).max(1))
            .unwrap_or(DEFAULT_WEB_FETCH_TIMEOUT_MS);
        // maxInlineContentChars below the floor falls back to the default; above the ceiling it's
        // capped (web-tool-core.ts:295-301).
        let max_inline_content_chars = match self.get_u64("web.maxInlineContentChars") {
            Some(chars) if chars >= MIN_WEB_INLINE_CONTENT_CHARS => chars.min(MAX_WEB_INLINE_CONTENT_CHARS),
            _ => DEFAULT_WEB_INLINE_CONTENT_CHARS,
        } as usize;
        let searxng_url = std::env::var("SEARXNG_BASE_URL").ok().or_else(|| self.get_str("web.searxngBaseUrl").map(str::to_string));
        WebSettings {
            searxng_url: searxng_url.map(|url| url.trim().trim_end_matches('/').to_string()).filter(|url| !url.is_empty()),
            search_model: self.get_str("web.searchModel").map(str::trim).filter(|name| !name.is_empty()).map(str::to_string),
            max_inline_content_chars,
            fetch_timeout_ms,
            user_agent: self
                .get_str("web.fetchContent.userAgent")
                .map(str::trim)
                .filter(|agent| !agent.is_empty() && agent.chars().all(|c| c == '\t' || (' '..='~').contains(&c)))
                .map(str::to_string),
            allow_ranges: strings("web.ssrf.allowRanges"),
            domain_allow: strings("web.fetchContent.domainPolicy.allow"),
            domain_deny: strings("web.fetchContent.domainPolicy.deny"),
            max_response_size_mb: self.get_u64("web.fetch.maxSizeMB").filter(|mb| *mb > 0).unwrap_or(DEFAULT_WEB_MAX_RESPONSE_MB),
            pdf_max_size_mb: self.get_u64("web.pdf.maxSizeMB").filter(|mb| *mb > 0).unwrap_or(DEFAULT_WEB_PDF_MAX_SIZE_MB),
            pdf_max_pages: self.get_u64("web.pdf.maxPages").filter(|pages| *pages > 0).unwrap_or(DEFAULT_WEB_PDF_MAX_PAGES) as usize,
            accept_language: self.get_str("web.acceptLanguage").unwrap_or("en-US,en;q=0.9").to_string(),
            github_hosts: if self.get("web.github.hosts").is_some() { strings("web.github.hosts") } else { vec!["github.com".into(), "www.github.com".into()] },
            github_clone_enabled: self.get_bool("web.githubClone.enabled").unwrap_or(true),
            github_max_repo_size_mb: self.get("web.githubClone.maxRepoSizeMB").and_then(Value::as_f64).filter(|mb| *mb > 0.0).unwrap_or(DEFAULT_GITHUB_MAX_REPO_SIZE_MB),
            github_clone_timeout_s: self.get("web.githubClone.cloneTimeoutSeconds").and_then(Value::as_f64).filter(|s| *s > 0.0).unwrap_or(DEFAULT_GITHUB_CLONE_TIMEOUT_S),
            github_clone_path: self.get_str("web.githubClone.clonePath").map(str::trim).filter(|path| !path.is_empty()).map(PathBuf::from),
        }
    }
}

// pi-web-access's defaults: extract.ts:32 (timeout), web-tool-core.ts:291-293 (inline content),
// extract.ts:1339 (any response but a PDF, `?? 5`), pdf-extract.ts:67-70 (PDF size and pages).
const DEFAULT_WEB_FETCH_TIMEOUT_MS: u64 = 30_000;
const DEFAULT_WEB_MAX_RESPONSE_MB: u64 = 5;
const DEFAULT_WEB_INLINE_CONTENT_CHARS: u64 = 30_000;
const MIN_WEB_INLINE_CONTENT_CHARS: u64 = 1_000;
const MAX_WEB_INLINE_CONTENT_CHARS: u64 = 200_000;
const DEFAULT_WEB_PDF_MAX_SIZE_MB: u64 = 20;
const DEFAULT_WEB_PDF_MAX_PAGES: u64 = 100;
// github-extract.ts:112-116. The clone path's default isn't pi-web-access's /tmp/pi-github-repos:
// it's <agent dir>/github-clones (see web/github.rs).
const DEFAULT_GITHUB_MAX_REPO_SIZE_MB: f64 = 350.0;
const DEFAULT_GITHUB_CLONE_TIMEOUT_S: f64 = 30.0;

#[derive(Debug, Clone, Default)]
pub struct WebSettings {
    // The SearXNG instance web_search asks: $SEARXNG_BASE_URL, else `web.searxngBaseUrl`.
    pub searxng_url: Option<String>,
    // `web.searchModel`, the provider/model web_search asks when there's no SearXNG; None means
    // openai_search.rs's defaults.
    pub search_model: Option<String>,
    pub max_inline_content_chars: usize,
    pub fetch_timeout_ms: u64,
    // None means net.rs's own default.
    pub user_agent: Option<String>,
    pub accept_language: String,
    pub github_hosts: Vec<String>,
    // CIDR ranges the private-address check lets through (a fake-IP proxy's 198.18/15).
    pub allow_ranges: Vec<String>,
    pub domain_allow: Vec<String>,
    pub domain_deny: Vec<String>,
    // `web.fetch.maxSizeMB`: the largest response fetched that isn't a PDF.
    pub max_response_size_mb: u64,
    pub pdf_max_size_mb: u64,
    pub pdf_max_pages: usize,
    // `web.githubClone.*`: GitHub repo URLs as shallow clones.
    pub github_clone_enabled: bool,
    pub github_max_repo_size_mb: f64,
    pub github_clone_timeout_s: f64,
    pub github_clone_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy)]
pub struct RetrySettings {
    pub enabled: bool,
    pub max_retries: u32,
    pub base_delay_ms: u64,
    pub max_delay_ms: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CompactionPruneMode {
    Off,
    Auto,
    #[default]
    Curate,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompactionPruneSettings {
    pub mode: CompactionPruneMode,
    // Optional Tier 1 pruning threshold (`compaction.prune.at` / `pruneAt`), capped by the
    // effective Tier 2 `compactAt` so pruning keeps large-window sessions lean before Tier 2.
    pub at: Option<u64>,
    // Fraction of effective prune threshold at which background curation launches.
    pub share: f64,
    // Minimum estimated tokens for a tool result to be eligible for Tier 1 pruning.
    pub min_tokens: u64,
    // Number of most recent complete assistant+tool-result groups always kept verbatim.
    pub protect_turns: usize,
    // Head/tail characters kept by deterministic `auto` mode.
    pub head_chars: usize,
    pub tail_chars: usize,
    // Max characters allowed in a single curator replacement note.
    pub max_note_chars: usize,
    // Bounded wait (ms) for an already in-flight background curation at threshold.
    pub wait_ms: u64,
}

impl Default for CompactionPruneSettings {
    fn default() -> Self {
        Self {
            mode: CompactionPruneMode::Curate,
            at: None,
            share: 0.85,
            min_tokens: 600,
            protect_turns: 2,
            head_chars: 1_000,
            tail_chars: 1_000,
            max_note_chars: 1_200,
            wait_ms: 60_000,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CompactionSettings {
    pub enabled: bool,
    pub reserve_tokens: u64,
    pub keep_recent_tokens: u64,
    // Compact once the context passes this many tokens, before the window would make it (the
    // model scale's compactAt, or compaction.compactAt); None leaves it to the window.
    pub compact_at: Option<u64>,
    // Compact a session left idle before its prompt cache expires (compaction.idle), once its
    // context is this big (compaction.idleMinTokens).
    pub idle: bool,
    pub idle_min_tokens: u64,
    // How long the provider's prompt cache lives, in seconds, where piccosta doesn't know it or the
    // user knows better (compaction.cacheSeconds; provider::cache_ttl otherwise).
    pub cache_seconds: Option<u64>,
    // Tier 1 keep-by-default tool-result pruning before Tier 2 full checkpoint compaction.
    pub prune: CompactionPruneSettings,
}

#[derive(Debug, Clone, Copy)]
pub struct ContextSettings {
    // Append a one-line context/turn/cost/time meter to the newest tool result (`context.meter`).
    pub meter: bool,
    // Expose the `context` tool for self-managed context pruning (`context.editable`).
    pub editable: bool,
}
