// Talking to model providers: one request in, a stream of events and a finished assistant message
// out, whichever wire protocol the model uses.
//
// Each protocol lives in its own module and is picked by the model's `api`:
// - codex: OpenAI's Codex backend on a ChatGPT plan ("openai-codex-responses").
// - openai_responses: the Responses API from other providers, e.g. opencode-go ("openai-responses").
// - openai_completions: Chat Completions, most of opencode-go's models and local servers.
// - claude: Claude through Claude Code on a Claude plan ("claude-bridge").

pub mod acp_client;
pub(crate) mod acp_wire;
pub mod agy;
mod child;
pub mod anthropic_messages;
pub mod google;
pub mod google_interactions;
pub mod claude;
pub mod codex;
mod codex_ws;
pub mod estimate;
pub mod openai_completions;
pub mod openai_responses;
pub mod responses;
pub mod sse;
pub mod transcript;
pub mod transform;

use crate::auth::Credential;
use serde_json::Value;
use std::time::Duration;
use crate::clock;
use crate::message::{AssistantMessage, Content, Message, StopReason, Usage};
use crate::model::Model;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

// How long to wait for a response's headers, then for each piece of its body: pi leaves the first
// to its HTTP idle setting and the second to undici's 300 s body timeout.
pub const HEADER_TIMEOUT: Duration = Duration::from_secs(300);
pub const BODY_IDLE_TIMEOUT: Duration = Duration::from_secs(300);
// opencode's own host; requests there carry the session id opencode routes by
// (coding-agent/src/core/provider-attribution.ts:9, 67-77). Without it opencode answers 400 MissingSessionID.
const OPENCODE_HOST: &str = "opencode.ai";

// The service tier /fast puts on a session's model, and the APIs that read it: OpenAI's "priority"
// is Codex's fast mode, and the Claude bridge turns it into Claude Code's fastMode.
pub const FAST_TIER: &str = "priority";
pub const FAST_APIS: [&str; 2] = ["openai-codex-responses", claude::PROVIDER];

// How long a prompt cache lives where piccosta knows it: Anthropic's for its hour-long writes, and
// for the plain ephemeral marker anthropic_messages sends, as Anthropic's prompt caching docs give
// them (checked 2026-11-08).
const HOUR_CACHE_TTL: Duration = Duration::from_secs(60 * 60);
const ANTHROPIC_CACHE_TTL: Duration = Duration::from_secs(5 * 60);
const ANTHROPIC_PROVIDER: &str = "anthropic";

// How long the prompt cache a response's request wrote lives (idle compaction, agent.rs): an hour
// when the provider says it wrote hour-long entries (cacheWrite1h), Claude Code's own on the bridge,
// 5 minutes on Anthropic's API. None where it isn't known: OpenAI's (and so Codex's) default keeps
// an unused prefix "5 to 10 minutes, up to an hour", not a set time, and the other gateways (opencode,
// which serves its other models on Anthropic's API too) don't say.
pub fn cache_ttl(model: &Model, usage: &Usage) -> Option<Duration> {
    match model.provider.as_str() {
        _ if usage.cache_write_1h.unwrap_or(0) > 0 => Some(HOUR_CACHE_TTL),
        claude::PROVIDER => Some(claude::cache_ttl()),
        ANTHROPIC_PROVIDER => Some(ANTHROPIC_CACHE_TTL),
        _ => None,
    }
}

// pi's thinking levels, lowest to highest (models.ts:1258).
pub const THINKING_LEVELS: [&str; 7] = ["off", "minimal", "low", "medium", "high", "xhigh", "max"];

// The thinking levels a model accepts as they are (pi's getAvailableThinkingLevels): those its
// clamp leaves alone.
pub fn thinking_levels(model: &crate::model::Model) -> Vec<&'static str> {
    THINKING_LEVELS.iter().copied().filter(|level| clamp_thinking_level(model, level) == *level).collect()
}

// What happens while a response streams in. Indexes point into the assistant message's content.
// The finished message itself is the request's return value. Each end carries the finished block
// and a tool call's start its id and name, as pi's events do, so a listener needn't rebuild the
// message from deltas.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    Start,
    TextStart { index: usize },
    TextDelta { index: usize, delta: String },
    TextEnd { index: usize, content: String },
    ThinkingStart { index: usize },
    ThinkingDelta { index: usize, delta: String },
    ThinkingEnd { index: usize, content: String },
    ToolCallStart { index: usize, id: String, name: String },
    ToolCallDelta { index: usize, delta: String },
    ToolCallEnd { index: usize, tool_call: Content },
    // These tools ran in an external agent. The ordinary call/result records still belong to
    // piccosta's session, but none of them may enter our local executor.
    ExternalStart { id: String, name: String, arguments: serde_json::Map<String, Value> },
    ExternalUpdate { id: String, name: String, arguments: serde_json::Map<String, Value>, result: Value },
    ExternalStep { content: Vec<crate::message::Content>, results: Vec<crate::message::ToolResultMessage> },
    // The text taken from `Request::steering` went into the external agent's running turn.
    ExternalSteered,
    AcpNote(Value),
}

// A frontend-neutral offered choice. Keep the agent's opaque IDs, never translate them to bool.
#[derive(Clone, Debug)]
pub struct Interaction {
    pub method: String,
    pub params: Value,
}
impl Interaction {
    pub fn choices(&self) -> Vec<(String, String)> {
        if self.method == "session/request_permission" {
            return self.params["options"].as_array().into_iter().flatten().filter_map(|option| {
                Some((option["optionId"].as_str()?.into(), option["name"].as_str()?.into()))
            }).collect();
        }
        Vec::new()
    }
    // Both terminal frontends show the same labels and decode only an offered choice. Forms go
    // whole to capable editors; a terminal must not pretend its picker implements a form schema.
    pub fn labels(&self) -> Vec<String> {
        let choices = self.choices();
        if choices.is_empty() { Vec::new() }
        else { std::iter::once("Cancel".into()).chain(choices.iter().map(|(id, name)| format!("{name} [{id}]"))).collect() }
    }
    pub fn answer_label(&self, label: Option<&str>) -> Value {
        let selected = self.choices().into_iter().find(|(id, name)| label == Some(format!("{name} [{id}]").as_str())).map(|(id, _)| id);
        self.answer(selected.as_deref())
    }
    pub fn answer(&self, choice: Option<&str>) -> Value {
        if self.method == "session/request_permission" { permission_answer(choice) }
        else { serde_json::json!({"action": "cancel"}) }
    }
    pub fn auto_allow(&self, automatic: bool) -> Option<Value> {
        (automatic && self.method == "session/request_permission").then(|| self.answer(self.allow().as_deref()))
    }
    // The answer when nobody can be asked (no frontend: a session an agent opened, or one no window
    // attends): the agent's allow option when everything is allowed (`automatic`, yolo), else its own
    // reject option; an elicitation is declined. A reject is a refusal the agent can act on, as it
    // likes: agy 1.5.15 ends the whole turn on it, as it does on an error (its logs, 2026-11-23: a
    // `&&` its safety monitor flagged), so for agy only yolo keeps an unattended turn going. Never
    // an error, which says piccosta failed rather than that the call wasn't allowed.
    pub fn unattended(&self, automatic: bool) -> Value {
        if self.method != "session/request_permission" { return serde_json::json!({"action": "decline"}); }
        let reject = || self.option(&["reject_once", "reject_always"]);
        self.answer(if automatic { self.allow().or_else(reject) } else { reject() }.as_deref())
    }
    pub fn title(&self) -> String {
        self.params["message"].as_str().or_else(|| self.params.pointer("/toolCall/title").and_then(Value::as_str)).unwrap_or("Agent permission").into()
    }
    pub fn allow(&self) -> Option<String> {
        self.option(&["allow_once", "allow_always"])
    }
    // The id of the first offered option of one of `kinds` (ACP's PermissionOptionKind).
    fn option(&self, kinds: &[&str]) -> Option<String> {
        self.params["options"].as_array()?.iter().find(|option| option["kind"].as_str().is_some_and(|kind| kinds.contains(&kind)))?["optionId"].as_str().map(str::to_string)
    }
}
pub type Interact = std::sync::Arc<dyn Fn(Interaction) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Value, String>> + Send>> + Send + Sync>;

pub fn permission_answer(choice: Option<&str>) -> Value {
    match choice {
        Some(id) => serde_json::json!({"outcome": {"outcome": "selected", "optionId": id}}),
        None => serde_json::json!({"outcome": {"outcome": "cancelled"}}),
    }
}

// External agent bridges (own their tools, execution loop, and remote conversation).
pub fn is_external_agent(api: &str) -> bool {
    matches!(api, acp_client::API | agy::API)
}

// Close providers together: frontends must not need to know which one owns a session's child.
pub async fn close(session: &str, explicit: bool) -> Result<(), String> {
    if explicit {
        acp_client::stop(session);
    } else {
        acp_client::close(session);
    }
    agy::close_async(session).await;
    claude::close(session, explicit).await
}
// A session's runtime let go while idle: its Claude Code waits on with the cache it wrote, for the
// session's next runtime (claude::make_room bounds how many). External agents keep no such cache here.
pub fn release(session: &str) {
    acp_client::close(session);
    agy::close(session);
}
pub async fn shutdown() {
    acp_client::shutdown().await;
    agy::shutdown().await;
    claude::shutdown().await;
}

// A steering batch handed to an external ACP agent while a turn runs: the framed prompt text and
// the canonical user-message fingerprints persisted before the write for crash recovery.
#[derive(Clone, Debug)]
pub struct SteerMessage {
    pub text: String,
    pub prints: Vec<String>,
}

// Where a turn hands an external agent the user's messages that came while it runs (Request).
pub type Steering = std::sync::Arc<tokio::sync::Mutex<tokio::sync::mpsc::UnboundedReceiver<SteerMessage>>>;

// One request to a model.
pub struct Request<'a> {
    pub model: &'a Model,
    pub provider_config: Option<&'a crate::model::ProviderConfig>,
    pub interaction: Option<Interact>,
    pub interactive: bool,
    pub elicitation: bool,
    pub yolo: bool,
    // The conversation, leading with the system message that holds the prompt and tools.
    pub messages: &'a [Message],
    pub credential: &'a Credential,
    // The session id, which providers use to keep the prompt cache and route to the same backend.
    // None skips caching.
    pub session_id: Option<&'a str>,
    // Idle compaction's summary, asked for at the end of the session's own context (compaction.rs
    // summarize_in_place): the Claude bridge only puts it to the query already holding that context.
    pub in_place: bool,
    // pi's `transport` setting, for an API that has a choice (Codex): "auto" (a websocket that
    // sends only new input when it can, SSE when it can't be used), "websocket" (always the full
    // input), "websocket-cached", or "sse".
    pub transport: &'a str,
    // pi's thinking level for this response, e.g. "medium".
    pub thinking_level: &'a str,
    // The session's file, when it is saved; the Claude bridge keeps its records next to it.
    pub session_file: Option<&'a std::path::Path>,
    // No assistant or rewritten history in the raw branch yet. A compacted/imported context can
    // project to user messages only; that does not make it a fresh external-agent conversation.
    pub fresh_conversation: bool,
    // Only a submitted persistence job upgrades this weak lease; a parked query cannot keep a
    // closed runtime alive, while a started blocking save cannot lose its ownership on cancellation.
    pub ownership: Option<std::sync::Weak<crate::runtime::Ownership>>,
    // The directory the session works in, which the Claude bridge starts Claude Code in (it tells
    // the model that directory, and keys its records by it).
    pub cwd: &'a std::path::Path,
    pub cancel: CancellationToken,
    // For an external agent (ACP), which takes the user's messages in the middle of its turn: the
    // text of each, framed as a turn's prompt frames it, from the turn that took them. None
    // elsewhere: other providers' steering waits for the next step.
    pub steering: Option<Steering>,
    // Optional wire output cap for maintenance requests (compaction/curation), preventing huge
    // 4M-maxTokens models from requesting multi-million-token outputs on a short checkpoint.
    pub max_output_tokens: Option<u64>,
    // Side/background requests read the foreground cache breakpoint without overwriting it.
    pub readonly_cache_breakpoint: bool,
}

// The levels a model supports (models.ts:1260-1269): "off" alone for a model that doesn't reason;
// otherwise every level its map doesn't mark null, with xhigh and max only when the map names them.
pub fn supported_thinking_levels(model: &Model) -> Vec<&'static str> {
    if !model.reasoning {
        return vec!["off"];
    }
    THINKING_LEVELS
        .into_iter()
        .filter(|level| {
            let mapped = model.thinking_level_map.as_ref().and_then(|map| map.get(*level));
            match mapped {
                Some(None) => false,
                None if *level == "xhigh" || *level == "max" => false,
                _ => true,
            }
        })
        .collect()
}

// The nearest level the model supports (models.ts:1271-1290): the requested one, else the next
// one up, else the next one down.
pub fn clamp_thinking_level(model: &Model, level: &str) -> &'static str {
    let available = supported_thinking_levels(model);
    if let Some(found) = available.iter().find(|candidate| **candidate == level) {
        return found;
    }
    let Some(requested) = THINKING_LEVELS.iter().position(|candidate| *candidate == level) else {
        return available.first().copied().unwrap_or("off");
    };
    THINKING_LEVELS[requested..]
        .iter()
        .chain(THINKING_LEVELS[..requested].iter().rev())
        .find(|candidate| available.contains(candidate))
        .copied()
        .unwrap_or("off")
}

pub fn user_agent() -> String {
    format!("piccosta/{} ({}; {})", env!("CARGO_PKG_VERSION"), std::env::consts::OS, std::env::consts::ARCH)
}

// What piccosta calls itself to a service that asks which client sent a request: Codex's
// `originator` and opencode's `x-opencode-client`. The agent dir's `clientName` replaces it, for a
// service that stops taking this one; it's the install's name, not a project's, so it's read once.
const CLIENT_NAME: &str = "piccosta";

pub fn client_name() -> &'static str {
    static NAME: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        crate::config::Settings::load(&crate::config::agent_dir(), None).get("clientName").and_then(serde_json::Value::as_str).unwrap_or(CLIENT_NAME).to_string()
    });
    &NAME
}

// How many redirects a request may follow: reqwest's own default (redirect::Policy::default).
const MAX_REDIRECTS: usize = 10;

// The client every request with a key starts from (tools/web/net.rs checks its own hops). A
// redirect is followed only on the origin first asked of, the same scheme, host and port: reqwest
// drops Authorization on a hop elsewhere but keeps x-api-key, x-goog-api-key and a provider's own
// headers, so a 307 to another origin would carry the key there.
pub fn http_client() -> reqwest::ClientBuilder {
    let policy = reqwest::redirect::Policy::custom(|attempt| {
        let (from, to) = (attempt.previous()[0].origin(), attempt.url().origin());
        if from != to {
            let refused = format!("refused a redirect from {} to {}", from.ascii_serialization(), to.ascii_serialization());
            attempt.error(refused)
        } else if attempt.previous().len() > MAX_REDIRECTS {
            attempt.error("too many redirects")
        } else {
            attempt.follow()
        }
    });
    reqwest::Client::builder().user_agent(user_agent()).redirect(policy)
}

// Whether a model is served by opencode, which wants its client and session headers.
pub fn is_opencode(model: &Model) -> bool {
    let host = model.base_url.split_once("://").map_or(model.base_url.as_str(), |(_, rest)| rest).split(['/', ':', '?']).next().unwrap_or_default();
    model.provider == "opencode" || model.provider == "opencode-go" || host == OPENCODE_HOST
}

// reqwest's display text leaves out the connection failure. Keep its causes so the retry rules
// can see a refused connection, DNS failure or reset, including one while reading the body.
pub fn http_error(error: reqwest::Error) -> String {
    use std::error::Error;
    let mut message = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        message.push_str(&format!(": {cause}"));
        source = cause.source();
    }
    message
}

// POST a streaming request to an OpenAI-style API (openai-responses, openai-completions) with
// bearer auth, opencode's client header, the model's own headers, `extra`, then opencode's
// session, and wait for the response headers. Output: the response when its status is a
// success, else the status and the server's message (status first, as the openai SDK writes it,
// so retry rules can see a 5xx).
pub async fn post_openai(model: &Model, url: String, credential: &Credential, session_id: Option<&str>, extra: Vec<(&str, String)>, body: &Value) -> Result<reqwest::Response, String> {
    credential.check_origin(&url)?;
    let opencode = is_opencode(model);
    let mut http = http_client()
        .build()
        .map_err(http_error)?
        .post(url)
        .header("content-type", "application/json")
        .header("accept", "text/event-stream");
    // A server that wants no key (auth.rs) gets no Authorization header at all.
    if !credential.key.is_empty() {
        http = http.header("Authorization", format!("Bearer {}", credential.key));
    }
    // opencode attributes requests to the client that sent them (identity.ts:96-109).
    if opencode {
        http = http.header("x-opencode-client", client_name());
    }
    for (name, value) in model.headers.iter().flatten() {
        http = http.header(name, value);
    }
    for (name, value) in extra {
        http = http.header(name, value);
    }
    // opencode routes every request by session, cached or not (opencode-headers.ts).
    if let Some(session) = session_id.filter(|_| opencode) {
        http = http.header("x-opencode-session", session);
    }
    let response = tokio::time::timeout(HEADER_TIMEOUT, http.body(body.to_string()).send())
        .await
        .map_err(|_| format!("{} API error: response headers timed out after {} s", model.provider, HEADER_TIMEOUT.as_secs()))?
        .map_err(|error| format!("{} API error: {}", model.provider, http_error(error)))?;
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let retry_after = response.headers().get("retry-after").and_then(|value| value.to_str().ok()?.trim().parse::<f64>().ok());
    let text = response.text().await.unwrap_or_default();
    // opencode refuses a Go plan past one of its limits (5 hour, weekly or monthly) with a
    // GoUsageLimitError naming it in metadata.limitName and when to come back in Retry-After, in
    // seconds (opencode's packages/core/src/session/to-session-error.ts). That's the only reading
    // Go gives: its successful responses carry no usage headers.
    if opencode && text.contains("GoUsageLimitError") {
        let limit = serde_json::from_str::<Value>(&text).ok().and_then(|json| json.pointer("/metadata/limitName").or(json.pointer("/error/metadata/limitName"))?.as_str().map(str::to_string));
        let resets_at = retry_after.map(|seconds| (clock::now_ms() / 1000) as f64 + seconds);
        crate::scale::record(&model.provider, limit.as_deref().unwrap_or("limit"), 100.0, resets_at);
    }
    let detail = serde_json::from_str::<Value>(&text).ok().and_then(|json| json.pointer("/error/message").and_then(Value::as_str).map(str::to_string)).unwrap_or(text);
    Err(format!("{} {detail}", status.as_u16()).trim().to_string())
}

// A provider's stream, run until it ends or the user stops it, which fails it.
pub async fn abortable(request: &Request<'_>, run: impl std::future::Future<Output = Result<(), String>>) -> Result<(), String> {
    tokio::select! {
        result = run => result,
        () = request.cancel.cancelled() => Err("Request was aborted".to_string()),
    }
}

// How a stream ended, on the message it built: a failure stops it with its reason, Aborted when
// the user stopped it, else Error.
pub fn settle(request: &Request<'_>, output: &mut AssistantMessage, result: Result<(), String>) {
    if let Err(message) = result {
        output.stop_reason = if request.cancel.is_cancelled() { StopReason::Aborted } else { StopReason::Error };
        output.error_message = Some(message);
    }
}

// An empty assistant message for a response that's about to start.
pub fn new_output(model: &Model, api: &str) -> AssistantMessage {
    AssistantMessage {
        content: Vec::new(),
        api: api.to_string(),
        provider: model.provider.clone(),
        model: model.id.clone(),
        response_model: None,
        response_id: None,
        request_not_sent: false,
        provider_thinking_level: None,
        thinking_level: None,
        usage: Usage::default(),
        stop_reason: StopReason::Pending,
        error_kind: None,
        error_message: None,
        raw_stop_reason: None,
        end_turn: None,
        timestamp: clock::now_ms(),
        duration_ms: None,
        prefix_altered: false,
    }
}

// Send one request and stream the response. Input: the request, and where events go. Output: the
// finished assistant message. A failure is not an Err: it's a message with stop reason Error (or
// Aborted when cancelled) and the reason in error_message, as pi records it.
pub async fn stream(request: Request<'_>, events: mpsc::UnboundedSender<StreamEvent>) -> AssistantMessage {
    let started = std::time::Instant::now();
    if let Err(error) = request.credential.check_origin(&request.model.base_url) {
        let mut output = new_output(request.model, &request.model.api);
        settle(&request, &mut output, Err(error));
        return output;
    }
    let mut message = match request.model.api.as_str() {
        "openai-codex-responses" => codex::stream(&request, &events).await,
        "openai-responses" => openai_responses::stream(&request, &events).await,
        "openai-completions" => openai_completions::stream(&request, &events).await,
        "anthropic-messages" => anthropic_messages::stream(&request, &events).await,
        "google-generative-ai" => google::stream(&request, &events).await,
        google_interactions::API => google_interactions::stream(&request, &events).await,
        claude::PROVIDER => claude::stream(&request, &events).await,
        acp_client::API => acp_client::stream(&request, &events).await,
        agy::API => agy::stream(&request, &events).await,
        other => {
            let mut output = new_output(request.model, other);
            output.stop_reason = StopReason::Error;
            output.error_message = Some(format!("piccosta doesn't speak the \"{other}\" API yet"));
            output
        }
    };
    message.thinking_level = Some(request.thinking_level.to_string());
    message.duration_ms = Some(started.elapsed().as_millis() as f64);
    message
}
