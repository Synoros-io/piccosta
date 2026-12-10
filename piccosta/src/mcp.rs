// piccosta's own tools as an MCP server. The Claude bridge serves them to Claude Code inside its own
// protocol (provider/claude), with the manifest and results made here. An ACP agent (agy) gets them
// as a stdio server it starts itself, `piccosta mcp --session FILE`, which acp_client.rs names in
// session/new and session/load (server): the tools it has none of, sessions, ledger, subagent,
// checkin and the rest its session's runtime lists. That server holds nothing of its own: each tools/list and
// tools/call is one request to the runtime of the session (runtime.rs "tools" and "tool"), which
// runs the tool beside the agent's turn, with the session's context, and answers with its result.

use crate::message::{Content, ToolDefinition};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt};

// The MCP revision answered: the one Claude Code asks for, and agy 1.5.15 too (its initialize,
// measured 2026-11-23).
const PROTOCOL_VERSION: &str = "2025-11-25";
// The name an ACP agent knows this server by.
const SERVER: &str = "piccosta";
// Set by read-only warm maintenance spawns (`agy::curate` / `agy::summarize`) so `piccosta mcp`
// still serves `tools/list` verbatim (preserving prompt cache) while unconditionally refusing
// every `tools/call` before touching the session socket.
pub const DENY_ALL_ENV: &str = "PICCOSTA_MCP_DENY_ALL";
// Claude Code keeps a tool result over 50,000 characters out of the conversation (a preview and a
// file path instead) unless the tool raises that ceiling, up to 500,000. pi cuts read and bash at
// 50 KB, so every tool declares the maximum and pi's results arrive whole (2.1.300's tool-result
// store, read in the binary; 2.1.316 against a stand-in API: a 51,341-character result arrives whole).
// Past the ceiling the model gets a 2,000-character preview and a path to the rest.
pub const RESULT_MAX_CHARS: u64 = 500_000;
// An errored tool result with no output: Anthropic's API refuses an empty one ("content cannot be
// empty if is_error is true"), and a refused block in history would fail every later request.
pub const EMPTY_ERROR_RESULT: &str = "[tool failed with no output]";
// JSON-RPC's codes for a method this server doesn't have, and for a request that failed.
const NO_METHOD: i64 = -32601;
const FAILED: i64 = -32603;
const INVALID_REQUEST: i64 = -32600;
// One request or answer, with room for a tool's text (even with JSON escaping) or a base64 image.
// An overlong line ends that stream; the rest of it can't be mistaken for a new request (B3).
const FRAME_BYTES: u64 = 8 * 1024 * 1024;
// One agent can run several tools beside its turn. Past this share, refuse instead of queuing
// calls or sockets behind a tool that can run for minutes (B2).
const CONCURRENT_CALLS: usize = 8;
// A stopped reader can hold this many answers before it slows the server down (B2).
const QUEUED_REPLIES: usize = 4;
// Connecting, listing or writing on a local pipe/socket shouldn't take longer than a few seconds.
// A call's result has no such deadline: the tool decides when it ends (B1).
const IO_WAIT: Duration = Duration::from_secs(2);

// The tools as an MCP tools/list result lists them, pi's schemas served verbatim.
pub fn manifest(tools: &[ToolDefinition]) -> Value {
    tools.iter().map(|tool| json!({"name": tool.name, "description": tool.description, "inputSchema": tool.parameters,
        "_meta": {"anthropic/maxResultSizeChars": RESULT_MAX_CHARS}})).collect()
}

pub fn initialize_result(server: &str) -> Value {
    json!({"protocolVersion": PROTOCOL_VERSION, "capabilities": {"tools": {"listChanged": true}}, "serverInfo": {"name": server, "version": "1.0.0"}})
}

// A tool's result as tools/call answers it: its text and images, and whether it failed.
pub fn result(content: &[Content], is_error: bool) -> Value {
    let mut blocks: Vec<Value> = content.iter().filter_map(|block| match block {
        Content::Text { text, .. } if !text.is_empty() => Some(json!({"type": "text", "text": text})),
        Content::Image { data, mime_type } if !data.is_empty() && !mime_type.is_empty() => Some(json!({"type": "image", "data": data, "mimeType": mime_type})),
        _ => None,
    }).collect();
    if blocks.is_empty() {
        blocks.push(json!({"type": "text", "text": if is_error { EMPTY_ERROR_RESULT } else { "" }}));
    }
    json!({"content": blocks, "isError": is_error})
}

// The stdio server an ACP agent starts for the session in `file` (ACP's McpServerStdio): this
// program, by the path a rebuild leaves, with the agent dir when it isn't the default one, since
// the agent may start it with an environment of its own. None when this program can't be found.
pub fn server(file: &Path) -> Option<Value> {
    let program = crate::proc::exe().ok()?;
    let env: Vec<Value> = std::env::var_os("PICCOSTA_AGENT_DIR").map(|_| json!({"name": "PICCOSTA_AGENT_DIR", "value": crate::config::agent_dir()})).into_iter().collect();
    Some(json!({"name": SERVER, "command": program, "args": ["mcp", "--session", file], "env": env}))
}

// `piccosta mcp [--session FILE]`: answer the MCP client on stdin and stdout until stdin closes.
// When `file` is `None` (e.g. a globally registered `piccosta mcp` launched outside a piccosta
// bridge without `PICCOSTA_MCP_BRIDGE=1` + `PICCOSTA_SESSION_FILE`), initialize normally, list
// zero tools, and refuse `tools/call` cleanly without opening any socket.
pub async fn serve(file: Option<PathBuf>) -> Result<(), String> {
    let (replies, mut outgoing) = tokio::sync::mpsc::channel::<(Value, Option<tokio::sync::oneshot::Sender<()>>)>(QUEUED_REPLIES);
    let mut writing = tokio::spawn(async move {
        let mut stdout = tokio::io::stdout();
        while let Some((reply, sent)) = outgoing.recv().await {
            write_frame(&mut stdout, &reply).await?;
            if let Some(sent) = sent { let _ = sent.send(()); }
        }
        Ok::<_, String>(())
    });
    let mut calls = HashMap::<String, tokio::task::AbortHandle>::new();
    let permits = Arc::new(tokio::sync::Semaphore::new(CONCURRENT_CALLS));
    let mut stdin = tokio::io::BufReader::new(tokio::io::stdin());
    let reading = async {
        while let Some(line) = frame(&mut stdin).await? {
            let Ok(message) = serde_json::from_str::<Value>(&line) else { continue };
            let (id, method, params) = (message.get("id").cloned(), message["method"].as_str().unwrap_or_default(), &message["params"]);
            let label = file.as_deref().map(|p| p.display().to_string()).unwrap_or_else(|| "<unbound>".into());
            crate::provider::claude::debug(&format!("mcp {label}: {method} {}", params["clientInfo"]["name"].as_str().or(params["name"].as_str()).unwrap_or_default()));
            if method == "notifications/cancelled" && id.is_none() {
                if let Some(call) = calls.remove(&params["requestId"].to_string()) { call.abort(); }
                continue;
            }
            let Some(id) = id else { continue };
            calls.retain(|_, call| !call.is_finished());
            let key = id.to_string();
            if calls.contains_key(&key) {
                // Keep the original call and its ID. The refusal mustn't settle that call.
                let _ = replies.send((json!({"jsonrpc": "2.0", "id": null, "error": {"code": INVALID_REQUEST, "message": "Duplicate MCP request ID"}}), None)).await;
                continue;
            }
            let answer = match method {
                "initialize" => Ok(initialize_result(SERVER)),
                "ping" => Ok(json!({})),
                "tools/list" => match file.as_deref() {
                    Some(file) => deadline(ask(file, json!({"do": "tools"}))).await.map_err(|error| (FAILED, error)),
                    None => Ok(json!({"tools": []})),
                },
                // Keep the call's slot until its answer goes out, not just until the tool is done.
                "tools/call" if std::env::var_os(DENY_ALL_ENV).is_some_and(|v| v == "1") => {
                    Ok(result(&[Content::text("Tool execution is disabled during read-only maintenance.")], true))
                }
                "tools/call" => match file.clone() {
                    None => Ok(result(&[Content::text("No piccosta session is bound to this MCP server.")], true)),
                    Some(file) => match permits.clone().try_acquire_owned() {
                        Ok(permit) => {
                            let (request, replies) = (json!({"do": "tool", "name": params["name"], "arguments": params["arguments"]}), replies.clone());
                            let call = tokio::spawn(async move {
                                let _permit = permit;
                                let answer = ask(&file, request).await.unwrap_or_else(|error| result(&[Content::text(error)], true));
                                let (sent, written) = tokio::sync::oneshot::channel();
                                if replies.send((json!({"jsonrpc": "2.0", "id": id, "result": answer}), Some(sent))).await.is_ok() { let _ = written.await; }
                            });
                            calls.insert(key, call.abort_handle());
                            continue;
                        }
                        Err(_) => Ok(result(&[Content::text("Too many MCP tool calls are running; try again after one ends.")], true)),
                    },
                },
                _ => Err((NO_METHOD, format!("No method {method}"))),
            };
            let _ = replies.send((match answer {
                Ok(answer) => json!({"jsonrpc": "2.0", "id": id, "result": answer}),
                Err((code, error)) => json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": error}}),
            }, None)).await;
        }
        Ok(())
    };
    let read = tokio::select! {
        read = reading => read,
        written = &mut writing => {
            calls.values().for_each(tokio::task::AbortHandle::abort);
            return written.map_err(|error| error.to_string())?;
        }
    };
    calls.values().for_each(tokio::task::AbortHandle::abort);
    drop(replies);
    read.and(writing.await.map_err(|error| error.to_string())?)
}

// A complete newline-delimited frame, with no allocation past the wire cap.
async fn frame(input: &mut (impl AsyncBufRead + Unpin)) -> Result<Option<String>, String> {
    let mut line = String::new();
    let read = input.take(FRAME_BYTES).read_line(&mut line).await.map_err(|error| error.to_string())?;
    if read == 0 { return Ok(None); }
    if !line.ends_with('\n') { return Err("Incomplete or oversized MCP frame".into()); }
    Ok(Some(line))
}

async fn deadline<T>(doing: impl Future<Output = Result<T, String>>) -> Result<T, String> {
    tokio::time::timeout(IO_WAIT, doing).await.map_err(|_| "MCP I/O timed out".to_string())?
}

pub(crate) async fn write_frame(output: &mut (impl AsyncWrite + Unpin), reply: &Value) -> Result<(), String> {
    let line = format!("{reply}\n");
    if line.len() as u64 > FRAME_BYTES { return Err("Oversized MCP frame".into()); }
    deadline(async {
        output.write_all(line.as_bytes()).await.map_err(|error| error.to_string())?;
        output.flush().await.map_err(|error| error.to_string())
    }).await
}

// One request to the runtime of the session in `file`, and its answer, however long it takes: a
// tool call lasts as long as its tool. An error when nothing runs the session, or its runtime
// ended or refused the request.
async fn ask(file: &Path, request: Value) -> Result<Value, String> {
    let stream = deadline(async { crate::ipc::connect_async(file).await.map_err(|_| format!("Nothing runs the session {} now, so its tools can't run.", file.display())) }).await?;
    let (read, mut write) = tokio::io::split(stream);
    write_frame(&mut write, &request).await?;
    let line = frame(&mut tokio::io::BufReader::new(read)).await?.unwrap_or_default();
    let answer: Value = serde_json::from_str(&line).map_err(|_| "The session's runtime ended without an answer.".to_string())?;
    match answer.get("error") {
        Some(error) => Err(error.as_str().map_or_else(|| error.to_string(), str::to_string)),
        None => Ok(answer),
    }
}
