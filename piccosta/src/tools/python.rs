// The python tool (code mode): the model writes Python that calls the session's own tools as
// functions, so a batch of calls, a loop over items, or calls where one result decides the next are
// one call, and the results it doesn't print never pass through its context. It is full CPython in
// one interpreter per session that keeps its variables between calls, as Pydantic AI's IPython code
// mode and Codex's exec cells do, and comes from the reviewed script tool (experimental branch,
// tools/script.rs, Monty) with Monty gone:
// - Per model, by `python.mode`: "only" sends the model python as its only direct tool (the
//   computer stays direct: look, act, look again is one step at a time), every other tool a
//   function in it, as Codex's code_mode_only does; "offer" sends it beside the direct tools; "off"
//   (the default) leaves it out.
// - The functions are the session's tool list as it stands, each a typed Python signature with its
//   tool's description and what it returns: return-shape hints were the largest single effect on
//   weaker models in "Beyond Plain MCP" (arXiv 2611.19123). Each call comes back to piccosta over
//   the interpreter's pipe and runs under the session's rules: its arguments validated as the agent
//   loop validates them, the session's approval gate, the session's cwd, and the cell's abort.
//   A call that every gate passes unasked (no question of its own, and it only reads or the
//   session's gate passes everything without a question, as the TUI's and rpc's full access do)
//   runs at once; any other is asked through the agent loop, which holds the gate. Known limit: a
//   cell in the background has no agent loop to ask through, so such a call made after the cell
//   moved there is refused with a message saying so (an ACP client in ask mode, rpc not in full
//   access, or a tool's own question).
// - Every call a cell makes is recorded in the session: in the python call's result details
//   (`calls`), and once the cell is in the background, in its job message's details. Each call's
//   full result also goes to a log in the job directory, which the output names.
// - The model gets back only what the code prints, cut as any tool's text is, plus diagnostics
//   and a log pointer. A cell still running at the soft limit, or when the user
//   sends a message, moves to the background like a bash command, and its end comes as a job
//   message; its own commands stay in the foreground (ToolContext::in_code).
//
// The interpreter is the `python.command` setting (default python3) running WORKER, in a session
// of its own (setsid), so an abort or a job's kill ends it and every process it started as one
// group; its variables go with it, and the next call starts a fresh one and says so. It has the
// session's permissions, as bash does, so the python call itself passes the gate as a command
// does, and so does each tool call it makes. It isn't offered in read-only lanes.

use super::jobs::{self, JobEnd, Tail};
use super::{truncate, validate, Tool, ToolContext, ToolFuture, ToolOutput, ToolShared, ToolUpdate};
use crate::message::{Content, ToolDefinition};
use serde_json::{json, Map, Value};
use std::io::Write;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt};
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

pub const NAME: &str = "python";
// The interpreter when `python.command` doesn't name one: whatever python3 is first on PATH.
const DEFAULT_COMMAND: &str = "python3";
// The longest line piccosta reads from the interpreter: a call's arguments as JSON, far past any
// tool's (a write's whole file). A longer one means the interpreter is broken, and the cell ends
// before piccosta holds the line.
const MAX_LINE_BYTES: usize = 64 * 1024 * 1024;
// How long the end of a cell's output gets to arrive after the cell said it ended. The interpreter
// writes it before it says so, and a pipe passes it on in microseconds; a second covers a machine
// under load, and past it the cell's result goes without what's missing.
const OUTPUT_WAIT: Duration = Duration::from_secs(1);
// How long a cell's calls get to stop after it ends: a subagent's stop grace (bash.rs), the
// longest stop any tool takes, and as long again. A call still running then is left to its task
// and named in the cell's error, so the cell's end never waits on it forever.
const CLEANUP_BOUND: Duration = super::bash::SUBAGENT_STOP_GRACE.saturating_mul(2);
// How long a dead interpreter gets to be waited on for its exit status.
const EXIT_WAIT: Duration = Duration::from_secs(1);
// How often the window is sent what the cell has printed so far: bash's throttle.
const UPDATE_THROTTLE: Duration = Duration::from_millis(100);
// The reviewed script tool's ceiling on the length of an accidental tool-call loop.
const MAX_CALLS: usize = 1000;
// Match the shell watcher: one pipe read at a time, with no queue of unread output.
const OUTPUT_CHUNK: usize = 64 * 1024;
// What a cell returns when it was stopped.
const STOPPED: &str = "Operation aborted";

// What each built-in tool's function returns, beyond "the tool's text as a direct call shows it",
// from the tools' own code (read.rs, bash.rs, edit.rs, write.rs, context.rs).
const RETURNS: [(&str, &str); 5] = [
    ("read", "the file's text (truncated past 2000 lines or 50KB with next offset). Images return \"[image]\"."),
    ("bash", "stdout+stderr (last 2000 lines or 50KB, full output path if truncated). Nonzero exit raises ToolError. Foreground unless background=True."),
    ("edit", "\"Successfully replaced N block(s) in PATH.\""),
    ("write", "\"Successfully wrote to PATH\""),
    ("context", "context inventory, entry text, or edit summary."),
];

// The program the interpreter runs. It speaks piccosta's protocol on copies of its stdin and stdout,
// one JSON object a line: a cell to run ({"run", "functions", "marker"}) and the answers to its calls
// ({"call", "text" | "error"}) come in; the calls ({"call", "function", "arguments"}) and each cell's
// end ({"end": its traceback or null}) go out. Its own stdout and stderr (prints, tracebacks, any
// process it starts) go to one pipe, which is what the cell printed; the marker goes after a cell's
// last output, so piccosta knows it has all of it. Tool functions are thread-safe, so calls can run
// at once from a thread pool.
const WORKER: &str = r#"import sys
# The cwd comes off the path while the worker imports, so a project's json.py can't stand in for the
# standard library's; it goes back for the cells, as python itself has it.
cwd_on_path = sys.path[:1] == [""]
if cwd_on_path:
    del sys.path[0]
import itertools, json, linecache, os, queue, threading, traceback
protocol_in = os.fdopen(os.dup(0), "r", encoding="utf-8")
protocol_out = os.fdopen(os.dup(1), "w", encoding="utf-8")
null = os.open(os.devnull, os.O_RDONLY)
os.dup2(null, 0)
os.close(null)
os.dup2(2, 1)
if cwd_on_path:
    sys.path.insert(0, "")

class ToolError(RuntimeError):
    """A tool's error, a command's nonzero exit too, with its text."""

namespace = {"__name__": "__main__", "__builtins__": __builtins__, "ToolError": ToolError}
tool_functions = {}
namespace["tools"] = tool_functions
sending = threading.Lock()
waiting = {}
call_ids = itertools.count(1)
cells = queue.Queue()

def send(message):
    with sending:
        protocol_out.write(json.dumps(message, allow_nan=False) + "\n")
        protocol_out.flush()

# A tool call: its arguments (None counts as not given) to piccosta, then wait for its answer.
def call(function, arguments):
    answer = queue.Queue(maxsize=1)
    call_id = next(call_ids)
    waiting[call_id] = answer
    try:
        send({"call": call_id, "function": function, "arguments": {key: value for key, value in arguments.items() if value is not None}})
    except BaseException:
        # A value that can't go over JSON should not leave a waiter behind.
        waiting.pop(call_id, None)
        raise
    reply = answer.get()
    if "error" in reply:
        raise ToolError(reply["error"])
    return reply["text"]

namespace["__piccosta_call__"] = call

# Everything piccosta sends: answers to whichever call waits on them, cells to the loop below. When
# piccosta goes, so does the interpreter.
def read():
    for line in protocol_in:
        message = json.loads(line)
        if "call" in message:
            answer = waiting.pop(message["call"], None)
            if answer is not None:
                answer.put(message)
        else:
            cells.put(message)
    os._exit(0)

threading.Thread(target=read, daemon=True).start()

# Each tool as a function: its signature and docstring from piccosta, its body the call. A
# signature Python can't take (a parameter named like a keyword) falls back to keyword arguments.
def define(functions):
    for name, function in tool_functions.items():
        if namespace.get(name) is function:
            del namespace[name]
    tool_functions.clear()
    for function in functions:
        name = function["name"]
        body = f"\n    return __piccosta_call__({name!r}, locals())\n"
        binding = {}
        try:
            exec("from __future__ import annotations\n" + function["source"] + body, namespace, binding)
        except SyntaxError:
            exec(f"def _tool(**arguments):\n    return __piccosta_call__({name!r}, arguments)\n", namespace, binding)
        defined = binding["_tool"]
        tool_functions[name] = defined
        if name.isidentifier() and name not in {"tools", "ToolError", "__piccosta_call__", "__builtins__", "__name__"}:
            namespace[name] = defined

defined = None
for number in itertools.count(1):
    cell = cells.get()
    if cell["functions"] != defined:
        define(cell["functions"])
        defined = cell["functions"]
    name, code, error = f"<cell {number}>", cell["run"], None
    linecache.cache[name] = (len(code), None, code.splitlines(True), name)
    try:
        exec(compile(code, name, "exec", dont_inherit=True), namespace)
    except BaseException as exception:
        # The traceback from the cell down: the worker's own frame is left out, and a syntax
        # error's frames are the parser's.
        frames = None if isinstance(exception, SyntaxError) else exception.__traceback__.tb_next
        error = "".join(traceback.format_exception(type(exception), exception, frames))
    sys.stdout.flush()
    sys.stderr.flush()
    os.write(1, cell["marker"].encode())
    send({"end": error})
"#;

// How a cell's calls reach the session's gate: where questions go (the agent loop, while the
// python call is in the foreground), and whether the gate passes every call with no question of
// its own unasked (Agent::set_gate).
#[derive(Clone)]
pub struct GateLink {
    pub asks: mpsc::UnboundedSender<GateAsk>,
    pub passes_unasked: bool,
}

// A gate question from a cell's call, for the agent loop, which holds the session's gate: the
// python call it's made in, the tool, its arguments, its own question, whether it only reads, and
// where the answer goes.
pub struct GateAsk {
    pub call_id: String,
    pub name: String,
    pub arguments: Map<String, Value>,
    pub question: Option<String>,
    pub read_only: bool,
    pub answer: oneshot::Sender<Result<(), String>>,
}

// A session's interpreter, kept in its ToolShared: the running process (None until the first call,
// or after one was stopped), the running cell's stop, whether an interpreter was lost since the
// last call (the next result says its variables are gone), and the session's whole tool list, so a
// model switch can choose the mode again (bind).
#[derive(Default)]
pub struct Interpreter {
    worker: Arc<tokio::sync::Mutex<Option<Worker>>>,
    running: Mutex<Option<CancellationToken>>,
    lost: AtomicBool,
    unbound: Mutex<Vec<Arc<dyn Tool>>>,
}

impl Interpreter {
    pub fn unbound(&self) -> Vec<Arc<dyn Tool>> {
        locked(&self.unbound).clone()
    }
}

// The interpreter's process: its pid (its group's), its pipes, and its output as it's read.
struct Worker {
    pid: u32,
    _child: tokio::process::Child,
    input: tokio::process::ChildStdin,
    protocol: tokio::io::BufReader<tokio::process::ChildStdout>,
    output: tokio::process::ChildStderr,
}

// Dropping the interpreter ends it and everything it started.
impl Drop for Worker {
    fn drop(&mut self) {
        crate::proc::kill_group(self.pid, crate::proc::KILL);
        super::reaper::track(self.pid, false);
    }
}

pub struct PythonTool {
    functions: Vec<Arc<dyn Tool>>,
    only: bool,
    command: String,
}

// The session's tool list for `model`: in "only" mode python and the computer, in "offer" python
// beside all of them, in "off" the list as it was. The whole list is kept in the session's
// interpreter for the next model switch.
pub fn bind(list: Vec<Arc<dyn Tool>>, settings: &crate::config::Settings, model: &crate::model::Model, shared: &ToolShared) -> Vec<Arc<dyn Tool>> {
    *locked(&shared.python.unbound) = list.clone();
    let mode = mode(settings, &format!("{}/{}", model.provider, model.id));
    // Full CPython must not give a restricted session the arbitrary execution it lacked. An
    // external ACP agent owns its tools, so it cannot be placed in python-only mode here.
    if !matches!(mode.as_str(), "only" | "offer") || shared.read_only
        || crate::provider::is_external_agent(&model.api)
        || !list.iter().any(|tool| tool.name() == "bash")
        || list.iter().any(|tool| tool.name() == NAME)
    {
        return list;
    }
    let callable = |tool: &Arc<dyn Tool>| !matches!(tool.name(), "computer" | super::say::NAME);
    let functions: Vec<Arc<dyn Tool>> = list.iter().filter(|tool| callable(tool)).cloned().collect();
    let command = settings.get("python.command").and_then(Value::as_str).unwrap_or(DEFAULT_COMMAND).to_string();
    let only = mode == "only";
    let python: Arc<dyn Tool> = Arc::new(PythonTool { functions, only, command });
    std::iter::once(python).chain(list.into_iter().filter(|tool| !only || !callable(tool))).collect()
}

// Persistent Python batching tool for an external ACP agent via piccosta's MCP server, when
// `python.mode` is "only" or "offer" for the ACP model. Excludes `computer` and `context` (which
// requires a piccosta-owned foreground turn).
pub fn for_mcp(list: &[Arc<dyn Tool>], settings: &crate::config::Settings, model: &crate::model::Model, shared: &ToolShared) -> Option<Arc<dyn Tool>> {
    // External agents (agy/acp) own their native tools; only expose MCP `python` when `python.mode`
    // is explicitly configured for them rather than via the unset native default ("offer").
    if settings.get("python.mode").is_none() {
        return None;
    }
    let mode = mode(settings, &format!("{}/{}", model.provider, model.id));
    if !matches!(mode.as_str(), "only" | "offer")
        || shared.read_only
        || !list.iter().any(|tool| tool.name() == "bash")
        || list.iter().any(|tool| tool.name() == NAME)
    {
        return None;
    }
    let functions: Vec<Arc<dyn Tool>> = list
        .iter()
        .filter(|tool| !matches!(tool.name(), "computer" | super::context::NAME | super::say::NAME))
        .cloned()
        .collect();
    let command = settings.get("python.command").and_then(Value::as_str).unwrap_or(DEFAULT_COMMAND).to_string();
    Some(Arc::new(PythonTool { functions, only: false, command }))
}

// `python.mode` for a model: "offer" when unset (exposing python beside all direct tools), a
// single mode string for every model, or an object from provider/id patterns (* for any run of
// characters) to modes where the longest matching pattern wins and unmatched models stay "off".
fn mode(settings: &crate::config::Settings, model: &str) -> String {
    let Some(setting) = settings.get("python.mode") else {
        return "offer".into();
    };
    if let Some(mode) = setting.as_str() {
        return mode.to_string();
    }
    let patterns = setting.as_object().into_iter().flatten().filter_map(|(pattern, mode)| Some((pattern.as_str(), mode.as_str()?)));
    patterns.filter(|(pattern, _)| glob(pattern, model)).max_by_key(|(pattern, _)| pattern.len()).map_or_else(|| "off".into(), |(_, mode)| mode.to_string())
}

// Whether `text` matches `pattern`, where * stands for any run of characters.
fn glob(pattern: &str, text: &str) -> bool {
    match pattern.split_once('*') {
        None => pattern == text,
        Some((head, rest)) => text.strip_prefix(head).is_some_and(|tail| tail.char_indices().map(|(at, _)| at).chain([tail.len()]).any(|at| glob(rest, &tail[at..]))),
    }
}

impl Tool for PythonTool {
    fn name(&self) -> &str {
        NAME
    }

    // The same on every request of a session (its functions are the session's tool list), so it
    // stays in the cached prompt prefix.
    fn definition(&self) -> ToolDefinition {
        let lead = match self.only {
            true => "Run Python in a persistent interpreter (`{cmd}`) that exposes the session's callable tools as functions (use any direct top-level tools like `say` or `computer` directly); variables and imports persist between calls.",
            false => "Run Python in a persistent interpreter (`{cmd}`) for multi-call batches, loops, or filtering; variables and imports persist between calls.",
        };
        let functions: Vec<String> = self.functions.iter().map(|tool| signature(&tool.definition(), tool.name())).collect();
        ToolDefinition {
            name: NAME.into(),
            description: format!(
                "{} Only printed output returns to context (full call results are logged). Tool errors and nonzero bash exits raise ToolError (prior calls stay applied). Use ThreadPoolExecutor for concurrent calls. Prefer read()/edit()/write() over bash() for files. Long-running cells move to the background; restart=true resets the interpreter.\n\nFunctions (keyword arguments, None omitted; non-identifiers in tools[\"name\"]):\n\n{}",
                lead.replace("{cmd}", &self.command),
                functions.join("\n\n")
            ),
            parameters: json!({
                "type": "object",
                "required": ["code"],
                "properties": {
                    "code": {"type": "string", "description": "The Python code"},
                    "restart": {"type": "boolean", "description": "End the interpreter (and code of it still running in the background) and run the code in a fresh one"}
                }
            }),
            constrained_sampling: None,
        }
    }

    fn prompt_snippet(&self) -> Option<&str> {
        match self.only {
            true => Some("run Python that calls the tools as functions: commands, reads, edits, writes, searches and everything else"),
            false => Some("Run Python that calls the other tools as functions; the default for any step with more than one call"),
        }
    }

    fn prompt_guidelines(&self) -> &'static [&'static str] {
        match self.only {
            true => &["Most tools are functions in python (use any direct top-level tools like `say` or `computer` directly): a single command is a one-line program, and a step with several calls (several files, several commands, a loop over items) is one program that prints only what you need; its variables are there in the next call"],
            false => &["When a step needs more than one tool call (several files to read or search, several commands, a loop over items), make them all in one python call that prints only what you need; call a tool directly only for a single call."],
        }
    }

    fn execute<'a>(&'a self, arguments: Map<String, Value>, context: &'a ToolContext) -> ToolFuture<'a> {
        Box::pin(async move {
            let code = arguments.get("code").and_then(Value::as_str).unwrap_or_default().to_string();
            let restart = arguments.get("restart").and_then(Value::as_bool) == Some(true);
            let interpreter = &context.shared.python;
            // One cell at a time: one moved to the background holds the interpreter until it ends,
            // unless restart stops it.
            if restart && let Some(running) = locked(&interpreter.running).as_ref() {
                running.cancel();
            }
            let mut slot = match interpreter.worker.clone().try_lock_owned() {
                Ok(slot) => slot,
                Err(_) if restart => tokio::select! {
                    slot = interpreter.worker.clone().lock_owned() => slot,
                    () = context.cancel.cancelled() => return Err(STOPPED.into()),
                },
                Err(_) => return Err("The interpreter is still running code that moved to the background; its end comes as a message. Wait for it, or call again with restart: true to stop it and start a fresh interpreter.".into()),
            };
            if restart {
                *slot = None;
            }
            let mut note = String::new();
            if slot.is_none() {
                if interpreter.lost.swap(false, Ordering::SeqCst) && !restart {
                    note = "[A fresh interpreter: the previous one was stopped or ended, and its variables are gone.]\n".into();
                }
                *slot = Some(start(context, &self.command)?);
            }
            let pid = slot.as_ref().map_or(0, |worker| worker.pid);
            let stop = CancellationToken::new();
            *locked(&interpreter.running) = Some(stop.clone());

            // The cell runs in a task of its own, so it can go on in the background. Its calls run
            // in the session's context without the turn's borrow of the session, under the cell's
            // stop.
            let inner = ToolContext { session: None, updates: None, cancel: stop.child_token(), in_code: true, ..context.clone() };
            let (output, calls) = (Arc::new(Mutex::new(Printed::default())), Arc::new(Mutex::new(Vec::new())));
            let log = CallLog::new(context);
            let log_path = log.path.clone();
            let (sender, mut receiver) = oneshot::channel();
            let functions = self.functions.clone();
            let cell = Cell { code: code.clone(), output: output.clone(), calls: calls.clone(), updates: context.updates.clone(), log };
            tokio::spawn(async move { sender.send(drive(slot, cell, functions, inner).await) });
            let stop_on_drop = stop.clone().drop_guard();

            // Wait as bash waits on a command: to the end, unless the soft limit passes or the user
            // sends a message first, which move the cell to the background (ahead of an abort, as
            // Esc asks for both).
            let (jobs, started) = (&context.shared.jobs, Instant::now());
            let soft_limit = tokio::time::sleep(jobs.soft_limit);
            let detach = jobs.detach.notified();
            let _detachable = jobs.detachable();
            tokio::pin!(soft_limit, detach);
            let finished = loop {
                tokio::select! {
                    biased;
                    finished = &mut receiver => break finished,
                    () = async {
                        tokio::select! {
                            () = &mut soft_limit => {}
                            () = &mut detach => {}
                        }
                    } => {
                        stop_on_drop.disarm();
                        return Ok(background(context, &code, pid, started, stop, receiver, output, calls, log_path, note));
                    }
                    () = context.cancel.cancelled(), if !stop.is_cancelled() => stop.cancel(),
                }
            };
            // Even an aborted cell has results. Return them with the error instead of losing
            // the call records by returning Err to the agent loop.
            let error = match finished {
                Ok(Ok(error)) => error,
                Ok(Err(error)) => Some(error),
                Err(_) => Some(STOPPED.into()),
            };
            let printed = locked(&output).tail.text().0;
            let calls = std::mem::take(&mut *locked(&calls));
            let text = report(&note, &printed, error.as_deref(), calls.len(), &log_path);
            Ok(ToolOutput { content: vec![Content::text(cut(&text))], details: Some(json!({"calls": calls})), is_error: error.is_some() })
        })
    }
}

// Move a running cell to the background: a job like a command's, its log starting with what the
// cell printed so far, and a task that sends the job's message when the cell ends (or its kill
// stops it). Output: what the model reads now, with the calls made so far in its details.
#[allow(clippy::too_many_arguments)]
fn background(context: &ToolContext, code: &str, pid: u32, started: Instant, stop: CancellationToken, receiver: oneshot::Receiver<Result<Option<String>, String>>, output: Arc<Mutex<Printed>>, calls: Arc<Mutex<Vec<Value>>>, log_path: PathBuf, note: String) -> ToolOutput {
    let jobs = &context.shared.jobs;
    let session_tag: String = if context.session_id.is_empty() { std::process::id().to_string() } else { context.session_id.chars().take(8).collect() };
    let kill = CancellationToken::new();
    let mut printed = locked(&output);
    let so_far = printed.tail.text().0;
    let spill_path = jobs.spill_path(&context.cwd);
    let spill = std::fs::File::create(&spill_path).and_then(|mut file| file.write_all(so_far.as_bytes()).map(|()| (spill_path, file))).ok();
    let job = jobs.start(&session_tag, code, pid, kill.clone(), started, spill, false);
    let job_id = job.id;
    // From here on what the cell prints goes to the job's log, and its message carries the rest.
    printed.tail.sent();
    printed.job = Some(job);
    drop(printed);
    let made = std::mem::take(&mut *locked(&calls));
    let reply = format!(
        "{note}{}[Still running after {}; moved to background job {job_id}, pid {pid}. What it prints from now on and how it ends come in a message when it ends; do not poll or sleep. Continue with other work or end your turn. To stop it: kill -- -{pid}, or python with restart: true.{}]",
        if so_far.is_empty() { String::new() } else { format!("{}\n\n", cut(so_far.trim_end())) },
        jobs::seconds_text(started.elapsed()),
        if made.is_empty() { String::new() } else { format!(" Full results of its tool calls so far: {}", log_path.display()) }
    );
    let (shared, code, parent_call_id) = (context.shared.clone(), code.to_string(), context.call_id.clone());
    tokio::spawn(async move {
        let mut receiver = receiver;
        let finished = tokio::select! {
            finished = &mut receiver => finished,
            // A kill (/stop, the model's kill, the session's end) stops the cell; its message
            // still goes, saying why.
            () = kill.cancelled() => {
                stop.cancel();
                receiver.await
            }
        };
        let mut printed = locked(&output);
        let Some(mut job) = printed.job.take() else { return };
        let calls = std::mem::take(&mut *locked(&calls));
        let (end, error) = match finished {
            Ok(Ok(error)) => (JobEnd::Exited(i32::from(error.is_some())), error),
            Ok(Err(error)) => (JobEnd::Failed(error), None),
            Err(_) => (JobEnd::Failed(STOPPED.into()), None),
        };
        let ending = ending(error.as_deref(), calls.len(), &log_path);
        if !ending.is_empty() {
            let ending = format!("\n{ending}\n");
            job.write(ending.as_bytes());
            printed.tail.push(ending.as_bytes());
        }
        job.details.insert("parentToolCallId".into(), parent_call_id.into());
        job.details.insert("calls".into(), Value::Array(calls));
        shared.jobs.finish(job, &code, &printed.tail, end);
    });
    ToolOutput { content: vec![Content::text(reply)], details: Some(json!({"calls": made, "jobId": job_id})), is_error: false }
}

// Start the session's interpreter: the executable `command` running WORKER in the
// session's cwd and environment, in a session of its own, on the reaper's list so it dies with
// piccosta. Its stdout and stderr share a pipe distinct from the tool protocol.
fn start(context: &ToolContext, command: &str) -> Result<Worker, String> {
    let mut process = std::process::Command::new(command);
    process.args(["-u", "-c", WORKER]).current_dir(&context.cwd).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    super::bash::session_environment(&mut process, context);
    crate::proc::shell_setup(&mut process, false);
    let mut child = tokio::process::Command::from(process).kill_on_drop(true).spawn().map_err(|error| format!("could not start the interpreter `{command}`: {error} (python.command in settings names it)"))?;
    let pid = child.id().ok_or("the interpreter has no process")?;
    crate::proc::attach(pid).map_err(|error| format!("the interpreter's job: {error}"))?;
    super::reaper::track(pid, true);
    let (Some(input), Some(protocol), Some(output)) = (child.stdin.take(), child.stdout.take(), child.stderr.take()) else {
        crate::proc::kill_group(pid, crate::proc::KILL);
        super::reaper::track(pid, false);
        return Err("the interpreter has no pipes".into());
    };
    Ok(Worker { pid, _child: child, input, protocol: tokio::io::BufReader::new(protocol), output })
}

// What a cell has printed: its tail (what the model is shown), and its job once it's in the
// background, whose log gets everything from then on.
#[derive(Default)]
struct Printed {
    tail: Tail,
    job: Option<jobs::Job>,
}

// One cell as drive runs it: its code, where its printing and call records go, the
// window's updates, and the call log.
struct Cell {
    code: String,
    output: Arc<Mutex<Printed>>,
    calls: Arc<Mutex<Vec<Value>>>,
    updates: Option<mpsc::UnboundedSender<ToolUpdate>>,
    log: CallLog,
}

// Run one cell in the interpreter and answer its tool calls until it ends. Input: the interpreter
// (held for the whole cell), the cell, the functions it may call and the context its calls run in.
// Output: its traceback, if it ended in one; Err when it was stopped or the interpreter died, which
// leaves no interpreter (the next call starts one).
async fn drive(mut slot: tokio::sync::OwnedMutexGuard<Option<Worker>>, mut cell: Cell, functions: Vec<Arc<dyn Tool>>, context: ToolContext<'static>) -> Result<Option<String>, String> {
    let interpreter = context.shared.clone();
    let Some(worker) = slot.as_mut() else { return Err("no interpreter".into()) };
    let marker = format!("\u{1e}piccosta-cell-end-{}\u{1e}", uuid::Uuid::new_v4().simple());
    let sources: Vec<Value> = functions.iter().map(|tool| json!({"name": tool.name(), "source": signature(&tool.definition(), "_tool")})).collect();
    let start = json!({"run": cell.code, "functions": sources, "marker": marker});
    let mut sent = send(worker, &start, &context.cancel).await;
    // Each call runs as a task answering its id; its record waits for its result.
    let mut running: JoinSet<(u64, Result<ToolOutput, String>, u64)> = JoinSet::new();
    let mut made: std::collections::HashMap<u64, (String, Value)> = std::collections::HashMap::new();
    let (mut line, mut last_update) = (Vec::new(), None::<Instant>);
    let (mut output, mut prefix) = (vec![0; OUTPUT_CHUNK], Vec::new());
    let (mut sealed, mut output_open) = (false, true);
    let mut call_count = 0;
    let mut ended = loop {
        if let Err(error) = sent {
            break Err(error);
        }
        tokio::select! {
            read = async { (&mut worker.protocol).take((MAX_LINE_BYTES + 1 - line.len()) as u64).read_until(b'\n', &mut line).await } => {
                if line.len() > MAX_LINE_BYTES {
                    break Err(format!("the interpreter sent a line over {} MiB", MAX_LINE_BYTES >> 20));
                }
                if read.is_err() || !line.ends_with(b"\n") {
                    break Err(died(worker).await);
                }
                let Ok(message) = serde_json::from_slice::<Value>(&std::mem::take(&mut line)) else {
                    break Err("the interpreter sent invalid JSON".into());
                };
                if let Some(call_id) = message["call"].as_u64() {
                    let name = message["function"].as_str().unwrap_or_default().to_string();
                    let given = message["arguments"].as_object().cloned().unwrap_or_default();
                    if made.contains_key(&call_id) {
                        break Err("the interpreter reused an outstanding call id".into());
                    }
                    made.insert(call_id, (name.clone(), Value::Object(given.clone())));
                    call_count += 1;
                    if call_count > MAX_CALLS {
                        break Err(format!("the cell made more than {MAX_CALLS} tool calls"));
                    }
                    let tool = functions.iter().find(|tool| tool.name() == name).cloned();
                    running.spawn(run_call(call_id, name, tool, given, context.clone()));
                } else if let Some(end) = message.get("end") {
                    break Ok(end.as_str().map(str::to_string));
                } else {
                    break Err("the interpreter sent an unknown message".into());
                }
            }
            read = worker.output.read(&mut output), if output_open && !sealed => {
                match read {
                    Ok(bytes @ 1..) => {
                        let mut printed = locked(&cell.output);
                        sealed = printed.push_marked(&output[..bytes], marker.as_bytes(), &mut prefix);
                        if let Some(updates) = &cell.updates && last_update.is_none_or(|last| last.elapsed() >= UPDATE_THROTTLE) {
                            last_update = Some(Instant::now());
                            let _ = updates.send(ToolUpdate { content: vec![Content::text(printed.tail.text().0)], details: None });
                        }
                    }
                    _ => output_open = false,
                }
            }
            // A call finished: recorded in the session and the log, and its text (or its error, to
            // raise as ToolError) to the cell.
            Some(Ok((call_id, result, duration_ms))) = running.join_next() => {
                let answer = answer(call_id, made.remove(&call_id), result, duration_ms, &mut cell);
                sent = send(worker, &answer, &context.cancel).await;
            }
            () = context.cancel.cancelled() => break Err(STOPPED.to_string()),
            () = context.shared.jobs.closed.cancelled() => break Err(STOPPED.to_string()),
        }
    };
    // The marker was written before the protocol's end. Either pipe may be read first.
    if ended.is_ok() && !sealed {
        let read_marker = async {
            while let Ok(bytes @ 1..) = worker.output.read(&mut output).await {
                if locked(&cell.output).push_marked(&output[..bytes], marker.as_bytes(), &mut prefix) {
                    return true;
                }
            }
            false
        };
        if !output_open || !matches!(tokio::time::timeout(OUTPUT_WAIT, read_marker).await, Ok(true)) {
            ended = Err("the interpreter ended the cell without sealing its output".into());
        }
    }
    if !prefix.is_empty() {
        locked(&cell.output).push(&prefix);
    }
    // However it ended, stop the calls still running and wait for them to clean up (a command
    // dies with its group), up to CLEANUP_BOUND; a stopped cell or a dead interpreter takes the
    // interpreter, and everything it started, with it.
    context.cancel.cancel();
    if ended.is_err() {
        if let Some(mut worker) = slot.take() {
            // End the group before reaping its leader: a child may still have the pipes open.
            crate::proc::kill_group(worker.pid, crate::proc::KILL);
            let _ = worker._child.wait().await;
        }
        interpreter.python.lost.store(true, Ordering::SeqCst);
    }
    let cleaned = tokio::time::timeout(CLEANUP_BOUND, async {
        while let Some(finished) = running.join_next().await {
            if let Ok((call_id, result, duration_ms)) = finished {
                answer(call_id, made.remove(&call_id), result, duration_ms, &mut cell);
            }
        }
    });
    let cleanup_timed_out = cleaned.await.is_err();
    let unfinished = made.len();
    if unfinished != 0 {
        // Keep a record for every call the host saw, even if it panicked or did not stop. Do not
        // abort a mutation mid-write; a detached mutation still holds its own file lock.
        running.detach_all();
        for (call_id, call) in made {
            let error = if cleanup_timed_out { "Tool did not stop before the cleanup deadline" } else { "Tool ended without a result" };
            answer(call_id, Some(call), Err(error.into()), 0, &mut cell);
        }
    }
    *locked(&interpreter.python.running) = None;
    if cleanup_timed_out {
        return Err(format!("the cell ended, but {unfinished} tool calls didn't stop within {} s", CLEANUP_BOUND.as_secs()));
    }
    ended
}

// Write one protocol message. An unresponsive worker must not hold up cancellation.
async fn send(worker: &mut Worker, message: &Value, cancel: &CancellationToken) -> Result<(), String> {
    let line = format!("{message}\n");
    tokio::select! {
        () = cancel.cancelled() => Err(STOPPED.into()),
        written = worker.input.write_all(line.as_bytes()) => written.map_err(|error| format!("could not write to the interpreter: {error}")),
    }
}

// One call a cell made, run as the agent loop runs one: the function must exist, its arguments
// pass the tool's schema, and it passes the session's gate or, with no gate, the tool's own
// question refuses it. A call every gate passes unasked (no question, and it only reads or this
// gate passes everything without one) needs no asking; the rest are asked through the agent
// loop, which a cell in the background can't reach. Output: its id, result and duration.
async fn run_call(call_id: u64, name: String, tool: Option<Arc<dyn Tool>>, given: Map<String, Value>, context: ToolContext<'static>) -> (u64, Result<ToolOutput, String>, u64) {
    let started = Instant::now();
    let checked = tool.ok_or_else(|| format!("no function {name}")).and_then(|tool| {
        let schema = tool.definition().parameters;
        validate::validate(tool.name(), &schema, &tool.prepare_arguments(given)).map(|arguments| (tool, arguments))
    });
    let result = match checked {
        Err(error) => Err(error),
        Ok((tool, arguments)) => {
            let question = tool.approval(&arguments);
            let allowed = match &context.gate {
                None => question.map_or(Ok(()), |question| Err(format!("{question} No user approval is available here; the call was refused."))),
                Some(gate) if question.is_none() && (tool.read_only() || gate.passes_unasked) => Ok(()),
                Some(gate) => {
                    let (answer, answered) = oneshot::channel();
                    let ask = GateAsk { call_id: context.call_id.clone(), name: name.clone(), arguments: arguments.clone(), question, read_only: tool.read_only(), answer };
                    let nobody = || format!("This {name} call needs the session's approval, and nobody can be asked: the python call it was made in has moved to the background.");
                    match gate.asks.send(ask) {
                        Err(_) => Err(nobody()),
                        Ok(()) => tokio::select! {
                            answered = answered => answered.unwrap_or_else(|_| Err(nobody())),
                            () = context.cancel.cancelled() => Err(STOPPED.to_string()),
                        },
                    }
                }
            };
            match allowed {
                Ok(()) if context.cancel.is_cancelled() => Err(STOPPED.into()),
                Ok(()) => tool.execute(arguments, &context).await,
                Err(refused) => Err(refused),
            }
        }
    };
    (call_id, result, started.elapsed().as_millis() as u64)
}

// A finished call: its record in the session (name, arguments, the result as a direct call's would
// be saved, its duration), its full result in the log, and the text for the interpreter.
fn answer(call_id: u64, made: Option<(String, Value)>, result: Result<ToolOutput, String>, duration_ms: u64, cell: &mut Cell) -> Value {
    let (name, arguments) = made.unwrap_or_default();
    let (content, details, is_error) = match &result {
        Ok(output) => (output.content.clone(), output.details.clone(), output.is_error),
        Err(error) => (vec![Content::text(error.clone())], None, true),
    };
    let text = text_of(&content);
    let record = json!({"id": call_id, "name": name, "arguments": arguments, "content": content, "details": details, "isError": is_error, "durationMs": duration_ms});
    cell.log.write(&record);
    locked(&cell.calls).push(record);
    match is_error {
        false => json!({"call": call_id, "text": text}),
        true => json!({"call": call_id, "error": text}),
    }
}

impl Printed {
    fn push(&mut self, chunk: &[u8]) {
        self.tail.push(chunk);
        if let Some(job) = &mut self.job {
            job.write(chunk);
        }
    }

    // Pass bytes through until the marker. Hold only a suffix that could be the beginning of a
    // marker split across pipe reads. Output: whether this read ended the cell's output.
    fn push_marked(&mut self, chunk: &[u8], marker: &[u8], prefix: &mut Vec<u8>) -> bool {
        prefix.extend_from_slice(chunk);
        if let Some(index) = prefix.windows(marker.len()).position(|window| window == marker) {
            self.push(&prefix[..index]);
            prefix.clear();
            return true;
        }
        let held = (1..marker.len().min(prefix.len() + 1)).rev().find(|&size| prefix.ends_with(&marker[..size])).unwrap_or(0);
        let shown = prefix.len() - held;
        self.push(&prefix[..shown]);
        prefix.drain(..shown);
        false
    }
}

// Why the interpreter's pipe closed before its cell ended: its exit status (what it printed, a
// fatal error's message among it, is in the cell's output).
async fn died(worker: &mut Worker) -> String {
    let status = tokio::time::timeout(EXIT_WAIT, worker._child.wait()).await;
    let how = match status {
        Ok(Ok(status)) => status.to_string(),
        _ => "still running, now stopped".into(),
    };
    format!("the interpreter ended before the code did ({how}); its variables are gone, and the next call starts a fresh one")
}

// Each call's full result, appended as calls finish to a file in the session's job directory. The
// file is made at the first call, so a cell that makes none leaves nothing behind.
struct CallLog {
    path: PathBuf,
    file: Option<std::fs::File>,
}

impl CallLog {
    fn new(context: &ToolContext) -> CallLog {
        let name = format!("python-{}.log", &uuid::Uuid::new_v4().simple().to_string()[..16]);
        CallLog { path: context.shared.jobs.job_dir(&context.cwd).join(name), file: None }
    }

    // Write the same result as the session record, including non-text blocks and edit diffs.
    fn write(&mut self, record: &Value) {
        if self.file.is_none() {
            self.file = crate::platform::private_file(std::fs::OpenOptions::new().create_new(true).write(true)).open(&self.path).ok();
        }
        if let Some(file) = &mut self.file {
            let _ = writeln!(file, "{record}");
        }
    }
}

// What the model reads: a fresh interpreter's note, the printed text, then the traceback with a
// reminder that the calls before it have run, then where each call's full result is.
fn report(note: &str, printed: &str, error: Option<&str>, calls: usize, log_path: &std::path::Path) -> String {
    let (text, ending) = (format!("{note}{printed}"), ending(error, calls, log_path));
    match (text.is_empty(), ending.is_empty()) {
        (true, true) => "(no output)".into(),
        (_, true) => text,
        (true, false) => ending,
        (false, false) => format!("{}\n{ending}", text.strip_suffix('\n').unwrap_or(&text)),
    }
}

// What follows a cell's printing: its traceback, and the line naming the call log when it made
// calls, saying that those before an error have run.
fn ending(error: Option<&str>, calls: usize, log_path: &std::path::Path) -> String {
    let log = match calls {
        0 => None,
        calls if error.is_some() => Some(format!("({calls} calls ran before the error; their effects stay. Full results: {})", log_path.display())),
        calls => Some(format!("[Full results of {calls} tool calls: {}]", log_path.display())),
    };
    [error.map(|error| error.trim_end().to_string()), log].into_iter().flatten().collect::<Vec<_>>().join("\n")
}

// Text cut as any tool's is, from the end.
fn cut(text: &str) -> String {
    let cut = truncate::truncate_tail(text, truncate::DEFAULT_MAX_LINES, truncate::DEFAULT_MAX_BYTES);
    match cut.truncated {
        true => format!("{}\n\n[Showing the end only: {} of {}. Print less.]", cut.content, truncate::format_size(cut.output_bytes), truncate::format_size(cut.total_bytes)),
        false => text.to_string(),
    }
}

// A tool as the Python function a cell calls: its parameters typed and keyword-only, the ones it
// requires first, and as its docstring its description on one line and what it returns.
fn signature(definition: &ToolDefinition, function_name: &str) -> String {
    let schema = &definition.parameters;
    let required: Vec<&str> = schema["required"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    let properties = schema["properties"].as_object().into_iter().flatten();
    let (needed, optional): (Vec<_>, Vec<_>) = properties.partition(|(name, _)| required.contains(&name.as_str()));
    let parameters: Vec<String> = needed.iter().map(|(name, kind)| format!("{name}: {}", python_type(kind)))
        .chain(optional.iter().map(|(name, kind)| format!("{name}: {} | None = None", python_type(kind))))
        .collect();
    let parameters = if parameters.is_empty() { String::new() } else { format!("*, {}", parameters.join(", ")) };
    let returns = RETURNS.iter().find(|(name, _)| *name == definition.name).map_or("the tool's text.", |(_, returns)| returns);
    let description = definition.description.split_whitespace().collect::<Vec<_>>().join(" ");
    // Quote the tool's description as a string, never as code.
    let doc = Value::String(format!("{description} Returns {returns}"));
    format!("def {function_name}({parameters}) -> str:\n    {doc}")
}

// A JSON Schema type as Python spells it: str, int, float, bool, list[...], an object as its keys
// and their types, an enum as a Literal of its values, and a union for anyOf, oneOf or a list of
// types.
fn python_type(schema: &Value) -> String {
    let union = |options: &Vec<Value>| options.iter().map(python_type).collect::<Vec<_>>().join(" | ");
    if let Some(values) = schema["enum"].as_array() {
        return format!("Literal[{}]", values.iter().map(Value::to_string).collect::<Vec<_>>().join(", "));
    }
    if let Some(options) = schema["anyOf"].as_array().or(schema["oneOf"].as_array()) {
        return union(options);
    }
    if let Some(types) = schema["type"].as_array() {
        return union(&types.iter().map(|kind| json!({"type": kind})).collect());
    }
    match schema["type"].as_str() {
        Some("string") => "str".into(),
        Some("integer") => "int".into(),
        Some("number") => "float".into(),
        Some("boolean") => "bool".into(),
        Some("null") => "None".into(),
        Some("array") => format!("list[{}]", python_type(&schema["items"])),
        Some("object") => match schema["properties"].as_object().filter(|fields| !fields.is_empty()) {
            Some(fields) => format!("{{{}}}", fields.iter().map(|(name, kind)| format!("\"{name}\": {}", python_type(kind))).collect::<Vec<_>>().join(", ")),
            None => "dict".into(),
        },
        _ => "Any".into(),
    }
}

// A tool result's text: its text blocks, an image as a marker.
fn text_of(content: &[Content]) -> String {
    let block = |block: &Content| match block {
        Content::Text { text, .. } => text.clone(),
        Content::Image { .. } => "[image]".to_string(),
        _ => String::new(),
    };
    content.iter().map(block).collect::<Vec<_>>().join("\n")
}

fn locked<T>(shared: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    shared.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}
