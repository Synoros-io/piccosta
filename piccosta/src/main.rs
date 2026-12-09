// The piccosta command: the terminal UI, `-p` and `--mode json` runs, rpc mode, and `piccosta auth
// status`.

use piccosta::agent::Event;
use piccosta::message::{AgentMessage, Content, StopReason};
use piccosta::{auth, cli, config, model};
use std::io::{IsTerminal, Write};
use std::process::ExitCode;
use std::time::Duration;

// How long a piped stdin may stay silent before the run starts without it. pi waits forever, so
// `sleep 60 | pi -p x` hung; the piccosta launcher added this guard (bin/piccosta:160-192).
const STDIN_WAIT_ENV: &str = "PICCOSTA_STDIN_WAIT_S";
const DEFAULT_STDIN_WAIT_SECONDS: u64 = 30;

// The exit code for a command line that can't run (sysexits' EX_USAGE is 64; 2 is what shells and
// argument parsers use, and what pi exits with on a bad flag).
const USAGE_EXIT_CODE: u8 = 2;

// `piccosta auth status`: for each account piccosta knows (auth::ACCOUNTS), then each other
// provider models.json configures, whether a credential resolves and where it comes from. Keys are
// never printed. A provider with none is listed, not a failure: the user has the accounts they
// have. A provider is ok exactly when credential_for, which its runs use, accepts it. Output: exit
// 1 when none is ok.
async fn auth_status() -> Result<ExitCode, String> {
    let agent_dir = config::agent_dir();
    let paths = auth::CredentialPaths::from_environment(&agent_dir);
    let registry = model::ModelRegistry::load(&agent_dir.join("models.json"))?;
    let accounts = auth::ACCOUNTS.iter().map(|account| (account.provider, account.plan));
    let serves = |provider: &str| registry.provider_config(provider).is_some_and(|config| config.base_url.is_some() || !config.command.is_empty() || !config.models.is_empty());
    let configured = registry.configured().filter(|provider| auth::account(provider).is_none() && serves(provider)).map(|provider| (provider, provider));
    let mut any = false;
    for (provider, name) in accounts.chain(configured).collect::<Vec<_>>() {
        match auth::credential_for(provider, registry.provider_config(provider), &paths).await {
            Ok(credential) => {
                any = true;
                println!("ok   {name:<12} {}", credential.source);
            }
            Err(error) => println!("--   {name:<12} {error}"),
        }
    }
    Ok(if any { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}

// Piped stdin, trimmed, or "" when it's a terminal, empty, or silent past the wait.
async fn read_piped_stdin() -> String {
    if std::io::stdin().is_terminal() {
        return String::new();
    }
    let wait = std::env::var(STDIN_WAIT_ENV).ok().and_then(|seconds| seconds.parse().ok()).unwrap_or(DEFAULT_STDIN_WAIT_SECONDS);
    // The read runs on a plain thread, not tokio's blocking pool. On a pipe nobody writes to or
    // closes, it never returns, and the runtime waits for its blocking tasks at exit: the process
    // would hang after the run, with SIGTERM's listener already gone.
    let (started_sender, started) = tokio::sync::oneshot::channel::<bool>();
    let (rest_sender, rest) = tokio::sync::oneshot::channel::<Vec<u8>>();
    std::thread::spawn(move || {
        use std::io::Read;
        let mut stdin = std::io::stdin().lock();
        let mut first = [0u8; 1];
        let arrived = matches!(stdin.read(&mut first), Ok(1));
        let _ = started_sender.send(arrived);
        if arrived {
            let mut bytes = vec![first[0]];
            let _ = stdin.read_to_end(&mut bytes);
            let _ = rest_sender.send(bytes);
        }
    });
    match tokio::time::timeout(Duration::from_secs(wait), started).await {
        Ok(Ok(true)) => {
            let bytes = rest.await.unwrap_or_default();
            piccosta::js::trim(&String::from_utf8_lossy(&bytes)).to_string()
        }
        Ok(_) => String::new(),
        Err(_) => {
            eprintln!("piccosta: nothing arrived on stdin for {wait} s ({STDIN_WAIT_ENV}); running without it");
            String::new()
        }
    }
}

fn write_line(line: &str) {
    let mut stdout = std::io::stdout().lock();
    if stdout.write_all(line.as_bytes()).and_then(|()| stdout.write_all(b"\n")).and_then(|()| stdout.flush()).is_err() {
        // The reader went away (EPIPE): nothing more can be reported.
        std::process::exit(1);
    }
}

// A print or json run: what's queued in the session, every message in turn, then whatever is sent
// to its runtime while it runs, and (text mode) the last prompt's answer on stdout. Output: the exit code, or
// the error that stopped the run before it began.
async fn run_print(args: cli::Args) -> Result<ExitCode, String> {
    let json = args.mode.as_deref() == Some("json");
    let host = std::sync::Arc::new(piccosta::host::Host::for_args(&args));
    host.show_settings_errors();
    let session = host.opening(&args)?;
    let emit: piccosta::agent::EventSink = if json {
        Box::new(|event: &Event| write_line(&serde_json::to_string(event).unwrap_or_default()))
    } else {
        Box::new(|_event: &Event| {})
    };
    let (model, thinking, note) = host.launch(&args)?;
    if let Some(listing) = host.listing(Some(&session), model.as_deref()) {
        listing.await;
    }
    let (mut agent, tool_shared) = host.open(session, model.as_deref(), thinking.as_deref(), emit, true)?;
    if let Some(level) = thinking.as_deref().filter(|level| *level != agent.thinking_level()) {
        eprintln!("{}/{} doesn't take {level}; it runs at {}", agent.model().provider, agent.model().id, agent.thinking_level());
    }
    if let Some(note) = note {
        eprintln!("{}", piccosta::scale::fell_back(&note, &format!("{}/{}", agent.model().provider, agent.model().id)));
    }
    if let Some(name) = &args.name {
        agent.set_name(name).map_err(|error| format!("could not write the session: {error}"))?;
    }
    if json {
        write_line(&serde_json::to_string(agent.session.header()).unwrap_or_default());
    }
    // The first prompt is piped stdin, then a blank line, then the first message (pi runs the two
    // together, so a file's last line fused with the question); each further message is a prompt
    // of its own. With neither, and nothing queued in the session, there's nothing to answer, which
    // is an error, not a quiet success.
    let stdin = read_piped_stdin().await;
    let mut messages = args.messages.clone().into_iter();
    let first = [stdin, messages.next().unwrap_or_default()].into_iter().filter(|part| !part.is_empty()).collect::<Vec<_>>().join("\n\n");
    let prompts: Vec<String> = std::iter::once(first).filter(|text| !text.is_empty()).chain(messages).collect();
    if prompts.is_empty() && agent.session.queued().is_empty() {
        return Err("nothing to answer: give a message, or pipe one in".into());
    }
    // The team (--pair or --trio, recorded with the session, or the one it already has): each
    // answer goes round it as in the terminal UI, and the run ends after the exchange.
    let team = match &args.team {
        Some(team) => piccosta::host::record_team(&host.registry()?, &mut agent.session, team)?,
        None => piccosta::host::team(&agent.session),
    };
    let before = agent.session.context().messages.len();
    // The run is the session's runtime, which ends when nothing is left to answer; the first
    // failure to write the session is the run's error.
    let failed = std::rc::Rc::new(std::cell::RefCell::new(None));
    let failure = failed.clone();
    let (commands, task, _) = piccosta::runtime::spawn(host.clone(), agent, tool_shared, true, true, move |done| {
        if let Err(error) = done.result {
            failure.borrow_mut().get_or_insert(error);
        }
    });
    for prompt in prompts {
        let _ = commands.send(piccosta::runtime::Command::Prompt(piccosta::message::UserMessage::new(&prompt, Vec::new(), piccosta::message::InputOrigin::cli("print"))));
    }
    // SIGTERM and SIGHUP close the runtime, which stops the run, keeps what it hadn't read in the
    // session and kills its jobs with their process groups. SIGINT goes the SIGTERM way (exit 143),
    // as longcmd made it: Node's default left jobs running (longcmd.ts:350-363).
    let signalled = std::rc::Rc::new(std::cell::Cell::new(None));
    let (signal_code, closer) = (signalled.clone(), commands.clone());
    tokio::task::spawn_local(async move {
        let code = piccosta::proc::termination(true).await;
        signal_code.set(Some(code));
        let _ = closer.send(piccosta::runtime::Command::Close(None));
        tokio::time::sleep(piccosta::runtime::STOP_WAIT).await;
        std::process::exit(code.into());
    });
    drop(commands);
    let agent = task.await.map_err(|error| error.to_string())?;
    // The last answer's Claude query waits for a next message that won't come here.
    piccosta::provider::shutdown().await;
    if let Some(code) = signalled.get() {
        return Ok(ExitCode::from(code));
    }
    if let Some(error) = failed.borrow_mut().take() {
        return Err(error);
    }
    // With a team, every reply of the run is printed under the model that wrote it, so the
    // conversation reads as it happened; alone, only the last message is (below).
    if !json && !team.models.is_empty() {
        let mut speaker = String::new();
        let history = agent.session.context().messages;
        for message in history.iter().skip(before) {
            let AgentMessage::Assistant(reply) = message else { continue };
            let model = format!("{}/{}", reply.provider, reply.model);
            if model != speaker {
                write_line(&format!("\n── {model} ──"));
                speaker = model;
            }
            reply.content.iter().for_each(|block| if let Content::Text { text, .. } = block { write_line(text) });
        }
    }
    // A subagent's session is one task: done when its run is, so it closes and leaves its parent's
    // list.
    if std::env::var_os(piccosta::tools::subagent::CHILD_ENV).is_some()
        && let Some(file) = agent.session.file()
    {
        piccosta::session::set_closed(&host.agent_dir, file, true);
    }

    // The last message, when it's the model's (print-mode.ts:139-159). A run that ended in an
    // error exits 1 in json mode too, so a script checking $? sees it (pi's json mode exits 0).
    let messages = agent.session.context().messages;
    // An external agent may leave tool results after its failed assistant message. Those results
    // must be kept, but must not hide the failure from the command's exit status.
    let Some(answer) = messages.iter().rev().find_map(|message| if let AgentMessage::Assistant(answer) = message { Some(answer) } else { None }) else { return Ok(ExitCode::SUCCESS) };
    if matches!(answer.stop_reason, StopReason::Error | StopReason::Aborted) {
        if !json {
            let reason = if answer.stop_reason == StopReason::Error { "error" } else { "aborted" };
            eprintln!("{}", answer.error_message.clone().unwrap_or_else(|| format!("Request {reason}")));
        }
        return Ok(ExitCode::FAILURE);
    }
    if json || !team.models.is_empty() {
        return Ok(ExitCode::SUCCESS);
    }
    // The answer is every turn that ended since the last prompt, in order: a job still running
    // after the model's answer starts another turn when it ends, and the model's reply to that
    // news (often "nothing to do") would otherwise be all a subagent's parent gets.
    let since_prompt = messages.iter().rposition(|message| matches!(message, AgentMessage::User(_))).map_or(0, |prompt| prompt + 1);
    for message in messages.iter().skip(since_prompt) {
        let AgentMessage::Assistant(reply) = message else { continue };
        if reply.stop_reason == StopReason::ToolUse { continue }
        reply.content.iter().for_each(|block| if let Content::Text { text, .. } = block { write_line(text) });
    }
    if answer.stop_reason == StopReason::Length {
        eprintln!("Response was truncated: the model reached its output token limit.");
        return Ok(ExitCode::FAILURE);
    }
    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    #[cfg(target_os = "linux")]
    if std::env::var_os(piccosta::tools::plugin_host::HOST_ENV).is_some() { piccosta::tools::plugin_host::run(); }
    // An image /restart started: what it inherited closes on exec before anything can spawn.
    #[cfg(unix)]
    if std::env::args_os().any(|argument| argument == "--restore") { piccosta::tools::reaper::inherit(); }
    // The session host sets its own environment, the same however it was started, before any
    // thread can read it (service.rs).
    let arguments: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    if arguments.first().is_some_and(|argument| argument == "service") && arguments.iter().skip(1).all(|argument| argument == "--restore") {
        piccosta::service::settle_environment();
    }
    run()
}

// The desktop application is the program beside this one's own executable, resolved through
// any link that named it, so a piccosta and its window come from the same build. It replaces this
// process, keeping the terminal it was started from.
fn desktop(arguments: impl Iterator<Item = std::ffi::OsString>) -> ExitCode {
    let window = std::env::current_exe()
        .and_then(|path| path.canonicalize())
        .map(|path| path.with_file_name(format!("piccosta-desktop{}", std::env::consts::EXE_SUFFIX)));
    let window = match window {
        Ok(window) if window.is_file() => window,
        Ok(window) => {
            eprintln!("piccosta: the desktop application isn't installed beside this piccosta: {} isn't there", window.display());
            return ExitCode::FAILURE;
        }
        Err(error) => {
            eprintln!("piccosta: can't find this piccosta's own path: {error}");
            return ExitCode::FAILURE;
        }
    };
    let mut command = std::process::Command::new(&window);
    command.args(arguments);
    #[cfg(unix)]
    let error = std::os::unix::process::CommandExt::exec(&mut command);
    #[cfg(not(unix))]
    let error = match command.status() {
        Ok(status) => return status.code().and_then(|code| u8::try_from(code).ok()).map_or(ExitCode::FAILURE, ExitCode::from),
        Err(error) => error,
    };
    eprintln!("piccosta: {}: {error}", window.display());
    ExitCode::FAILURE
}

#[tokio::main]
async fn run() -> ExitCode {
    // Started as the watcher by another piccosta (tools/reaper.rs): watch for it to go, and nothing else.
    if std::env::var_os(piccosta::tools::reaper::REAPER_ENV).is_some() {
        piccosta::tools::reaper::run();
        return ExitCode::SUCCESS;
    }
    // `piccosta desktop [ARGS]`: the desktop application, before any model startup. Arguments
    // pass through as the program got them, not as UTF-8.
    let mut raw = std::env::args_os().skip(1);
    if raw.next().is_some_and(|argument| argument == "desktop") {
        return desktop(raw);
    }
    // Each account's model list, fetched again in the background (model.rs); a start with no list
    // kept that reads waits for them, and says what went wrong. The terminal UI shows that too.
    // --help and --version need none.
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    // Local UI control needs no model startup and must never become a prompt.
    if arguments.first().is_some_and(|arg| matches!(arg.as_str(), "open" | "restart" | "tui")) {
        return match piccosta::tui::control::cli(&arguments) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => { eprintln!("piccosta: {error}"); ExitCode::FAILURE }
        };
    }
    // Another node's piccosta asking about this one's sessions (remote.rs): no model startup, and
    // never a prompt. --json (what it speaks anyway) makes a piccosta older than this refuse the
    // line, where `remote` alone would be a prompt to its model.
    if arguments.first().is_some_and(|arg| arg == "remote") && arguments.iter().skip(1).all(|arg| arg == "--json") {
        return piccosta::remote::serve().await.map_or_else(|error| { eprintln!("piccosta: {error}"); ExitCode::FAILURE }, |()| ExitCode::SUCCESS);
    }
    // `piccosta mcp [--session FILE]`: the session's own tools for external agents (mcp.rs).
    // Explicit `--session FILE` always wins; bare `piccosta mcp` binds only when both
    // `PICCOSTA_MCP_BRIDGE=1` and `PICCOSTA_SESSION_FILE` are set (else serves zero tools).
    if arguments.first().is_some_and(|arg| arg == "mcp") {
        let session_file: Option<std::path::PathBuf> = match arguments.as_slice() {
            [_, flag, file] if flag == "--session" => Some(file.into()),
            [_] => {
                let bridged = std::env::var(piccosta::provider::agy::MCP_BRIDGE_ENV).ok().as_deref() == Some("1");
                bridged
                    .then(|| std::env::var_os(piccosta::provider::agy::MCP_SESSION_ENV))
                    .flatten()
                    .filter(|v| !v.is_empty())
                    .map(std::path::PathBuf::from)
            }
            _ => {
                eprintln!("piccosta: usage: piccosta mcp [--session FILE]");
                std::process::exit(2);
            }
        };
        // Tokio's blocking stdio workers can still be in a pipe syscall after the MCP deadline.
        // This process holds no state; don't wait for those workers if the other end stopped.
        match piccosta::mcp::serve(session_file).await {
            Ok(()) => std::process::exit(0),
            Err(error) => { eprintln!("piccosta: {error}"); std::process::exit(1); }
        }
    }
    // `piccosta agy-hook`: PreInvocation hook for agy-stream. Injects piccosta's system prompt
    // and compaction/migration checkpoints as real agy SYSTEM_MESSAGE steps (separate from user
    // messages) only when PICCOSTA_AGY_HOOK_FILE is set; standalone agy gets `{}` immediately.
    if arguments.first().is_some_and(|arg| arg == "agy-hook") {
        match piccosta::provider::agy::run_hook() {
            Ok(()) => std::process::exit(0),
            Err(error) => { eprintln!("piccosta: {error}"); std::process::exit(1); }
        }
    }
    // Asking the session host about itself needs no model startup, and is never a prompt.
    if arguments.first().is_some_and(|arg| arg == "service") && arguments.iter().skip(1).any(|arg| arg != "--restore") {
        return piccosta::service::cli(&arguments[1..]).map_or_else(|error| { eprintln!("piccosta: {error}"); ExitCode::FAILURE }, |()| ExitCode::SUCCESS);
    }
    // Model setup needs no account login or startup refresh, and must never become a prompt.
    if arguments.first().is_some_and(|arg| arg == "models") {
        return match piccosta::model_add::cli(&arguments[1..]).await {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => { eprintln!("piccosta: {error}"); ExitCode::FAILURE }
        };
    }
    // Local offline reports (`cache`, `telemetry`) and call controls run without waiting on
    // provider startup or model discovery.
    if arguments.first().map(String::as_str) == Some("cache") {
        print!("{}", piccosta::cache::report(&config::agent_dir(), arguments.get(1).map(String::as_str)));
        return ExitCode::SUCCESS;
    }
    if arguments.first().map(String::as_str) == Some("telemetry") {
        print!("{}", piccosta::telemetry::report(&config::agent_dir(), &arguments[1..]));
        return ExitCode::SUCCESS;
    }
    if arguments.first().is_some_and(|arg| matches!(arg.as_str(), "call" | "hangup" | "voice")) {
        let command = if arguments[0] == "voice" { &arguments[1..] } else { &arguments };
        return piccosta::voice::run(command).await.map_or_else(|error| { eprintln!("piccosta: {error}"); ExitCode::FAILURE }, |()| ExitCode::SUCCESS);
    }
    let args = cli::parse(&arguments);
    let agent_dir = config::agent_dir();
    if !(args.help || args.version) {
        // The host registers in inventory itself. Starting it (including a private rehearsal)
        // must not replace the account's offer for `piccosta remote --json`.
        if arguments.first().is_none_or(|argument| argument != "service") {
            let offers = agent_dir.clone();
            tokio::spawn(async move { piccosta::costa::offer(&offers).await });
        }
        // A window runs no model: the session host fetches the lists it runs sessions on, as it
        // starts and on /models refresh. Every other mode runs its own.
        let window = arguments.first().is_none_or(|argument| argument != "service") && args.mode.is_none() && !args.print && std::io::stdin().is_terminal() && std::io::stdout().is_terminal();
        let waits = !window && !model::has_lists(&agent_dir);
        let refresh = (!window).then(|| model::start_refresh(agent_dir.clone()));
        if let Some(refresh) = refresh.filter(|_| waits) {
            for problem in refresh.await.into_iter().filter_map(Result::err) {
                eprintln!("piccosta: {problem}");
            }
        }
    }
    let fail = |error: String| {
        eprintln!("piccosta: {error}");
        ExitCode::FAILURE
    };
    // `piccosta service` runs the session host; `piccosta assistant` has the host run the assistant
    // (an older unit's ExecStart, which then ends, its work done); `piccosta tell <text>` leaves the
    // assistant a message.
    match arguments.first().map(String::as_str) {
        Some("service") => return piccosta::service::run(cli::parse(&arguments[1..])).await.unwrap_or_else(fail),
        Some("assistant") => return tokio::task::spawn_blocking(|| piccosta::service::ask(serde_json::json!({"do": "assistant"}), piccosta::service::OPEN_WAIT)).await
            .map_err(|error| error.to_string()).and_then(|answer| answer).map_or_else(fail, |answer| { println!("{answer}"); ExitCode::SUCCESS }),
        // `piccosta zed [dir]`: Zed, running piccosta as its agent.
        Some("zed") => return piccosta::gui::open("zed", &arguments[1..]).map_or_else(fail, |()| ExitCode::SUCCESS),
        Some("tell") => {
            let message = piccosta::message::UserMessage::new(&arguments[1..].join(" "), Vec::new(), piccosta::message::InputOrigin::cli("tell"));
            let Some(file) = piccosta::manager::session_file(&config::agent_dir()) else { return fail("no assistant yet: start it with `piccosta assistant`".into()) };
            // To its runtime; with nothing running it, the session host opens it to answer.
            return match tokio::task::spawn_blocking(move || piccosta::runtime::send(&file, &message, None, piccosta::service::Caller::Host)).await.map_err(|error| error.to_string()).and_then(|sent| sent) {
                // Sent all the same, so it isn't a failure to send again.
                Ok(piccosta::runtime::Sent::Unconfirmed) => {
                    eprintln!("piccosta: sent, not confirmed: the assistant didn't answer in time");
                    ExitCode::SUCCESS
                }
                Ok(_) => ExitCode::SUCCESS,
                Err(error) => fail(error),
            };
        }
        _ => {}
    }
    // `auth` is a command, never a prompt: anything but `auth status` gets the usage line.
    if arguments.first().map(String::as_str) == Some("auth") {
        if arguments.iter().map(String::as_str).eq(["auth", "status"]) {
            return auth_status().await.unwrap_or_else(fail);
        }
        eprintln!("Usage: piccosta auth status (log in with the account's own tool: codex login, opencode auth login, claude auth login)");
        return ExitCode::from(USAGE_EXIT_CODE);
    }
    for warning in &args.warnings {
        eprintln!("Warning: {warning}");
    }
    if !args.errors.is_empty() {
        for error in &args.errors {
            eprintln!("Error: {error}");
        }
        return ExitCode::FAILURE;
    }
    if args.help {
        print!("{}", cli::HELP);
        return ExitCode::SUCCESS;
    }
    if args.version {
        // The pi release whose protocols piccosta speaks comes first: frontends that drive pi
        // check the first version number they see (T3 Code wants at least 0.80.5).
        println!("pi {} compatible (piccosta {})", piccosta::host::PI_VERSION, env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    // pi's mode choice: json, else print when asked or when stdin or stdout isn't a terminal.
    let print = args.print || !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal();
    match args.mode.as_deref() {
        Some("rpc") => piccosta::rpc::run(args).await.unwrap_or_else(fail),
        Some("acp") => piccosta::acp::run(args).await.unwrap_or_else(fail),
        Some("json") => tokio::task::LocalSet::new().run_until(run_print(args)).await.unwrap_or_else(fail),
        _ if print => tokio::task::LocalSet::new().run_until(run_print(args)).await.unwrap_or_else(fail),
        _ => piccosta::tui::run(args).await.unwrap_or_else(fail),
    }
}
