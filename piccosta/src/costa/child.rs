// Own costa's process; for pipes give it a chance to close its separate SSH group.
use crate::proc::{self, Group};
use std::{ffi::OsStr, io, net::SocketAddr, path::Path, process::Stdio, time::Duration};
use tokio::{
    io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, BufReader},
    process::{Child, Command},
};
use tokio_util::sync::CancellationToken;

// One login per listener, even before a browser makes a request.
pub const PIPE_LIMIT: usize = 4;
// A costa carrier and OPEN have a 30 s step; leave a little room for local startup.
pub(super) const START_WAIT: Duration = Duration::from_secs(35);
// Costa gives its SSH carrier a second to reap after EOF.
const CLOSE_WAIT: Duration = Duration::from_secs(3);
// {"listen":"[IPv6]:PORT"} fits with room for additional fields.
const LISTEN_BYTES: u64 = 512;

// The executable comes only from personal settings, not the project being shown.
pub fn executable(agent_dir: &Path) -> String {
    crate::config::Settings::load(agent_dir, None)
        .get("remote.costa")
        .and_then(|value| value.as_str())
        .filter(|name| !name.is_empty())
        .unwrap_or("costa")
        .into()
}

// The user's chosen executable, with a verb's stdin closed and both replies piped.
pub(super) fn command(agent_dir: &Path, verb: &str) -> Command {
    let mut command = Command::new(executable(agent_dir));
    command
        .arg(verb)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(target_os = "linux")]
    proc::parent_death_signal(command.as_std_mut(), libc::SIGTERM);
    command
}

pub(super) fn older(verb: &str) -> String {
    format!("costa on this machine is older: it does not support {verb}")
}

// Keep costa's diagnostic, except the option-parser answer from a release without this verb.
fn failure(verb: &str, error: &[u8], status: impl std::fmt::Display) -> String {
    let reason = String::from_utf8_lossy(error);
    if reason.lines().next().is_some_and(|line| {
        (line.contains("unexpected argument")
            && (line.contains("'--path-hex'")
                || (verb.starts_with("cp") && line.contains("'--json'"))))
            // A costa without `term read` takes "read" as a node and the terminal's name as one
            // word too many.
            || (verb == "term read" && line.contains("unexpected argument"))
            || (verb == "node pipe"
                && line.contains("unrecognized subcommand")
                && (line.contains("'node'") || line.contains("'pipe'")))
    }) {
        return older(verb);
    }
    if reason.trim().is_empty() {
        format!("costa {verb}: {status}")
    } else {
        format!("costa {verb}: {}", reason.trim())
    }
}

// Keep one page of error output, but never hold up the child if it prints more.
async fn drain(mut stderr: impl AsyncRead + Unpin, error: &mut Vec<u8>) {
    let _ = (&mut stderr).take(proc::MAX_ERROR).read_to_end(error).await;
    let _ = tokio::io::copy(&mut stderr, &mut tokio::io::sink()).await;
}

// Ask costa to shut down and reap its carrier; the caller still owns a killed-on-drop group.
async fn close(child: &mut Child) {
    #[cfg(unix)]
    if let Some(pid) = child.id() {
        proc::signal_group(pid, libc::SIGTERM);
    }
    #[cfg(not(unix))]
    let _ = child.start_kill();
    if tokio::time::timeout(CLOSE_WAIT, child.wait())
        .await
        .is_err()
    {
        let _ = child.kill().await;
    }
}

// Run one bounded request. Cancellation returns only after the child stops writing its stage.
pub(super) async fn output(
    mut command: Command,
    bound: u64,
    verb: &str,
    stop: Option<&CancellationToken>,
) -> Result<Vec<u8>, String> {
    let (mut child, _group) =
        Group::spawn(&mut command).map_err(|error| format!("costa: {error}"))?;
    let mut stdout = child.stdout.take().unwrap().take(bound + 1);
    let mut error = Vec::new();
    let mut printed = Vec::new();
    let stderr = child.stderr.take().unwrap();
    let result = tokio::select! {
        () = async { if let Some(stop) = stop { stop.cancelled().await; } else { std::future::pending().await } } => None,
        result = async {
            let (status, ()) = tokio::try_join!(async {
                stdout.read_to_end(&mut printed).await?;
                if printed.len() as u64 > bound { return Err(io::Error::other(format!("reply exceeds {bound} bytes"))); }
                child.wait().await
            }, async { drain(stderr, &mut error).await; Ok(()) })?;
            Ok::<_, io::Error>(status)
        } => Some(result),
    };
    match result {
        None => {
            close(&mut child).await;
            Err("Fetch cancelled; reopen the same file to resume".into())
        }
        Some(Ok(status)) if status.success() => Ok(printed),
        Some(Ok(status)) => Err(failure(verb, &error, status)),
        Some(Err(error)) => {
            close(&mut child).await;
            Err(format!("costa {verb}: {error}"))
        }
    }
}

// Use an argv opener from personal settings, never a project or shell command. A browser can
// stay open after handing off; only immediate launch failures are reported back to the pane.
pub async fn open(agent_dir: &Path, target: &OsStr) -> Result<(), String> {
    let settings = crate::config::Settings::load(agent_dir, None);
    let (program, args) = settings
        .get("remote.opener")
        .and_then(|value| serde_json::from_value::<Vec<String>>(value.clone()).ok())
        .filter(|words| !words.is_empty())
        .map_or_else(
            || ("xdg-open".into(), Vec::new()),
            |mut words| (words.remove(0), words),
        );
    let mut child = Command::new(&program)
        .args(args)
        .arg(target)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|error| format!("{program}: {error}"))?;
    match tokio::time::timeout(Duration::from_secs(1), child.wait()).await {
        Err(_) => Ok(()),
        Ok(Ok(status)) if status.success() => Ok(()),
        Ok(result) => Err(format!(
            "{program}: {}",
            result.map_or_else(|error| error.to_string(), |status| status.to_string())
        )),
    }
}

// Keep a localhost listener alive until `stop` or carrier loss. `target` is what costa pipes to on
// the node: a TCP port on its loopback, or an absolute Unix socket path there. Publish only a
// parsed loopback address with a real port; the caller opens it and owns how the live pipe is
// shown.
pub async fn browse(
    agent_dir: &Path,
    node: &str,
    target: &str,
    stop: &CancellationToken,
    ready: impl FnOnce(SocketAddr),
) -> Result<(), String> {
    let port = target.parse::<u16>().is_ok_and(|port| port != 0);
    if !super::valid_node(node) || !(port || target.starts_with('/')) {
        return Err("name a node, and a TCP port from 1 to 65535 or a socket's absolute path".into());
    }
    let mut command = command(agent_dir, "node");
    command.args(["pipe", node, target]);
    let (mut child, _group) =
        Group::spawn(&mut command).map_err(|error| format!("costa: {error}"))?;
    let mut stdout = BufReader::new(child.stdout.take().unwrap()).take(LISTEN_BYTES + 1);
    let stderr = child.stderr.take().unwrap();
    let mut error = Vec::new();
    let result = tokio::select! {
        () = stop.cancelled() => None,
        result = async {
            let listen = async {
                let mut line = String::new();
                if stdout.read_line(&mut line).await.map_err(|error| error.to_string())? != 0 {
                    let address = serde_json::from_str::<serde_json::Value>(&line).ok().and_then(|value| value["listen"].as_str()?.parse::<SocketAddr>().ok())
                        .filter(|address| line.ends_with('\n') && line.len() as u64 <= LISTEN_BYTES && address.ip().is_loopback() && address.port() != 0)
                        .ok_or("costa node pipe did not announce a loopback listener")?;
                    ready(address);
                }
                Ok::<_, String>(())
            };
            let wait = async {
                tokio::time::timeout(START_WAIT, listen).await.map_err(|_| "costa node pipe did not answer in time")??;
                child.wait().await.map_err(|error| error.to_string())
            };
            let (status, ()) = tokio::try_join!(wait, async { drain(stderr, &mut error).await; Ok(()) })?;
            Ok::<_, String>(status)
        } => Some(result),
    };
    match result {
        None => {
            close(&mut child).await;
            Ok(())
        }
        Some(Ok(status)) => Err(failure("node pipe", &error, status)),
        Some(Err(error)) => {
            close(&mut child).await;
            Err(error)
        }
    }
}
