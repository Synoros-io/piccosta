// The carrier can change; piccosta's JSON requests stay the same on either one.
use super::{child, legacy};
use crate::attach::client::Carrier;
use serde::Deserialize;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{Arc, LazyLock, Mutex},
};
use tokio::sync::Mutex as AsyncMutex;

const OFFER: &str = "piccosta.remote@1";
// Costa's account manifest is one OPEN's worth of JSON. Leave room to print it indented.
const MANIFEST_REPLY: u64 = 64 * 1024;
// The process remembers well over the number of nodes one sidebar can show.
const ROUTES: usize = 256;
const LIST: &[u8] = b"{\"do\":\"list\",\"errors\":1}\n";

#[derive(Default, PartialEq)]
enum Choice {
    #[default]
    Unknown,
    Native,
    Legacy,
}
type Routes = HashMap<(String, String), Arc<AsyncMutex<Choice>>>;
static LEARNED: LazyLock<Mutex<Routes>> = LazyLock::new(Default::default);

#[derive(Clone)]
pub struct SessionHost {
    agent_dir: PathBuf,
    node: String,
}

impl SessionHost {
    // Name the node and personal settings to use. No command runs until it is needed.
    pub fn new(agent_dir: &Path, node: &str) -> Self {
        Self {
            agent_dir: agent_dir.into(),
            node: node.into(),
        }
    }

    // Choose a carrier, using the first read-only list as the probe. Return those bytes for the
    // first listing so it doesn't open two logins; concurrent first asks share the decision.
    async fn choose(
        &self,
        listing: Option<&serde_json::Value>,
    ) -> Result<
        (
            Vec<String>,
            Option<Arc<AsyncMutex<Choice>>>,
            Option<Vec<u8>>,
        ),
        String,
    > {
        // A node's name is put into the carrier's command; one that could read as an option (to
        // ssh, in the default template) or as shell syntax (in a template a shell reads) is
        // refused here rather than carried.
        if !super::valid_node(&self.node) {
            return Err(format!(
                "{} isn't a node name",
                super::escaped(self.node.as_bytes())
            ));
        }
        let (ssh, custom) = legacy::session(&self.agent_dir, &self.node);
        if custom {
            return Ok((ssh, None, None));
        }
        let costa = child::executable(&self.agent_dir);
        let key = (costa.clone(), self.node.clone());
        let route = {
            let mut known = LEARNED
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if known.len() == ROUTES && !known.contains_key(&key) {
                return Ok((ssh, None, None));
            }
            known.entry(key).or_default().clone()
        };
        let mut choice = route.lock().await;
        if *choice == Choice::Legacy {
            return Ok((ssh, None, None));
        }
        let argv = vec![
            costa,
            "node".into(),
            "run".into(),
            self.node.clone(),
            OFFER.into(),
        ];
        let mut first = None;
        if *choice == Choice::Unknown {
            let probe = listing.map_or_else(
                || LIST.to_vec(),
                |request| {
                    let mut request = request.clone();
                    request["errors"] = 1.into();
                    format!("{request}\n").into_bytes()
                },
            );
            match run(&argv, probe, true, legacy::LIST_REPLY, None).await {
                Ok(bytes)
                    if serde_json::from_slice::<serde_json::Value>(&bytes)
                        .is_ok_and(|reply| reply["sessions"].is_array()) =>
                {
                    *choice = Choice::Native;
                    debug(&format!("{}: costa node run {OFFER}", self.node));
                    if listing.is_some() {
                        first = Some(bytes);
                    }
                }
                Ok(bytes) => {
                    protocol_error(bytes)?;
                    return Err("Offered piccosta did not answer the session list".into());
                }
                Err(error) if unavailable(&error) => {
                    self.use_ssh(&mut choice, &error);
                    return Ok((ssh, None, None));
                }
                Err(error) => return Err(error),
            }
        }
        drop(choice);
        Ok((argv, Some(route), first))
    }

    // Run a short JSON request, whose answer may be at most `bound` bytes (a longer one is
    // refused and its carrier ended). A known native route can disappear; only a carrier refusal
    // proves the offered program didn't get the request, so only that case can be retried.
    pub async fn request(&self, request: serde_json::Value, bound: u64) -> Result<Vec<u8>, String> {
        let (argv, route, first) = self
            .choose((request["do"] == "list").then_some(&request))
            .await?;
        if let Some(bytes) = first {
            return Ok(bytes);
        }
        let call_wait = (request["do"] == "call").then_some(crate::voice::CALL_WAIT);
        let legacy_line = || format!("{request}\n").into_bytes();
        let Some(route) = route else {
            return run(&argv, legacy_line(), false, bound, call_wait).await;
        };
        let mut native = request.clone();
        native["errors"] = 1.into();
        match run(&argv, format!("{native}\n").into_bytes(), true, bound, call_wait).await {
            Err(error) if unavailable(&error) => {
                self.refused(route, &error).await;
                run(
                    &legacy::session(&self.agent_dir, &self.node).0,
                    legacy_line(),
                    false,
                    bound,
                    call_wait,
                )
                .await
            }
            result => protocol_error(result?),
        }
    }

    // Choose the carrier for a streaming attachment; its caller may retry an early refusal.
    pub(crate) async fn attach(&self) -> Result<(Carrier, Route), String> {
        let (argv, route, _) = self.choose(None).await?;
        Ok((
            Carrier(argv.into_iter().map(Into::into).collect()),
            Route(route),
        ))
    }

    // Remember an early refusal. Output: true when the attachment can retry over SSH now.
    pub(crate) async fn attach_refused(&self, route: Route, error: &str) -> bool {
        if let Some(route) = route.0.filter(|_| unavailable(error)) {
            self.refused(route, error).await;
            return true;
        }
        false
    }

    async fn refused(&self, route: Arc<AsyncMutex<Choice>>, error: &str) {
        let mut choice = route.lock().await;
        self.use_ssh(&mut choice, error);
    }

    fn use_ssh(&self, choice: &mut Choice, error: &str) {
        if *choice != Choice::Legacy {
            debug(&format!("{}: using legacy SSH: {error}", self.node));
        }
        *choice = Choice::Legacy;
    }
}

pub(crate) struct Route(Option<Arc<AsyncMutex<Choice>>>);
impl Route {
    pub(crate) fn native(&self) -> bool {
        self.0.is_some()
    }
}

// An offered program's errors come through its JSON stream, not its exit status or stderr.
fn protocol_error(bytes: Vec<u8>) -> Result<Vec<u8>, String> {
    if let Ok(answer) = serde_json::from_slice::<serde_json::Value>(&bytes)
        && let Some(error) = answer["error"].as_str()
    {
        return Err(super::escaped(error.as_bytes()));
    }
    Ok(bytes)
}

// Keep the legacy deadline unchanged. A native OPEN itself has a 30-second allowance, and `/call`
// carries its own readiness deadline.
async fn run(argv: &[String], line: Vec<u8>, native: bool, bound: u64, override_wait: Option<std::time::Duration>) -> Result<Vec<u8>, String> {
    let wait = override_wait.unwrap_or(if native {
        child::START_WAIT
    } else {
        legacy::DEADLINE
    });
    tokio::time::timeout(wait, legacy::run(argv, line, bound))
        .await
        .map_err(|_| format!("no answer within {} s", wait.as_secs()))?
}

// Only errors that mean an unsupported command or refused OPEN, never a timeout or a lost
// carrier. Program stderr isn't carried by costa, so it cannot imitate a carrier diagnostic.
fn unavailable(error: &str) -> bool {
    let line = error.lines().next().unwrap_or_default();
    line.contains("unrecognized subcommand 'node'")
        || line.contains("unrecognized subcommand 'run'")
        || line.contains("unsupported: program not in the service manifest")
        || line.contains("unsupported: unknown service")
        || (!line.contains("exit status")
            && line.ends_with("No such file or directory (os error 2)"))
}

// Diagnostics are opt-in stderr, never notices over the TUI or data on the protocol stdout.
fn debug(message: &str) {
    if std::env::var_os("PICCOSTA_REMOTE_DEBUG").is_some() {
        eprintln!("piccosta remote: {message}");
    }
}

// Register this start's launcher in the account's manifest. The caller starts this away from
// the UI; missing/old costa or a failed update never keeps piccosta from starting.
pub async fn offer(agent_dir: &Path) {
    if let Err(error) = register(agent_dir).await {
        debug(&error);
    }
}

// Use the stable launcher, even if a release later replaces the file this process runs from.
// Costa rejects duplicates, so a differing entry is replaced with its remove and add verbs.
async fn register(agent_dir: &Path) -> Result<(), String> {
    #[derive(Deserialize)]
    struct Entry {
        name: String,
        argv: Vec<String>,
    }
    let launcher =
        std::path::absolute(crate::proc::launcher()?).map_err(|error| error.to_string())?;
    // Legacy SSH enters a login shell before piccosta, so its detached runs get the account's
    // profile too. Pass the stable launcher as $0 rather than putting its path into shell code.
    let shell = crate::proc::find_executable(std::ffi::OsStr::new("sh"))
        .ok_or("no sh on PATH for the remote offer")?;
    let shell = std::path::absolute(shell).map_err(|error| error.to_string())?;
    let launcher = launcher.to_str().ok_or("launcher path is not UTF-8")?;
    // A start on an agent dir named by the environment serves that dir, so the offer names it
    // too ($1); without it the requests the offer carries would read the default one. Every
    // start re-offers, a run a message starts included: a private fixture's list came back
    // empty after a send, its offer replaced by one serving the default dir. The account has one
    // offer, so a start on a named dir never takes it from another dir: it offers only when
    // there is none, or the one there already serves that dir (a test run whose settings name
    // the account's own costa took the real offer over).
    let named = std::env::var_os(crate::config::AGENT_DIR_ENV).is_some();
    let script = if named {
        format!(
            "{}=\"$1\" exec \"$0\" remote --json",
            crate::config::AGENT_DIR_ENV
        )
    } else {
        "exec \"$0\" remote --json".to_owned()
    };
    let mut wanted = vec![
        shell.to_str().ok_or("login shell path is not UTF-8")?,
        "-lc",
        &script,
        launcher,
    ];
    if named {
        wanted.push(agent_dir.to_str().ok_or("agent dir path is not UTF-8")?);
    }
    let offer = |args: &[&str]| {
        let mut command = child::command(agent_dir, "node");
        command.arg("offer").args(args);
        tokio::time::timeout(
            child::START_WAIT,
            child::output(command, MANIFEST_REPLY, "node offer", None),
        )
    };
    let late = |_| "costa node offer did not answer in time".to_string();
    let bytes = offer(&["list"]).await.map_err(late)??;
    let listed: Vec<Entry> = serde_json::from_slice(&bytes)
        .map_err(|error| format!("costa node offer list: {error}"))?;
    if let Some(entry) = listed.iter().find(|entry| entry.name == OFFER) {
        let serves_named_dir = entry.argv.get(2) == Some(&script);
        let other_dir = named
            && (!serves_named_dir
                || entry.argv.last().map(String::as_str) != wanted.last().copied());
        if entry.argv == wanted || other_dir {
            return Ok(());
        }
        offer(&["remove", OFFER]).await.map_err(late)??;
    }
    let args = ["add", OFFER, "--"]
        .into_iter()
        .chain(wanted)
        .collect::<Vec<_>>();
    offer(&args).await.map_err(late)??;
    debug(&format!("offered {OFFER} via {launcher}"));
    Ok(())
}
