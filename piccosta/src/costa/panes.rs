// A pane supplies its place; neither frontend needs to know any costa argv or cache layout.
use super::{Cache, Document, Fetched, Location, browse, escaped, open, valid_node};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
};
use tokio::{runtime::Handle, task::JoinHandle};
use tokio_util::sync::CancellationToken;
use url::Url;

#[derive(Clone)]
pub enum Place {
    Here(PathBuf),
    Node(Location),
}

impl Place {
    pub fn display(&self) -> String {
        match self {
            Self::Here(path) => path.display().to_string(),
            Self::Node(path) => path.display(),
        }
    }
    pub fn parent(&self) -> Option<Self> {
        match self {
            Self::Here(path) => path.parent().map(|path| Self::Here(path.into())),
            Self::Node(path) => path.parent().map(Self::Node),
        }
    }
}

pub struct Row {
    pub name: String,
    pub kind: String,
    pub size: u64,
    pub place: Result<Place, String>,
}
pub struct Folder {
    pub place: Place,
    pub rows: Vec<Row>,
    pub truncated: bool,
}

pub async fn folder(agent_dir: &Path, place: Place) -> Result<Folder, String> {
    // Bound local listings too; sorting and filesystem operations don't belong in paint.
    const LOCAL_ROWS: usize = 10_000;
    let mut folder = match place {
        Place::Here(path) => tokio::task::spawn_blocking(move || {
            let listing =
                std::fs::read_dir(&path).map_err(|err| format!("{}: {err}", path.display()))?;
            let mut rows = Vec::new();
            for entry in listing.flatten().take(LOCAL_ROWS + 1) {
                let (kind, size) = match entry.metadata() {
                    Ok(meta) if meta.is_symlink() => ("link", 0),
                    Ok(meta) if meta.is_dir() => ("dir", 0),
                    Ok(meta) if meta.is_file() => ("file", meta.len()),
                    _ => ("other", 0),
                };
                rows.push(Row {
                    name: escaped(entry.file_name().as_encoded_bytes()),
                    size,
                    kind: kind.into(),
                    place: Ok(Place::Here(entry.path())),
                });
            }
            let truncated = rows.len() > LOCAL_ROWS;
            rows.truncate(LOCAL_ROWS);
            Ok::<_, String>(Folder {
                rows,
                truncated,
                place: Place::Here(path),
            })
        })
        .await
        .map_err(|error| error.to_string())??,
        Place::Node(location) => {
            let listing = super::list(agent_dir, location).await?;
            let rows = listing
                .entries
                .into_iter()
                .map(|entry| Row {
                    name: escaped(&entry.name),
                    kind: entry.kind,
                    size: entry.size,
                    place: listing.location.child(&entry.name).map(Place::Node),
                })
                .collect();
            Folder {
                place: Place::Node(listing.location),
                rows,
                truncated: listing.truncated,
            }
        }
    };
    folder.rows.sort_by(|left, right| {
        (left.kind != "dir", &left.name).cmp(&(right.kind != "dir", &right.name))
    });
    Ok(folder)
}

// Local previews read just the bounded prefix; remote previews already have verified bytes.
pub fn preview_here(path: &Path) -> Document {
    use std::io::Read;
    const PREFIX: u64 = 64 * 1024;
    let read = || -> Result<Document, String> {
        let meta = path.metadata().map_err(|error| error.to_string())?;
        if !meta.is_file() {
            return Err("Not a regular file".into());
        }
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .and_then(|file| file.take(PREFIX).read_to_end(&mut bytes))
            .map_err(|error| error.to_string())?;
        let text = match std::str::from_utf8(&bytes) {
            Ok(text) => Some(text),
            Err(error) if error.error_len().is_none() && meta.len() > PREFIX => {
                std::str::from_utf8(&bytes[..error.valid_up_to()]).ok()
            }
            Err(_) => None,
        }
        .filter(|text| !text.contains('\0'));
        let size = meta.len();
        let note = match text {
            None => format!("binary, {size} bytes: not shown"),
            Some(_) if size > PREFIX => format!(
                "text, cut off: the first {} KiB of {size} bytes",
                PREFIX >> 10
            ),
            Some(_) => format!("text, {size} bytes"),
        };
        Ok(Document {
            markdown: super::document_chars(text.unwrap_or_default()),
            images: Default::default(),
            note,
        })
    };
    read().unwrap_or_else(|error| Document::status(format!("{}: {error}", path.display())))
}

pub fn copy_here(path: &Path, folder: &Path) -> Result<PathBuf, String> {
    copy_named(
        path,
        folder.join(path.file_name().ok_or("File has no name")?),
    )
}

pub(super) fn copy_named(path: &Path, target: PathBuf) -> Result<PathBuf, String> {
    let mut input =
        std::fs::File::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    if !input.metadata().is_ok_and(|meta| meta.is_file()) {
        return Err("Not a regular file".into());
    }
    let mut output = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&target)
        .map_err(|error| format!("{}: {error}", target.display()))?;
    if let Err(error) = std::io::copy(&mut input, &mut output) {
        drop(output);
        let _ = std::fs::remove_file(&target);
        return Err(format!("{}: {error}", target.display()));
    }
    Ok(target)
}

pub fn explicit(text: &str) -> Option<(&str, &str)> {
    text.split_once(':')
        .filter(|(node, _)| valid_node(node) && node.len() > 1)
}

pub fn place(node: Option<&str>, cwd: &Path, text: &str, hex: bool) -> Result<Place, String> {
    let (node, cwd, text) = explicit(text).map_or((node, cwd, text), |(named, path)| {
        if named == "here" {
            (None, Path::new(""), path)
        } else {
            (
                Some(named),
                if Some(named) == node {
                    cwd
                } else {
                    Path::new("")
                },
                path,
            )
        }
    });
    if let Some(node) = node {
        if hex || text.starts_with(['/', '~']) || cwd.as_os_str().is_empty() {
            return Location::parse(&format!("{node}:{text}"), hex).map(Place::Node);
        }
        let text = if text.is_empty() { "." } else { text };
        let path = cwd.join(text);
        return Location::at(node, path.as_os_str().as_encoded_bytes().to_vec()).map(Place::Node);
    }
    if hex {
        return Err("--path-hex needs a node".into());
    }
    let base = if cwd.as_os_str().is_empty() {
        crate::config::home()
    } else {
        cwd.into()
    };
    let path = match text {
        "~" => crate::config::home(),
        _ if text.starts_with("~/") => crate::config::home().join(&text[2..]),
        _ => base.join(text),
    };
    std::path::absolute(path)
        .map(Place::Here)
        .map_err(|error| error.to_string())
}

pub enum Open {
    Path(Place, Option<u64>),
    Copy(Location, u64, PathBuf),
    Link(Url),
    Pipe(String, Url, u16),
}

impl Open {
    pub fn port(node: Option<&str>, port: u16) -> Result<Self, String> {
        if port == 0 {
            return Err("Use a TCP port from 1 to 65535.".into());
        }
        Self::link(node, &format!("http://localhost:{port}/"))
    }

    fn link(node: Option<&str>, text: &str) -> Result<Self, String> {
        let url = Url::parse(text).map_err(|err| err.to_string())?;
        if !matches!(url.scheme(), "http" | "https")
            || !url.username().is_empty()
            || url.password().is_some()
        {
            return Err("Open accepts HTTP(S) URLs without credentials.".into());
        }
        let loopback = match url.host() {
            Some(url::Host::Domain(host)) => host.eq_ignore_ascii_case("localhost"),
            Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
            Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
            None => false,
        };
        if let Some(node) = node.filter(|_| loopback) {
            let port = url
                .port_or_known_default()
                .filter(|port| *port != 0)
                .ok_or("No valid TCP port")?;
            Ok(Self::Pipe(node.into(), url, port))
        } else {
            Ok(Self::Link(url))
        }
    }

    pub fn parse(node: Option<&str>, cwd: &Path, text: &str, hex: bool) -> Result<Self, String> {
        let (owner, target) = if text.contains("://")
            && matches!(
                text.split_once("://").map(|(scheme, _)| scheme),
                Some("http" | "https")
            ) {
            (node, text)
        } else {
            explicit(text).map_or((node, text), |(named, target)| {
                ((named != "here").then_some(named), target)
            })
        };
        if !hex {
            if target.contains("://") {
                return Self::link(owner, target);
            }
            if !target.is_empty() && target.bytes().all(|byte| byte.is_ascii_digit()) {
                return Self::port(
                    owner,
                    target
                        .parse()
                        .map_err(|_| "Use a TCP port from 1 to 65535.")?,
                );
            }
        }
        if target.is_empty() {
            return Err("Open needs a path, URL or port.".into());
        }
        place(node, cwd, text, hex).map(|place| Self::Path(place, None))
    }
}

struct Job {
    stop: CancellationToken,
    task: JoinHandle<()>,
}
impl Drop for Job {
    fn drop(&mut self) {
        self.stop.cancel();
    }
}

pub struct Pipe {
    pub target: String,
    pub url: Option<Url>,
    job: Job,
}
impl Pipe {
    pub fn state(&self) -> &str {
        if self.job.stop.is_cancelled() {
            "closing…"
        } else {
            self.url.as_ref().map_or("starting…", Url::as_str)
        }
    }
}

pub enum Reply {
    Progress(u64, Option<u64>),
    Fetched(Location, Result<Fetched, String>),
    Copied(Result<PathBuf, String>),
    Ready(u64, Url),
    Ended(u64, Result<(), String>),
    Opened(Result<String, String>),
}

pub enum Output {
    Status(String),
    Preview(Location, Document),
    Ignore,
}

pub struct Services {
    agent_dir: PathBuf,
    runtime: Handle,
    publish: Arc<dyn Fn(Reply) + Send + Sync>,
    fetch: Option<Job>,
    pub pipes: BTreeMap<u64, Pipe>,
    next: u64,
}

impl Services {
    pub fn new(
        agent_dir: PathBuf,
        runtime: Handle,
        publish: impl Fn(Reply) + Send + Sync + 'static,
    ) -> Self {
        Self {
            agent_dir,
            runtime,
            publish: Arc::new(publish),
            fetch: None,
            pipes: BTreeMap::new(),
            next: 0,
        }
    }
    pub fn fetching(&self) -> bool {
        self.fetch.is_some()
    }
    pub fn cancel(&self) -> String {
        if let Some(job) = &self.fetch {
            job.stop.cancel();
            "Cancelling node fetch…".into()
        } else {
            "No node fetch to cancel.".into()
        }
    }
    pub fn close_pipe(&self, id: u64) -> Option<String> {
        let pipe = self.pipes.get(&id)?;
        pipe.job.stop.cancel();
        Some(format!("Closing browser pipe to {}…", pipe.target))
    }
    pub fn start(&mut self, target: Open) -> String {
        let (directory, publish) = (self.agent_dir.clone(), self.publish.clone());
        let stop = CancellationToken::new();
        let token = stop.clone();
        match target {
            Open::Path(Place::Here(path), _) => {
                self.local(path, "Opened locally".into());
                "Opening locally…".into()
            }
            Open::Link(url) => {
                self.local(url.as_str().into(), "Opened in browser".into());
                "Opening browser…".into()
            }
            Open::Path(Place::Node(location), size) => {
                if self.fetching() {
                    return "A file transfer is already active.".into();
                }
                let target = location.display();
                let task = self.runtime.spawn(async move {
                    let result = Cache::new(&directory)
                        .fetch(&directory, location.clone(), size, &token, |bytes| {
                            publish(Reply::Progress(bytes, size))
                        })
                        .await;
                    publish(Reply::Fetched(location, result));
                });
                self.fetch = Some(Job { stop, task });
                format!("Fetching {target}…")
            }
            Open::Copy(location, size, folder) => {
                if self.fetching() {
                    return "A file transfer is already active.".into();
                }
                let target = location.display();
                let task = self.runtime.spawn(async move {
                    let result = Cache::new(&directory)
                        .export(&directory, location, size, folder, &token, |bytes| {
                            publish(Reply::Progress(bytes, Some(size)))
                        })
                        .await;
                    publish(Reply::Copied(result));
                });
                self.fetch = Some(Job { stop, task });
                format!("Copying {target}…")
            }
            Open::Pipe(node, mut url, port) => {
                if self.pipes.len() >= super::PIPE_LIMIT {
                    return format!("At most {} node browser pipes.", super::PIPE_LIMIT);
                }
                self.next += 1;
                let id = self.next;
                let target = format!("{node}:{port}");
                let task = self.runtime.spawn(async move {
                    let result = browse(&directory, &node, &port.to_string(), &token, |address| {
                        // Keep path, query and scheme, replacing only the dial address.
                        if url.set_ip_host(address.ip()).is_ok()
                            && url.set_port(Some(address.port())).is_ok()
                        {
                            publish(Reply::Ready(id, url));
                        }
                    })
                    .await;
                    publish(Reply::Ended(id, result));
                });
                let status = format!("Starting pipe {id} to {target}…");
                self.pipes.insert(
                    id,
                    Pipe {
                        target,
                        url: None,
                        job: Job { stop, task },
                    },
                );
                status
            }
        }
    }

    fn local(&self, target: PathBuf, message: String) {
        let (directory, publish) = (self.agent_dir.clone(), self.publish.clone());
        self.runtime.spawn(async move {
            publish(Reply::Opened(
                open(&directory, target.as_os_str()).await.map(|()| message),
            ));
        });
    }

    pub fn reply(&mut self, reply: Reply) -> Output {
        Output::Status(match reply {
            Reply::Progress(bytes, size) => format!(
                "Fetching {bytes}{} bytes…",
                size.map(|size| format!("/{size}")).unwrap_or_default()
            ),
            Reply::Fetched(location, result) => {
                if self.fetch.take().is_some_and(|job| job.stop.is_cancelled()) {
                    return Output::Status(
                        "Fetch cancelled; reopen the same file to resume".into(),
                    );
                }
                match result {
                    Err(error) => format!("Fetch failed: {error}"),
                    Ok(file) => {
                        if let Some(document) = file.document {
                            return Output::Preview(location, document);
                        }
                        let received = if file.offset == 0 {
                            format!("Fetched {} bytes", file.size)
                        } else {
                            format!(
                                "Resumed at {} bytes; verified {} bytes",
                                file.offset, file.size
                            )
                        };
                        let note = if file.size > super::PREVIEW_BYTES {
                            format!(
                                " · over the {} KiB scratch limit",
                                super::PREVIEW_BYTES >> 10
                            )
                        } else {
                            String::new()
                        };
                        self.local(file.path, format!("{received}{note} · opened locally"));
                        format!("{received}{note} · opening locally…")
                    }
                }
            }
            Reply::Copied(result) => {
                let cancelled = self.fetch.take().is_some_and(|job| job.stop.is_cancelled());
                match result {
                    Ok(path) => format!("Copied to {}", path.display()),
                    Err(_) if cancelled => "Fetch cancelled; reopen the same file to resume".into(),
                    Err(error) => format!("Copy failed: {error}"),
                }
            }
            Reply::Ready(id, url) => {
                let Some(pipe) = self
                    .pipes
                    .get_mut(&id)
                    .filter(|pipe| !pipe.job.stop.is_cancelled())
                else {
                    return Output::Ignore;
                };
                pipe.url = Some(url.clone());
                self.local(url.as_str().into(), format!("Pipe {id} · {url}"));
                format!("Pipe {id} · {url}")
            }
            Reply::Ended(id, result) => {
                self.pipes.remove(&id);
                result.map_or_else(
                    |error| format!("Browser pipe {id}: {error}"),
                    |()| format!("Browser pipe {id} closed."),
                )
            }
            Reply::Opened(result) => {
                result.unwrap_or_else(|error| format!("Local opener failed: {error}"))
            }
        })
    }

    // Cancel together, then reap. Dropping jobs also requests cancellation if a frontend unwinds.
    pub async fn close(&mut self) {
        let jobs: Vec<_> = std::mem::take(&mut self.pipes)
            .into_values()
            .map(|pipe| pipe.job)
            .chain(self.fetch.take())
            .collect();
        for job in &jobs {
            job.stop.cancel();
        }
        for mut job in jobs {
            let _ = (&mut job.task).await;
        }
    }
}
