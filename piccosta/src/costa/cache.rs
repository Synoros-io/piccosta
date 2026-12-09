// The verified destination is the only file a frontend sees. An interrupted stage stays beside
// it for costa to resume; completed files and partial transfers share one eviction budget.
use super::{Location, child, document_chars};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    fs, io,
    path::{Path, PathBuf},
    time::{Duration, SystemTime},
};
use tokio_util::sync::CancellationToken;

// A scratch document is laid out before painting; more than a few hundred KiB belongs in an app.
pub const PREVIEW_BYTES: u64 = 256 * 1024;
// Bound both the on-disk copy and the space reserved for a new one, even if the source grows.
pub const FETCH_BYTES: u64 = 64 * 1024 * 1024;
const CACHE_BYTES: u64 = 128 * 1024 * 1024;
// Tiny files also need a count bound. One slot per source; no queue behind another copy.
const CACHE_ENTRIES: usize = 128;
// A stage's proof, and an atomic replacement of that proof, fit in a page.
const STAGE_OVERHEAD: u64 = 4096;
// An absolute ceiling is a backstop for costa's own per-progress deadlines.
const FETCH_WAIT: Duration = Duration::from_secs(600);
const PROGRESS_EVERY: Duration = Duration::from_millis(200);

#[derive(Deserialize)]
struct Receipt {
    offset: u64,
    size: u64,
}

pub struct Document {
    pub markdown: String,
    // Only these verified image bytes, keyed by the exact Markdown destination, can render.
    pub images: std::collections::HashMap<String, std::sync::Arc<[u8]>>,
    pub note: String,
}

pub struct Fetched {
    pub path: PathBuf,
    pub size: u64,
    pub offset: u64,
    pub document: Option<Document>,
}

pub struct Cache(PathBuf);
impl Cache {
    // Use piccosta's data directory (including a user's override), not a temporary directory.
    pub fn new(agent_dir: &Path) -> Self {
        Self(agent_dir.join("node-cache"))
    }

    // Reserve space before handing costa a stable destination. Keep the lock until the child
    // stops writing, including after cancellation, so no other frontend evicts a live stage.
    pub async fn fetch(
        &self,
        agent_dir: &Path,
        location: Location,
        size: Option<u64>,
        stop: &CancellationToken,
        progress: impl Fn(u64),
    ) -> Result<Fetched, String> {
        let (lock, path, receipt) = self
            .copy(agent_dir, location, size, FETCH_BYTES, stop, progress)
            .await?;
        tokio::task::spawn_blocking(move || {
            let _lock = lock;
            finish(path, receipt)
        })
        .await
        .map_err(|error| error.to_string())?
    }

    // Copy out of the cache while it is still locked, using the original name rather than
    // the synthetic cache name. A cancelled transfer never creates a destination.
    pub(super) async fn export(
        &self,
        agent_dir: &Path,
        location: Location,
        size: u64,
        folder: PathBuf,
        stop: &CancellationToken,
        progress: impl Fn(u64),
    ) -> Result<PathBuf, String> {
        let name = location
            .path()
            .file_name()
            .ok_or("File has no local name")?
            .to_owned();
        let (lock, path, receipt) = self
            .copy(agent_dir, location, Some(size), FETCH_BYTES, stop, progress)
            .await?;
        let stop = stop.clone();
        tokio::task::spawn_blocking(move || {
            let _lock = lock;
            if stop.is_cancelled() {
                return Err("Fetch cancelled; reopen the same file to resume".into());
            }
            if path.metadata().map_err(|error| error.to_string())?.len() != receipt.size {
                return Err("costa cp's receipt did not match the local file".into());
            }
            super::panes::copy_named(&path, folder.join(name))
        })
        .await
        .map_err(|error| error.to_string())?
    }

    // Return a verified destination and its lock. Different reservations get different stages.
    async fn copy(
        &self,
        agent_dir: &Path,
        location: Location,
        size: Option<u64>,
        bound: u64,
        stop: &CancellationToken,
        progress: impl Fn(u64),
    ) -> Result<(fs::File, PathBuf, Receipt), String> {
        if size.is_some_and(|size| size > bound) {
            return Err(too_large(bound));
        }
        let (cache, source) = (self.0.clone(), location.clone());
        let (lock, path) = tokio::task::spawn_blocking(move || reserve(&cache, &source, bound))
            .await
            .map_err(|error| error.to_string())?
            .map_err(|error| format!("Node cache: {error}"))?;
        if stop.is_cancelled() {
            return Err("Fetch cancelled".into());
        }
        let mut command = child::command(agent_dir, "cp");
        command
            .arg(location.argument())
            .arg(&path)
            .args(["--json", "--path-hex"]);
        limit_file(&mut command, bound)?;
        let mut tick = tokio::time::interval(PROGRESS_EVERY);
        let clock = tokio::time::sleep(FETCH_WAIT);
        let transfer_stop = stop.child_token();
        let copy = child::output(
            command,
            STAGE_OVERHEAD,
            "cp --path-hex",
            Some(&transfer_stop),
        );
        tokio::pin!(copy, clock);
        let (mut last, mut expired) = (None, false);
        let printed = loop {
            tokio::select! {
                printed = &mut copy => break printed,
                _ = &mut clock, if !expired => { expired = true; transfer_stop.cancel(); }
                _ = tick.tick(), if !expired => {
                    let bytes = measured_stage(path.parent().unwrap());
                    if last != Some(bytes) { last = Some(bytes); progress(bytes); }
                }
            }
        };
        if expired {
            return Err(format!(
                "costa cp did not finish within {} seconds; reopen the same file to resume",
                FETCH_WAIT.as_secs()
            ));
        }
        let printed = printed.map_err(|error| {
            if last == Some(bound) || measured_stage(path.parent().unwrap()) == bound {
                format!("{}: {error}", too_large(bound))
            } else {
                error
            }
        })?;
        let receipt: Receipt = serde_json::from_slice(&printed)
            .map_err(|error| format!("costa cp did not return a verified file receipt: {error}"))?;
        if receipt.size > bound || receipt.offset > receipt.size {
            return Err("costa cp's receipt did not match the request".into());
        }
        Ok((lock, path, receipt))
    }
}

// State the transfer's own limit, including the smaller scratch reservations.
fn too_large(bound: u64) -> String {
    format!("This file exceeds the {} MiB node fetch limit", bound >> 20)
}

// The listing's size is only a hint. The OS stops a changed or directly named file from
// writing past the reservation; costa can't commit that stage as a complete download.
fn limit_file(command: &mut tokio::process::Command, bound: u64) -> Result<(), String> {
    #[cfg(unix)]
    {
        // SAFETY: use only a raw system call in the forked child.
        unsafe {
            command.pre_exec(move || {
                let mut limit = libc::rlimit {
                    rlim_cur: 0,
                    rlim_max: 0,
                };
                if libc::getrlimit(libc::RLIMIT_FSIZE, &mut limit) != 0 {
                    return Err(io::Error::last_os_error());
                }
                limit.rlim_cur = limit.rlim_cur.min(bound as _);
                if libc::setrlimit(libc::RLIMIT_FSIZE, &limit) != 0 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = (command, bound);
        Err("Bounded node fetches require a Unix file-size limit".into())
    }
}

// Cache identity is independent of the displayed spelling. Keep a safe suffix so the desktop
// can recognize the format without using an arbitrary remote name as a local path component.
fn destination(cache: &Path, source: &Location, bound: u64) -> PathBuf {
    let mut hash = Sha256::new();
    for name in ["COSTA_HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME"] {
        hash.update(
            std::env::var_os(name)
                .unwrap_or_default()
                .as_encoded_bytes(),
        );
        hash.update([0]);
    }
    hash.update(source.argument().as_bytes());
    if bound != FETCH_BYTES {
        hash.update(bound.to_le_bytes());
    }
    let name = source.name();
    let suffix = name
        .iter()
        .rposition(|byte| *byte == b'.')
        .and_then(|dot| std::str::from_utf8(&name[dot + 1..]).ok())
        .filter(|ext| {
            !ext.is_empty()
                && ext.len() <= 16
                && ext.bytes().all(|byte| byte.is_ascii_alphanumeric())
        })
        .map(|ext| format!(".{ext}"))
        .unwrap_or_default();
    cache
        .join(super::hex(&hash.finalize()))
        .join(format!("download{suffix}"))
}

// Follow no symlinks and look only one level into a stage. Use the largest stage file for
// progress (the copy data), and all regular bytes when accounting for cache entries.
fn files(dir: &Path) -> impl Iterator<Item = fs::DirEntry> + use<> {
    fs::read_dir(dir).into_iter().flatten().flatten()
}
fn measured_stage(folder: &Path) -> u64 {
    files(folder)
        .filter(|entry| entry.file_type().is_ok_and(|ty| ty.is_dir()))
        .flat_map(|entry| files(&entry.path()))
        .filter(|entry| {
            entry.file_type().is_ok_and(|ty| ty.is_file()) && entry.file_name() == "data"
        })
        .filter_map(|entry| entry.metadata().ok().map(|meta| meta.len()))
        .max()
        .unwrap_or(0)
}

// Never place fetched bytes behind a group-readable or symlinked cache directory.
fn private(path: &Path) -> io::Result<()> {
    crate::platform::private_dir(path)?;
    let meta = fs::symlink_metadata(path)?;
    if !meta.is_dir() {
        return Err(io::Error::other("cache path is not a directory"));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        // SAFETY: geteuid takes no pointers and has no preconditions.
        if meta.uid() != unsafe { libc::geteuid() } || meta.mode() & 0o077 != 0 {
            return Err(io::Error::other(
                "cache directory must be private and owned by this account",
            ));
        }
    }
    Ok(())
}

// Evict oldest uses first. Reserve a whole file before starting, but don't count the prefix
// we're about to resume twice. We never keep two copies of the same source in a cache slot.
fn reserve(cache: &Path, source: &Location, bound: u64) -> io::Result<(fs::File, PathBuf)> {
    private(cache)?;
    let lock = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(cache.join("lock"))?;
    crate::platform::try_session_lock(&lock).map_err(|error| match error {
        fs::TryLockError::WouldBlock => {
            io::Error::other("one node fetch at a time; cancel it or wait")
        }
        fs::TryLockError::Error(error) => error,
    })?;
    let path = std::path::absolute(destination(cache, source, bound))?;
    let folder = path.parent().unwrap();
    let file_bytes = |entry: fs::DirEntry| {
        entry
            .file_type()
            .ok()
            .filter(|ty| ty.is_file())
            .and_then(|_| entry.metadata().ok())
            .map_or(0, |meta| meta.len())
    };
    let mut entries = Vec::new();
    let mut used = bound + STAGE_OVERHEAD;
    for entry in fs::read_dir(cache)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.as_encoded_bytes();
        if name.len() != 64
            || !name.iter().all(u8::is_ascii_hexdigit)
            || !entry.file_type()?.is_dir()
        {
            continue;
        }
        let location = std::path::absolute(entry.path())?;
        if location == folder {
            continue;
        }
        let bytes: u64 = files(&location)
            .map(|file| {
                if file.file_type().is_ok_and(|ty| ty.is_dir()) {
                    files(&file.path()).map(file_bytes).sum()
                } else {
                    file_bytes(file)
                }
            })
            .sum();
        used = used.saturating_add(bytes);
        entries.push((
            entry
                .metadata()?
                .modified()
                .unwrap_or(SystemTime::UNIX_EPOCH),
            bytes,
            location,
        ));
    }
    entries.sort_unstable_by_key(|entry| std::cmp::Reverse(entry.0));
    while used > CACHE_BYTES || entries.len() >= CACHE_ENTRIES {
        let Some((_, bytes, entry)) = entries.pop() else {
            break;
        };
        fs::remove_dir_all(entry)?;
        used -= bytes;
    }
    private(folder)?;
    let directory = fs::File::open(folder)?;
    directory.set_modified(SystemTime::now())?;
    match fs::remove_file(&path) {
        Ok(()) => (),
        Err(error) if error.kind() == io::ErrorKind::NotFound => (),
        Err(error) => return Err(error),
    }
    Ok((lock, path))
}

// Only read a preview after the verified file was installed. Large files, binary formats and
// HTML go to the opener. Remote Markdown is not allowed to load anything off the laptop.
fn finish(path: PathBuf, receipt: Receipt) -> Result<Fetched, String> {
    let size = fs::metadata(&path)
        .map_err(|error| error.to_string())?
        .len();
    if size != receipt.size || size > FETCH_BYTES || receipt.offset > size {
        return Err("costa cp's receipt did not match the local file".into());
    }
    let extension = path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let mut document = None;
    if size <= PREVIEW_BYTES
        && !matches!(extension.as_str(), "html" | "htm" | "xhtml" | "pdf" | "svg")
    {
        let bytes = fs::read(&path).map_err(|error| error.to_string())?;
        match crate::tools::image::sniff_mime_type(&bytes) {
            Some("image/png" | "image/jpeg") => {
                let mut pixels = crate::tools::image::MAX_PLUGIN_RESPONSE_PIXELS;
                if crate::tools::image::decode_guarded(&bytes, &mut pixels).is_ok()
                    && let Ok(url) = url::Url::from_file_path(&path)
                {
                    let url = url.to_string();
                    document = Some(Document {
                        markdown: format!("![Fetched image](<{url}>)"),
                        images: [(url, bytes.into())].into(),
                        note: String::new(),
                    });
                }
            }
            Some(_) => (),
            None if !bytes.starts_with(b"%PDF-") => {
                if let Ok(text) = std::str::from_utf8(&bytes)
                    && !text.contains('\0')
                {
                    let text = document_chars(text);
                    let markdown = if matches!(extension.as_str(), "md" | "markdown") {
                        text
                    } else {
                        // A fence longer than any run of backticks inside keeps source literal.
                        let fence = "`".repeat(
                            3.max(
                                text.split(|character| character != '`')
                                    .map(str::len)
                                    .max()
                                    .unwrap_or(0)
                                    + 1,
                            ),
                        );
                        format!("{fence}\n{text}\n{fence}")
                    };
                    document = Some(Document {
                        markdown,
                        images: Default::default(),
                        note: String::new(),
                    });
                }
            }
            None => (),
        }
    }
    Ok(Fetched {
        path,
        size,
        offset: receipt.offset,
        document,
    })
}
