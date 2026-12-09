// Attach announces a version of a board; a host request supplies its text and pictures.
use super::{Document, document_chars};
use pulldown_cmark::{Event, Parser, Tag};
use serde::{Deserialize, Serialize};
use std::{
    io::ErrorKind,
    path::{Path, PathBuf},
    sync::Arc,
};
use tokio::sync::watch;

pub(crate) const VERSION: u64 = 1;
// Match a local board's text limit, and the renderer's eight-image budget. A 1 MiB compressed
// image is enough for a scratch figure; eight of those shouldn't crowd the 128 MiB node cache.
const TEXT_BYTES: u64 = crate::scratchpad::MAX_BYTES as u64;
pub(crate) const IMAGE_COUNT: usize = 8;
const IMAGE_BYTES: u64 = 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Notice {
    File {
        path: String,
        bytes: u64,
        revision: String,
    },
    Empty(String),
}

// Stat the scratchpad, not its contents. The session has already been validated by remote.rs.
// Output names a version (including a replacement inode) or says why there isn't one to fetch.
pub(crate) fn notice(path: &Path) -> Notice {
    let read = || -> Result<Notice, String> {
        let metadata = match std::fs::metadata(path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == ErrorKind::NotFound => {
                return Ok(Notice::Empty("No scratchpad on this node yet".into()));
            }
            Err(error) => return Err(error.to_string()),
        };
        if !metadata.is_file() {
            return Err("Scratchpad is not a regular file".into());
        }
        if metadata.len() > TEXT_BYTES {
            return Err(format!("Scratchpad exceeds {} MiB", TEXT_BYTES >> 20));
        }
        let modified = metadata.modified().map_err(|error| error.to_string())?;
        let mut revision = format!("{modified:?}");
        #[cfg(unix)]
        {
            use std::{fmt::Write, os::unix::fs::MetadataExt};
            let _ = write!(
                revision,
                ":{}:{}:{}.{}",
                metadata.dev(),
                metadata.ino(),
                metadata.ctime(),
                metadata.ctime_nsec()
            );
        }
        let path = path
            .to_str()
            .filter(|path| path.len() <= super::PATH_BYTES)
            .ok_or("Scratchpad pathname is too long or not UTF-8")?;
        Ok(Notice::File {
            path: path.into(),
            bytes: metadata.len(),
            revision,
        })
    };
    read().unwrap_or_else(Notice::Empty)
}

impl Document {
    // A plain status, not Markdown from this machine. The board will render it in its header.
    pub fn status(note: impl Into<String>) -> Self {
        Self {
            markdown: String::new(),
            images: Default::default(),
            note: note.into(),
        }
    }
}

// A host's view of its board. Encoded images are bounded on the host (IMAGE_COUNT, IMAGE_BYTES);
// neither window resolves image paths on its machine.
#[derive(Deserialize)]
pub(crate) struct Snapshot {
    pub path: PathBuf,
    pub revision: String,
    pub text: String,
    #[serde(default)]
    images: std::collections::HashMap<String, String>,
    #[serde(default)]
    note: String,
}

impl Snapshot {
    pub fn document(self) -> Document {
        use base64::{Engine, engine::general_purpose::STANDARD};
        let images = self.images.into_iter().filter_map(|(name, bytes)| STANDARD.decode(bytes).ok().map(|bytes| (name, Arc::from(bytes)))).collect();
        Document { markdown: document_chars(&self.text), images, note: self.note }
    }
}

// Attach announces a change; use the same host to read the bytes, whether it's local or far.
// `id` is the attached session, not a filename supplied by the window.
pub async fn view_session(host: crate::attach::client::Host, id: String, mut notices: watch::Receiver<Notice>, mut publish: impl FnMut(Document)) {
    loop {
        notices.borrow_and_update();
        let request = serde_json::json!({"do": "scratch", "id": id, "action": "read", "pictures": true});
        match host.request(request, crate::attach::client::LIST_REPLY).await.and_then(|bytes| serde_json::from_slice::<Snapshot>(&bytes).map_err(|error| error.to_string())) {
            Ok(board) => publish(board.document()),
            Err(error) => publish(Document::status(error)),
        }
        if notices.changed().await.is_err() { return; }
    }
}

// Decode only the allowlisted, verified images. Neither a remote URL nor a local path is opened.
pub fn picture(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    let mut budget = crate::tools::image::MAX_PLUGIN_RESPONSE_PIXELS;
    let rgba = crate::tools::image::decode_guarded(bytes, &mut budget)?.into_rgba8();
    Ok((
        rgba.width() as usize,
        rgba.height() as usize,
        rgba.into_raw(),
    ))
}

// Translate a Markdown image path against the board's own path, on whichever machine has it. URL
// resolution is lexical: it does not stat, canonicalize or open anything here. Schemes, hosts and
// network paths aren't files.
fn image(document: &Path, reference: &str) -> Option<PathBuf> {
    if reference.starts_with("//") || reference.contains('\\') || url::Url::parse(reference).is_ok()
    {
        return None;
    }
    let url = url::Url::from_file_path(document)
        .ok()?
        .join(reference)
        .ok()?;
    if url.host_str().is_some() || url.query().is_some() || url.fragment().is_some() {
        return None;
    }
    url.to_file_path().ok()
}

// The pictures a board may show, the same rule for a far board and a local one: the first
// IMAGE_COUNT distinct file paths its Markdown names, by exact destination. Output: those, and a
// note for what was left out (more than the count; URLs, which are never loaded).
fn references(markdown: &str, document: &Path) -> (Vec<(String, PathBuf)>, Vec<String>) {
    let mut references: Vec<(String, PathBuf)> = Vec::new();
    let (mut capped, mut ignored) = (false, false);
    for reference in
        Parser::new_ext(markdown, crate::tui::render::MARKDOWN).filter_map(|event| match event {
            Event::Start(Tag::Image { dest_url, .. }) => Some(dest_url),
            _ => None,
        })
    {
        if references
            .iter()
            .any(|(seen, _)| seen.as_str() == &*reference)
        {
            continue;
        }
        let Some(path) = image(document, &reference) else {
            ignored = true;
            continue;
        };
        if references.len() == IMAGE_COUNT {
            capped = true;
            break;
        }
        references.push((reference.into_string(), path));
    }
    let mut note = Vec::new();
    if capped {
        note.push(format!("At most {IMAGE_COUNT} images"));
    }
    if ignored {
        note.push("Image URLs ignored".into());
    }
    (references, note)
}

// Only PNG and JPEG are decoded, from either machine.
fn picture_kind(bytes: &[u8]) -> bool {
    matches!(
        crate::tools::image::sniff_mime_type(bytes),
        Some("image/png" | "image/jpeg")
    )
}

// A board on this machine with the pictures it names, read here under the far board's limits.
// They are read again when the board changes, not when only a picture does.
pub(crate) fn pictured(path: &Path, markdown: String) -> Document {
    use std::io::Read;
    let (references, mut note) = references(&markdown, path);
    let mut images = std::collections::HashMap::new();
    let (mut oversized, mut unavailable) = (false, false);
    for (reference, file) in references {
        let mut bytes = Vec::new();
        // The board's own opener: a FIFO or device named here can't block the reader.
        let read = crate::scratchpad::open(&file, false).and_then(|opened| {
            opened
                .take(IMAGE_BYTES + 1)
                .read_to_end(&mut bytes)
                .map_err(|error| error.to_string())
        });
        match read {
            Ok(_) if bytes.len() as u64 > IMAGE_BYTES => oversized = true,
            Ok(_) if picture_kind(&bytes) => {
                images.insert(reference, Arc::from(bytes));
            }
            _ => unavailable = true,
        }
    }
    if oversized {
        note.push(format!("Image exceeds {} MiB", IMAGE_BYTES >> 20));
    }
    if unavailable {
        note.push("Image unavailable (only PNG/JPEG files)".into());
    }
    Document {
        markdown,
        images,
        note: note.join(" · "),
    }
}
