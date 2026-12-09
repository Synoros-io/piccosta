// The frontends talk to costa through argv and stdout, never through a linked transport.
mod cache;
mod child;
pub mod legacy;
pub mod panes;
pub mod scratch;
mod session;
pub mod terminals;

pub use session::{SessionHost, offer};

pub use cache::{Cache, Document, FETCH_BYTES, Fetched, PREVIEW_BYTES};
pub use child::{PIPE_LIMIT, browse, executable, open};

use serde::Deserialize;
use std::{fmt::Write, path::Path};

// Enough rows to browse with the pane's filter without turning a directory into a catalog.
pub const LIST_LIMIT: usize = 512;
// The worker's OPEN metadata limit, also a ceiling on a path named at the prompt.
const PATH_BYTES: usize = 16 * 1024;
// Costa itself can print 10,000 entries; leave room for JSON escapes and both hex fields.
const LIST_BYTES: u64 = 32 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Location {
    pub node: String,
    bytes: Vec<u8>,
}

// A node or account@node fits one argument and can't become an option or carry a path.
pub fn valid_node(node: &str) -> bool {
    !node.is_empty()
        && !node.starts_with('-')
        && node
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"-_@.".contains(&byte))
}

impl Location {
    // Interpret `target` as NODE[:PATH], with hex for the whole path when requested.
    pub fn parse(target: &str, hex: bool) -> Result<Self, String> {
        let (node, path) = target.split_once(':').unwrap_or((target, ""));
        if !valid_node(node) {
            return Err("name a node as NODE or ACCOUNT@NODE".into());
        }
        let bytes = if path.is_empty() || (!hex && matches!(path, "~" | "~/")) {
            b".".to_vec()
        } else if hex {
            unhex(path)?
        } else {
            path.strip_prefix("~/").unwrap_or(path).as_bytes().to_vec()
        };
        Self::at(node, bytes)
    }

    fn at(node: &str, bytes: Vec<u8>) -> Result<Self, String> {
        if bytes.is_empty() || bytes.len() > PATH_BYTES || bytes.contains(&0) {
            return Err("invalid or oversized node pathname".into());
        }
        Ok(Self {
            node: node.into(),
            bytes,
        })
    }

    // A child in this directory, by its exact component as listed. No local path rules apply.
    pub fn child(&self, name: &[u8]) -> Result<Self, String> {
        if name.is_empty() || matches!(name, b"." | b"..") || name.contains(&b'/') {
            return Err("the listing did not give a file name".into());
        }
        let mut bytes = self.bytes.clone();
        if !bytes.ends_with(b"/") {
            bytes.push(b'/');
        }
        bytes.extend_from_slice(name);
        Self::at(&self.node, bytes)
    }

    // Keep navigation lexical, including through directory symlinks; `.` is the login home.
    pub fn parent(&self) -> Option<Self> {
        let path = self
            .bytes
            .iter()
            .rposition(|byte| *byte != b'/')
            .map_or(&[][..], |last| &self.bytes[..=last]);
        if path.is_empty() || path == b"." {
            return None;
        }
        let parent = match path.iter().rposition(|byte| *byte == b'/') {
            Some(0) => b"/",
            Some(index) => &path[..index],
            None => b".",
        };
        Self::at(&self.node, parent.to_vec()).ok()
    }

    pub fn path(&self) -> &Path {
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            Path::new(std::ffi::OsStr::from_bytes(&self.bytes))
        }
        #[cfg(not(unix))]
        Path::new(std::str::from_utf8(&self.bytes).unwrap_or_default())
    }
    pub fn state_path(&self) -> String {
        format!("hex:{}", hex(&self.bytes))
    }
    pub fn restore(node: &str, path: &str) -> Result<Self, String> {
        match path.strip_prefix("hex:") {
            Some(bytes) => Self::at(node, unhex(bytes)?),
            None => Self::parse(&format!("{node}:{path}"), false),
        }
    }
    pub fn path_display(&self) -> String {
        escaped(&self.bytes)
    }
    pub fn display(&self) -> String {
        format!("{}:{}", self.node, self.path_display())
    }
    pub fn name(&self) -> &[u8] {
        self.bytes
            .rsplit(|byte| *byte == b'/')
            .next()
            .unwrap_or_default()
    }
    fn argument(&self) -> String {
        format!("{}:{}", self.node, hex(&self.bytes))
    }
}

// Show valid Unicode, but distinguish a literal backslash from a missing byte or control code.
pub fn escaped(bytes: &[u8]) -> String {
    let mut shown = String::new();
    for chunk in bytes.utf8_chunks() {
        for character in chunk.valid().chars() {
            match character {
                '\\' => shown.push_str("\\\\"),
                control
                    if control.is_control()
                        || matches!(control, '\u{061c}' | '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}') =>
                {
                    shown.extend(control.escape_unicode())
                }
                _ => shown.push(character),
            }
        }
        for byte in chunk.invalid() {
            let _ = write!(shown, "\\x{byte:02x}");
        }
    }
    shown
}

fn hex(bytes: &[u8]) -> String {
    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut text, byte| {
            let _ = write!(text, "{byte:02x}");
            text
        })
}

fn unhex(text: &str) -> Result<Vec<u8>, String> {
    if text.len() > PATH_BYTES * 2 || !text.len().is_multiple_of(2) {
        return Err("expected a lowercase hex pathname".into());
    }
    text.as_bytes()
        .chunks_exact(2)
        .map(|pair| {
            let digit = |byte| match byte {
                b'0'..=b'9' => Some(byte - b'0'),
                b'a'..=b'f' => Some(byte - b'a' + 10),
                _ => None,
            };
            digit(pair[0])
                .zip(digit(pair[1]))
                .map(|(high, low)| high * 16 + low)
                .ok_or_else(|| "expected a lowercase hex pathname".into())
        })
        .collect()
}

pub struct Listing {
    pub location: Location,
    pub entries: Vec<Entry>,
    pub truncated: bool,
}
pub struct Entry {
    pub name: Vec<u8>,
    pub kind: String,
    pub size: u64,
}

// Ask costa for a byte-exact directory listing. Older costa prints a lossy name or refuses the
// flag, neither of which is enough to open the row it named.
pub async fn list(agent_dir: &Path, location: Location) -> Result<Listing, String> {
    #[derive(Deserialize)]
    struct Rows {
        path_hex: Option<String>,
        entries: Vec<Row>,
        #[serde(default)]
        truncated: bool,
    }
    #[derive(Deserialize)]
    struct Row {
        name_hex: Option<String>,
        kind: String,
        size: u64,
    }
    let mut command = child::command(agent_dir, "ls");
    command.args([&location.argument(), "--json", "--path-hex"]);
    let printed = tokio::time::timeout(
        child::START_WAIT,
        child::output(command, LIST_BYTES, "ls --path-hex", None),
    )
    .await
    .map_err(|_| "costa ls did not answer in time".to_string())??;
    let rows: Rows = serde_json::from_slice(&printed)
        .map_err(|error| format!("costa ls did not return a byte-exact listing: {error}"))?;
    let path = rows.path_hex.ok_or_else(|| child::older("ls --path-hex"))?;
    let location = Location::at(&location.node, unhex(&path)?)?;
    let truncated = rows.truncated || rows.entries.len() > LIST_LIMIT;
    let entries = rows
        .entries
        .into_iter()
        .take(LIST_LIMIT)
        .map(|row| {
            Ok(Entry {
                name: unhex(&row.name_hex.ok_or_else(|| child::older("ls --path-hex"))?)?,
                kind: row.kind,
                size: row.size,
            })
        })
        .collect::<Result<_, String>>()?;
    Ok(Listing {
        location,
        entries,
        truncated,
    })
}

// Drop terminal controls from text before handing it to the Markdown renderer. A file name uses
// the reversible byte escape above; a document keeps ordinary backslashes (including TeX).
fn document_chars(text: &str) -> String {
    let mut shown = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '\n' | '\t' => shown.push(character),
            '\r' => (),
            control if control.is_control() => shown.extend(control.escape_unicode()),
            _ => shown.push(character),
        }
    }
    shown
}
