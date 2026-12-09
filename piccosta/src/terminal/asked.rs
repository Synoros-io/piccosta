// What a program in a terminal asks of piccosta rather than of the screen: a clipboard copy (OSC
// 52), its cursor's shape and its window title, kept by vt100's callbacks. Also the two limits on
// those asks that vt100 doesn't keep itself: how long one OSC string may grow before it's cut, and
// what a copy from a program on another machine has to wait for (the person's yes).

use std::borrow::Cow;

use super::CursorShape;

// The most a paste or an OSC 52 copy may be: the clipboard tools' own practical ceiling.
pub(super) const MAX_CLIP: usize = 1024 * 1024;
// The same copy as OSC 52 carries it, in base64: 4 bytes for every 3.
const MAX_CLIP_BASE64: usize = MAX_CLIP.div_ceil(3) * 4;
// A window title a program sets is shown in a header line; more than this is cut.
const TITLE_BYTES: usize = 256;
// The longest OSC string passed on to vt100. vt100 0.16 parses with vte 0.15, whose `std`
// feature (on by default, as vt100 asks for it) keeps an OSC string in a Vec that grows until the
// string ends: a program printing `ESC ]` and never ending it would grow it without bound. The
// largest string we act on is a copy of MAX_CLIP in base64, after its "52;" and selection
// letters, which OSC_HEAD leaves room for.
const OSC_HEAD: usize = 64;
const MAX_OSC: usize = MAX_CLIP_BASE64 + OSC_HEAD;
// How much of a held copy the person is shown before deciding: enough to know it, in one line.
const PREVIEW_CHARS: usize = 60;

// The C0 bytes vte ends an OSC string on (BEL; CAN and SUB, which cancel), and ESC, which starts
// whatever comes next (ESC \ is the string terminator).
const BEL: u8 = 0x07;
const CAN: u8 = 0x18;
const SUB: u8 = 0x1a;
const ESC: u8 = 0x1b;
// What a cut string is ended with: a byte no base64 has, so the copy it held fails to decode and
// is dropped rather than taken short, then CAN, which ends the string in vte.
const CUT: &[u8] = b"!\x18";

#[derive(Default)]
pub(super) struct Asked {
    pub copy: Option<Vec<u8>>,
    pub cursor: CursorShape,
    pub title: String,
}
impl vt100::Callbacks for Asked {
    fn copy_to_clipboard(&mut self, _: &mut vt100::Screen, _selection: &[u8], data: &[u8]) {
        if data.len() <= MAX_CLIP_BASE64 {
            self.copy = Some(data.to_vec());
        }
    }
    fn set_window_title(&mut self, _: &mut vt100::Screen, title: &[u8]) {
        let title = String::from_utf8_lossy(&title[..title.len().min(TITLE_BYTES)]);
        self.title = title
            .chars()
            .filter(|character| !character.is_control())
            .collect();
    }
    fn unhandled_csi(
        &mut self,
        _: &mut vt100::Screen,
        first: Option<u8>,
        second: Option<u8>,
        params: &[&[u16]],
        ending: char,
    ) {
        if (first, second, ending) == (Some(b' '), None, 'q') {
            self.cursor = match params
                .first()
                .and_then(|param| param.first())
                .copied()
                .unwrap_or(0)
            {
                3 | 4 => CursorShape::Underline,
                5 | 6 => CursorShape::Bar,
                _ => CursorShape::Block,
            };
        }
    }
}

// Where the output is, as far as OSC strings go: vte's own states, followed only as far as it
// takes to know where an OSC string starts and ends.
#[derive(Clone, Copy, Default)]
pub(super) enum OscGuard {
    #[default]
    Text,
    // After ESC: `]` starts an OSC string; C0 controls are run without leaving this state.
    Escaped,
    // Inside an OSC string, with this many bytes of it so far.
    Osc(usize),
    // Inside one that passed MAX_OSC and was ended for vte: the rest is dropped until it ends.
    Dropping,
}

impl OscGuard {
    // The output as vt100 should parse it: unchanged, unless an OSC string in it passes MAX_OSC,
    // when the string is ended at that point (CUT) and the rest of it dropped. Input: one read of
    // the program's output; the state carries over from the read before.
    pub fn pass<'a>(&mut self, bytes: &'a [u8]) -> Cow<'a, [u8]> {
        // Plain text outside a string, the usual read, goes through as it is.
        if matches!(self, Self::Text) && !bytes.contains(&ESC) {
            return Cow::Borrowed(bytes);
        }
        let mut passed = Vec::with_capacity(bytes.len());
        for &byte in bytes {
            *self = match (*self, byte) {
                (Self::Dropping, BEL | CAN | SUB) => Self::Text,
                (Self::Dropping, ESC) => {
                    passed.push(byte);
                    Self::Escaped
                }
                (Self::Dropping, _) => Self::Dropping,
                (Self::Osc(length), _) if length >= MAX_OSC && byte != ESC => {
                    passed.extend_from_slice(CUT);
                    if matches!(byte, BEL | CAN | SUB) {
                        Self::Text
                    } else {
                        Self::Dropping
                    }
                }
                (state, _) => {
                    passed.push(byte);
                    match (state, byte) {
                        (_, ESC) => Self::Escaped,
                        (Self::Escaped, b']') => Self::Osc(0),
                        (Self::Escaped, 0x00..=0x17 | 0x19 | 0x1c..=0x1f) => Self::Escaped,
                        (Self::Osc(_), BEL | CAN | SUB) => Self::Text,
                        (Self::Osc(length), _) => Self::Osc(length + 1),
                        _ => Self::Text,
                    }
                }
            };
        }
        Cow::Owned(passed)
    }
}

// The sentence that asks the person about a copy a program on `node` asked for: who, how much, and
// how it starts, on one line (line breaks and tabs shown as spaces, other controls as �).
pub(super) fn offer_line(node: &str, text: &str) -> String {
    let mut start: String = text
        .chars()
        .take(PREVIEW_CHARS)
        .map(|character| match character {
            '\n' | '\r' | '\t' => ' ',
            character if character.is_control() => '\u{fffd}',
            character => character,
        })
        .collect();
    if text.chars().nth(PREVIEW_CHARS).is_some() {
        start.push('…');
    }
    format!(
        "{node} wants to copy {} characters: “{start}”",
        text.chars().count()
    )
}
