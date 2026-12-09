// What a terminal's program reads for a key or a mouse action: the bytes an xterm would send,
// so the program can't tell piccosta from a plain terminal.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use vt100::{MouseProtocolEncoding, MouseProtocolMode};

// A key as an xterm sends it. Input: the key and the screen it goes to (for cursor-key mode).
// Output: empty for keys a terminal sends nothing for.
pub fn key_bytes(key: KeyEvent, screen: &vt100::Screen) -> Vec<u8> {
    let modifiers = key.modifiers;
    let param = parameter(modifiers);
    // Cursor keys and Home/End: `ESC O x` in application cursor mode (vim, less), `ESC [ x`
    // otherwise, and `ESC [ 1 ; m x` whenever a modifier is held.
    let cursor = |letter: char| {
        if param > 1 {
            format!("\x1b[1;{param}{letter}")
        } else if screen.application_cursor() {
            format!("\x1bO{letter}")
        } else {
            format!("\x1b[{letter}")
        }
        .into_bytes()
    };
    // Editing keys and F5 up are `ESC [ n ~`, `ESC [ n ; m ~` with a modifier.
    let tilde = |number: u8| {
        if param > 1 {
            format!("\x1b[{number};{param}~")
        } else {
            format!("\x1b[{number}~")
        }
        .into_bytes()
    };
    let mut bytes = match key.code {
        KeyCode::Char(character) if modifiers.contains(KeyModifiers::CONTROL) => match character {
            // Ctrl+letter and Ctrl+@[\]^_ are the ASCII control codes; Ctrl+Space is NUL.
            'a'..='z' | 'A'..='Z' | '@' | '[' | '\\' | ']' | '^' | '_' => {
                vec![(character.to_ascii_uppercase() as u8) & 0x1f]
            }
            ' ' => vec![0],
            other => other.to_string().into_bytes(),
        },
        KeyCode::Char(character) => character.to_string().into_bytes(),
        KeyCode::Enter => vec![b'\r'],
        KeyCode::Tab => vec![b'\t'],
        KeyCode::BackTab => b"\x1b[Z".to_vec(),
        KeyCode::Backspace => vec![0x7f],
        KeyCode::Esc => vec![0x1b],
        KeyCode::Up => cursor('A'),
        KeyCode::Down => cursor('B'),
        KeyCode::Right => cursor('C'),
        KeyCode::Left => cursor('D'),
        KeyCode::Home => cursor('H'),
        KeyCode::End => cursor('F'),
        KeyCode::Insert => tilde(2),
        KeyCode::Delete => tilde(3),
        KeyCode::PageUp => tilde(5),
        KeyCode::PageDown => tilde(6),
        // F1-F4 are SS3 P..S; the rest follow xterm's historical gaps in numbering.
        KeyCode::F(number @ 1..=4) if param > 1 => {
            format!("\x1b[1;{param}{}", (b'O' + number) as char).into_bytes()
        }
        KeyCode::F(number @ 1..=4) => format!("\x1bO{}", (b'O' + number) as char).into_bytes(),
        KeyCode::F(number @ 5..=12) => {
            tilde([15, 17, 18, 19, 20, 21, 23, 24][usize::from(number) - 5])
        }
        _ => Vec::new(),
    };
    // Alt on a plain key is ESC first (xterm's metaSendsEscape); the sequences above already carry
    // it in their modifier parameter.
    if modifiers.contains(KeyModifiers::ALT)
        && !bytes.is_empty()
        && matches!(
            key.code,
            KeyCode::Char(_) | KeyCode::Enter | KeyCode::Backspace | KeyCode::Tab | KeyCode::Esc
        )
    {
        bytes.insert(0, 0x1b);
    }
    bytes
}

// xterm's modifier parameter: 1 + shift(1) + alt(2) + ctrl(4), as in `ESC [ 1 ; m A`.
fn parameter(modifiers: KeyModifiers) -> u8 {
    1 + u8::from(modifiers.contains(KeyModifiers::SHIFT))
        + 2 * u8::from(modifiers.contains(KeyModifiers::ALT))
        + 4 * u8::from(modifiers.contains(KeyModifiers::CONTROL))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Button {
    Left,
    Middle,
    Right,
}

// A mouse action over the screen, at a cell counted from the top left (0, 0).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Pointer {
    Press(Button),
    Release(Button),
    Drag(Button),
    Wheel { up: bool },
}

// The report a program that asked for the mouse reads for `pointer` at (row, col), or None when
// it didn't ask for this kind of action (or the cell is past what its encoding can say).
// The rules are xterm's (ctlseqs, "Mouse Tracking"): mode 9 reports presses only, 1000 adds
// releases, 1002 and 1003 add motion with a button held (motion without one isn't sent from
// here); the button code is 0-2 for left, middle, right, 64/65 for the wheel, plus 32 while
// dragging and 4/8/16 for shift/alt/ctrl outside mode 9.
pub fn mouse_bytes(
    screen: &vt100::Screen,
    pointer: Pointer,
    (row, col): (u16, u16),
    modifiers: KeyModifiers,
) -> Option<Vec<u8>> {
    let mode = screen.mouse_protocol_mode();
    let wanted = match pointer {
        Pointer::Press(_) | Pointer::Wheel { .. } => mode != MouseProtocolMode::None,
        Pointer::Release(_) => !matches!(mode, MouseProtocolMode::None | MouseProtocolMode::Press),
        Pointer::Drag(_) => matches!(
            mode,
            MouseProtocolMode::ButtonMotion | MouseProtocolMode::AnyMotion
        ),
    };
    if !wanted {
        return None;
    }
    let number = |button: Button| match button {
        Button::Left => 0,
        Button::Middle => 1,
        Button::Right => 2,
    };
    let mut code: u32 = match pointer {
        Pointer::Press(button) | Pointer::Release(button) => number(button),
        Pointer::Drag(button) => number(button) + 32,
        Pointer::Wheel { up } => {
            if up {
                64
            } else {
                65
            }
        }
    };
    if mode != MouseProtocolMode::Press {
        code += 4 * u32::from(modifiers.contains(KeyModifiers::SHIFT))
            + 8 * u32::from(modifiers.contains(KeyModifiers::ALT))
            + 16 * u32::from(modifiers.contains(KeyModifiers::CONTROL));
    }
    let release = matches!(pointer, Pointer::Release(_));
    let (x, y) = (u32::from(col) + 1, u32::from(row) + 1);
    match screen.mouse_protocol_encoding() {
        // SGR (mode 1006): decimal numbers, `m` for a release, which keeps its button.
        MouseProtocolEncoding::Sgr => {
            Some(format!("\x1b[<{code};{x};{y}{}", if release { 'm' } else { 'M' }).into_bytes())
        }
        // The original encoding: each number plus 32 in one byte, a release as button 3, so
        // nothing past column or row 223 can be said.
        MouseProtocolEncoding::Default => {
            let code = if release { 3 + (code & !3) } else { code };
            let bytes = [code + 32, x + 32, y + 32].map(|value| u8::try_from(value).ok());
            let [Some(code), Some(x), Some(y)] = bytes else {
                return None;
            };
            Some([b'\x1b', b'[', b'M', code, x, y].to_vec())
        }
        // Mode 1005: the same numbers plus 32, each written as a UTF-8 character.
        MouseProtocolEncoding::Utf8 => {
            let code = if release { 3 + (code & !3) } else { code };
            let mut report = String::from("\x1b[M");
            for value in [code, x, y] {
                report.push(char::from_u32(value + 32)?);
            }
            Some(report.into_bytes())
        }
    }
}
