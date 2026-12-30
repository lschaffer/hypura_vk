//! In-memory ring buffer of recent log lines, served to the web dashboard's live
//! log (`GET /api/hypura/logs`). Hypura's tracing output and llama.cpp's own log
//! are both teed into it; they still go to stdout / stderr as before.

use std::collections::VecDeque;
use std::io::Write;
use std::sync::{Mutex, OnceLock};

/// Lines kept in memory (older ones are dropped).
const CAPACITY: usize = 5000;

#[derive(Default)]
struct LogBuffer {
    lines: VecDeque<(u64, String)>,
    next_seq: u64,
    /// Text after the last newline, completed by the next push.
    partial: String,
}

fn buffer() -> &'static Mutex<LogBuffer> {
    static BUF: OnceLock<Mutex<LogBuffer>> = OnceLock::new();
    BUF.get_or_init(|| Mutex::new(LogBuffer::default()))
}

/// Remove ANSI color/escape sequences (`ESC [ ... letter`).
fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for c2 in chars.by_ref() {
                if c2.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Append raw log text (may contain several or partial lines).
pub fn push_text(text: &str) {
    let Ok(mut buf) = buffer().lock() else {
        return;
    };
    let mut combined = std::mem::take(&mut buf.partial);
    combined.push_str(text);
    let mut parts: Vec<&str> = combined.split('\n').collect();
    // The last piece has no newline yet.
    let tail = parts.pop().unwrap_or_default().to_string();
    for line in parts {
        let line = strip_ansi(line.trim_end_matches('\r'));
        let seq = buf.next_seq;
        buf.next_seq += 1;
        buf.lines.push_back((seq, line));
        if buf.lines.len() > CAPACITY {
            buf.lines.pop_front();
        }
    }
    buf.partial = tail;
}

/// Lines with sequence number >= `since` (at most `limit`, oldest first), and the
/// sequence number to ask for next.
pub fn since(since: u64, limit: usize) -> (Vec<(u64, String)>, u64) {
    let Ok(buf) = buffer().lock() else {
        return (Vec::new(), since);
    };
    let lines: Vec<(u64, String)> = buf
        .lines
        .iter()
        .filter(|(seq, _)| *seq >= since)
        .take(limit)
        .cloned()
        .collect();
    let next = lines.last().map_or(buf.next_seq.max(since), |(s, _)| s + 1);
    (lines, next)
}

/// Drop all buffered lines (sequence numbers keep increasing).
pub fn clear() {
    if let Ok(mut buf) = buffer().lock() {
        buf.lines.clear();
        buf.partial.clear();
    }
}

/// `tracing_subscriber` writer: stdout plus the ring buffer.
pub struct TeeWriter;

impl Write for TeeWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        push_text(&String::from_utf8_lossy(data));
        std::io::stdout().write(data)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        std::io::stdout().flush()
    }
}

unsafe extern "C" fn llama_log_to_buffer(
    _level: hypura_sys::ggml_log_level,
    text: *const std::os::raw::c_char,
    _user_data: *mut std::os::raw::c_void,
) {
    if text.is_null() {
        return;
    }
    let s = std::ffi::CStr::from_ptr(text).to_string_lossy();
    let _ = std::io::stderr().write_all(s.as_bytes());
    push_text(&s);
}

/// Route llama.cpp / ggml log output through the ring buffer (still printed to stderr).
pub fn install_llama_log_forwarding() {
    unsafe {
        hypura_sys::llama_log_set(Some(llama_log_to_buffer), std::ptr::null_mut());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffers_lines_strips_ansi_and_joins_partials() {
        // The buffer is global; start reading from its current end.
        let start = since(0, usize::MAX).1;
        push_text("\x1b[32m INFO\x1b[0m first line\nsecond ");
        push_text("half\r\nthird");
        let (lines, next) = since(start, 100);
        let texts: Vec<&str> = lines.iter().map(|(_, l)| l.as_str()).collect();
        assert_eq!(texts, [" INFO first line", "second half"]);
        assert_eq!(next, lines.last().unwrap().0 + 1);
        push_text("\n");
        let (more, _) = since(next, 100);
        assert_eq!(more.last().unwrap().1, "third");
    }
}
