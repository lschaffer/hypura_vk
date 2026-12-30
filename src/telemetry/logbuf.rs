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
    let (lines, next, _) = since_or_reset(since, limit);
    (lines, next)
}

/// Like [`since`], but if `since` is beyond this process's log (the client kept
/// a position from before a server restart, where numbering started at 0 again)
/// it returns the buffer from the start and `reset = true`.
pub fn since_or_reset(since: u64, limit: usize) -> (Vec<(u64, String)>, u64, bool) {
    let Ok(buf) = buffer().lock() else {
        return (Vec::new(), since, false);
    };
    let reset = since > buf.next_seq;
    let since = if reset { 0 } else { since };
    let lines: Vec<(u64, String)> = buf
        .lines
        .iter()
        .filter(|(seq, _)| *seq >= since)
        .take(limit)
        .cloned()
        .collect();
    let next = lines.last().map_or(buf.next_seq.max(since), |(s, _)| s + 1);
    (lines, next, reset)
}

/// Sequence number the next pushed line will get.
pub fn next_seq() -> u64 {
    buffer().lock().map_or(0, |b| b.next_seq)
}

/// Bytes per tier `(gpu, ram, nvme)` from llama.cpp's
/// `load_tensors: <buffer> model buffer size = X MiB` lines logged since `since`.
/// This is where llama.cpp actually put the weights (input embeddings, for
/// example, always stay in host memory whatever the plan says). `None` if no
/// such lines were captured (llama.cpp log not forwarded).
pub fn model_buffer_tiers_since(since: u64) -> Option<(u64, u64, u64)> {
    let (lines, _) = self::since(since, usize::MAX);
    let mut tiers = (0u64, 0u64, 0u64);
    let mut found = false;
    for (_, line) in lines {
        let Some(rest) = line.split("load_tensors:").nth(1) else {
            continue;
        };
        let Some((name, size)) = rest.split_once("model buffer size =") else {
            continue;
        };
        let name = name.trim();
        let Some(mib) = size
            .trim()
            .strip_suffix("MiB")
            .and_then(|v| v.trim().parse::<f64>().ok())
        else {
            continue;
        };
        let bytes = (mib * 1024.0 * 1024.0) as u64;
        found = true;
        if name.contains("NVMe") {
            tiers.2 += bytes;
        } else if !name.contains("Host")
            && ["CUDA", "Vulkan", "Metal", "ROCm", "HIP", "SYCL", "OpenCL"]
                .iter()
                .any(|g| name.starts_with(g))
        {
            tiers.0 += bytes;
        } else {
            tiers.1 += bytes;
        }
    }
    found.then_some(tiers)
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

    /// The buffer is global and keeps partial lines; run these tests one at a time.
    static SERIAL: Mutex<()> = Mutex::new(());

    #[test]
    fn buffers_lines_strips_ansi_and_joins_partials() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        // The buffer is global; start reading from its current end.
        let start = next_seq();
        push_text("\x1b[32m INFO\x1b[0m logbuf-test first line\nlogbuf-test second ");
        push_text("half\r\nlogbuf-test third");
        // Other tests may push concurrently; look only at this test's lines.
        let mine = |from: u64| -> Vec<String> {
            since(from, usize::MAX)
                .0
                .into_iter()
                .map(|(_, l)| l)
                .filter(|l| l.contains("logbuf-test"))
                .collect()
        };
        assert_eq!(
            mine(start),
            [" INFO logbuf-test first line", "logbuf-test second half"]
        );
        push_text("\n");
        assert_eq!(mine(start).last().unwrap(), "logbuf-test third");
    }

    #[test]
    fn sums_model_buffers_per_tier() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let start = next_seq();
        push_text(
            "load_tensors:   CPU_Mapped model buffer size =   512.00 MiB\n\
             load_tensors:        CUDA0 model buffer size =  2048.00 MiB\n\
             load_tensors:    CUDA_Host model buffer size =   256.00 MiB\n\
             load_tensors:  Hypura_NVMe model buffer size =  1024.00 MiB\n\
             llama_kv_cache:      CUDA0 KV buffer size =   180.00 MiB\n",
        );
        let mib = 1024 * 1024;
        assert_eq!(
            model_buffer_tiers_since(start),
            Some((2048 * mib, 768 * mib, 1024 * mib))
        );
        assert_eq!(model_buffer_tiers_since(next_seq()), None);
    }

    #[test]
    fn position_from_before_a_restart_resets() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        push_text("logbuf-reset-test\n");
        // A client still holding a position from a previous server process.
        let (lines, next, reset) = since_or_reset(next_seq() + 10_000, 100);
        assert!(reset);
        assert!(lines.iter().any(|(_, l)| l == "logbuf-reset-test"));
        assert_eq!(next, next_seq());
        // A current position is not a reset.
        assert!(!since_or_reset(next_seq(), 100).2);
    }
}
