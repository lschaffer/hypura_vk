use std::time::{Duration, Instant};

use axum::body::Body;
use tokio::sync::{mpsc, oneshot};
use tokio::time::{interval_at, Instant as TokioInstant, MissedTickBehavior};
use tokio_stream::wrappers::ReceiverStream;

use crate::compute::inference::{GeneratedToken, GenerationResult, PrefillProgress};
use crate::server::ollama_types::*;

/// Interval for keep-alive heartbeats during long prompt prefills, `<thought>` blocks,
/// and buffered tool-call generations so Tailscale Funnel and coding-agent HTTP clients
/// never hit their ~120s idle read timeout.
const STREAM_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(10);

fn new_keepalive_timer() -> tokio::time::Interval {
    let mut timer = interval_at(
        TokioInstant::now() + STREAM_KEEPALIVE_INTERVAL,
        STREAM_KEEPALIVE_INTERVAL,
    );
    timer.set_missed_tick_behavior(MissedTickBehavior::Delay);
    timer
}

/// Convert a token channel into an NDJSON streaming body for `/api/generate`.
pub fn ndjson_generate_stream(
    model_name: String,
    mut token_rx: mpsc::UnboundedReceiver<GeneratedToken>,
    result_rx: oneshot::Receiver<GenerationResult>,
    request_start: Instant,
    load_duration_ns: u64,
) -> Body {
    let (tx, rx) = mpsc::channel::<Result<String, std::io::Error>>(64);

    tokio::spawn(async move {
        let mut keepalive = new_keepalive_timer();

        // Stream token chunks with periodic keep-alives & disconnect detection
        loop {
            let token = tokio::select! {
                biased;
                _ = tx.closed() => {
                    tracing::info!("Client disconnected from /api/generate stream; aborting generation");
                    return;
                }
                _ = keepalive.tick() => {
                    let hb = GenerateResponseChunk {
                        model: model_name.clone(),
                        created_at: now_rfc3339(),
                        response: String::new(),
                        done: false,
                        done_reason: None,
                        total_duration: None,
                        load_duration: None,
                        prompt_eval_count: None,
                        prompt_eval_duration: None,
                        eval_count: None,
                        eval_duration: None,
                    };
                    let mut line = serde_json::to_string(&hb).unwrap_or_default();
                    line.push('\n');
                    if tx.send(Ok(line)).await.is_err() {
                        return;
                    }
                    continue;
                }
                maybe_tok = token_rx.recv() => match maybe_tok {
                    Some(t) => t,
                    None => break,
                },
            };

            let chunk = GenerateResponseChunk {
                model: model_name.clone(),
                created_at: now_rfc3339(),
                response: token.text,
                done: false,
                done_reason: None,
                total_duration: None,
                load_duration: None,
                prompt_eval_count: None,
                prompt_eval_duration: None,
                eval_count: None,
                eval_duration: None,
            };
            let mut line = serde_json::to_string(&chunk).unwrap_or_default();
            line.push('\n');
            if tx.send(Ok(line)).await.is_err() {
                return;
            }
        }

        // Final chunk with timing
        let total_ns = request_start.elapsed().as_nanos() as u64;
        let result = result_rx.await.ok();
        let final_chunk = GenerateResponseChunk {
            model: model_name,
            created_at: now_rfc3339(),
            response: String::new(),
            done: true,
            done_reason: Some("stop".into()),
            total_duration: Some(total_ns),
            load_duration: Some(load_duration_ns),
            prompt_eval_count: result.as_ref().map(|r| r.prompt_tokens),
            prompt_eval_duration: result
                .as_ref()
                .map(|r| (r.prompt_eval_ms * 1_000_000.0) as u64),
            eval_count: result.as_ref().map(|r| r.tokens_generated),
            eval_duration: result.as_ref().map(|r| {
                if r.tok_per_sec_avg > 0.0 {
                    (r.tokens_generated as f64 / r.tok_per_sec_avg * 1e9) as u64
                } else {
                    0
                }
            }),
        };
        let mut line = serde_json::to_string(&final_chunk).unwrap_or_default();
        line.push('\n');
        let _ = tx.send(Ok(line)).await;
    });

    Body::from_stream(ReceiverStream::new(rx))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamFilterState {
    Prefix,
    StreamingProse,
    SuppressToolCall,
}

/// Leading reasoning blocks as (open tag, close tag). Includes Harmony-style
/// private channels (`to=self<|message|>...<|eom|>`, used by muse-glimmer).
const THOUGHT_PAIRS: &[(&str, &str)] = &[
    ("<|start|>assistant to=self<|message|>", "<|eom|>"),
    ("to=self<|message|>", "<|eom|>"),
    ("<|start|>assistant to=commentary<|message|>", "<|eom|>"),
    ("to=commentary<|message|>", "<|eom|>"),
    ("<|channel>thought", "<channel|>"),
    ("<|channel|>thought", "<|end|>"),
    ("<|channel|>analysis", "<|end|>"),
    ("<|thought>", "<thought|>"),
    ("<|content_thinking|>", "<|end_message|>"),
    ("<thought>", "</thought>"),
    ("<think>", "</think>"),
    ("[THINK]", "[/THINK]"),
];

/// Find the end of a reasoning block in `after_open`: `(body_end, block_end)`.
fn find_thought_close(open_tag: &str, close_tag: &str, after_open: &str) -> Option<(usize, usize)> {
    let alt = match open_tag {
        "<|channel|>thought" => Some("<channel|>"),
        "<|thought>" => Some("</thought|>"),
        _ => None,
    };
    after_open
        .find(close_tag)
        .map(|i| (i, i + close_tag.len()))
        .or_else(|| alt.and_then(|a| after_open.find(a).map(|i| (i, i + a.len()))))
}

/// First char boundary at or after byte `i` (byte offsets computed from tag
/// lengths can land inside a multi-byte character such as an emoji).
fn char_boundary_at_or_after(s: &str, mut i: usize) -> usize {
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i.min(s.len())
}

/// Length of the longest suffix of `s` that could be the start of `tag`.
fn partial_tag_suffix_len(s: &str, tag: &str) -> usize {
    let start_from = char_boundary_at_or_after(s, s.len().saturating_sub(tag.len()));
    for (offset, _) in s[start_from..].char_indices() {
        let suffix = &s[start_from + offset..];
        if tag.starts_with(suffix) {
            return suffix.len();
        }
    }
    0
}

/// If `text` (generated so far) is inside an unclosed leading reasoning block,
/// the tag that closes it (used to enforce a thinking budget).
pub fn open_thought_close_tag(text: &str) -> Option<&'static str> {
    let t = text.trim_start();
    let &(open, close) = THOUGHT_PAIRS.iter().find(|(o, _)| t.starts_with(o))?;
    find_thought_close(open, close, &t[open.len()..])
        .is_none()
        .then_some(close)
}

/// Split a complete (non-streamed) response into leading reasoning and the rest.
/// An unclosed reasoning block (output limit hit while thinking) is all reasoning.
pub fn split_reasoning(raw: &str) -> (Option<String>, String) {
    let mut rest = raw.trim_start();
    let mut reasoning = String::new();
    while let Some(&(open, close)) = THOUGHT_PAIRS.iter().find(|(o, _)| rest.starts_with(o)) {
        let after_open = &rest[open.len()..];
        match find_thought_close(open, close, after_open) {
            Some((body_end, block_end)) => {
                reasoning.push_str(&after_open[..body_end]);
                rest = after_open[block_end..].trim_start();
            }
            None => {
                reasoning.push_str(after_open);
                rest = "";
            }
        }
    }
    let reasoning = reasoning.trim();
    (
        (!reasoning.is_empty()).then(|| reasoning.to_string()),
        rest.to_string(),
    )
}

/// Stateful token-stream filter shared by `/api/chat` and `/v1/chat/completions`
/// so reasoning blocks, raw tool-call XML/JSON/tags, and turn-end control tokens
/// never leak into user-visible `content` deltas. Reasoning text is collected
/// separately (see [`ChatStreamFilter::take_reasoning`]) so the OpenAI stream can
/// send it as `reasoning_content`.
struct ChatStreamFilter {
    state: StreamFilterState,
    buffer: String,
    /// Reasoning text not yet handed out by `take_reasoning`.
    reasoning_out: String,
    /// Bytes of the currently open reasoning block already queued.
    reasoning_sent: usize,
}

impl ChatStreamFilter {
    fn new() -> Self {
        Self {
            state: StreamFilterState::Prefix,
            buffer: String::new(),
            reasoning_out: String::new(),
            reasoning_sent: 0,
        }
    }

    /// Queue the not-yet-sent part of the open reasoning block's `body` (which
    /// only grows between calls, so `reasoning_sent` stays a char boundary).
    fn queue_reasoning(&mut self, body: &str) {
        if body.len() > self.reasoning_sent {
            let new_text = &body[self.reasoning_sent..];
            // Drop the newline that usually follows the open tag.
            let new_text = if self.reasoning_sent == 0 {
                new_text.trim_start()
            } else {
                new_text
            };
            self.reasoning_out.push_str(new_text);
            self.reasoning_sent = body.len();
        }
    }

    /// Reasoning text produced since the last call, if any.
    fn take_reasoning(&mut self) -> Option<String> {
        (!self.reasoning_out.is_empty()).then(|| std::mem::take(&mut self.reasoning_out))
    }

    fn strip_control_suffixes(mut s: String) -> String {
        for tok in [
            "<turn|>",
            "<|turn|>",
            "<|im_end|>",
            "<|eot|>",
            "<|eom|>",
            "<|im_start|>",
            "<|end_of_text|>",
            "<|end_of_turn|>",
            "<end_of_turn>",
            "<|message_model|>",
            "<|content_text|>",
            "<|end_message|>",
            "<SPECIAL_12>",
            "<SPECIAL_11>",
            "</s>",
        ] {
            if s.contains(tok) {
                s = s.replace(tok, "");
            }
        }
        s
    }

    fn is_possible_prefix_of_protocol_tag(trimmed: &str) -> bool {
        const PROTOCOL_PREFIXES: &[&str] = &[
            "<|channel>thought",
            "<|channel|>thought",
            "<|channel|>analysis",
            "<|thought>",
            "<|content_thinking|>",
            "<|content_invoke_tool_json|>",
            "<|message_model|>",
            "<|content_text|>",
            "<thought>",
            "<think>",
            "[THINK]",
            "<tool_call",
            "<|tool_call",
            "<toolcall",
            "<TOOLCALL",
            "<function=",
            "<|call>",
            "```tool_call",
            "```json",
            "<atem:function_calls",
            "[TOOL_CALLS]",
            "call:",
            "to=functions.",
            "to=user\n",
            "<|start|>assistant",
        ];
        for p in PROTOCOL_PREFIXES {
            if p.starts_with(trimmed) {
                return true;
            }
        }
        // Hold back short potential protocol prefixes (`<...`, `[...`, `` `... ``, `to=...`)
        if trimmed.len() < 28
            && (trimmed.starts_with('<')
                || trimmed.starts_with("```")
                || trimmed.starts_with('`')
                || trimmed.starts_with("to="))
        {
            return true;
        }
        // Hold back `{...` or `[...` briefly in case it's a raw JSON tool call `{"name": ...}`
        if trimmed.len() < 64 && (trimmed.starts_with('{') || trimmed.starts_with('[')) {
            return true;
        }
        false
    }

    fn find_midstream_tool_marker(s: &str) -> Option<usize> {
        const MIDSTREAM_TOOL_MARKERS: &[&str] = &[
            "<tool_call",
            "<|tool_call",
            "<toolcall",
            "<TOOLCALL",
            "<function=",
            "<|call>",
            "[TOOL_CALLS]",
            "```tool_call",
            "<atem:function_calls",
            "<|content_invoke_tool_json|>",
            "to=functions.",
        ];
        MIDSTREAM_TOOL_MARKERS
            .iter()
            .filter_map(|m| s.find(m))
            .min()
    }

    fn trailing_holdback_len(s: &str) -> usize {
        const HOLD_TAGS: &[&str] = &[
            "<tool_call",
            "<|tool_call",
            "<toolcall",
            "<TOOLCALL",
            "<function=",
            "<|call>",
            "[TOOL_CALLS]",
            "```tool_call",
            "<atem:function_calls",
            "<|content_invoke_tool_json|>",
            "to=functions.",
            "<turn|>",
            "<|turn|>",
            "<|im_end|>",
            "<|eot|>",
            "<|eom|>",
            "<|end_of_text|>",
            "<end_of_turn>",
            "<SPECIAL_12>",
            "</s>",
        ];
        let max_check = s.len().min(20);
        let start_from = char_boundary_at_or_after(s, s.len() - max_check);
        for (offset, _) in s[start_from..].char_indices() {
            let idx = start_from + offset;
            let suffix = &s[idx..];
            if HOLD_TAGS.iter().any(|tag| tag.starts_with(suffix)) {
                return s.len() - idx;
            }
        }
        0
    }

    fn push(&mut self, piece: &str) -> Option<String> {
        match self.state {
            StreamFilterState::SuppressToolCall => None,
            StreamFilterState::Prefix => {
                self.buffer.push_str(piece);

                // 1. Strip leading reasoning blocks into `reasoning_out`; while a block is
                //    still open, queue its text so far (minus a possibly partial close tag).
                loop {
                    let trimmed = self.buffer.trim_start();
                    if trimmed.is_empty() {
                        return None;
                    }
                    let Some(&(open_tag, close_tag)) =
                        THOUGHT_PAIRS.iter().find(|(o, _)| trimmed.starts_with(o))
                    else {
                        break;
                    };
                    let after_open = &trimmed[open_tag.len()..];
                    match find_thought_close(open_tag, close_tag, after_open) {
                        Some((body_end, block_end)) => {
                            let body = after_open[..body_end].to_string();
                            let rest = after_open[block_end..].trim_start().to_string();
                            self.queue_reasoning(&body);
                            self.reasoning_sent = 0;
                            self.buffer = rest;
                        }
                        None => {
                            let hold = partial_tag_suffix_len(after_open, close_tag);
                            let body = after_open[..after_open.len() - hold].to_string();
                            self.queue_reasoning(&body);
                            return None;
                        }
                    }
                }

                let trimmed = self.buffer.trim_start();
                if trimmed.is_empty() {
                    return None;
                }
                // Hold back while the buffer could still become a reasoning open tag
                // (e.g. `to=self` before `<|message|>` arrives would look like a tool call).
                if THOUGHT_PAIRS.iter().any(|(o, _)| o.starts_with(trimmed)) {
                    return None;
                }

                // 2. Detect tool calls early so raw XML/JSON/Mistral/Gemma tags never leak to content
                if trimmed.starts_with("<tool_call")
                    || trimmed.starts_with("<|tool_call")
                    || trimmed.starts_with("<toolcall")
                    || trimmed.starts_with("<TOOLCALL")
                    || trimmed.starts_with("<function=")
                    || trimmed.starts_with("<|call>")
                    || trimmed.starts_with("```tool_call")
                    || trimmed.starts_with("```json")
                    || trimmed.starts_with("<atem:function_calls")
                    || trimmed.starts_with("to=functions.")
                    || trimmed.starts_with("[TOOL_CALLS]")
                    || (trimmed.starts_with('{')
                        && (trimmed.contains("\"name\"")
                            || trimmed.contains("\"function\"")
                            || trimmed.contains("\"arguments\"")))
                    || (trimmed.starts_with('[') && trimmed.contains("\"name\""))
                    || trimmed.starts_with("call:")
                    || (trimmed.starts_with("to=") && !trimmed.starts_with("to=user"))
                    || (trimmed.starts_with("<|start|>assistant to=")
                        && !trimmed.starts_with("<|start|>assistant to=user"))
                {
                    self.state = StreamFilterState::SuppressToolCall;
                    self.buffer.clear();
                    return None;
                }

                // 3. Strip Harmony channel headers like `to=user<|message|>` or `to=user\n`
                if let Some(msg_idx) = trimmed.find("<|message|>") {
                    let user_text = trimmed[msg_idx + "<|message|>".len()..].to_string();
                    self.buffer.clear();
                    self.state = StreamFilterState::StreamingProse;
                    return if user_text.is_empty() {
                        None
                    } else {
                        self.push(&user_text)
                    };
                }

                if let Some(user_text) = trimmed.strip_prefix("to=user\n") {
                    let rem = user_text.to_string();
                    self.buffer.clear();
                    self.state = StreamFilterState::StreamingProse;
                    return if rem.is_empty() {
                        None
                    } else {
                        self.push(&rem)
                    };
                }

                // 4. Hold back while buffer could still complete into a protocol/tool tag
                if Self::is_possible_prefix_of_protocol_tag(trimmed) {
                    return None;
                }

                // Confirmed prose: transition to StreamingProse and run mid-stream tail check.
                // Leading whitespace (e.g. the blank line after `</think>`) is dropped.
                let initial = std::mem::take(&mut self.buffer).trim_start().to_string();
                self.state = StreamFilterState::StreamingProse;
                self.push(&initial)
            }
            StreamFilterState::StreamingProse => {
                self.buffer.push_str(piece);

                // If a tool call starts mid-stream after preamble prose, emit only the prose before it
                if let Some(tool_idx) = Self::find_midstream_tool_marker(&self.buffer) {
                    let before = Self::strip_control_suffixes(self.buffer[..tool_idx].to_string());
                    self.buffer.clear();
                    self.state = StreamFilterState::SuppressToolCall;
                    return if before.is_empty() {
                        None
                    } else {
                        Some(before)
                    };
                }

                self.buffer = Self::strip_control_suffixes(std::mem::take(&mut self.buffer));
                let hold = Self::trailing_holdback_len(&self.buffer);
                let safe_len = self.buffer.len().saturating_sub(hold);
                if safe_len == 0 {
                    return None;
                }
                let emit = self.buffer[..safe_len].to_string();
                self.buffer.drain(..safe_len);
                Some(emit)
            }
        }
    }

    fn finish(&mut self) -> Option<String> {
        match self.state {
            StreamFilterState::SuppressToolCall => {
                self.buffer.clear();
                None
            }
            StreamFilterState::Prefix | StreamFilterState::StreamingProse => {
                if self.buffer.is_empty() {
                    return None;
                }
                // Generation stopped inside a reasoning block (e.g. max_tokens):
                // the rest is reasoning, not answer content.
                if self.state == StreamFilterState::Prefix {
                    let trimmed = self.buffer.trim_start();
                    if let Some(&(open_tag, _)) =
                        THOUGHT_PAIRS.iter().find(|(o, _)| trimmed.starts_with(o))
                    {
                        let body = trimmed[open_tag.len()..].to_string();
                        self.queue_reasoning(&body);
                        self.reasoning_sent = 0;
                        self.buffer.clear();
                        return None;
                    }
                }
                let rem = Self::strip_control_suffixes(std::mem::take(&mut self.buffer));
                if rem.trim().is_empty() {
                    None
                } else {
                    Some(rem)
                }
            }
        }
    }
}

/// Convert a token channel into an NDJSON streaming body for `/api/chat`.
pub fn ndjson_chat_stream(
    model_name: String,
    mut token_rx: mpsc::UnboundedReceiver<GeneratedToken>,
    result_rx: oneshot::Receiver<GenerationResult>,
    request_start: Instant,
    load_duration_ns: u64,
) -> Body {
    let (tx, rx) = mpsc::channel::<Result<String, std::io::Error>>(64);

    tokio::spawn(async move {
        let mut full_response = String::new();
        let mut filter = ChatStreamFilter::new();
        let mut keepalive = new_keepalive_timer();

        loop {
            let token = tokio::select! {
                biased;
                _ = tx.closed() => {
                    tracing::info!("Client disconnected from /api/chat stream; aborting generation");
                    return;
                }
                _ = keepalive.tick() => {
                    let hb = make_chat_chunk(&model_name, String::new(), false);
                    if tx.send(Ok(hb)).await.is_err() {
                        return;
                    }
                    continue;
                }
                maybe_tok = token_rx.recv() => match maybe_tok {
                    Some(t) => t,
                    None => break,
                },
            };

            full_response.push_str(&token.text);

            let visible = filter.push(&token.text);
            // The Ollama NDJSON chat format has no reasoning field; keep it hidden.
            let _ = filter.take_reasoning();
            if let Some(visible) = visible {
                let chunk = make_chat_chunk(&model_name, visible, false);
                if tx.send(Ok(chunk)).await.is_err() {
                    return;
                }
            }
        }

        let total_ns = request_start.elapsed().as_nanos() as u64;
        let result = result_rx.await.ok();
        tracing::info!("STREAM CHAT RAW RESPONSE: {:?}", full_response);
        let (cleaned_content, tool_calls) = crate::server::chat::parse_tool_calls(&full_response);
        tracing::info!(
            "STREAM PARSED TOOL CALLS: {:?}, CLEANED CONTENT: {:?}",
            tool_calls,
            cleaned_content
        );

        if tool_calls.is_none() {
            if let Some(rem) = filter.finish() {
                let chunk = make_chat_chunk(&model_name, rem, false);
                if tx.send(Ok(chunk)).await.is_err() {
                    return;
                }
            }
        }

        let final_chunk = ChatResponseChunk {
            model: model_name,
            created_at: now_rfc3339(),
            message: ChatMessage {
                role: "assistant".into(),
                content: String::new(),
                tool_calls,
                ..Default::default()
            },
            done: true,
            done_reason: Some("stop".into()),
            total_duration: Some(total_ns),
            load_duration: Some(load_duration_ns),
            prompt_eval_count: result.as_ref().map(|r| r.prompt_tokens),
            prompt_eval_duration: result
                .as_ref()
                .map(|r| (r.prompt_eval_ms * 1_000_000.0) as u64),
            eval_count: result.as_ref().map(|r| r.tokens_generated),
            eval_duration: result.as_ref().map(|r| {
                if r.tok_per_sec_avg > 0.0 {
                    (r.tokens_generated as f64 / r.tok_per_sec_avg * 1e9) as u64
                } else {
                    0
                }
            }),
        };
        let mut line = serde_json::to_string(&final_chunk).unwrap_or_default();
        line.push('\n');
        let _ = tx.send(Ok(line)).await;
    });

    Body::from_stream(ReceiverStream::new(rx))
}

fn make_chat_chunk(model_name: &str, content: String, done: bool) -> String {
    let chunk = ChatResponseChunk {
        model: model_name.to_string(),
        created_at: now_rfc3339(),
        message: ChatMessage {
            role: "assistant".into(),
            content,
            tool_calls: None,
            ..Default::default()
        },
        done,
        done_reason: None,
        total_duration: None,
        load_duration: None,
        prompt_eval_count: None,
        prompt_eval_duration: None,
        eval_count: None,
        eval_duration: None,
    };
    let mut line = serde_json::to_string(&chunk).unwrap_or_default();
    line.push('\n');
    line
}

/// Whether prefill progress is also sent as readable `reasoning_content` lines
/// (`HYPURA_STREAM_PREFILL_REASONING=0` keeps only the `hypura_status` field).
fn stream_prefill_reasoning_enabled() -> bool {
    match std::env::var("HYPURA_STREAM_PREFILL_REASONING") {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => true,
    }
}

/// Whether the model's thinking (`<think>...</think>` etc.) is streamed as
/// `delta.reasoning_content` (`HYPURA_STREAM_REASONING=0` hides it, as upstream does).
fn stream_thinking_enabled() -> bool {
    match std::env::var("HYPURA_STREAM_REASONING") {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => true,
    }
}

fn format_eta(secs: f64) -> String {
    let total = secs.round().max(0.0) as u64;
    if total >= 60 {
        format!("{}m {}s", total / 60, total % 60)
    } else {
        format!("{}s", total)
    }
}

/// Human-readable progress line, same wording as upstream Hypura.
fn format_prefill_reasoning_line(p: &PrefillProgress) -> String {
    match p.phase.as_str() {
        "cache_hit" => format!(
            "[Hypura] Restored {} cached prefix tokens — prefilling {} new tokens...\n",
            p.reused_tokens, p.total_tokens
        ),
        "prefill_done" => format!(
            "[Hypura] Prefill complete ({} tokens in {:.1}s, {:.1} tok/s) — generating response...\n\n",
            p.total_tokens, p.elapsed_secs, p.tok_per_sec
        ),
        _ if p.processed_tokens == 0 => {
            format!("[Hypura] Prefilling {} prompt tokens...\n", p.total_tokens)
        }
        _ => format!(
            "[Hypura] Prefill: {}/{} tokens ({:.0}%, {:.1} tok/s, ETA ~{})\n",
            p.processed_tokens,
            p.total_tokens,
            p.percent,
            p.tok_per_sec,
            format_eta(p.eta_secs)
        ),
    }
}

/// Convert a token channel into an SSE streaming body for OpenAI `/v1/chat/completions`.
/// `progress_rx` (optional) streams prefill progress as `hypura_status` chunks.
pub fn sse_openai_chat_stream(
    model_name: String,
    mut token_rx: mpsc::UnboundedReceiver<GeneratedToken>,
    mut progress_rx: Option<mpsc::UnboundedReceiver<PrefillProgress>>,
    result_rx: oneshot::Receiver<GenerationResult>,
    chat_id: String,
    created: u64,
) -> Body {
    let (tx, rx) = mpsc::channel::<Result<String, std::io::Error>>(64);
    let emit_reasoning = stream_prefill_reasoning_enabled();
    let emit_thinking = stream_thinking_enabled();

    tokio::spawn(async move {
        let mut full_response = String::new();
        let mut filter = ChatStreamFilter::new();
        let mut last_progress: Option<PrefillProgress> = None;

        // Send initial role chunk
        let initial_chunk = crate::server::openai_types::OpenAIChatChunkResponse {
            id: chat_id.clone(),
            object: "chat.completion.chunk",
            created,
            model: model_name.clone(),
            choices: vec![crate::server::openai_types::OpenAIChatChunkChoice {
                index: 0,
                delta: crate::server::openai_types::OpenAIChatDelta {
                    role: Some("assistant".into()),
                    ..Default::default()
                },
                finish_reason: None,
            }],
            hypura_status: None,
        };
        let init_line = format!(
            "data: {}\n\n",
            serde_json::to_string(&initial_chunk).unwrap_or_default()
        );
        if tx.send(Ok(init_line)).await.is_err() {
            return;
        }

        let mut keepalive = new_keepalive_timer();

        loop {
            let token = tokio::select! {
                biased;
                _ = tx.closed() => {
                    tracing::info!("Client disconnected from /v1/chat/completions stream; aborting generation");
                    return;
                }
                maybe_prog = async {
                    match progress_rx.as_mut() {
                        Some(rx) => rx.recv().await,
                        None => std::future::pending().await,
                    }
                } => {
                    let Some(prog) = maybe_prog else {
                        progress_rx = None; // generation side closed the channel
                        continue;
                    };
                    last_progress = (prog.phase != "prefill_done").then(|| prog.clone());
                    let reasoning = emit_reasoning.then(|| format_prefill_reasoning_line(&prog));
                    let chunk = make_openai_chat_chunk_ext(
                        &chat_id, &model_name, created, None, reasoning, None, None, Some(prog),
                    );
                    if tx.send(Ok(chunk)).await.is_err() {
                        return;
                    }
                    continue;
                }
                _ = keepalive.tick() => {
                    // Emit an empty-content delta chunk (`data: {...}\n\n`) rather than only
                    // an SSE `: keep-alive` comment so OpenAI SDK / coding-agent stream parsers
                    // yield a chunk and reset their application-level per-chunk inactivity timer
                    // while prefill, `<think>...</think>` and `<tool_call>...</tool_call>` run.
                    let hb_chunk = make_openai_chat_chunk_ext(
                        &chat_id,
                        &model_name,
                        created,
                        Some(String::new()),
                        None,
                        None,
                        None,
                        last_progress.clone(),
                    );
                    if tx.send(Ok(hb_chunk)).await.is_err() {
                        return;
                    }
                    continue;
                }
                maybe_tok = token_rx.recv() => match maybe_tok {
                    Some(t) => t,
                    None => break,
                },
            };
            last_progress = None;

            full_response.push_str(&token.text);

            let visible = filter.push(&token.text);
            if let Some(reasoning) = filter.take_reasoning().filter(|_| emit_thinking) {
                let chunk = make_openai_chat_chunk_ext(
                    &chat_id,
                    &model_name,
                    created,
                    None,
                    Some(reasoning),
                    None,
                    None,
                    None,
                );
                if tx.send(Ok(chunk)).await.is_err() {
                    return;
                }
            }
            if let Some(visible) = visible {
                let chunk = make_openai_chat_chunk(
                    &chat_id,
                    &model_name,
                    created,
                    Some(visible),
                    None,
                    None,
                );
                if tx.send(Ok(chunk)).await.is_err() {
                    return;
                }
            }
        }

        let _ = result_rx.await;
        let (_cleaned_content, tool_calls) = crate::server::chat::parse_tool_calls(&full_response);

        if tool_calls.is_none() {
            let rem = filter.finish();
            if let Some(reasoning) = filter.take_reasoning().filter(|_| emit_thinking) {
                let chunk = make_openai_chat_chunk_ext(
                    &chat_id,
                    &model_name,
                    created,
                    None,
                    Some(reasoning),
                    None,
                    None,
                    None,
                );
                let _ = tx.send(Ok(chunk)).await;
            }
            if let Some(rem) = rem {
                let chunk =
                    make_openai_chat_chunk(&chat_id, &model_name, created, Some(rem), None, None);
                let _ = tx.send(Ok(chunk)).await;
            }
        }

        if let Some(calls) = tool_calls {
            let openai_calls: Vec<crate::server::openai_types::OpenAIToolCall> = calls
                .into_iter()
                .enumerate()
                .map(|(i, tc)| crate::server::openai_types::OpenAIToolCall {
                    index: Some(i as u32),
                    id: tc
                        .id
                        .unwrap_or_else(crate::server::chat::generate_tool_call_id),
                    call_type: "function".into(),
                    function: crate::server::openai_types::OpenAIFunctionCall {
                        name: tc.function.name,
                        arguments: serde_json::to_string(&tc.function.arguments)
                            .unwrap_or_else(|_| "{}".into()),
                    },
                })
                .collect();

            // Per OpenAI SSE spec, emit the `delta.tool_calls` chunk with `finish_reason: null`
            // first, followed by an empty-delta chunk carrying `finish_reason: "tool_calls"`.
            let tool_delta_chunk = make_openai_chat_chunk(
                &chat_id,
                &model_name,
                created,
                None,
                Some(openai_calls),
                None,
            );
            let _ = tx.send(Ok(tool_delta_chunk)).await;

            let finish_chunk = make_openai_chat_chunk(
                &chat_id,
                &model_name,
                created,
                None,
                None,
                Some("tool_calls".into()),
            );
            let _ = tx.send(Ok(finish_chunk)).await;
        } else {
            let finish_chunk = make_openai_chat_chunk(
                &chat_id,
                &model_name,
                created,
                None,
                None,
                Some("stop".into()),
            );
            let _ = tx.send(Ok(finish_chunk)).await;
        }

        let _ = tx.send(Ok("data: [DONE]\n\n".into())).await;
    });

    Body::from_stream(ReceiverStream::new(rx))
}

fn make_openai_chat_chunk(
    chat_id: &str,
    model_name: &str,
    created: u64,
    content: Option<String>,
    tool_calls: Option<Vec<crate::server::openai_types::OpenAIToolCall>>,
    finish_reason: Option<String>,
) -> String {
    make_openai_chat_chunk_ext(
        chat_id,
        model_name,
        created,
        content,
        None,
        tool_calls,
        finish_reason,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn make_openai_chat_chunk_ext(
    chat_id: &str,
    model_name: &str,
    created: u64,
    content: Option<String>,
    reasoning_content: Option<String>,
    tool_calls: Option<Vec<crate::server::openai_types::OpenAIToolCall>>,
    finish_reason: Option<String>,
    hypura_status: Option<PrefillProgress>,
) -> String {
    let chunk = crate::server::openai_types::OpenAIChatChunkResponse {
        id: chat_id.to_string(),
        object: "chat.completion.chunk",
        created,
        model: model_name.to_string(),
        choices: vec![crate::server::openai_types::OpenAIChatChunkChoice {
            index: 0,
            delta: crate::server::openai_types::OpenAIChatDelta {
                role: None,
                content,
                reasoning_content,
                tool_calls,
            },
            finish_reason,
        }],
        hypura_status,
    };
    format!(
        "data: {}\n\n",
        serde_json::to_string(&chunk).unwrap_or_default()
    )
}

/// Convert a token channel into an SSE streaming body for OpenAI `/v1/completions`.
pub fn sse_openai_completion_stream(
    model_name: String,
    mut token_rx: mpsc::UnboundedReceiver<GeneratedToken>,
    result_rx: oneshot::Receiver<GenerationResult>,
    completion_id: String,
    created: u64,
) -> Body {
    let (tx, rx) = mpsc::channel::<Result<String, std::io::Error>>(64);

    tokio::spawn(async move {
        let mut keepalive = new_keepalive_timer();

        loop {
            let token = tokio::select! {
                biased;
                _ = tx.closed() => {
                    tracing::info!("Client disconnected from /v1/completions stream; aborting generation");
                    return;
                }
                _ = keepalive.tick() => {
                    if tx.send(Ok(": keep-alive\n\n".into())).await.is_err() {
                        return;
                    }
                    continue;
                }
                maybe_tok = token_rx.recv() => match maybe_tok {
                    Some(t) => t,
                    None => break,
                },
            };

            let chunk = crate::server::openai_types::OpenAICompletionChunkResponse {
                id: completion_id.clone(),
                object: "text_completion",
                created,
                model: model_name.clone(),
                choices: vec![crate::server::openai_types::OpenAICompletionChunkChoice {
                    index: 0,
                    text: token.text,
                    finish_reason: None,
                }],
            };
            let line = format!(
                "data: {}\n\n",
                serde_json::to_string(&chunk).unwrap_or_default()
            );
            if tx.send(Ok(line)).await.is_err() {
                return;
            }
        }

        let _ = result_rx.await;
        let final_chunk = crate::server::openai_types::OpenAICompletionChunkResponse {
            id: completion_id,
            object: "text_completion",
            created,
            model: model_name,
            choices: vec![crate::server::openai_types::OpenAICompletionChunkChoice {
                index: 0,
                text: String::new(),
                finish_reason: Some("stop".into()),
            }],
        };
        let _ = tx
            .send(Ok(format!(
                "data: {}\n\n",
                serde_json::to_string(&final_chunk).unwrap_or_default()
            )))
            .await;
        let _ = tx.send(Ok("data: [DONE]\n\n".into())).await;
    });

    Body::from_stream(ReceiverStream::new(rx))
}

/// Convert a pull progress receiver into an NDJSON streaming body for `/api/pull`.
pub fn ndjson_pull_stream(
    mut progress_rx: mpsc::Receiver<crate::server::ollama_types::PullResponseChunk>,
) -> Body {
    let (tx, rx) = mpsc::channel::<Result<String, std::io::Error>>(32);

    tokio::spawn(async move {
        while let Some(chunk) = progress_rx.recv().await {
            let mut line = serde_json::to_string(&chunk).unwrap_or_default();
            line.push('\n');
            if tx.send(Ok(line)).await.is_err() {
                break;
            }
        }
    });

    Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(rx))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_sse_chat_stream_disconnect_closes_token_channel() {
        let (token_tx, token_rx) = mpsc::unbounded_channel();
        let (_result_tx, result_rx) = oneshot::channel::<GenerationResult>();

        let body = sse_openai_chat_stream(
            "gemma4-26b".into(),
            token_rx,
            None,
            result_rx,
            "chatcmpl-test".into(),
            1234567890,
        );

        // Simulate model emitting `<|channel>thought` tokens (buffered silently)
        token_tx
            .send(GeneratedToken {
                text: "<|channel>thought\nanalyzing project files...".into(),
                token_id: 1,
                tok_per_sec: 12.0,
                is_eog: false,
            })
            .unwrap();

        // Client disconnects (drops HTTP response body) while thought buffering is active
        drop(body);

        // Stream task must detect tx.closed() and drop token_rx promptly
        tokio::time::timeout(Duration::from_millis(250), token_tx.closed())
            .await
            .expect("token_rx should be dropped promptly when client disconnects");
    }

    #[tokio::test]
    async fn test_sse_openai_tool_calls_include_index_and_separate_finish_chunk() {
        let (token_tx, token_rx) = mpsc::unbounded_channel();
        let (result_tx, result_rx) = oneshot::channel::<GenerationResult>();

        let body = sse_openai_chat_stream(
            "qwen3.8-26b".into(),
            token_rx,
            None,
            result_rx,
            "chatcmpl-tool".into(),
            1700000000,
        );

        // Simulate split tokens: prefilled `<think>\n`, thinking mentioning `</function>`,
        // closing `</think>`, optional preamble, and XML `<tool_call><function=...>`
        for tok in [
            "<think>\n",
            "Should call <function=list_directory> on root",
            "</think>\n",
            "Checking root directory.",
            "\n<tool",
            "_call>\n<function=list_directory>\n<parameter=path>\n.\n</parameter>\n</function>\n</tool_call>",
        ] {
            token_tx
                .send(GeneratedToken {
                    text: tok.into(),
                    token_id: 1,
                    tok_per_sec: 25.0,
                    is_eog: false,
                })
                .unwrap();
        }
        drop(token_tx);
        drop(result_tx);

        let bytes = axum::body::to_bytes(body, 64 * 1024).await.unwrap();
        let sse_text = String::from_utf8(bytes.to_vec()).unwrap();

        // The thinking (which mentions `<function=` itself) is reasoning_content ...
        assert!(
            sse_text.contains(
                "\"reasoning_content\":\"Should call <function=list_directory> on root\""
            ),
            "missing reasoning_content: {sse_text}"
        );
        // ... and raw XML tags / thought blocks never leak into the other chunks.
        let non_reasoning: String = sse_text
            .lines()
            .filter(|l| !l.contains("\"reasoning_content\""))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            !sse_text.contains("<think>"),
            "leaked <think> in SSE: {sse_text}"
        );
        assert!(
            !non_reasoning.contains("<tool_call"),
            "leaked <tool_call in SSE: {sse_text}"
        );
        assert!(
            !non_reasoning.contains("<function="),
            "leaked <function= in SSE: {sse_text}"
        );

        // Tool call delta chunk must include `"index":0` and `finish_reason:null`,
        // followed by a separate chunk with `"finish_reason":"tool_calls"`.
        assert!(
            sse_text.contains("\"tool_calls\":[{\"index\":0,"),
            "missing index:0 in delta.tool_calls: {sse_text}"
        );
        assert!(
            sse_text.contains("\"name\":\"list_directory\""),
            "missing function name in delta.tool_calls: {sse_text}"
        );
        assert!(
            sse_text.contains("\"delta\":{},\"finish_reason\":\"tool_calls\""),
            "missing separate finish_reason:tool_calls chunk: {sse_text}"
        );
        assert!(sse_text.ends_with("data: [DONE]\n\n"));
    }

    #[tokio::test]
    async fn test_sse_openai_streams_prefill_progress() {
        let (token_tx, token_rx) = mpsc::unbounded_channel();
        let (progress_tx, progress_rx) = mpsc::unbounded_channel();
        let (result_tx, result_rx) = oneshot::channel::<GenerationResult>();

        let body = sse_openai_chat_stream(
            "qwen4".into(),
            token_rx,
            Some(progress_rx),
            result_rx,
            "chatcmpl-progress".into(),
            1700000000,
        );

        let progress = |phase: &str, done: usize| PrefillProgress {
            phase: phase.into(),
            processed_tokens: done,
            total_tokens: 2048,
            reused_tokens: 0,
            percent: done as f64 / 2048.0 * 100.0,
            tok_per_sec: 512.0,
            elapsed_secs: done as f64 / 512.0,
            eta_secs: (2048 - done) as f64 / 512.0,
        };
        progress_tx.send(progress("prefill", 0)).unwrap();
        progress_tx.send(progress("prefill", 1024)).unwrap();
        progress_tx.send(progress("prefill_done", 2048)).unwrap();
        drop(progress_tx);
        // Let the stream drain progress before the first token arrives.
        tokio::time::sleep(Duration::from_millis(50)).await;
        token_tx
            .send(GeneratedToken {
                text: "Hello".into(),
                token_id: 1,
                tok_per_sec: 40.0,
                is_eog: false,
            })
            .unwrap();
        drop(token_tx);
        drop(result_tx);

        let bytes = axum::body::to_bytes(body, 64 * 1024).await.unwrap();
        let sse = String::from_utf8(bytes.to_vec()).unwrap();

        assert!(
            sse.contains("[Hypura] Prefilling 2048 prompt tokens..."),
            "{sse}"
        );
        assert!(
            sse.contains("[Hypura] Prefill: 1024/2048 tokens (50%, 512.0 tok/s, ETA ~2s)"),
            "{sse}"
        );
        assert!(
            sse.contains("[Hypura] Prefill complete (2048 tokens"),
            "{sse}"
        );
        assert!(
            sse.contains("\"hypura_status\":{\"phase\":\"prefill\",\"processed_tokens\":1024"),
            "{sse}"
        );
        assert!(sse.contains("\"content\":\"Hello\""), "{sse}");
        // Progress precedes generated content.
        assert!(sse.find("Prefill complete").unwrap() < sse.find("\"content\":\"Hello\"").unwrap());
    }

    #[test]
    fn test_chat_stream_filter_holds_back_codefence_and_mistral_think() {
        // Token 1 is "```" followed by "json\n{\"name\":...}" -> must not leak "```"
        let mut f1 = ChatStreamFilter::new();
        assert_eq!(f1.push("```"), None);
        assert_eq!(f1.push("json\n{\"name\":\"ls\",\"arguments\":{}}```"), None);
        assert_eq!(f1.finish(), None);

        // Mistral `[THINK]...[/THINK][TOOL_CALLS]ls[ARGS]{}` split across tokens
        let mut f2 = ChatStreamFilter::new();
        assert_eq!(f2.push("[TH"), None);
        assert_eq!(f2.push("INK]reasoning"), None);
        assert_eq!(f2.push("[/THINK][TOOL_"), None);
        assert_eq!(f2.push("CALLS]ls[ARGS]{}"), None);
        assert_eq!(f2.finish(), None);
        assert_eq!(f2.take_reasoning().as_deref(), Some("reasoning"));
    }

    #[test]
    fn test_chat_stream_filter_streams_thinking_as_reasoning() {
        let mut f = ChatStreamFilter::new();
        assert_eq!(f.push("<think>\nThe user"), None);
        assert_eq!(f.take_reasoning().as_deref(), Some("The user"));
        // A partial close tag is held back until it resolves.
        assert_eq!(f.push(" asks.</thi"), None);
        assert_eq!(f.take_reasoning().as_deref(), Some(" asks."));
        assert_eq!(
            f.push("nk>\n\nParis is the capital."),
            Some("Paris is the capital.".into())
        );
        assert_eq!(f.take_reasoning(), None);
    }

    #[test]
    fn test_chat_stream_filter_trims_blank_lines_after_thinking() {
        // Tokens split as `</think>`, `\n\n`, `391` (qwen4).
        let mut f = ChatStreamFilter::new();
        assert_eq!(f.push("<think>\n17*23=391\n</think>"), None);
        assert_eq!(f.push("\n\n"), None);
        assert_eq!(f.push("391"), Some("391".into()));
        assert_eq!(f.finish(), None);
    }

    #[test]
    fn test_chat_stream_filter_unclosed_thinking_is_not_content() {
        // max_tokens hit mid-thought: nothing may leak into content.
        let mut f = ChatStreamFilter::new();
        assert_eq!(f.push("<think>\nThinking Process:\n1. Analyze"), None);
        assert_eq!(f.finish(), None);
        assert_eq!(
            f.take_reasoning().as_deref(),
            Some("Thinking Process:\n1. Analyze")
        );
    }

    #[test]
    fn test_chat_stream_filter_harmony_private_channel() {
        // muse-glimmer: `to=self<|message|>...<|eom|>` reasoning, then the answer.
        let mut f = ChatStreamFilter::new();
        assert_eq!(f.push("to=self"), None);
        assert_eq!(f.push("<|message|>We need to answer."), None);
        assert_eq!(f.take_reasoning().as_deref(), Some("We need to answer."));
        assert_eq!(f.push("<|eom|><|start|>assistant to=user<|message|>"), None);
        assert_eq!(
            f.push("A GPU is a processor."),
            Some("A GPU is a processor.".into())
        );
        // The end-of-turn marker never reaches content.
        assert_eq!(f.push("<|eot|>"), None);
        assert_eq!(f.finish(), None);
    }

    #[test]
    fn test_chat_stream_filter_emoji_near_tag_holdback() {
        // The tag hold-back checks look at the last N bytes; with emoji (and the
        // invisible U+FE0F variation selector) that offset falls inside a character.
        let mut f = ChatStreamFilter::new();
        assert_eq!(f.push("<think>\nUse emojis (❄️ 🥶"), None);
        assert_eq!(f.take_reasoning().as_deref(), Some("Use emojis (❄️ 🥶"));
        assert_eq!(f.push(" ☀️)</think>\n"), None);
        assert_eq!(f.take_reasoning().as_deref(), Some(" ☀️)"));
        let mut out = String::new();
        for piece in ["| Graz | 2,5 | ❄️", "🔵 Minimum |", "\n| Wien | 3,9 | 🥶 |"] {
            out.push_str(&f.push(piece).unwrap_or_default());
        }
        out.push_str(&f.finish().unwrap_or_default());
        assert_eq!(out, "| Graz | 2,5 | ❄️🔵 Minimum |\n| Wien | 3,9 | 🥶 |");
    }

    #[test]
    fn test_open_thought_close_tag() {
        assert_eq!(
            open_thought_close_tag("<think>\nstill thinking"),
            Some("</think>")
        );
        assert_eq!(
            open_thought_close_tag("<think>\ndone</think>\nAnswer"),
            None
        );
        assert_eq!(
            open_thought_close_tag(" to=self<|message|>plan"),
            Some("<|eom|>")
        );
        assert_eq!(open_thought_close_tag("Plain answer"), None);
    }

    #[test]
    fn test_reasoning_budget_for() {
        use crate::compute::ffi::reasoning_budget_for;
        if std::env::var("HYPURA_REASONING_BUDGET").is_ok() {
            return; // explicit override in the environment
        }
        assert_eq!(reasoning_budget_for(None, 8092), Some(4046));
        assert_eq!(reasoning_budget_for(Some("low"), 8092), Some(1024));
        assert_eq!(reasoning_budget_for(Some("high"), 8092), Some(8092 - 256));
        assert_eq!(reasoning_budget_for(Some("xhigh"), 8092), None);
    }

    #[test]
    fn test_split_reasoning() {
        assert_eq!(
            split_reasoning("<think>\nplan\n</think>\n\nAnswer"),
            (Some("plan".into()), "Answer".into())
        );
        assert_eq!(
            split_reasoning("<think>\nThinking Process: unfinished"),
            (Some("Thinking Process: unfinished".into()), String::new())
        );
        assert_eq!(
            split_reasoning("Plain answer"),
            (None, "Plain answer".into())
        );
    }

    #[tokio::test]
    async fn test_sse_openai_streams_thinking_as_reasoning_content() {
        let (token_tx, token_rx) = mpsc::unbounded_channel();
        let (result_tx, result_rx) = oneshot::channel::<GenerationResult>();
        let body = sse_openai_chat_stream(
            "qwen4".into(),
            token_rx,
            None,
            result_rx,
            "chatcmpl-think".into(),
            1700000000,
        );
        for tok in [
            "<think>\n",
            "Let me think.",
            "</think>\n\n",
            "Final answer.",
        ] {
            token_tx
                .send(GeneratedToken {
                    text: tok.into(),
                    token_id: 1,
                    tok_per_sec: 40.0,
                    is_eog: false,
                })
                .unwrap();
        }
        drop(token_tx);
        drop(result_tx);

        let bytes = axum::body::to_bytes(body, 64 * 1024).await.unwrap();
        let sse = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(
            sse.contains("\"reasoning_content\":\"Let me think.\""),
            "{sse}"
        );
        assert!(sse.contains("\"content\":\"Final answer.\""), "{sse}");
        assert!(
            !sse.contains("<think>") && !sse.contains("</think>"),
            "{sse}"
        );
    }
}
