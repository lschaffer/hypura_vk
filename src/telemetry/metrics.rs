use std::sync::Mutex;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

use crate::scheduler::types::StorageTier;

/// Real-time telemetry events emitted during inference.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TelemetryEvent {
    TokenGenerated {
        tok_per_sec: f64,
        token: String,
    },
    PrefetchStatus {
        hit_rate: f64,
        nvme_mbps: f64,
    },
    KvCacheUpdate {
        hot_tokens: u32,
        warm_tokens: u32,
    },
    LayerComputed {
        layer_idx: u32,
        tier: StorageTier,
        duration_us: u64,
    },
    TierRead {
        tier: StorageTier,
        bytes: u64,
        latency_us: u64,
    },
}

/// Phase of the request currently being served.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestPhase {
    #[default]
    Idle,
    Prefill,
    Generating,
}

/// Live progress of the in-flight request, for the dashboard. Kept outside the
/// model manager lock so `/api/hypura/status` can read it mid-request.
#[derive(Debug, Clone, Default)]
pub struct RequestProgress {
    pub phase: RequestPhase,
    pub prefill_done: u32,
    pub prefill_total: u32,
    pub reused_tokens: u32,
    pub tokens_generated: u32,
    pub started: Option<Instant>,
    pub generation_started: Option<Instant>,
}

impl RequestProgress {
    /// `prefill_progress` for `/api/hypura/status`, in upstream's shape;
    /// `null` unless a prefill is running.
    pub fn prefill_json(&self) -> serde_json::Value {
        let (RequestPhase::Prefill, Some(started)) = (self.phase, self.started) else {
            return serde_json::Value::Null;
        };
        let elapsed = started.elapsed().as_secs_f64();
        let done = self.prefill_done as f64;
        let total = self.prefill_total as f64;
        let tok_per_sec = if elapsed > 0.0 { done / elapsed } else { 0.0 };
        let eta = if tok_per_sec > 0.0 {
            (total - done).max(0.0) / tok_per_sec
        } else {
            0.0
        };
        serde_json::json!({
            "phase": "prefill",
            "processed_tokens": self.prefill_done,
            "total_tokens": self.prefill_total,
            "reused_tokens": self.reused_tokens,
            "percent": if total > 0.0 { done / total * 100.0 } else { 0.0 },
            "tok_per_sec": tok_per_sec,
            "elapsed_secs": elapsed,
            "eta_secs": eta,
        })
    }

    /// `generation_progress` for `/api/hypura/status`; `null` unless decoding.
    pub fn generation_json(&self) -> serde_json::Value {
        let (RequestPhase::Generating, Some(started)) = (self.phase, self.generation_started)
        else {
            return serde_json::Value::Null;
        };
        let elapsed = started.elapsed().as_secs_f64();
        serde_json::json!({
            "tokens_generated": self.tokens_generated,
            "tok_per_sec": if elapsed > 0.0 { self.tokens_generated as f64 / elapsed } else { 0.0 },
            "elapsed_secs": elapsed,
        })
    }
}

/// Emitter for telemetry events. Subscribers receive events via broadcast channel.
pub struct TelemetryEmitter {
    tx: broadcast::Sender<TelemetryEvent>,
    progress: Mutex<RequestProgress>,
}

/// Resets the progress to idle when the request ends, however it ends.
pub struct ProgressGuard<'a>(&'a TelemetryEmitter);

impl Drop for ProgressGuard<'_> {
    fn drop(&mut self) {
        *self.0.lock_progress() = RequestProgress::default();
    }
}

impl TelemetryEmitter {
    pub fn new(capacity: usize) -> Self {
        let (tx, _) = broadcast::channel(capacity);
        Self {
            tx,
            progress: Mutex::new(RequestProgress::default()),
        }
    }

    fn lock_progress(&self) -> std::sync::MutexGuard<'_, RequestProgress> {
        self.progress.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Mark a request as started: prefill of `prefill_total` new tokens after
    /// `reused_tokens` cached prefix tokens.
    pub fn begin_request(&self, prefill_total: u32, reused_tokens: u32) -> ProgressGuard<'_> {
        *self.lock_progress() = RequestProgress {
            phase: RequestPhase::Prefill,
            prefill_total,
            reused_tokens,
            started: Some(Instant::now()),
            ..Default::default()
        };
        ProgressGuard(self)
    }

    pub fn set_prefill_done(&self, done: u32) {
        self.lock_progress().prefill_done = done;
    }

    pub fn set_generated(&self, tokens: u32) {
        let mut p = self.lock_progress();
        if p.phase != RequestPhase::Generating {
            p.phase = RequestPhase::Generating;
            p.generation_started = Some(Instant::now());
        }
        p.tokens_generated = tokens;
    }

    pub fn progress(&self) -> RequestProgress {
        self.lock_progress().clone()
    }

    pub fn emit(&self, event: TelemetryEvent) {
        // Ignore errors (no subscribers)
        let _ = self.tx.send(event);
    }

    pub fn subscribe(&self) -> broadcast::Receiver<TelemetryEvent> {
        self.tx.subscribe()
    }
}

/// Aggregated telemetry for API responses.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetrySummary {
    pub tokens_per_second: f64,
    pub gpu_bandwidth_utilization: f64,
    pub ram_bandwidth_utilization: f64,
    pub nvme_read_mbps: f64,
    pub prefetch_hit_rate: f64,
    pub kv_cache_hot_tokens: u32,
    pub kv_cache_warm_tokens: u32,
}
