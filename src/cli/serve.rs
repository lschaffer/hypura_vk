use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use hypura::server::manager::ModelManager;
use hypura::server::registry::ModelRegistry;
use hypura::server::routes::{self, AppState};
use hypura::telemetry::metrics::TelemetryEmitter;

#[allow(clippy::too_many_arguments)]
pub fn run(
    model: Option<&str>,
    host: &str,
    port: u16,
    context: u32,
    models_dir: Option<PathBuf>,
    ollama_dir: Option<PathBuf>,
    idle_timeout_secs: u64,
    kv_quant: Option<String>,
    batch: &str,
) -> anyhow::Result<()> {
    let default_batch = parse_batch(batch)?;
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(run_async(
        model,
        host,
        port,
        context,
        models_dir,
        ollama_dir,
        idle_timeout_secs,
        kv_quant,
        default_batch,
    ))
}

/// `--batch`: "auto" (None) or a prefill batch size.
fn parse_batch(s: &str) -> anyhow::Result<Option<u32>> {
    match s.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => Ok(None),
        v => {
            let n: u32 = v
                .parse()
                .map_err(|_| anyhow::anyhow!("--batch must be \"auto\" or a number, got {s:?}"))?;
            anyhow::ensure!(
                (32..=8192).contains(&n),
                "--batch must be between 32 and 8192"
            );
            Ok(Some(n))
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_async(
    model: Option<&str>,
    host: &str,
    port: u16,
    context: u32,
    models_dir: Option<PathBuf>,
    ollama_dir: Option<PathBuf>,
    idle_timeout_secs: u64,
    kv_quant: Option<String>,
    default_batch: Option<u32>,
) -> anyhow::Result<()> {
    let parsed_kv = kv_quant
        .as_deref()
        .and_then(|s| match s.to_ascii_lowercase().as_str() {
            "q8_0" | "q8" => Some(hypura::scheduler::types::KvQuantization::Q8_0),
            "q4_0" | "q4" => Some(hypura::scheduler::types::KvQuantization::Q4_0),
            _ => None,
        });
    // llama.cpp's own log also feeds the web dashboard's live log.
    hypura::telemetry::logbuf::install_llama_log_forwarding();

    let registry = ModelRegistry::new(models_dir, ollama_dir);
    let manager = ModelManager::new(registry, context, model, parsed_kv, default_batch)?;
    let telemetry = Arc::new(TelemetryEmitter::new(256));

    let state = Arc::new(AppState {
        manager: Arc::new(std::sync::Mutex::new(manager)),
        telemetry,
        idle_timeout_secs: Arc::new(AtomicU64::new(idle_timeout_secs)),
    });

    // Idle unloading; the timeout can change at runtime (dashboard settings).
    let state_clone = state.clone();
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(std::time::Duration::from_secs(10));
        loop {
            interval.tick().await;
            let secs = state_clone.idle_timeout_secs.load(Ordering::Relaxed);
            if secs > 0 {
                let mut mgr = state_clone.manager.lock().unwrap();
                mgr.maybe_unload_idle(std::time::Duration::from_secs(secs));
            }
        }
    });

    let app = routes::router(state.clone());
    let bind_addr = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&bind_addr).await?;

    println!();
    println!("Hypura Server running in dynamic multi-model mode");
    println!("  Endpoint: http://{bind_addr}");
    println!("  Ollama-compatible API: /api/tags, /api/show, /api/chat, /api/generate");
    println!("  OpenAI-compatible API: /v1/models, /v1/chat/completions, /v1/completions");
    println!("  Web dashboard: http://{bind_addr}/dashboard");
    if idle_timeout_secs > 0 {
        println!(
            "  Idle memory timeout: {}s (auto-unloads from VRAM when inactive)",
            idle_timeout_secs
        );
    }
    if let Some(kv) = parsed_kv {
        println!("  KV cache quantization: {:?}", kv);
    }

    let count = {
        let mgr = state.manager.lock().unwrap();
        mgr.registry.models.len()
    };
    println!("  Discovered {count} models (Local + Ollama).");
    if let Some(m) = model {
        println!("  Pre-warmed model: {m}");
    }
    println!();

    axum::serve(listener, app).await?;
    Ok(())
}
