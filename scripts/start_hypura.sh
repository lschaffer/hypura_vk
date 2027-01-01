#!/usr/bin/env bash
# Start/stop the Hypura server on a GPU pod (RunPod, Vast.ai, ...).
# Expects the `hypura` binary next to this script (e.g. /workspace/bin/).
#
#   ./start_hypura.sh                 start, no model preloaded (loads on first request)
#   ./start_hypura.sh start muse      start and preload muse-glimmer 30B
#   ./start_hypura.sh start qwen4     start and preload qwen4 35B-A3B
#   ./start_hypura.sh stop | restart [model] | status | log
#
# Environment overrides: CTX (default 65536), HYPURA_PORT (6000), HYPURA_HOST (127.0.0.1),
# KV_QUANT (f16|q8_0|q4_0, default: auto), BATCH (prefill batch, default: auto),
# IDLE_TIMEOUT (seconds, default 0 = never unload),
# MODELS_DIR (default /workspace/models).
#
# The server binds to 127.0.0.1: reach it from your PC through the SSH tunnel
#   ssh root@<pod-ip> -p <port> -i ~/.ssh/id_ed25519 -L 6000:127.0.0.1:6000
# then open http://127.0.0.1:6000/dashboard
set -euo pipefail

BIN_DIR="$(cd "$(dirname "$0")" && pwd)"
HYPURA="$BIN_DIR/hypura"
CTX="${CTX:-65536}"
# Own names: container templates may set generic HOST/PORT for other services.
PORT="${HYPURA_PORT:-6000}"
HOST="${HYPURA_HOST:-127.0.0.1}"
IDLE_TIMEOUT="${IDLE_TIMEOUT:-0}"
MODELS_DIR="${MODELS_DIR:-/workspace/models}"
LOG_DIR=/workspace/logs
LOG="$LOG_DIR/hypura-serve.log"
PID_FILE="$LOG_DIR/hypura-serve.pid"

# Model aliases -> GGUF path. A local copy under /root/models is preferred
# (container disk, read faster than the /workspace network volume).
model_path() {
    local name file
    case "$1" in
        muse)  name="muse-glimmer-1.5-30b" ;;
        qwen4) name="qwen4-35b-a3b" ;;
        *)     echo "$1"; return ;;   # anything else: a path or model name as-is
    esac
    file="$name.gguf"
    for p in "/root/models/$file" "$MODELS_DIR/$name/$file"; do
        if [ -f "$p" ]; then echo "$p"; return; fi
    done
    if [ -f "$MODELS_DIR/$name/$file.part" ]; then
        echo "ERROR: $1 is still downloading ($MODELS_DIR/$name/$file.part)" >&2
    else
        echo "ERROR: $1 not found (pull it: HYPURA_MODELS_DIR=$MODELS_DIR $HYPURA pull ...)" >&2
    fi
    exit 1
}

is_running() {
    [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null
}

start() {
    if is_running; then
        echo "already running (pid $(cat "$PID_FILE")), use: $0 restart [model]"
        exit 0
    fi
    [ -x "$HYPURA" ] || { echo "ERROR: $HYPURA not found"; exit 1; }
    mkdir -p "$LOG_DIR"

    local args=(serve --host "$HOST" --port "$PORT" --context "$CTX"
                --idle-timeout "$IDLE_TIMEOUT" --models-dir "$MODELS_DIR")
    [ -n "${KV_QUANT:-}" ] && args+=(--kv-quant "$KV_QUANT")
    [ -n "${BATCH:-}" ] && args+=(--batch "$BATCH")
    if [ -n "${1:-}" ]; then
        args+=("$(model_path "$1")")
    fi

    echo "--- $(date '+%F %T') starting: $HYPURA ${args[*]}" >> "$LOG"
    NO_COLOR=1 nohup "$HYPURA" "${args[@]}" >> "$LOG" 2>&1 &
    echo $! > "$PID_FILE"
    echo "started pid $(cat "$PID_FILE"), ctx=$CTX, log: $LOG"

    # Preloading a model can take a minute; wait until the API answers.
    printf "waiting for http://$HOST:$PORT "
    for _ in $(seq 1 300); do
        if curl -sf -m 5 "http://$HOST:$PORT/api/version" >/dev/null; then
            echo " up"
            status
            return
        fi
        if ! is_running; then
            echo " FAILED, last log lines:"
            tail -20 "$LOG"
            exit 1
        fi
        printf "."
        sleep 1
    done
    echo " still not answering after 5 min, check: $0 log"
}

stop() {
    if is_running; then
        kill "$(cat "$PID_FILE")"
        for _ in $(seq 1 20); do is_running || break; sleep 0.5; done
        is_running && kill -9 "$(cat "$PID_FILE")"
        echo "stopped"
    else
        echo "not running"
    fi
    rm -f "$PID_FILE"
}

status() {
    if is_running; then
        echo "running (pid $(cat "$PID_FILE")) on http://$HOST:$PORT  (dashboard: /dashboard)"
        local json
        json=$(curl -sf -m 10 "http://$HOST:$PORT/api/hypura/status" || true)
        if [ -z "$json" ]; then
            echo "  status endpoint not answering (server busy, e.g. loading a model?)"
            echo "  last log line: $(grep -a 'hypura::' "$LOG" | tail -1 | cut -c1-160)"
            return
        fi
        printf '%s' "$json" | python3 -c "$(cat <<'PY'
import json, sys
s = json.load(sys.stdin)
gb = lambda b: "%.1f GB" % ((b or 0) / 2**30)
print("  model:   %s" % (s.get('loaded_model') or "(none, loads on first request)"))
print("  context: %s  mode: %s  gpu layers: %s"
      % (s.get('context_size'), s.get('inference_mode'), s.get('n_gpu_layers')))
print("  tiers:   GPU %s | RAM %s | NVMe %s"
      % (gb(s.get('gpu_bytes')), gb(s.get('ram_bytes')), gb(s.get('nvme_bytes'))))
print("  last:    %.1f tok/s gen, %.1f tok/s prefill"
      % (s.get('last_tok_per_sec') or 0, s.get('last_prefill_tok_per_sec') or 0))
p = s.get('prefill_progress')
if p:
    print("  now:     prefill %d/%d (%.0f%%), ETA %.0fs"
          % (p['processed_tokens'], p['total_tokens'], p['percent'], p['eta_secs']))
g = s.get('generation_progress')
if g:
    print("  now:     generating, %d tokens at %.1f tok/s" % (g['tokens_generated'], g['tok_per_sec']))
PY
)" 2>/dev/null || echo "  (unexpected status response)"
    else
        echo "not running"
    fi
}

case "${1:-start}" in
    start)   shift || true; start "${1:-}" ;;
    stop)    stop ;;
    restart) shift; stop; start "${1:-}" ;;
    status)  status ;;
    log)     tail -n 50 -f "$LOG" ;;
    muse|qwen4|*.gguf) start "$1" ;;
    *) sed -n '2,15p' "$0"; exit 1 ;;
esac
