# Behaviour Baseline (task 0.5)

Reference for the CLI / API contract checks in tasks 6.3 and 6.4.

## Provenance

The pre-port snapshot (`f405750`, tag `pre-vulkan-port`, v0.2.0) can't be
built on Windows, so this baseline was captured from the ported build
(`hypura.exe` at `cacd1f4`, Windows 11, 2026-12-22). This is equivalent
because the files that define the contract are **byte-identical** to the
baseline commit:

```sh
git diff --stat pre-vulkan-port HEAD -- \
  src/main.rs src/server/routes.rs src/server/ollama_types.rs src/server/openai_types.rs
# (no output)
```

Since then, the only change to these files is the task 6.2 clippy pass,
which touched two expressions in `routes.rs` without changing behaviour
(`unwrap_or_else(|_| …)` → `unwrap_or(…)` for the tool-call `arguments`
fallback; `map_or(false, …)` → `is_some_and(…)` for `tool_choice: "none"`).
Re-check the diff before trusting this file after further changes.

## CLI (`--help` snapshots)

Captured with `NO_COLOR=1` into [`help/`](help/): `hypura.txt` (top level)
plus one file per subcommand. When diffing on Linux, normalize the binary
name (`hypura.exe` → `hypura` in the `Usage:` lines).

| Subcommand | Snapshot |
|---|---|
| `profile` | [help/profile.txt](help/profile.txt) |
| `estimate` | [help/estimate.txt](help/estimate.txt) |
| `list` | [help/list.txt](help/list.txt) |
| `pull` | [help/pull.txt](help/pull.txt) |
| `rm` | [help/rm.txt](help/rm.txt) |
| `ps` | [help/ps.txt](help/ps.txt) |
| `run` | [help/run.txt](help/run.txt) |
| `serve` | [help/serve.txt](help/serve.txt) |
| `bench` | [help/bench.txt](help/bench.txt) |
| `inspect` | [help/inspect.txt](help/inspect.txt) |
| `iobench` | [help/iobench.txt](help/iobench.txt) |
| `optimize` | [help/optimize.txt](help/optimize.txt) |

That makes 12 subcommands; the task text said 11 and missed one.

Known wording issue kept for contract stability: `serve --idle-timeout`
help still says "free unified memory".

## HTTP endpoints

From `src/server/routes.rs`:

| Method | Path | Notes |
|---|---|---|
| GET | `/` | health |
| GET | `/api/version` | |
| GET | `/api/tags` | Ollama model list |
| GET | `/api/ps` | loaded models |
| POST | `/api/show` | |
| POST | `/api/generate` | Ollama, NDJSON stream or single JSON |
| POST | `/api/chat` | Ollama, NDJSON stream or single JSON |
| POST | `/api/pull` | NDJSON progress stream |
| DELETE | `/api/delete` | |
| GET | `/v1/models`, `/models` | OpenAI model list (alias pair) |
| POST | `/v1/chat/completions`, `/chat/completions` | OpenAI, SSE when `stream: true` |
| POST | `/v1/completions`, `/completions` | OpenAI, SSE when `stream: true` |

That makes 12 distinct handlers on 15 paths. The "9 endpoints" in tasks 6.3
counts the Ollama `/api/*` group only.

## Sample responses

Captured against `hypura serve --port 18080`. Model lists depend on the
machine: the registry also scans the current directory (up to depth 4) when
it isn't `$HOME` or a filesystem root, so running from the repo picks up
`vendor/llama.cpp/models/ggml-vocab-*.gguf`. Lists below are trimmed to one
entry.

`GET /` → 200
```json
{"status":"ok"}
```

`GET /api/version` → 200
```json
{"version":"0.2.0"}
```

`GET /api/tags` → 200
```json
{"models":[{"name":"gemma4-12b","model":"gemma4-12b","size":7381383680,
  "details":{"format":"gguf","family":"gemma4","parameter_size":"11.9B","quantization_level":"Q4K"}}]}
```

`GET /api/ps` → 200 (nothing loaded)
```json
{"models":[]}
```

`GET /v1/models` (and `/models`) → 200; `created` is the request time
```json
{"object":"list","data":[{"id":"gemma4-12b","object":"model","created":1797928041,"owned_by":"hypura"}]}
```

Error shapes (unknown model `nonexistent`):

| Request | Status | Body |
|---|---|---|
| `POST /api/show` | 404 | `{"error":"model 'nonexistent' not found"}` |
| `DELETE /api/delete` | 404 | `{"error":"Model 'nonexistent' not found"}` |
| `POST /api/generate` | 400 | `{"error":"Model 'nonexistent' not found. Run 'hypura list' to see available models."}` |
| `POST /v1/chat/completions` | 400 | `{"error":{"code":"model_not_found","message":"Model 'nonexistent' not found. Run 'hypura list' to see available models.","type":"invalid_request_error"}}` |

Note: these error messages differ in capitalisation and status code (404 vs 400) for
the same condition. That's baseline behaviour, recorded as-is and not fixed.

## `hardware_profile.json` schema

Path: `~/.hypura/hardware_profile.json` (`%USERPROFILE%\.hypura\` on
Windows). Example from this machine:

```json
{
  "profile_version": 1,
  "timestamp": "2026-12-20T09:30:53.199584700Z",
  "system": { "os": "windows 11 (26300)", "arch": "x86_64",
              "machine_model": "LENOVO 20N80029GE", "total_cores": 8 },
  "memory": { "total_bytes": 51345068032, "available_bytes": 21381361664,
              "bandwidth_bytes_per_sec": 15493374887, "is_unified": false },
  "gpu": { "name": "Radeon (TM) RX 550X", "vram_bytes": 2147483648,
           "bandwidth_bytes_per_sec": 100000000000, "fp16_tflops": 2.6,
           "backend": "Vulkan", "is_integrated": false },
  "storage": [ { "device_path": "Windows", "mount_point": "C:\\",
                 "device_type": "NvmePcie", "capacity_bytes": 998343438336,
                 "free_bytes": 135105986560,
                 "sequential_read": { "points": [[4096, 66677378], "…"],
                                      "peak_sequential": 1460816784 },
                 "random_read_iops": 8826, "pcie_gen": null, "wear_level": null } ],
  "cpu": { "model_name": "Intel(R) Core(TM) i7-8565U CPU @ 1.80GHz",
           "cores_performance": 8, "cores_efficiency": 0, "has_amx": false,
           "has_neon": false, "has_avx512": false, "has_avx2": true,
           "int8_gflops": 3.0 }
}
```

`gpu` is `null` when no Vulkan device is found.

### Intentional schema changes vs `pre-vulkan-port`

| Change | Compatibility |
|---|---|
| `profile_version` added (`u32`, `#[serde(default)]`) | Old files load as 0 → treated as stale → re-profiled |
| `gpu.is_integrated` added (`bool`, `#[serde(default)]`) | Old files load as `false` |
| `gpu.backend`: the pre-port GPU variant removed, `"Vulkan"` added (`Cuda`, `Rocm`, `None` unchanged) | Old pre-port-backend files fail to parse → ignored with a warning → re-profiled |
| `cpu.has_amx` always `false`, `cpu.cores_efficiency` always 0 | Field set unchanged |
