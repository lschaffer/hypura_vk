```
 _   _
| | | |_   _ _ __  _   _ _ __ __ _
| |_| | | | | '_ \| | | | '__/ _` |
|  _  | |_| | |_) | |_| | | | (_| |
|_| |_|\__, | .__/ \__,_|_|  \__,_|
       |___/|_|
   Run models too big for your GPU's memory
```

Hypura is a storage-tier-aware LLM inference scheduler for Windows and Linux.
It places model tensors across GPU (Vulkan or CUDA), RAM, and NVMe tiers based on access
patterns, bandwidth costs, and hardware capabilities — enabling models
that exceed physical memory to run without crashing the system.

Run a 31 GB Mixtral 8x7B on a 32 GB machine at 2.2 tok/s. A 40 GB Llama 70B at 0.3 tok/s. Vanilla llama.cpp crashes on both.

> **[⬇ Download for Windows (x64) — MSIX installer or portable zip](https://github.com/lschaffer/hypura_vk/releases/latest)** &nbsp;|&nbsp; macOS: **[`lschaffer/hypura`](https://github.com/lschaffer/hypura/releases/latest)** &nbsp;|&nbsp; Linux: [build from source](#linux)

## Download (Windows)

Each [release](https://github.com/lschaffer/hypura_vk/releases/latest) contains:

| File | What it is |
|---|---|
| `Hypura-<version>-Windows-x64.msix` | Installer: tray app + engine (`hypura.exe`), Start-menu entry, `hypura` command in every terminal |
| `Hypura-<version>.cer` | Certificate the MSIX is signed with (self-signed) |
| `Install-Hypura.ps1` | Trusts the certificate (one admin prompt) and installs the MSIX |
| `Hypura-<version>-Windows-x64.zip` | Portable alternative: unzip anywhere and run `HypuraTray.exe` |

**Install (MSIX):** download the `.msix`, `.cer` and `Install-Hypura.ps1` into one folder, then

```powershell
powershell -ExecutionPolicy Bypass -File .\Install-Hypura.ps1
```

The MSIX is signed with a self-signed certificate, so Windows needs to trust
it once (the script imports it into *Local Machine → Trusted People*). The zip
needs no installation or certificate. Both include the .NET runtime and the
Visual C++ runtime; you only need a GPU driver with Vulkan (current NVIDIA,
AMD and Intel drivers). The tray starts the server on `http://127.0.0.1:8700`
(OpenAI API at `/v1`, web dashboard at `/dashboard`).

**NVIDIA CUDA:** the downloads are the Vulkan build, which runs on NVIDIA, AMD
and Intel GPUs. A CUDA build is not shipped; build it from source with
`HYPURA_GPU_BACKEND=cuda` (tested on Linux — see [CUDA backend](#cuda-backend-nvidia)).

Building the release yourself: `.\packaging\windows\build_windows_release.ps1`
(needs the Windows SDK, the .NET 10 SDK and the Rust/Vulkan toolchain from
[Install → Windows](#windows)).

## Why does this matter?

Consumer hardware (Windows desktops, Linux workstations) ships with fast NVMe
storage, but limited VRAM and RAM capacity. A 32 GB machine cannot naively load
a 40 GB model — the OS will swap-thrash until the OOM killer intervenes.

Hypura solves this by understanding the model architecture:

- **Norms and embeddings** are tiny but accessed every token — pinned to GPU
- **MoE expert routing** exploits sparsity — only 2 of 8 experts fire per token.
  Router interception identifies selected experts in the eval callback, then loads
  only the needed expert strides from NVMe (75% I/O reduction). A neuron cache tracks
  loaded expert slices across tokens, achieving 99.5% hit rate from temporal locality.
  Co-activation tracking predicts which experts will fire next for speculative prefetch.
- **Dense FFN weights** (gate, up, down — ~60% of model size) stream from NVMe through
  a dynamically-sized pool buffer while attention + norms stay GPU-resident. Prefetch
  lookahead depth scales automatically with available memory.

The result: models that would crash your machine under naive mmap become runnable.
Models that fit in memory run at full Vulkan GPU speed with zero overhead.

## How it works

Hypura reads the GGUF file, profiles your hardware (GPU working set, RAM, NVMe bandwidth),
and solves a placement optimization that assigns every tensor to a tier:

- **GPU (Vulkan)** — Attention layers, norms, embeddings. Fastest access, limited by device-local VRAM.
- **RAM** — Overflow layers that don't fit in the GPU working set. Accessed via mmap.
- **NVMe** — Remaining layers loaded on-demand via uncached positional reads (`FILE_FLAG_NO_BUFFERING` on Windows, `pread` + `POSIX_FADV_DONTNEED` on Linux), prefetched ahead of the forward pass.

Hypura selects the best inference mode automatically based on model size, architecture, and available memory:

- **Full-resident** — Model fits in GPU+RAM. No NVMe I/O. Full Vulkan speed.
- **Expert-streaming** — For MoE models (Mixtral). Only non-expert tensors (~1 GB) stay on GPU. Expert tensors stream from NVMe through a pool buffer on demand, with a neuron cache (99.5% hit rate) that eliminates most I/O after warmup.
- **Dense FFN-streaming** — For dense models too large for GPU (Llama 70B). Attention + norms stay on GPU (~8 GB). FFN tensors (~32 GB) stream from NVMe through a dynamically-sized pool buffer, with scaled prefetch lookahead.

Pool buffer size, prefetch depth, and memory budgets are computed automatically from your hardware profile — no manual tuning needed.

## Performance

Reference benchmarks on **M1 Max, 32 GB unified memory, ~5.1 GB/s NVMe sequential read** (pre-port Metal build). Windows/Linux results (Vulkan / CUDA) follow below; see [CHANGELOG.md](CHANGELOG.md) for details.

| Model | Size | GPU | NVMe | Mode | Hypura | llama.cpp | Notes |
|---|---|---|---|---|---|---|---|
| Qwen 2.5 14B Q4_K_M | 8.4 GB | 8.4 GB | — | full-resident | **21 tok/s** | ~21 tok/s | Fits in GPU; no overhead |
| Mixtral 8x7B Q5_K_M | 30.9 GB | 1.1 GB | 29.8 GB | expert-streaming | **2.2 tok/s** | **OOM** | All layers on GPU; 99.5% cache hit rate |
| Llama 3.3 70B Q4_K_M | 39.6 GB | 7.8 GB | 31.8 GB | dense-FFN-streaming | **0.3 tok/s** | **OOM** | All layers on GPU; dynamic 24-slot pool, 7-layer prefetch |

### Linux + CUDA (RunPod, RTX PRO 6000 Blackwell MIG 1g.24gb)

Rented GPU pod: one 24 GB MIG slice of an RTX PRO 6000 Blackwell (~¼ of the
card's memory bandwidth), 28 GB RAM / 6 vCPU container, CUDA 13.2 build
(`HYPURA_GPU_BACKEND=cuda`), 64K context.

| Model | Size | GPU | RAM | Mode | Generation | Prefill | Notes |
|---|---|---|---|---|---|---|---|
| Qwen 4 35B-A3B Q4_K_M | 33.6 GB | 19.7 GB | 13.4 GB | sparse MoE mmap | **88–90 tok/s** | **~2,800–3,200 tok/s** | All 42 layers on GPU; per-layer embedding tables stay in RAM |
| muse-glimmer 1.5 30B | 15.7 GB | 15.7 GB | — | full-resident | **~24 tok/s** | — | Dense; uses its own GGUF chat template |

![CumulusAI (Windows) generating an HTML station report with Qwen 4 35B-A3B served by Hypura on a RunPod CUDA pod; Hypura web dashboard on the right](docs/images/hypura_vk_qwen4_runpod_24g_cuda.png)

*CumulusAI (Windows) calls tools and renders a station-status report with Qwen 4 35B-A3B running in Hypura on the pod (reached through an SSH tunnel); right: Hypura's web dashboard.*

### Linux + CUDA (SimplePod, RTX 5090 32 GB)

Rented VPS: RTX 5090 32 GB, 48 cores, 84 GB RAM, Ubuntu 24.04, CUDA build,
default settings (auto prefill batch, auto thread counts). MoE models larger
than VRAM keep all layers on the GPU and only the routed experts of the first
layers in RAM; the "before" numbers are the previous whole-layer split.

| Model | Size | GPU | RAM | Context | Generation | Prefill | Notes |
|---|---|---|---|---|---|---|---|
| Qwen 4 35B-A3B Q4_K_M | 33.6 GB | 19.7 GB | 13.4 GB | 64K | **231 tok/s** | **11,100–13,700 tok/s** | Fully on GPU; auto batch 2048 (was 8,200–9,600 tok/s at 512) |
| Qwen 4 35B-A3B Q4_K_M | 33.6 GB | 19.7 GB | 13.4 GB | 256K | **166 tok/s** | **11,100 tok/s** | 154K-token prompt prefilled in 14 s; auto batch 1024 |
| Qwen 4 35B-A3B Q4_K_M (Vulkan) | 33.6 GB | 19.7 GB | 13.4 GB | 64K | **148 tok/s** | **8,100–8,400 tok/s** | Vulkan build, batch 4096 |
| Mistral 5 Nano 95B-A7B Q4_K_M | 53.0 GB | 26 GB | 22 GB | 32K | **36–37 tok/s** (before 15.9) | **1,700–1,740 tok/s** (before 154–170) | Experts of 20/41 layers in RAM; prefill streams them to the GPU |
| Mistral 5 Nano 95B-A7B Q4_K_M (Vulkan) | 53.0 GB | 26 GB | 22 GB | 32K | **28.6 tok/s** | **~300 tok/s** | Vulkan build; GPU prefill off by default (see below) |
| Qwen3.8-Flash-Next 125B-A6B Q4_K_M | 119 GB | 30.5 GB | ~89 GB (mmap) | 16K | **20.3 tok/s** (before 12.5) | — | Experts of 32/48 layers in RAM; short prompt, measured before GPU prefill |

Decode threads are capped at 8 when experts run on the CPU: every RAM-expert
layer is a GPU↔CPU hand-off that synchronises all threads (125B: 48 threads
4.3, 24: 9.5, 12: 15.9, 8: 20.6 tok/s). Prefill keeps every core, and on CUDA
streams the RAM experts to the GPU in 2048-token micro-batches. On Vulkan that
also slows decode (27.9 → 17.8 tok/s), so there it is opt-in
(`HYPURA_OP_OFFLOAD=1`, prefill 291 → 780 tok/s).

Multi-turn agent chats reuse the cached prompt prefix even when the context
grows, so follow-up turns only prefill the new tokens. A 3-turn chat growing
from 23K to 38K tokens takes 33 s on Mistral 5 Nano (131 s before).

Real agent run (CumulusAI weather-station report through the SSH tunnel,
Mistral 5 Nano, 128K context): two tool calls, then an HTML report.

| Turn | Before | After |
|---|---|---|
| 1: 35–37K-token prompt | 111 s prefill, 341 tok at 38.8 tok/s | 32 s prefill, 935 tok at 36.5 tok/s |
| 2: tool result (+45–77 tokens) | 0.3 s prefill (cache hit) | 1.0 s prefill (cache hit) |
| 3: report (43–45K-token prompt) | 135 s prefill (cache lost), 5,117 tok at 38.8 tok/s | 6.7 s prefill (only 7,924 new tokens), 1,042 tok at 36.7 tok/s |
| Server time | **~392 s** | **~100 s** |

**Key takeaway:** For models that fit in memory, Hypura adds zero overhead. For models that don't fit, Hypura is the difference between "runs" and "crashes." Expert-streaming on Mixtral achieves usable interactive speeds by keeping only non-expert tensors on GPU and exploiting MoE sparsity (only 2/8 experts fire per token). Dense FFN-streaming extends this to non-MoE models like Llama 70B. Pool sizes and prefetch depth scale automatically with available memory.

## 🎬 Real-World Agent Demos & Workflows

Hypura has been verified in production agentic workflows (retrieving and analyzing live weather station telemetry and executing multi-turn tool calls):

- 📺 **[Local AI Agent Builds Station Reports | Qwen 4 35B on 24GB CUDA GPU | Hypura](https://youtu.be/9K1WtFl19i4)** — The CumulusAI agent app (Windows) uses Qwen 4 35B-A3B on a rented RTX PRO 6000 MIG 24 GB slice (CUDA) to find the lowest temperature and build last-update statistics as HTML reports.
- 📺 **[CumulusAI + Hypura: Gemma 4 26B Checks Datalogger Flash Space](https://youtu.be/6BRQYrkONqg)** — Live diagnostic check of remote meteorological station storage via cloud API.
- 📺 **[CumulusAI + Hypura: Run an Oversized Qwen 3.8 27B on Mac mini M4 Pro](https://youtu.be/brzBlL2LutQ)** — Multi-station telemetry queries, temperature filtering, reasoning, and chart formatting on 24GB Unified RAM.
- 📺 **[Tealkit + Hypura: Cross-Platform Native Agent Workflow](https://youtu.be/i28xrFum3KM)** — Windows 11 client orchestrating multi-step agent actions over LAN to a Hypura inference server.

See **[docs/REAL_WORLD_TESTS.md](docs/REAL_WORLD_TESTS.md)** for detailed model evaluations and agent benchmarks.

## Install

Hypura builds from source with Cargo. You'll need Rust 1.75+ and CMake (for the vendored llama.cpp). The default GPU backend is **Vulkan** on every platform; NVIDIA machines can build with **CUDA** instead (see [CUDA backend](#cuda-backend-nvidia)).

### Windows

- **Visual Studio 2022 Build Tools** (MSVC v143 + Windows SDK)
- **CMake** ≥ 3.14
- **LLVM** (provides `libclang` for bindgen)
- **LunarG Vulkan SDK** (set `VULKAN_SDK`; provides `vulkan-1.lib` and the Vulkan runtime loader)
- A Vulkan-capable GPU driver (NVIDIA/AMD/Intel)

```powershell
git clone --recurse-submodules https://github.com/lschaffer/hypura_vk.git
cd hypura_vk
cargo build --release
```

The binary is at `target\release\hypura.exe`.

### Linux

- C/C++ toolchain (gcc or clang, C++17)
- CMake ≥ 3.14
- `libclang` (for bindgen)
- `libvulkan-dev` + an installed Vulkan driver (Mesa/NVIDIA), and `pkg-config`
- `glslc` (Vulkan shader compiler) and `spirv-headers`

On Ubuntu 24.04:

```sh
sudo apt-get install build-essential cmake ninja-build pkg-config libclang-dev \
    libvulkan-dev glslc spirv-headers vulkan-tools
```

```sh
git clone --recurse-submodules https://github.com/lschaffer/hypura_vk.git
cd hypura_vk
cargo build --release
```

The binary is at `target/release/hypura`.

### CUDA backend (NVIDIA)

Vulkan is the default GPU backend. On NVIDIA machines where Vulkan is
unavailable or slower — headless containers, MIG slices — build with CUDA
instead (needs the CUDA toolkit; `vulkan` packages are then not required):

```sh
HYPURA_GPU_BACKEND=cuda cargo build --release
```

By default this compiles kernels only for the GPU present at build time; set
e.g. `CMAKE_CUDA_ARCHITECTURES=86` to build without a GPU attached.

On a fresh Ubuntu GPU box (RunPod, Vast.ai), `scripts/linux_setup.sh` installs
everything and builds; prefix it with `HYPURA_GPU_BACKEND=cuda` for CUDA.

## Quick start

```sh
# Profile your hardware (runs once, cached)
hypura profile
# → enumerates Vulkan devices (ggml_vulkan: Found N Vulkan devices)

# Run inference on a GGUF model
hypura run ./model.gguf --prompt "Hello, world"

# Interactive chat
hypura run ./model.gguf --interactive

# Benchmark: Hypura scheduling vs naive baseline
hypura bench ./model.gguf

# Inspect model placement plan without loading
hypura inspect ./model.gguf
```

Start with `--max-tokens 10` on untested models before scaling up.

## HTTP Server (Ollama & OpenAI Compatible)

Hypura exposes both an **Ollama-compatible** and an **OpenAI-compatible (`/v1/*`)** HTTP API, making it a drop-in replacement for tools like [OpenClaw](https://github.com/openclaw/openclaw), [Cursor](https://www.cursor.com), [Cline](https://github.com/cline/cline), [Continue.dev](https://continue.dev), LangChain, and standard OpenAI SDKs.

```sh
hypura serve ./model.gguf
# Hypura serving model
#   Endpoint: http://127.0.0.1:8080
#   Ollama API: /api/generate, /api/chat, /api/tags
#   OpenAI API: /v1/models, /v1/chat/completions, /v1/completions
```

### Windows tray app (preview)

`ui/HypuraTray` is a small Avalonia (.NET 10) tray app that starts
`hypura serve` on port 8700 (configurable in Settings) and shows a dashboard,
a models/profile editor, settings, a live log window, and **Open Web Dashboard**
(tray menu and dashboard button). Installs from before this change keep their
saved port; if it is 6000, switch to another one in Settings so a browser can
open the web dashboard. It uses `hypura.exe` next to itself, else the repo's
`target\release\hypura.exe`. Models are read from the folder chosen in
Settings, or from `models\` next to `hypura.exe` if none is set
(`~/.ollama/models` is always scanned too).

```sh
cargo build --release
dotnet run -c Release --project ui/HypuraTray
```

### Web dashboard

`hypura serve` also serves a browser UI at **`/dashboard`** with the tray
app's functions: live status (model, mode, context, GPU layers, prefill and
generation progress, GPU/RAM/NVMe placement), load/unload, per-model profiles
(context, KV quantization, reasoning effort, sampling defaults), runtime
settings and a live log. It is part of the binary; nothing to install.

> Browsers (Chrome, Edge, Firefox) block port 6000 (`ERR_UNSAFE_PORT`). Serve or
> tunnel the dashboard on another port, e.g. `http://127.0.0.1:8700/dashboard`
> (tray default) or `http://127.0.0.1:8600/dashboard` (`pod_tunnel.ps1`).

### Running on a rented GPU (RunPod, Vast.ai)

```sh
# on the pod (Ubuntu 24.04; CUDA image, or Vulkan with NVIDIA_DRIVER_CAPABILITIES=all)
git clone --recurse-submodules https://github.com/lschaffer/hypura_vk.git
cd hypura_vk && HYPURA_GPU_BACKEND=cuda bash scripts/linux_setup.sh
cp target/release/hypura scripts/start_hypura.sh /workspace/bin/
/workspace/bin/start_hypura.sh start qwen4      # start | stop | restart | status | log
```

```powershell
# on Windows: SSH tunnel with auto-reconnect, opens the dashboard
.\scripts\pod_tunnel.ps1 -PodHost <pod-ip> -SshPort <ssh-port>
# clients then use http://127.0.0.1:8600/v1
```

The server binds to `127.0.0.1` and has no authentication — reach it through
the SSH tunnel rather than exposing the port. Keep models on the pod's local
disk where possible; RunPod network volumes are much slower for NVMe tiering.

### Supported API Endpoints

| Endpoint | Standard | Description |
|---|---|---|
| `GET /` | Common | Health check |
| `GET /v1/models` | OpenAI | List loaded and registered models |
| `POST /v1/chat/completions` | OpenAI | Chat completions (JSON response or SSE streaming with `stream: true`), tool calls |
| `POST /v1/completions` | OpenAI | Prompt completions (JSON response or SSE streaming) |
| `GET /api/tags` | Ollama | List available models |
| `GET /api/version` | Ollama | Server version |
| `GET /api/ps` | Ollama | Active model memory status |
| `POST /api/show` | Ollama | Model metadata |
| `POST /api/generate` | Ollama | Text completion (streaming NDJSON or single response) |
| `POST /api/chat` | Ollama | Chat completion (streaming NDJSON or single response) |
| `GET /api/hypura/status` | Hypura | Loaded model, tier placement (GPU/RAM/NVMe bytes), GPU layers, last gen/prefill tok/s, expert cache hit rate |
| `POST /api/hypura/unload` | Hypura | Unload the active model now (409 while a request is running) |
| `POST /api/hypura/load` | Hypura | Load / switch to a model (409 while a request is running) |
| `GET/PUT /api/hypura/settings` | Hypura | Runtime defaults: context, KV quantization, idle timeout |
| `GET/DELETE /api/hypura/logs` | Hypura | Live log buffer (`?since=N`) for the dashboard |
| `GET /dashboard` | Hypura | Web dashboard |
| `GET/POST/DELETE /api/hypura/profiles` | Hypura | Per-model defaults (`context_size`, `kv_quant`, `reasoning_effort`) stored in `~/.hypura/profiles.json` (override with `HYPURA_PROFILES_PATH`) |

---

### Usage with OpenAI Python / TypeScript SDK

You can use the official OpenAI SDK by pointing `base_url` to Hypura:

#### Python
```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="hypura", # Any string
)

response = client.chat.completions.create(
    model="default",
    messages=[{"role": "user", "content": "Explain storage-tier inference in one paragraph."}],
    stream=True,
)

for chunk in response:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()
```

#### cURL (OpenAI Chat Completion with Streaming)
```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "messages": [{"role": "user", "content": "Hello, Hypura!"}],
    "stream": true
  }'
```

---

### Usage with OpenClaw

Point OpenClaw at Hypura by setting the Ollama base URL in `~/.openclaw/openclaw.json`:

```json
{
  "models": {
    "providers": {
      "ollama": {
        "baseUrl": "http://127.0.0.1:8080",
        "api": "ollama"
      }
    }
  }
}
```

Or via the CLI:

```sh
openclaw config set models.providers.ollama.baseUrl "http://127.0.0.1:8080"
```

---

### Server options

```
hypura serve <MODEL> [OPTIONS]

Options:
  --host <HOST>        Host to bind to [default: 127.0.0.1]
  --port <PORT>        Port to bind to [default: 8080]
  --context <N>        Maximum context length [default: 4096]
```

Sliding-window attention models (e.g. Gemma 4) use a compact SWA KV cache
sized to the window rather than the full context. Set `HYPURA_SWA_FULL=1` to
allocate full-context SWA buffers instead.

Environment variables:

| Variable | Effect |
|---|---|
| `HYPURA_REASONING_BUDGET` | Max thinking tokens before Hypura closes the model's reasoning block so it answers (`0` = unlimited). Default: from reasoning effort (low 1024, medium 4096, high 16384), else half of `max_tokens` |
| `HYPURA_STREAM_REASONING=0` | Hide the model's thinking instead of streaming it as `reasoning_content` |
| `HYPURA_STREAM_PREFILL_REASONING=0` | Send prefill progress only as `hypura_status`, not as readable `reasoning_content` lines |
| `HYPURA_CHAT_TEMPLATE` | `gguf`: always render the model's own GGUF chat template; `builtin`: never (default: GGUF template only for model families without a built-in format) |
| `HYPURA_THREADS` | CPU threads (default: physical cores, capped by the container CPU quota) |
| `HYPURA_OP_OFFLOAD=1` | Experimental: offload prefill matmuls of CPU-resident layers to a discrete GPU |

## Architecture

Hypura is a Cargo workspace with two crates:

- **`hypura`** — Main binary and library. CLI in `src/main.rs`, all logic in `src/lib.rs` modules.
- **`hypura-sys`** — FFI bindings to llama.cpp (vendored at `vendor/llama.cpp/`, built via CMake).

### Key modules

| Module | Purpose |
|---|---|
| `scheduler/placement.rs` | LP + greedy tensor placement across GPU/RAM/NVMe tiers |
| `compute/inference.rs` | Inference engine: `generate_blocking`, `generate_with_nvme_scheduling`, server-oriented `load_model` / `generate_from_loaded` |
| `compute/nvme_backend.rs` | Custom GGML buffer type, pool-based expert/FFN streaming, neuron cache, eval callback |
| `platform/` | OS abstraction: aligned alloc, uncached/direct I/O (`FILE_FLAG_NO_BUFFERING` / `POSIX_FADV_DONTNEED`), anon mmap (`VirtualAlloc` on Windows), hardware info |
| `server/routes.rs` | Axum HTTP handlers for Ollama-compatible API |
| `profiler/` | Hardware detection (CPU, GPU, memory bandwidth, NVMe throughput) |
| `cli/bench.rs` | A/B benchmark harness |
| `model/tensor_role.rs` | Tensor classification for placement scoring (norms, attention, MoE experts) |

## FAQ

### Will this kill my SSD?

No. **Hypura only reads from your SSD during inference — it never writes to it.**

SSD wear is caused by write cycles (program/erase cycles on NAND flash cells). Reads do not degrade flash cells. Hypura's entire NVMe I/O path uses read-only positional reads to stream tensor weights from the GGUF file into RAM/GPU memory pools, where all computation happens. The SSD is used as cold storage, not as working memory.

The only writes Hypura performs are negligible: benchmark result JSON files (~KB), co-activation statistics (~KB to `~/.hypura/`), and the one-time `hypura optimize` command if you choose to run it. Normal inference generates zero SSD writes. On Windows the direct-I/O path uses `FILE_FLAG_NO_BUFFERING`; on Linux it uses `pread` with `POSIX_FADV_DONTNEED` page-cache eviction — both are read-only with respect to the SSD.

## Safety notes

- `bench --baseline` is blocked when the model exceeds RAM minus 4 GB headroom. Use `--force` to override at your own risk.
- Always start with `--max-tokens 10` on untested models.
- Test models belong in `./test-models/` (not checked in).

## License

[MIT](LICENSE) — original Hypura © Tate Berenbaum ([t8/hypura](https://github.com/t8/hypura)); Windows/Linux Vulkan & CUDA port © Laszlo Schäffer.

## Ethics

I feel morally obligated to say I did *not* write the code in this repository myself. This project is an exploration of using LLMs to carry out tasks based on my direction. The majority of prompts I used to get here were derived using the socratic method, genuine curiosity, and a hunch that NVMe supporting inference is underutilized despite being a (slow but) perfectly valid form of memory.