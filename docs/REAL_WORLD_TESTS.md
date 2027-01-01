# Real-World Agent Tests & Demos

This document records real-world agentic benchmarks and end-to-end multi-step tool-calling workflows evaluated on **Hypura**.

---

## 🎬 Video Demonstrations

### 1. Local AI Agent Builds Station Reports – Qwen 4 35B on a 24 GB CUDA GPU
* **Model:** `Qwen 4 35B-A3B Q4_K_M` (sparse MoE, 33.6 GB) with 64K context.
* **Application:** [CumulusAI](https://thiescloud.com) on Windows, connected through an SSH tunnel to Hypura on a rented RTX PRO 6000 Blackwell MIG 24 GB slice (CUDA build).
* **Task:** Find the lowest temperature across weather stations and build last-update statistics as HTML reports via tool calls.
* 🎥 **Watch on YouTube:** [https://youtu.be/9K1WtFl19i4](https://youtu.be/9K1WtFl19i4)

---

### 2. Tealkit + Hypura: Cross-Platform Native Agent Workflow
* **Model:** `devstral-small-2:24b` (Mistral 3 architecture) with 12k context window.
* **Application:** [Tealkit](https://github.com/lschaffer/tealkit) running on Windows 11 connected over local LAN to Hypura (pre-port build).
* **Task:** End-to-end multi-step agent reasoning and local tool calling.
* 🎥 **Watch on YouTube:** [https://youtu.be/i28xrFum3KM](https://youtu.be/i28xrFum3KM)

---

## 📊 Agent Run: Mistral 5 Nano on RTX 5090

CumulusAI weather-station report with Mistral 5 Nano 95B-A7B Q4_K_M (53 GB) on an
RTX 5090 32 GB (CUDA build, 128K context): two tool calls, then an HTML report.
The full before/after table (GPU prefill and prompt-cache fix) is in the
[README](../README.md#linux--cuda-simplepod-rtx-5090-32-gb); total server time
dropped from ~392 s to ~100 s.
