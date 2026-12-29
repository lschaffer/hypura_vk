# Hypura for Windows — Tray App + Service Plan

Goal: a small native Windows companion that matches the upstream macOS
menu-bar app (`lschaffer/hypura`, `mac-app/HypuraMenuApp.swift`), with an
optional Windows Service mode for always-on / headless serving.

Linux is out of scope for this plan.

---

## 1. What the upstream menu-bar app does (feature inventory)

| Area | Upstream behaviour |
|---|---|
| Tray/menu | Status line (running on host:port / stopped), loaded-model summary, Dashboard & Models…, Settings…, Copy Local URL, Open Models Directory…, Install CLI…, Log Window…, Restart Server, Quit |
| Settings | Models dir (auto-detects `~/.ollama/models`, `OLLAMA_MODELS`), port (6000), context (4k…256k, default 32k), idle timeout (1800 s), KV quant (q8_0 / q4_0 / f16), prefill ubatch (auto/512…4096), Allow LAN (host 0.0.0.0), Stream prefill progress, Keep on top. "Save & Restart Server" |
| Server launch | `hypura serve --host … --port … --context … --idle-timeout … --kv-quant … (--ollama-models DIR \| --models-dir DIR)`; env `HYPURA_STREAM_PREFILL_REASONING`, `HYPURA_PREFILL_UBATCH`, `NO_COLOR=1`; stdout/stderr → log file |
| Status | Own child process state, else probe `GET /api/tags` (0.5 s timeout) to detect an instance started elsewhere |
| Dashboard | 2 s poll of `GET /api/hypura/status`: model, arch, inference mode, ctx, GPU layers, tok/s (gen + prefill), prefill progress bar + ETA, GPU/RAM/NVMe tier bars, expert-cache hit rate, disk-KV stats, Unload button (`POST /api/hypura/unload`) |
| Models | Pull (`POST /api/pull`, Ollama or HF `owner/repo:quant`), list (`/api/tags`), delete (`DELETE /api/delete`), per-model profile (ctx / KV quant / reasoning effort) via `GET/POST/DELETE /api/hypura/profiles` |
| Logs | Tail last 256 KB, 0.5 s refresh, auto-scroll, Clear (truncate in place), Copy All, open in editor |
| CLI | Symlink to `~/.local/bin/hypura` |

**Gap in this fork:** we branched from v0.2.0 (`f405750`). The
`/api/hypura/{status,unload,profiles}` endpoints, prefill-progress tracking,
the ubatch / prefill-stream env vars, and the profile store don't exist here
yet. The dashboard and profile UI depend on them, so they come first (Phase U1).

---

## 2. Key decisions (recommendations)

### D1 — Run mode: tray-launched user process by default, service optional

| | User process (tray spawns `hypura.exe serve`) | Windows Service |
|---|---|---|
| GPU (Vulkan) access | Normal interactive session — known good | Session 0: compute generally works on WDDM drivers, but **must be verified** on our GPUs (RX 550X, Intel UHD 620) — spike in U2.0 |
| Model paths | `%USERPROFILE%\.ollama\models` just works | Service account has a different profile → needs an explicit models dir (e.g. `D:\models` or `%ProgramData%\Hypura\models`) with ACLs |
| Starts | At user login (HKCU `Run` key) | At boot, without anyone logged in |
| Install | No admin needed | Admin needed (service create + ProgramData ACLs) |
| Precedent | Ollama for Windows uses this model | — |

Recommendation: ship **user-process mode as the default** and **service mode
as an opt-in** checkbox in the installer and Settings. The tray app manages
both: it is the UI either way, and in service mode it talks to the Service
Control Manager instead of owning a child process.

### D2 — UI technology: Avalonia on .NET 10 (recommended)

.NET 10 is the current LTS (Nov 2025 → Nov 2028); everything targets `net10.0`.

| | Tray icon | Look | Native AOT | Linux later | Verdict |
|---|---|---|---|---|---|
| **Avalonia** | Built in (`TrayIcon`, Win + Linux) | Fluent theme, WPF-like XAML | Yes (~20–40 MB single exe) | Yes, same app | **Recommended** |
| WPF | WinForms `NotifyIcon` | Fluent theme since .NET 9 | No | No | Safe fallback, Windows-only |
| WinUI 3 | Needs H.NotifyIcon (3rd party) | Most Win11-native (Mica) | Partial, fiddly packaging | No | Best visuals, most friction |
| .NET MAUI | Poor desktop tray story | Mobile-first | — | — | Avoid |
| Flutter | Plugin | Custom | n/a | Yes | Extra language/toolchain |

Recommendation: **Avalonia + .NET 10, published Native AOT**. Windows-only
pieces (`ServiceController`, Job Objects, HKCU `Run`/`Environment`, firewall
rule) live behind an `IPlatformHost` interface so a Linux implementation
(systemd user unit, XDG autostart) can be added later without touching the UI.

### D3 — Service host: separate `hypura-svc.exe` (Rust, same workspace)

- Uses the `windows-service` crate and calls the server **in-process** through
  the library (`hypura::server::…`). There's no child process to orphan, and
  SCM Stop → graceful shutdown (unload model, flush co-activation stats).
- Separate binary, so the `hypura` CLI and `--help` stay identical
  (keeps tasks 6.4 CLI-contract snapshot valid).
- Config from `%ProgramData%\Hypura\config.json` (same schema the tray app
  writes), logs to `%ProgramData%\Hypura\logs\hypura.log` with size rotation.

---

## 3. Phases

### Phase U1 — Server API parity with upstream (Rust; prerequisite)
- [x] **U1.1** Port `GET /api/hypura/status` (fields: version, loaded_model,
      architecture, inference_mode, context_size, n_gpu_layers, gpu/ram/nvme
      bytes, expert_cache_hit_rate, last_tok_per_sec,
      last_prefill_tok_per_sec, idle_seconds, disk_kv_entries/bytes,
      vision_enabled, prefill_progress). Fields this fork can't fill yet → `null`.
      *Done: unsupported fields keep upstream's types instead of `null`
      (`disk_kv_*` = 0, `vision_enabled` = false); `prefill_progress` = null.
      Last gen/prefill tok/s recorded after each request (tok/s half of U1.4).*
- [x] **U1.2** Port `POST /api/hypura/unload`. *Done: 409 while busy.*
- [x] **U1.3** Port profile store (`~/.hypura/profiles.json`) +
      `GET/POST/DELETE /api/hypura/profiles`; apply profile overrides on load.
      *Done: ctx and KV quant applied on load; `reasoning_effort: "off"`
      disables thinking on `/v1/chat/completions` when the request sets no
      effort; `mmproj_path` stored only (no vision yet). Path overridable via
      `HYPURA_PROFILES_PATH`.*
- [ ] **U1.4** Prefill progress + tok/s tracking in the server manager;
      `HYPURA_PREFILL_UBATCH`, `HYPURA_STREAM_PREFILL_REASONING` env support.
- [ ] **U1.5** Add a graceful-shutdown hook to `serve` (Ctrl+C / Ctrl+Break /
      programmatic) so both the tray and the service can stop it cleanly.
- AC: endpoints match upstream JSON shapes; existing 9 endpoints unchanged;
  tests added; `cargo test` green.

### Phase U2 — Windows Service host (Rust)
- [ ] **U2.0 Spike (do first, ½ day):** run `hypura serve` under a
      LocalSystem service (e.g. via a throwaway `sc create` wrapper) and
      confirm Vulkan enumerates the dGPU in Session 0 and a small model
      generates on GPU. **If this fails, service mode ships CPU-only or is
      dropped** — decide before U2.1.
- [ ] **U2.1** `hypura-svc` crate: SCM dispatcher, Start/Stop/Shutdown,
      status reporting, in-process server.
- [ ] **U2.2** Config load from ProgramData JSON; reload on restart.
- [ ] **U2.3** Rotating file log; Windows Event Log entries for start/stop/
      fatal errors.
- [ ] **U2.4** Service account: default `LocalService`; documented option to
      run as a named user (for access to that user's `.ollama` dir).
- AC: `sc start/stop HypuraService` works; survives reboot (delayed auto
  start); recovery restarts on crash; GPU used (per U2.0 outcome).

### Phase U3 — Tray app (Avalonia, .NET 10) `ui/HypuraTray/`

*MVP landed (Avalonia 12.2.2, net10.0, not AOT): tray icon with state
colours + menu, single instance, `hypura serve` child in a KILL_ON_JOB_CLOSE
Job Object with log at `%LOCALAPPDATA%\Hypura\logs\hypura.log`, external
instance detection, Dashboard (no prefill progress/ETA yet), Models list +
profile editor (no pull/delete yet), Settings saved to
`%LOCALAPPDATA%\Hypura\tray.json` (no Allow LAN / firewall). Log opens in
Notepad instead of a log window. Not yet: HKCU Run, service mode, PATH.*
- [ ] **U3.1 Shell:** single-instance tray app, icon states (running /
      stopped / loading / error), context menu matching §1, double-click →
      Dashboard. Launch at login via HKCU `Run`.
- [ ] **U3.2 Process manager (user mode):** spawn `hypura.exe serve …` from
      settings; assign to a **Job Object with KILL_ON_JOB_CLOSE** (no orphaned
      servers, replaces upstream's `pkill -9`); redirect stdout/stderr to
      `%LOCALAPPDATA%\Hypura\logs\hypura.log`; `NO_COLOR=1`; detect external
      instance via `/api/tags` probe.
- [ ] **U3.3 Service manager (service mode):** `ServiceController`
      start/stop/restart; writes ProgramData config (installer grants Users
      modify on that one file); elevation prompt only for install/uninstall.
- [ ] **U3.4 Settings window:** all §1 settings; models-dir auto-detect
      (`%USERPROFILE%\.ollama\models`, `OLLAMA_MODELS`); default port 6000
      (CLI default stays 8080); Allow LAN adds/removes a scoped firewall rule
      (elevated helper); "Save & Restart".
- [ ] **U3.5 Dashboard:** 2 s poll of `/api/hypura/status`; tier bars,
      tok/s, prefill progress + ETA, cache stats, Unload.
- [ ] **U3.6 Models tab:** list/pull (streamed NDJSON progress bar)/delete;
      per-model profile editor.
- [ ] **U3.7 Log window:** tail 256 KB, 0.5 s refresh (or FileSystemWatcher),
      auto-scroll, Clear (truncate with share-mode open), Copy All, Open in
      Notepad, Keep on top.
- [ ] **U3.8 CLI on PATH:** add install dir to user `PATH` (HKCU
      `Environment` + `WM_SETTINGCHANGE` broadcast) instead of a symlink.
- AC: feature parity checklist (§1) passes manually in both run modes.

### Phase U4 — Packaging
- [ ] **U4.1** Installer (Inno Setup; WiX if MSI is required): `hypura.exe`,
      `hypura-svc.exe`, `HypuraTray.exe`; Start-menu entry; optional "Install
      as Windows Service" and "Start at login" tasks; PATH add; uninstall
      stops + removes service, firewall rule, Run key.
- [ ] **U4.2** Prereq check: Vulkan loader present (`vulkan-1.dll` ships with
      GPU drivers — no SDK needed at runtime). Tray app is Native AOT, so no
      .NET runtime install is needed.
- [ ] **U4.3** Optional code signing (avoids SmartScreen warnings).
- [ ] **U4.4** CI artifact build (ties in with tasks 6.9).

### Phase U5 — Verification
- [ ] Fresh Windows 11 VM: install → tray starts server → pull small model →
      chat via `/api/chat` → dashboard shows GPU tier → unload → quit leaves
      no `hypura.exe` running.
- [ ] Service mode: reboot without login → API reachable → tray (after
      login) shows status and can restart the service.
- [ ] Uninstall leaves no service, firewall rule, Run key, or PATH entry.

---

## 4. Rough effort

| Phase | Estimate |
|---|---|
| U1 server parity | 2–3 days |
| U2 service host (incl. spike) | 2 days |
| U3 tray app | 4–5 days |
| U4 packaging | 1–2 days |
| U5 verification | 1 day |

## 5. Risks

- **Vulkan in Session 0** (service mode) — mitigated by the U2.0 spike;
  user-process mode is unaffected.
- **Upstream drift** — U1 ports a moving target; pin to a specific upstream
  commit and record it here when U1 starts.
- **Per-user vs machine paths** — service mode can't see `%USERPROFILE%`
  of the logged-in user; Settings must make the models dir explicit there.
- **WDDM VRAM reporting / TDR** — long GPU kernels on small cards can hit the
  2 s TDR watchdog; already a known limitation (tasks 7.3), surfaced in UI
  errors rather than solved here.

## 6. Decisions (approved 2026-12-22)

1. Tray app: **Avalonia on .NET 10**, Native AOT.
2. Service mode: **opt-in** alongside the default user-process mode.
3. Order: finish tasks 0.5 (`BASELINE.md`) and 6.2 first, then U1, so the
   new `/api/hypura/*` endpoints are diffed against a recorded baseline.
4. Installer: **Inno Setup**.
