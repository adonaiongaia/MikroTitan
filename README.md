# MikroTitan

<img src="docs/logo/mikrotitan-lockup.png" alt="MikroTitan" width="440" />

**A dual-inference local AI desktop studio.** Run **Janas-LLM** models with SSD streaming so models larger than RAM stay usable, or run **GGUF** models with **llama.cpp** — on your own hardware, with no account and no telemetry.

MikroTitan is a local AI studio with **agent mode**, **live artifacts**, a side-by-side **benchmark**, a local OpenAI-compatible **API gateway**, a local document vault, **local voice input**, a workspace **Git drawer**, a local **codebase symbol index**, **scheduled agent wakeup timers**, **parallel multi-chat replies**, branching chat history, per-chat workspaces, system prompts and MCP tool scopes, crash-safe session storage, and three themes. It is built with **Tauri 2.12.6**, **Rust**, **React 18**, **TypeScript**, and **Tailwind CSS**, manages the `janas-server` and `llama-server` processes, proxies their OpenAI-compatible SSE streams into the webview, browses GGUF and pre-converted `.jns` repositories on Hugging Face, and drives `janas-convert` / upstream `gguf2jns` with a live console.

> **Independent, unofficial project.** MikroTitan is a community project. It is not affiliated with, sponsored by, or endorsed by the Janas project or by llama.cpp. The official Janas project lives at <https://github.com/prabanta-dev/janas>.

**Engine attribution:** **Janas-LLM** by **Maurizio Cammalleri**, licensed under [GPL-3.0-or-later](https://github.com/prabanta-dev/janas/blob/main/LICENSE). llama.cpp is used through its upstream `llama-server` release and is not redistributed with this app.

## Key highlights

- **Dual engines.** `janas-server` streams `.jns` models from SSD, so a model larger than RAM can still run; `llama-server` runs `.gguf` models on CPU or GPU. One switch selects the engine, and the supervisor guarantees only one runs at a time.
- **Parallel multi-chat execution.** Start a reply in one chat, switch to another and send while the first keeps streaming. Every stream carries its `chat_id` and `request_id`, each chat keeps its own live buffer, draft and Stop control, and the sessions rail marks the open chat's reply `live` and other chats `busy` with a spinner. Stop or `Esc` cancels only the chat in view; background replies keep streaming, finish and save. **Parallel slots** (1–8, default 1) is saved per model profile; above 1, `llama-server` or `janas-server` allocates matching slots (llama.cpp divides its context window across them), and switching models or engines while chats reply asks before stopping active streams.
- **Link mode (remote engines).** The engine switch adds **Link** beside Janas and Llama: save OpenAI-compatible endpoints (MikroTitan/janas/llama LAN, Tailscale, Ollama, vLLM/LM Studio, OpenRouter, OpenAI or custom), test and fetch models with round-trip latency, set a model ID and context override, then connect. Link mode unmounts the local GPU, binary and model controls, shows a security badge for a keyed plain-HTTP public host, and replaces local telemetry with remote latency and prompt/reply throughput; schedules and Bench can target a Link profile too.
- **Agent mode** — a Think → Act → Observe loop with workspace tools, an optional unlimited (∞) iteration mode, three context-isolated sub-agents for exploration, verification and diff review, a live trace, risk-aware approvals (including per-workspace remembered commands), planning, auto-compaction, verification and per-file undo. An optional bubblewrap sandbox isolates the built-in shell from the rest of the home folder, and in strict mode from the network.
- **Janas machine calibration** — an explicit **Machine calibration** card in Engine Settings measures the fastest threads and devices for the active Janas model through `janas-server`'s own calibration routes. It shows live progress, pass, devices, threads and elapsed time, supports Stop, Continue and Retune, and reports hardware changes with Retune or Keep. It never starts on startup and waits while replies stream; chat, agent and gateway requests wait while it runs.
- **Scheduled agent wakeup timers** — the **Schedules** view runs an agent prompt on an interval, at a daily local time or once, loading the chosen model only when the timer fires. Runs wait while a chat stream or agent run is active, start in their own `[Auto]` audit chat, and follow unattended guardrails: a step limit, a timeout, a tool policy that skips approval-gated tools, and an explicit MCP tool allow-list. When **Unload model after task completes** is on, the engine stops after the run if no user activity happened in the last 5 minutes.
- **Workspace Git** — a `branch • changes` pill on any chat whose pinned workspace is a Git repository opens a drawer with staged, unstaged and untracked files, a unified diff viewer, one-click stage and unstage, a confirmed discard, a commit box with an **AI Generate** message from the running local model, a **Review** tab that shows every change in one scroll, the last commit with a confirmed **Undo**, and the last 15 commits. **AI Generate** waits until the engine is ready. **Send Diff to Chat** drops the current diff into the composer draft, and the pill refreshes after every agent run and undo.
- **Codebase symbol search** — a local, zero-network tree-sitter index for Rust, TypeScript/TSX, JavaScript/JSX, Python, Go, C and C++. A **Symbols** pill in the composer opens a drawer with Search and Outline tabs, a kind filter, a signature preview, and **Insert @file:start-end** (or double-click) into the draft; `Mod + Shift + O` opens it. The index caches by canonical workspace root, refreshes incrementally after agent edits, undo and Git actions, and feeds read-only `search_symbols` and `get_file_outline` agent tools plus a compact repo map.
- **Live artifacts** — a reply that contains HTML, SVG, Mermaid, Markdown, JSON or CSV opens in a resizable preview pane with Preview, Code and Diff tabs, revision history across turns, and save-to-workspace or download. Generated HTML runs in a sandboxed frame with no network access unless you allow it for that preview.
- **Side-by-side benchmark** — the **Bench** view runs two to four local models or engine configurations through one workload on this machine and reports time to first token, prefill and decode tokens per second, peak RSS, SSD reads and read IOPS, with saved suites you can compare after a driver or quantization change.
- **Local API Gateway** — an OpenAI-compatible endpoint on `http://127.0.0.1:11435/v1` for Cline, Continue.dev, Cursor, Open WebUI or a script. It follows whichever engine is running, can auto-switch to the model a request names, and can inject Memory Bank facts and Document Vault chunks.
- **Hardware fit estimates** — every download and library row says whether the file **Fits VRAM**, needs a **RAM + GPU Split**, **Exceeds RAM** as a GGUF that must be compiled to `.jns` before it can stream, must **SSD Stream (.jns)** as a Janas model, or **Exceeds RAM (Slow Disk)** for a Janas model on a drive too slow to stream, and **Auto-Tune** applies the matching context size and Flash Attention, and for a Mixture-of-Experts GGUF larger than VRAM enables **Direct CPU MoE** with `--threads` set to the physical P-cores.
- **Keyboard shortcuts** — every binding in one cheat sheet (`Ctrl + /`, or `?` outside a text field), with `Ctrl + K` chat search, `Ctrl + Enter` send and `Ctrl + Space` dictation.
- **GPU doctor** — one check for the GPU, driver, installed llama.cpp backend, CUDA runtime, offload, VRAM headroom and last launch fallback, with a concrete fix for every warning.
- **Model import** — find GGUF files already downloaded by LM Studio or Ollama, group split shards and their projectors, and hardlink or copy them into the models folder without overwriting anything.
- **Local document vault** — persistent collections of notes, code, data and PDFs, searched on-device with hybrid BM25 + hashed TF-IDF retrieval, a per-chat Docs scope, and clickable `[D#]` citations in both chat and agent replies.
- **Local voice input** — toggle or hold-to-talk dictation backed by a managed `whisper.cpp` runtime and curated on-device models. Linux records the system-default Pulse/PipeWire microphone through native `parec`, with a `pw-record` fallback; transcripts can be inserted into the draft or sent immediately.
- **Branching chats** — edit a prompt or regenerate a reply without losing the old path; switch versions with arrows or branch a new chat from any message.
- **Per-chat context** — drafts, project bundles, workspace roots, system prompts and MCP tool scopes follow the chat instead of the window.
- **Per-model profiles and presets** — Engine Settings saves engine flags, sampler values and the Janas expert cache with the model. A profile select switches between **Default** and named presets such as "fast" or "long context" in one click, and a model without a profile gets the global baseline.
- **Persona library** — save a prompt as a reusable persona; chats without their own prompt inherit a separate saved default.
- **Smart model companions** — GGUF header inspection pairs vision projectors and vocabulary-matched speculative draft models, saves them as one-click bundles, and refuses unsafe combinations before llama.cpp starts.
- **MTP heads** — pair a detached head with a `.jns` main from the Library. The header decides what is a head; a native `.jns` head is copied and a `.gguf` head is converted to `<model>-mtp.jns`. Head and sidecar files stay out of the model list and can be removed with **MTP files**.
- **Janas catalog and `.jns` downloads** — a built-in `janas-get` catalog puts current Janas families one click away, and Hugging Face search now includes pre-converted `.jns` builds that download ready to load.
- **LoRA adapters** — pair a local GGUF adapter with a compatible base model, set each scale from 0.00 to 2.00 and save it in a one-click bundle. When the running llama.cpp build exposes `/lora-adapters`, a **Live** slider changes the scale without a restart; an older build or a new adapter falls back to **Apply & Restart**.
- **Model cards before download** — a **Details** button on every Hugging Face result opens the repository's README with the description, licence, languages, base model, datasets, tags, downloads and best build. The card is fetched only when you open it, and raw HTML is not rendered.
- **Gated models** — an optional Hugging Face access token unlocks gated and private repositories without affecting public downloads.
- **Crash-safe history** — one JSON file per chat, schema v2, atomic writes, automatic previous-version backups, image assets on disk, and export/import/restore.
- **In-app updates** — checks published GitHub releases at startup and in **Settings → Updates**, downloads the unsigned AppImage with progress, verifies its SHA-256 digest against the GitHub release asset and checks for a non-empty ELF, installs the versioned file beside the running one, and keeps the previous copy as a managed hidden `.bak`. AppImage runs relaunch into the new build with a cleaned environment, a safe working directory and close-on-exec descriptors so the new AppRun starts outside the old mount; source runs open the release page instead. **Settings → Recovery and shortcuts** can revert to the previous build, clean old backups, and repair or create desktop launchers.
- **System tray** — closing the main window hides it to the tray and keeps engines, downloads and schedules running. The tray menu has **Show MikroTitan**, **Hide MikroTitan** and **Quit MikroTitan**; Quit flushes dirty chats and stops engines, the gateway, MCP servers and converters before exit. The AppImage bundles `libayatana-appindicator3`; on Linux the AppIndicator menu is the supported control because click events are not sent.
- **MCP scope controls** — a Tools badge, All/None controls, per-chat server selection, and automatic reconciliation when servers are removed or re-created.
- **Three themes** — Acid, Ember and Tide.

See [CHANGELOG.md](CHANGELOG.md) for the release history.

## Screenshots

![Chat workspace with branching history, a per-chat draft, and the MCP scope badge](docs/screenshots/chat-workspace.png)

*Chat workspace: branching history, per-chat drafts, and the MCP scope badge.*

![Agent run trace with plan, tool calls, context compaction, and changed files](docs/screenshots/agent-mode.png)

*Agent mode: plan, read, search, explore, edit and verify tool calls, context compaction, and run changes.*

![Per-chat MCP tool scope with All and None controls](docs/screenshots/mcp-scope.png)

*Per-chat MCP scope: All/None controls, enabled servers, and server-level auto-approve.*

![Artifact preview pane beside a chat, showing the rendered HTML card, version selector and Preview, Code and Diff tabs](docs/screenshots/artifacts-pane.png)

*Live artifacts: the reply’s v2 artifact card on the left, and the sandboxed preview with its version selector, Preview/Code/Diff tabs and network switch on the right.*

![Bench view with two benchmark targets and an empty run history](docs/screenshots/bench-view.png)

*Bench: two targets set up for one workload. GPU layers are capped to each GGUF’s real block count, the workload preset and seed sit below, and saved suites appear in **Run history**.*

![Local API Gateway settings card running on 127.0.0.1:11435](docs/screenshots/api-gateway.png)

*Settings → Local API Gateway: the endpoint running on loopback, the base URL to copy into an IDE, and the opt-in network, model auto-switch and Memory Bank injection switches.*

All six images were captured from the 0.2.7 debug build on Linux x86-64 with placeholder GGUF files and a prepared chat, so their model names, sizes and figures are illustrative, not measured results. The chat, agent and MCP captures ran against a local stub engine, so the Ready state and the telemetry they show are illustrative as well.

## Quickstart (AppImage)

1. **Launch it.** `chmod +x "MikroTitan_0.3.9_amd64.AppImage"`, then run it. The build is unsigned, and it needs FUSE 2: install `libfuse2` if mounting fails, or start it with `APPIMAGE_EXTRACT_AND_RUN=1`. Closing the window hides it to the tray; choose **Quit MikroTitan** in the tray menu to exit.
2. **Let first-run setup finish.** The window opens immediately while the backend detects the CPU/GPU and downloads `llama-server` plus the current Janas release's `janas-server`, `janas-chat`, `gguf2jns`, `janas-mcp`, `janas-get`, `hf2jns_mtp` and the other managed model tools into its managed `bin` folder. Progress, installed versions and warnings are in **Settings → Automatic engine setup**; **Retry setup** runs it again. **Settings → GPU doctor** checks the resulting GPU path and tells you which piece to repair. The first run needs network access for both engines; later launches reuse the managed tools.
3. **Get a model.** Open **Models**, search Hugging Face, or pick a **janas-get** id from the catalog strip. **Details** shows the model card, licence and languages before you choose. A pre-converted `.jns` build downloads ready to load; a `.gguf` is converted in **Compiler**. Pick a quantization and download it. If the repository lists a detached MTP head, download that file too and use **Convert MTP head** in the tray. The main file lands in your models folder and appears in **Library**. If it is already in LM Studio or Ollama, use **Library → Import models** instead; the dialog links it into the same folder and leaves the original in place.
4. **Load it.** Press **Use** in **Library**, or pick the file in the model selector at the top of the chat. A `.gguf` loads with llama.cpp; a `.jns` loads with Janas. To run a GGUF on Janas, compile it first in the **Compiler**; the pre-flight names a missing shard, unsupported architecture, MTP block and disk requirement before the job starts. If the `.jns` has a detached MTP head, **Pair MTP** in **Library** builds `<model>-mtp.jns` beside it. The Janas / llama.cpp switch and runtime flags live in **Engine Settings** on the right.
5. **Wait for Ready, then chat.** The bottom-left status card and the header pill show **Ready** once the engine is up. **Agent** enables agent mode, and **Tools** opens the per-chat MCP scope. A reply that contains HTML, SVG, Mermaid, Markdown, JSON or CSV opens in the **Artifacts** pane (the header button) with Preview, Code and Diff tabs and Save or Download actions. With Janas Ready on a build that supports calibration, **Engine Settings → Machine calibration** offers an explicit **Calibrate for this machine** button; nothing calibrates on startup. To reply in several chats at once, set **Parallel slots** in **Engine Settings** (or **Settings**) above 1 first, then send in another chat while the first streams; Stop or `Esc` cancels only the chat in view, and a Remote Link depends on its endpoint's own slots. **Settings** keeps the global default, while **Engine Settings** saves the value with the model profile.
6. **Optional: set up voice input.** In **Settings → Voice**, install the managed `whisper-cli`, download a speech model, and turn on **Enable voice input in the composer** (the voice toggles save the moment you click them). The mic button then records the system-default input; `Ctrl + Space` toggles dictation from the chat view.
7. **Optional: compare models in Bench.** **Bench** runs two to four library models through one workload, handing the single engine slot between them, and reports time to first token, prefill and decode tokens per second, peak RSS and SSD reads. A finished suite is kept in the app data folder and copies as Markdown.
8. **Optional: use the gateway from another tool.** **Settings → Local API Gateway** starts an OpenAI-compatible endpoint on `http://127.0.0.1:11435/v1` that follows whichever engine is running, with ready-made Cline/Continue/Cursor and OpenAI SDK snippets. Leave **Allow other computers on this network** off unless you trust the network.
9. **Optional: update.** **Settings → Updates** shows the latest published release. **Download & install** writes the versioned release AppImage beside the running one and **Restart now** launches it in a clean environment; the previous copy is kept as a managed hidden `.bak`. If you update from 0.3.8 to 0.3.9 and the window closes without reopening, start 0.3.9 once from the menu; later updates relaunch automatically. **Recovery and shortcuts** can revert to it, remove redundant backups, and repair shortcuts that still point at an older filename.
10. **Optional: schedule an agent wakeup timer.** Open **Schedules** in the left rail and choose **New timer**. Give it a name and prompt, pick an interval, a daily time with optional weekdays, or a one-time local date and time, then choose the engine and model, workspace, allowed MCP tools, unattended policy, step and timeout limits, and whether the model unloads after the run. **Run Now** queues a run at once; each run starts a new `[Auto]` chat you can open from the card.
11. **Optional: connect a remote model in Link mode.** In **Engine Settings** choose **Link**, add a profile (pick a provider preset or enter a base URL and optional API key), press **Test & Fetch Models**, then **Connect**. The header pill and status card show `Linked: <Profile> • <Host>`.

## Core features

### Dual-engine architecture

MikroTitan runs two inference engines behind one interface:

- **Janas-LLM** — the experimental C engine. It runs `.jns` models and streams weights from SSD, which is what makes models larger than RAM usable. `janas-server` is launched with the selected model, host, port and extra arguments; a usable Local API key is passed through the `JANAS_API_KEY` environment variable, not the command line, and its four states (`Disconnected`, `Indexing`, `LoadingModel`, `Ready`) are published over `engine://status`. Since Janas v2026.12.14 the adapter also reads the `janas-server: state:` lines it prints (`opening`, `ready`, `failed`, `stopping`), so readiness comes from the engine instead of guessed words in the log; `/health` adds the `warming` (expert-cache preload) and `calibrating` states with the preload progress in the status text. When the build advertises `--monitor`, the adapter passes it and the telemetry monitor reads `GET /metrics` (replies, prompt and predicted tokens, expert-cache bytes and hit ratio, the card's expert tier) with the `janas:` prefix. When the build lists `--calibrate`, the active engine reports `calibration_supported` for the Machine calibration card; the flag itself is never passed at launch. The launcher owns `--host`, `--port`, `--api-key` and `--api-key-file`: matching flags in extra arguments are ignored with a warning. A Server address outside loopback binds only while a usable Local API key protects the server and the build's `--help` lists `JANAS_API_KEY`; without both, the engine binds `127.0.0.1` and reports a warning.
- **llama.cpp** — `llama-server` runs `.gguf` models on CPU or GPU. The adapter probes the installed build and only emits flags that build advertises. It checks `--help` for `--api-key` with its `LLAMA_API_KEY` environment variable; when a usable Local API key is saved and the build documents that variable, the launch passes the key through `LLAMA_API_KEY` (never the command line), and the app, agent, Git draft and gateway use that child's launch key for requests. A Server address outside loopback binds only with that key; an empty key, a key with a comma, or a build without `LLAMA_API_KEY` support reduces the bind to `127.0.0.1` with a warning. Extra arguments cannot set `--host`, `--port`, `--api-key` or `--api-key-file`, and inherited or saved `LLAMA_API_KEY`, host and port environment variables are ignored. Health and `/metrics` probes send the launch key.

Starting either engine stops the other. `EngineSupervisor` serializes every switch, stops the active engine and waits for it to release the hardware before launching the replacement.

The installer deliberately does **not** bundle a llama binary: a Tauri AppImage is mounted read-only under `/tmp/.mount_XXXXXX`, and the release archives differ by CPU, GPU and C runtime. The app downloads, verifies and updates the engine at runtime instead.

#### Runtime path strategy

All mutable engine files resolve through Tauri's `app_local_data_dir()`, never through the resource directory or the executable's folder:

```text
<app_local_data_dir>/bin/
  llama-server                 current verified binary
  llama-server.bak             exactly one previous binary
  libllama.so, libggml*.so     companion shared libraries
  janas-server                 current downloaded Janas release tools
  janas-chat
  gguf2jns
  janas-mcp
  libjanas_*.so                libraries from the same Janas release
  *.bak                        exactly one previous copy per Janas tool
  .rollback/llama/             libraries that belong with llama-server.bak
  .rollback/llama-current/     libraries saved during an in-progress rollback
  .runtime/llama-libraries.json  manifest of llama.cpp backend libraries
  .staging/<uuid>/             download and extraction workspace
<app_config_dir>/settings.json
```

#### Automatic onboarding and provisioning

`src-tauri/src/provision.rs` runs once in the background at startup. It never blocks the window and never writes into the AppImage mount. The startup task:

- Detects Linux/macOS/Windows, x86-64/ARM64, AVX2, Apple Silicon/Metal, NVIDIA CUDA (including the driver's CUDA version), AMD ROCm and Vulkan. ROCm detection requires a real GPU agent from `rocminfo`, so a host with only `/dev/kfd` selects the Vulkan build.
- Resolves the canonical `ggml-org/llama.cpp` repository (formerly `ggerganov/llama.cpp`) from the GitHub Releases API, preferring the latest stable tag. Because the current stable release may only contain `nightly-tag.txt`, it falls back to the newest release that actually contains a matching build and records that fallback in the report.
- Selects CUDA, ROCm, Vulkan, Metal or CPU assets by OS, architecture and backend, then retries the CPU asset if a GPU build is rejected by its startup probe.
- Installs `llama-server` through the same verified downloader, extraction guard, permission and rollback path used by Settings.
- Reconciles llama.cpp's shared libraries before probing the installed binary. Installs, restores and rollback undo keep only the release's `libggml*`, `libllama*` and `libmtmd*` files, leave CUDA runtime and Janas libraries alone, and write `.runtime/llama-libraries.json`; startup prunes files outside that manifest. Older installs without a manifest remove mixed SONAME generations and trigger a clean reinstall of the preferred build.
- Fetches the current pre-built `janas-server`, `janas-chat`, `gguf2jns` and `janas-mcp` tools from `prabanta-dev/janas` when they are missing, installs their shared libraries, and keeps one `.bak` per tool. No Janas binaries are bundled or pinned; existing working managed copies are left unchanged until you press **Retry setup**, which updates them to the current release.
- Creates and secures the engine cache (`~/.cache/janas` on Linux, the platform cache equivalent on macOS, and `%LOCALAPPDATA%\janas\cache` on Windows) without following a final-path symlink.

The report is available as JSON through `get_engine_setup_status`, a manual retry is exposed as `rerun_engine_setup`, and progress is emitted on `setup://status`. The Settings panel shows the detected hardware, selected releases, installed binaries, cache path and any fallback warnings.

The supervisor also writes a PID file and reconciles it on startup. A process is only signalled after `/proc/<pid>/cmdline` confirms that it is the expected engine, so a stale PID file can never kill an unrelated process. On Unix engines are spawned with their own process group and stopped with `SIGTERM` (then `SIGKILL`) against that group; a watcher removes the PID file on exit and the app's `RunEvent::Exit` path performs a final synchronous shutdown.

#### Version probing and CLI adapters

Before launch, the backend asynchronously runs `{binary} --version` and `{binary} --help`. `parse_build`, `first_version_line` and the `advertises` helpers select a flag layout from what the binary actually reports. If a build advertises an unknown layout, the app still launches with the safest common flags and emits `engine://adapter-warning`; the panel shows the warning instead of failing silently. Examples of adapted flags include `--flash-attn [on|off|auto]`, `--cache-type-k/v`, `--ctx-size` versus `--ctx`, and Janas's optional `--cache-dir`, `--monitor` and `--calibrate` capability flags. A build that lists `--cache-dir` gets the chosen engine cache directory as that flag; an older build gets it through `JANAS_CACHE_DIR` (available since Janas v2026.12.10).

##### Vulkan KV-cache guard

llama.cpp's Vulkan backend cannot schedule the KV cache of a sliding-window or hybrid model while that cache lives in a GPU buffer. Qwen3.8 (`qwen35`) is one example: it declares recurrent layers and a full-attention interval instead of a sliding-window size. LFM2 (`lfm2moe`) is another: it mixes a few attention blocks with short convolutions (`<architecture>.shortconv.*`) and declares neither of the other two keys. Builds b12237 through b13131 abort inside the scheduler before the server binds its port; b13132 fixes it:

```text
ggml-backend.cpp:1358: pre-allocated tensor (cache_k_l1 (view)) in a buffer (Vulkan0) that cannot run the operation (SET_ROWS)
```

The process dies with `SIGABRT`, which the app only sees as an immediate exit. Upstream issue #29082 tracks the regression. The probe therefore also runs `--list-devices` (skipped when the build does not advertise it), and the launch adapter falls back to CPU execution (`--device none`) when all of these hold: the build advertises `-nkvo`, a Vulkan device is available, GPU layers are requested, the build is in the broken range (b12237–b13131), and the selected GGUF declares sliding-window or hybrid attention (`<architecture>.attention.sliding_window`, `<architecture>.attention.recurrent_layers`, a nonzero `<architecture>.full_attention_interval`, or `<architecture>.shortconv.*`).

`-nkvo` is not a free substitute here: it leaves attention on the CPU while the weights stay on the GPU. Measured on a Radeon 660M iGPU with a 4 B Q5_K_M sliding-window model, that split produced 6.7 tok/s against 14.2 tok/s for a full CPU launch and 17.1 tok/s for b12236 with GPU KV offload, so a CPU launch is the safer automatic default. The substitution emits an `engine://adapter-warning` that names the issue and both overrides: `-nkvo` in **Extra llama arguments** keeps the weights on the GPU with a host KV cache (better when the model is larger than RAM), and `-kvo` forces GPU KV offload back on. Any explicit `--device`, `-nkvo` or `-kvo` in the extra arguments disables the fallback. On a convolution hybrid such as LFM2 the host-KV split does not help either: b13107 segfaults with `-nkvo` and with partial offload, so the warning for that family names `--device none` as the only launch that reaches `/health`. Full-attention models, CPU-only launches, CUDA/ROCm/Metal hosts, b12236 and older, and b13132 or newer are untouched. b13132 was checked with the same LFM2 24B model at the app's 16K context: it put all 41 layers on Vulkan0, with a 320 MiB Vulkan0 KV buffer and a 213.76 MiB compute buffer, and reached `/health`. Both bounds come from `compat.json` when it is reachable (`vulkan_broken_above_build` and `vulkan_fixed_in_build`), with b12236 and b13132 as the built-in defaults, so a later fix or regression does not need an app release.

##### Integrated GPU memory guard

When `vulkaninfo --summary` reports `PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU`, the device's free memory is shared system RAM. If Auto GPU layers would offload a model whose weights, runtime overhead and KV cache need more than 90% of available system RAM, the launch is pinned to the CPU with `--n-gpu-layers 0 --device none`. The model stays memory-mapped instead of competing with a GPU copy for the same RAM. The guard ignores discrete GPUs, lets explicit layer counts, devices, `--fit` flags and MoE placement flags win, and emits an `engine://adapter-warning` that points Mixture-of-Experts users to **Direct CPU MoE Compute**.

#### Engine binary updates, backup and rollback

`download_and_extract_binary(engine_type, download_url)` accepts only `https://` URLs (HTTP is allowed for loopback test servers), streams progress on `engine://binary-progress`, and rejects archives that contain absolute paths, parent traversal, symlinks, too many entries or more than 8 GiB extracted. It stages the download under `bin/.staging`, installs companion libraries, sets `0o755`, renames the current binary to `[binary_name].bak`, and runs the new binary's probe. Release archives express SONAME aliases such as `libllama.so.0` as symlinks; safe extraction skips those links, so the installer materializes the aliases as regular library files before probing. Each llama.cpp install writes `bin/.runtime/llama-libraries.json` with the backend libraries (`libggml*`, `libllama*`, `libmtmd*`) the release owns; stale backend files are removed on install, rollback, failed-verification restore and rollback undo, while CUDA runtime files and Janas libraries stay untouched. The library snapshot for `.rollback/<engine>` is staged in a temporary folder before the binary is moved, so a failed copy leaves the working install and its earlier rollback snapshot intact. A failed probe restores both the `.bak` binary and its library snapshot automatically; a failed rollback swap restores the newer binary and `.bak` with renames. `rollback_binary(engine_type)` performs the same verified swap in reverse; the UI exposes both actions in Settings. An unverified llama.cpp update tries its remaining GPU fallback steps (host KV, then CPU) before the watchdog rolls it back.

A CUDA llama.cpp build is installed with the version-matched `cudart-*` archive from the same release, because upstream ships the CUDA user-space libraries (cudart, cuBLAS, cuBLASLt) separately. Without them the binary fails its startup probe on a driver-only machine and setup would install the CPU build while the GPU stayed idle. If a GPU archive still fails, setup records it in `bin/.runtime/llama-gpu-fallback.json` and keeps the CPU build instead of downloading the same archive on every launch; **Retry setup** clears that path. A working CPU build on a host whose probe reports no matching GPU device is replaced with the accelerator build once.

#### Engine Settings

The chat's Engine Settings panel has an explicit Janas / Llama / Link switch. The Top-K slider ranges from 1 to 100 (step 1, default 40) and sits next to Temperature and Top-P with live numeric feedback. With llama.cpp active, the panel exposes:

- `--n-gpu-layers` with an explicit **Auto** mode. Auto sends the literal `auto` to builds that accept it, so llama.cpp's `--fit` pass sizes the layers to the free VRAM; an explicit number (capped to the selected GGUF's block count) or `0` for CPU-only still wins. Context size, Flash Attention and KV cache K/V quantization, plus llama tokens/s, KV usage and RSS sit beside it.
- A llama-only **Direct CPU MoE Compute** toggle and a **Max CPU compute threads** field. The toggle enables llama.cpp's PR #30966 path with `--cpu-moe`, a 2 GiB `--moe-cache-mib` default, and `--moe-cache-cpu-share 1.0`; the thread value is passed as `--threads` only while the toggle is on. These are launch arguments scoped to the `llama-server` child, never Janas settings or `janas-server` flags.

**Parallel slots** (1–8, default 1) is shared by both engine sections and the global Settings form. Above 1, the llama.cpp launcher passes `--parallel N` when the probed build advertises `--parallel` or `-np`; a build without either flag ignores the setting and emits an `engine://adapter-warning`. Extra llama arguments that already name `--parallel` or `-np` win over the field. `--ctx-size` stays the total window and llama.cpp divides it across slots, so the field preview and the launch record's `context_window` show the per-slot context each chat can use, and chat budgeting follows that smaller window. With Janas active, **Parallel slots** sits in the collapsed **Advanced** card and passes `--parallel N` unless extra arguments already set `--parallel`; fit estimates for both engines count the KV cache of every slot. Remote Link has no slot field because its concurrency comes from the endpoint. Changes take effect on the next engine start.

With Janas active, the panel mounts only Janas's own controls: Flash attention (`JANAS_ATTN`: auto, exact or fast), KV cache quantization (`JANAS_KV`: `auto`, `8`, `16`, `k8v4`, `fp16` or `bf16`), an optional engine cache directory, and live tokens/s, expert-cache hit ratio and card-tier telemetry. `auto` keeps 16 bits for Gemma 4, chooses `k8v4` when memory does not hold every expert, and otherwise uses 8 bits; `k8v4` keeps keys at 8 bits and values at 4 bits (22% less memory than `8`), `fp16` keeps half floats as llama.cpp does, and `bf16` keeps bfloat16 as the model reference does. The cache directory is where Janas keeps what it learns about the machine and its models, the NPU graphs and the GPU's self-check; it is passed as `--cache-dir`, or as `JANAS_CACHE_DIR` on a build without the flag, and empty leaves `~/.cache/janas`. Janas reads the attention and KV settings from its environment rather than accepting llama.cpp's `--flash-attn` and `--cache-type-k/v` flags. Janas has no SSD-streaming switch: it always reads experts from disk when they do not fit in memory. Its remaining launch flags — context window (`--ctx`), expert cache (`--cache`), MTP/speculation, engine mode, prompt/reply/drafts device placement, think default, NPU int8 and the draft model — stay editable in a collapsed **Advanced** card.

With Janas active and Ready, a **Machine calibration** card sits above the engine parameters. It reads `janas-server`'s calibration routes through the backend and never starts a run on its own: the card only polls status. It shows whether the model is uncalibrated, partly calibrated or tuned for this machine, plus live progress, the current pass (replies, drafts, prompts or short turns), devices, threads, elapsed time and a long-run warning. The main button is **Calibrate for this machine**, **Continue calibration** after a partial run, or **Retune for this machine** when fully tuned; **Stop calibration** is available while it runs, and Janas keeps the passes already measured. If Janas reports changed hardware, the card lists the changes and offers **Retune** or **Keep current tuning**. Starting and retuning are disabled while a chat or agent reply streams, and chat, agent and gateway requests wait during calibration because Janas calibrates requests one at a time. Calibration uses Auto device placement; manual Prompt on, Reply on or Drafts on settings win over the calibrated choices, and the card says so. A build whose `--help` does not list `--calibrate` shows an update message instead of the controls. Model path, llama port, binary URL, install, rollback and probe actions live in Settings. The panel's **Vision projector** field binds `--mmproj` for image input, and the llama section's **Extra llama arguments** box is parsed with shell-word rules; it is the place to override the default MoE cache size or thread count.

A **Model profile** card above the engine sections remembers the active model's values. Its select lists **Default** and the model's named presets; type a name and click **Save as preset** to store the current engine values and sampler under it, and the trash button deletes the selected preset. Selecting a preset applies the sampler at once and the engine values on the next engine start, and the model keeps that preset selected when it is loaded again. Edits made while a preset is active update only that preset; **Reset to Defaults** removes the model's base profile and every preset and puts the global baseline back, with the built-in default for any value the baseline never saved. The Janas expert cache (`--cache`) and **Parallel slots** are part of the profile and its presets, so a large model can reserve memory that smaller models do not use and each model can keep its own concurrency and per-chat context.

The panel mounts only the active engine's runtime controls, each engine in an **Engine parameters** card followed by its own **Live telemetry** card. Switching engines unmounts the other set instead of leaving disabled fields, empty grid cells or orphaned dividers behind, and both engines' saved values stay in `settings.json` across the switch.

The Sampling block is capability-aware. On mount and whenever the active engine changes readiness, `get_backend_capabilities` probes the active engine's `/props`, `/v1/config`, `/v1/capabilities` and `/v1/models` with the launch key and short timeouts. In Link mode the probe uses the connected profile's full base URL (including HTTPS and path prefixes), API key, custom headers and Skip TLS Verify setting; if its runtime is unavailable or the endpoint does not answer, the probe returns the safe defaults and keeps live LoRA off instead of probing the local host and port. llama.cpp's generation settings are read strictly; Janas model/capability objects and the `sampling_params`, `supported_parameters` and `default_sampling` keys from `/v1/models` are merged over safe defaults. Missing or null parameters are false. Janas v2026.12.14 lists the parameters it accepts, so Min-P now unlocks with the other controls; an older build that exposes no sampling metadata keeps the fallback that hides Min-P while keeping Temperature, Top-P, Top-K, Repeat penalty and Max reply visible. A dependency-free DOM controller toggles `.hidden-param` on `[data-param]`; `.sampling-stack` uses flex gap so hidden controls leave no residual margin or broken grid rhythm.

##### Remote Link (Link mode)

**Link** connects an OpenAI-compatible endpoint instead of spawning a local child. Selecting Link unmounts the local-only Model profile, Active model, engine parameters, GPU layers, GGUF/JNS selectors, machine calibration and Apply runtime sections, and mounts a **Remote Link** card in their place; shared sampling, agent settings, context and system prompt controls stay.

- **Profiles:** the card selects a saved profile and offers Add, Edit and Delete. The editor picks a provider preset that fills Name and Base URL and marks API Key **Required** or **Optional**: MikroTitan / Janas / Llama LAN (`http://192.168.1.50:8080/v1`), Tailscale Node (`http://100.64.0.1:8080/v1`), Ollama (`http://localhost:11434/v1`), vLLM / LM Studio (`http://localhost:8000/v1`), OpenRouter (`https://openrouter.ai/api/v1`), OpenAI (`https://api.openai.com/v1`) or Custom OpenAI-Compatible. The form holds Name, Base URL, masked API Key, Context Override, Skip TLS Verify and a collapsible Custom Headers key/value editor. Saved URLs use the same canonical form as Rust: `http(s)` only, no query or fragment, duplicate slashes collapsed, trailing `/v1` and trailing slashes removed.
- **Test, models and connect:** **Test & Fetch Models** calls `remote_test_connection` (falling back to `remote_list_models`), shows the frontend-measured round-trip latency in `ms`, connection message, model count and resolved context, and stores the fetched models in a shared cache that fills the chat selector, schedule editor and Bench model hints. **Model ID override** accepts free text or a fetched model; **Connect** saves the active profile selection and switches to the Remote engine, **Disconnect** stops it. The card shows the linked status, resolved context, active model, a Context Override input and **Reconnect on startup**.
- **Security badge:** when an API key is set and the base URL is plain `http://` to a host outside localhost, RFC 1918 LANs (`10/8`, `172.16/12`, `192.168/16`) and Tailscale (`100.64.0.0/10`), a non-intrusive warning says the key and prompts can be read in transit.
- **Header, sidebar and chat:** the header pill, sidebar status card and Engine Settings status pill show `Linked: <Profile Name> • <Host>` while Link is selected. The top chat model selector lists fetched remote models plus a custom entry, and the chat context budget uses the connected context window, Context Override or a 16384 fallback. A running Link has no child pid, so readiness is read from the engine status instead.
- **Remote telemetry:** the Telemetry panel shows remote latency (`ms`), prompt-read and reply-write `tok/s` derived from the last stream's first-token time, elapsed time and token usage, and the active endpoint host. Local RAM, VRAM and disk cards read `N/A (Remote)` and local process sampling is disabled.
- **Schedules and Bench:** the schedule editor offers **Remote Link** as an engine with a saved profile selector and free-text/fetched Model ID override; Bench can add a Link target with its own profile, model ID and optional context override (0 uses the profile context), while GPU layers and extra flags are ignored for remote targets. Progress and result cards label remote runs **Remote Link**.

#### Models, downloads and the GGUF → JNS compiler

- **Hugging Face explorer:** live search against `https://huggingface.co/api/models` for GGUF and pre-converted `.jns` builds, with a **GGUF / JNS** switch, the **All GGUFs / Base Models / LoRAs** filters, and download/likes metadata. The **janas-get catalog** strip uses a built-in list of current Janas families and adds the IDs from an installed `janas-get`; **Pull** opens the entry's repository in the download dialog. Results are enriched by reading each repository's tree API, showing real quantizations, file counts and byte sizes, plus the licence, languages, base-model hint and dataset names from the model card.
- **Model details drawer:** a **Details** button on every result opens the repository's README beside the facts the search already has: downloads, likes, last update, licence, languages, datasets, base model, tags and the best build. The README is fetched only when the drawer opens, with the saved Hugging Face token, and cached for 10 minutes; it is capped, stripped of its YAML header, rendered without raw HTML, and only http(s) links open. Its pictures are fetched by the backend too, inside a 5 MiB cap, and handed to the drawer as inline data, so the webview's image policy stays closed and a gated repository's images still resolve; a picture that fails leaves a short placeholder, not a broken icon. The drawer links to the full Hub page and carries its own **Download** button.
- **LoRA adapters:** the companion inspector recognises GGUF LoRA files, pairs an adapter only with a base model of the same architecture and width, and stores a scale from 0.00 to 2.00 in the saved bundle. The Hub filter marks adapter repositories and reads their base model from `cardData` or the `base_model:*` tags; the pairing drawer lists compatible local adapters and can download one. With a running llama.cpp build that advertises `/lora-adapters`, Engine Settings shows an **On/Off** switch, a debounced scale slider and a **Live** badge. A new or removed adapter, an unsupported build, or another pending launch change uses **Apply & Restart**; Janas hides the controls. A live change is written back to `settings.json` and the matching bundle.
- **Download dialog and tray:** pick a quantization, preview destination paths and a RAM/VRAM estimate, then stream to disk with aggregate progress. A pre-converted `.jns` repository lists its ready files and skips the GGUF pre-flight. A repository with a detached MTP head offers **Include MTP head**; the head is its own file, and **Convert MTP head** in the tray builds `<model>-mtp.jns` after the download, converting a main GGUF first when it has no `.jns` yet. Downloads run in Rust, are cancellable, emit `download://progress`, and support pause/resume; pausing keeps the stream open and resume continues from the same byte.
- **MTP heads:** a `.jns` main row offers **Pair MTP**. The scan reads the model folder and its repository, opens each candidate's GGUF header and separates a real block head or Gemma 4 assistant from a full model. A native `.jns` head is copied to `<model>-mtp.jns`; a `.gguf` head opens the Compiler and starts the head job with the sidecar output. **Unpair MTP** removes the sidecar and clears the saved MTP path, mode and bundle entries. **MTP files** lists the sidecar and every valid head for selective deletion.
- **Gated repositories:** Settings has an optional Hugging Face access token. When set, it is sent only to `huggingface.co` on search, tree/checksum and download requests, so gated or private GGUF repositories work. A 401 points to an invalid or expired token; a 403 points to the model licence or the token's access. Public models keep working without one.
- **Model Library:** local `.jns`/`.gguf` files with architecture, parameter count, publisher, size and quantization, plus one-click activation. Thinking and Tools badges come from a GGUF chat template when present, otherwise from the model family/name; the badge tooltip says which source was used.
- **Integrity checks and cleanup:** verify any local model against the SHA-256 recorded in the download manifest, with a clear result when no upstream checksum was recorded. Delete a model with an awaited confirmation; the action is blocked while that file is the active model.
- **Fit estimates and Auto-Tune:** before a download and before a launch, `fit.rs` compares the file's size and block count with free RAM and VRAM, the detected GPU backend and the last 64 MB storage benchmark, then labels it **Fits VRAM**, **RAM + GPU Split**, **SSD Stream (.jns)** for a Janas model, **Exceeds RAM** for a GGUF that must be compiled before it can stream (on a slow drive too), or **Exceeds RAM (Slow Disk)** for a Janas model on a drive too slow to stream, with the arithmetic in the tooltip. The badge appears in the download dialog and on every library row, and **Auto-Tune** in the engine panel applies the matching context size and Flash Attention for that file while leaving `--n-gpu-layers` on Auto. It reads the GGUF header's MoE metadata (`expert_count`, `expert_used_count`, and expert tensor names); when a Mixture-of-Experts model does not fit in VRAM on a GPU launch, it turns on **Direct CPU MoE** so experts run from RAM on the CPU while attention stays on the GPU, and sets `--threads` to the physical P-cores (SMT siblings and efficiency cores are skipped), avoiding slow generic layer splitting. When the GPU has less free VRAM than the 2 GiB MoE cache or the launch is pinned to the CPU (`--device none`), the adapter omits the cache flags and keeps `--cpu-moe` with the P-core threads. Dense models and MoE models that fit in VRAM keep Direct CPU MoE off.
- **GGUF → JNS compiler:** drag-and-drop or native file picker, output path picker, overwrite guard and destination directory creation. Before it starts, a debounced pre-flight reads the architecture, tensor weight types, split-shard names, the `nextn_predict_layers` block and free space. Missing shards, a LoRA adapter or too little space block the run; an unknown architecture or weight type warns until **Convert anyway** is ticked. The plan names the expected `.jns`, `<model>-mtp.jns` sidecar and disk size, and a checkbox keeps or strips a detached MTP block (`--no-mtp`); ternary panels follow the tensor types. The source `.gguf` or full shard set can be deleted after the output and its expected sidecar exist. A dedicated console shows timestamped stdout/stderr, error highlighting, copy/clear, percentage progress, elapsed time and output size. A detached head has its own form: pick the head `.gguf`, the main `.jns` and the sidecar output. On success, **Use this model in Chat** saves it as the active model.
- **Converter resolution:** MikroTitan uses the `janas-convert` / `gguf2jns` path in Settings, then the managed copy, then `PATH`. If the converter name is left as `janas-convert` and it is not found, the studio also tries upstream's `gguf2jns`. `janas-server` uses the managed copy when it exists, otherwise the configured path.

#### Side-by-side benchmark (Bench)

The **Bench** view in the left rail measures local models and engine configurations against each other on this machine. A suite hands the one supervisor slot from target to target, waits for `/health` before timing anything, and stores what was actually measured.

- **Targets:** each card binds a library model (a `.jns` file runs on Janas, a `.gguf` on llama.cpp), a context size, GPU layers (Auto, CPU-only, or an explicit count capped to the model's block count) and extra flags, including `KEY=value` environment overrides such as `JANAS_ATTN=int16 JANAS_KV=8`. **Add Link target** adds a Remote Link target instead: pick a saved profile and model ID (or use the profile default) and leave the context at 0 for the profile context; GPU layers and extra flags do not apply to remote targets. A suite runs two to four targets in order, so engines still never overlap.
- **Workloads:** four presets — Short Reasoning, Long Context Prefill (~4k tokens), Code Generation and JSON Structured Output — or a custom prompt, seed and max-token count. Temperature is normalised to `0` so runs stay comparable, and the JSON preset sends `response_format: {"type": "json_object"}`.
- **Optional warm-up:** one discarded pass per target, so a cold page cache does not decide the winner.
- **Measurement:** the same `stream: true` + `stream_options.include_usage` contract the chat proxy uses, while `/proc/<pid>/io` and `/proc/<pid>/statm` are sampled every 200 ms during generation. Each result records time to first token, prefill tok/s, decode tok/s, total duration, tokens generated, peak RSS, block-device bytes read, peak SSD MB/s, peak read syscalls/s, adapter warnings, engine version and status. SSD figures cover generation only; model loading happens before sampling.
- **Live progress and cancel:** engine switches, warm-up and measurement each report their phase, live tok/s, RSS and read throughput, and a run can be cancelled between samples — the partial suite is still saved as `cancelled`.
- **History and export:** finished suites are written atomically to `benchmarks/<id>.json` in the app data directory with the hardware snapshot, the prompt and every target's flags, so a later driver or quantization change can be compared against an old run. The result matrix copies as Markdown for a review or an issue.

#### Optional build-time sidecar declaration

The repository includes `src-tauri/tauri.sidecar.conf.json` as a reference fragment for developers who intentionally want a build-time sidecar:

```json
{
  "bundle": {
    "externalBin": ["binaries/llama-server"]
  }
}
```

Tauri v2 expects the actual source files beside that declaration with a target-triple suffix, for example:

```text
src-tauri/binaries/llama-server-x86_64-unknown-linux-gnu
src-tauri/binaries/llama-server-aarch64-unknown-linux-gnu
src-tauri/binaries/llama-server-x86_64-pc-windows-msvc.exe
src-tauri/binaries/llama-server-aarch64-apple-darwin
```

The config path stays unsuffixed; Tauri selects the file matching the build target and names the bundled resource `llama-server`. This fragment is **not** merged into `tauri.conf.json`, and the default build has no `externalBin` entry, so normal AppImage builds never require or ship a llama binary. If you deliberately opt in, merge the fragment with the Tauri CLI's `--config` option. At runtime every path still goes through the managed `bin` folder, including installs and rollbacks.

### In-app updates

MikroTitan updates itself from its own GitHub Releases. It does not use the Tauri updater plugin: there is no signing key, no `latest.json` manifest and no update server. The updater is a small Rust module plus the **Settings → Updates** card.

- **Check:** at startup in the background, and whenever **Check for updates** is pressed, the backend reads `https://api.github.com/repos/adonaiongaia/MikroTitan/releases`, skips drafts and pre-releases, and compares the newest version with `env!("CARGO_PKG_VERSION")`. A semantic `tag_name` (`v0.3.9`) supplies the version; for the rolling `MikroTitan` tag it is parsed from the `MikroTitan_<version>_amd64.AppImage` asset name. The asset filename must carry that exact version, an x86-64 build is required, and the asset must carry a valid `digest` field (`sha256:...`); a mismatched, ARM-only or digest-less asset is not offered for in-place installation.
- **Notify once:** a startup hit emits `app://update-available` and queues the notice in Rust until the webview listener is attached, so a check that finishes before the first render is not lost. The mount and the event share a drained queue, and one version is toasted at most once per mount.
- **Download and verify:** only `https://` assets are accepted. The file streams to a hidden `.<name>.update` beside `$APPIMAGE` with `app://update-progress` events. Before anything is replaced it must be non-empty, start with `\x7fELF`, and match the release asset's SHA-256 `digest` field; a missing, malformed or mismatched digest stops the install and removes the staged file. It is then marked `0o755`.
- **Swap:** the running AppImage is never moved. It is copied or hard-linked to `.<name>.bak` (the managed backup slot for that versioned filename, replaced each time), then the verified staged file is installed under the release asset's versioned filename on the same filesystem. A new versioned filename gets its own `.bak`, so older backups can remain. If installing the staged file fails, the provisional `.bak` is removed and the running AppImage is unchanged. The old path is removed only after desktop entries are retargeted and managed entries are synced; if that fails, the old path is kept so existing launchers still work. The running process keeps the old inode until it restarts.
- **Desktop label and launchers:** the installed filename is also the label a desktop shows. A startup migration renames an AppImage left under an older version by the previous in-place updater to `MikroTitan_<running version>_amd64.AppImage`, so the first update to 0.2.4 fixes an old 0.2.0 label. It deliberately skips a symlinked AppImage or an already-taken destination. Install also retargets existing `Exec`/`TryExec` entries that pointed at the old file, and synchronizes the entry marked `X-MikroTitan-Managed=true`; **Repair shortcuts** is the strict fallback for entries named MikroTitan that still point at an older AppImage beside the current one.
- **Recovery:** managed backups are discovered only as regular, non-symlink `.MikroTitan_<major>.<minor>.<patch>_(amd64|x86_64).AppImage.bak` files beside the running AppImage. **Revert** parks the current build as `.<current>.park` (or the next free numbered park), moves the selected older backup back to its normal filename, records it as the restart target, retargets shortcuts, and removes the newer AppImage. **Clean up** keeps up to two valid backups, newest first and preferring ones older than the installed build, and removes the rest plus invalid regular managed backups and parked builds; the confirmation names every kept recovery point. The same two-backup cap is enforced automatically after an install (invalid files and parked builds wait for the explicit action). Parked builds are listed so they are visible after a revert and can be restored when they are newer than the installed build; they are never offered as revert targets. Reverting is refused for a backup that is not older than the installed version.
- **Shortcut creation:** **Create app menu shortcut** writes `mikrotitan.desktop` with `X-MikroTitan-Managed=true`; later syncs only update entries carrying that marker. It never overwrites an unmanaged entry at the same path. The create action is idempotent when the managed entry is already current.
- **Restart:** **Restart now** stops the gateway, the active engine, an in-flight converter and every live MCP stdio server, then launches the installed versioned AppImage and exits the old process. The relaunch strips AppImage runtime variables (`APPDIR`, `APPIMAGE`, `ARGV0`, `OWD`, `PWD`, `OLDPWD`), removes old `/tmp/.mount_*` and `/tmp/appimage_extracted_*` entries from path-list variables, drops scalar variables that point into the mount, starts in a working directory outside the mount, marks inherited file descriptors close-on-exec, and puts the child in its own process group. This keeps old bundled libraries such as `libsystemd.so.0` out of the new AppRun and lets the old mount release. When there is no pending versioned path, it relaunches the running `$APPIMAGE` through the same helper; only source runs fall back to `app.restart()`. The tray Quit action and a normal app exit use the same `RunEvent::Exit` shutdown helper. The first update from 0.3.8 to 0.3.9 still runs 0.3.8's old relaunch code, so if the window does not reopen, launch 0.3.9 once from the menu; updates from 0.3.9 onward relaunch automatically.
- **No AppImage:** under `npm run tauri dev` or another source run, `$APPIMAGE` is unset. In-place installation is disabled and **Open release page** opens the GitHub release instead.
- **Trust boundary:** the build is unsigned. HTTPS to GitHub, the ELF check and the GitHub release asset SHA-256 digest are the guards; there is no cryptographic signature.

### System tray

MikroTitan keeps a tray icon while it runs. Closing the window with the window button or the window-manager shortcut hides it to the tray instead of exiting; engines, downloads, schedules and agent runs continue. The menu has **Show MikroTitan** (unminimize, show and focus), **Hide MikroTitan** and **Quit MikroTitan**. On desktop environments that support tray click events, a left click shows the window; on Linux the AppIndicator menu is the supported control.

**Quit MikroTitan** is the real exit. The tray emits `app://quit-requested` with `{ "source": "tray" }`, the webview flushes dirty chat sessions with a 1.5 second cap and calls `quit_app`, and Rust exits through `RunEvent::Exit` so scheduled timers, engines, the gateway, converters and MCP servers stop. If the webview does not answer, a 3 second fallback timer exits anyway. Helper logic lives in `src-tauri/src/tray.rs`; the tray is created during startup setup, so a missing runtime library fails startup with an error instead of leaving a hidden window with no tray. On Linux the icon needs an AppIndicator/StatusNotifier panel host; GNOME needs an AppIndicator extension. The AppImage build requires `libayatana-appindicator3-dev` and checks that the payload carries the library.

### Agent mode

The composer's **Agent** toggle turns a chat into a tool-running loop. Instead of one completion, the model plans, calls tools, reads observations and continues until it finishes, hits its step limit (if one is set) or is stopped. The run is shown inline as a trace attached to the reply.

- **Workspace tools:** `read_file`, `write_file`, `edit_file`, `list_directory`, `search_files`, `run_command`, `search_symbols` and `get_file_outline`. `search_knowledge_base` joins them when the chat has document collections attached. `web_search` is exposed only when the Internet toggle is on; enabled MCP tools in the chat's scope join the same tool list.
- **Symbol navigation:** `search_symbols` finds definitions by name, qualified name or path, and `get_file_outline` lists one file's definitions in line order; both are read-only and also available to `explore_codebase`. When a pinned workspace has an index, the agent system prompt receives a compact repo map budgeted to at most 800 tokens, with public/exported definitions first and up to 12 per file. If the map would push the first request past the history budget (counting tool schemas and conversation turns), the map is dropped before any history turn is trimmed. Edits, undo, `agent:done` and Git drawer refreshes update the index.
- **Isolated sub-agents:** three delegating tools run in a fresh, bounded context and return only a capped report, so raw reads and command logs never enter the main conversation. `explore_codebase` answers a focused read-only question with exact paths and lines. `verify_changes` runs the workspace check once — `cargo check --message-format=short`, `npm run build` or `tsc --noEmit` is auto-detected when no command is given — reads the code a failure points at, and reports `STATUS: PASS/FAIL` with the first root cause per `file:line:col`. `review_diff` audits the uncommitted diff against the objective, the active plan and the files this run changed, and reports `APPROVED` or `file:line` issues (unfinished TODOs, debug prints, missed checklist items, broken callers). All three share a strict tool whitelist, Stop cancellation, a duplicate-call breaker and head/tail truncation, and the prompt tells the model to verify after edits and review before finishing.
- **Workspace root:** file, search and shell tools stay disabled until a folder is chosen. A run pins that folder and cannot switch while it is active or has pending undo state; the lock is per chat, so another chat's pending run never blocks this picker. Picking a folder canonicalizes and validates it first. Each chat can override the global workspace, the Agent settings clear button removes both that override and the saved default, and a missing-folder error names the exact path. `AGENTS.md` or `.janas/instructions.md` in the workspace is injected into the agent prompt.
- **Approval policies:** *destructive* (read-only tools run automatically; writes, shell and MCP ask), *all* (everything except reads asks), or *full auto*. Irreversible commands (force-push, hard reset, recursive delete, publishing, `curl | sh`) and sensitive paths (`.env`, `.git`, SSH keys, cloud credentials) always ask, even under full auto. Tool output is scrubbed for likely secrets before it reaches the trace or model.
- **Remembered commands:** an approval card can remember one plain shell command for the current workspace. The rule covers only the exact command that was approved, never extra arguments or flags, compound commands, commands that run destructive programs (`rm`, `mv`, `dd`, `chmod` and similar), commands the secret scrubber recognises, irreversible commands or sensitive paths. Rules are stored per canonical workspace in `agent-approvals.json` and can be revoked individually or cleared in Engine Settings → Agent configuration. MCP tools are not covered.
- **File-edit shortcut:** approving a `write_file` or `edit_file` with “allow file edits for this run” skips later file-edit prompts for that run; shell and MCP calls remain gated.
- **Diff previews:** file-edit approvals show a bounded diff with added and removed line counts before you approve or reject.
- **Planning and limits:** an optional `<plan>` checklist before the first tool call, a 1–100 iteration slider plus a **No iteration limit (∞)** toggle (stored as `0`, which removes the hard stop until the run finishes or is stopped), optional auto-compaction at a configurable share of the context window, and an optional verification command that runs after edits and before the agent may finish.
- **Runaway protection:** every run also has a time budget in minutes (default 30, `0` disables it, approval waits excluded) and an estimated token budget (`0` disables it by default). A run stops itself with **Budget reached** and the reason in the trace, and it also stops after 3 consecutive tool failures or 8 calls that return nothing new and change nothing, with **Stopped: no progress**; a successful read of a fresh observation or any mutation resets that count. The trace header shows elapsed time, live while the run is active and frozen once it ends.
- **Loop and file guardrails:** **Engine Settings → Agent configuration → Loop & File Guardrails** tunes **Max new files / run** (default 25), **Max file mutations / run** (default 60) and **Shell file-spike limit** (default 30); `0` disables a numeric cap, and the trace shows the rejected calls and checkpoint Undo stays available. These values are stored in `settings.json` and apply to interactive runs. A single unapproved shell command that creates more net new files than the spike limit aborts the run with `Stopped: runaway file creation (+N files)`, emits `agent:error` and `agent:notice`, and records the created files in the checkpoint so Undo removes them. Each turn keeps at most 8 tool calls and discards excess ones with a warning. A sliding window of the last 16 calls intercepts the third identical `(tool, arguments)` call within the last 10 with `LOOP GUARD`, stops after two triggers with `Stopped: oscillation loop detected`, blocks a write or edit that returns a file to an earlier SHA-256 state, and attaches ±40 lines of the current file after the same `edit_file` error repeats twice. **Require read before edit** (default on) rejects editing or overwriting an existing file until `read_file` has opened it this run; a `run_command` that changes files clears that read set. **Tree-sitter syntax warnings** (default on) append `⚠️ SYNTAX WARNING` with the first error line and column after a write or edit, and a pre-write syntax gate rejection carries the same warning marker. Observation aging folds older `read_file`, `search_files`, `list_directory` and `run_command` outputs longer than 600 characters into a one-line tombstone while keeping the last 3 tool results intact, and `update_scratchpad` pins confirmed facts, the current hypothesis and the next step (capped at 1,500 characters) into every step. Shell output drops ANSI escapes, carriage-return redraws and repetitive progress lines on failure while keeping compiler and linter diagnostics.
- **Trace:** plan, thoughts, each tool call with its risk and duration, distinct **LOOP GUARD**, **POLICY** and **SYNTAX WARNING** badges when a guardrail nudges or halts the model, approval cards, compaction notices, final status and changed files. The trace is stored with the chat message.
- **Undo:** workspace checkpoints keep bounded pre-images for a whole-run undo or per-file restore/keep. Pending changes lock that chat's workspace root, and its Agent card offers Restore or Keep for every pending file (or a single Keep N pending files action); keeping resolves the run without touching the files. Another chat's pending undo does not lock this one.
- **Handoff checkpoints:** auto-compaction, a spent budget, the no-progress guardrail and the iteration limit write a bounded `.MikroTitan/handoff.md` with the objective, plan progress, changed files, verification/review results, settled decisions, dead ends and the exact next step. A completed run can write the same file from its Agent card with **Hand off to fresh chat**, which opens a zero-history chat in the same workspace, with the same system prompt, document collections and MCP scope, plus a draft pointing at the handoff. A fresh chat whose workspace already has this file offers **Resume from handoff**; **Dismiss / Archive** moves it to `handoff.bak.md`. A resumed run that finishes with **Completed** archives the handoff automatically, while a failed, aborted, budget-stopped or step-limited run keeps it and offers **Retry from handoff** in the same chat, which re-sends the resume prompt without repeating the handoff setup.
- **Stall protection and cancellation:** each model call allows up to 180 s for response headers and for the first streamed token, then 90 s of silence on an open stream. Stop aborts the pending HTTP request as well as the stream loop; a timeout ends the run with an actionable error instead of leaving the trace spinning, and Stop marks it **Stopped** immediately.
- **Broad model support:** engines with native tool calling use it directly; models without a tool template get a prompt-mode tool catalogue and fenced-JSON protocol. Tool schemas are budgeted against the active context window.
- **Safety:** paths resolve inside the pinned workspace, symlink escapes are rejected, commands run in their own process group and are killed on timeout or abort, and the approval matrix is covered by Rust tests.

### Workspace Git

A chat whose pinned workspace is inside a Git repository shows a compact **`branch • changes`** pill in the composer's workspace row and in the chat header. The count is the number of changed files. Clicking the pill opens a drawer that reads the workspace through the host's `git` binary; a missing Git install or a folder outside a work tree shows a short empty state, never an error.

- **Changes:** `git status --porcelain=v2 --branch` supplies the branch, the ahead and behind counts and the three groups. Stage or unstage one file, or a whole group, with **Stage all** and **Unstage all**. A discard runs only after the row asks for a second click; an untracked file is deleted the same way. Git lists the files inside a new folder, so each one can be staged or deleted; deleting a whole folder still needs `git clean` in a terminal. Clicking a file opens its unified diff with old and new line numbers, and an untracked file shows its whole content as a new-file diff. The diff header copies the path, copies the diff, or opens the file in a desktop text editor (xed, gedit, kate and similar). The drawer header chooses that editor; **Auto** tries the built-in list, and a chosen editor that cannot start shows a clear error.
- **Commit:** the message box takes a hand-written subject or **AI Generate**, a one-shot request to the running local model that emits no chat events and never enters the history. Commit runs `git commit -m` and reports the new short hash and subject. A commit that a hook, GPG signing or a missing identity rejected shows a short reason instead of the raw Git output. Git commits the whole index, so a workspace that is a subfolder still commits anything else already staged in that repository; a note above the message box says so. The row above the file groups shows the last commit; **Undo** soft-resets it after a second click, so its changes stay staged and nothing is discarded.
- **Review:** the **Review** tab reads one combined diff for every staged, unstaged and untracked file and lists each file above the diff; a click jumps to that file's section. An untracked file appears as a new-file diff, and a file that cannot be read is counted under the totals. A very large diff renders one page at a time.
- **History and branches:** the **History** tab lists the last 15 commits with author and relative time and opens `git show` with its stat and patch. The header switches branches or creates one with `git checkout -b`; a switch that would overwrite uncommitted work is refused by Git's own message, which the drawer shows.
- **Sync:** the status re-reads after `agent:done` and after a whole-run or per-file undo, so the pill follows the agent's edits without a timer. **Send Diff to Chat** appends the current staged, unstaged and untracked diffs to that chat's composer draft, where it can be edited before it costs tokens.
- **Safety:** every command runs in the canonical workspace after the agent's path checks, with a 30 s timeout, `GIT_TERMINAL_PROMPT=0` so no credential prompt can hang the drawer, and colour forced off. Credentials embedded in a URL are dropped from any Git message. A fixed allow-list refuses history-rewriting commands and flags (`push`, `clean`, `reset --hard`, `checkout -B`, `branch -D`, `rm` without `--cached`), and `.git` paths still need approval in Agent mode shell and file calls. The app links no Git library, so the AppImage keeps its glibc 2.35 baseline.

### Codebase symbol search

The composer's workspace row shows a **Symbols** pill beside the Git badge whenever a workspace is pinned. It shows the indexed definition count, or a small spinner and `…` while indexing runs. Clicking it (or pressing `Mod + Shift + O`) opens the Symbols drawer; Escape closes it. The pill and drawer only read the pinned folder and never make a network call.

- **Search and preview:** the Search tab debounces text into the local index and filters by kind (function, method, struct, class, enum, trait, interface, type alias, constant or module). Each row shows the kind, qualified name, `file:start-end` and declaration signature. A single click opens a preview with the full location, signature and short doc comment; **Insert @file:start-end** appends `@path:start-end` to the current chat draft, and a double-click inserts directly. Changing the query or kind clears a stale preview so Insert cannot target a hidden row.
- **Outline:** the Outline tab takes a workspace-relative path, or opens the selected result's file with **Outline file**, and lists that file's definitions in line order. Clearing the path clears the list.
- **What is indexed:** static tree-sitter grammars for Rust, TypeScript/TSX, JavaScript/JSX, Python, Go, C and C++ cover functions, methods, structs, classes, enums, traits, interfaces, type aliases, constants and modules. Spans use 1-based lines, signatures keep the declaration header only, and doc comments keep up to two lines (Python keeps the docstring). Parsing is deterministic and local; hidden folders, `node_modules`, `target`, `.git`, secret files and files over 2 MiB are skipped, with a 20,000-file cap.
- **Cache and incremental updates:** the index lives in memory keyed by canonical workspace root and in `<app data>/symbol-cache/<sha256(root)>.json.gz`, written through a unique temporary file and rename. Re-indexing reuses each file's SHA-256 and parses only new or changed files; a corrupt cache is rebuilt from source. A per-workspace lock serializes full passes, watcher batches and single-file refreshes so a slow walk cannot overwrite a newer edit. Single-file refresh rejects paths that leave the workspace, including symlink escapes.
- **Automatic refresh:** a debounced native filesystem watcher (`notify`) watches the active workspace. Switching folders stops and removes the old watcher, and clearing the workspace stops it through `symbols_unwatch_workspace` even when the folder was deleted on disk, so watchers do not accumulate over a long session. External edits, new files and deletions refresh only their own source paths, reuse the stored SHA-256 and never re-parse unchanged content. Hidden, ignored, secret and non-source events are skipped; a directory-level event runs the normal incremental pass. The watcher emits `symbols://index-progress` with the canonical workspace root when its update finishes, so the composer count follows external edits and an open Symbols drawer reloads its search results or outline automatically.
- **Other refresh triggers:** a new workspace indexes automatically and starts its watcher, `agent:done` and Git drawer refresh/actions re-run the incremental pass, and the drawer's refresh button forces a re-read of the index. The agent calls `reindex_single_file` after a successful file edit or undo; that refresh and the watcher share the same SHA-256 check, so the watcher skips a file the agent just updated.
- **Agent tools and repo map:** `search_symbols` and `get_file_outline` return the same local data in a compact `file:start-end | kind | signature` form. The repo map is capped at 800 tokens, ranks exported definitions first, and is dropped before history when context is tight.
- **Shortcut:** `Mod + Shift + O` opens the drawer from Chat and works while typing in the composer; `Esc` closes the drawer before the global cancel action.

### Local API Gateway

**Settings → Local API Gateway** serves one stable OpenAI-compatible base URL — `http://127.0.0.1:11435/v1` by default, chosen so it never collides with an engine port — to external clients such as Cline, Continue.dev, Cursor, Open WebUI or a plain script, while MikroTitan keeps owning the engine process. The gateway never starts a second engine stack: it asks the supervisor for the active child and forwards to whatever `llama-server` or `janas-server` is already listening on.

- **Routes:** `GET /health`, `GET /v1/health`, `GET /v1/models` and `POST /v1/chat/completions`. `GET /v1/models` lists the local `.gguf` and `.jns` files, so a client can name one directly.
- **Authentication:** when a Local API key is set it is required as a bearer token; the gateway reads the saved key on every request, so editing it changes what clients must send. Upstream requests to the running engine use that engine's launch key instead, so a key change does not break a loaded model until it restarts. **Allow other computers on this network** binds every IPv4 interface over plain, unencrypted HTTP and stays disabled until a key exists; if the saved key is cleared while it is exposed, requests are refused. Leave it off on an untrusted network. The status card shows the API base, the LAN address, the request count, the last error and any context warning.
- **Auto-switch models on request:** when a request names a different local model, the gateway stops the current engine, loads the named file, waits for it to become ready and then forwards the request. The switch goes through the same supervised path as the UI.
- **Context safety:** an HTTP 400 that names a smaller context window is trimmed to fit and retried once, exactly like the in-app proxy.
- **Opt-in context enrichment:** **Inject Persistent Memory** prepends up to 40 Memory Bank facts as `[M1]…[Mn]`, and the selected default Document Vault collections are retrieved for the latest user message as `[D#]` — both budgeted against the running child's real context window. A turn that cannot fit the chunks runs without them and says so instead of failing.
- **Client snippets:** the card includes a ready-to-paste Cline/Continue.dev/Cursor block and an OpenAI Python SDK example using the current base URL, key and model name. The enable and network switches save and restart the gateway immediately; the remaining switches are read on the next request.

### Local document vault (RAG)

The **Knowledge** view builds persistent, local collections from folders and files. Collections are independent of any chat; a chat attaches one or more of them with the composer's **Docs** button, and every turn retrieves only from that scope.

- **What can be indexed:** Markdown (`md`, `markdown`, `mdx`, `rst`), plain text (`txt`, `text`, `log`), source code (Rust, TypeScript/JavaScript, Python, Go, Java, C/C++, C#, Ruby, PHP, Swift, Kotlin, shell, SQL, HTML/CSS, Vue, Svelte, Lua, R and Elixir), structured data (`json`, `toml`, `yaml`/`yml`, `csv`/`tsv`, `ini`, `conf`, `cfg`, `xml`) and text PDFs. Scanned PDFs are reported as unreadable instead of silently producing an empty index. Hidden folders and the same `node_modules` / `target` / `.git` ignore list as project ingestion are skipped.
- **Incremental indexing:** each collection keeps a per-file manifest with modification time and SHA-256. Adding a folder indexes only new or changed files, while **Re-index** re-walks every saved source and skips unchanged ones. Indexing runs on the Rust blocking pool, streams `rag://index-progress`, can be cancelled between files, and keeps completed files. Removing a source or deleting a collection updates the manifest and index immediately.
- **Local hybrid retrieval:** Okapi BM25 ranks exact symbols, names and paths; a 512-dimensional hashed TF-IDF vector cosine ranks paraphrases and prose. Reciprocal Rank Fusion combines the two rankings. There is no embedding server, Python sidecar or network call.
- **Structure-aware chunks:** documents are split on headings and code/data boundaries toward about 420 tokens per chunk (520 maximum, 3 lines of overlap), with the nearest heading and a stable chunk id. Chunks carry their file and 1-based line range.
- **Budgeted citations:** retrieval runs before the prompt is sent, using only what is left of the running engine's real prompt budget after the system prompt, conversation, reply reserve and tool schemas. The selected chunks are appended to the system prompt as `[D1]`, `[D2]`, … and charged to the same token budget; if the context is too tight, the turn runs without vault context and says so rather than failing with HTTP 400.
- **Evidence and pills:** `chat://rag-sources` carries the retrieved chunks, token use and collection names. Inline `[D#]` markers become clickable pills, and a **Docs** row lists the cited files; clicking either opens the source drawer with the collection, path, line range, score and chunk text. The per-chat **Docs** drawer also exposes Top-K (1–16) and Max RAG tokens (128–4000), clamped against the live context window.
- **Agent lookups:** when collections are attached, the agent receives a read-only `search_knowledge_base` tool and can search across its iterations instead of a single prefetched block. The chunks it retrieves are attached to the final `agent:done` payload as `rag_sources`, so the agent's `[D#]` tags are clickable exactly like normal chat; repeated chunks and citation tags are deduplicated so one tag always points at one snippet.
- **Scope hygiene:** attached collection IDs are stored per chat, pruned when a collection is deleted, and shown in the composer's Docs badge. An empty scope means no retrieval, not every collection.

### Smart model companions

Large GGUF models are rarely useful alone. A multimodal build needs a matching `--mmproj` projector before it can read an image, and a small same-family draft model can make generation faster through speculative decoding. The companion manager discovers both from real GGUF metadata instead of filenames alone.

- **Header-only GGUF inspector.** A bounds-checked GGUF v2/v3 reader in `src-tauri/src/companions.rs` reads the magic, version, key/value metadata and tensor directory with `std::io::{Read, Seek}`. It captures `general.architecture`, `general.name`, `tokenizer.ggml.model`, the `tokenizer.ggml.tokens` count, `<architecture>.context_length`, `clip.*` / vision markers and tensor shapes. Parameter counts and vocabulary sizes come from the tensor directory; tensor payloads are never loaded, so a 60 GB file costs the same few hundred kilobytes of reads as a 200 MB one. Results are cached by path, size and modification time.
- **Roles from evidence.** Files are classified as **text model**, **vision model**, **vision projector** (`mmproj` name, `clip` architecture, or a vocab-less file with vision tensors) or **draft-sized** (≤ 3B parameters with a tokenizer). Vision families (Qwen2.5-VL, Qwen3-VL, Gemma 3, LLaVA, MiniCPM-V, Pixtral/Mistral-Small-3, InternVL and others) are normalised for comparison; Gemma 3 1B/270M stay text-only because their files carry no vision tower. A GGUF whose Hugging Face `general.tags` include `image-text-to-text` counts as a vision model even when its projector is a separate mmproj and its own file has no vision tensors to find (Qwen3.5-4B).
- **Safe pairing rules.** A draft model is only offered when its `general.architecture` **and** exact vocabulary size match the main model — a mismatch aborts `llama-server` before it binds its port. Projectors are ranked by family match, shared folder, name overlap and quant (f16, then bf16, then q8_0) and are marked incompatible across families rather than guessed.
- **MTP head role.** A detached `.gguf` head is classified from its header: a block head holds the `nextn` block, while Gemma 4's assistant is a separate model. A `.jns` head is classified by relation and size to its main: the exact `<model>-mtp.jns` is always a sidecar, and any other `.jns` name counts only when a related main is at least four times larger. **Pair MTP** scans the main's folder and repository, copies a native `.jns` head or sends a `.gguf` head to the Compiler. A downloaded head shows **Convert MTP head** in the tray, which converts the main first when needed. **Unpair MTP** removes the sidecar and saved settings; **MTP files** removes the sidecar and any valid heads. The Library and Hub lists hide these files, so a valid main named `...-MTP-Q4_K_M.jns` stays visible.
- **Library badges and drawer.** **Vision ready**, **Missing MMPROJ · Pair**, **Draft paired (+Speculative)** and **Draft available** badges sit on every library row. **Pair** opens a drawer that lists every local projector and draft-sized model with its compatibility reasons, shows the combined **Main + Draft + MMPROJ** footprint with a resident RAM estimate and a fully-offloaded VRAM estimate, and validates the exact tuple before **Use bundle** applies it and restarts llama.cpp.
- **Saved bundles.** A bundle stores `(main_model_path, mmproj_path, draft_model_path, draft_max_tokens, draft_min_tokens, draft_p_min)`. Bundles live in `settings.json`; **Use bundle** sets the llama.cpp model, projector and draft paths in one action, and pressing **Use** on a library model that already has a saved bundle re-applies that bundle's projector and draft paths. Deleting a projector or draft file that an active bundle still binds is refused.
- **Hugging Face bundle inspector.** The download dialog asks the Hub for a repo's tree once, splits `mmproj-*.gguf` files out of the main quantization list, preselects the reference projector (f16 or bf16), shows the combined download size, and queues the main files plus the projector in one download. A non-intrusive hint names a 0.5B / 1B / 1.5B sibling under the same publisher when one exists.
- **Engine wiring and guardrails.** llama.cpp receives `--mmproj`, `--spec-draft-model` (`--model-draft` on older builds), `--spec-type draft-simple` for a plain draft model (the server's own default is `none`, so a draft otherwise loads and is never used) and, when the probed help text advertises them, `--spec-draft-n-max` (default 8), `--spec-draft-n-min` and `--spec-draft-p-min`. Removed legacy spellings such as `--draft-max` stay in `--help` only as "the argument has been removed" notices and are never sent. The composer inspects the active model as soon as an image is attached; if it is a vision model without a bound projector, an inline banner offers **Pair detected MMPROJ** or **Download MMPROJ** and send is blocked until it is resolved. The banner compares the projector the running child was actually started with against Settings, so a projector bound without restarting shows **Restart llama.cpp** instead of letting the request fail on the server. Library **Use**, the composer picker and the Local API Gateway's auto-switch all apply the same rule in Rust (`companions::select_llama_model`), so one model's projector or draft never follows another into a launch.

### Voice input

Voice input is local dictation backed by a managed `whisper.cpp` runtime. It is off until enabled in **Settings → Voice**, where you can install or update `whisper-cli`, download one of four curated GGML models (Tiny English, Base English, Small multilingual, Large v3 Turbo Q5_0), choose a spoken language, and test the microphone. The runtime and models live in the app data directory; on Linux, no system Whisper installation is required.

- **Composer dictation:** the mic button records canonical 16 kHz mono WAV. Use click-to-toggle or hold-to-talk, `Ctrl + Space` to toggle, `Enter` to finish and transcribe, and `Esc` to cancel. Finished text is inserted into the current chat's draft, or sent immediately when **Auto-send transcripts** is enabled and the composer is empty and idle; a non-empty draft or pending images are never discarded. **Strip non-speech annotations** removes Whisper output such as `[BLANK_AUDIO]` and `(music)`.
- **Linux default source:** on Linux the webview's `getUserMedia` path is bypassed. Rust records the Pulse/PipeWire system default through `parec --device=@DEFAULT_SOURCE@`, falling back to `pw-record` when `parec` is absent. This avoids WebKitGTK selecting the first enumerated input instead of the desktop default. Other platforms use the Web Audio path.
- **Microphone test and setup:** Settings → Voice installs the isolated `whisper-cli` runtime with its own libraries and keeps one previous runtime for update rollback. Model downloads show progress and are verified against pinned SHA-256 digests. A four-second mic test exercises the same capture path without transcribing.
- **Audio files:** attach or drop WAV, MP3, OGG or FLAC files up to 200 MB (two per drop); their transcripts are appended to the draft. WebM/Opus is converted in the webview when its decoder is available, because whisper.cpp's release CLI does not decode it.
- **Local only:** audio is normalised to 16 kHz mono WAV and handed to the local `whisper-cli` process; it is never uploaded. Runtime installation and model downloads are explicit actions.

### Live artifacts

Assistant replies that contain a substantial, renderable document get an **Artifacts** button in the chat header and a resizable preview pane on the right. Detection is pure and runs on every streamed delta, so a preview appears while the reply is still arriving.

- **What is detected:** an explicit `<artifact type="…" title="…" id="…">…</artifact>` block wins, and an ordinary fenced block is promoted once it reaches 12 content lines. Types are HTML, SVG, Mermaid, Markdown, JSON and CSV; an unknown fence label is inferred from the body, so an `<svg>` document or a valid JSON object still previews. Content inside a code fence is never mistaken for a tag.
- **Versions:** an artifact `id` keeps its identity across replies, and repeated automatic fences of one type become revisions of the same canvas, so “make the button blue” adds v2. A version selector switches revisions and the **Diff** tab compares the chosen one with its predecessor, with added/removed counts (an LCS line diff, and a prefix/suffix fallback for revisions too large to diff exactly).
- **Preview, Code, Diff:** HTML renders live, SVG and Mermaid render as graphics, Markdown renders as a document, and JSON and CSV open in a table viewer with a row filter and sortable columns (marked when the view is not tabular). The Code tab shows the raw text, and the pane can be dragged wider or narrower.
- **Sandboxed HTML:** generated HTML is served from a dedicated `janas-artifact://` scheme with its own content policy and an iframe that allows scripts only — never same-origin — so a preview has no cookies, storage, parent DOM or Tauri IPC. At most 32 documents or 32 MiB are held in memory, documents are addressed by unguessable tokens registered ahead of time, and external requests are blocked unless you switch network access on for that preview. A console strip lists the page's errors and warnings with their line numbers.
- **Saving:** copy to the clipboard, **Save to workspace** writes straight into the chat's pinned workspace root without a dialog, and **Download** uses the native save dialog with the artifact's own extension. Saves go through a Rust command that requires an already-chosen path, so the model never controls where a file lands. SVG and Mermaid previews also export PNG or SVG.
- **Per chat:** the pane follows the active chat, shows **generating** while a fence or tag is still arriving, and indexes every artifact in the conversation, with a collapsed rail that shows how many the chat holds.

### Chat workspace and MCP

- **Parallel multi-chat replies:** every chat owns its stream state, request id and cancellation flag, so a reply in one chat keeps streaming while you open, switch or reply in another. Deltas, done/error events, notices, retrieved sources, tool approvals and saved transcripts are routed by `chat_id` and `request_id`; interleaved or out-of-order chunks never cross chats, and a finished background reply saves itself. The sessions rail shows an animated spinner with `live` on the open chat's stream and `busy` on background chats. **Stop** and `Esc` cancel only the chat in view. Switching models or engines, changing the remote model, restarting or stopping the engine, or pairing a vision projector while any chat is replying shows an **Active chats running** confirmation; **Stop and continue** aborts active streams and **Cancel** leaves them running. Local concurrency needs **Parallel slots** above 1, and with llama.cpp each slot gets `--ctx-size / slots` tokens.
- **Chat sessions rail** (left, collapsible) with multiple chats, search, rename, pinning, per-chat deletion, per-chat import/export, and a **Memory** tab.
- **Rust-backed chat store (schema v2):** each chat is one JSON file under the app data directory, with images extracted to `assets/<chat-id>/`. Saves are atomic and keep one previous version per chat. Settings → Chat history and backups exposes size stats, whole-shelf export/import, restore of the previous version, and orphaned-image cleanup.
- **Branching and version history:** editing a user turn or regenerating a reply preserves the old suffix as an archived branch. Previous/next arrows switch sibling versions; **Branch** creates a new chat from the selected message's prefix. Branches inherit the source chat's project, workspace and MCP scope but not its draft.
- **Per-chat drafts and context:** composer text and pending images are saved per chat and restored after restart. Attached projects, workspace roots, document collections, system prompts and MCP server scopes are also per chat. Sampling stays global unless the active model's profile or preset overrides it. A debounced save plus close-time flush keeps pending edits from being lost when the window closes.
- **Per-chat system prompt and personas:** the system prompt panel shows whether the chat is using the saved default or its own prompt. **Use default** clears the override, **Make default** copies the current prompt into the default for new and unmodified chats, and **Add a persona** takes a name and a prompt and stores it in a machine-local persona library. The dropdown picks a persona to insert, edit or delete: **Insert** appears whenever the chat prompt differs from that persona's text, so picking one never writes into the prompt by itself and the pick stays put while you edit the prompt by hand. Edits use the same form that adds them and only change the persona library, never the chat prompt; deleting a persona does not alter chats that already use its text. Branches inherit the source chat's prompt.
- **Token-aware context budget:** every send reserves space for the reply, keeps the system prompt and current turn, trims attached project/web context first, then drops or truncates the oldest turns until the prompt fits the **context the running engine was actually launched with**, not an edited setting that has not been restarted. If the current message and system prompt alone cannot fit, the send is stopped before it is added to the transcript, and the input stays editable. The Rust proxy is also a safety net: if either server still returns HTTP 400 with its context size, the prompt is rebuilt around the current turn and retried once automatically. MCP tool definitions count as prompt input too; when an enabled server's schema cannot fit, the turn runs without those tools and the app explains why instead of sending an impossible request.
- **System Telemetry** (bottom, collapsible): a separate **prompt-read** and **reply-write** token ticker, SSD read throughput and IOPS sampled from the engine's `/proc/<pid>/io`, RSS/CPU, GPU/NPU counters from sysfs when the driver exposes them, an estimated RAM-vs-disk layer split, an expert-routing heatmap, and a 64 MB storage benchmark that warns when a drive will bottleneck 48 GB or 70 B+ mixtures.
- **Composer:** a context-window ring next to Send, image attachments with a patch-token estimate, drag-and-drop project ingestion, an Internet toggle, and the per-chat Docs scope with retrieval tuning.
- **Internet pipeline:** DuckDuckGo (with a Bing fallback) → top three pages fetched and converted to text → bundled with the prompt as numbered `[S1]` evidence. A live ticker reports each stage, and the reply carries clickable source badges that open in the system browser.
- **Persistent memory:** the model can call its `save_to_memory_bank` tool to store durable facts in a Rust-managed JSON bank on disk. Facts are recalled by local vector similarity, injected into the next relevant turn, and can be added, corrected, or forgotten from the Memory tab. The system prompt tells the model when to save and forbids storing secrets.
- **Streaming resilience:** the Rust SSE proxy tolerates CRLF, split chunks, raw newline-delimited JSON, malformed frames, final chunks without a newline, reasoning aliases, and content arrays. Malformed chunks are counted instead of crashing the app, and the chat view is wrapped in a render boundary so one bad reply cannot blank the window.
- **Project ingestion:** drop a folder on the window (or pick it) and the studio walks the tree, skips build/vendor noise, and builds a semantic bundle with a token estimate before sending it to the prefill layer.
- **Message actions** under every prompt and reply: copy, edit and resend, delete, branch, and previous/next version arrows for sibling replies.
- **MCP Server Hub:** register stdio servers with arguments, per-server environment variables and an optional working directory. Probes allow 30 seconds for startup, capture stderr and report early exits. Enabled servers' tools are namespaced into the chat model's tool list, executed through the same stdio session during the turn, and shown in the activity drawer. Per-server auto-approve skips the approval card for normal chat tool calls.
- **Per-chat MCP tool scope:** the Tools drawer shows an All/None/count badge, a zero-tools warning, and checkboxes for the enabled servers. An empty selection stores `[]` and sends no MCP tools; leaving the scope untouched means all enabled servers. Scopes are applied to both normal and agent requests. On chat load, servers that no longer exist are pruned and servers re-created under the same name are remapped to their new ID.
- **Themes and settings:** Acid (lime/graphite), Ember (copper/soot) and Tide (cyan/deep water), selectable in Settings and persisted locally. Settings also holds engine and converter binary paths with a `--version` probe, the active `.jns` model, models folder, server host/port, extra arguments, local API key, the optional Hugging Face token, local model scanning, agent preferences, remembered command rules, voice setup, chat-history maintenance and reset-defaults actions.
- **Chat runtime:** per-chat system prompt with a saved default, Temperature (0.0–2.0) and Top-P (0.0–1.0) in every request payload, a live status pill for all four engine states, streaming markdown with reasoning blocks, copy actions, stop generation, token/timing stats, and an automatic engine restart when the active `.jns` model changes.

#### Keyboard shortcuts

Every binding lives in one table (`src/lib/shortcuts.ts`) that both the handlers and the cheat sheet read. `Mod` is `Ctrl` on Linux and Windows and `Cmd` on macOS.

| Shortcut | Action |
| --- | --- |
| `Mod + K`, `Mod + P` | Search chats; also works while typing in the composer |
| `Mod + N` | New chat with the saved default system prompt |
| `Mod + Shift + V` | Knowledge vault |
| `Mod + Shift + M` | Models |
| `Mod + ,` | Settings |
| `Mod + Enter` | Send the current draft |
| `Mod + Shift + A` | Toggle Agent mode |
| `Mod + Shift + I` | Toggle Internet search |
| `Mod + Shift + O` | Open symbol search (Chat view, with a pinned workspace) |
| `Mod + B` | Show or hide the sessions rail (Chat view) |
| `Mod + .`, `Mod + ]` | Show or hide the engine panel (Chat view) |
| `Mod + Space` | Start or finish voice dictation |
| `Esc` | Close the topmost modal or drawer; with nothing open, stop the streaming reply in the open chat or the agent run; while recording, discard the recording |
| `Mod + /`, `?` | This cheat sheet (`?` only outside a text field) |

Chats, inputs and `contenteditable` text own their keystrokes; only bindings marked as global fire inside them. `Enter` finishes a dictation recording while the recorder is capturing.

### Scheduled agent wakeup timers

The **Schedules** view in the left rail runs agent prompts without a user at the keyboard. Each timer is saved on disk, starts its own engine only when it fires, waits for any active user session to finish, and writes its work to a separate `[Auto]` audit chat.

- **Schedule types:** repeat every N minutes or hours, run daily at a local `HH:MM` time on chosen weekdays (no days selected means every day), or fire once at a local date and time. **Run if missed** lets a timer that fell due while the app was closed or the machine slept do one catch-up pass; otherwise a missed timer is marked `skipped` so runs never pile up in a backlog.
- **Scheduler loop and queueing:** a background loop checks enabled timers every 15 seconds. A due timer claims its next run before queueing, waits while a chat stream or agent run is active, and runs one job at a time so scheduled jobs never overlap or interrupt the user. **Run Now** queues the same way; a timer already queued or running is not queued twice.
- **Just-in-time model loading:** the run reuses a **Ready** engine with the same kind and model, or starts the configured engine with the timer's model, context size and llama.cpp companions (vision projector, draft model, MTP head, draft max) and waits up to 240 seconds for **Ready**. A timer can also choose **Remote Link** with a saved profile and an optional Model ID override, connecting the Link on demand instead of loading a local model. It applies the timer's sampling values (Temperature, Top P, Top K, Max tokens) and optional extra system prompt to that run only. The saved model selection in Settings is not changed.
- **Unload after run:** when **Unload model after task completes** is on (the default), the engine stops after the run only if no chat stream, agent run or other user activity happened in the last 5 minutes. The backend records user activity when a chat stream or agent run starts and refreshes it when either finishes, so a session that just ended keeps the model loaded.
- **Audit chats:** every run saves a new schema-v2 chat session titled `[Auto] <Task Name> - <Date/Time>` with a JSON `agentTrace` (plan, reasoning, tool calls with arguments, risk and outputs, blocked calls, compaction, final answer and stop reason), the timer's workspace root, MCP server IDs and names, and an `auto_schedule_id` marker. Past audit chats stay in chat history after a timer is deleted, and **Open audit chat** jumps to the latest one.
- **Unattended guardrails:** each timer stores **Max agent steps** (default 10, limit 100) and **Execution timeout (seconds)** (default 300, range 10–7200). Scheduled runs use tighter file guardrails by default: **Max new files / run** is 5 and **Shell file-spike limit** is 10; the editor accepts optional overrides (blank uses the default, `0` disables the cap for that timer). When the timeout expires, the run is cancelled and the trace records the timeout. The unattended tool policy offers **Destructive** (read-only tools and workspace edits; shell commands and mutating tools are skipped) and **Auto** (workspace edits and shell commands allowed; irreversible and mutating MCP tools are skipped). Tools that would need an approval card are skipped instead, and the model receives a blocked observation so it knows the call did not run.
- **MCP least privilege:** the timer stores an explicit snapshot of each chosen MCP server (ID, name, command, arguments, environment and working directory) together with its allowed tool names. Only the checked tools are advertised to the run, and a server with no checked tools exposes nothing. The editor probes a server to list its tools; read-only MCP tools are allowed under both policies, while mutating or destructive MCP tools are skipped while unattended.
- **Crash-safe storage:** each timer lives in `schedules/<id>.json` under the app data directory, written with atomic temp-file renames and a newest-good copy in `schedules/backups/`, like the chat store. A timer deleted during a run is not recreated when that run finishes.
- **View and events:** timer cards show a switch, the live **Next run** countdown, the **Last run** status badge and error text, the engine and model, workspace, tool scope, step/time limits and unload mode, with **Run Now**, **Open audit chat**, **Edit** and **Delete** actions. The editor validates the name, prompt, interval, daily time, one-time date, step limit and timeout before saving. `schedule://run-queued`, `schedule://run-started` and `schedule://run-finished` reload the list, refresh chat history and show toasts when a timer starts or finishes (including skipped and failed runs).

### Privacy and network access

MikroTitan has no accounts, analytics, crash reporting or telemetry upload. Chat history, images, project bundles, document-vault collections and memory facts are written to the local app data directory, and runtime settings to the platform config directory; small UI preferences such as the theme, agent defaults, the saved default system prompt and personas live in local storage. Voice audio is captured and transcribed locally by the managed `whisper-cli`; recordings are not uploaded and are not added to chat history. The transcript becomes a draft or chat message under the same local storage rules. The settings file (which may contain the local API key and Hugging Face token) and the agent approval-rule file are restricted to the owner on Unix. The engine runs locally and binds to loopback by default. A Server address outside loopback is reduced to `127.0.0.1` with a warning unless the engine received a usable Local API key and its build can enforce it; extra engine arguments and inherited or saved environment variables cannot change `--host`, `--port`, `--api-key`, `--api-key-file` or the key variable. The Local API key reaches the engine through its own environment variable (`LLAMA_API_KEY` or `JANAS_API_KEY`), not through the command line. The engine, agent, Git commit draft, capability probes and gateway upstream requests authenticate with the key the running child was launched with. Changing the saved Local API key applies to gateway clients at once and to engines at the next launch. The webview's CSP only permits its own origin, Tauri IPC and the local dev server, so network calls happen in the Rust backend. The optional Local API Gateway also binds to loopback by default. Generated HTML artifacts preview inside a sandboxed frame on their own scheme with no network access unless you turn it on for that preview explicitly. **Allow other computers on this network** serves it over plain, unencrypted HTTP on every IPv4 interface (requests still require the Local API key), so enable it only on a trusted network.

**Remote Link (Link mode)** sends chat, agent, scheduled and benchmark requests, the optional API key and custom headers to the base URL saved in the selected profile. The API key is stored in `settings.json` (owner-restricted on Unix) and never exposed to the webview; connection tests and model listing run in Rust. The UI shows a warning badge when an API key is set on a plain `http://` URL outside localhost, private LAN and Tailscale ranges.

**Engine setup runs automatically at startup**, whether or not you open Settings. On every launch the app detects the host and checks GitHub for the latest llama.cpp release, so setup alone reaches `api.github.com` even if you never download a model; the app update check adds one more release lookup per startup. It looks up Janas releases only when its managed Janas tools are missing or unusable, and it downloads a binary only when one needs installing or you press **Retry setup**. Whisper's runtime and models are downloaded only when you press **Install** or **Download** in Settings → Voice. Apart from those explicit setup actions and the startup checks, the remaining network features are user-triggered:

| Feature | What is sent | Destination |
|---|---|---|
| App update check | An automatic release lookup at every startup and when you press **Check for updates**; an AppImage download when you press **Download & install** | `api.github.com` and GitHub release assets |
| Engine setup | An automatic release lookup at every startup; binary downloads when an engine needs installing, or when you retry setup | `api.github.com` and GitHub release assets |

| Voice setup and models | A whisper.cpp release lookup and runtime download when you press Install; the selected GGML model from Hugging Face when you press Download. Audio and transcripts are never uploaded | `api.github.com`, GitHub release assets and `huggingface.co` |
| Model search and download | Search terms, the selected repository/file, and the optional Hugging Face token when one is configured | `huggingface.co` |
| Web search, with **Internet** on | The search query, then the result pages it reads | DuckDuckGo (Bing fallback) and those result sites |
| Opening a citation | The URL you click | Your default browser |
| Remote Link (Link mode) | Chat, agent, schedule or benchmark requests, the optional API key and custom headers when you press Test & Fetch Models or Connect | The base URL you configure for the selected profile |

**System Telemetry** is sampled locally from the engine process and the kernel and is never uploaded. In Link mode, remote latency and prompt/reply throughput are derived locally from the chat stream, and local RAM/VRAM/disk cards read `N/A (Remote)`.

MCP servers run as local stdio processes. The app does not proxy their traffic, so a server can make its own network calls; register only servers you trust. Agent `run_command` executes on this machine under the approval policy you choose. Tool output is scrubbed for likely secrets before it reaches the trace or model, and sensitive paths (`.env`, `.git`, SSH keys, cloud credentials) always require approval, even under full auto.

## Requirements and building from source

### Requirements

- **Tested platform:** Linux x86-64, running the AppImage built below. This is the only bundle target in `tauri.conf.json`; the build and runtime checks below were run on it.
- **Untested platforms:** the engine and provisioning modules contain macOS and Windows paths, but no macOS or Windows installer is configured or tested here. Treat those paths as unverified.
- Rust 1.77.2+ and Node 18+.
- **Tauri 2.12.6**, pinned in `src-tauri/Cargo.lock`. This release fixes the webview-manager event-emit deadlock that could freeze the window while the `tracing` feature was enabled; keep the lockfile at 2.12.6 or newer.
- For voice input on Linux, at least one of `parec` (usually from `pulseaudio-utils`) or `pw-record` (usually from `pipewire-bin`). The app prefers `parec` and falls back to `pw-record`. Whisper itself is downloaded by the app on demand.
- WebKitGTK 4.1 / GTK3 development packages, plus the GStreamer plugins that
  `bundleMediaFramework` copies into the AppImage:

```bash
sudo apt install build-essential pkg-config file libwebkit2gtk-4.1-dev \
  libgtk-3-dev librsvg2-dev libayatana-appindicator3-dev patchelf libfuse2 \
  gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
  gstreamer1.0-alsa gstreamer1.0-pipewire
```

The GStreamer runtime set covers PulseAudio/PipeWire/ALSA capture and the
WAV/MP3/OGG/FLAC decoders used for audio attachments. The bundler copies the
plugins installed on the build host; `-dev` packages are not needed for them.

`libayatana-appindicator3-dev` provides the AppIndicator library that the
tray icon loads at runtime and that the AppImage build packages. A Linux
desktop panel with StatusNotifier/AppIndicator support is required to display
the icon; GNOME needs an AppIndicator extension.

- A local Janas build is optional: startup setup downloads the current release. For a manual install, upstream's release tarball provides `janas-server`, `janas-chat`, `gguf2jns`, `janas-mcp`, `jns_planes` and the shared libraries:

```bash
curl -LO https://github.com/prabanta-dev/janas/releases/latest/download/janas-linux-x86_64.tar.gz
tar xf janas-linux-x86_64.tar.gz
```

> Upstream Janas is an early, experimental engine whose CLI and API change without notice. Verify flags against the release you install. Point the studio at a server that implements `POST /v1/chat/completions` and `GET /health`, which is the contract used here.

### Run from source

```bash
npm install
npm run tauri dev
```

The Vite dev server runs on `http://localhost:1420`; the Rust backend owns the window and the engine processes.

### Build an AppImage

Build on **Ubuntu 22.04** (or another system with the same glibc 2.35 baseline and WebKitGTK 4.1). An AppImage does not bundle glibc, so it can only be as old as the build host; an AppImage built on Ubuntu 24.04 or Linux Mint 22 needs glibc 2.39 and will not start on Ubuntu 22.04, which is what AppImageHub tests.

```bash
npm run appimage
```

The build ends with `scripts/check-appimage-glibc.sh`, which extracts the AppImage and fails if any bundled ELF file needs a glibc newer than 2.35. For a local-only build on a newer host, `APPIMAGE_MAX_GLIBC=2.39 npm run appimage` overrides the guard; do not upload that artifact. For a release build on a newer host, use the Docker target below.

The artifact is written to:

```text
src-tauri/target/release/bundle/appimage/MikroTitan_0.3.9_amd64.AppImage
```

Run it with `chmod +x` and execute directly. The image bundles its WebKitGTK/GTK runtime libraries (verified with `ldd` on the extracted payload); a graphical Linux session with working display and GPU drivers is still required. The build script also extracts the finished payload and fails if `libayatana-appindicator3` is missing, because the tray loads it at runtime.

For releases, open **Actions → Build AppImage → Run workflow**, choose the branch with the release (or `main` after merging), and set the release tag (for example `MikroTitan`) to replace that release's AppImage asset with the Ubuntu 22.04 build. Leave the tag empty to only download a workflow artifact. The workflow is manual (`workflow_dispatch`); pushing or merging does not start it, and the tag must already have a GitHub Release because the workflow uploads with `gh release upload`.

### Build the AppImage with Docker (Ubuntu 22.04)

If Docker is installed but the host is not Ubuntu 22.04, build the release artifact in a jammy container:

```bash
npm run appimage:docker
```

This uses `Dockerfile.appimage` and writes `release/MikroTitan_0.3.9_amd64.AppImage`. The first run installs the toolchain and compiles the Rust dependencies; later runs reuse the BuildKit Cargo cache. On a small Docker Desktop VM, run `CARGO_BUILD_JOBS=2 npm run appimage:docker`; the script passes the limit into the build. The container uses the same dependency set as the **Build AppImage** workflow, runs both `scripts/check-appimage-glibc.sh` and the tray library presence check before the artifact leaves the build stage, and the wrapper checks glibc again on the host.

### Publishing an update

The updater compares the release with the version compiled into the app, so **a rebuild under the same version is not offered to existing installs**. To publish an update:

1. Bump the version with `npm version <version> --no-git-tag-version`, update `src-tauri/Cargo.toml` and `src-tauri/tauri.conf.json` to match, then run `cargo check` so `Cargo.lock` picks up the new package version.
2. The build script reads the version from `src-tauri/tauri.conf.json`, so no artifact filename needs editing. Both AppImage build targets also run the build script's version check, which fails before building if `package.json`, `package-lock.json`, `Cargo.toml`, `Cargo.lock` or `tauri.conf.json` disagree.
3. Commit and merge.
4. Run **Actions → Build AppImage** on the release branch (or `main` after merging) with the release tag (`MikroTitan`), or build with Docker and upload it yourself.
5. Confirm the release is published — not a draft or pre-release — and its asset name carries the new version.

With the rolling `MikroTitan` tag there is no semantic version in the tag, so the updater reads it from the asset filename. A release tag such as `v0.3.9` supplies the version directly. The workflow replaces an asset on an existing release; create the GitHub Release once if it does not exist yet. No manifest or signing step is involved. Older AppImage assets may stay on the rolling release; the updater only offers an x86-64 asset whose filename matches the release version.

Upload a local Docker build with the GitHub UI (**Releases → the release → Edit → Attach binaries**) or:

```bash
gh release upload MikroTitan release/MikroTitan_0.3.9_amd64.AppImage --clobber
```

Older builds see the release on their next startup check. The artifact details in the [Verification summary](#verification-summary) describe the historical local Docker build that was inspected; an Actions rebuild uses the same base image but is not byte-identical, so compare the published asset's SHA-256 if you want the README to name it exactly.

### Dual-engine integration harness

The mock-runtime harness uses Tauri's `MockRuntime` and compiles a dependency-free fake server into a temporary managed bin directory as both `llama-server` and `janas-server`. It starts llama.cpp, switches to Janas through the real `EngineManager`, switches back to llama.cpp, and exercises process-group shutdown, log forwarding, `/health` readiness, `/metrics` telemetry and active-engine events without a model, GPU or external service.

```bash
./scripts/run-dual-engine-harness.sh
```

The failed-update test in `src-tauri/src/engines/binary.rs` installs a deliberately silent binary, verifies that it fails the probe, and asserts that the previous binary and executable permissions are restored.

## Architecture and IPC reference

`EngineRunner` is the trait both engines implement, and its surface is intentionally identical:

```rust
#[async_trait]
pub trait EngineRunner: Send + Sync {
    async fn spawn_process(&self, app: &AppHandle, settings: &AppSettings) -> AppResult<EngineLaunch>;
    async fn kill_process(&self, app: &AppHandle, launch: &EngineLaunch) -> AppResult<()>;
    async fn monitor_telemetry(&self, app: &AppHandle, launch: EngineLaunch) -> AppResult<()>;
}
```

<details>
<summary><strong>Source directory tree</strong></summary>

```text
src/
  types.ts                 shared IPC and UI types
  lib/api.ts               typed invoke wrappers + event names
  lib/chatSessions.ts      session normalization, branching, versions, drafts
  lib/mcpScope.ts          per-chat MCP filtering, request inputs, reconciliation
  lib/rag.ts               citation pills, per-chat retrieval tuning and scope helpers
  lib/artifacts.ts         artifact detection, versioning, diffing and CSV parsing
  lib/shortcuts.ts         every keyboard binding and the cheat-sheet data
  lib/schedules.ts         timer schedule, countdown and last-run formatting helpers
  lib/janasCalibration.ts  calibration status, pass, duration and action helpers
  lib/remoteLink.ts        Remote Link presets, URL/profile normalization, HTTP warning and telemetry helpers (plus the fetched-model cache)
  hooks/                   engine, settings, chat, agent, downloads, converter, voice, remote models
  components/chat/         workspace, messages, composer, agent trace, MCP drawer, symbol drawer, sessions rail
  components/artifacts/    artifact pane, sandboxed HTML frame, Mermaid/SVG and CSV viewers
  components/schedules/    wakeup timer cards and the schedule editor
  components/benchmark/    suite configurator, live progress, result matrix
  components/knowledge/    knowledge vault, Docs drawer, source drawer
  components/models/       marketplace, library, download dialog/tray
  components/mcp/          server hub
  components/converter/    compiler form and console
  components/settings/     runtime, theme, voice, updates, and chat-history panels
src-tauri/src/
  main.rs                  Tauri setup, state, command registration
  engine.rs                Janas lifecycle, per-chat SSE proxy and stream registry, knowledge retrieval and tool loop
  agent.rs                 agent loop, workspace tools, approvals, approval rules and safety
  agent/checkpoint.rs      per-run file pre-images and undo state
  agent/shell_guard.rs     destructive-command and shell-wrapper guard for approvals
  symbols.rs               local tree-sitter symbol index, gzip cache, search, outlines and repo map
  schedules.rs             wakeup timer store, scheduler loop, JIT loader, unattended runs and trace reconstruction
  rag.rs                   local document vault: indexing, hybrid retrieval and citations
  engines/                 dual-engine supervisor, Janas/llama adapters, binary installer
  linux_media.rs           WebKitGTK media-capture permission and stream setup
  native_audio.rs          Linux default-source capture (parec, then pw-record)
  whisper.rs               managed whisper.cpp runtime, WAV normalisation and transcription
  chat_store.rs            schema-v2 chat sessions, assets, backups, export/import
  mcp.rs                   stdio MCP client/runtime and probes
  provision.rs             startup hardware detection and engine provisioning
  tray.rs                  system tray menu, show/hide window and quit handshake
  updater.rs               GitHub release checks, AppImage staging/swap and restart cleanup
  updater/relaunch.rs      clean AppImage child environment, working directory and close-on-exec
  companions.rs            GGUF header inspector, projector/draft pairing, saved bundles
  converter.rs             janas-convert job runner and output checks
  conversion_plan.rs       pure GGUF → JNS pre-flight: architecture, shards, MTP and space
  huggingface.rs           Hub search, quant discovery, downloads
  janas_catalog.rs         built-in Janas catalog and janas-get bridge
  mtp_head.rs              detached MTP head classification, pairing and removal
  capabilities.rs          runtime sampling-capability probing
  settings.rs              persisted config, Hugging Face token, binary resolution, probing
  memory.rs                persistent memory bank + save_to_memory_bank handler
  gateway.rs               local OpenAI-compatible API gateway
  benchmark_runner.rs      side-by-side benchmark suite runner
  fit.rs                   hardware profile, four-tier fit estimate and Auto-Tune
  gpu_doctor.rs            read-only GPU, driver, backend and CUDA diagnosis
  model_import.rs          LM Studio and Ollama model import
  sandbox.rs               bubblewrap agent-shell sandbox detection
  artifact_frame.rs        sandboxed artifact preview origin and document store
  desktop_launcher.rs      desktop entry repair, sync and creation
  system.rs                telemetry, benchmark, ingest, web search, library, model verify/delete, MCP, source opener
  error.rs                 serializable command errors
```

</details>

<details>
<summary><strong>Rust engine modules</strong></summary>

- `src-tauri/src/engines/mod.rs` — `EngineRunner` trait, `EngineKind`, `EngineSupervisor`, the `tokio::sync::Mutex` state machine, managed-path helpers, process-group cleanup, CLI probing, log forwarding and telemetry.
- `src-tauri/src/engines/llama.rs` — version/help probe, argument adapters for legacy, transitional and modern llama.cpp builds, health/`/metrics` polling, GPU layers, context, Flash Attention, KV cache K/V, Top-K, jinja, metrics and shared-library resolution.
- `src-tauri/src/engines/janas.rs` — wraps the original `EngineManager` without removing its log promotion, health checks or SSE proxy; it prefers `bin/janas-server` when that managed binary exists, the launch path applies Janas's `JANAS_ATTN` and `JANAS_KV` environment overrides, and the calibration proxy forwards status and start/retune/stop/keep to the loopback server with the launch API key.
- `src-tauri/src/engines/binary.rs` — streaming downloader, ZIP/tar.gz/single-executable extraction with path traversal and size guards, `0o755` permissions, one-step backup, post-install probe, automatic restore on failure, manual rollback and managed-binary probe.
- `src-tauri/src/provision.rs` — startup hardware detection, GitHub release/asset selection, Janas multi-binary provisioning, cache preparation and the JSON setup report.
- `src-tauri/src/engine.rs` — spawns `janas-server`, publishes the four engine states, streams stdout/stderr to `engine://log`, promotes state from log lines, stops with `SIGTERM` (or `kill` on Windows), waits six seconds, then force-kills, and proxies `POST /v1/chat/completions` with `stream: true` by parsing SSE in Rust and emitting `chat://delta`, `chat://done`, and `chat://error`. A stream registry keyed by request id and chat id lets several chats stream at once; every event carries `chat_id` and `request_id`, `cancel_chat` cancels one request, one chat or both without touching other chats, and an engine switch or stop aborts every active stream before the child exits. This avoids CORS and keeps the engine on loopback unless a LAN Server address is protected by a Local API key.
- `src-tauri/src/converter.rs` — launches the converter with `--input <gguf> --output <jns>`, or positional arguments when the binary is upstream's `gguf2jns`. Tracks stdout/stderr, parses percentages, emits `convert://log`, `convert://progress`, `convert://started`, and `convert://finished`, and supports cancel.
- The `save_to_memory_bank` tool runs a bounded tool loop: streamed `tool_calls` are reassembled by index, validated, executed against the on-disk memory bank, and returned to the model for a follow-up reply. Malformed tool arguments become a normal tool error the model can correct instead of terminating the stream. Cancellation drops the HTTP stream promptly.

New UI pieces: `chat/SessionsRail`, `chat/EnginePanel`, `chat/LinkConnectionCard`, `ui/EngineStatusPill`, `chat/JanasCalibrationCard`, `chat/TelemetryPanel`, `chat/TokenTicker`, `chat/Composer` (multimodal), `chat/AgentTrace`, `chat/McpLogDrawer`, `chat/SymbolsDrawer`, `models/ModelLibraryView`, `mcp/McpView`, `settings/ThemePicker`, `settings/VoiceSettings`, `settings/UpdatePanel`, and `settings/ChatHistoryPanel`.

Voice capture lives in `hooks/useVoiceRecorder.ts`. On Linux it delegates to the native commands; elsewhere it uses Web Audio and encodes the same canonical WAV before invoking Whisper.

</details>

<details>
<summary><strong>IPC commands</strong></summary>

| Command | Purpose |
| --- | --- |
| `start_engine`, `stop_engine`, `get_engine_status` | process lifecycle |
| `switch_engine(engine)` | `"janas"`, `"llama"`, `"remote"` or `"none"`; performs mutual exclusion |
| `get_active_engine` | active engine metadata (including the Remote Link base URL) |
| `remote_list_profiles`, `remote_save_profile(profile)`, `remote_delete_profile(profile_id)` | list, normalize and save, and delete saved Remote Link profiles |
| `remote_test_connection(profile)`, `remote_list_models(profile_id)` | test a profile and return available models/context, or list models for a saved profile |
| `get_janas_calibration`, `start_janas_calibration(retune)`, `stop_janas_calibration`, `accept_janas_calibration_hardware` | read Janas calibration state; start or retune, stop, or keep tuning after a hardware change |
| `stream_chat(request, chat_id?, request_id?)`, `cancel_chat(request_id?, chat_id?)` | SSE proxy and per-chat cancellation; ids inside the request are used when top-level ids are omitted, and cancelling one chat or request leaves other streams running |
| `start_conversion`, `cancel_conversion` | converter lifecycle |
| `search_models`, `list_model_quants`, `get_model_card`, `get_model_card_image` | Hugging Face metadata, the on-demand model card and its images |
| `start_download`, `cancel_download`, `pause_download`, `resume_download` | downloads and pause/resume |
| `start_head_conversion`, `start_download_head_conversion`, `inspect_jns_mtp` | detached MTP head conversion and inspection |
| `conversion_preflight`, `get_janas_catalog`, `catalog_quants` | read-only GGUF → JNS plan, the built-in/CLI Janas catalog and its quantizations |
| `get_settings`, `save_settings`, `probe_binary`, `scan_local_models` | configuration |
| `get_telemetry`, `benchmark_storage` | hardware sampling and drive test |
| `ingest_project`, `web_search`, `transcribe_audio`, `transcribe_audio_file` | project, web and speech pipelines |
| `save_to_memory_bank`, `memory_list`, `memory_update`, `memory_delete`, `memory_clear` | persistent memory bank |
| `open_external` | open a citation in the system browser |
| `library_models`, `mcp_probe` | local model shelf with thinking/tool badges and MCP handshake with stderr/exit diagnostics |
| `get_backend_capabilities` | dynamic sampling-control availability from the active engine |
| `download_and_extract_binary(engine_type, download_url)` | install or update a managed binary |
| `rollback_binary(engine_type)` | restore the single `.bak` and its libraries |
| `probe_managed_binary(engine_type)` | probe the installed binary without launching it |
| `get_engine_setup_status` | return the latest hardware/provisioning report as JSON |
| `rerun_engine_setup` | re-run detection and provisioning (forced update/retry) |
| `check_app_update`, `install_app_update` | check published GitHub releases and download, verify and swap in a newer AppImage |
| `restart_app`, `take_app_update_notice` | restart into the installed AppImage after stopping children; drain the queued startup update notice |
| `quit_app` | exit after the tray Quit handshake has flushed dirty chat sessions |
| `get_whisper_status`, `install_whisper_binary`, `download_whisper_model`, `cancel_whisper_download` | Whisper runtime/model management and progress |
| `start_native_capture`, `stop_native_capture`, `cancel_native_capture`, `native_capture_level` | Linux default-source microphone capture and live meter |
| `chat_sessions_list`, `chat_session_save`, `chat_session_delete`, `chat_asset_data_url` | schema-v2 session store and image assets |
| `chat_export_session`, `chat_import_session`, `chat_branch_session`, `chat_export_all`, `chat_import_all`, `chat_backup_list`, `chat_restore_backup`, `chat_store_gc`, `chat_store_stats` | branching, backup, export/import and maintenance |
| `verify_local_model`, `delete_local_model` | SHA-256 verification and model deletion |
| `agent_start`, `agent_resolve_approval`, `agent_abort` | agent run, approval decisions and cancellation |
| `agent_validate_workspace` | canonicalize and validate a workspace folder before it is pinned |
| `agent_approval_rules`, `agent_forget_approval_rule`, `agent_clear_approval_rules` | list, revoke and clear remembered shell commands for a workspace |
| `agent_undo`, `agent_undo_file`, `agent_keep_file`, `agent_undo_availability`, `agent_undo_state` | per-run and per-file agent undo |
| `symbols_index_workspace`, `symbols_search`, `symbols_file_outline`, `symbols_repo_map`, `symbols_clear_cache`, `symbols_unwatch_workspace` | local tree-sitter index: index or refresh a workspace, search symbols, get a file outline, build a token-budgeted repo map, clear the cache and stop the active workspace watcher |
| `schedule_list`, `schedule_save`, `schedule_delete`, `schedule_run_now` | list, create/update and delete wakeup timers; queue a timer for immediate unattended execution |
| `git_status`, `git_diff`, `git_review_diff`, `git_show`, `git_stage_files`, `git_unstage_files`, `git_discard_file`, `git_commit`, `git_log`, `git_branches`, `git_checkout`, `git_draft_commit_message` | workspace-scoped Git through the host binary: status, diffs, staging, commit, history and branches |
| `rag_list_collections`, `rag_collection_detail`, `rag_create_collection`, `rag_delete_collection`, `rag_index_paths`, `rag_reindex_collection`, `rag_cancel_index`, `rag_query`, `rag_remove_path` | local document vault collections, indexing and retrieval |
| `benchmark_workload_presets`, `start_benchmark_suite`, `cancel_benchmark`, `list_benchmark_suites`, `delete_benchmark_suite`, `export_benchmark_markdown` | side-by-side benchmark suites, history and Markdown export |
| `start_gateway`, `stop_gateway`, `get_gateway_status` | local OpenAI-compatible API gateway |
| `artifact_save_file`, `artifact_register_frame` | native artifact save and sandboxed preview registration |
| `get_hardware_profile`, `estimate_quant_fit`, `auto_tune_for_model` | hardware profile, four-tier fit estimate and Auto-Tune |
| `run_gpu_doctor` | read-only GPU, driver, backend, CUDA and offload check with a fix per warning |
| `scan_importable_models`, `import_local_models` | LM Studio / Ollama scan and hardlink-or-copy import |
| `get_sandbox_status` | bubblewrap availability and mode for the agent shell |
| `inspect_repo_bundles`, `inspect_gguf_companion`, `inspect_model_companions`, `library_companions`, `pair_model_companions`, `validate_model_bundle`, `save_model_bundle`, `delete_model_bundle`, `apply_model_bundle`, `choose_llama_model`, `update_live_lora_scales` | companion inspection, live LoRA scales, bundle validation and the one-model launch rule |
| `get_model_profile`, `save_model_profile`, `reset_model_profile`, `list_model_profiles`, `save_global_default_profile`, `activate_local_model`, `list_model_presets`, `save_model_preset`, `activate_model_preset`, `delete_model_preset` | per-model settings profiles and named presets: engine flags, sampling, the Janas expert cache, companion pairing and the global baseline |
| `library_disk` | model folder size and free disk space |
| `list_update_backups`, `preview_update_cleanup`, `revert_app_update`, `restore_update_park`, `cleanup_update_backups` | managed AppImage recovery points and cleanup |
| `get_desktop_launcher_status`, `repair_desktop_shortcuts`, `create_desktop_shortcut` | desktop entry repair, sync and creation |

</details>

<details>
<summary><strong>Events</strong></summary>

| Event | Payload |
| --- | --- |
| `engine://status` | full `EngineSnapshot` |
| `engine://active` | `ActiveEngineInfo` or `null` |
| `engine://log` | stream, line, timestamp |
| `engine://telemetry` | Tokens/s, KV usage, SSD read throughput/IOPS and RSS |
| `engine://adapter-warning` | Unknown CLI layout warning with version and adapter name |
| `engine://binary-progress` | Download/extract/install phase and percentage |
| `engine://exited` | Process exited; the UI refreshes the snapshot |
| `setup://status` | Current `SetupReport` during startup or a manual retry |
| `app://update-available` | `UpdateInfo` for a newer published release found at startup |
| `app://update-progress` | update download, verify and install phase, bytes and percentage |
| `app://quit-requested` | tray Quit request with `source: "tray"`; the webview flushes and calls `quit_app` |
| `chat://delta` / `chat://done` / `chat://error` | per-chat streaming reply lifecycle; payload includes `chat_id` and `request_id` |
| `memory://changed` | the full memory list after a model or user write |
| `convert://log` / `convert://progress` / `convert://finished` | build console |
| `download://progress` | aggregate download status |
| `whisper://progress` | Whisper runtime install or model download phase, bytes and percentage |
| `chat://notice` / `chat://tool-approval` | context/tool notices and MCP approval requests, keyed by `chat_id` and `request_id` |
| `chat://rag-sources` | retrieved document chunks, token use, collection names and the owning `chat_id` |
| `rag://index-progress` | collection index phase, file/chunk counts and percentage |
| `symbols://index-progress` | canonical workspace root, symbol index phase (scanning, indexing, writing, done), indexed/total files and symbol count |
| `mcp://activity` | MCP handshake and tool activity |
| `benchmark://progress` / `benchmark://finished` | benchmark phase, live tok/s, RSS and read throughput, then the finished suite |
| `gateway://status` | gateway running state, API base, LAN exposure, request count, last error and context warning |
| `model-import://progress` | LM Studio / Ollama import scan progress |
| `agent:plan` / `agent:thought` / `agent:tool_start` / `agent:tool_result` | agent plan, live reasoning and tool steps |
| `agent:approval_needed` / `agent:context_compacted` / `agent:done` / `agent:error` / `agent:notice` | agent approvals, compaction and completion; `agent:done` also carries the run's `rag_sources` |
| `schedule://run-queued` / `schedule://run-started` / `schedule://run-finished` | wakeup timer queued, started and finished (with task ID, name, status, audit session ID, message and time) |

The OpenAI-compatible `/v1/chat/completions` SSE proxy is reused for both engines. It accepts a `top_k` integer in the request payload and routes to the active engine's host and port instead of assuming Janas is running on the settings port.

</details>

## Notes, limitations and verification

### Verification summary

The **parallel multi-chat** revision passed with parallel chat execution on llama.cpp, Janas and Remote Link. `npm run check`, `npm test` (38 files, 324 tests), `cargo check --manifest-path src-tauri/Cargo.toml`, `cargo test --manifest-path src-tauri/Cargo.toml` (729 passed, 5 ignored) and `./scripts/run-dual-engine-harness.sh` (1 passed, 2 ignored) passed. The rebuilt Ubuntu 22.04 AppImage is `release/MikroTitan_0.3.9_amd64.AppImage` (97,229,304 bytes; SHA-256 `95ac99cbc0ae36357d8fa833829978073c381e191eb5ccd6ec7fec622e94a783`), and its glibc check reported a maximum requirement of 2.35. UI smoke tests used a local `llama-server` with two slots, `janas-server` v2026.12.16 with `Qwen3.8-4B-Heretic-Q4_K_M.jns` (`--parallel 2 --ctx 16384`, CPU), and a loopback Remote Link endpoint with two slots. In each, two chats streamed concurrently, switching chats worked, the sessions rail showed `live` on the open stream and `busy` with a spinner in the background, and Stop and `Esc` cancelled only the viewed chat while its sibling kept growing. The model and engine switch dialogs showed **Active chats running**, and **Cancel** kept the active streams running. Tests cover interleaved and out-of-order deltas, per-chat cancellation isolation, switching engines aborting every active stream, parallel slot flag adaptation, per-slot context reporting and fit accounting.

The **0.3.9** build repeated the Ubuntu 22.04 Docker path on 2026-12-28 with the AppImage restart relaunch fix, the system tray and the real Quit action. The version guard reported `0.3.9` for all six manifest entries, the glibc 2.35 check passed in the container and on the host, `npm run check`, `npm test` (37 files, 317 tests), `cargo check --manifest-path src-tauri/Cargo.toml`, `cargo test --manifest-path src-tauri/Cargo.toml` (711 passed, 4 ignored) and `./scripts/run-dual-engine-harness.sh` passed. The local artifact is `release/MikroTitan_0.3.9_amd64.AppImage` (97,221,112 bytes; SHA-256 `372c3866dbd12c60102e31d190aa16316367c3c3435d464afbe271404ed8f54f`). Payload checks found `usr/lib/libayatana-appindicator3.so.1` with its bundled `$ORIGIN` dependencies (`libayatana-indicator3.so.7`, `libdbusmenu-gtk3.so.4`, `libdbusmenu-glib.so.4` and the GTK/GLib set), `MikroTitan 0.3.9` and `MikroTitan/0.3.9` in the binary, the `quit_app`, `app://quit-requested`, tray menu label and `Could not launch the new AppImage` strings, matching LICENSE and THIRD_PARTY_NOTICES files, only `janas-studio` in `usr/bin` and no `fake-llama-server`. The bundled `libsystemd.so.0` stays in the payload; a control launch with that payload directory in `LD_LIBRARY_PATH` failed with `LIBSYSTEMD_254 not found`, while clean-environment launches of the extracted `AppRun` and the full AppImage reached GTK initialization and stopped only at the deliberately invalid test display. Rust tests in `src-tauri/src/updater/relaunch.rs` cover runtime-variable and stale-mount cleanup, safe working-directory choice, command environment and working directory, and close-on-exec behavior. The tray menu, close-to-tray hiding and Quit handshake were typechecked and bundled, but were not clicked through in a live session, and the one-time 0.3.8 → 0.3.9 relaunch was not exercised.

The **0.3.6** build repeated the Ubuntu 22.04 Docker path on 2026-12-19 with the explicit Janas machine calibration action and the local tree-sitter codebase symbol index. The version reported `0.3.6`, the glibc 2.35 check passed in the container and on the host, `cargo check --all-targets`, `npm run check`, `npm test` (31 files, 275 tests), `cargo test` (659 passed, 3 ignored) and the dual-engine harness passed. The local artifact is `release/MikroTitan_0.3.6_amd64.AppImage` (96,905,720 bytes; SHA-256 `43c6778d1d50fb4934240d5444ac6657de1cdba8c365085a22be64543457fd11`). Calibration state parsing and clamping, action methods and routes, HTTP error mapping and the status, pass, duration and primary-action helpers are covered by Rust and Vitest tests. Symbol extraction for every grammar, export ranking, strict token budgets, cache persistence and corruption recovery, progress phases, symlink rejection, native watcher refresh for external edits and deletes with unchanged-content skipping, ignored-path filtering, active-workspace watcher switching and stop, and unwatch after workspace folder deletion, tool policy, on-demand indexing, edit refresh and repo-map dropping are covered by Rust tests; focused Vitest tests cover the Symbols pill, the drawer's search, preview, insert, outline, error, refresh and automatic index-reload states, the composer pill, the `Mod + Shift + O` binding and the workspace-symbol hook's watcher unwatch cleanup, listener cleanup, event filtering and index-version increment. The Machine calibration card and the Symbols pill and drawer were typechecked, bundled and unit-tested, but they were not clicked through in a window, and no live janas-server calibration run was available in this pass.

The **0.3.5** build repeated the Ubuntu 22.04 Docker path on 2026-12-16 with the llama.cpp library cleanup, rollback hardening and integrated-GPU memory guard. The version guard reported `0.3.5` for all six manifest entries, the glibc 2.35 check passed in the container and on the host, `cargo check --all-targets`, `npm run check`, `npm test` (27 files, 249 tests), `cargo test` (637 passed, 3 ignored) and the dual-engine harness passed. The local artifact is `release/MikroTitan_0.3.5_amd64.AppImage` (96,209,400 bytes; SHA-256 `0306e90d8e4e561eefa3b36804c0abd41b05f1584e72706065005cf0609be338`). Manifest pruning, legacy generation cleanup, the staged rollback snapshot, rollback undo and the integrated-GPU memory guard are covered by Rust unit tests, and the library manifest in the live managed bin folder matches its 39 llama.cpp backend files with Janas libraries left in place. A live Qwen4 launch and the UI were not part of this verification.

The **0.3.4** build repeated the Ubuntu 22.04 Docker path on 2026-12-16 with the scheduled wakeup timer feature and its review fixes. The version guard reported `0.3.4` for all six manifest entries, the glibc 2.35 check passed in the container and on the host, `npm run check`, `npm test` (249 tests), `cargo test` (628 passed, 3 ignored) and the dual-engine harness passed. The local artifact is `release/MikroTitan_0.3.4_amd64.AppImage` (96,197,112 bytes; SHA-256 `3d1d30c11e8670ad93a2d9b1166ca536eb8a8cd6c4a3f65d975696bbdb236d39`). The scheduler store, schedule calculation, unattended tool policy, timeout and trace reconstruction are covered by Rust unit and end-to-end tests, but the Schedules view and a live scheduled run were not clicked through in a window.

The **0.2.4** AppImage was rebuilt against Tauri 2.12.6 with the in-app updater and companion fixes, using the Ubuntu 22.04 Docker target, and inspected on Linux x86-64. The local artifact is `release/MikroTitan_0.2.4_amd64.AppImage`; AppImages are Git-ignored, so each checkout builds its own. `npm run build` (TypeScript + Vite), `cargo check`, the full Vitest suite and the full Rust suite pass for this revision. The updater recovery panel and a 9B llama.cpp launch with a vision projector and a `dflash` draft model were smoke-tested in this build; the long-running manual checks further down were recorded during earlier verification and were not repeated.

The **0.2.6** build repeated the Ubuntu 22.04 Docker path on 2026-12-05: the glibc 2.35 check passed in the container and on the host, `npm run check`, `npm test` (11 files, 110 tests) and `cargo test` (436 passed, 3 ignored) passed, and the AppImage launched on Linux x86-64. The extracted binary contains the new sub-agent prompt rules. The detailed artifact checks below remain the 0.2.4 record.

The **0.3.2** build repeated the Ubuntu 22.04 Docker path on 2026-12-14. The version guard reported `0.3.2` for all six manifest entries, the glibc 2.35 check passed in the container and on the host, `npm run check`, `npm test` (21 files, 174 tests), `cargo test` (547 passed, 3 ignored) and the dual-engine harness passed, and the extracted binary reports `MikroTitan 0.3.2`. The local artifact is `release/MikroTitan_0.3.2_amd64.AppImage` (95,959,544 bytes; SHA-256 `e94218b523e32a899ba936c61df7ea0c46120693972b601de04a02cd45ed204e`). The new Janas state lines, `/health` state/preload and `/metrics` parser are covered by Rust unit tests; a live janas-server v2026.12.14 was not available here, so the start states and the new telemetry were not watched in a window.

The **0.3.1** build repeated the Ubuntu 22.04 Docker path on 2026-12-12. The version guard reported `0.3.1` for all six manifest entries, the glibc 2.35 check passed in the container and on the host, `npm run check`, `npm test` (21 files, 174 tests) and `cargo test` (533 passed, 3 ignored) passed, and the extracted binary reports `MikroTitan 0.3.1`. The local artifact is `release/MikroTitan_0.3.1_amd64.AppImage` (95,943,160 bytes; SHA-256 `74c0b6bfc53464cc71f0b4b997689271ae2288efbb96b8bb416d3760e6d898d5`). The Library MTP actions, the Converter pre-flight and the catalog/download paths are covered by typecheck and unit tests, but were not clicked through in a window.

The **0.3.0** build repeated the Ubuntu 22.04 Docker path on 2026-12-09. The version guard reported `0.3.0` for all six manifest entries, the glibc 2.35 check passed in the container and on the host, `npm run check`, `npm test` (17 files, 164 tests) and `cargo test` (487 passed, 3 ignored) passed, and the extracted binary reports `MikroTitan 0.3.0`. The local artifact is `release/MikroTitan_0.3.0_amd64.AppImage` (95,869,432 bytes; SHA-256 `415cb680067a999a8423332147e5991a9cd61ce4f9f4fd327e029645fad39d84`). The managed `llama-server` was run with the launch the adapter now builds for an LFM2 24B MoE model and its adapter (`--device none`, `--lora-scaled <path>:0.00`); the model loaded and the server listened. The official b13132 Vulkan archive was checked against the same model and launch arguments without `--device none`: it offloaded all 41 layers to Vulkan0 at the app's 16K context, with a 320 MiB Vulkan0 KV buffer and a 213.76 MiB compute buffer, and reached `/health`. The guard now trusts b13132 and newer while b12237–b13131 stay on the CPU; the installed b13107 was not changed by this check. The live scale call the slider makes (`POST /lora-adapters` with `[{"id":0,"scale":…}]`) changed the adapter from 0.00 to 1.40 without restarting the engine, and the same prompt with temperature 0 and a fixed seed returned different replies at the two scales (220 and 287 tokens, both finished with `stop`). The drawer and the slider control itself were not exercised.

- `npm run appimage:docker` — release build and AppImage bundling completed:
  - Artifact: `release/MikroTitan_0.2.4_amd64.AppImage`
  - Size: 95,750,648 bytes (91.3 MiB)
  - SHA-256: `2524cea096b6586eb68134a0f1c75f3336de77ca02e8cf4c2f5769c194a24c62`
  - glibc: the container and host checks both report a maximum required glibc of 2.35.
  - Bundle checks: the desktop entry reports `Name=MikroTitan` and `Icon=janas-studio`; `.DirIcon` points at `janas-studio.png`; the extracted binary reports `MikroTitan 0.2.4` and `MikroTitan/0.2.4`; `usr/share/licenses/mikrotitan/LICENSE` and `usr/share/doc/mikrotitan/THIRD_PARTY_NOTICES.md` match the repository files byte-for-byte; `fake-llama-server` is absent; and `usr/bin` contains only `janas-studio`. The extracted binary contains the `check_app_update`, `install_app_update`, `restart_app` and `take_app_update_notice` IPC command names plus the versioned-install and missing-restart-target error strings.
  - Version guard: the build script's version check reports `0.2.4` for all six manifest entries before the build starts.
- **Screenshots:** the GPU doctor, model import and agent sandbox panels are covered by typecheck and Rust tests, not by images.
- `npm run check` / `npm run build` — TypeScript typecheck and production build passed for 0.2.4.
- `npm test` — the full Vitest suite passes across 8 files: persistent-store handling, llama.cpp channel and compatibility-manifest normalization, RAG citations and budgets, context budgeting, chat-session normalization/branching, artifacts, MCP scope/reconciliation, and cleanup confirmation.
- `cargo test` — the full Rust suite passes, 0 failed; 3 ignored: the local two-target benchmark that needs both engines and models, the live hardware-fit probe, and the network-dependent live-search smoke test.
- **In-app updater:** unit tests cover semantic and rolling-tag version parsing, exact version and x86-64 asset matching, draft/pre-release filtering, HTTPS-only asset URLs, safe release asset names, staging and backup handling, the versioned destination filename, the installed-path environment update used by a post-install check, the production migration wrapper and a real temp-directory old-filename migration (including the new restart path, a destination collision and a symlink), the ELF check, collision refusal, and backup restore after a failed swap. `cargo test updater` passes. The compiled version is now 0.2.4, so an install on 0.2.3 sees the update after the new AppImage is published.
- **Tauri 2.12.6 smoke test:** the 0.2.0 AppImage launched, both engines reached Ready, and the window and chat input stayed responsive with no freeze. The 0.2.4 image launched under a nested Xephyr display with the real settings: **Settings → Updates** reported `Installed v0.2.4` and showed the published 0.2.3 release, and the **Recovery and shortcuts** panel scanned managed backups and desktop entries without errors. Switching the engine to llama.cpp launched `--mmproj` and `--spec-draft-model` together with `--spec-type draft-dflash`; `/health` returned ok, the model generated at 7.8 tok/s on the CPU, and the chat replied `OK`.
- **Document vault:** Rust tests cover stable chunking, hybrid ranking, incremental re-indexing, restart persistence, collection deletion, source removal, scanned-PDF handling, secret/heavy-directory skipping and index cancellation. Vitest covers `[D#]` linkification, citation lookup and ordering, deleted-collection pruning and retrieval-budget clamping. In the rebuilt AppImage, a collection was created, indexed, attached to a chat, retrieved as `[D1]` with the Docs row and source drawer, and the agent's `search_knowledge_base` answer kept its clickable citation after a reload.
- **Voice input:** the AppImage opened the USB microphone as the Pulse/PipeWire default through `parec`, and a stop/transcription run against a virtual system default produced the expected transcript. The fallback was exercised with a PATH containing only `pw-record`; it selected `pw-record`, captured the system-default source, stopped cleanly and produced the same transcript. Closing while recording left no capture process or source-output. Rust tests cover WAV normalisation/resampling, transcript cleanup, language validation and backend preference.
- **Agent resilience:** a scripted engine verified that Stop ends a stalled request immediately, and that a silent stream is ended by the 90 s idle timeout and a silent pre-stream request by the 180 s first-token timeout, each with an actionable error and an unlocked composer.
- **Workspace and approvals:** a deleted workspace produced an error naming the full missing path, the chat pin and saved default could be cleared, and a subsequent run completed without a workspace. The approval-rule store and Hugging Face token/error plumbing are covered by Rust and Vitest suites, including owner-only temporary files, 401/403 distinctions and token redaction.
- **Companions and MCP:** synthetic GGUF v2/v3 headers exercise metadata/array skipping, vocabulary and parameter extraction, projector classification, vision families, exact architecture/vocab draft pairing and bundle validation. llama.cpp argument tests assert draft flags, and repository-tree tests assert `mmproj` splitting and f16 selection. The companion UI was typechecked and bundled, but no interactive Tauri click-through or live Hugging Face/mmproj download was performed. The Tools badge, All/None controls, zero-tools hint and scope reconciliation are covered by typecheck, unit tests and the production build.

### Limitations and caveats

- No Janas binaries or model weights are bundled. Engine setup downloads the current Janas release into the managed `bin` folder, so an offline first run needs a local Janas build selected in Settings.
- Some telemetry is necessarily an estimate: `janas-server` does not expose expert IDs or per-layer residency, so the RAM/disk split and the expert heatmap are labelled estimates. With `--monitor` its `/metrics` route gives the expert cache's real size, hit ratio, reads and the card's tier, which the Janas telemetry card shows beside tokens/s. SSD throughput and IOPS come from the kernel; GPU/NPU counters only appear when the driver publishes them under `/sys/class/drm` or `/sys/class/accel`.
- llama.cpp image input needs a vision-capable GGUF plus its matching `--mmproj` projector; the companion manager pairs it from local metadata, and the composer blocks an image send until one is bound. A projector from a different vision family is reported as incompatible instead of being tried at launch. Speculative pairing is deliberately conservative: if a file does not declare both its architecture and vocabulary size, no draft is offered.
- Persistent memory is an in-app hashed TF-IDF vector store, not ChromaDB, so there is no Python sidecar. Facts live in `memory.json` under the app data directory and never leave the machine.
- The document vault lives under `knowledge/` in the app data directory: `collections.json`, plus `collections/<id>/manifest.json` and `index.json.gz` per collection. Files are capped at 4 MiB, a collection at 4,000 files and the vault at 256 collections. Only selectable PDF text is extracted, so scanned PDFs need OCR before indexing. Retrieval uses BM25 and hashed TF-IDF, not neural embeddings.
- The app assumes a single local engine instance and a single active model shared by all concurrent chats. **Parallel slots** accepts 1–8 (default 1); above 1, llama.cpp divides its context window across the slots (so more chats means a smaller window per chat) and Janas passes `--parallel N`. A llama.cpp build whose `--help` lists neither `--parallel` nor `-np` ignores the setting with an adapter warning. Concurrent replies are bounded by the configured slots, or by the Remote Link endpoint's slots; extra replies wait for a free slot. Stopping or switching the engine cancels active streams after the UI confirmation.
- Chat sessions and their images live under `chat-sessions/` in the app data directory, one JSON file per chat plus `assets/<chat-id>/`, with one previous version kept per chat. Engine/agent preferences, theme choice, the saved default system prompt and the persona library live in `localStorage`; memory facts live in `memory.json`; server settings live in the platform config directory.
- Remembered agent commands live in `agent-approvals.json` in the app data directory, one rule set per canonical workspace, and are restricted to the owner on Unix. They cover shell commands only; MCP tools remain governed by their per-server auto-approve setting. Rules for a workspace that no longer exists stay in the file; delete `agent-approvals.json` to remove them.
- The codebase symbol index lives in `<app data>/symbol-cache/<sha256(root)>.json.gz`, one gzip JSON cache per canonical workspace root. It covers the bundled tree-sitter grammars, skips hidden folders, `node_modules`, `target`, `.git`, secret files and files over 2 MiB, and stops at 20,000 files. Matching is exact, prefix and substring on names, qualified names and paths; it is not an embedding or semantic search. The active workspace has a debounced native watcher (`notify`) that refreshes changed source files after external edits, creates and deletes without re-parsing unchanged content; switching or clearing the workspace stops the old watcher, a directory-level change falls back to the incremental walk, and the watcher emits `symbols://index-progress` for its canonical root. It uses no external service, sidecar or network call.
- Scheduled wakeup timers live under `schedules/` in the app data directory, one JSON file per timer plus a newest-good copy in `schedules/backups/`. The scheduler loop runs inside the app, so timers do not fire while the app is closed; a timer that fell due during downtime is marked `skipped` unless **Run if missed** is on, in which case one catch-up run starts when the app is next idle. A scheduled run never interrupts a live chat stream or agent run. Unattended runs cannot open approval cards: any MCP or shell tool that would need approval is skipped and recorded as blocked in the trace.
- The Local API key is passed to `llama-server` through `LLAMA_API_KEY` and to `janas-server` through `JANAS_API_KEY`, so it does not appear in the command line or local process list. On Linux another process running as the same user can still read the child's environment through `/proc/<pid>/environ`. The launch record itself is never logged or sent to the webview. A running engine keeps the key it was launched with until it restarts, while gateway clients use the current saved key. A key containing a comma is not passed because llama.cpp reads commas as a list separator; an engine build whose `--help` does not advertise its key environment variable receives no key and a non-loopback Server address falls back to loopback.
- The Hugging Face token is optional and saved in `settings.json` alongside the local API key; both are sent to the webview on settings reads and restricted to the owner on Unix. The token is never written to download manifests, logs or chat history.
- Per-chat MCP scopes store server IDs and names. On chat load, missing servers are pruned and servers re-created under the same name are remapped automatically.
- Janas writes its own cache under `~/.cache/janas`. Converting large models can need roughly three times the model size in free disk space, as documented upstream.
- Janas machine calibration needs a build whose `--help` lists `--calibrate`, and runs only while the model is Ready with no reply streaming. Calibrating a model that does not fit in memory can take tens of minutes; keep the machine idle for accurate numbers. Chat, agent and gateway requests wait until the run ends, and manual Prompt on, Reply on or Drafts on settings override the calibrated choices.
- Only GGUF quantizations supported by the installed converter will compile.
- Voice input is opt-in. The managed `whisper-cli` runtime and curated models are downloaded on demand; on Linux the microphone is the Pulse/PipeWire system default (there is no per-app input picker), and capture needs at least one of `parec` or `pw-record`. Recordings are not persisted as audio; only the resulting transcript is inserted into the draft or chat.
- The AppImage bundles WebKitGTK's media framework so microphone capture works in the packaged app; this is the main reason the artifact is larger than earlier builds.
- The AppImage is unsigned. The in-app updater accepts only `https://` GitHub assets, checks for a non-empty ELF header and verifies the download against the GitHub release asset's SHA-256 digest; it does not verify a cryptographic signature, so trust still comes from HTTPS and the project's published release.
- Closing the main window hides it to the tray; choose **Quit MikroTitan** in the tray menu to exit. Linux AppIndicator panels show the menu but do not send tray click events, and a StatusNotifier/AppIndicator host is required to see the icon (GNOME needs an AppIndicator extension). The app has no single-instance lock, so launching the AppImage again opens another window.
- In-place updates need an AppImage run with a writable `$APPIMAGE` folder. The updater stages `.<current-file>.update`, keeps a previous copy as `.<current-file>.bak`, and installs the release under its versioned filename. Because backups are named from the current file, each versioned update can leave its own old `.bak`. A source run has no `$APPIMAGE`, so Settings offers the release page instead.
- The startup update check is one anonymous GitHub API request and is subject to its rate limit. A failed check stays silent and can be retried from Settings.

## License and attribution

MikroTitan is released under the [GNU General Public License, version 3 only](LICENSE) (`GPL-3.0-only`). The AppImage bundle ships that text at `usr/share/licenses/mikrotitan/LICENSE`, and the bundle metadata points at it through `bundle.licenseFile`. It also ships `usr/share/doc/mikrotitan/THIRD_PARTY_NOTICES.md`, which records the Janas-LLM attribution, copyright and source link.

Janas-LLM is licensed under GPL-3.0-or-later and is not redistributed with this app: engine setup downloads the current release directly from the Janas project. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

MikroTitan is an independent, unofficial project and is not affiliated with, sponsored by, or endorsed by the Janas project or llama.cpp.
