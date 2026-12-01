# Changelog

All notable changes to MikroTitan are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses semantic versioning. Releases are published under the rolling `MikroTitan` tag; earlier tags (`Studio-for-Janas`, `janas-studio`, `janas-studio-vX.Y.Z`) predate that convention.

## [0.2.3] - Unreleased

### Added

- **Managed AppImage recovery.** Settings → Recovery and shortcuts discovers only regular, non-symlink `.MikroTitan_<version>_(amd64|x86_64).AppImage.bak` files beside the running AppImage. It can revert to an older managed backup, park the current build as a visible `.park` recovery point, retarget shortcuts, and remove the replaced AppImage. Cleanup keeps the applicable `.bak` recovery point (the highest older backup, or the newest valid backup when none is older), removes invalid regular managed files, and reclaims parked builds; its confirmation names the file that will actually remain, or says that no `.bak` will be kept. A newer parked build can be restored from the same selector, and the recovery card refreshes after an install.
- **Desktop launcher repair and sync.** The updater retargets existing `Exec`/`TryExec` entries during install and after a revert. A full repair action updates MikroTitan-named entries that point at an older AppImage in the current directory, and a managed `mikrotitan.desktop` can be created or synchronized without touching unmanaged entries.

### Fixed

- **Benchmarks no longer pin llama.cpp to the CPU.** A benchmark target started at 0 GPU layers, and 0 is an explicit CPU-only request, so a model that ran at GPU speed in chat was measured several times slower in the side-by-side bench (and the launch warned that it had been forced onto the CPU). Targets now start on Auto and offer the same layer-capped control as chat; explicit counts are capped to the model's real block count by both the UI and the runner, and the matrix and Markdown report show `auto` instead of a misleading number.
- **The release manifests now agree on 0.2.3.** The recovery slice was already documented as 0.2.3, but the six manifest entries checked by the build guard still said 0.2.2, so the AppImage carried the old version. They now all report 0.2.3.
- **An install failure no longer moves the running AppImage.** The updater copies or hard-links the current file to its managed `.bak`, installs the versioned staged file, and removes the provisional backup if that rename fails. Existing shortcuts are retargeted before the old path is removed, so a failed rewrite keeps a launchable previous build.

## [0.2.2] - 2026-11-30

### Added

- **Guided GPU doctor.** Settings now runs one read-only check of the whole llama.cpp GPU path: detected GPU and driver, installed release asset versus the detected accelerator, CUDA runtime libraries in the managed `bin` folder or `ldconfig`, Auto versus explicit GPU offload, free VRAM, the active engine, setup status and the last launch fallback rung. Each result carries a concrete fix, and the full report can be copied as JSON. Nothing is uploaded.
- **Import models from LM Studio and Ollama.** The model library gains **Import models**, which scans the usual LM Studio model folders and `~/.ollama/models`, groups split GGUF shards, carries `mmproj` projectors across, and validates Ollama blob layers by GGUF magic. Selected files are hardlinked into the models folder when possible and copied atomically otherwise; an import never overwrites an existing file. Import progress streams through `model-import://progress`.
- **Optional OS-level agent shell sandbox.** Built-in agent shell commands can run under bubblewrap in a workspace-only scope (host files read-only, workspace writable) or a strict scope (home folder hidden, no network) through the new `agent_sandbox_mode` setting. Off keeps the existing approval and path-check behavior. If a selected sandbox cannot start, the shell tool returns an actionable error instead of silently running unsandboxed. Linux-only for now; MCP servers and the chat tools are outside this scope.

### Changed

- **Split GGUF shards are one library entry.** The model library now hides continuation shards (`-00002-of-00003`) and keeps the first shard as the model, instead of listing every shard as a separate model.

### Fixed

- **The AppImage label and the app now report the same version.** `package.json`, `package-lock.json`, `src-tauri/Cargo.toml`, `src-tauri/Cargo.lock` and `src-tauri/tauri.conf.json` all carry `0.2.2`, so the bundle filename, desktop label, Settings version and updater comparison agree. A rebuild under the previous version is no longer offered as an update.
- **In-place updates change the installed filename.** The updater now installs the release under its versioned asset name instead of replacing the old file's contents, and **Restart now** launches that new path. A startup migration fixes an AppImage left under an older filename by the previous updater, so the desktop label catches up after the first 0.2.2 update.

## [0.2.1] - 2026-11-30

### Added

- **A tested llama.cpp release channel.** Automatic engine setup now resolves a pinned, verified baseline (`b12236`) instead of whatever daily tag upstream published last. Settings → Automatic engine setup offers **Verified baseline** and **Latest upstream** per machine; the choice is saved as `llama_update_channel`, takes effect on the next setup retry, and an older settings file or an unrecognised value resolves to the baseline rather than silently opting into a daily build.
- **An optional compatibility manifest.** A `compat.json` at the repository root is fetched during setup with a three-second timeout and ignored completely when it is unavailable, so an offline start or a 404 behaves exactly like a release without it. It can recommend a different baseline tag, block release tags the resolver must skip, and move the last build whose Vulkan KV offload is trusted, so a fixed upstream build can be re-enabled without an app update. The setup report records whether the manifest was applied, the tag it recommended, the baseline tag the channel asked for, and which blocked tags were skipped.
- **A GPU launch fallback ladder.** If `llama-server` exits before `/health` answers, the supervisor relaunches one rung down — full GPU offload, then host KV cache (`-nkvo`, weights on the GPU), then full CPU (`--device none`) — using only the flags the probed build advertises. The engine panel shows the active rung in a dismissible banner.
- **Probation and automatic rollback for a llama.cpp update.** A newly installed build is marked unverified until a real model reaches `/health`. If it crashes during model load before that, the previous binary is restored once from `.bak` and the banner names the version that came back.
- **In-app AppImage updates.** **Settings → Updates** checks the project's published GitHub releases at startup and on demand, compares the newest version with the version compiled into the app, and reports it without a manifest, signing key or updater service. A semantic release tag supplies the version; for the rolling `MikroTitan` tag it is parsed from the `MikroTitan_<version>_amd64.AppImage` asset name. The startup result is queued and emitted as `app://update-available`. **Download & install** streams to a hidden staging file beside `$APPIMAGE` with `app://update-progress`, accepts only `https://` URLs, requires a non-empty ELF, sets `0o755`, moves the old file to one hidden `.bak`, and restores it if the swap fails. **Restart now** stops the gateway, engine, converter and live MCP servers before `app.restart()`. Source runs without `$APPIMAGE` get a release-page link instead.

### Fixed

- **GPU hosts were computing on the CPU.** `--n-gpu-layers` now defaults to **Auto** and is sent as the literal `auto` when the probed build advertises it (the pinned b12236 does), so llama.cpp's own `--fit` pass sizes the layers, context and KV cache to the free VRAM. Every previous launch sent an explicit number — `0` on a fresh install — and an explicit value is exactly what disables `--fit`, which is why a 4B GGUF that ran comfortably on a 6 GB card in LM Studio crawled in the app. Older builds without `auto` get a layer count computed from the model header and this machine's VRAM. An explicit `0` is still CPU-only, and `Extra llama arguments` still own the flag. A one-time settings migration moves the untouched `0` default to Auto; a deliberate `0` saved by this build survives.
- **CUDA builds could never start, so setup silently fell back to the CPU build.** llama.cpp publishes its CUDA binary and the CUDA user-space libraries (`cudart-*`: cudart, cuBLAS, cuBLASLt) as two separate archives. Setup downloaded only the binary, its startup probe failed on the missing `libcudart`/`libcublas`, and the CPU fallback was installed on a machine with a perfectly good GPU. Setup now fetches the version-matched runtime archive first and installs its libraries beside the engine, remembers a GPU archive that still fails so it is not downloaded on every launch, and replaces a working CPU-only build when the detected GPU backend has no matching device in `--list-devices`.
- **A remembered GPU failure no longer outlives the binary.** Setup skips an asset that failed its startup check only while a managed `llama-server` is still installed; if the binary was removed, it retries the GPU build instead of installing only the CPU fallback.
- **The Vulkan KV-cache abort on hybrid models.** llama.cpp's Vulkan backend aborts with `SET_ROWS` while reserving the KV cache of sliding-window and recurrent-hybrid models when that cache lives in GPU memory (upstream issue #29082), which is the failure Qwen3.8 hit. The adapter now detects the combination (a Vulkan build newer than the trusted limit plus a model with the risky cache layout) and launches with `--device none`, which measured roughly twice the throughput of an `-nkvo` split on the affected Vulkan-only hosts; a build without `--device` falls back to `-nkvo`. KV-cache and device flags set in Extra llama arguments always win, and the warning tells the user not to add `-kvo`, which reproduces the abort.
- **Adapter warnings are no longer one message.** `engine://adapter-warning` now carries a kind — adapter adjustment, GPU fallback rung or automatic rollback — and the panel words each one differently instead of presenting a recovery as a launch note.
- **A lost or duplicated startup update notice.** The startup release check can finish before the webview mounts. The notice is now queued in Rust and drained once after the `app://update-available` listener is attached, and a per-mount version check stops a remount from showing the same toast twice.
- **Orphaned MCP stdio servers.** Restarting used to leave MCP server processes behind. Live children are now tracked and explicitly killed and reaped, and both restart and normal exit stop them before the process ends.

### Changed

- **Auto-Tune no longer pins a layer count.** It still measures the model against this machine's RAM/VRAM and sets the context and Flash Attention, but leaves `--n-gpu-layers` on Auto so llama.cpp can fit the offload itself instead of being locked to the app's estimate.
- **Docker AppImage builds can cap Cargo parallelism.** `CARGO_BUILD_JOBS` is passed through to the container, so a small Docker Desktop VM can build the release without an out-of-memory kill.
- **Automatic engine setup reports the release decisions it made:** the active channel, the baseline tag it requested, whether `compat.json` was applied, the last build whose Vulkan KV offload is trusted, and the blocked tags it skipped, so "why this build?" is answerable from Settings.
- **Exit cleanup is shared with updates.** `RunEvent::Exit` and the updater's restart both call one shutdown helper, so MCP servers, the converter, the gateway and the engine supervisor stop in the same order whether the window closes or the app relaunches into a new AppImage.

## [0.2.0] - 2026-11-25

### Added

- **Local voice input with whisper.cpp.** A new composer microphone offers toggle and hold-to-talk dictation, `Ctrl + Space` toggle, `Enter` to finish and `Esc` to cancel. Settings → Voice installs a managed `whisper-cli` runtime with rollback, downloads one of four pinned GGML models from Hugging Face with progress and SHA-256 verification, selects the spoken language, tests the microphone, and controls draft insertion versus auto-send and non-speech annotation stripping. WAV, MP3, OGG and FLAC attachments (plus WebM when the webview can decode it) are transcribed into the draft. Audio is normalised to 16 kHz mono WAV and stays local; recordings are not persisted.
- **Native Linux microphone capture.** Linux voice input bypasses WebKitGTK's first-enumerated-device behavior and records the Pulse/PipeWire system default from Rust. It uses `parec --device=@DEFAULT_SOURCE@` when available and falls back to raw-stdout `pw-record`; inherited `PULSE_SOURCE` is removed. Capture runs in a reader thread, builds a canonical WAV on stop, and uses one cleanup path for stop, cancel, app close and partial-start failure. Backend preference is covered by an isolated test with fake binaries rather than the host `PATH`.
- **Local document vault.** A persistent, on-device Knowledge store built from folders and individual files. Collections track Markdown, plain text, source code, JSON/TOML/YAML/CSV/XML data and text PDFs, with hidden and build/vendor directories skipped. A per-file manifest stores modification time and SHA-256 so adding or re-indexing only reads new or changed files. Indexing runs on the Rust blocking pool, streams `rag://index-progress`, can be cancelled between files, and keeps completed work. Everything lives under `knowledge/` in the app data directory; there is no embedding server, Python sidecar or network call.
- **Hybrid retrieval and document citations.** Okapi BM25 handles exact symbols, names and paths, while a 512-dimensional hashed TF-IDF cosine handles prose and paraphrases; Reciprocal Rank Fusion combines both rankings. Structure-aware chunks carry a stable id, heading and 1-based line range, and fit a token budget clamped against the running engine's real context. Retrieved chunks are appended to the system prompt as `[D1]`, `[D2]`, …, reported through `chat://rag-sources`, rendered as clickable inline pills and listed in a Docs row. Clicking a pill opens the source drawer with the collection, path, line range, score and text. A chat with too little context runs without vault context and explains why instead of returning HTTP 400.
- **Per-chat Docs scope and retrieval tuning.** The composer's Docs drawer attaches any subset of collections to one chat, stores their IDs with the session, and prunes collections deleted from the vault. It also exposes Top-K (1–16) and Max RAG tokens (128–4000), clamped against the live window. An empty scope means no retrieval, not every collection.
- **Agent knowledge lookups and citations.** When a chat has collections attached, the agent gets a read-only `search_knowledge_base` tool so it can look things up across iterations instead of receiving one prefetched block. Chunks returned during the run are deduplicated by chunk id and citation and emitted as `rag_sources` on `agent:done`; the UI attaches them to the final message so the agent's `[D#]` tags render as clickable pills and survive reload exactly like normal chat.
- **Agent stall protection.** Model calls now allow 180 s for response headers and for the first streamed token, then 90 s of silence on an open stream. Cancellation also aborts the pending HTTP request, not just the stream loop. A timeout ends the run with an actionable error and unlocks the composer; Stop clears the streaming state immediately and marks the trace **Stopped** instead of waiting for the engine.
- **Smart model companions and bundles.** A new `companions.rs` module reads GGUF v2/v3 headers with a bounds-checked `std::io::{Read, Seek}` parser and classifies each file as a text model, vision model, vision projector (`mmproj`) or draft-sized model from real metadata: `general.architecture`, `general.name`, `tokenizer.ggml.model`, the `tokenizer.ggml.tokens` count, `<architecture>.context_length`, `clip.*` markers and tensor shapes. Parameter counts and vocabulary sizes come from the tensor directory, and tensor payloads are never loaded. Results are cached by path, size and modification time.
- **Vision and speculative pairing.** Projectors are ranked by vision family, shared folder, name overlap and quantization (f16, bf16, q8_0); cross-family projectors are marked incompatible instead of guessed. Draft models are only offered when their architecture **and** exact vocabulary size match the main model, because a mismatch aborts llama-server, and every candidate lists its compatibility reasons. Pairings include the combined Main + Draft + MMPROJ footprint, a resident RAM estimate and a fully-offloaded VRAM estimate.
- **Saved model bundles.** `(main_model_path, mmproj_path, draft_model_path, draft_max_tokens, draft_min_tokens, draft_p_min)` tuples persist in `settings.json` with an active bundle pointer. Saving or applying a bundle validates the main model, projector family and draft vocabulary first, then sets the llama.cpp paths in one action. Pressing **Use** on a library model that has a saved bundle re-applies its projector and draft paths automatically. `delete_local_model` refuses to remove an mmproj or draft file bound by the active bundle.
- **Model Library companion UI.** Rows now carry **Vision ready**, **Missing MMPROJ · Pair**, **Draft paired (+Speculative)** and **Draft available** badges. A companion drawer lists every local projector and draft-sized model with compatibility notes, shows the combined memory footprint, validates the tuple with **Test pair**, and applies it with **Use bundle**. Library refreshes also inspect the whole GGUF folder for companion metadata.
- **Hugging Face bundle inspection.** `inspect_repo_bundles` splits `mmproj-*.gguf` files out of the main quantization list, preselects the reference projector (f16, then bf16, then q8_0), and returns a non-intrusive hint when the publisher has a 0.5B / 1B / 1.5B sibling. The download dialog gains an **Include Vision Projector (mmproj)** checkbox, a projector picker, the combined download size, and one download job for both files.
- **Draft tuning and pre-flight image guard.** llama.cpp now receives `--draft-max` (default 8), `--draft-min` and `--draft-p-min` only when the probed build advertises those flags. Attaching an image to a vision model without a bound projector shows an inline composer banner with **Pair detected MMPROJ** or **Download MMPROJ**, and sending is blocked until the projector is paired.
- **Remembered agent commands.** An approval card can allow one plain shell command for the current workspace. Rules persist in `agent-approvals.json` per canonical workspace, cover the same command with extra arguments, and can be listed, revoked individually or cleared in Engine Settings. Compound commands, likely secrets, irreversible commands and sensitive paths never match.
- **Per-chat system prompts and personas.** Each chat can keep its own system prompt, fall back to a saved default, or promote its prompt with **Make default**. A machine-local persona library saves, applies and deletes reusable prompts; branches inherit the source chat's prompt.
- **Hugging Face token support.** Settings accepts an optional access token for gated or private repositories. It is applied only to `huggingface.co` search, tree/checksum and download requests. A 401 now points to an invalid or expired token, while a 403 points to the repository licence or the token's access.
- **Speculative decoding and MTP for llama.cpp.** The llama engine now mirrors the Janas speculation settings: an MTP/speculation mode (`--spec-type draft-mtp` or `none`), an optional MTP head GGUF, a draft model (`--spec-draft-model`), and draft placement (`--spec-draft-device none` or `--spec-draft-ngl all`). The adapter only emits the flags the probed build advertises and rejects a missing or non-GGUF draft file instead of launching without it.
- **Branching chat history.** Editing a user turn or regenerating a reply now keeps the old continuation as an archived branch. Previous/next arrows switch sibling versions, and **Branch** creates a new chat from a selected message's prefix.
- **Schema-v2 Rust chat store.** Each chat is stored as one JSON file under the app data directory. Saves are atomic, a previous version is kept per chat, images are extracted to `assets/<chat-id>/`, and orphaned images can be cleaned up.
- **Chat history backups.** Settings → Chat history and backups shows store sizes, exports and imports the whole shelf, restores a chat's previous version, and exposes storage maintenance.
- **Per-chat drafts and context.** Composer text and pending images persist per chat across restarts. Attached projects, workspace roots and MCP server scopes also follow the chat.
- **Model integrity tools.** Local models can be verified against the SHA-256 recorded at download time, with a clear result when no checksum is available. Model deletion now uses an awaited confirmation and refuses to remove the active model.
- **MCP scope controls.** The Tools drawer has a scope badge, All/None controls and a zero-tools warning. An empty selection stores `[]` and sends no MCP tools instead of silently restoring every server.
- **MCP scope reconciliation.** Scopes store selected server names with their IDs. On chat load, removed servers are pruned and servers re-created under the same name are remapped to the new ID.
- **Agent hardening.** Workspace pinning, diff previews, per-file undo/keep, planning, auto-compaction, verification commands, sensitive-path checks, secret redaction, bounded checkpoints and a prompt-mode tool protocol for models without native tool calling.
- **Automated coverage.** Vitest coverage for session normalization, branching, MCP request building, empty-scope sends, persistence boundaries, scope reconciliation and document citation/budget helpers, plus Rust tests for chat-store save/export/import/branch round-trips, agent safety behavior, and document-vault chunking, retrieval, incremental indexing and cancellation, plus Whisper WAV normalization/resampling and transcript cleanup and native capture backend preference.

### Changed

- **The assistant identifies as MikroTitan.** The core chat prompt and the agent prompt now introduce the assistant as **MikroTitan** instead of Janas. Janas remains the name of the Janas-LLM engine, its settings and its upstream tooling.
- **The AppImage now bundles the WebKit media framework.** `bundleMediaFramework` is enabled so microphone capture works in the packaged app; this increases the artifact size.
- **Agent settings now show the effective workspace.** The workspace control displays the path the next run will actually use (the chat override when present, otherwise the default) and the clear button clears both, instead of showing an empty default while a stale chat path still takes precedence.
- **Workspace choices are validated when picked.** The folder dialog result is canonicalized by Rust before it is saved, so a path that disappears between selection and the next run is rejected at selection time instead of failing the run.
- **llama.cpp draft settings gained explicit controls.** Engine Settings exposes Draft max, Draft min and Draft p-min; activating a bundle clears the MTP head path and returns the speculation mode to Auto so a plain draft model is not launched with `--spec-type draft-mtp`.
- **The editable system prompt is now per chat.** A saved default seeds new chats and chats without an override; editing the prompt in Engine Settings no longer silently changes every conversation. Reset clears the active chat's prompt and the saved default.
- **Agent approval copy names remembered commands.** The policy descriptions now state that a remembered shell command can skip its prompt, and the approval checkbox explains the extra-argument match.
- **Settings and approval-rule files are owner-only on Unix, including their temporary copies.** `settings.json` (local API key and Hugging Face token) and `agent-approvals.json` are written with mode `0600`; the `.json.tmp` file is created with that mode from the outset, and a failed rename falls back to a direct write followed by the owner-only restriction.
- Rebranded the app from **Studio for Janas** to **MikroTitan** and bumped the version to 0.2.0. The AppImage artifact is now `MikroTitan_0.2.0_amd64.AppImage`, the bundled licence and third-party notice live under `usr/share/licenses/mikrotitan/` and `usr/share/doc/mikrotitan/`, and the window title, app icons and in-app mark use the new branding. Janas-LLM, llama.cpp, their CLI names and their environment variables keep their upstream names.
- Kept the explicit independent, unofficial disclaimer in the README and the About panel. The engine attribution remains **Janas-LLM by Maurizio Cammalleri** with a link to the upstream project.
- Removed the pinned Janas binaries from the repository and the AppImage. Startup setup now downloads `janas-server`, `janas-chat`, `gguf2jns` and `janas-mcp` from the current `prabanta-dev/janas` release, and bare tool names such as `gguf2jns` and `janas-mcp` resolve from the managed `bin` folder.
- Manifest license metadata now reports `GPL-3.0-only`, matching the repository's GPL-3.0 `LICENSE`.
- AppImage builds now bundle the full GPL-3.0 text at `usr/share/licenses/studio-for-janas/LICENSE`; `bundle.licenseFile` also points at the repository `LICENSE`. A `THIRD_PARTY_NOTICES.md` with the Janas-LLM copyright, licence and source link ships at `usr/share/doc/studio-for-janas/`.
- Chat sessions moved from the old `localStorage` blob to the Rust-backed schema-v2 store.
- Closing the window now flushes pending chat writes against a short deadline before destroying the window, so a debounced save cannot be stranded.
- The Tools drawer's checkbox toggling now normalizes against the current server list, dropping stale IDs and preserving the all-selected state.

### Fixed

- **Tauri 2.12.6 fixes the window freeze.** The lockfile now pins `tauri` 2.12.6, `tauri-runtime-wry` 2.12.5, `tauri-runtime` 2.12.4, `tauri-utils` 2.10.4 and `tauri-build`/`codegen`/`macros` 2.7.6. Tauri 2.12.6 fixes the webview-manager event-emit deadlock that could lock the window while the `tracing` feature was enabled. The AppImage was rebuilt, both engines start with the window responsive, and the chat input works.
- Voice recording cleanup and start/cancel races: stopping, cancelling, closing the window, or failing after spawn now kills and reaps the capture child and joins its reader. The UI also guards the `encoding` state, waits out stale sessions, and cancels a backend whose owner unmounted while the start IPC was in flight.
- Agent runs no longer fail every time with "The workspace root does not exist" after the selected folder is moved or deleted; the error names the path, and the workspace can be re-picked or cleared from the chat.
- The Agent settings workspace X now clears a chat's pinned workspace, not just the global default, so a stale per-chat path can no longer survive the clear action.
- Copied diagnostics now redact both stored credentials: the local API key and the Hugging Face token are replaced with `[redacted]`.
- Settings and approval-rule temp files are now created with owner-only permissions rather than tightened after the write, so they are never briefly readable by other local users. A stale temp path, including a symlink, is replaced rather than followed, and a partially written temp file is removed.
- Settings saves now report write and rename failures instead of silently reporting success, and the previous in-memory settings remain active when persistence fails.
- Hugging Face checksum-metadata failures now stop a download instead of silently skipping SHA-256 verification, and 401/403 errors distinguish an invalid token from a licence or scope denial.
- Approval cards now reset their checkboxes and feedback for each step, so “allow file edits” or “always allow” cannot carry over to a later command.
- Remembered-command writes are serialized with the rule file, so two approvals in different workspaces cannot overwrite each other.
- Commands the secret scrubber recognises are never stored as remembered rules, and rule matching rejects newline-separated or other compound commands.
- Unchecking every MCP server in a chat no longer collapses the scope back to `undefined` and re-enables all servers.
- Model deletion no longer removes a file before the confirmation dialog is answered; **No** preserves the file and **Yes** deletes it.
- Window close now persists a pending chat change instead of leaving the window open or dropping the save.
- Persisted MCP selections survive re-created servers and no longer leave dead entries when a server is removed.

## [0.1.1] - 2026-11-16

### Added

- **Agent mode** with a bounded Think → Act → Observe loop and an inline trace.
- Workspace tools: `read_file`, `write_file`, `edit_file`, `list_directory`, `search_files`, `run_command`, `web_search` and MCP tools.
- Approval policies for destructive actions, all actions and full auto.
- Three selectable themes: Acid, Ember and Tide.

### Changed

- The Engine Settings panel gained agent configuration and live trace controls.

## [0.1.0] - 2026-11-11

### Added

- Initial public build.
- Dual-engine support for the Janas C engine and `llama.cpp`, including runtime provisioning, binary updates and rollback.
- Streaming chat workspace with reasoning blocks, context budgeting, project ingestion, web search, persistent memory and telemetry.
- Hugging Face GGUF explorer with quantization discovery, download progress, pause/resume and destination previews.
- GGUF → JNS compiler with a live console and conversion progress.
- MCP Server Hub for local stdio servers, probing and chat tool activity.
- Settings for binaries, model paths, engine flags, sampling and local API access.
