# Agent instructions

# AGENTS.md — MikroTitan



## 1. Completeness & No-Shortcut Rules

- **Full implementations only:** Never leave `TODO`, `unimplemented!()`, `todo!()`, placeholder stubs, or half-wired IPC commands. Every new Tauri command in `src-tauri/src/` must be registered in `main.rs` and wrapped with typed inputs/outputs in `src/lib/api.ts` and `src/types.ts`.

- **Preserve invariants & edge cases:** Do not silently drop error handling, path-canonicalization/symlink checks, atomic file writes, or `.bak` rollback paths when refactoring.

- **No test gaming:** Never delete, skip (`#[ignore]`), or loosen assertions in existing Rust or Vitest suites to make checks pass—fix the underlying implementation.

- **Honest reporting:** Summarize exact files changed and list any verification command you could not run (e.g., if `libwebkit2gtk` or Docker is unavailable in the environment).



## 2. Architecture & Domain Invariants

- **Stack:** Tauri `2.12.6` (keep `src-tauri/Cargo.lock` >= `2.12.6` to prevent webview event-emit deadlocks), Rust (`1.77.2+`), React 18, TypeScript, Tailwind CSS.

- **Dual-engine mutual exclusion:** Only one engine (`janas-server` or `llama-server`) may run at a time. All lifecycle transitions must go through `EngineSupervisor` (`src-tauri/src/engines/mod.rs`) and clean up process groups + PID files properly.

- **Flag & path isolation:**

  - Never pass `llama.cpp`-only flags (`--flash-attn`, `--cache-type-k/v`, `--cpu-moe`, `--mmproj`, `--spec-draft-model`) to `janas-server` (which uses `JANAS_ATTN` / `JANAS_KV` env vars).

  - Resolve all mutable binaries, models, and runtime state via `app_local_data_dir()` or `app_config_dir()`—never relative to the executable or AppImage mount.

  - Keep `src-tauri/tauri.conf.json` free of `externalBin` (sidecars belong only in `src-tauri/tauri.sidecar.conf.json`).

- **Safety & privacy boundaries:**

  - Never log, persist to chat history/manifests, or leak `hf_token` or `local_api_key`.

  - Workspace paths in `agent.rs` must stay canonicalized inside the pinned workspace root; never bypass approval gates for sensitive paths (`.env`, `.git`, SSH/cloud credentials) or destructive shell commands.

- **Version sync:** If changing the app version, update `package.json`, `package-lock.json`, `src-tauri/Cargo.toml`, `src-tauri/Cargo.lock`, and `src-tauri/tauri.conf.json` together.



## 3. Mandatory Verification Before Finishing

Run the relevant checks for every area you touch and fix all errors before concluding:

1. **Frontend / TypeScript changes (`src/`):**

   - `npm run check` (or `npm run build`)

   - `npm test` (Vitest suite)

2. **Rust / IPC / Engine changes (`src-tauri/`):**

   - `cargo check --manifest-path src-tauri/Cargo.toml`

   - `cargo test --manifest-path src-tauri/Cargo.toml`

   - `./scripts/run-dual-engine-harness.sh` (whenever touching `engines/`, `engine.rs`, process supervision, `/health`, or `/metrics`)

3. **Packaging / Release scripts (`Dockerfile.appimage`, `scripts/`, `tauri.conf.json`):**

   - Verify glibc `<= 2.35` compliance (`scripts/check-appimage-glibc.sh`) and six-manifest version alignment.



## 4. Scope Guardrails

- Keep diffs tightly scoped to the requested change; do not touch `.frozen*.png` or regenerate `docs/screenshots/*` unless explicitly asked.

- Never run destructive git commands (`git reset --hard`, `git push --force`) or publish GitHub releases without explicit confirmation.



