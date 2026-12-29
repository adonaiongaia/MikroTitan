//! llama.cpp runner and version-adaptive CLI adapter.
//!
//! The release archive is installed into the managed bin directory. Some Linux
//! builds link against `libllama.so` / `libggml*.so`; those companions are
//! installed beside the binary and `LD_LIBRARY_PATH` is scoped to the child.

use std::{
    path::{Path, PathBuf},
    process::Stdio,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Manager, Runtime};
use tokio::process::Command;

use crate::{
    error::{AppError, AppResult},
    settings::{self, AppSettings},
    util::now_ms,
};

use super::{
    advertises, apply_library_path, combine_warnings, managed_bin_dir, managed_binary_path,
    pid_alive, probe_spawn_error, process_counters, reports_gpu_device, run_cli_probe,
    signal_group, spawn_log_reader, wait_for_exit, write_pidfile, EngineKind, EngineLaunch,
    EngineProbe, EngineRunner, EngineSupervisor, EngineTelemetry, FallbackStep, ProbeOutput,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FlashSyntax {
    /// This build has no `--flash-attn` flag.
    #[default]
    None,
    /// Old builds accept a bare `--flash-attn` switch.
    Bare,
    /// Current builds accept `--flash-attn on|off|auto`.
    Choice,
}

/// How a build spells `--lora-scaled`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LoraScaledSyntax {
    /// The build does not advertise `--lora-scaled`.
    #[default]
    None,
    /// `--lora-scaled FNAME SCALE`: one adapter per flag, two arguments.
    Separate,
    /// `--lora-scaled FNAME:SCALE,...`: one flag, comma-separated pairs.
    Joined,
}

/// Everything the adapter can learn from one `--help` snapshot.
///
/// This is deliberately a pure value: parsing help text is the part of the
/// adapter that breaks when upstream renames flags, so it is exercised against
/// captured snapshots from several llama.cpp eras instead of a live binary.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct HelpCapabilities {
    pub model_flag: Option<&'static str>,
    pub ctx_flag: Option<&'static str>,
    /// `--parallel` / `-np`: how many concurrent slots the server allocates.
    pub parallel_flag: Option<&'static str>,
    pub ngl_flag: Option<&'static str>,
    /// The ngl flag accepts `auto`, so the build can fit the offload itself.
    pub ngl_auto: bool,
    pub flash: FlashSyntax,
    pub kv_cache: bool,
    pub metrics: bool,
    pub jinja: bool,
    /// `--api-key` plus its documented `LLAMA_API_KEY` environment variable:
    /// the server can require the key without putting it on the command line.
    pub api_key: bool,
    pub top_k: bool,
    pub alias: bool,
    pub mmproj_flag: Option<&'static str>,
    /// `--lora`: attach an adapter with the build's default scale of 1.0.
    pub lora_flag: Option<&'static str>,
    /// How this build spells `--lora-scaled`, if it has the flag.
    pub lora_scaled: LoraScaledSyntax,
    pub moe_cache: bool,
    pub spec_type: bool,
    pub draft_model_flag: Option<&'static str>,
    pub draft_device_flag: Option<&'static str>,
    pub draft_ngl_flag: Option<&'static str>,
    /// `--spec-draft-n-max`, or the legacy `--draft-max` on builds that still
    /// accept it. llama.cpp removed the legacy spelling but keeps printing it
    /// in `--help` with "the argument has been removed".
    pub draft_n_max_flag: Option<&'static str>,
    /// `--spec-draft-n-min`, or the legacy `--draft-min`.
    pub draft_n_min_flag: Option<&'static str>,
    /// `--spec-draft-p-min`, or the legacy `--draft-p-min` alias.
    pub draft_p_min_flag: Option<&'static str>,
    /// `--spec-type` lists `draft-simple`, so a plain draft model can be
    /// enabled explicitly. The server's default is `none`, which loads the
    /// draft and never uses it.
    pub spec_draft_simple: bool,
    /// `--spec-type` lists `draft-mtp`, so MTP heads can be selected.
    pub spec_draft_mtp: bool,
    /// `--device`/`-dev`: the only reliable way to pin a launch to the CPU.
    pub device_flag: Option<&'static str>,
    /// `-nkvo`/`--no-kv-offload`: keep the KV cache in system RAM.
    pub kv_offload_off: bool,
    pub list_devices: bool,
}

/// First exact flag token the help text advertises, in preference order.
/// Token matching avoids the classic `-c` inside `--cache-type-k` mistake.
fn first_flag(help: &str, flags: &[&'static str]) -> Option<&'static str> {
    flags.iter().copied().find(|flag| advertises(help, flag))
}

/// The option line that advertises `flag`, plus its wrapped description.
/// Only lines that start an option count, so a flag named inside another
/// option's description is not mistaken for an advertised one.
fn option_block(help: &str, flag: &str) -> Option<String> {
    let lines: Vec<&str> = help.lines().collect();
    for (index, line) in lines.iter().enumerate() {
        if !line.trim_start().starts_with('-') || !advertises(line, flag) {
            continue;
        }
        let mut block = String::new();
        for (offset, follow) in lines.iter().skip(index).enumerate() {
            if offset > 0 && follow.trim_start().starts_with('-') {
                break;
            }
            block.push_str(follow);
            block.push('\n');
        }
        return Some(block);
    }
    None
}

/// True when the flag is listed on an option line that is not a removal
/// notice. Current llama.cpp keeps removed options in `--help` ("the argument
/// has been removed") and exits on the first one it parses, so a plain token
/// search is not proof the flag still works. The same notices name their
/// replacement (`use --spec-draft-n-max`), which is why the check looks at the
/// option line only and not at every mention in the text.
fn advertises_option(help: &str, flag: &str) -> bool {
    option_block(help, flag)
        .map(|block| !block.to_ascii_lowercase().contains("has been removed"))
        .unwrap_or(false)
}

/// True when the help text's `--api-key` option documents `LLAMA_API_KEY`.
/// A build without it can only take the key on the command line, so the
/// launcher treats the key as unusable and stays on loopback.
fn api_key_env_supported(help: &str) -> bool {
    option_block(help, "--api-key")
        .map(|block| advertises(&block, "LLAMA_API_KEY"))
        .unwrap_or(false)
}

/// First flag this build advertises *and* still accepts.
fn first_live_flag(help: &str, flags: &[&'static str]) -> Option<&'static str> {
    flags
        .iter()
        .copied()
        .find(|flag| advertises_option(help, flag))
}

/// Every mode this build's `--spec-type` discloses
/// (`none,draft-simple,draft-dflash,…`).
fn spec_type_tokens(help: &str) -> Vec<String> {
    let Some(block) = option_block(help, "--spec-type") else {
        return Vec::new();
    };
    block
        .to_ascii_lowercase()
        .split(|character: char| {
            character.is_whitespace()
                || matches!(character, ',' | '[' | ']' | '|' | '(' | ')' | '{' | '}')
        })
        .filter(|token| token.starts_with("draft-") || *token == "none")
        .map(str::to_string)
        .collect()
}

/// True when the `--spec-type` options list `choice`
/// (`none,draft-simple,draft-mtp,…`).
fn spec_type_lists(help: &str, choice: &str) -> bool {
    spec_type_tokens(help).iter().any(|token| token == choice)
}

/// Read the `--lora-scaled` spelling from its own help block. Current builds
/// (b13107 among them) take `FNAME:SCALE` pairs separated by commas; older
/// ones take `FNAME SCALE` as two arguments. Sending the wrong one makes the
/// server exit at argument parsing, before it loads the model.
fn lora_scaled_syntax(help: &str) -> LoraScaledSyntax {
    if !advertises_option(help, "--lora-scaled") {
        return LoraScaledSyntax::None;
    }
    let compact: String = option_block(help, "--lora-scaled")
        .unwrap_or_default()
        .chars()
        .filter(|character| !character.is_whitespace())
        .collect::<String>()
        .to_ascii_uppercase();
    if compact.contains(":SCALE") {
        LoraScaledSyntax::Joined
    } else {
        LoraScaledSyntax::Separate
    }
}

/// The help text that belongs to one flag: from its first mention up to the
/// next top-level option line. Wrapped descriptions (llama.cpp keeps them well
/// under 80 columns) stay intact, while a later option's "auto" cannot leak in.
fn flag_block(help: &str, flag: &str) -> String {
    let Some(anchor) = help.find(flag) else {
        return String::new();
    };
    let mut block = String::new();
    for (index, line) in help[anchor..].lines().enumerate() {
        // Every new option line starts a different flag block, whether the
        // help indents option lines or not. Continuation text never does.
        if index > 0 && line.trim_start().starts_with('-') {
            break;
        }
        block.push_str(line);
        block.push('\n');
        if block.len() >= 400 {
            break;
        }
    }
    block
}

/// Decode a `--help` snapshot. A build that printed no help text gets the
/// modern layout, which is what every current release uses, and the caller
/// adds a warning so the assumption stays visible.
pub fn help_capabilities(help: &str, build: Option<u64>) -> HelpCapabilities {
    if help.trim().is_empty() {
        return HelpCapabilities {
            model_flag: Some("--model"),
            ctx_flag: Some("--ctx-size"),
            parallel_flag: Some("--parallel"),
            ngl_flag: Some("--n-gpu-layers"),
            flash: if build.map(|value| value >= 6_000).unwrap_or(false) {
                FlashSyntax::Choice
            } else {
                FlashSyntax::None
            },
            mmproj_flag: Some("--mmproj"),
            ..HelpCapabilities::default()
        };
    }

    let flash = if advertises(help, "--flash-attn") || advertises(help, "-fa") {
        let anchor = help.find("--flash-attn").or_else(|| help.find("-fa"));
        // Only inspect the block that belongs to the flag: a later option's
        // description must not be mistaken for this flag's argument list.
        let block: String = anchor
            .map(|index| &help[index..])
            .unwrap_or_default()
            .chars()
            .take(160)
            .collect();
        let choices = block.contains("on|off|auto")
            || block.contains("on\\|off\\|auto")
            || block.contains("[on");
        if choices {
            FlashSyntax::Choice
        } else {
            FlashSyntax::Bare
        }
    } else {
        FlashSyntax::None
    };

    let ngl_flag = first_flag(help, &["--n-gpu-layers", "--gpu-layers", "-ngl"]);
    // b7410 and newer take `auto` (and make it the default) and fit the model
    // to the free device memory. An explicit number disables that fit, which
    // is why the adapter only sends one when the user asked for a number.
    let ngl_auto = ngl_flag
        .map(|flag| flag_block(help, flag))
        .map(|block| block.to_ascii_lowercase().contains("auto"))
        .unwrap_or(false);

    HelpCapabilities {
        model_flag: first_flag(help, &["--model", "-m"]),
        ctx_flag: first_flag(help, &["--ctx-size", "-c", "--ctx"]),
        parallel_flag: first_flag(help, &["--parallel", "-np"]),
        ngl_flag,
        ngl_auto,
        flash,
        kv_cache: advertises(help, "--cache-type-k") && advertises(help, "--cache-type-v"),
        metrics: advertises(help, "--metrics"),
        jinja: advertises(help, "--jinja"),
        api_key: advertises_option(help, "--api-key") && api_key_env_supported(help),
        top_k: advertises(help, "--top-k"),
        alias: advertises(help, "--alias"),
        mmproj_flag: first_flag(help, &["--mmproj", "-mm"]),
        lora_flag: first_live_flag(help, &["--lora"]),
        lora_scaled: lora_scaled_syntax(help),
        moe_cache: advertises(help, "--moe-cache-mib")
            && advertises(help, "--moe-cache-cpu-share"),
        spec_type: advertises(help, "--spec-type"),
        draft_model_flag: first_flag(help, &["--spec-draft-model", "--model-draft", "-md"]),
        draft_device_flag: first_flag(help, &["--spec-draft-device", "--device-draft"]),
        draft_ngl_flag: first_flag(
            help,
            &["--spec-draft-ngl", "--gpu-layers-draft", "--n-gpu-layers-draft"],
        ),
        // Prefer the current names. `--draft-max` and `--draft-min` survive in
        // the help text as removed-argument notices and abort the launch.
        draft_n_max_flag: first_live_flag(
            help,
            &["--spec-draft-n-max", "--draft-max", "--draft-n"],
        ),
        draft_n_min_flag: first_live_flag(
            help,
            &["--spec-draft-n-min", "--draft-min", "--draft-n-min"],
        ),
        draft_p_min_flag: first_live_flag(help, &["--spec-draft-p-min", "--draft-p-min"]),
        spec_draft_simple: spec_type_lists(help, "draft-simple"),
        spec_draft_mtp: spec_type_lists(help, "draft-mtp"),
        device_flag: first_flag(help, &["--device", "-dev"]),
        kv_offload_off: advertises(help, "-nkvo") || advertises(help, "--no-kv-offload"),
        list_devices: advertises(help, "--list-devices"),
    }
}

#[derive(Debug, Clone)]
pub struct LlamaLayout {
    pub adapter: String,
    pub model_flag: &'static str,
    pub ctx_flag: Option<&'static str>,
    /// The build's parallel-slots flag (`--parallel` or `-np`), when advertised.
    pub parallel_flag: Option<&'static str>,
    pub ngl_flag: Option<&'static str>,
    /// This build accepts `--n-gpu-layers auto` and can fit the offload to the
    /// free device memory itself.
    pub ngl_auto: bool,
    pub flash: FlashSyntax,
    pub kv_cache: bool,
    pub metrics: bool,
    pub jinja: bool,
    /// This build accepts the Local API key through `LLAMA_API_KEY`, so a LAN
    /// bind can require it without a command-line argument.
    pub api_key: bool,
    pub top_k: bool,
    pub alias: bool,
    /// The flag this build uses for a multimodal projector, if it advertises
    /// vision support.
    pub mmproj_flag: Option<&'static str>,
    /// `--lora`, the fallback syntax that always applies a scale of 1.0.
    pub lora_flag: Option<&'static str>,
    /// How this build takes a per-adapter scale on `--lora-scaled`.
    pub lora_scaled: LoraScaledSyntax,
    /// This build advertises the PR #30966 MoE cache pipeline: host experts,
    /// a device-side cache, and CPU execution for the cache misses.
    pub moe_cache_cpu_share: bool,
    /// This build advertises `--spec-type`, which is where `draft-mtp` and
    /// `none` are selected. Older builds only take a draft model.
    pub spec_type: bool,
    /// The speculative draft-model flag this build uses, if it has one.
    pub draft_model_flag: Option<&'static str>,
    /// Where a draft model runs: `--spec-draft-device` or `--device-draft`.
    pub draft_device_flag: Option<&'static str>,
    /// How many draft layers live on the GPU: `--spec-draft-ngl` or an older
    /// `--gpu-layers-draft` alias.
    pub draft_ngl_flag: Option<&'static str>,
    /// `--spec-draft-n-max` (or legacy `--draft-max`): how many tokens the
    /// draft model proposes per step.
    pub draft_n_max_flag: Option<&'static str>,
    /// `--spec-draft-n-min` (or legacy `--draft-min`): the shortest accepted
    /// draft run.
    pub draft_n_min_flag: Option<&'static str>,
    /// `--spec-draft-p-min` (or legacy `--draft-p-min`): the minimum draft
    /// probability llama.cpp keeps.
    pub draft_p_min_flag: Option<&'static str>,
    /// This build's `--spec-type` lists `draft-simple`, the mode a plain draft
    /// model needs. Without it the server keeps its `none` default.
    pub spec_draft_simple: bool,
    /// This build's `--spec-type` lists `draft-mtp`.
    pub spec_draft_mtp: bool,
    /// Every `--spec-type` mode this build lists. Cross-architecture drafters
    /// (`dflash`, `eagle3`, …) select their own mode from this set.
    pub spec_types: Vec<String>,
}

pub struct LlamaRunner;

impl LlamaRunner {
    pub fn new() -> Self {
        Self
    }

    fn binary_path<R: Runtime>(app: &AppHandle<R>) -> AppResult<PathBuf> {
        let path = managed_binary_path(app, EngineKind::Llama)?;
        if !path.is_file() {
            return Err(AppError::message(format!(
                "llama-server is not installed at {}. Open Settings → llama.cpp sidecar, paste a llama.cpp release archive URL, and install it. Binaries live only in the managed bin folder."
            , path.display())));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path)
                .map_err(|err| super::io_error("Could not inspect llama-server", &path, err))?
                .permissions()
                .mode();
            if mode & 0o111 == 0 {
                return Err(AppError::message(format!(
                    "{} is not executable. Reinstall it from Settings or run `chmod 755 {}`.",
                    path.display(),
                    path.display()
                )));
            }
        }
        Ok(path)
    }

    async fn probe_full<R: Runtime>(
        &self,
        app: &AppHandle<R>,
        settings: &AppSettings,
    ) -> AppResult<(ProbeOutput, LlamaLayout, EngineProbe)> {
        let path = Self::binary_path(app)?;
        let bin = managed_bin_dir(app)?;
        let output = run_cli_probe(&path, Some(&bin)).await?;
        let (layout, mut warnings) = layout_for(&output, settings);
        if output.version_line.is_none() {
            warnings.push(
                "The binary did not report a version line; the launch flags were inferred from its help text."
                    .into(),
            );
        }
        let probe = EngineProbe {
            version: output.version_line.clone(),
            build: output.build,
            adapter: layout.adapter.clone(),
            warning: combine_warnings(None, warnings),
        };
        Ok((output, layout, probe))
    }

    fn validate_port(settings: &AppSettings, layout: &LlamaLayout) -> AppResult<()> {
        let host = settings.engine_hosts(layout.api_key).bind;
        let port = settings.llama_port;
        if port == 0 {
            return Err(AppError::message(
                "The llama.cpp port must be between 1 and 65535.",
            ));
        }
        let listener = std::net::TcpListener::bind((host.as_str(), port)).map_err(|err| {
            AppError::message(format!(
                "Port {port} on {host} is not available ({err}). Stop the process using it or choose another llama.cpp port."
            ))
        })?;
        drop(listener);
        Ok(())
    }
}

#[async_trait]
impl<R: Runtime> EngineRunner<R> for LlamaRunner {
    async fn spawn_process(
        &self,
        app: &AppHandle<R>,
        settings: &AppSettings,
    ) -> AppResult<EngineLaunch> {
        let path = Self::binary_path(app)?;
        let bin = managed_bin_dir(app)?;
        let (output, layout, mut probe) = self.probe_full(app, settings).await?;
        Self::validate_port(settings, &layout)?;
        // Auto offload is resolved against this launch's own probe, so a
        // CPU-only build, a missing GPU device and an extra-argument override
        // each keep their meaning. The clone never reaches the settings store:
        // the stored value stays Auto for the next model.
        let mut effective = settings.clone();
        let offload_note = resolve_offload(&mut effective, &layout, &output);
        let (mut args, mut build_warnings) = build_args(&effective, &layout)?;
        if let Some(note) = offload_note {
            build_warnings.push(note);
        }
        if let Some(warning) = guard_cpu_only_target(&mut args, &effective, &output) {
            build_warnings.push(warning);
        }
        // A known-broken Vulkan KV-cache combination skips straight to the
        // safe rung: spending a crash cycle to rediscover what the model
        // metadata already says would only slow the launch down.
        let mut pinned_to_cpu = false;
        if let Some(warning) = guard_vulkan_swa_kv_cache(&mut args, &effective, &output) {
            pinned_to_cpu = pins_cpu(&args);
            build_warnings.push(warning);
        }
        let hardware = crate::fit::hardware_profile();
        if let Some(warning) = guard_integrated_gpu_memory(
            &mut args,
            settings,
            &layout,
            &output,
            &hardware,
        ) {
            pinned_to_cpu = true;
            build_warnings.push(warning);
        }
        apply_launch_step(&mut args, &effective, &layout);
        if let Some(warning) = guard_moe_cache(&mut args, &effective, &hardware) {
            build_warnings.push(warning);
        }
        // An offloaded projector aborts the Vulkan vision warmup even when the
        // model itself fits the GPU, so keep the projector on the CPU on every
        // Vulkan launch, not only the CPU-pinned ones.
        if let Some(warning) = guard_mmproj_cpu(&mut args, &effective, &output) {
            build_warnings.push(warning);
        }
        let fallbacks = if pinned_to_cpu {
            Vec::new()
        } else {
            fallback_steps(&effective, &output)
        };
        let context_window = if layout.ctx_flag.is_some() {
            let total_ctx = effective.llama_ctx_size.clamp(512, 1_048_576);
            // llama-server divides `--ctx-size` across its parallel slots, so
            // chat budgeting must use the per-slot window or prompts overflow.
            let slots = effective_parallel_slots(&effective, &layout).max(1);
            (total_ctx / slots).max(1)
        } else {
            // Without a context flag the binary keeps its own default, which
            // is the only safe value to report to the request budget.
            16_384
        };
        probe.warning = combine_warnings(probe.warning.take(), build_warnings);
        let hosts = effective.engine_hosts(layout.api_key);
        let api_key = effective_api_key(&effective, &layout).to_string();

        let mut command = Command::new(&path);
        command
            .args(&args)
            .current_dir(&bin)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(false);
        apply_library_path(&mut command, Some(&bin));
        // Inherited environment variables and saved launch overrides must not
        // add another key or override the bind address; the launcher owns these.
        for name in MANAGED_ENGINE_ENV {
            command.env_remove(name);
        }
        for (name, value) in &settings.launch_env {
            if !managed_engine_env(name) {
                command.env(name, value);
            }
        }
        if !api_key.is_empty() {
            // Pass the key through the environment so it does not appear in
            // the process command line.
            command.env("LLAMA_API_KEY", &api_key);
        }
        #[cfg(unix)]
        command.process_group(0);

        let mut child = command
            .spawn()
            .map_err(|err| probe_spawn_error(&path, Some(&bin), err))?;
        let pid = child.id().ok_or_else(|| {
            AppError::message("llama-server started but did not expose a process id.")
        })?;
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let (exit_tx, exit_rx) = tokio::sync::watch::channel(None);

        let launch = EngineLaunch {
            kind: EngineKind::Llama,
            pid,
            host: hosts.connect,
            port: settings.llama_port,
            model: settings::expand_home(settings.llama_model_path.trim())
                .to_string_lossy()
                .to_string(),
            context_window,
            // The raw setting, not the expanded path: the UI compares it with
            // the same string it holds in settings.
            mmproj_path: {
                let projector = settings.llama_mmproj_path.trim();
                (layout.mmproj_flag.is_some() && !projector.is_empty())
                    .then(|| projector.to_string())
            },
            started_at_ms: now_ms(),
            probe,
            metrics_enabled: layout.metrics,
            calibration_supported: false,
            api_key,
            fallbacks,
            exit_rx: Some(exit_rx),
            base_url: None,
        };
        write_pidfile(app, &launch);

        if let Some(stdout) = stdout {
            spawn_log_reader(app.clone(), stdout, "stdout");
        }
        if let Some(stderr) = stderr {
            spawn_log_reader(app.clone(), stderr, "stderr");
        }

        let app_for_reaper = app.clone();
        let pid_for_reaper = pid;
        tauri::async_runtime::spawn(async move {
            let status = child.wait().await;
            let code = status.ok().and_then(|status| status.code());
            let _ = exit_tx.send(Some(code.unwrap_or(-1)));
            super::remove_pidfile(&app_for_reaper);
            if let Some(supervisor) = supervisor_handle(&app_for_reaper) {
                let _ = supervisor
                    .clear_if_pid(&app_for_reaper, pid_for_reaper, Some(code.unwrap_or(-1)))
                    .await;
            }
        });

        Ok(launch)
    }

    async fn kill_process(&self, app: &AppHandle<R>, launch: &EngineLaunch) -> AppResult<()> {
        if !pid_alive(launch.pid) {
            super::remove_pidfile(app);
            return Ok(());
        }

        signal_group(launch.pid, libc::SIGTERM);
        let stopped = match &launch.exit_rx {
            Some(rx) => wait_for_exit(rx, Duration::from_secs(6)).await,
            None => false,
        };
        if !stopped {
            signal_group(launch.pid, libc::SIGKILL);
            if let Some(rx) = &launch.exit_rx {
                let _ = wait_for_exit(rx, Duration::from_secs(2)).await;
            }
            tokio::time::sleep(Duration::from_millis(150)).await;
        }

        if pid_alive(launch.pid) {
            return Err(AppError::message(format!(
                "llama-server (pid {}) did not exit after SIGTERM and SIGKILL. Check for a stuck child process before starting another engine.",
                launch.pid
            )));
        }
        super::remove_pidfile(app);
        Ok(())
    }

    async fn monitor_telemetry(
        &self,
        app: &AppHandle<R>,
        launch: EngineLaunch,
    ) -> AppResult<()> {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(2))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        let metrics_url = format!("http://{}:{}/metrics", launch.host, launch.port);
        let mut previous: Option<(Instant, u64, u64, u64)> = None;

        loop {
            if !pid_alive(launch.pid) {
                return Ok(());
            }
            let now = Instant::now();
            let (completion, prompt, kv) = if launch.metrics_enabled {
                fetch_metrics(&client, &metrics_url, &launch.api_key).await
            } else {
                (0, 0, 0.0)
            };
            let (read_bytes, read_ops, rss_bytes) = process_counters(launch.pid);
            let (tokens_per_second, read_bytes_per_sec, read_ops_per_sec) =
                if let Some((at, last_completion, last_read, last_ops)) = previous {
                    let seconds = now.duration_since(at).as_secs_f64().max(0.001);
                    (
                        completion.saturating_sub(last_completion) as f64 / seconds,
                        read_bytes.saturating_sub(last_read) as f64 / seconds,
                        read_ops.saturating_sub(last_ops) as f64 / seconds,
                    )
                } else {
                    (0.0, 0.0, 0.0)
                };
            previous = Some((now, completion, read_bytes, read_ops));

            let payload = EngineTelemetry {
                engine: EngineKind::Llama,
                pid: Some(launch.pid),
                tokens_per_second: round2(tokens_per_second),
                prompt_tokens_total: prompt,
                completion_tokens_total: completion,
                kv_cache_usage: round4(kv),
                read_bytes_per_sec: read_bytes_per_sec.round() as u64,
                read_ops_per_sec: read_ops_per_sec.round() as u64,
                rss_bytes,
                replies_total: 0,
                expert_cache_bytes: 0,
                expert_cache_hit_ratio: 0.0,
                expert_preload_done: 0,
                expert_preload_total: 0,
                gpu_tier_bytes: 0,
                sampled_at_ms: now_ms(),
            };
            let _ = app.emit("engine://telemetry", payload);
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
    }
}

/// Parse one flag's value from split extra arguments, in either the
/// `--flag value` or `--flag=value` spelling. Returns `Some("")` when the flag
/// is present without a value.
fn extra_flag_value(arguments: &[String], flags: &[&str]) -> Option<String> {
    for (index, argument) in arguments.iter().enumerate() {
        for flag in flags {
            if argument == flag {
                return Some(arguments.get(index + 1).cloned().unwrap_or_default());
            }
            if let Some(rest) = argument.strip_prefix(flag) {
                if let Some(value) = rest.strip_prefix('=') {
                    return Some(value.to_string());
                }
            }
        }
    }
    None
}

/// How many parallel slots this launch will actually use. A value in Extra
/// arguments wins over the setting; an unparsable value keeps llama.cpp's
/// single-slot default.
pub(crate) fn effective_parallel_slots(settings: &AppSettings, layout: &LlamaLayout) -> u32 {
    let extra = shell_words::split(&settings.llama_extra_args).unwrap_or_default();
    if let Some(raw) = extra_flag_value(&extra, &["--parallel", "-np"]) {
        return raw
            .trim()
            .parse::<u32>()
            .ok()
            .filter(|value| *value > 0)
            .map(|value| value.min(64))
            .unwrap_or(1);
    }
    if layout.parallel_flag.is_some() && settings.parallel_slots > 1 {
        settings.parallel_slots.clamp(1, settings::MAX_PARALLEL_SLOTS)
    } else {
        1
    }
}

/// True when Extra llama arguments already set one of `flags`, in either the
/// `--flag value` or the `--flag=value` spelling.
fn sets_extra_flag(raw: &str, flags: &[&str]) -> bool {
    shell_words::split(raw)
        .unwrap_or_default()
        .iter()
        .any(|argument| {
            flags.iter().any(|flag| {
                argument == flag
                    || argument.strip_prefix(flag).is_some_and(|rest| rest.starts_with('='))
            })
        })
}

/// How one launch decides its GPU offload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OffloadPlan {
    /// The setting names a layer count, including 0 for CPU-only.
    Explicit,
    /// `Extra llama arguments` choose the layer count; the adapter stays out.
    ExtraArgs,
    /// The probed build fits the offload to the free device memory itself.
    BuildAutoFit,
    /// An older build: pin the layer count this machine can hold.
    Estimated,
    /// No accelerator device was reported, so the CPU is the only target.
    CpuOnly,
}

fn offload_plan(layers: i32, extra_args: &str, ngl_auto: bool, gpu_present: bool) -> OffloadPlan {
    if layers >= 0 {
        return OffloadPlan::Explicit;
    }
    if sets_extra_flag(extra_args, &["-ngl", "--gpu-layers", "--n-gpu-layers"]) {
        return OffloadPlan::ExtraArgs;
    }
    if !gpu_present {
        return OffloadPlan::CpuOnly;
    }
    if ngl_auto {
        OffloadPlan::BuildAutoFit
    } else {
        OffloadPlan::Estimated
    }
}

/// The layer count an older build can hold at the configured context, using
/// the model's real block count and this machine's VRAM. Returns
/// `(recommended layers, model layers)`.
fn estimated_offload(settings: &AppSettings, layout: &LlamaLayout) -> (u32, u32) {
    let path = settings::expand_home(settings.llama_model_path.trim());
    let file_size = std::fs::metadata(&path).map(|meta| meta.len()).unwrap_or(0);
    let block_count = crate::gguf::layer_count(&path.to_string_lossy());
    let profile = crate::fit::hardware_profile();
    let estimate = crate::fit::estimate_model_fit_parallel(
        file_size,
        block_count,
        settings.llama_ctx_size,
        &profile,
        effective_parallel_slots(settings, layout),
    );
    let layers = estimate.block_count.or(block_count).unwrap_or(32);
    (estimate.recommended_gpu_layers, layers)
}

/// Turn the Auto setting into the request this launch will actually send. An
/// explicit layer count (including 0) and `Extra llama arguments` are left
/// untouched, so the setting keeps meaning what the user chose.
fn resolve_offload(
    settings: &mut AppSettings,
    layout: &LlamaLayout,
    output: &ProbeOutput,
) -> Option<String> {
    let plan = offload_plan(
        settings.llama_gpu_layers,
        &settings.llama_extra_args,
        layout.ngl_auto,
        reports_gpu_device(&output.devices),
    );
    match plan {
        OffloadPlan::Explicit | OffloadPlan::ExtraArgs => None,
        OffloadPlan::CpuOnly => {
            settings.llama_gpu_layers = 0;
            None
        }
        // The expected default: the build fits itself and the Engine panel
        // already says "Auto GPU layers", so this is not a warning.
        OffloadPlan::BuildAutoFit => None,
        OffloadPlan::Estimated => {
            let (recommended, layers) = estimated_offload(settings, layout);
            settings.llama_gpu_layers = recommended as i32;
            Some(format!(
                "GPU offload: Auto → {recommended} of {layers} layers, the most this build's VRAM estimate can hold at this context. Set a fixed layer count or update llama.cpp for its own `--fit` pass."
            ))
        }
    }
}

/// llama.cpp b12728's automatic device fitting can put the KV cache of a
/// zero-GPU-layer model into a Vulkan buffer and abort in the scheduler before
/// the server binds its port. `--device none` is the launch flag that pins the
/// process to the CPU, so use it whenever the probe found an accelerator. An
/// explicit `--device` in Extra llama arguments still wins, and a CPU-only host
/// gets neither the flag nor the warning.
fn guard_cpu_only_target(
    args: &mut Vec<String>,
    settings: &AppSettings,
    output: &ProbeOutput,
) -> Option<String> {
    // Auto (-1) still asks for GPU offload; an explicit 0 — in the setting or
    // in Extra llama arguments — is CPU-only.
    if !(settings.llama_gpu_layers == 0 || extra_args_pin_cpu(&settings.llama_extra_args))
        || !reports_gpu_device(&output.devices)
        || !advertises(&output.help_text, "--device")
        || sets_extra_flag(&settings.llama_extra_args, &["-dev", "--device"])
    {
        return None;
    }
    args.push("--device".into());
    args.push("none".into());
    Some(
        "This llama.cpp build can auto-select a GPU device even when GPU layers are 0. The launch was forced to the CPU with `--device none`; add an explicit `--device` in Extra llama arguments to override."
            .into(),
    )
}

/// Last llama.cpp build whose Vulkan path scheduled the KV cache of
/// sliding-window models correctly. Newer builds abort in `ggml_backend_sched`
/// before the server can answer `/health`; upstream issue #29082 tracks it.
pub const LAST_GOOD_VULKAN_KV_OFFLOAD_BUILD: u64 = 12_236;

/// First llama.cpp build that schedules the same hybrid KV cache on Vulkan
/// again. b13132 loaded an LFM2 24B MoE model with 20 of 41 layers on Vulkan0,
/// a Vulkan0 KV buffer and a Vulkan0 compute buffer, then answered `/health`;
/// b13107 aborted in `ggml_backend_sched` before the server bound its port.
pub const VULKAN_KV_FIXED_IN_BUILD: u64 = 13_132;

/// llama.cpp's Vulkan backend could not schedule the KV cache of a
/// sliding-window, recurrent or convolution-hybrid model when that cache lived
/// in GPU memory:
///
/// `pre-allocated tensor (cache_k_l1 (view)) in a buffer (Vulkan0) that cannot
/// run the operation (SET_ROWS)`
///
/// The scheduler calls `GGML_ABORT`, so the server died with SIGABRT before it
/// bound the port. The bug appeared in builds after b12236 and was fixed in
/// b13132. Qwen3.8 is one such hybrid model: its GGUF has recurrent layers and
/// a full-attention interval instead of a sliding-window size. On the affected
/// builds no KV flag avoids the abort, and `-nkvo` is not a free workaround: it
/// leaves attention on the CPU while the weights stay on the GPU. On the
/// Vulkan-only hosts this affects, running the whole model on the CPU measured
/// roughly twice the throughput of that split (`--device none`), so the adapter
/// drops GPU offload instead. Returns the warning that describes the
/// substitution.
fn guard_vulkan_swa_kv_cache(
    args: &mut Vec<String>,
    settings: &AppSettings,
    output: &ProbeOutput,
) -> Option<String> {
    let advertises_flag =
        advertises(&output.help_text, "-nkvo") || advertises(&output.help_text, "--no-kv-offload");
    if !advertises_flag || !super::reports_vulkan(&output.devices) {
        return None;
    }
    // With no offloaded layers the cache never reaches a GPU buffer. Auto may
    // still offload, so it must go through the same guard as a pinned count.
    if settings.llama_gpu_layers == 0 {
        return None;
    }
    // The bounds come from `compat.json` when it is reachable, so a build that
    // upstream fixes does not need an app release to become usable again.
    let limit = crate::provision::vulkan_kv_offload_limit();
    let fixed = crate::provision::vulkan_kv_fixed_in_build();
    if output
        .build
        .map(|build| build <= limit || (fixed > 0 && build >= fixed))
        .unwrap_or(false)
    {
        return None;
    }
    // The user's own KV-cache or device flags always win over this fallback.
    if sets_extra_flag(
        &settings.llama_extra_args,
        &[
            "-kvo",
            "--kv-offload",
            "-nkvo",
            "--no-kv-offload",
            "--device",
            "-dev",
        ],
    ) {
        return None;
    }
    let model = settings::expand_home(settings.llama_model_path.trim());
    let risk = crate::gguf::vulkan_kv_cache_risk(&model.to_string_lossy());
    if risk == crate::gguf::VulkanKvRisk::None {
        return None;
    }

    let mut used_cpu = false;
    if advertises(&output.help_text, "--device") {
        args.push("--device".into());
        args.push("none".into());
        used_cpu = true;
    } else {
        args.push("-nkvo".into());
    }
    let action = match (used_cpu, risk) {
        (true, crate::gguf::VulkanKvRisk::ConvHybrid) => {
            "This launch runs the model on the CPU with `--device none`: for this model family a host KV cache does not help, and partial offload with or without `-nkvo` stops the same way."
        }
        (true, _) => {
            "This launch runs the model on the CPU with `--device none`. Add `-nkvo` to Extra llama arguments to keep the weights on the GPU with a host KV cache."
        }
        (false, _) => "This launch keeps the KV cache in system RAM with `-nkvo`.",
    };
    Some(format!(
        "llama.cpp's Vulkan backend aborts while reserving the KV cache of sliding-window or hybrid models when that cache is offloaded to the GPU (upstream issue #29082; b{limit} is the last known-good build). {action} Do not add `-kvo`: forcing GPU KV offload reproduces this abort for this model."
    ))
}

/// On an integrated GPU the "VRAM" is the same system RAM the CPU uses. When
/// Auto offload would transfer a model whose weights plus KV cache already do
/// not fit safely in RAM, the GPU copy and the host page cache contend for the
/// same memory and the process can OOM. Run those launches on the CPU with the
/// model mmap'ed from disk, which keeps the memory reclaimable. Discrete GPUs
/// have separate VRAM, and explicit layer counts, devices, fit flags or MoE
/// placement flags always override this guard.
fn guard_integrated_gpu_memory(
    args: &mut Vec<String>,
    settings: &AppSettings,
    layout: &LlamaLayout,
    output: &ProbeOutput,
    hardware: &crate::fit::HardwareProfile,
) -> Option<String> {
    if settings.llama_gpu_layers >= 0
        || !layout.ngl_auto
        || layout.ngl_flag.is_none()
        || !hardware.gpu_integrated
        || hardware.ram_total_bytes == 0
        || !super::reports_vulkan(&output.devices)
        || pins_cpu(args)
        || !advertises(&output.help_text, "--device")
        || sets_extra_flag(
            &settings.llama_extra_args,
            &[
                "-ngl",
                "--gpu-layers",
                "--n-gpu-layers",
                "--device",
                "-dev",
                "--fit",
                "-fit",
                "--fit-target",
                "-fitt",
                "--fit-ctx",
                "-fitc",
                "--cpu-moe",
                "-cmoe",
                "--n-cpu-moe",
                "-ncmoe",
                "--override-tensor",
                "-ot",
            ],
        )
    {
        return None;
    }
    let model = settings::expand_home(settings.llama_model_path.trim());
    let file_size = std::fs::metadata(&model).map(|meta| meta.len()).unwrap_or(0);
    if file_size == 0 {
        return None;
    }
    let layers = crate::gguf::layer_count(&model.to_string_lossy());
    let estimate = crate::fit::estimate_model_fit_parallel(
        file_size,
        layers,
        settings.llama_ctx_size,
        hardware,
        effective_parallel_slots(settings, layout),
    );
    let ram_budget = if hardware.ram_available_bytes > 0 {
        hardware.ram_available_bytes.min(hardware.ram_total_bytes)
    } else {
        hardware.ram_total_bytes
    };
    let safe_limit = ram_budget.saturating_mul(9) / 10;
    if estimate.total_needed_bytes <= safe_limit {
        return None;
    }
    force_cpu_launch(args, layout);
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    Some(format!(
        "Auto GPU offload was disabled for this model on the integrated GPU: its weights plus KV cache need about {:.1} GiB, more than the {:.1} GiB of shared system memory that is safe to use. This launch runs on the CPU with `--device none`, so the model stays mmap'ed from disk instead of competing with a GPU copy for RAM. For a Mixture-of-Experts model, turn on Direct CPU MoE Compute in Engine Settings to keep the experts in RAM while the GPU runs the rest. Add `--n-gpu-layers` or `--device` in Extra llama arguments to override.",
        estimate.total_needed_bytes as f64 / GIB,
        ram_budget as f64 / GIB,
    ))
}

/// Direct CPU MoE's GPU expert cache (`--moe-cache-mib` plus
/// `--moe-cache-cpu-share`) is optional: `--cpu-moe` keeps the experts in RAM
/// without it. The cache breaks two launches an Auto-Tune user can hit:
///
/// * A launch pinned to the CPU (`--device none`, from a zero layer count, the
///   integrated-GPU guard or the CPU fallback rung) exits at load with
///   "MoE cache requires a GPU backend".
/// * A GPU with less free memory than the adapter's 2 GiB cache request can
///   lose its Vulkan device at load (`radv/amdgpu: Not enough memory for
///   command submission`, as seen on a 512 MB iGPU).
///
/// Drop the adapter's cache flags in both cases and keep the expert and
/// thread flags. Flags the user wrote in Extra llama arguments are left alone.
fn guard_moe_cache(
    args: &mut Vec<String>,
    settings: &AppSettings,
    hardware: &crate::fit::HardwareProfile,
) -> Option<String> {
    const MOE_CACHE_MIB: u64 = 2048;
    if !settings.llama_direct_cpu_moe {
        return None;
    }
    let cpu_pinned = pins_cpu(args);
    let vram_budget = if hardware.vram_free_bytes > 0 {
        hardware.vram_free_bytes
    } else {
        hardware.vram_total_bytes
    };
    let cache_bytes = MOE_CACHE_MIB * 1024 * 1024;
    if !cpu_pinned && vram_budget >= cache_bytes {
        return None;
    }
    let extra = &settings.llama_extra_args;
    let mut removed = false;
    for flag in ["--moe-cache-mib", "--moe-cache-cpu-share"] {
        if sets_extra_flag(extra, &[flag]) {
            continue;
        }
        removed |= strip_flag_with_value(args, flag);
    }
    if !removed {
        return None;
    }
    let warning = if cpu_pinned {
        "Direct CPU MoE's GPU cache flags were omitted because this launch is pinned to the CPU (`--device none`); the experts still run on the CPU with `--cpu-moe` and the configured threads. Add `--moe-cache-mib` to Extra llama arguments to force the cache."
            .to_string()
    } else {
        format!(
            "Direct CPU MoE's {MOE_CACHE_MIB} MiB GPU cache needs more free VRAM than this GPU has ({} MiB). The cache flags were omitted; the experts still run in RAM with `--cpu-moe` and the configured threads.",
            vram_budget / (1024 * 1024)
        )
    };
    Some(warning)
}

/// Remove every `flag value` and `flag=value` spelling from the argument list.
fn strip_flag_with_value(args: &mut Vec<String>, flag: &str) -> bool {
    let before = args.len();
    let mut index = 0;
    while index < args.len() {
        let argument = args[index].clone();
        if argument == flag {
            args.remove(index);
            if index < args.len() && !args[index].starts_with('-') {
                args.remove(index);
            }
            continue;
        }
        if argument
            .strip_prefix(flag)
            .is_some_and(|rest| rest.starts_with('='))
        {
            args.remove(index);
            continue;
        }
        index += 1;
    }
    args.len() != before
}

/// Keep the multimodal projector on the CPU on Vulkan, even when the model
/// keeps its GPU layers. llama.cpp sends the projector to the first GPU device
/// by default, and the Vulkan backend aborts in
/// `ggml_backend_vk_device_supports_op` while warming up a vision tower; the
/// crash is in mtmd, so it hits every vision family, not only hybrid models.
/// `--mmproj-device none` (or `--no-mmproj-offload` on builds without it)
/// avoids it. An explicit choice in Extra llama arguments always wins.
fn guard_mmproj_cpu(
    args: &mut Vec<String>,
    settings: &AppSettings,
    output: &ProbeOutput,
) -> Option<String> {
    if settings.llama_mmproj_path.trim().is_empty()
        || !(advertises(&output.help_text, "--mmproj")
            || advertises(&output.help_text, "-mm"))
    {
        return None;
    }
    let cpu_launch = pins_cpu(args);
    // A CUDA/Metal launch on a host that also lists Vulkan is not exposed to
    // the Vulkan vision bug, so leave its projector where the user put it.
    if !cpu_launch
        && (!super::reports_vulkan(&output.devices) || targets_non_vulkan_device(args))
    {
        return None;
    }
    // Already pinned by an earlier step or by the user.
    if args
        .windows(2)
        .any(|pair| matches!(pair[0].as_str(), "--mmproj-device" | "-mmdev") && pair[1] == "none")
        || args.iter().any(|argument| argument == "--no-mmproj-offload")
    {
        return None;
    }
    let extra = &settings.llama_extra_args;
    if ["--mmproj-device", "-mmdev", "--mmproj-offload", "--no-mmproj-offload"]
        .iter()
        .any(|flag| sets_extra_flag(extra, &[flag]))
    {
        return None;
    }
    let device_flag = first_live_flag(&output.help_text, &["--mmproj-device", "-mmdev"]);
    let pinned = if let Some(flag) = device_flag {
        args.push(flag.into());
        args.push("none".into());
        true
    } else if advertises_option(&output.help_text, "--no-mmproj-offload") {
        args.push("--no-mmproj-offload".into());
        true
    } else {
        false
    };
    if !pinned {
        return if cpu_launch {
            // With `--device none` there is no GPU to offload to, so the
            // projector already runs on the CPU.
            None
        } else {
            Some(
                "llama.cpp's Vulkan backend can abort while warming up a GPU-offloaded vision projector, and this llama-server build has no `--mmproj-device` or `--no-mmproj-offload` flag to keep it on the CPU. Update llama.cpp or run this model on the CPU."
                    .into(),
            )
        };
    }
    Some(
        match (cpu_launch, device_flag.is_some()) {
            (true, _) => "This launch runs the model on the CPU, so the multimodal projector is pinned there too. Add an explicit projector device in Extra llama arguments to override.",
            (false, true) => "The model keeps its GPU layers, but the multimodal projector stays on the CPU: llama.cpp's Vulkan backend aborts while warming up an offloaded vision tower. Add an explicit projector device in Extra llama arguments to force GPU offload.",
            (false, false) => "The model keeps its GPU layers, but the multimodal projector stays on the CPU: llama.cpp's Vulkan backend aborts while warming up an offloaded vision tower. Remove `--no-mmproj-offload` from Extra llama arguments to force GPU offload.",
        }
        .into(),
    )
}

/// True when Extra llama arguments ask for zero GPU layers. `build_args`
/// leaves the flag to the user, so the CPU guard has to read it here.
fn extra_args_pin_cpu(raw: &str) -> bool {
    let Ok(arguments) = shell_words::split(raw) else {
        return false;
    };
    arguments.windows(2).any(|pair| {
        matches!(pair[0].as_str(), "-ngl" | "--gpu-layers" | "--n-gpu-layers")
            && pair[1].trim() == "0"
    }) || arguments.iter().any(|argument| {
        ["-ngl=", "--gpu-layers=", "--n-gpu-layers="]
            .iter()
            .any(|prefix| {
                argument
                    .strip_prefix(prefix)
                    .map(|value| value.trim() == "0")
                    .unwrap_or(false)
            })
    })
}

/// True when the argument list already pins the launch to the CPU.
fn pins_cpu(args: &[String]) -> bool {
    args.windows(2).any(|pair| {
        matches!(pair[0].as_str(), "--device" | "-dev") && pair[1] == "none"
    }) || args
        .iter()
        .any(|argument| matches!(argument.as_str(), "--device=none" | "-dev=none"))
}

/// True when the arguments explicitly select a non-Vulkan GPU. A host can
/// list Vulkan and CUDA at once; pinning the projector on a CUDA launch would
/// only slow vision down.
fn targets_non_vulkan_device(args: &[String]) -> bool {
    let non_vulkan = |value: &str| {
        value != "none" && !value.to_ascii_lowercase().contains("vulkan")
    };
    args.windows(2)
        .any(|pair| matches!(pair[0].as_str(), "--device" | "-dev") && non_vulkan(&pair[1]))
        || args.iter().any(|argument| {
            ["--device=", "-dev="]
                .iter()
                .any(|prefix| argument.strip_prefix(prefix).is_some_and(non_vulkan))
        })
}

/// The GPU rungs still worth trying for this launch, in order.
///
/// Step 1 is the launch itself (full GPU). When it dies before `/health`
/// answers, the supervisor retries with the first step here:
///
/// 1. `-nkvo`: weights stay on the GPU, the KV cache moves to system RAM.
/// 2. `--device none`: the whole model runs on the CPU.
///
/// A user who set `--device`, `-nkvo` or `-kvo` in Extra llama arguments has
/// already made this decision, so the ladder stays out of the way.
fn fallback_steps(settings: &AppSettings, output: &ProbeOutput) -> Vec<FallbackStep> {
    let step = settings.llama_launch_step.as_str();
    if step == "cpu" {
        return Vec::new();
    }
    // A negative value is Auto: the launch still targets the GPU, so it keeps
    // the same fallback ladder as a pinned layer count.
    if settings.llama_gpu_layers == 0 || !reports_gpu_device(&output.devices) {
        return Vec::new();
    }
    if sets_extra_flag(
        &settings.llama_extra_args,
        &[
            "--device",
            "-dev",
            "-nkvo",
            "--no-kv-offload",
            "-kvo",
            "--kv-offload",
        ],
    ) {
        return Vec::new();
    }
    let host_kv = advertises(&output.help_text, "-nkvo")
        || advertises(&output.help_text, "--no-kv-offload");
    let cpu = advertises(&output.help_text, "--device");
    let mut steps = Vec::new();
    if step != "host-kv" && host_kv {
        steps.push(FallbackStep::HostKv);
    }
    if cpu {
        steps.push(FallbackStep::Cpu);
    }
    steps
}

/// Rewrite the already-built argument list for the selected rung. Doing it
/// here, rather than appending a second `--n-gpu-layers`, keeps the launch
/// command honest in the engine log.
fn apply_launch_step(args: &mut Vec<String>, settings: &AppSettings, layout: &LlamaLayout) {
    match settings.llama_launch_step.as_str() {
        "host-kv" => {
            if !args.iter().any(|argument| argument == "-nkvo") {
                args.push("-nkvo".into());
            }
        }
        "cpu" => force_cpu_launch(args, layout),
        _ => {}
    }
}

fn force_cpu_launch(args: &mut Vec<String>, layout: &LlamaLayout) {
    if let Some(flag) = layout.ngl_flag {
        match args.iter().position(|argument| argument == flag) {
            Some(index) if index + 1 < args.len() => args[index + 1] = "0".into(),
            _ => {
                args.push(flag.into());
                args.push("0".into());
            }
        }
    }
    if !pins_cpu(args) {
        args.push("--device".into());
        args.push("none".into());
    }
}

fn layout_for(output: &ProbeOutput, settings: &AppSettings) -> (LlamaLayout, Vec<String>) {
    let help = output.help_text.as_str();
    let help_missing = help.trim().is_empty();
    let build = output.build;
    let legacy = build.map(|value| value < 3_000).unwrap_or(false);
    let caps = help_capabilities(help, build);
    let spec_types = spec_type_tokens(help);
    let mut warnings = Vec::new();

    if help_missing {
        warnings.push(
            "`--help` returned no text; the adapter fell back to the standard llama-server flag layout."
                .into(),
        );
    }
    match build {
        None => warnings.push(
            "The llama-server build number could not be parsed; optional flags are only used when `--help` advertises them."
                .into(),
        ),
        Some(value) if !(3_000..=20_000).contains(&value) => warnings.push(format!(
            "llama-server build b{value} is outside the tested range (b3000–b20000). The adapter is using the closest known layout."
        )),
        _ => {}
    }

    let mmproj_flag = caps.mmproj_flag;
    if mmproj_flag.is_none() && !settings.llama_mmproj_path.trim().is_empty() {
        warnings.push(
            "This llama-server build does not advertise `--mmproj`; the selected vision projector will not be loaded, so image input will stay unavailable. Update llama.cpp or remove the projector path."
                .into(),
        );
    }

    if legacy {
        warnings.push(
            "This is a legacy llama-server build. Context and GPU flags use the short forms, and KV-cache/telemetry flags are disabled."
                .into(),
        );
        return (
            LlamaLayout {
                adapter: format!("llama-server/classic{}", build_label(build)),
                model_flag: "--model",
                ctx_flag: Some("-c"),
                parallel_flag: caps.parallel_flag,
                ngl_flag: Some("-ngl"),
                ngl_auto: false,
                flash: FlashSyntax::None,
                kv_cache: false,
                metrics: false,
                jinja: false,
                api_key: caps.api_key,
                top_k: false,
                alias: false,
                mmproj_flag,
                lora_flag: caps.lora_flag,
                lora_scaled: caps.lora_scaled,
                moe_cache_cpu_share: false,
                spec_type: false,
                draft_model_flag: None,
                draft_device_flag: None,
                draft_ngl_flag: None,
                draft_n_max_flag: None,
                draft_n_min_flag: None,
                draft_p_min_flag: None,
                spec_draft_simple: false,
                spec_draft_mtp: false,
                spec_types: Vec::new(),
            },
            warnings,
        );
    }

    let model_flag = match caps.model_flag {
        Some(flag) => flag,
        None => {
            warnings.push(
                "Neither `--model` nor `-m` was found in the help text; using `--model` and falling back to the server's error if the build differs."
                    .into(),
            );
            "--model"
        }
    };
    let ctx_flag = caps.ctx_flag;
    if ctx_flag.is_none() {
        warnings.push(
            "No context-size flag was advertised; the context value is left to the binary's default."
                .into(),
        );
    }
    let parallel_flag = caps.parallel_flag;
    if settings.parallel_slots > 1 && parallel_flag.is_none() {
        warnings.push(
            "This llama-server build does not advertise `--parallel` or `-np`; parallel slots were ignored."
                .into(),
        );
    }
    let ngl_flag = caps.ngl_flag;
    let ngl_auto = caps.ngl_auto;
    if ngl_flag.is_none() {
        warnings.push(
            "No GPU-layer flag was advertised; GPU offload is disabled for this build."
                .into(),
        );
    }
    let flash = caps.flash;
    let kv_cache = caps.kv_cache;
    let metrics = caps.metrics;
    let jinja = caps.jinja;
    let top_k = caps.top_k;
    let alias = caps.alias;
    let moe_cache_cpu_share = caps.moe_cache;
    let spec_type = caps.spec_type;
    let draft_model_flag = caps.draft_model_flag;
    let draft_device_flag = caps.draft_device_flag;
    let draft_ngl_flag = caps.draft_ngl_flag;
    let spec_draft_simple = caps.spec_draft_simple;
    let spec_draft_mtp = caps.spec_draft_mtp;
    // A dflash/eagle drafter is a different architecture from the model it
    // drafts for, so it runs through its own `--spec-type` mode instead of
    // `draft-simple`.
    let cross_arch_draft = if settings.llama_draft_path.trim().is_empty() {
        None
    } else {
        crate::companions::inspect_gguf_metadata(settings.llama_draft_path.trim())
            .ok()
            .and_then(|info| crate::companions::draft_spec_type(&info))
    };
    let mtp_mode = settings::normalize_llama_mtp_mode(&settings.llama_mtp_mode) == "mtp";
    if mtp_mode && !spec_type {
        warnings.push(
            "This llama-server build does not advertise `--spec-type`, so MTP heads cannot be enabled. Update llama.cpp or use a plain draft model."
                .into(),
        );
    }
    if mtp_mode && spec_type && !spec_draft_mtp {
        warnings.push(
            "This llama-server build's `--spec-type` does not list `draft-mtp`; the MTP mode cannot be selected. Update llama.cpp or choose Auto with a plain draft model."
                .into(),
        );
    }
    let draft_configured = !settings.llama_mtp_path.trim().is_empty()
        || !settings.llama_draft_path.trim().is_empty();
    if draft_configured && draft_model_flag.is_none() {
        warnings.push(
            "This llama-server build does not advertise a speculative draft-model flag; the selected MTP head file or draft model will be ignored."
                .into(),
        );
    }
    if settings::normalize_draft_placement(&settings.llama_drafts_on) != "auto"
        && draft_device_flag.is_none()
        && draft_ngl_flag.is_none()
    {
        warnings.push(
            "This llama-server build does not advertise draft placement flags; the draft placement setting will be ignored."
                .into(),
        );
    }

    // Only emit draft tuning flags the probed build still accepts. The legacy
    // `--draft-max`/`--draft-min` spellings are printed as removed-argument
    // notices on current builds, so they must not be trusted from the help
    // text alone: the server exits before loading the model if they are sent.
    let draft_n_max_flag = caps.draft_n_max_flag;
    let draft_n_min_flag = caps.draft_n_min_flag;
    let draft_p_min_flag = caps.draft_p_min_flag;
    if draft_configured && draft_n_max_flag.is_none() {
        warnings.push(
            "This llama-server build advertises neither `--spec-draft-n-max` nor `--draft-max`; the draft length settings will be ignored."
                .into(),
        );
    }
    if draft_configured && spec_type && !spec_draft_simple && !mtp_mode && cross_arch_draft.is_none() {
        warnings.push(
            "This llama-server build's `--spec-type` does not list `draft-simple`, so the draft model cannot be enabled explicitly. Update llama.cpp to use speculative decoding here."
                .into(),
        );
    }
    if let Some(kind) = cross_arch_draft {
        if !spec_types.iter().any(|value| value == kind) {
            warnings.push(format!(
                "This llama-server build's `--spec-type` does not list `{kind}`, so the selected drafter cannot run. Update llama.cpp in Settings → llama.cpp, or pair a same-architecture draft model."
            ));
        }
    }

    if !kv_cache
        && (settings::normalize_kv_cache(&settings.llama_kv_cache_k) != "f16"
            || settings::normalize_kv_cache(&settings.llama_kv_cache_v) != "f16")
    {
        warnings.push(
            "This build does not advertise KV-cache type flags; the requested cache quantization will be ignored."
                .into(),
        );
    }
    if flash == FlashSyntax::None && !settings.llama_flash_attn.eq_ignore_ascii_case("auto") {
        warnings.push(
            "This build does not advertise Flash Attention; the selected value will be ignored."
                .into(),
        );
    }
    if !metrics {
        warnings.push(
            "This build does not advertise `--metrics`; token telemetry will use process counters only."
                .into(),
        );
    }
    if !jinja {
        warnings.push(
            "This build does not advertise `--jinja`; OpenAI tool calling in the studio may be unavailable."
                .into(),
        );
    }
    if !moe_cache_cpu_share && settings.llama_direct_cpu_moe {
        warnings.push(
            "This llama-server build does not advertise `--moe-cache-mib` and `--moe-cache-cpu-share` (llama.cpp b12191 or newer). Direct CPU MoE Compute was ignored."
                .into(),
        );
    }

    let tier = if build.map(|value| value < 6_000).unwrap_or(false) {
        "transitional"
    } else if build.is_some() {
        "modern"
    } else {
        "inferred"
    };
    (
        LlamaLayout {
            adapter: format!("llama-server/{tier}{}", build_label(build)),
            model_flag,
            ctx_flag,
            parallel_flag,
            ngl_flag,
            ngl_auto,
            flash,
            kv_cache,
            metrics,
            jinja,
            api_key: caps.api_key,
            top_k,
            alias,
            mmproj_flag,
            lora_flag: caps.lora_flag,
            lora_scaled: caps.lora_scaled,
            moe_cache_cpu_share,
            spec_type,
            draft_model_flag,
            draft_device_flag,
            draft_ngl_flag,
            draft_n_max_flag,
            draft_n_min_flag,
            draft_p_min_flag,
            spec_draft_simple,
            spec_draft_mtp,
            spec_types,
        },
        warnings,
    )
}

fn build_label(build: Option<u64>) -> String {
    build.map(|value| format!(" (b{value})")).unwrap_or_default()
}

/// Draft models and MTP heads are loaded as a second GGUF, so they get the
/// same existence and extension checks as the main model.
fn validate_spec_model(raw: &str, label: &str) -> AppResult<PathBuf> {
    let path = settings::expand_home(raw);
    if !path.is_file() {
        return Err(AppError::message(format!(
            "The llama.cpp {label} does not exist: {}. Choose it in Settings → llama.cpp.",
            path.display()
        )));
    }
    if !path
        .extension()
        .map(|extension| extension.eq_ignore_ascii_case("gguf"))
        .unwrap_or(false)
    {
        return Err(AppError::message(format!(
            "The llama.cpp {label} must be a .gguf file that matches the selected model."
        )));
    }
    Ok(path)
}

/// One `path:scale` entry for the comma-separated `--lora-scaled` list.
/// llama.cpp splits that list on commas and each entry on every colon, so a
/// path that contains either character cannot be expressed. Refuse it here
/// with a clear message instead of letting the server fail at argument parsing.
fn lora_scaled_entry(path: &Path, scale: f32) -> AppResult<String> {
    let path = path.to_string_lossy();
    if path.contains(',') || path.contains(':') {
        return Err(AppError::message(format!(
            "This llama-server build reads `--lora-scaled` as `path:scale` pairs separated by commas, so an adapter path cannot contain `,` or `:`. Move the adapter to a folder whose path has neither character: {path}"
        )));
    }
    Ok(format!("{path}:{scale:.2}"))
}

/// Environment variables llama.cpp reads for flags the launcher owns.
const MANAGED_ENGINE_ENV: [&str; 6] = [
    "LLAMA_API_KEY",
    "LLAMA_ARG_API_KEY",
    "LLAMA_API_KEY_FILE",
    "LLAMA_ARG_API_KEY_FILE",
    "LLAMA_ARG_HOST",
    "LLAMA_ARG_PORT",
];

fn managed_engine_env(name: &str) -> bool {
    MANAGED_ENGINE_ENV
        .iter()
        .any(|managed| name.eq_ignore_ascii_case(managed))
}

/// Return the key actually passed to llama-server through `LLAMA_API_KEY`. A
/// build without environment key support, or a saved key with a comma that
/// llama.cpp would read as several keys, gets none so the launch record stays
/// accurate.
fn effective_api_key<'a>(settings: &'a AppSettings, layout: &LlamaLayout) -> &'a str {
    if layout.api_key {
        settings.usable_engine_api_key()
    } else {
        ""
    }
}

fn build_args(
    settings: &AppSettings,
    layout: &LlamaLayout,
) -> AppResult<(Vec<String>, Vec<String>)> {
    let raw_model = settings.llama_model_path.trim();
    if raw_model.is_empty() {
        return Err(AppError::message(
            "No llama.cpp model is selected. Choose a .gguf file in Engine Settings or Settings → llama.cpp.",
        ));
    }
    let model = settings::expand_home(raw_model);
    if !model.is_file() {
        return Err(AppError::message(format!(
            "The llama.cpp model does not exist: {}",
            model.display()
        )));
    }
    if !model
        .extension()
        .map(|extension| extension.eq_ignore_ascii_case("gguf"))
        .unwrap_or(false)
    {
        return Err(AppError::message(
            "llama-server needs a .gguf model. Convert or download a GGUF file first.",
        ));
    }
    // A LoRA adapter is weights for a base model, not a model. Refuse it even
    // when it reaches the launch path from outside the Library UI.
    if let Ok(info) = crate::companions::inspect_gguf_metadata(&model.to_string_lossy()) {
        if info.role == crate::companions::ModelRole::LoraAdapter {
            return Err(AppError::message(format!(
                "{} is a LoRA adapter, not a base model. Attach it to a compatible model in Models → Library → Pair.",
                info.file_name
            )));
        }
    }

    let raw_mmproj = settings.llama_mmproj_path.trim();
    let mmproj = if raw_mmproj.is_empty() {
        None
    } else {
        let path = settings::expand_home(raw_mmproj);
        if !path.is_file() {
            return Err(AppError::message(format!(
                "The llama.cpp vision projector does not exist: {}. Choose the matching mmproj .gguf in Settings → llama.cpp.",
                path.display()
            )));
        }
        if !path
            .extension()
            .map(|extension| extension.eq_ignore_ascii_case("gguf"))
            .unwrap_or(false)
        {
            return Err(AppError::message(
                "The llama.cpp vision projector must be a .gguf file. Choose the mmproj file that matches the selected vision model.",
            ));
        }
        if let Some(problem) = crate::companions::vision_pair_problem(
            &model.to_string_lossy(),
            &path.to_string_lossy(),
        ) {
            return Err(AppError::message(format!(
                "The llama.cpp vision projector cannot be loaded with this model: {problem}. Pair a matching mmproj in Library, or clear the projector path."
            )));
        }
        Some(path)
    };

    let mut warnings = Vec::new();
    let hosts = settings.engine_hosts(layout.api_key);
    if let Some(warning) = hosts.warning.clone() {
        warnings.push(warning);
    }
    let model_text = model.to_string_lossy().to_string();
    let mut args = vec![
        layout.model_flag.to_string(),
        model_text.clone(),
        "--host".into(),
        hosts.bind,
        "--port".into(),
        settings.llama_port.to_string(),
    ];
    if let Some(path) = mmproj.as_ref() {
        if let Some(flag) = layout.mmproj_flag {
            args.push(flag.into());
            args.push(path.to_string_lossy().to_string());
        }
    }

    let mut extra_args = if settings.llama_extra_args.trim().is_empty() {
        Vec::new()
    } else {
        shell_words::split(&settings.llama_extra_args).map_err(|err| {
            AppError::message(format!(
                "Invalid llama.cpp extra arguments: {err}. Use shell-style quoting."
            ))
        })?
    };
    if crate::settings::strip_managed_engine_args(&mut extra_args) {
        warnings.push(
            "Extra llama arguments set --host, --port, --api-key or --api-key-file. The launcher owns those values, so they were ignored; change the Server address, port or Local API key in Settings instead."
                .into(),
        );
    }
    let extra_has = |flag: &str| {
        extra_args
            .iter()
            .any(|argument| argument == flag || argument.starts_with(&format!("{flag}=")))
    };

    // GGUF LoRA adapters. Current llama.cpp builds take one `--lora-scaled`
    // flag with comma-separated `path:scale` pairs; older builds take
    // `--lora-scaled <path> <scale>` per adapter; the oldest only know
    // `--lora <path>`, which always means scale 1.0. The probed help text
    // decides which spelling is sent. An adapter is never loaded without a
    // scale the build cannot honour, and a build with neither flag gets a
    // warning instead of a failed launch.
    let lora_attachments = settings::normalize_llama_loras(&settings.llama_loras);
    let extra_sets_lora = extra_has("--lora") || extra_has("--lora-scaled");
    if !lora_attachments.is_empty() {
        let mut resolved: Vec<(PathBuf, f32)> = Vec::new();
        for attachment in &lora_attachments {
            let path = settings::expand_home(&attachment.path);
            if !path.is_file() {
                return Err(AppError::message(format!(
                    "The attached LoRA adapter does not exist: {}. Attach it in Models → Library → Pair, or remove it from the bundle.",
                    path.display()
                )));
            }
            if !path
                .extension()
                .map(|extension| extension.eq_ignore_ascii_case("gguf"))
                .unwrap_or(false)
            {
                return Err(AppError::message(format!(
                    "The attached LoRA adapter must be a .gguf file: {}",
                    path.display()
                )));
            }
            if let Some(problem) = crate::companions::lora_pair_problem(
                &model.to_string_lossy(),
                &path.to_string_lossy(),
            ) {
                return Err(AppError::message(format!(
                    "The LoRA adapter {} cannot be loaded with this model: {problem}. Attach an adapter for the same architecture in Library, or remove it.",
                    path.display()
                )));
            }
            let scale = if attachment.scale.is_finite() {
                attachment.scale.clamp(0.0, 2.0)
            } else {
                1.0
            };
            resolved.push((path, scale));
        }
        if !extra_sets_lora {
            match layout.lora_scaled {
                LoraScaledSyntax::Joined => {
                    let entries = resolved
                        .iter()
                        .map(|(path, scale)| lora_scaled_entry(path, *scale))
                        .collect::<AppResult<Vec<_>>>()?;
                    args.push("--lora-scaled".into());
                    args.push(entries.join(","));
                }
                LoraScaledSyntax::Separate => {
                    for (path, scale) in &resolved {
                        args.push("--lora-scaled".into());
                        args.push(path.to_string_lossy().to_string());
                        args.push(format!("{scale:.2}"));
                    }
                }
                LoraScaledSyntax::None => {
                    if layout.lora_flag.is_some() {
                        for (path, scale) in &resolved {
                            args.push("--lora".into());
                            args.push(path.to_string_lossy().to_string());
                            if (*scale - 1.0).abs() > f32::EPSILON {
                                warnings.push(format!(
                                    "This llama-server build does not advertise `--lora-scaled`, so the requested scale {scale:.2} cannot be applied. {} was attached with the build's fixed scale of 1.0. Update llama.cpp in Settings → llama.cpp to use per-adapter scales.",
                                    path.file_name()
                                        .map(|name| name.to_string_lossy().to_string())
                                        .unwrap_or_else(|| "The LoRA adapter".into())
                                ));
                            }
                        }
                    } else {
                        warnings.push(format!(
                            "This llama-server build advertises neither `--lora` nor `--lora-scaled`, so {} attached LoRA adapter(s) will not be loaded. Update llama.cpp in Settings → llama.cpp.",
                            resolved.len()
                        ));
                    }
                }
            }
        }
    }

    if let Some(flag) = layout.ctx_flag {
        let ctx = settings.llama_ctx_size.clamp(512, 1_048_576);
        args.push(flag.into());
        args.push(ctx.to_string());
    }
    // Concurrent chat slots. `--ctx-size` stays the total window; llama.cpp
    // divides it across these slots, which the launch record reports as the
    // effective per-slot context_window. Extra arguments win when they already
    // choose the slot count.
    let parallel_slots = settings
        .parallel_slots
        .clamp(1, settings::MAX_PARALLEL_SLOTS);
    if parallel_slots > 1 {
        if let Some(flag) = layout.parallel_flag {
            if !extra_has("--parallel") && !extra_has("-np") {
                args.push(flag.into());
                args.push(parallel_slots.to_string());
            }
        }
    }
    // An explicit `--n-gpu-layers` opts out of llama.cpp's own `--fit` pass, so
    // Auto must be sent as the literal `auto` on builds that accept it. Extra
    // llama arguments that already choose the count are never duplicated.
    let extra_sets_ngl = extra_has("-ngl")
        || extra_has("--gpu-layers")
        || extra_has("--n-gpu-layers");
    if let Some(flag) = layout.ngl_flag {
        if !extra_sets_ngl {
            let layers = settings.llama_gpu_layers;
            let value = if layers < 0 {
                if layout.ngl_auto {
                    "auto".to_string()
                } else {
                    // Older builds cannot fit by themselves; 999 is the
                    // "every layer" sentinel the offload slider uses.
                    "999".to_string()
                }
            } else {
                layers.clamp(0, 999).to_string()
            };
            args.push(flag.into());
            args.push(value);
        }
    }

    let flash = settings::normalize_flash_attn(&settings.llama_flash_attn);
    let cache_k = settings::normalize_kv_cache(&settings.llama_kv_cache_k);
    let cache_v = settings::normalize_kv_cache(&settings.llama_kv_cache_v);
    let quantized_v = cache_v != "f16";

    if quantized_v && flash == "off" {
        return Err(AppError::message(
            "A quantized V cache needs Flash Attention. Set Flash Attention to `on` or `auto`, or leave the V cache at f16.",
        ));
    }
    if quantized_v && layout.flash == FlashSyntax::None {
        return Err(AppError::message(
            "This llama-server build cannot enable Flash Attention, so a quantized V cache cannot be used. Set the V cache type to f16.",
        ));
    }

    match layout.flash {
        FlashSyntax::Choice => {
            args.push("--flash-attn".into());
            args.push(flash.clone());
        }
        FlashSyntax::Bare => {
            if flash == "on" || quantized_v {
                args.push("--flash-attn".into());
            }
        }
        FlashSyntax::None => {
            if flash != "auto" {
                warnings.push(
                    "Flash Attention was requested but is not supported by this build; it was ignored."
                        .into(),
                );
            }
        }
    }

    if layout.kv_cache {
        if cache_k != "f16" {
            args.push("--cache-type-k".into());
            args.push(cache_k);
        }
        if cache_v != "f16" {
            args.push("--cache-type-v".into());
            args.push(cache_v);
        }
    }

    // Speculative decoding. Janas exposes `--mtp` / `--no-mtp` plus `--draft`
    // and `--drafts-on`; llama.cpp splits the same ideas across `--spec-type`,
    // its single draft-model slot and the draft placement flags.
    // A dflash/eagle drafter is a different architecture from the model it
    // drafts for, so it runs through its own `--spec-type` mode.
    let cross_arch_draft = if settings.llama_draft_path.trim().is_empty() {
        None
    } else {
        crate::companions::inspect_gguf_metadata(settings.llama_draft_path.trim())
            .ok()
            .and_then(|info| crate::companions::draft_spec_type(&info))
    };
    let mtp_path = settings.llama_mtp_path.trim();
    let draft_path = settings.llama_draft_path.trim();
    if !mtp_path.is_empty() && !draft_path.is_empty() {
        return Err(AppError::message(
            "Choose either an MTP head file or a draft model, not both: llama.cpp has one speculative draft slot.",
        ));
    }

    let spec_mode = settings::normalize_llama_mtp_mode(&settings.llama_mtp_mode);
    let mut draft_model: Option<PathBuf> = None;
    let mut spec_kind: Option<&str> = None;
    match spec_mode.as_str() {
        "off" => {
            if !mtp_path.is_empty() || !draft_path.is_empty() {
                warnings.push(
                    "MTP / speculation is Off, so the selected MTP head file or draft model is not used. Choose Auto or MTP to enable it."
                        .into(),
                );
            }
            spec_kind = Some("none");
        }
        "mtp" => {
            if !mtp_path.is_empty() {
                draft_model = Some(validate_spec_model(mtp_path, "MTP head file")?);
                // Only name the type the build knows. Older builds imply MTP
                // from the draft file, so `spec_kind` stays empty there.
                spec_kind = layout.spec_draft_mtp.then_some("draft-mtp");
            } else if !draft_path.is_empty() {
                // A file in the draft slot is a draft model, not an MTP head,
                // even when the speculation switch says MTP. Routing it as
                // `draft-mtp` makes llama.cpp exit at load with "context type
                // MTP requested but model doesn't contain MTP layers", and a
                // dflash drafter needs its own mode besides. Treat it exactly
                // like Auto instead.
                let path = validate_spec_model(draft_path, "speculative draft model")?;
                if let Some(problem) = crate::companions::draft_pair_problem(
                    &model.to_string_lossy(),
                    &path.to_string_lossy(),
                ) {
                    return Err(AppError::message(format!(
                        "The speculative draft model cannot be loaded with this main model: {problem}. Pick a draft with the same architecture and vocabulary size in Library."
                    )));
                }
                if let Some(kind) = cross_arch_draft {
                    if !layout.spec_types.iter().any(|value| value == kind) {
                        return Err(AppError::message(format!(
                            "This llama-server build cannot run this draft model: its `--spec-type` does not list `{kind}`. Update llama.cpp in Settings → llama.cpp, or pair a same-family draft."
                        )));
                    }
                    spec_kind = Some(kind);
                } else {
                    spec_kind = layout.spec_draft_simple.then_some("draft-simple");
                }
                draft_model = Some(path);
            } else {
                // No head was chosen. A detached MTP head ships beside the
                // weights as `mtp-*.gguf`; pair it automatically. Otherwise
                // only a model that declares real NextN layers can run
                // `draft-mtp`. Anything else would make llama.cpp exit at
                // load with "model doesn't contain MTP layers", so launch
                // without speculation and say why.
                let model_text = model.to_string_lossy().to_string();
                if let Some(head) = crate::companions::sibling_mtp_head(&model_text) {
                    draft_model = Some(validate_spec_model(&head, "MTP head file")?);
                    spec_kind = layout.spec_draft_mtp.then_some("draft-mtp");
                } else if crate::companions::has_native_mtp(&model_text) {
                    spec_kind = layout.spec_draft_mtp.then_some("draft-mtp");
                } else {
                    warnings.push(
                        "Speculation is set to MTP, but this model has no built-in MTP layers and no mtp-*.gguf sits beside it, so llama.cpp would exit at load. It was launched without speculation; download the model's MTP head GGUF beside the weights (or choose it under MTP head file), or set Speculation to Auto."
                            .into(),
                    );
                }
            }
        }
        _ => {
            if !draft_path.is_empty() {
                let path = validate_spec_model(draft_path, "speculative draft model")?;
                if let Some(problem) = crate::companions::draft_pair_problem(
                    &model.to_string_lossy(),
                    &path.to_string_lossy(),
                ) {
                    return Err(AppError::message(format!(
                        "The speculative draft model cannot be loaded with this main model: {problem}. Pick a draft with the same architecture and vocabulary size in Library."
                    )));
                }
                if let Some(kind) = cross_arch_draft {
                    if !layout.spec_types.iter().any(|value| value == kind) {
                        return Err(AppError::message(format!(
                            "This llama-server build cannot run this draft model: its `--spec-type` does not list `{kind}`. Update llama.cpp in Settings → llama.cpp, or pair a same-family draft."
                        )));
                    }
                }
                draft_model = Some(path);
                // llama.cpp defaults `--spec-type` to `none`; a draft model on
                // its own is loaded and then ignored. Name the mode the pair
                // needs so it actually speculates.
                spec_kind = match cross_arch_draft {
                    Some(kind) => Some(kind),
                    None => layout.spec_draft_simple.then_some("draft-simple"),
                };
            } else if !mtp_path.is_empty() {
                draft_model = Some(validate_spec_model(mtp_path, "MTP head file")?);
                spec_kind = if layout.spec_draft_mtp {
                    Some("draft-mtp")
                } else {
                    layout.spec_draft_simple.then_some("draft-simple")
                };
            }
        }
    }

    if layout.spec_type {
        if let Some(kind) = spec_kind {
            if !extra_has("--spec-type") {
                args.push("--spec-type".into());
                args.push(kind.into());
            }
        }
    }

    let has_draft_model = draft_model.is_some();
    if let Some(path) = draft_model {
        if let Some(flag) = layout.draft_model_flag {
            let overridden = extra_has("--spec-draft-model")
                || extra_has("-md")
                || extra_has("--model-draft");
            if !overridden {
                args.push(flag.into());
                args.push(path.to_string_lossy().to_string());
            }
        }
    }

    if has_draft_model {
        if let Some(flag) = layout.draft_n_max_flag {
            if !extra_has("--spec-draft-n-max") && !extra_has("--draft-max") {
                args.push(flag.into());
                args.push(settings.llama_draft_max.clamp(1, 64).to_string());
            }
        }
        if let Some(flag) = layout.draft_n_min_flag {
            if !extra_has("--spec-draft-n-min") && !extra_has("--draft-min") && settings.llama_draft_min > 0
            {
                args.push(flag.into());
                args.push(
                    settings
                        .llama_draft_min
                        .min(settings.llama_draft_max)
                        .to_string(),
                );
            }
        }
        if let Some(flag) = layout.draft_p_min_flag {
            let p_min = settings.llama_draft_p_min.clamp(0.0, 1.0);
            if !extra_has("--spec-draft-p-min")
                && !extra_has("--draft-p-min")
                && p_min > 0.0
                && p_min < 1.0
            {
                args.push(flag.into());
                args.push(format!("{p_min:.2}"));
            }
        }
        match settings::normalize_draft_placement(&settings.llama_drafts_on).as_str() {
            "cpu" => {
                if let Some(flag) = layout.draft_device_flag {
                    if !extra_has("--spec-draft-device") && !extra_has("--device-draft") {
                        args.push(flag.into());
                        args.push("none".into());
                    }
                }
            }
            "gpu" => {
                if let Some(flag) = layout.draft_ngl_flag {
                    if !extra_has("--spec-draft-ngl")
                        && !extra_has("--gpu-layers-draft")
                        && !extra_has("--n-gpu-layers-draft")
                    {
                        args.push(flag.into());
                        args.push("all".into());
                    }
                }
            }
            _ => {}
        }
    }

    if settings.llama_direct_cpu_moe && layout.moe_cache_cpu_share {
        let host_experts = [
            "--cpu-moe",
            "-cmoe",
            "--n-cpu-moe",
            "-ncmoe",
            "--override-tensor",
            "-ot",
        ]
        .iter()
        .any(|flag| extra_has(flag));
        if !host_experts {
            args.push("--cpu-moe".into());
        }
        if !extra_has("--moe-cache-mib") {
            args.push("--moe-cache-mib".into());
            args.push("2048".into());
        }
        if !extra_has("--moe-cache-cpu-share") {
            args.push("--moe-cache-cpu-share".into());
            args.push("1.0".into());
        }
        let threads = settings.llama_cpu_threads.min(256);
        if threads > 0 && !extra_has("--threads") && !extra_has("-t") {
            args.push("--threads".into());
            args.push(threads.to_string());
        }
    }

    if layout.top_k {
        args.push("--top-k".into());
        args.push(settings.top_k.clamp(1, 100).to_string());
    }

    if layout.jinja {
        args.push("--jinja".into());
    }
    if layout.metrics {
        args.push("--metrics".into());
    }
    if layout.alias {
        if let Some(stem) = Path::new(&model_text).file_stem() {
            args.push("--alias".into());
            args.push(stem.to_string_lossy().to_string());
        }
    }

    args.extend(extra_args);

    Ok((args, warnings))
}

pub(super) fn spawn_health_probe<R: Runtime>(
    app: AppHandle<R>,
    pid: u32,
    host: String,
    port: u16,
    api_key: String,
) {
    tauri::async_runtime::spawn(async move {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(2))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        let url = format!("http://{host}:{port}/health");
        let deadline = Instant::now() + Duration::from_secs(180);

        while Instant::now() < deadline {
            if !pid_alive(pid) {
                return;
            }
            let mut request = client.get(&url).timeout(Duration::from_secs(2));
            if !api_key.is_empty() {
                request = request.bearer_auth(&api_key);
            }
            if let Ok(response) = request.send().await {
                if response.status().is_success() {
                    if let Some(supervisor) = supervisor_handle(&app) {
                        // The supervisor publishes the launch before this probe
                        // starts, but a switch can still be in flight. Retry
                        // until the active engine is the one we probed; ending
                        // here would leave the app on "Loading model" while a
                        // healthy server answers requests.
                        if supervisor.mark_llama_ready(&app, pid).await {
                            return;
                        }
                    }
                }
            }
            tokio::time::sleep(Duration::from_millis(700)).await;
        }

        if pid_alive(pid) {
            if let Some(supervisor) = supervisor_handle(&app) {
                supervisor
                    .mark_llama_failed(
                        &app,
                        pid,
                        "llama-server did not answer /health within 180 seconds. Check the engine log for a model or GPU error.",
                    )
                    .await;
            }
            signal_group(pid, libc::SIGTERM);
            tokio::time::sleep(Duration::from_millis(500)).await;
            signal_group(pid, libc::SIGKILL);
        }
    });
}

fn supervisor_handle<R: Runtime>(
    app: &AppHandle<R>,
) -> Option<std::sync::Arc<EngineSupervisor<R>>> {
    app.try_state::<std::sync::Arc<EngineSupervisor<R>>>()
        .map(|state| state.inner().clone())
}

async fn fetch_metrics(
    client: &reqwest::Client,
    url: &str,
    api_key: &str,
) -> (u64, u64, f64) {
    let mut request = client.get(url).timeout(Duration::from_secs(2));
    if !api_key.is_empty() {
        request = request.bearer_auth(api_key);
    }
    let Ok(response) = request.send().await else {
        return (0, 0, 0.0);
    };
    if !response.status().is_success() {
        return (0, 0, 0.0);
    }
    let Ok(text) = response.text().await else {
        return (0, 0, 0.0);
    };
    parse_metrics(&text)
}

fn parse_metrics(text: &str) -> (u64, u64, f64) {
    let mut completion = 0u64;
    let mut prompt = 0u64;
    let mut kv_usage = 0.0f64;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(name) = parts.next() else {
            continue;
        };
        let Some(value) = parts.next().and_then(|value| value.parse::<f64>().ok()) else {
            continue;
        };
        if name.contains("tokens_predicted_total") && !name.contains("seconds") {
            completion = value.max(0.0) as u64;
        } else if name.contains("prompt_tokens_total") && !name.contains("seconds") {
            prompt = value.max(0.0) as u64;
        } else if name.contains("kv_cache_usage_ratio") {
            kv_usage = value.clamp(0.0, 1.0);
        }
    }
    (completion, prompt, kv_usage)
}

fn round2(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

fn round4(value: f64) -> f64 {
    (value * 10_000.0).round() / 10_000.0
}

/// What happened to a runtime adapter change. The webview gets the exact
/// variant name, so a live update never has to be inferred from a string.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LoraApplyResult {
    /// The server accepted the new scales and the session kept its context.
    AppliedLive,
    /// The change needs a supervised restart: a new or removed adapter.
    RestartRequired,
}

/// Build the `POST /lora-adapters` body from the adapters the server reported.
///
/// IDs always come from `loaded`, never from list order. `Err(RestartRequired)`
/// means the requested set differs from the loaded set in either direction, so
/// the server cannot apply it without a new launch with the new `--lora` flags.
/// A loaded adapter missing from the request is never muted silently: removing
/// a CLI flag is a restart, not a scale update.
pub fn plan_live_lora_update(
    loaded: &[crate::capabilities::LiveLoraAdapter],
    requested: &[crate::companions::LoraAttachment],
) -> Result<Vec<serde_json::Value>, LoraApplyResult> {
    if requested.is_empty() || loaded.is_empty() {
        return Err(LoraApplyResult::RestartRequired);
    }
    let loaded_ids = crate::capabilities::live_lora_id_map(loaded);
    let mut wanted = std::collections::BTreeMap::new();
    for attachment in requested {
        let key = crate::capabilities::lora_path_key(&attachment.path);
        if !loaded_ids.contains_key(&key) {
            return Err(LoraApplyResult::RestartRequired);
        }
        let scale = if attachment.scale.is_finite() {
            attachment.scale.clamp(0.0, 2.0)
        } else {
            1.0
        };
        wanted.insert(key, scale);
    }
    if wanted.len() != loaded.len() {
        return Err(LoraApplyResult::RestartRequired);
    }
    Ok(loaded
        .iter()
        .map(|adapter| {
            let scale = wanted
                .get(&crate::capabilities::lora_path_key(&adapter.path))
                .copied()
                .unwrap_or(0.0);
            serde_json::json!({ "id": adapter.id, "scale": scale })
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_gguf(path: &Path, sliding_window: Option<u32>) {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend((if sliding_window.is_some() { 1u64 } else { 0u64 }).to_le_bytes());
        if let Some(window) = sliding_window {
            let key = b"spark2_5.attention.sliding_window";
            bytes.extend((key.len() as u64).to_le_bytes());
            bytes.extend(key);
            bytes.extend(4u32.to_le_bytes()); // uint32
            bytes.extend(window.to_le_bytes());
        }
        std::fs::write(path, bytes).expect("write gguf");
    }

    fn write_hybrid_gguf(path: &Path) {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        let key = b"qwen35.attention.recurrent_layers";
        bytes.extend((key.len() as u64).to_le_bytes());
        bytes.extend(key);
        bytes.extend(9u32.to_le_bytes()); // array
        bytes.extend(7u32.to_le_bytes()); // bool
        bytes.extend(4u64.to_le_bytes());
        bytes.extend([1u8, 1, 1, 0]);
        std::fs::write(path, bytes).expect("write hybrid gguf");
    }

    /// The metadata shape of an LFM2 MoE model: attention blocks mixed with
    /// short convolutions, and no sliding window.
    fn write_shortconv_gguf(path: &Path) {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(2u64.to_le_bytes());
        for (key, value) in [
            ("lfm2moe.block_count", 40u32),
            ("lfm2moe.shortconv.l_cache", 3u32),
        ] {
            bytes.extend((key.len() as u64).to_le_bytes());
            bytes.extend(key.as_bytes());
            bytes.extend(4u32.to_le_bytes()); // uint32
            bytes.extend(value.to_le_bytes());
        }
        std::fs::write(path, bytes).expect("write shortconv gguf");
    }

    fn vulkan_probe(build: u64) -> ProbeOutput {
        ProbeOutput {
            version_line: Some(format!("version: 1.0.0-dev (build {build}, commit a956a852c)")),
            build: Some(build),
            help_text: "-kvo, --kv-offload, -nkvo, --no-kv-offload\n-dev, --device DEVICE\n-mmdev, --mmproj-device DEVICE\n--mmproj-offload, --no-mmproj-offload\n-mm, --mmproj FILE\n--list-devices\n--model".into(),
            devices: "Available devices:\n  Vulkan0: AMD Radeon 660M (RADV REMBRANDT) (16173 MiB)".into(),
        }
    }

    #[test]
    fn vulkan_swa_models_keep_the_kv_cache_on_the_host() {
        let path = std::env::temp_dir().join(format!(
            "janas-llama-swa-{}.gguf",
            std::process::id()
        ));
        write_gguf(&path, Some(512));
        let mut settings = AppSettings::default();
        settings.llama_model_path = path.to_string_lossy().to_string();
        settings.llama_gpu_layers = 36;

        let mut args = vec!["--model".to_string(), "model.gguf".to_string()];
        let warning = guard_vulkan_swa_kv_cache(&mut args, &settings, &vulkan_probe(12_387));

        assert_eq!(
            args[args.len() - 2..].to_vec(),
            vec!["--device".to_string(), "none".to_string()]
        );
        let warning = warning.expect("warning");
        assert!(warning.contains("#29082"));
        assert!(warning.contains("--device none"));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn vulkan_hybrid_models_keep_the_kv_cache_on_the_host() {
        let path = std::env::temp_dir().join(format!(
            "janas-llama-hybrid-{}.gguf",
            std::process::id()
        ));
        write_hybrid_gguf(&path);
        let mut settings = AppSettings::default();
        settings.llama_model_path = path.to_string_lossy().to_string();
        settings.llama_gpu_layers = 36;

        let mut args = vec!["--model".to_string(), "model.gguf".to_string()];
        let warning = guard_vulkan_swa_kv_cache(&mut args, &settings, &vulkan_probe(12_387));

        assert_eq!(
            args[args.len() - 2..].to_vec(),
            vec!["--device".to_string(), "none".to_string()]
        );
        assert!(warning.expect("warning").contains("#29082"));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn vulkan_short_convolution_models_run_on_the_cpu_until_b13132() {
        let path = std::env::temp_dir().join(format!(
            "janas-llama-lfm2-{}.gguf",
            std::process::id()
        ));
        write_shortconv_gguf(&path);
        let mut settings = AppSettings::default();
        settings.llama_model_path = path.to_string_lossy().to_string();
        settings.llama_gpu_layers = -1;

        let mut args = vec![
            "--model".to_string(),
            "model.gguf".to_string(),
            "--n-gpu-layers".to_string(),
            "auto".to_string(),
        ];
        let warning = guard_vulkan_swa_kv_cache(&mut args, &settings, &vulkan_probe(13_107))
            .expect("warning");

        assert_eq!(
            args[args.len() - 2..].to_vec(),
            vec!["--device".to_string(), "none".to_string()]
        );
        assert!(warning.contains("--device none"));
        assert!(
            warning.contains("does not help") && warning.contains("`-nkvo`"),
            "the hint must warn that a host KV cache does not help: {warning}"
        );

        // b13132 schedules the same cache on Vulkan again, so it is untouched.
        let mut fixed_args = vec!["--model".to_string(), "model.gguf".to_string()];
        assert!(
            guard_vulkan_swa_kv_cache(&mut fixed_args, &settings, &vulkan_probe(13_132)).is_none()
        );
        assert_eq!(
            fixed_args,
            vec!["--model".to_string(), "model.gguf".to_string()]
        );
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn zero_gpu_layers_keep_the_launch_on_the_cpu() {
        let mut settings = AppSettings::default();
        settings.llama_gpu_layers = 0;
        let output = vulkan_probe(12_728);

        let mut args = vec![
            "--model".to_string(),
            "model.gguf".to_string(),
            "--n-gpu-layers".to_string(),
            "0".to_string(),
        ];
        let warning = guard_cpu_only_target(&mut args, &settings, &output).expect("warning");
        assert_eq!(
            args[args.len() - 2..].to_vec(),
            vec!["--device".to_string(), "none".to_string()]
        );
        assert!(warning.contains("auto-select"));

        // Either spelling of an explicit device in Extra llama arguments wins.
        for override_args in [
            "--device Vulkan0",
            "-dev Vulkan0",
            "--device=Vulkan0",
            "-dev=Vulkan0",
        ] {
            settings.llama_extra_args = override_args.into();
            let mut explicit = vec!["--model".to_string()];
            assert!(
                guard_cpu_only_target(&mut explicit, &settings, &output).is_none(),
                "{override_args} should disable the guard"
            );
            assert_eq!(explicit, vec!["--model".to_string()]);
        }

        // A GPU target must not be forced back to the CPU.
        settings.llama_extra_args.clear();
        settings.llama_gpu_layers = 12;
        let mut gpu = vec!["--model".to_string()];
        assert!(guard_cpu_only_target(&mut gpu, &settings, &output).is_none());

        // A CPU-only host gets neither the flag nor the warning.
        settings.llama_gpu_layers = 0;
        let mut cpu_output = vulkan_probe(12_728);
        cpu_output.devices = "Available devices:\n  CPU: AMD Ryzen 7".into();
        let mut cpu_args = vec!["--model".to_string()];
        assert!(guard_cpu_only_target(&mut cpu_args, &settings, &cpu_output).is_none());
        assert_eq!(cpu_args, vec!["--model".to_string()]);

        // A build that cannot pin a device is left alone.
        let mut legacy_output = vulkan_probe(12_728);
        legacy_output.help_text = "--model\n--n-gpu-layers N".into();
        let mut legacy_args = vec!["--model".to_string()];
        assert!(guard_cpu_only_target(&mut legacy_args, &settings, &legacy_output).is_none());
        assert_eq!(legacy_args, vec!["--model".to_string()]);
    }

    #[test]
    fn integrated_gpu_guard_keeps_oversized_models_on_the_cpu() {
        let path = std::env::temp_dir().join(format!(
            "mikrotitan-igpu-guard-{}.gguf",
            uuid::Uuid::new_v4()
        ));
        let file = std::fs::File::create(&path).expect("create sparse model");
        file.set_len(64 * 1024 * 1024).expect("set sparse model size");
        drop(file);

        let mut settings = AppSettings::default();
        settings.llama_model_path = path.to_string_lossy().to_string();
        settings.llama_ctx_size = 512;
        settings.llama_gpu_layers = settings::AUTO_GPU_LAYERS;
        let layout = test_layout(true);
        let output = ProbeOutput {
            version_line: Some("version: 1.2.0-dev (build 13385)".into()),
            build: Some(13_385),
            help_text: modern_help().into(),
            devices: "Available devices:\n  Vulkan0: AMD Radeon 660M (RADV REMBRANDT) (16173 MiB)"
                .into(),
        };
        let mib = 1024 * 1024;
        let integrated = crate::fit::HardwareProfile {
            ram_total_bytes: 128 * mib,
            ram_available_bytes: 128 * mib,
            gpu_backend: crate::fit::GpuBackend::Vulkan,
            gpu_integrated: true,
            ..Default::default()
        };
        let initial = vec![
            "--model".to_string(),
            path.to_string_lossy().to_string(),
            "--n-gpu-layers".to_string(),
            "auto".to_string(),
        ];
        let mut args = initial.clone();
        let warning =
            guard_integrated_gpu_memory(&mut args, &settings, &layout, &output, &integrated)
                .expect("oversized model warning");
        assert!(warning.contains("Direct CPU MoE Compute"));
        let ngl = args
            .iter()
            .position(|argument| argument == "--n-gpu-layers")
            .expect("ngl flag");
        assert_eq!(args[ngl + 1], "0");
        assert_eq!(
            args[args.len() - 2..].to_vec(),
            vec!["--device".to_string(), "none".to_string()]
        );

        // A discrete GPU, an explicit device or a model that fits are left alone.
        let mut discrete = integrated.clone();
        discrete.gpu_integrated = false;
        let mut discrete_args = initial.clone();
        assert!(
            guard_integrated_gpu_memory(&mut discrete_args, &settings, &layout, &output, &discrete)
                .is_none()
        );
        let mut override_args = initial.clone();
        settings.llama_extra_args = "--device Vulkan0".into();
        assert!(
            guard_integrated_gpu_memory(
                &mut override_args,
                &settings,
                &layout,
                &output,
                &integrated
            )
            .is_none()
        );
        settings.llama_extra_args.clear();
        let mut roomy = integrated.clone();
        roomy.ram_total_bytes = 64 * 1024 * mib;
        roomy.ram_available_bytes = 64 * 1024 * mib;
        let mut roomy_args = initial;
        assert!(
            guard_integrated_gpu_memory(&mut roomy_args, &settings, &layout, &output, &roomy)
                .is_none()
        );
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn the_kv_cache_guard_leaves_safe_launches_alone() {
        let path = std::env::temp_dir().join(format!(
            "janas-llama-full-attn-{}.gguf",
            std::process::id()
        ));
        write_gguf(&path, None);
        let mut settings = AppSettings::default();
        settings.llama_model_path = path.to_string_lossy().to_string();
        settings.llama_gpu_layers = 36;

        // A full-attention model needs no workaround even on Vulkan.
        let mut args = vec!["--model".to_string()];
        assert!(guard_vulkan_swa_kv_cache(&mut args, &settings, &vulkan_probe(12_387)).is_none());
        assert_eq!(args, vec!["--model".to_string()]);

        // Neither does the last known-good build, nor the build that fixed
        // the scheduler abort.
        write_gguf(&path, Some(512));
        assert!(guard_vulkan_swa_kv_cache(&mut args, &settings, &vulkan_probe(12_236)).is_none());
        assert!(guard_vulkan_swa_kv_cache(&mut args, &settings, &vulkan_probe(13_132)).is_none());

        // An explicit llama.cpp flag wins over the adapter default.
        for override_args in ["-kvo", "-nkvo", "--device Vulkan0"] {
            settings.llama_extra_args = override_args.into();
            assert!(
                guard_vulkan_swa_kv_cache(&mut args, &settings, &vulkan_probe(12_387)).is_none(),
                "{override_args} should disable the guard"
            );
        }

        // CUDA-only hosts are untouched.
        settings.llama_extra_args.clear();
        let mut cpu_probe = vulkan_probe(12_387);
        cpu_probe.devices = "Available devices:\n  CUDA0: NVIDIA GeForce RTX 3090".into();
        assert!(guard_vulkan_swa_kv_cache(&mut args, &settings, &cpu_probe).is_none());
        let _ = std::fs::remove_file(path);
    }

    fn test_layout(ngl_auto: bool) -> LlamaLayout {
        LlamaLayout {
            adapter: "test".into(),
            model_flag: "--model",
            ctx_flag: Some("--ctx-size"),
            parallel_flag: Some("--parallel"),
            ngl_flag: Some("--n-gpu-layers"),
            ngl_auto,
            flash: FlashSyntax::Choice,
            kv_cache: true,
            metrics: true,
            jinja: true,
            api_key: true,
            top_k: true,
            alias: true,
            mmproj_flag: Some("--mmproj"),
            lora_flag: None,
            lora_scaled: LoraScaledSyntax::None,
            moe_cache_cpu_share: false,
            spec_type: false,
            draft_model_flag: None,
            draft_device_flag: None,
            draft_ngl_flag: None,
            draft_n_max_flag: None,
            draft_n_min_flag: None,
            draft_p_min_flag: None,
            spec_draft_simple: false,
            spec_draft_mtp: false,
            spec_types: Vec::new(),
        }
    }

    /// A layout whose probed build advertises the speculative flags.
    fn spec_layout() -> LlamaLayout {
        let mut layout = test_layout(true);
        layout.spec_type = true;
        layout.draft_model_flag = Some("--spec-draft-model");
        layout.draft_device_flag = Some("--spec-draft-device");
        layout.draft_ngl_flag = Some("--spec-draft-ngl");
        layout.draft_n_max_flag = Some("--spec-draft-n-max");
        layout.draft_n_min_flag = Some("--spec-draft-n-min");
        layout.draft_p_min_flag = Some("--spec-draft-p-min");
        layout.spec_draft_simple = true;
        layout.spec_draft_mtp = true;
        layout.spec_types = vec!["none".into(), "draft-simple".into(), "draft-mtp".into()];
        layout
    }

    /// The wrapped `-ngl` block from a real b12236 `llama-server --help`.
    fn b12236_help() -> &'static str {
        "usage: llama-server [options]\n\n  -m, --model FILE\n  -c, --ctx-size N\n  -ngl,  --gpu-layers, --n-gpu-layers N   max. number of layers to store in VRAM, either an exact number,\n                                        'auto', or 'all' (default: auto)\n                                        (env: LLAMA_ARG_N_GPU_LAYERS)\n-sm,   --split-mode {none,layer,row,tensor}\n                                        how to split the model across multiple GPUs\n  -fa, --flash-attn [on|off|auto]\n  -nkvo, --no-kv-offload\n  -dev, --device DEVICE\n  --list-devices\n  --metrics\n"
    }

    fn modern_help() -> &'static str {
        // Captured shape of a b12236 `llama-server --help`: the current
        // speculative flags, plus the removed legacy spellings that the build
        // still prints as "the argument has been removed" notices.
        "usage: llama-server [options]\n\n  -m, --model FILE\n  -c, --ctx-size N\n  -ngl, --n-gpu-layers N\n  -fa, --flash-attn [on|off|auto]\n  -ctk, --cache-type-k TYPE\n  -ctv, --cache-type-v TYPE\n  -kvo, --kv-offload\n  -nkvo, --no-kv-offload\n  -dev, --device DEVICE\n  --list-devices\n  --spec-draft-n-max N\n  --spec-draft-n-min N\n  --spec-draft-p-min P\n  --spec-draft-device DEVICE\n  --spec-draft-ngl N\n  --spec-draft-model FILE\n  --spec-type none,draft-simple,draft-eagle3,draft-mtp,ngram-simple\n  --draft, --draft-n, --draft-max N\n                                        the argument has been removed. use --spec-draft-n-max or --spec-ngram-mod-n-max\n  --draft-min, --draft-n-min N\n                                        the argument has been removed. use --spec-draft-n-min or --spec-ngram-mod-n-min\n  --cpu-moe\n  --moe-cache-mib N\n  --moe-cache-cpu-share F\n  --metrics\n  --jinja\n  --top-k N\n  --alias STR\n  -mm, --mmproj FILE\n"
    }

    #[test]
    fn help_snapshots_are_parsed_across_eras() {
        // Legacy b1xxx: short flags only, no KV or speculation options.
        let legacy = help_capabilities(
            "usage: llama-server [options]\n  -m, --model FNAME\n  -md, --model-draft FNAME\n  -c, --ctx N\n  -ngl, --n-gpu-layers N\n",
            Some(1_800),
        );
        assert_eq!(legacy.model_flag, Some("--model"));
        assert_eq!(legacy.ctx_flag, Some("-c"));
        // The long spelling is preferred when the line advertises both.
        assert_eq!(legacy.ngl_flag, Some("--n-gpu-layers"));
        assert_eq!(legacy.draft_model_flag, Some("--model-draft"));
        assert_eq!(legacy.flash, FlashSyntax::None);
        assert!(!legacy.kv_cache);

        // A transitional build that spells the context flag `--ctx` and uses
        // `--model-draft` for speculation.
        let old_modern = help_capabilities(
            "usage: llama-server [options]\n  -m, --model FILE\n  --ctx N\n  -ngl, --gpu-layers N\n  -md, --model-draft FILE\n  --metrics\n",
            Some(4_200),
        );
        assert_eq!(old_modern.ctx_flag, Some("--ctx"));
        assert_eq!(old_modern.ngl_flag, Some("--gpu-layers"));
        assert_eq!(old_modern.draft_model_flag, Some("--model-draft"));
        assert_eq!(old_modern.flash, FlashSyntax::None);
        assert!(old_modern.metrics);

        // Transitional b6xxx: bare `--flash-attn`, no KV cache flags.
        let transitional = help_capabilities(
            "usage: llama-server [options]\n  -m, --model FNAME\n  -c, --ctx-size N\n  -ngl, --n-gpu-layers N\n  -fa, --flash-attn\n  --model-draft FNAME\n  --metrics\n  --jinja\n  -mm, --mmproj FILE\n",
            Some(6_000),
        );
        assert_eq!(transitional.flash, FlashSyntax::Bare);
        assert_eq!(transitional.draft_model_flag, Some("--model-draft"));
        assert_eq!(transitional.mmproj_flag, Some("--mmproj"));
        assert!(!transitional.kv_cache);
        assert!(!transitional.spec_type);

        // Modern b12xxx: choice flash syntax, KV/device flags, spec + MoE.
        let modern = help_capabilities(modern_help(), Some(12_728));
        assert_eq!(modern.model_flag, Some("--model"));
        assert_eq!(modern.ctx_flag, Some("--ctx-size"));
        assert_eq!(modern.ngl_flag, Some("--n-gpu-layers"));
        assert_eq!(modern.flash, FlashSyntax::Choice);
        assert!(modern.kv_cache);
        assert!(modern.metrics);
        assert!(modern.jinja);
        assert!(modern.top_k);
        assert!(modern.alias);
        assert_eq!(modern.mmproj_flag, Some("--mmproj"));
        assert!(modern.moe_cache);
        assert!(modern.spec_type);
        assert_eq!(modern.draft_model_flag, Some("--spec-draft-model"));
        assert_eq!(modern.draft_device_flag, Some("--spec-draft-device"));
        assert_eq!(modern.draft_ngl_flag, Some("--spec-draft-ngl"));
        // The removed `--draft-max`/`--draft-min` notices must be ignored:
        // sending either aborts the launch before the model loads.
        assert_eq!(modern.draft_n_max_flag, Some("--spec-draft-n-max"));
        assert_eq!(modern.draft_n_min_flag, Some("--spec-draft-n-min"));
        assert_eq!(modern.draft_p_min_flag, Some("--spec-draft-p-min"));
        assert!(modern.spec_draft_simple);
        assert!(modern.spec_draft_mtp);
        assert_eq!(modern.device_flag, Some("--device"));
        assert!(modern.kv_offload_off);
        assert!(modern.list_devices);
        // This snapshot predates `-ngl auto`, so a numeric fit is required.
        assert!(!modern.ngl_auto);
        assert!(!legacy.ngl_auto);

        // Missing help text still yields a launchable modern layout.
        let blank = help_capabilities("", Some(12_728));
        assert_eq!(blank.model_flag, Some("--model"));
        assert_eq!(blank.flash, FlashSyntax::Choice);
        assert_eq!(blank.mmproj_flag, Some("--mmproj"));
        assert_eq!(blank.device_flag, None);

        let output = ProbeOutput {
            build: Some(12_728),
            help_text: modern_help().into(),
            ..ProbeOutput::default()
        };
        let (layout, warnings) = layout_for(&output, &AppSettings::default());
        assert_eq!(layout.ctx_flag, Some("--ctx-size"));
        assert_eq!(layout.flash, FlashSyntax::Choice);
        assert!(layout.spec_type);
        assert!(layout.moe_cache_cpu_share);
        assert!(
            !warnings.iter().any(|warning| warning.contains("No GPU-layer flag")),
            "the ladder needs the modern GPU flag to be detected"
        );
    }

    #[test]
    fn gpu_ladder_steps_down_from_host_kv_to_cpu() {
        let output = vulkan_probe(12_387);
        let mut settings = AppSettings::default();
        settings.llama_gpu_layers = 32;

        assert_eq!(
            fallback_steps(&settings, &output),
            vec![FallbackStep::HostKv, FallbackStep::Cpu]
        );

        settings.llama_launch_step = "host-kv".into();
        assert_eq!(fallback_steps(&settings, &output), vec![FallbackStep::Cpu]);

        settings.llama_launch_step = "cpu".into();
        assert!(fallback_steps(&settings, &output).is_empty());

        // A build without `-nkvo` skips straight to the CPU rung.
        settings.llama_launch_step = "auto".into();
        let mut no_host_kv = vulkan_probe(12_387);
        no_host_kv.help_text = "--model\n-dev, --device DEVICE\n-ngl, --n-gpu-layers N".into();
        assert_eq!(fallback_steps(&settings, &no_host_kv), vec![FallbackStep::Cpu]);

        // An explicit placement or KV flag means the user owns the decision.
        for flag in ["-kvo", "-nkvo", "--device Vulkan0", "-dev=Vulkan0"] {
            settings.llama_extra_args = flag.into();
            assert!(
                fallback_steps(&settings, &output).is_empty(),
                "{flag} should disable the ladder"
            );
        }

        // A CPU launch has nothing to fall back from.
        settings.llama_extra_args.clear();
        settings.llama_gpu_layers = 0;
        assert!(fallback_steps(&settings, &output).is_empty());
    }

    #[test]
    fn launch_step_rewrites_the_offload_flag_in_place() {
        let mut settings = AppSettings::default();
        settings.llama_gpu_layers = 32;
        let output = ProbeOutput {
            build: Some(12_728),
            help_text: modern_help().into(),
            ..ProbeOutput::default()
        };
        let (layout, _) = layout_for(&output, &settings);

        settings.llama_launch_step = "host-kv".into();
        let mut args = vec!["--n-gpu-layers".to_string(), "32".to_string()];
        apply_launch_step(&mut args, &settings, &layout);
        assert_eq!(args.last().map(String::as_str), Some("-nkvo"));

        settings.llama_launch_step = "cpu".into();
        let mut args = vec!["--n-gpu-layers".to_string(), "32".to_string()];
        apply_launch_step(&mut args, &settings, &layout);
        let joined = args.join(" ");
        assert!(joined.contains("--n-gpu-layers 0"), "{joined}");
        assert!(joined.contains("--device none"), "{joined}");
        assert!(!joined.contains("--n-gpu-layers 32"), "{joined}");

        // Running the same step twice must not duplicate the device flag.
        apply_launch_step(&mut args, &settings, &layout);
        assert_eq!(
            args.iter().filter(|argument| *argument == "--device").count(),
            1
        );
    }

    #[test]
    fn vulkan_guard_never_recommends_gpu_kv_offload_for_hybrid_models() {
        let path = std::env::temp_dir().join(format!(
            "janas-llama-hybrid-warning-{}.gguf",
            std::process::id()
        ));
        write_hybrid_gguf(&path);
        let mut settings = AppSettings::default();
        settings.llama_model_path = path.to_string_lossy().to_string();
        settings.llama_gpu_layers = 36;

        let mut args = vec!["--model".to_string()];
        let warning = guard_vulkan_swa_kv_cache(&mut args, &settings, &vulkan_probe(12_387))
            .expect("warning");
        assert!(warning.contains("Do not add `-kvo`"), "{warning}");
        assert!(!warning.contains("or `-kvo`"), "{warning}");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn b12236_help_advertises_auto_offload() {
        let caps = help_capabilities(b12236_help(), Some(12_236));
        assert_eq!(caps.ngl_flag, Some("--n-gpu-layers"));
        assert!(caps.ngl_auto, "the wrapped 'auto' continuation must be found");

        // `-ngl` followed by a flag whose own description mentions auto must
        // not borrow that word: the block ends at the next option line.
        let old = "usage: llama-server [options]\n  -ngl, --n-gpu-layers N   max. number of layers to store in VRAM\n  -fa, --flash-attn [on|off|auto]\n";
        assert!(!help_capabilities(old, Some(6_000)).ngl_auto);
    }

    #[test]
    fn auto_offload_is_sent_as_auto_on_builds_that_fit_themselves() {
        let path = std::env::temp_dir().join(format!(
            "janas-llama-auto-{}.gguf",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(&path, b"GGUF-test").expect("write test model");
        let mut settings = AppSettings::default();
        settings.llama_model_path = path.to_string_lossy().to_string();
        assert_eq!(settings.llama_gpu_layers, settings::AUTO_GPU_LAYERS);

        let (args, warnings) = build_args(&settings, &test_layout(true)).expect("args");
        let index = args
            .iter()
            .position(|argument| argument == "--n-gpu-layers")
            .expect("offload flag");
        assert_eq!(args[index + 1], "auto");
        assert!(warnings.is_empty());

        // An older build has no `auto`, so the adapter falls back to the
        // every-layer sentinel instead of dropping the offload flag.
        let (args, _) = build_args(&settings, &test_layout(false)).expect("args");
        let index = args
            .iter()
            .position(|argument| argument == "--n-gpu-layers")
            .expect("offload flag");
        assert_eq!(args[index + 1], "999");

        // An explicit CPU choice still wins.
        settings.llama_gpu_layers = 0;
        let (args, _) = build_args(&settings, &test_layout(true)).expect("args");
        let index = args
            .iter()
            .position(|argument| argument == "--n-gpu-layers")
            .expect("offload flag");
        assert_eq!(args[index + 1], "0");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn extra_arguments_own_the_gpu_layer_count() {
        let path = std::env::temp_dir().join(format!(
            "janas-llama-extra-ngl-{}.gguf",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(&path, b"GGUF-test").expect("write test model");
        let mut settings = AppSettings::default();
        settings.llama_model_path = path.to_string_lossy().to_string();
        settings.llama_extra_args = "--n-gpu-layers 17".into();

        let (args, _) = build_args(&settings, &test_layout(true)).expect("args");
        assert_eq!(
            args.iter()
                .filter(|argument| *argument == "--n-gpu-layers")
                .count(),
            1,
            "the adapter must not add a second offload flag: {}",
            args.join(" ")
        );
        assert_eq!(args.last().map(String::as_str), Some("17"));
        let index = args
            .iter()
            .position(|argument| argument == "--n-gpu-layers")
            .expect("offload flag");
        assert_eq!(args[index + 1], "17");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn extra_arguments_that_pin_zero_layers_still_get_the_cpu_guard() {
        assert!(extra_args_pin_cpu("-ngl 0"));
        assert!(extra_args_pin_cpu("--n-gpu-layers=0"));
        assert!(!extra_args_pin_cpu("-ngl 8"));
        assert!(!extra_args_pin_cpu(""));

        let output = vulkan_probe(12_728);
        let mut settings = AppSettings::default();
        settings.llama_extra_args = "-ngl 0".into();
        let mut args = Vec::new();
        let warning = guard_cpu_only_target(&mut args, &settings, &output)
            .expect("a CPU-only launch on a Vulkan host needs the device pin");
        assert!(warning.contains("--device none"));
        assert_eq!(args, vec!["--device".to_string(), "none".to_string()]);
    }

    #[test]
    fn auto_offload_plan_covers_every_host_and_override() {
        assert_eq!(
            offload_plan(24, "", true, true),
            OffloadPlan::Explicit
        );
        assert_eq!(offload_plan(0, "", true, true), OffloadPlan::Explicit);
        assert_eq!(
            offload_plan(-1, "", true, true),
            OffloadPlan::BuildAutoFit
        );
        assert_eq!(
            offload_plan(-1, "", false, true),
            OffloadPlan::Estimated
        );
        assert_eq!(offload_plan(-1, "", true, false), OffloadPlan::CpuOnly);
        for extra in ["-ngl 8", "--gpu-layers 8", "--n-gpu-layers=8"] {
            assert_eq!(
                offload_plan(-1, extra, true, true),
                OffloadPlan::ExtraArgs,
                "{extra}"
            );
        }
    }

    #[test]
    fn auto_keeps_the_build_fit_and_the_cpu_guards_agree() {
        let output = ProbeOutput {
            version_line: Some("version: 0.9.0-dev (build 12236)".into()),
            build: Some(12_236),
            help_text: b12236_help().into(),
            devices: "Available devices:\n  CUDA0: NVIDIA GeForce RTX 4050 Laptop GPU (6141 MiB, 5226 MiB free)"
                .into(),
        };
        let (layout, _) = layout_for(&output, &AppSettings::default());
        let path = std::env::temp_dir().join(format!(
            "janas-llama-auto-guard-{}.gguf",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(&path, b"GGUF-test").expect("write test model");
        let mut settings = AppSettings::default();
        settings.llama_model_path = path.to_string_lossy().to_string();
        assert!(resolve_offload(&mut settings, &layout, &output).is_none());
        assert_eq!(settings.llama_gpu_layers, settings::AUTO_GPU_LAYERS);

        // The launch sends the literal auto, so the build can fit itself.
        let (args, _) = build_args(&settings, &layout).expect("args");
        let index = args
            .iter()
            .position(|argument| argument == "--n-gpu-layers")
            .expect("offload flag");
        assert_eq!(args[index + 1], "auto");

        // Auto must not be mistaken for the explicit CPU-only pin.
        let mut args = Vec::new();
        assert!(guard_cpu_only_target(&mut args, &settings, &output).is_none());
        assert!(args.is_empty());
        assert_eq!(
            fallback_steps(&settings, &output),
            vec![FallbackStep::HostKv, FallbackStep::Cpu]
        );

        // A host without an accelerator resolves to a plain CPU launch.
        let mut cpu_output = output.clone();
        cpu_output.devices = "Available devices:\n  (none)".into();
        let mut cpu_settings = AppSettings::default();
        assert!(resolve_offload(&mut cpu_settings, &layout, &cpu_output).is_none());
        assert_eq!(cpu_settings.llama_gpu_layers, 0);
        assert!(fallback_steps(&cpu_settings, &cpu_output).is_empty());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn parses_build_from_version_line() {
        assert_eq!(
            crate::engines::parse_build("version: 6640 (b4f4d4e4c)"),
            Some(6640)
        );
        assert_eq!(
            crate::engines::parse_build("llama-server b8123\nbuilt with clang"),
            Some(8123)
        );
    }

    #[test]
    fn detects_flag_tokens_without_substring_false_positives() {
        let help = "-c, --ctx-size N  context size\n-ngl, --n-gpu-layers N\n-fa, --flash-attn [on|off|auto]\n-ctk, --cache-type-k TYPE\n--metrics\n--jinja\n--top-k N\n--alias STR";
        assert!(advertises(help, "--ctx-size"));
        assert!(advertises(help, "-c"));
        assert!(!advertises("-cache", "-c"));
    }

    #[test]
    fn modern_layout_uses_choice_flash_and_kv_flags() {
        let output = ProbeOutput {
            version_line: Some("version: 6640 (hash)".into()),
            build: Some(6640),
            help_text: "--model\n--ctx-size\n--n-gpu-layers\n--flash-attn [on|off|auto]\n--cache-type-k\n--cache-type-v\n--metrics\n--jinja\n--top-k\n--alias\n--moe-cache-mib N\n--moe-cache-cpu-share F\n-mm, --mmproj FILE".into(),
            devices: String::new(),
        };
        let (layout, _) = layout_for(&output, &AppSettings::default());
        assert_eq!(layout.flash, FlashSyntax::Choice);
        assert!(layout.kv_cache);
        assert!(layout.metrics);
        assert!(layout.moe_cache_cpu_share);
        assert_eq!(layout.mmproj_flag, Some("--mmproj"));
    }

    #[test]
    fn quantized_v_requires_flash_attention() {
        let path = std::env::temp_dir().join(format!(
            "janas-llama-args-{}.gguf",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(&path, b"GGUF-test").expect("write test model");
        let mut settings = AppSettings::default();
        settings.llama_model_path = path.to_string_lossy().to_string();
        settings.llama_kv_cache_v = "q8_0".into();
        settings.llama_flash_attn = "off".into();
        let layout = LlamaLayout {
            adapter: "test".into(),
            model_flag: "--model",
            ctx_flag: Some("--ctx-size"),
            parallel_flag: Some("--parallel"),
            ngl_flag: Some("--n-gpu-layers"),
            ngl_auto: false,
            flash: FlashSyntax::Choice,
            kv_cache: true,
            metrics: true,
            jinja: true,
            api_key: true,
            top_k: true,
            alias: true,
            mmproj_flag: Some("--mmproj"),
            lora_flag: None,
            lora_scaled: LoraScaledSyntax::None,
            moe_cache_cpu_share: false,
            spec_type: false,
            draft_model_flag: None,
            draft_device_flag: None,
            draft_ngl_flag: None,
            draft_n_max_flag: None,
            draft_n_min_flag: None,
            draft_p_min_flag: None,
            spec_draft_simple: false,
            spec_draft_mtp: false,
            spec_types: Vec::new(),
        };
        let result = build_args(&settings, &layout);
        assert!(result.is_err());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn args_include_gpu_context_and_kv_flags() {
        let path = std::env::temp_dir().join(format!(
            "janas-llama-args-{}.gguf",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(&path, b"GGUF-test").expect("write test model");
        let mut settings = AppSettings::default();
        settings.llama_model_path = path.to_string_lossy().to_string();
        settings.llama_gpu_layers = 24;
        settings.llama_ctx_size = 8192;
        settings.llama_flash_attn = "on".into();
        settings.llama_kv_cache_k = "q8_0".into();
        settings.llama_kv_cache_v = "q8_0".into();
        settings.top_k = 40;
        let layout = LlamaLayout {
            adapter: "test".into(),
            model_flag: "--model",
            ctx_flag: Some("--ctx-size"),
            parallel_flag: Some("--parallel"),
            ngl_flag: Some("--n-gpu-layers"),
            ngl_auto: false,
            flash: FlashSyntax::Choice,
            kv_cache: true,
            metrics: true,
            jinja: true,
            api_key: true,
            top_k: true,
            alias: true,
            mmproj_flag: Some("--mmproj"),
            lora_flag: None,
            lora_scaled: LoraScaledSyntax::None,
            moe_cache_cpu_share: false,
            spec_type: false,
            draft_model_flag: None,
            draft_device_flag: None,
            draft_ngl_flag: None,
            draft_n_max_flag: None,
            draft_n_min_flag: None,
            draft_p_min_flag: None,
            spec_draft_simple: false,
            spec_draft_mtp: false,
            spec_types: Vec::new(),
        };
        let (args, warnings) = build_args(&settings, &layout).expect("args");
        let joined = args.join(" ");
        assert!(joined.contains("--n-gpu-layers 24"));
        assert!(joined.contains("--ctx-size 8192"));
        assert!(joined.contains("--flash-attn on"));
        assert!(joined.contains("--cache-type-k q8_0"));
        assert!(joined.contains("--cache-type-v q8_0"));
        assert!(joined.contains("--top-k 40"));
        assert!(warnings.is_empty());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn args_include_vision_projector() {
        let dir = std::env::temp_dir().join(format!(
            "janas-llama-mmproj-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create test directory");
        let model = dir.join("vision-model.gguf");
        let projector = dir.join("mmproj-model-f16.gguf");
        std::fs::write(&model, b"GGUF-test").expect("write test model");
        std::fs::write(&projector, b"GGUF-mmproj").expect("write test projector");
        let mut settings = AppSettings::default();
        settings.llama_model_path = model.to_string_lossy().to_string();
        settings.llama_mmproj_path = projector.to_string_lossy().to_string();
        let layout = LlamaLayout {
            adapter: "test".into(),
            model_flag: "--model",
            ctx_flag: Some("--ctx-size"),
            parallel_flag: Some("--parallel"),
            ngl_flag: Some("--n-gpu-layers"),
            ngl_auto: false,
            flash: FlashSyntax::Choice,
            kv_cache: true,
            metrics: true,
            jinja: true,
            api_key: true,
            top_k: true,
            alias: true,
            mmproj_flag: Some("--mmproj"),
            lora_flag: None,
            lora_scaled: LoraScaledSyntax::None,
            moe_cache_cpu_share: false,
            spec_type: false,
            draft_model_flag: None,
            draft_device_flag: None,
            draft_ngl_flag: None,
            draft_n_max_flag: None,
            draft_n_min_flag: None,
            draft_p_min_flag: None,
            spec_draft_simple: false,
            spec_draft_mtp: false,
            spec_types: Vec::new(),
        };
        let (args, warnings) = build_args(&settings, &layout).expect("args");
        let joined = args.join(" ");
        assert!(joined.contains(&format!("--mmproj {}", projector.to_string_lossy())));
        assert!(warnings.is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A minimal GGUF whose only metadata says it carries one built-in NextN
    /// layer. That key is llama.cpp's sole gate for an MTP context.
    fn write_native_mtp_model(path: &std::path::Path) {
        fn push_key(bytes: &mut Vec<u8>, key: &str) {
            bytes.extend((key.len() as u64).to_le_bytes());
            bytes.extend(key.as_bytes());
        }
        fn push_string(bytes: &mut Vec<u8>, value: &str) {
            bytes.extend((value.len() as u64).to_le_bytes());
            bytes.extend(value.as_bytes());
        }
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes()); // tensor count
        bytes.extend(2u64.to_le_bytes()); // metadata count
        push_key(&mut bytes, "general.architecture");
        bytes.extend(8u32.to_le_bytes());
        push_string(&mut bytes, "qwen4exp");
        push_key(&mut bytes, "qwen4exp.nextn_predict_layers");
        bytes.extend(4u32.to_le_bytes());
        bytes.extend(1u32.to_le_bytes());
        std::fs::write(path, bytes).expect("write native MTP model");
    }

    #[test]
    fn mtp_falls_back_when_the_model_has_no_mtp_layers_and_no_head_file() {
        let dir = std::env::temp_dir().join(format!(
            "janas-llama-mtp-missing-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create test directory");
        let model = dir.join("target.gguf");
        std::fs::write(&model, b"GGUF-test").expect("write test model");
        let mut settings = AppSettings::default();
        settings.llama_model_path = model.to_string_lossy().to_string();
        settings.llama_mtp_mode = "mtp".into();
        let (args, warnings) = build_args(&settings, &spec_layout()).expect("args");
        let joined = args.join(" ");
        assert!(!joined.contains("draft-mtp"), "{joined}");
        assert!(!joined.contains("--spec-draft-model"), "{joined}");
        assert!(
            warnings
                .iter()
                .any(|warning| warning.contains("no built-in MTP layers")),
            "{warnings:?}"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_sibling_mtp_head_is_paired_automatically() {
        let dir = std::env::temp_dir().join(format!(
            "janas-llama-mtp-sibling-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create test directory");
        let model = dir.join("Qwen4-35B-A3B-Target-Q4_K_M.gguf");
        let head = dir.join("mtp-Qwen4-35B-A3B-Q8_0.gguf");
        std::fs::write(&model, b"GGUF-test").expect("write test model");
        std::fs::write(&head, b"GGUF-head").expect("write test head");
        let mut settings = AppSettings::default();
        settings.llama_model_path = model.to_string_lossy().to_string();
        settings.llama_mtp_mode = "mtp".into();
        let layout = spec_layout();
        assert!(layout.spec_draft_mtp);
        let (args, warnings) = build_args(&settings, &layout).expect("args");
        let joined = args.join(" ");
        assert!(joined.contains("--spec-type draft-mtp"), "{joined}");
        assert!(
            joined.contains(&format!("--spec-draft-model {}", head.to_string_lossy())),
            "{joined}"
        );
        assert!(warnings.is_empty(), "{warnings:?}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn speculative_flags_follow_the_mtp_and_draft_settings() {
        let dir = std::env::temp_dir().join(format!(
            "janas-llama-spec-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create test directory");
        let model = dir.join("model.gguf");
        let draft = dir.join("draft.gguf");
        write_native_mtp_model(&model);
        std::fs::write(&draft, b"GGUF-draft").expect("write test draft model");
        let draft_text = draft.to_string_lossy().to_string();

        let layout = LlamaLayout {
            adapter: "test".into(),
            model_flag: "--model",
            ctx_flag: Some("--ctx-size"),
            parallel_flag: Some("--parallel"),
            ngl_flag: Some("--n-gpu-layers"),
            ngl_auto: false,
            flash: FlashSyntax::Choice,
            kv_cache: true,
            metrics: true,
            jinja: true,
            api_key: true,
            top_k: true,
            alias: true,
            mmproj_flag: Some("--mmproj"),
            lora_flag: None,
            lora_scaled: LoraScaledSyntax::None,
            moe_cache_cpu_share: false,
            spec_type: true,
            draft_model_flag: Some("--spec-draft-model"),
            draft_device_flag: Some("--spec-draft-device"),
            draft_ngl_flag: Some("--spec-draft-ngl"),
            draft_n_max_flag: Some("--spec-draft-n-max"),
            draft_n_min_flag: Some("--spec-draft-n-min"),
            draft_p_min_flag: Some("--spec-draft-p-min"),
            spec_draft_simple: true,
            spec_draft_mtp: true,
            spec_types: vec!["none".into(), "draft-simple".into(), "draft-mtp".into()],
        };

        let mut settings = AppSettings::default();
        settings.llama_model_path = model.to_string_lossy().to_string();
        settings.llama_draft_path = draft_text.clone();
        settings.llama_drafts_on = "cpu".into();

        // Auto names the plain draft mode. llama.cpp's `--spec-type` default
        // is `none`, so a draft model without it is loaded and then ignored.
        let (args, warnings) = build_args(&settings, &layout).expect("args");
        let joined = args.join(" ");
        assert!(joined.contains("--spec-type draft-simple"));
        assert!(joined.contains(&format!("--spec-draft-model {draft_text}")));
        assert!(joined.contains("--spec-draft-device none"));
        assert!(joined.contains("--spec-draft-n-max 8"));
        assert!(joined.contains("--spec-draft-p-min 0.75"));
        assert!(!joined.contains("--draft-max"));
        assert!(!joined.contains("--spec-draft-n-min"));
        assert!(warnings.is_empty());

        // Selecting MTP must not turn a draft model into an MTP head. The
        // draft slot keeps its own pairing checks and mode; llama.cpp exits at
        // load if a drafter is sent as `draft-mtp`.
        settings.llama_mtp_mode = "mtp".into();
        settings.llama_drafts_on = "gpu".into();
        let (args, _) = build_args(&settings, &layout).expect("args");
        let joined = args.join(" ");
        assert!(joined.contains("--spec-type draft-simple"), "{joined}");
        assert!(!joined.contains("draft-mtp"), "{joined}");
        assert!(joined.contains(&format!("--spec-draft-model {draft_text}")));

        // MTP with no separate file keeps the heads inside the main model.
        // Nothing is offloaded separately, so no draft-model flag is emitted.
        settings.llama_draft_path.clear();
        let (args, _) = build_args(&settings, &layout).expect("args");
        let joined = args.join(" ");
        assert!(joined.contains("--spec-type draft-mtp"));
        assert!(!joined.contains("--spec-draft-model"));
        assert!(!joined.contains("--spec-draft-ngl"));

        // A separate MTP head file takes the draft-model slot and can be placed.
        settings.llama_mtp_path = draft_text.clone();
        let (args, _) = build_args(&settings, &layout).expect("args");
        let joined = args.join(" ");
        assert!(joined.contains(&format!("--spec-draft-model {draft_text}")));
        assert!(joined.contains("--spec-draft-ngl all"));

        // Both slots at once is a configuration error, not a silent choice.
        settings.llama_draft_path = draft_text.clone();
        assert!(build_args(&settings, &layout).is_err());
        settings.llama_mtp_path.clear();
        settings.llama_draft_path.clear();

        // Off disables speculation even when a file is still selected, and
        // says so instead of silently dropping it.
        settings.llama_mtp_mode = "off".into();
        settings.llama_draft_path = draft_text.clone();
        let (args, warnings) = build_args(&settings, &layout).expect("args");
        let joined = args.join(" ");
        assert!(joined.contains("--spec-type none"));
        assert!(!joined.contains("--spec-draft-model"));
        assert!(warnings.iter().any(|warning| warning.contains("Off")));
        settings.llama_draft_path.clear();

        // A missing draft file is reported instead of launching without it.
        settings.llama_mtp_mode = "mtp".into();
        settings.llama_mtp_path = dir.join("missing.gguf").to_string_lossy().to_string();
        assert!(build_args(&settings, &layout).is_err());

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn removed_draft_flags_are_never_sent() {
        let dir = std::env::temp_dir().join(format!(
            "janas-llama-removed-spec-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create test directory");
        let model = dir.join("model.gguf");
        let draft = dir.join("draft.gguf");
        std::fs::write(&model, b"GGUF-test").expect("write test model");
        std::fs::write(&draft, b"GGUF-draft").expect("write test draft model");

        let mut settings = AppSettings::default();
        settings.llama_model_path = model.to_string_lossy().to_string();
        settings.llama_draft_path = draft.to_string_lossy().to_string();

        // The b12236 help advertises both spellings; only the live one may be
        // used. `--draft-max`/`--draft-min` abort llama-server when parsed.
        let output = ProbeOutput {
            build: Some(12_236),
            help_text: modern_help().into(),
            ..ProbeOutput::default()
        };
        let (layout, warnings) = layout_for(&output, &settings);
        assert_eq!(layout.draft_n_max_flag, Some("--spec-draft-n-max"));
        let (args, _) = build_args(&settings, &layout).expect("args");
        let joined = args.join(" ");
        assert!(joined.contains("--spec-type draft-simple"), "{joined}");
        assert!(joined.contains("--spec-draft-n-max 8"), "{joined}");
        assert!(!joined.contains("--draft-max"), "{joined}");
        assert!(!joined.contains("--draft-min"), "{joined}");
        assert!(
            !warnings
                .iter()
                .any(|warning| warning.contains("spec-draft-n-max")),
            "the modern flags must not warn: {warnings:?}"
        );

        // A build that only prints the removed spellings gets no tuning flags
        // at all, because the server would exit on the first one.
        let mut legacy_only = output.clone();
        legacy_only.help_text = "  --model FILE\n  --spec-type none,draft-simple\n  --spec-draft-model FILE\n  --draft, --draft-n, --draft-max N\n     the argument has been removed. use --spec-draft-n-max\n  --draft-min, --draft-n-min N\n     the argument has been removed. use --spec-draft-n-min\n".into();
        let (legacy_layout, warnings) = layout_for(&legacy_only, &settings);
        assert_eq!(legacy_layout.draft_n_max_flag, None);
        assert_eq!(legacy_layout.draft_n_min_flag, None);
        assert!(
            warnings
                .iter()
                .any(|warning| warning.contains("--spec-draft-n-max")),
            "{warnings:?}"
        );
        let (args, _) = build_args(&settings, &legacy_layout).expect("args");
        let joined = args.join(" ");
        assert!(!joined.contains("--draft-max"), "{joined}");
        assert!(!joined.contains("--draft-min"), "{joined}");
        assert!(joined.contains("--spec-type draft-simple"), "{joined}");

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn live_legacy_draft_flags_are_still_honoured() {
        // Older builds never shipped `--spec-*`: there `--draft-max` and
        // `--draft-min` are ordinary options, so they must still be sent.
        let dir = std::env::temp_dir().join(format!(
            "janas-llama-legacy-spec-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create test directory");
        let model = dir.join("model.gguf");
        let draft = dir.join("draft.gguf");
        std::fs::write(&model, b"GGUF-test").expect("write test model");
        std::fs::write(&draft, b"GGUF-draft").expect("write test draft model");

        let mut settings = AppSettings::default();
        settings.llama_model_path = model.to_string_lossy().to_string();
        settings.llama_draft_path = draft.to_string_lossy().to_string();
        settings.llama_draft_min = 2;

        let output = ProbeOutput {
            build: Some(3_500),
            help_text: "usage: llama-server [options]\n  -m, --model FILE\n  -c, --ctx-size N\n  -ngl, --n-gpu-layers N\n  -fa, --flash-attn\n  -md, --model-draft FILE\n  -mm, --mmproj FILE\n  --draft-max N\n  --draft-min N\n  --draft-p-min P\n".into(),
            ..ProbeOutput::default()
        };
        let (layout, _warnings) = layout_for(&output, &settings);
        assert_eq!(layout.draft_n_max_flag, Some("--draft-max"));
        assert_eq!(layout.draft_n_min_flag, Some("--draft-min"));
        assert_eq!(layout.draft_model_flag, Some("--model-draft"));

        let (args, _) = build_args(&settings, &layout).expect("args");
        let joined = args.join(" ");
        assert!(joined.contains("--draft-max 8"), "{joined}");
        assert!(joined.contains("--draft-min 2"), "{joined}");
        assert!(!joined.contains("--spec-draft-n-max"), "{joined}");
        assert!(!joined.contains("--spec-type"), "{joined}");

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn direct_cpu_moe_adds_cache_pipeline_and_threads() {
        let path = std::env::temp_dir().join(format!(
            "janas-llama-direct-moe-{}.gguf",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(&path, b"GGUF-test").expect("write test model");
        let mut settings = AppSettings::default();
        settings.llama_model_path = path.to_string_lossy().to_string();
        settings.llama_direct_cpu_moe = true;
        settings.llama_cpu_threads = 6;
        let layout = LlamaLayout {
            adapter: "test".into(),
            model_flag: "--model",
            ctx_flag: Some("--ctx-size"),
            parallel_flag: Some("--parallel"),
            ngl_flag: Some("--n-gpu-layers"),
            ngl_auto: false,
            flash: FlashSyntax::Choice,
            kv_cache: true,
            metrics: true,
            jinja: true,
            api_key: true,
            top_k: true,
            alias: true,
            mmproj_flag: Some("--mmproj"),
            lora_flag: None,
            lora_scaled: LoraScaledSyntax::None,
            moe_cache_cpu_share: true,
            spec_type: false,
            draft_model_flag: None,
            draft_device_flag: None,
            draft_ngl_flag: None,
            draft_n_max_flag: None,
            draft_n_min_flag: None,
            draft_p_min_flag: None,
            spec_draft_simple: false,
            spec_draft_mtp: false,
            spec_types: Vec::new(),
        };
        let (args, warnings) = build_args(&settings, &layout).expect("args");
        let joined = args.join(" ");
        assert!(joined.contains("--cpu-moe"));
        assert!(joined.contains("--moe-cache-mib 2048"));
        assert!(joined.contains("--moe-cache-cpu-share 1.0"));
        assert!(joined.contains("--threads 6"));
        assert!(warnings.is_empty());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn direct_cpu_moe_respects_extra_arg_overrides() {
        let path = std::env::temp_dir().join(format!(
            "janas-llama-direct-moe-overrides-{}.gguf",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(&path, b"GGUF-test").expect("write test model");
        let mut settings = AppSettings::default();
        settings.llama_model_path = path.to_string_lossy().to_string();
        settings.llama_direct_cpu_moe = true;
        settings.llama_cpu_threads = 6;
        settings.llama_extra_args =
            "--n-cpu-moe 12 --moe-cache-mib 4096 --threads 3".into();
        let layout = LlamaLayout {
            adapter: "test".into(),
            model_flag: "--model",
            ctx_flag: Some("--ctx-size"),
            parallel_flag: Some("--parallel"),
            ngl_flag: Some("--n-gpu-layers"),
            ngl_auto: false,
            flash: FlashSyntax::Choice,
            kv_cache: true,
            metrics: true,
            jinja: true,
            api_key: true,
            top_k: true,
            alias: true,
            mmproj_flag: Some("--mmproj"),
            lora_flag: None,
            lora_scaled: LoraScaledSyntax::None,
            moe_cache_cpu_share: true,
            spec_type: false,
            draft_model_flag: None,
            draft_device_flag: None,
            draft_ngl_flag: None,
            draft_n_max_flag: None,
            draft_n_min_flag: None,
            draft_p_min_flag: None,
            spec_draft_simple: false,
            spec_draft_mtp: false,
            spec_types: Vec::new(),
        };
        let (args, _) = build_args(&settings, &layout).expect("args");
        let count = |flag: &str| args.iter().filter(|argument| *argument == flag).count();
        assert_eq!(count("--cpu-moe"), 0);
        assert_eq!(count("--moe-cache-mib"), 1);
        assert_eq!(count("--moe-cache-cpu-share"), 1);
        assert_eq!(count("--threads"), 1);
        let joined = args.join(" ");
        assert!(joined.contains("--moe-cache-mib 4096"));
        assert!(joined.contains("--threads 3"));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn direct_cpu_moe_cache_is_omitted_on_a_cpu_pinned_launch() {
        let mut settings = AppSettings::default();
        settings.llama_direct_cpu_moe = true;
        let mut hardware = crate::fit::HardwareProfile::default();
        hardware.vram_total_bytes = 8 * 1024 * 1024 * 1024;
        hardware.vram_free_bytes = hardware.vram_total_bytes;
        let mut args: Vec<String> = [
            "--cpu-moe",
            "--moe-cache-mib",
            "2048",
            "--moe-cache-cpu-share=1.0",
            "--device",
            "none",
            "--threads",
            "6",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();

        let warning = guard_moe_cache(&mut args, &settings, &hardware)
            .expect("CPU-pinned Direct CPU MoE needs a warning");
        assert!(warning.contains("--device none"), "{warning}");
        assert_eq!(
            args,
            vec![
                "--cpu-moe".to_string(),
                "--device".to_string(),
                "none".to_string(),
                "--threads".to_string(),
                "6".to_string(),
            ]
        );
    }

    #[test]
    fn direct_cpu_moe_cache_is_omitted_when_free_vram_cannot_hold_it() {
        let mut settings = AppSettings::default();
        settings.llama_direct_cpu_moe = true;
        let mut args: Vec<String> = [
            "--n-gpu-layers",
            "auto",
            "--cpu-moe",
            "--moe-cache-mib",
            "2048",
            "--moe-cache-cpu-share",
            "1.0",
            "--threads",
            "6",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();

        let mut small = crate::fit::HardwareProfile::default();
        small.vram_total_bytes = 512 * 1024 * 1024;
        small.vram_free_bytes = 54 * 1024 * 1024;
        let warning = guard_moe_cache(&mut args, &settings, &small)
            .expect("a 54 MB GPU cannot hold the 2 GiB cache");
        assert!(warning.contains("2048 MiB"), "{warning}");
        assert!(args.iter().any(|argument| argument == "--cpu-moe"));
        assert_eq!(
            args.iter()
                .filter(|argument| *argument == "--moe-cache-mib" || *argument == "--moe-cache-cpu-share")
                .count(),
            0
        );
        assert!(args.windows(2).any(|pair| pair[0] == "--threads" && pair[1] == "6"));

        // A discrete GPU with room keeps the cache flags untouched.
        let mut args: Vec<String> = ["--cpu-moe", "--moe-cache-mib", "2048"]
            .into_iter()
            .map(str::to_string)
            .collect();
        let mut large = crate::fit::HardwareProfile::default();
        large.vram_total_bytes = 12 * 1024 * 1024 * 1024;
        large.vram_free_bytes = 10 * 1024 * 1024 * 1024;
        assert!(guard_moe_cache(&mut args, &settings, &large).is_none());
        assert_eq!(args.len(), 3);

        // Explicit Extra llama arguments still win.
        settings.llama_extra_args = "--moe-cache-mib 1024".into();
        let mut args: Vec<String> = ["--cpu-moe", "--moe-cache-mib", "1024"]
            .into_iter()
            .map(str::to_string)
            .collect();
        assert!(guard_moe_cache(&mut args, &settings, &small).is_none());
        assert_eq!(args.len(), 3);
    }

    #[test]
    fn direct_cpu_moe_is_ignored_when_the_build_lacks_the_pipeline() {
        let path = std::env::temp_dir().join(format!(
            "janas-llama-direct-moe-unsupported-{}.gguf",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(&path, b"GGUF-test").expect("write test model");
        let mut settings = AppSettings::default();
        settings.llama_model_path = path.to_string_lossy().to_string();
        settings.llama_direct_cpu_moe = true;
        settings.llama_cpu_threads = 6;
        let layout = LlamaLayout {
            adapter: "test".into(),
            model_flag: "--model",
            ctx_flag: Some("--ctx-size"),
            parallel_flag: Some("--parallel"),
            ngl_flag: Some("--n-gpu-layers"),
            ngl_auto: false,
            flash: FlashSyntax::Choice,
            kv_cache: true,
            metrics: true,
            jinja: true,
            api_key: true,
            top_k: true,
            alias: true,
            mmproj_flag: Some("--mmproj"),
            lora_flag: None,
            lora_scaled: LoraScaledSyntax::None,
            moe_cache_cpu_share: false,
            spec_type: false,
            draft_model_flag: None,
            draft_device_flag: None,
            draft_ngl_flag: None,
            draft_n_max_flag: None,
            draft_n_min_flag: None,
            draft_p_min_flag: None,
            spec_draft_simple: false,
            spec_draft_mtp: false,
            spec_types: Vec::new(),
        };
        let (args, _) = build_args(&settings, &layout).expect("args");
        let joined = args.join(" ");
        assert!(!joined.contains("--moe-cache"));
        assert!(!joined.contains("--cpu-moe"));
        assert!(!joined.contains("--threads"));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn spec_type_modes_include_cross_architecture_drafters() {
        // The b12803 list. A dflash drafter needs its own mode; `draft-simple`
        // cannot run it, so the adapter must read the whole list.
        let help = "--spec-type none,draft-simple,draft-eagle3,draft-mtp,draft-dflash,draft-dspark,draft-dflash2,draft-lilicorr,ngram-simple\n                                        comma-separated list of types of speculative decoding to use\n";
        let modes = spec_type_tokens(help);
        assert!(modes.iter().any(|mode| mode == "draft-dflash"));
        assert!(modes.iter().any(|mode| mode == "draft-simple"));
        assert!(modes.iter().any(|mode| mode == "none"));
        assert!(!modes.iter().any(|mode| mode == "ngram-simple"));
        assert!(spec_type_lists(help, "draft-dflash"));
        assert!(!spec_type_lists(help, "draft-nope"));
        assert!(spec_type_tokens("--metrics\n").is_empty());
    }

    #[test]
    fn a_vision_projector_stays_on_the_cpu_on_vulkan() {
        let mut settings = AppSettings::default();
        settings.llama_mmproj_path = "mmproj-F16.gguf".into();
        let output = vulkan_probe(12_803);

        let mut args = vec![
            "--model".to_string(),
            "model.gguf".to_string(),
            "--device".to_string(),
            "none".to_string(),
        ];
        let warning = guard_mmproj_cpu(&mut args, &settings, &output).expect("warning");
        assert_eq!(
            args[args.len() - 2..].to_vec(),
            vec!["--mmproj-device".to_string(), "none".to_string()]
        );
        assert!(warning.contains("CPU"));

        // Running the guard twice must not add the flag twice.
        assert!(guard_mmproj_cpu(&mut args, &settings, &output).is_none());
        assert_eq!(
            args.iter().filter(|value| *value == "--mmproj-device").count(),
            1
        );

        // A GPU launch on Vulkan pins the projector too: the abort happens in
        // mtmd's vision warmup, so it reaches non-hybrid vision families and
        // the model has no KV-cache problem to pin first.
        let mut gpu = vec![
            "--model".to_string(),
            "--device".to_string(),
            "Vulkan0".to_string(),
        ];
        let warning = guard_mmproj_cpu(&mut gpu, &settings, &output).expect("warning");
        assert_eq!(
            gpu[gpu.len() - 2..].to_vec(),
            vec!["--mmproj-device".to_string(), "none".to_string()]
        );
        assert!(warning.contains("keeps its GPU layers"));

        // CUDA keeps the projector on the GPU: the crash is Vulkan-specific.
        let cuda = ProbeOutput {
            devices: "Available devices:\n  CUDA0: NVIDIA RTX 4070 (12282 MiB)".into(),
            ..vulkan_probe(12_803)
        };
        let mut cuda_args = vec![
            "--model".to_string(),
            "--device".to_string(),
            "CUDA0".to_string(),
        ];
        assert!(guard_mmproj_cpu(&mut cuda_args, &settings, &cuda).is_none());

        // ...and the guard must not pin it just because the same host also
        // lists Vulkan when the launch explicitly picked CUDA.
        let mut cuda_on_vulkan = vec![
            "--model".to_string(),
            "--device".to_string(),
            "CUDA0".to_string(),
        ];
        assert!(guard_mmproj_cpu(&mut cuda_on_vulkan, &settings, &output).is_none());
        let mut cuda_equals = vec!["--device=CUDA0".to_string()];
        assert!(guard_mmproj_cpu(&mut cuda_equals, &settings, &output).is_none());

        // No projector configured: nothing to pin.
        let mut no_mmproj = settings.clone();
        no_mmproj.llama_mmproj_path.clear();
        let mut plain = vec!["--device".to_string(), "none".to_string()];
        assert!(guard_mmproj_cpu(&mut plain, &no_mmproj, &output).is_none());

        // An explicit projector device in Extra llama arguments wins.
        settings.llama_extra_args = "--mmproj-device Vulkan0".into();
        let mut explicit = vec!["--device".to_string(), "none".to_string()];
        assert!(guard_mmproj_cpu(&mut explicit, &settings, &output).is_none());
    }

    #[test]
    fn a_vulkan_gpu_launch_without_projector_flags_warns() {
        let mut settings = AppSettings::default();
        settings.llama_mmproj_path = "mmproj-F16.gguf".into();
        let mut output = vulkan_probe(12_803);
        output.help_text = "-dev, --device DEVICE\n-mm, --mmproj FILE\n--model".into();

        let mut gpu = vec!["--device".to_string(), "Vulkan0".to_string()];
        let warning = guard_mmproj_cpu(&mut gpu, &settings, &output).expect("warning");
        assert!(warning.contains("no `--mmproj-device`"));
        assert!(!gpu.iter().any(|argument| argument == "--mmproj-device"));

        // A CPU launch has no GPU to offload to, so it needs no flag.
        let mut cpu = vec!["--device".to_string(), "none".to_string()];
        assert!(guard_mmproj_cpu(&mut cpu, &settings, &output).is_none());
    }

    #[test]
    fn a_build_without_a_projector_flag_needs_no_pin() {
        let mut settings = AppSettings::default();
        settings.llama_mmproj_path = "mmproj-F16.gguf".into();
        let mut output = vulkan_probe(12_803);
        output.help_text = "-dev, --device DEVICE\n--mmproj-device DEVICE\n--model".into();

        let mut gpu = vec!["--device".to_string(), "Vulkan0".to_string()];
        assert!(guard_mmproj_cpu(&mut gpu, &settings, &output).is_none());
    }

    #[test]
    fn a_build_with_only_no_mmproj_offload_gets_the_boolean_flag() {
        let mut settings = AppSettings::default();
        settings.llama_mmproj_path = "mmproj-F16.gguf".into();
        let mut output = vulkan_probe(12_803);
        output.help_text =
            "-dev, --device DEVICE\n-mm, --mmproj FILE\n--no-mmproj-offload\n--model".into();

        let mut gpu = vec!["--device".to_string(), "Vulkan0".to_string()];
        let warning = guard_mmproj_cpu(&mut gpu, &settings, &output).expect("warning");
        assert_eq!(gpu.last().map(String::as_str), Some("--no-mmproj-offload"));
        assert!(warning.contains("Remove `--no-mmproj-offload`"));
    }

    fn write_lora_gguf(path: &Path, architecture: &str) {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(3u64.to_le_bytes());
        for (key, value) in [
            ("general.type", "adapter"),
            ("adapter.type", "lora"),
            ("general.architecture", architecture),
        ] {
            bytes.extend((key.len() as u64).to_le_bytes());
            bytes.extend(key.as_bytes());
            bytes.extend(8u32.to_le_bytes()); // string
            bytes.extend((value.len() as u64).to_le_bytes());
            bytes.extend(value.as_bytes());
        }
        std::fs::write(path, bytes).expect("write lora gguf");
    }

    fn write_base_gguf(path: &Path, architecture: &str) {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(3u64.to_le_bytes());
        for (key, value) in [
            ("general.type", "model"),
            ("general.architecture", architecture),
            ("tokenizer.ggml.model", "llama"),
        ] {
            bytes.extend((key.len() as u64).to_le_bytes());
            bytes.extend(key.as_bytes());
            bytes.extend(8u32.to_le_bytes());
            bytes.extend((value.len() as u64).to_le_bytes());
            bytes.extend(value.as_bytes());
        }
        // One tensor so the header declares a real weight set.
        let name = "token_embd.weight";
        bytes.extend((name.len() as u64).to_le_bytes());
        bytes.extend(name.as_bytes());
        bytes.extend(2u32.to_le_bytes());
        bytes.extend(8u64.to_le_bytes());
        bytes.extend(2u64.to_le_bytes());
        bytes.extend(12u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        std::fs::write(path, bytes).expect("write base gguf");
    }

    fn lora_layout(help: &str) -> LlamaLayout {
        let output = ProbeOutput {
            help_text: help.into(),
            build: Some(12_800),
            ..ProbeOutput::default()
        };
        layout_for(&output, &AppSettings::default()).0
    }

    #[test]
    fn lora_scaled_syntax_follows_the_help_block() {
        // b6047: two arguments, repeatable.
        let old = "--model FNAME\n--lora-scaled FNAME SCALE\n                                        path to LoRA adapter with user defined scaling (can be repeated to use multiple adapters)\n--lora FNAME\n";
        assert_eq!(lora_scaled_syntax(old), LoraScaledSyntax::Separate);

        // b12853 and later: one comma-separated `FNAME:SCALE` list, wrapped
        // over two lines in the real help text.
        let current = "--model FNAME\n--lora-scaled FNAME:SCALE,...           path to LoRA adapter with user defined scaling (format:\n                                        FNAME:SCALE,...)\n                                        note: use comma-separated values\n--lora FNAME\n";
        assert_eq!(lora_scaled_syntax(current), LoraScaledSyntax::Joined);

        // A build without the flag, and a removal notice.
        assert_eq!(
            lora_scaled_syntax("--model FNAME\n--lora FNAME\n"),
            LoraScaledSyntax::None
        );
        assert_eq!(
            lora_scaled_syntax(
                "--lora-scaled FNAME SCALE\n                                        the argument has been removed. use --lora\n"
            ),
            LoraScaledSyntax::None
        );
    }

    #[test]
    fn a_joined_lora_entry_refuses_separators_in_the_path() {
        assert_eq!(
            lora_scaled_entry(Path::new("/models/style.gguf"), 0.5).expect("entry"),
            "/models/style.gguf:0.50"
        );
        for path in ["/models/a,b.gguf", "/models/a:b.gguf"] {
            let error = lora_scaled_entry(Path::new(path), 0.5)
                .expect_err("a separator in the path must be refused");
            assert!(
                error.to_string().contains("cannot contain"),
                "{error}"
            );
        }
    }

    #[test]
    fn lora_attachments_use_lora_scaled_when_the_build_advertises_it() {
        let dir = std::env::temp_dir().join(format!(
            "janas-llama-lora-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create test directory");
        let main = dir.join("main.gguf");
        let first = dir.join("first-style.lora.gguf");
        let second = dir.join("second-style.lora.gguf");
        write_base_gguf(&main, "llama");
        write_lora_gguf(&first, "llama");
        write_lora_gguf(&second, "llama");

        let mut settings = AppSettings::default();
        settings.llama_model_path = main.to_string_lossy().to_string();
        settings.llama_loras = vec![
            crate::companions::LoraAttachment {
                path: first.to_string_lossy().to_string(),
                scale: 0.5,
            },
            crate::companions::LoraAttachment {
                path: second.to_string_lossy().to_string(),
                scale: 1.2,
            },
        ];

        let layout = lora_layout(
            "--model FNAME\n--lora-scaled FNAME SCALE\n--lora FNAME\n--ctx-size N\n",
        );
        let (args, warnings) = build_args(&settings, &layout).expect("args");
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(
            args.iter().filter(|argument| *argument == "--lora-scaled").count(),
            2
        );
        assert!(!args.iter().any(|argument| *argument == "--lora"));
        let joined = args.join(" ");
        assert!(
            joined.contains(&format!("--lora-scaled {} 0.50", first.display())),
            "{joined}"
        );
        assert!(
            joined.contains(&format!("--lora-scaled {} 1.20", second.display())),
            "{joined}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lora_attachments_use_the_colon_spelling_on_current_builds() {
        let dir = std::env::temp_dir().join(format!(
            "janas-llama-lora-colon-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create test directory");
        let main = dir.join("main.gguf");
        let first = dir.join("first-style.lora.gguf");
        let second = dir.join("second-style.lora.gguf");
        write_base_gguf(&main, "llama");
        write_lora_gguf(&first, "llama");
        write_lora_gguf(&second, "llama");

        let mut settings = AppSettings::default();
        settings.llama_model_path = main.to_string_lossy().to_string();
        settings.llama_loras = vec![
            crate::companions::LoraAttachment {
                path: first.to_string_lossy().to_string(),
                scale: 0.5,
            },
            crate::companions::LoraAttachment {
                path: second.to_string_lossy().to_string(),
                scale: 1.2,
            },
        ];

        // The b13107 help block: one flag, comma-separated `FNAME:SCALE`
        // pairs. The old three-argument form exits at argument parsing.
        let layout = lora_layout(
            "--model FNAME\n--lora-scaled FNAME:SCALE,...           path to LoRA adapter with user defined scaling (format:\n                                        FNAME:SCALE,...)\n                                        note: use comma-separated values\n--lora FNAME\n--ctx-size N\n",
        );
        let (args, warnings) = build_args(&settings, &layout).expect("args");
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(
            args.iter().filter(|argument| *argument == "--lora-scaled").count(),
            1
        );
        let index = args
            .iter()
            .position(|argument| argument == "--lora-scaled")
            .expect("flag");
        assert_eq!(
            args[index + 1],
            format!("{}:0.50,{}:1.20", first.display(), second.display())
        );
        assert!(!args.iter().any(|argument| *argument == "--lora"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_build_without_lora_scaled_falls_back_to_lora_and_warns() {
        let dir = std::env::temp_dir().join(format!(
            "janas-llama-lora-fallback-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create test directory");
        let main = dir.join("main.gguf");
        let adapter = dir.join("style.lora.gguf");
        write_base_gguf(&main, "llama");
        write_lora_gguf(&adapter, "llama");

        let mut settings = AppSettings::default();
        settings.llama_model_path = main.to_string_lossy().to_string();
        settings.llama_loras = vec![crate::companions::LoraAttachment {
            path: adapter.to_string_lossy().to_string(),
            scale: 0.5,
        }];

        // Only `--lora` is advertised: the adapter loads at the fixed 1.0 and
        // the launch explains why the scale could not be applied.
        let layout = lora_layout("--model FNAME\n--lora FNAME\n");
        let (args, warnings) = build_args(&settings, &layout).expect("args");
        assert_eq!(args.iter().filter(|argument| *argument == "--lora").count(), 1);
        assert!(!args.iter().any(|argument| *argument == "--lora-scaled"));
        assert!(
            warnings
                .iter()
                .any(|warning| warning.contains("does not advertise `--lora-scaled`")),
            "{warnings:?}"
        );

        // A 1.0 scale needs no warning.
        settings.llama_loras[0].scale = 1.0;
        let (args, warnings) = build_args(&settings, &layout).expect("args");
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(args.iter().filter(|argument| *argument == "--lora").count(), 1);

        // Neither flag: skip the adapters and say so.
        let layout = lora_layout("--model FNAME\n");
        let (args, warnings) = build_args(&settings, &layout).expect("args");
        assert!(!args
            .iter()
            .any(|argument| *argument == "--lora" || *argument == "--lora-scaled"));
        assert!(
            warnings
                .iter()
                .any(|warning| warning.contains("neither `--lora` nor `--lora-scaled`")),
            "{warnings:?}"
        );

        // An explicit adapter in Extra llama arguments is respected and is
        // never duplicated by the adapter-generated flags.
        settings.llama_extra_args = format!("--lora {}", adapter.display());
        let layout = lora_layout(
            "--model FNAME\n--lora-scaled FNAME SCALE\n--lora FNAME\n",
        );
        let (args, _) = build_args(&settings, &layout).expect("args");
        assert_eq!(args.iter().filter(|argument| *argument == "--lora").count(), 1);
        assert!(!args.iter().any(|argument| *argument == "--lora-scaled"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_lora_for_another_architecture_refuses_to_launch() {
        let dir = std::env::temp_dir().join(format!(
            "janas-llama-lora-mismatch-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create test directory");
        let main = dir.join("main.gguf");
        let adapter = dir.join("qwen-style.lora.gguf");
        write_base_gguf(&main, "llama");
        write_lora_gguf(&adapter, "qwen2");

        let mut settings = AppSettings::default();
        settings.llama_model_path = main.to_string_lossy().to_string();
        settings.llama_loras = vec![crate::companions::LoraAttachment {
            path: adapter.to_string_lossy().to_string(),
            scale: 1.0,
        }];

        let layout = lora_layout("--model FNAME\n--lora-scaled FNAME SCALE\n");
        let error = build_args(&settings, &layout).expect_err("mismatch must be refused");
        let message = error.to_string();
        assert!(
            message.contains("Architecture mismatch: qwen2 vs llama"),
            "{message}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn builds_a_scale_body_with_the_server_ids_and_a_muted_adapter() {
        let first = std::env::temp_dir().join("janas-live-style.gguf");
        let second = std::env::temp_dir().join("janas-live-tone.gguf");
        let loaded = vec![
            crate::capabilities::LiveLoraAdapter {
                id: 4,
                path: first.to_string_lossy().to_string(),
            },
            crate::capabilities::LiveLoraAdapter {
                id: 9,
                path: second.to_string_lossy().to_string(),
            },
        ];
        let requested = vec![
            crate::companions::LoraAttachment {
                path: first.to_string_lossy().to_string(),
                scale: 0.75,
            },
            crate::companions::LoraAttachment {
                path: second.to_string_lossy().to_string(),
                scale: 0.0,
            },
        ];

        let body = plan_live_lora_update(&loaded, &requested).expect("live body");
        assert_eq!(
            body,
            vec![
                serde_json::json!({ "id": 4, "scale": 0.75 }),
                serde_json::json!({ "id": 9, "scale": 0.0 }),
            ]
        );
    }

    #[test]
    fn a_new_or_removed_adapter_requires_a_restart() {
        let first = std::env::temp_dir().join("janas-live-known.gguf");
        let fresh = std::env::temp_dir().join("janas-live-new.gguf");
        let loaded = vec![crate::capabilities::LiveLoraAdapter {
            id: 0,
            path: first.to_string_lossy().to_string(),
        }];

        // A path that was not loaded at launch cannot be hot-swapped in.
        assert_eq!(
            plan_live_lora_update(
                &loaded,
                &[crate::companions::LoraAttachment {
                    path: fresh.to_string_lossy().to_string(),
                    scale: 1.0,
                }],
            ),
            Err(LoraApplyResult::RestartRequired)
        );

        // Removing a loaded adapter is a launch change, not a mute.
        let second = std::env::temp_dir().join("janas-live-second.gguf");
        let two = vec![
            loaded[0].clone(),
            crate::capabilities::LiveLoraAdapter {
                id: 1,
                path: second.to_string_lossy().to_string(),
            },
        ];
        assert_eq!(
            plan_live_lora_update(
                &two,
                &[crate::companions::LoraAttachment {
                    path: first.to_string_lossy().to_string(),
                    scale: 1.0,
                }],
            ),
            Err(LoraApplyResult::RestartRequired)
        );
    }

    #[test]
    fn llama_gets_the_local_api_key_without_exposing_a_lan_without_one() {
        let root = std::env::temp_dir().join(format!(
            "janas-llama-auth-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&root).expect("create auth test dir");
        let model = root.join("model.gguf");
        write_gguf(&model, None);
        let flag_value = |args: &[String], flag: &str| {
            args.iter()
                .position(|argument| argument == flag)
                .and_then(|index| args.get(index + 1))
                .cloned()
        };

        let mut settings = AppSettings::default();
        settings.llama_model_path = model.to_string_lossy().to_string();
        settings.host = "0.0.0.0".into();
        settings.api_key = "local-secret".into();
        let layout = test_layout(true);
        let (args, warnings) = build_args(&settings, &layout).expect("build args");
        assert_eq!(flag_value(&args, "--host").as_deref(), Some("0.0.0.0"));
        assert_eq!(flag_value(&args, "--api-key"), None);
        assert!(!args
            .iter()
            .any(|argument| argument.contains("local-secret")));
        assert_eq!(effective_api_key(&settings, &layout), "local-secret");
        assert!(warnings.is_empty(), "{warnings:?}");

        // Without a Local API key, a LAN address is reduced to loopback.
        settings.api_key.clear();
        let (args, warnings) = build_args(&settings, &layout).expect("build args");
        assert_eq!(flag_value(&args, "--host").as_deref(), Some("127.0.0.1"));
        assert_eq!(flag_value(&args, "--api-key"), None);
        assert!(warnings
            .iter()
            .any(|warning| warning.contains("Local API key")));

        // A build without LLAMA_API_KEY support cannot expose the LAN even with a key.
        settings.api_key = "local-secret".into();
        let mut no_key_support = test_layout(true);
        no_key_support.api_key = false;
        let (args, warnings) = build_args(&settings, &no_key_support).expect("build args");
        assert_eq!(flag_value(&args, "--host").as_deref(), Some("127.0.0.1"));
        assert_eq!(flag_value(&args, "--api-key"), None);
        assert!(warnings
            .iter()
            .any(|warning| warning.contains("--api-key")));
        assert_eq!(effective_api_key(&settings, &no_key_support), "");

        // A comma would make llama.cpp read several keys, so it is unusable.
        settings.api_key = "one,two".into();
        let (args, warnings) = build_args(&settings, &layout).expect("build args");
        assert_eq!(flag_value(&args, "--host").as_deref(), Some("127.0.0.1"));
        assert_eq!(flag_value(&args, "--api-key"), None);
        assert!(warnings.iter().any(|warning| warning.contains("comma")));
        assert_eq!(effective_api_key(&settings, &layout), "");
        settings.api_key = "local-secret".into();
        assert_eq!(effective_api_key(&settings, &layout), "local-secret");

        // Extra args cannot override the managed host, port or key.
        settings.host = "127.0.0.1".into();
        settings.llama_extra_args = "--host 0.0.0.0 --port=9999 --api-key injected --api-key-file file.keys --api-key-file=other.keys --threads 4".into();
        let (args, warnings) = build_args(&settings, &layout).expect("build args");
        assert_eq!(flag_value(&args, "--host").as_deref(), Some("127.0.0.1"));
        assert_eq!(flag_value(&args, "--port").as_deref(), Some("8081"));
        assert_eq!(flag_value(&args, "--api-key"), None);
        assert_eq!(flag_value(&args, "--threads").as_deref(), Some("4"));
        assert!(!args.iter().any(|argument| {
            argument.contains("local-secret")
                || argument == "9999"
                || argument == "injected"
                || argument == "file.keys"
                || argument == "other.keys"
        }));
        assert_eq!(effective_api_key(&settings, &layout), "local-secret");
        assert!(warnings.iter().any(|warning| warning.contains("ignored")));

        // Environment variables cannot add another key or override the bind.
        assert!(managed_engine_env("LLAMA_API_KEY"));
        assert!(managed_engine_env("llama_arg_api_key_file"));
        assert!(managed_engine_env("LLAMA_ARG_HOST"));
        assert!(managed_engine_env("LLAMA_ARG_PORT"));
        assert!(!managed_engine_env("JANAS_ATTN"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn probes_api_key_support_from_help() {
        let router = "usage: llama-server [options]\n  -m, --model FILE\n  --api-key KEY   API key (default: none)\n                  (env: LLAMA_API_KEY)\n";
        assert!(help_capabilities(router, Some(12_000)).api_key);
        // The flag alone cannot protect the LAN without the environment variable.
        let flag_only = "usage: llama-server [options]\n  --api-key KEY\n";
        assert!(!help_capabilities(flag_only, Some(12_000)).api_key);
        assert!(!help_capabilities("usage: llama-server [options]\n  --port PORT\n", Some(12_000)).api_key);
        assert!(!help_capabilities("", Some(12_000)).api_key);
        // A key file does not prove that `--api-key` itself is supported.
        let key_file_only = "usage: llama-server [options]\n  --api-key-file FNAME\n";
        assert!(!help_capabilities(key_file_only, Some(12_000)).api_key);
        let output = ProbeOutput {
            help_text: router.into(),
            build: Some(12_000),
            ..ProbeOutput::default()
        };
        let (layout, _) = layout_for(&output, &AppSettings::default());
        assert!(layout.api_key);
        let legacy = ProbeOutput {
            help_text: router.into(),
            build: Some(1_800),
            ..ProbeOutput::default()
        };
        assert!(layout_for(&legacy, &AppSettings::default()).0.api_key);
    }
}
