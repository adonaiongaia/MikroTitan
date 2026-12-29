//! Janas adapter.
//!
//! The original `EngineManager` still owns Janas's process, health promotion,
//! log parsing and SSE proxy. This runner gives that manager the same
//! `EngineRunner` surface as llama.cpp so both can live behind one supervisor.

use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Manager, Runtime};

use crate::{
    engine::EngineManager,
    error::{AppError, AppResult},
    settings::{self, AppSettings},
    util::{now_ms, truncate_line},
};

use super::{
    advertises, combine_warnings, managed_binary_path, pid_alive, process_counters, run_cli_probe,
    write_pidfile, ActiveEngineInfo, EngineKind, EngineLaunch, EngineProbe, EngineRunner,
    EngineSupervisor, EngineTelemetry, ProbeOutput,
};

pub struct JanasRunner {
    engine: Arc<EngineManager>,
}

impl JanasRunner {
    pub fn new(engine: Arc<EngineManager>) -> Self {
        Self { engine }
    }

    fn binary_candidate<R: Runtime>(app: &AppHandle<R>, settings: &AppSettings) -> AppResult<PathBuf> {
        let managed = managed_binary_path(app, EngineKind::Janas)?;
        if managed.is_file() {
            return Ok(managed);
        }
        settings::resolve_binary(&settings.engine_path).ok_or_else(|| AppError::BinaryNotFound {
            name: settings.engine_path.clone(),
        })
    }

    async fn probe_full<R: Runtime>(
        &self,
        app: &AppHandle<R>,
        settings: &AppSettings,
    ) -> AppResult<(ProbeOutput, JanasLayout, EngineProbe)> {
        let path = Self::binary_candidate(app, settings)?;
        let managed_bin = super::managed_bin_dir(app)?;
        let output = run_cli_probe(&path, Some(&managed_bin)).await?;
        let (layout, mut warnings) = janas_layout(&output);
        if output.version_line.is_none() {
            warnings.push(
                "Janas did not report a version; the launcher will use the native flag layout and keep unknown options out of the command."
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

    fn effective_settings<R: Runtime>(
        app: &AppHandle<R>,
        settings: &AppSettings,
        layout: &JanasLayout,
    ) -> (AppSettings, Option<String>) {
        let mut effective = settings.clone();
        if let Ok(managed) = managed_binary_path(app, EngineKind::Janas) {
            if managed.is_file() {
                effective.engine_path = managed.to_string_lossy().to_string();
            }
        }

        let Ok(mut extra) = shell_words::split(&settings.extra_args) else {
            // Let EngineManager return its normal, more precise parse error.
            return (effective, None);
        };
        let managed_removed = settings::strip_managed_engine_args(&mut extra);

        if layout.ctx_flag == "--ctx-size" && !has_flag(&extra, "--ctx-size") {
            extra.push("--ctx-size".into());
            extra.push(settings.ctx_size.clamp(512, 1_048_576).to_string());
        }
        // Concurrent batching slots. Extra arguments always win when they
        // already name `--parallel` (with either spelling).
        let parallel_slots = settings
            .parallel_slots
            .clamp(1, settings::MAX_PARALLEL_SLOTS);
        if parallel_slots > 1 && !has_flag(&extra, "--parallel") {
            extra.push("--parallel".into());
            extra.push(parallel_slots.to_string());
        }

        // Janas keeps its own files in `--cache-dir`: what it learns about
        // this machine and its models, the NPU graphs and the GPU's
        // self-check. The flag arrived in v2026.12.10 together with
        // JANAS_CACHE_DIR, so a build whose help does not list the flag still
        // gets the directory through the environment.
        let cache = settings.janas_cache_dir.trim();
        if !cache.is_empty() && !has_flag(&extra, "--cache-dir") {
            let path = settings::expand_home(cache)
                .to_string_lossy()
                .to_string();
            if layout.cache_dir {
                extra.push("--cache-dir".into());
                extra.push(path);
            } else if !effective
                .launch_env
                .iter()
                .any(|(name, _)| name == "JANAS_CACHE_DIR")
            {
                effective.launch_env.push(("JANAS_CACHE_DIR".into(), path));
            }
        }

        // `/metrics` is only served with `--monitor`; the telemetry monitor
        // reads the same counters the engine's own page shows.
        if layout.monitor && !has_flag(&extra, "--monitor") {
            extra.push("--monitor".into());
        }

        effective.extra_args = shell_words::join(&extra);
        let warning = managed_removed.then(|| {
            "Extra Janas arguments set --host, --port, --api-key or --api-key-file. The launcher owns those values, so they were ignored; change the Server address, port or Local API key in Settings instead."
                .to_string()
        });
        (effective, warning)
    }
}

/// True when the arguments already set `flag`, in either the `--flag value`
/// or the `--flag=value` spelling.
fn has_flag(arguments: &[String], flag: &str) -> bool {
    arguments.iter().any(|argument| {
        argument == flag
            || argument
                .strip_prefix(flag)
                .is_some_and(|rest| rest.starts_with('='))
    })
}

#[derive(Debug, Clone)]
struct JanasLayout {
    adapter: String,
    ctx_flag: &'static str,
    /// The build advertises `--cache-dir` (Janas v2026.12.10 and later).
    cache_dir: bool,
    /// The build advertises `--kv` and reads every JANAS_KV mode
    /// (Janas v2026.12.15 and later).
    kv_mode: bool,
    /// The build advertises `--monitor`, which also serves `/metrics`.
    monitor: bool,
    /// The build advertises `--calibrate` and the `/janas/calibration` routes.
    calibration: bool,
    /// The build advertises `JANAS_API_KEY` next to `--api-key`, so the
    /// launcher can pass the key without a command-line argument.
    api_key_env: bool,
}

fn janas_layout(output: &ProbeOutput) -> (JanasLayout, Vec<String>) {
    let help = output.help_text.as_str();
    let mut warnings = Vec::new();
    let ctx_flag = if advertises(help, "--ctx-size") {
        "--ctx-size"
    } else {
        "--ctx"
    };
    let cache_dir = advertises(help, "--cache-dir");
    let kv_mode = advertises(help, "--kv");
    let monitor = advertises(help, "--monitor");
    let calibration = advertises(help, "--calibrate");
    let api_key_env = advertises(help, "JANAS_API_KEY");

    if !help.trim().is_empty() && !advertises(help, "--cache") {
        warnings.push(
            "This Janas build did not advertise `--cache`; the expert-cache size setting may be ignored."
                .into(),
        );
    }

    (
        JanasLayout {
            adapter: "janas-server/native".into(),
            ctx_flag,
            cache_dir,
            kv_mode,
            monitor,
            calibration,
            api_key_env,
        },
        warnings,
    )
}

/// Newer Janas builds advertise `--kv` and parse all six modes from
/// `JANAS_KV`. An older build treats `JANAS_KV` as a bit count only, so warn
/// when a new mode needs an updated janas-server.
fn janas_kv_build_warning(layout: &JanasLayout, settings: &AppSettings) -> Option<String> {
    if layout.kv_mode {
        return None;
    }
    let mode = settings::normalize_janas_kv_cache(&settings.janas_kv_cache);
    matches!(mode.as_str(), "k8v4" | "fp16" | "bf16").then(|| {
        format!(
            "This Janas build predates the `--kv` option, so the {mode} KV cache mode needs a newer janas-server. Update the Janas tools from Setup and restart."
        )
    })
}

#[async_trait]
impl<R: Runtime> EngineRunner<R> for JanasRunner {
    async fn spawn_process(
        &self,
        app: &AppHandle<R>,
        settings: &AppSettings,
    ) -> AppResult<EngineLaunch> {
        let (_output, layout, mut probe) = self.probe_full(app, settings).await?;
        if let Some(warning) = janas_kv_build_warning(&layout, settings) {
            probe.warning = combine_warnings(probe.warning.take(), vec![warning]);
        }
        let (mut effective, extra_warning) = Self::effective_settings(app, settings, &layout);
        let hosts = effective.engine_hosts(layout.api_key_env);
        let mut warnings: Vec<String> = extra_warning.into_iter().collect();
        if let Some(warning) = hosts.warning.clone() {
            warnings.push(warning);
        }
        if !warnings.is_empty() {
            probe.warning = combine_warnings(probe.warning.take(), warnings);
        }
        // EngineManager does not probe the Janas build itself, so hand it the
        // bind address this probe approved and drop a key the build cannot
        // read from JANAS_API_KEY.
        effective.host = hosts.bind.clone();
        let api_key = if layout.api_key_env {
            effective.usable_engine_api_key().to_string()
        } else {
            effective.api_key.clear();
            String::new()
        };
        let context_window = effective.ctx_size.clamp(512, 1_048_576);
        let engine = self.engine.clone();
        let app_for_start = app.clone();
        let snapshot = tokio::task::spawn_blocking(move || engine.start(&app_for_start, &effective))
            .await
            .map_err(|err| {
                AppError::message(format!("The Janas start task could not complete: {err}"))
            })??;

        let pid = snapshot.pid.ok_or_else(|| {
            AppError::message(
                "janas-server reported a start but did not expose a process id. Check the engine log.",
            )
        })?;

        let mmproj_path = launch_mmproj_path(settings);
        let launch = EngineLaunch {
            kind: EngineKind::Janas,
            pid,
            host: hosts.connect,
            port: snapshot.port,
            model: settings.model_path.trim().to_string(),
            context_window,
            mmproj_path,
            started_at_ms: snapshot.started_at_ms.unwrap_or_else(now_ms),
            probe,
            metrics_enabled: layout.monitor,
            calibration_supported: layout.calibration,
            api_key,
            // Janas owns its own device selection; the GPU ladder is llama-only.
            fallbacks: Vec::new(),
            exit_rx: None,
            base_url: None,
        };
        write_pidfile(app, &launch);
        Ok(launch)
    }

    async fn kill_process(&self, app: &AppHandle<R>, _launch: &EngineLaunch) -> AppResult<()> {
        let engine = self.engine.clone();
        let app = app.clone();
        tokio::task::spawn_blocking(move || engine.stop(&app))
            .await
            .map_err(|err| {
                AppError::message(format!("The Janas stop task could not complete: {err}"))
            })?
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
        let api_key = launch.api_key.clone();
        let mut previous: Option<(Instant, u64, u64, u64)> = None;

        loop {
            if !pid_alive(launch.pid) {
                if let Some(supervisor) = supervisor_handle(app) {
                    let _ = supervisor.clear_if_pid(app, launch.pid, None).await;
                }
                return Ok(());
            }

            let now = Instant::now();
            let metrics = if launch.metrics_enabled {
                fetch_metrics(&client, &metrics_url, &api_key).await
            } else {
                JanasMetrics::default()
            };
            let (read_bytes, read_ops, rss_bytes) = process_counters(launch.pid);
            let (tokens_per_second, read_bytes_per_sec, read_ops_per_sec) =
                if let Some((at, last_predicted, last_read, last_ops)) = previous {
                    let seconds = now.duration_since(at).as_secs_f64().max(0.001);
                    (
                        metrics
                            .predicted_tokens
                            .saturating_sub(last_predicted) as f64
                            / seconds,
                        read_bytes.saturating_sub(last_read) as f64 / seconds,
                        read_ops.saturating_sub(last_ops) as f64 / seconds,
                    )
                } else {
                    (0.0, 0.0, 0.0)
                };
            previous = Some((now, metrics.predicted_tokens, read_bytes, read_ops));

            let _ = app.emit(
                "engine://telemetry",
                EngineTelemetry {
                    engine: EngineKind::Janas,
                    pid: Some(launch.pid),
                    tokens_per_second: round2(tokens_per_second),
                    prompt_tokens_total: metrics.prompt_tokens,
                    completion_tokens_total: metrics.predicted_tokens,
                    kv_cache_usage: 0.0,
                    read_bytes_per_sec: read_bytes_per_sec.round() as u64,
                    read_ops_per_sec: read_ops_per_sec.round() as u64,
                    rss_bytes,
                    replies_total: metrics.replies,
                    expert_cache_bytes: metrics.cache_bytes,
                    expert_cache_hit_ratio: metrics.hit_ratio,
                    expert_preload_done: metrics.preload_done,
                    expert_preload_total: metrics.preload_total,
                    gpu_tier_bytes: metrics.tier_bytes,
                    sampled_at_ms: now_ms(),
                },
            );

            tokio::time::sleep(Duration::from_millis(1_500)).await;
        }
    }
}

/// The subset of `GET /metrics` this app shows. Janas writes Prometheus text
/// with the `janas:` prefix once `--monitor` is set.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct JanasMetrics {
    replies: u64,
    prompt_tokens: u64,
    predicted_tokens: u64,
    cache_bytes: u64,
    hit_ratio: f64,
    preload_done: u64,
    preload_total: u64,
    tier_bytes: u64,
}

async fn fetch_metrics(
    client: &reqwest::Client,
    url: &str,
    api_key: &str,
) -> JanasMetrics {
    let mut request = client.get(url).timeout(Duration::from_secs(2));
    if !api_key.trim().is_empty() {
        request = request.bearer_auth(api_key.trim());
    }
    let Ok(response) = request.send().await else {
        return JanasMetrics::default();
    };
    if !response.status().is_success() {
        return JanasMetrics::default();
    }
    let Ok(text) = response.text().await else {
        return JanasMetrics::default();
    };
    parse_metrics(&text)
}

fn parse_metrics(text: &str) -> JanasMetrics {
    let mut metrics = JanasMetrics::default();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(name) = parts.next().and_then(|name| name.strip_prefix("janas:")) else {
            continue;
        };
        let Some(value) = parts.next().and_then(|value| value.parse::<f64>().ok()) else {
            continue;
        };
        let value = value.max(0.0);
        match name {
            "replies_total" => metrics.replies = value as u64,
            "prompt_tokens_total" => metrics.prompt_tokens = value as u64,
            "tokens_predicted_total" => metrics.predicted_tokens = value as u64,
            "expert_cache_bytes" => metrics.cache_bytes = value as u64,
            "expert_cache_hit_ratio" => metrics.hit_ratio = value.clamp(0.0, 1.0),
            "expert_preload_done" => metrics.preload_done = value as u64,
            "expert_preload_total" => metrics.preload_total = value as u64,
            "gpu_tier_bytes" => metrics.tier_bytes = value as u64,
            _ => {}
        }
    }
    metrics
}

fn round2(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

// ---------------------------------------------------------------------------
// Machine calibration
// ---------------------------------------------------------------------------

/// `GET /janas/calibration`, and the state returned by every action route.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct JanasCalibrationState {
    /// 0 never calibrated, 1 partly, 2 done.
    pub tuned: u8,
    pub running: bool,
    /// Progress of the running calibration, from 0 to 1.
    pub fraction: f64,
    pub seconds: f64,
    /// The pass being measured: replies, drafts, prompts or short turns.
    pub kind: Option<String>,
    pub devices: String,
    pub threads: i32,
    /// True while calibration waits for the expert cache to finish loading.
    pub loading: bool,
    /// True when the model may take tens of minutes to calibrate.
    pub long: bool,
    /// "same", "changed" or "unknown".
    pub hardware: String,
    /// What changed since the tuning profile was made, one change per line.
    pub changes: String,
    pub eco_cost: JanasCalibrationEcoCost,
    /// The last calibration failure, empty when there is none.
    pub error: String,
}

impl Default for JanasCalibrationState {
    fn default() -> Self {
        Self {
            tuned: 0,
            running: false,
            fraction: 0.0,
            seconds: 0.0,
            kind: None,
            devices: String::new(),
            threads: 0,
            loading: false,
            long: false,
            hardware: "unknown".into(),
            changes: String::new(),
            eco_cost: JanasCalibrationEcoCost::default(),
            error: String::new(),
        }
    }
}

/// Extra cost of running without the GPU, as fractions of the calibrated
/// speed. A negative value means the server did not measure it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct JanasCalibrationEcoCost {
    pub prompt: f64,
    pub reply: f64,
}

impl Default for JanasCalibrationEcoCost {
    fn default() -> Self {
        Self {
            prompt: -1.0,
            reply: -1.0,
        }
    }
}

/// One explicit calibration action. Nothing outside this enum reaches the
/// server's calibration routes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JanasCalibrationAction {
    Status,
    Start,
    Retune,
    Stop,
    Keep,
}

impl JanasCalibrationAction {
    fn method(self) -> &'static str {
        match self {
            Self::Status => "GET",
            Self::Start | Self::Retune | Self::Stop | Self::Keep => "POST",
        }
    }

    fn path(self) -> &'static str {
        match self {
            Self::Status | Self::Start => "",
            Self::Retune => "/retune",
            Self::Stop => "/stop",
            Self::Keep => "/keep",
        }
    }
}

fn calibration_error_text(body: &str) -> String {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(trimmed) {
        if let Some(message) = value
            .pointer("/error/message")
            .and_then(|message| message.as_str())
            .or_else(|| value.pointer("/error").and_then(|error| error.as_str()))
            .or_else(|| value.get("message").and_then(|message| message.as_str()))
        {
            return truncate_line(message.trim(), 300);
        }
    }
    truncate_line(trimmed, 300)
}

fn calibration_http_error(status: reqwest::StatusCode, body: &str) -> AppError {
    if status == reqwest::StatusCode::NOT_FOUND {
        return AppError::message(
            "This Janas build does not provide the calibration routes. Update the Janas tools in Setup and restart Janas.",
        );
    }
    if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
        return AppError::message(
            "Janas refused the calibration request. Restart Janas so the server uses the app's current API key.",
        );
    }
    let detail = calibration_error_text(body);
    if detail.is_empty() {
        AppError::message(format!("Janas calibration failed (HTTP {status})."))
    } else {
        AppError::message(format!(
            "Janas calibration failed (HTTP {status}): {detail}"
        ))
    }
}

fn parse_calibration_state(body: &str) -> AppResult<JanasCalibrationState> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Err(AppError::message(
            "Janas returned an empty calibration status.",
        ));
    }
    let mut state: JanasCalibrationState = serde_json::from_str(trimmed).map_err(|err| {
        AppError::message(format!(
            "Janas returned an unreadable calibration status: {err}"
        ))
    })?;
    state.tuned = state.tuned.min(2);
    state.fraction = if state.fraction.is_finite() {
        state.fraction.clamp(0.0, 1.0)
    } else {
        0.0
    };
    state.seconds = if state.seconds.is_finite() {
        state.seconds.max(0.0)
    } else {
        0.0
    };
    state.threads = state.threads.max(0);
    Ok(state)
}

/// Send one request to the active janas-server. The app never calls this on
/// startup; the UI calls it from an explicit calibration button or its poll.
pub async fn request_calibration(
    host: &str,
    port: u16,
    api_key: &str,
    action: JanasCalibrationAction,
) -> AppResult<JanasCalibrationState> {
    let url = format!("http://{host}:{port}/janas/calibration{}", action.path());
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(2))
        .timeout(Duration::from_secs(6))
        .no_proxy()
        .build()
        .map_err(|err| {
            AppError::message(format!("Could not prepare the calibration request: {err}"))
        })?;
    let mut request = if action.method() == "GET" {
        client.get(&url)
    } else {
        client.post(&url)
    };
    if !api_key.trim().is_empty() {
        request = request.bearer_auth(api_key.trim());
    }
    let response = request.send().await.map_err(|err| {
        AppError::message(format!(
            "Could not reach janas-server for calibration: {err}"
        ))
    })?;
    let status = response.status();
    let body = response.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(calibration_http_error(status, &body));
    }
    parse_calibration_state(&body)
}

/// Report the `.vision.jns` Janas will discover beside the selected model.
/// This is only for UI state, the delete guard and the image guard; Janas has
/// no `--mmproj` flag and finds the sidecar itself.
fn launch_mmproj_path(settings: &AppSettings) -> Option<String> {
    crate::jns::vision_sidecar_discovery(std::path::Path::new(settings.model_path.trim()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_the_longest_vision_prefix_without_a_projector_flag() {
        let root = std::env::temp_dir().join(format!(
            "janas-launch-vision-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let main = root.join("qwen3.5-9b-q4km.jns");
        let short = root.join("qwen.vision.jns");
        let long = root.join("qwen3.5-9b-q4km.vision.jns");
        crate::jns::write_test_jns(&main, "qwen35", 1024, 24, None).unwrap();
        crate::jns::write_test_jns(&short, "qwen3vl_vision", 1024, 24, Some(1024)).unwrap();
        crate::jns::write_test_jns(&long, "qwen3vl_vision", 1024, 24, Some(1024)).unwrap();
        let mut settings = AppSettings::default();
        settings.model_path = main.to_string_lossy().to_string();
        assert_eq!(
            launch_mmproj_path(&settings),
            Some(long.to_string_lossy().to_string())
        );
        let _ = std::fs::remove_dir_all(&root);

        let mut missing = AppSettings::default();
        missing.model_path = main.to_string_lossy().to_string();
        assert!(launch_mmproj_path(&missing).is_none());
    }

    #[test]
    fn parses_prometheus_counters_with_the_janas_prefix() {
        let text = "# HELP janas:replies_total Replies\n# TYPE janas:replies_total counter\njanas:replies_total 7\njanas:prompt_tokens_total 1200\njanas:tokens_predicted_total 340\njanas:expert_cache_bytes 8589934592\njanas:expert_cache_hit_ratio 0.9375\njanas:expert_preload_done 900\njanas:expert_preload_total 1000\njanas:gpu_tier_bytes 1073741824\n# a comment\nllama:prompt_tokens_total 99\n";
        let metrics = parse_metrics(text);
        assert_eq!(metrics.replies, 7);
        assert_eq!(metrics.prompt_tokens, 1_200);
        assert_eq!(metrics.predicted_tokens, 340);
        assert_eq!(metrics.cache_bytes, 8_589_934_592);
        assert!((metrics.hit_ratio - 0.9375).abs() < f64::EPSILON);
        assert_eq!(metrics.preload_done, 900);
        assert_eq!(metrics.preload_total, 1_000);
        assert_eq!(metrics.tier_bytes, 1_073_741_824);
    }

    #[test]
    fn an_empty_or_foreign_metrics_body_is_zeroed() {
        assert_eq!(parse_metrics(""), JanasMetrics::default());
        assert_eq!(
            parse_metrics("llama:prompt_tokens_total 5\njanas:unknown 4\n"),
            JanasMetrics::default()
        );
    }

    #[test]
    fn only_flags_the_build_lists_are_used() {
        let native = ProbeOutput {
            help_text: "--ctx-size --cache-dir --kv --monitor --calibrate --cache --api-key KEY (also JANAS_API_KEY)".into(),
            ..ProbeOutput::default()
        };
        let (layout, warnings) = janas_layout(&native);
        assert!(layout.cache_dir);
        assert!(layout.kv_mode);
        assert!(layout.monitor);
        assert!(layout.calibration);
        assert!(layout.api_key_env);
        assert!(warnings.is_empty());

        let legacy = ProbeOutput {
            help_text: "--ctx --cache --api-key KEY".into(),
            ..ProbeOutput::default()
        };
        let (layout, _) = janas_layout(&legacy);
        assert_eq!(layout.ctx_flag, "--ctx");
        assert!(!layout.cache_dir);
        assert!(!layout.kv_mode);
        assert!(!layout.monitor);
        assert!(!layout.calibration);
        assert!(!layout.api_key_env);
    }

    #[test]
    fn new_kv_modes_warn_on_a_build_without_the_kv_flag() {
        let mut settings = AppSettings::default();
        let legacy = janas_layout(&ProbeOutput {
            help_text: "--ctx --cache".into(),
            ..ProbeOutput::default()
        })
        .0;
        let current = janas_layout(&ProbeOutput {
            help_text: "--ctx --cache --kv".into(),
            ..ProbeOutput::default()
        })
        .0;
        for mode in ["k8v4", "fp16", "bf16"] {
            settings.janas_kv_cache = mode.into();
            let warning = janas_kv_build_warning(&legacy, &settings).expect("warning");
            assert!(warning.contains(mode), "{warning}");
            assert!(janas_kv_build_warning(&current, &settings).is_none());
        }
        for mode in ["auto", "8", "16"] {
            settings.janas_kv_cache = mode.into();
            assert!(janas_kv_build_warning(&legacy, &settings).is_none());
        }
    }

    #[test]
    fn extra_arguments_win_over_the_adapter() {
        let arguments = vec![
            "--cache-dir=/models/cache".to_string(),
            "--monitor".to_string(),
            "--ctx-size".to_string(),
        ];
        assert!(has_flag(&arguments, "--cache-dir"));
        assert!(has_flag(&arguments, "--monitor"));
        assert!(has_flag(&arguments, "--ctx-size"));
        assert!(!has_flag(&arguments, "--cache"));
    }

    #[test]
    fn calibration_actions_use_the_documented_routes() {
        assert_eq!(JanasCalibrationAction::Status.method(), "GET");
        assert_eq!(JanasCalibrationAction::Status.path(), "");
        for action in [
            JanasCalibrationAction::Start,
            JanasCalibrationAction::Retune,
            JanasCalibrationAction::Stop,
            JanasCalibrationAction::Keep,
        ] {
            assert_eq!(action.method(), "POST");
        }
        assert_eq!(JanasCalibrationAction::Start.path(), "");
        assert_eq!(JanasCalibrationAction::Retune.path(), "/retune");
        assert_eq!(JanasCalibrationAction::Stop.path(), "/stop");
        assert_eq!(JanasCalibrationAction::Keep.path(), "/keep");
    }

    #[test]
    fn calibration_state_parses_server_json_and_clamps_ranges() {
        let full = parse_calibration_state(
            r#"{
                "tuned": 2,
                "running": true,
                "fraction": 0.625,
                "seconds": 91.5,
                "kind": "drafts",
                "devices": "CPU + GPU",
                "threads": 12,
                "loading": true,
                "long": false,
                "hardware": "changed",
                "changes": "gpu: driver 1 -> 2",
                "eco_cost": {"prompt": 0.25, "reply": 0.1},
                "error": "none"
            }"#,
        )
        .expect("valid calibration state");
        assert_eq!(full.tuned, 2);
        assert!(full.running);
        assert!(full.loading);
        assert_eq!(full.kind.as_deref(), Some("drafts"));
        assert_eq!(full.devices, "CPU + GPU");
        assert_eq!(full.threads, 12);
        assert_eq!(full.hardware, "changed");
        assert_eq!(full.changes, "gpu: driver 1 -> 2");
        assert_eq!(full.eco_cost.prompt, 0.25);
        assert_eq!(full.eco_cost.reply, 0.1);

        let minimal = parse_calibration_state(
            r#"{"tuned": 9, "fraction": 2.5, "seconds": -4, "threads": -1}"#,
        )
        .expect("minimal calibration state");
        assert_eq!(minimal.tuned, 2);
        assert_eq!(minimal.fraction, 1.0);
        assert_eq!(minimal.seconds, 0.0);
        assert_eq!(minimal.threads, 0);
        assert_eq!(minimal.hardware, "unknown");
        assert_eq!(minimal.eco_cost.prompt, -1.0);
        assert_eq!(minimal.eco_cost.reply, -1.0);
        assert!(parse_calibration_state("  ").is_err());
        assert!(parse_calibration_state("not json").is_err());
    }

    #[test]
    fn calibration_http_errors_are_actionable() {
        let old = calibration_http_error(reqwest::StatusCode::NOT_FOUND, "");
        assert!(old.to_string().contains("calibration routes"));
        let auth = calibration_http_error(reqwest::StatusCode::UNAUTHORIZED, "");
        assert!(auth.to_string().contains("Restart Janas"));
        let server = calibration_http_error(
            reqwest::StatusCode::INTERNAL_SERVER_ERROR,
            r#"{"error":{"message":"the model is busy"}}"#,
        );
        assert!(server.to_string().contains("the model is busy"));
        assert_eq!(
            calibration_error_text(r#"{"message": "plain message"}"#),
            "plain message"
        );
        assert_eq!(calibration_error_text("plain body"), "plain body");
    }
}

fn supervisor_handle<R: Runtime>(app: &AppHandle<R>) -> Option<Arc<EngineSupervisor<R>>> {
    app.try_state::<Arc<EngineSupervisor<R>>>()
        .map(|state| state.inner().clone())
}

// Keep the public type reachable from this module's docs and tests.
#[allow(dead_code)]
fn active_from_probe(launch: &EngineLaunch) -> ActiveEngineInfo {
    ActiveEngineInfo::from(launch)
}
