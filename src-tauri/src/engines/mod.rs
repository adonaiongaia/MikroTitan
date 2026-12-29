//! Dual-engine orchestration.
//!
//! Janas remains the studio's original engine. llama.cpp is added as a second,
//! runtime-downloaded engine. Both are driven through the same [`EngineRunner`]
//! trait so the UI only has to ask for a target engine, never for a process.
//!
//! Binaries never live in the AppImage mount. They are resolved from
//! `app_local_data_dir()/bin`, which is writable even when the AppImage itself
//! is mounted read-only under `/tmp/.mount_*`.

use std::{
    fs,
    path::{Path, PathBuf},
    process::Stdio,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, RwLock,
    },
    time::Duration,
};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Manager, Runtime};
use tokio::{
    io::{AsyncBufReadExt, BufReader},
    sync::{watch, Mutex},
};

use crate::{
    engine::{EngineLog, EngineManager, EngineSnapshot, EngineStatus},
    error::{AppError, AppResult},
    settings::AppSettings,
    util::{now_ms, truncate_line},
};

pub mod binary;
pub mod janas;
pub mod llama;
pub mod remote;

const ENGINE_PID_FILE: &str = "engine.pid";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineKind {
    Janas,
    Llama,
    /// OpenAI-compatible endpoint reached over LAN/Tailscale/SSH tunnel or a
    /// cloud provider. It is a link, not a local child process.
    Remote,
}

impl EngineKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Janas => "Janas",
            Self::Llama => "llama.cpp",
            Self::Remote => "Remote",
        }
    }

    pub fn storage_name(self) -> &'static str {
        match self {
            Self::Janas => "janas",
            Self::Llama => "llama",
            Self::Remote => "remote",
        }
    }

    pub fn binary_stem(self) -> &'static str {
        match self {
            Self::Janas => "janas-server",
            Self::Llama => "llama-server",
            Self::Remote => "remote",
        }
    }

    pub fn binary_name(self) -> String {
        if cfg!(windows) {
            format!("{}.exe", self.binary_stem())
        } else {
            self.binary_stem().to_string()
        }
    }

    pub fn parse_public(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "janas" | "janas-server" | "janas_server" => Some(Self::Janas),
            "llama" | "llama.cpp" | "llamacpp" | "llama-server" | "llama_server" => {
                Some(Self::Llama)
            }
            "remote" | "remote-link" | "remote_link" | "link" => Some(Self::Remote),
            _ => None,
        }
    }
}

/// Public, serializable result of probing an engine binary.
#[derive(Debug, Clone, Serialize, Default)]
pub struct EngineProbe {
    pub version: Option<String>,
    pub build: Option<u64>,
    pub adapter: String,
    pub warning: Option<String>,
}

/// One running engine. The supervisor owns exactly one of these.
#[derive(Clone)]
pub struct EngineLaunch {
    pub kind: EngineKind,
    pub pid: u32,
    pub host: String,
    pub port: u16,
    pub model: String,
    /// Context the child was actually launched with, not the editable setting.
    pub context_window: u32,
    /// Projector the child was actually launched with, if any. The UI compares
    /// it with the setting so a projector bound after launch is not mistaken
    /// for one llama.cpp already loaded.
    pub mmproj_path: Option<String>,
    pub started_at_ms: u64,
    pub probe: EngineProbe,
    /// True when the binary can expose Prometheus metrics and the adapter
    /// enabled them. Janas needs `--monitor` for its `/metrics` route.
    pub metrics_enabled: bool,
    /// True when the build advertises Janas's calibration surface. The app
    /// still starts calibration only when the user asks for it.
    pub calibration_supported: bool,
    /// The key this launch passed to the engine through its environment
    /// variable. Chat, agent runs, the gateway's upstream requests and private
    /// engine probes authenticate with this launch key, not the saved setting:
    /// changing the saved Local API key applies to the next launch and must
    /// not break a running engine. It is never serialized, logged or published.
    pub api_key: String,
    /// Fallback rungs still available for this process. The supervisor walks
    /// them only when the child exits before `/health` answers, so a binary
    /// that cannot host a GPU KV cache never leaves the app with a dead
    /// engine. Empty means this launch is already the safest rung.
    pub fallbacks: Vec<FallbackStep>,
    /// Resolves when the child has been reaped. `None` for Janas, whose
    /// lifecycle is owned by the existing `EngineManager`.
    pub exit_rx: Option<watch::Receiver<Option<i32>>>,
    /// Canonical remote base URL for a Remote Link launch. `None` for local
    /// engines. Never contains credentials.
    pub base_url: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ActiveEngineInfo {
    pub kind: EngineKind,
    pub pid: u32,
    pub host: String,
    pub port: u16,
    pub model: String,
    /// Context allocated by the running child. The UI budgets against this so
    /// editing the setting without restarting cannot overrun the server.
    pub context_window: u32,
    /// The projector the running child was started with, if any.
    pub mmproj_path: Option<String>,
    pub version: Option<String>,
    pub adapter: String,
    pub warning: Option<String>,
    pub started_at_ms: u64,
    /// True when the running build advertises Janas calibration routes.
    pub calibration_supported: bool,
    /// Normalized remote base URL when the active engine is Remote Link.
    #[serde(default)]
    pub base_url: Option<String>,
}

impl From<&EngineLaunch> for ActiveEngineInfo {
    fn from(launch: &EngineLaunch) -> Self {
        Self {
            kind: launch.kind,
            pid: launch.pid,
            host: launch.host.clone(),
            port: launch.port,
            model: launch.model.clone(),
            context_window: launch.context_window,
            mmproj_path: launch.mmproj_path.clone(),
            version: launch.probe.version.clone(),
            adapter: launch.probe.adapter.clone(),
            warning: launch.probe.warning.clone(),
            started_at_ms: launch.started_at_ms,
            calibration_supported: launch.calibration_supported,
            base_url: launch.base_url.clone(),
        }
    }
}

/// Build the chat proxy settings for the active child. The proxy authenticates
/// with the key the child was launched with: editing the saved Local API key
/// applies on the next launch and must not break a running engine's chat.
pub fn active_chat_config(
    saved: &AppSettings,
    active: &ActiveEngineInfo,
    launch_key: &str,
) -> AppSettings {
    let mut config = saved.clone();
    config.host = active.host.clone();
    config.port = active.port;
    config.ctx_size = active.context_window;
    config.llama_ctx_size = active.context_window;
    config.model_path = active.model.clone();
    config.api_key = launch_key.to_string();
    if active.kind == EngineKind::Remote {
        let profile = saved.active_remote_profile();
        let base_url = active
            .base_url
            .clone()
            .or_else(|| profile.map(|item| item.base_url.clone()))
            .unwrap_or_default();
        config.remote_endpoint = Some(remote::RemoteRuntime {
            profile_id: profile.map(|item| item.id.clone()).unwrap_or_default(),
            profile_name: profile.map(|item| item.name.clone()).unwrap_or_default(),
            base_url,
            api_key: launch_key.to_string(),
            headers: profile
                .map(|item| {
                    remote::runtime_from_profile(item)
                        .map(|runtime| runtime.headers)
                        .unwrap_or_default()
                })
                .unwrap_or_default(),
            tls_insecure_skip_verify: profile
                .map(|item| item.tls_insecure_skip_verify)
                .unwrap_or(false),
        });
    } else {
        config.remote_endpoint = None;
    }
    config
}

#[derive(Debug, Clone, Serialize)]
pub struct EngineTelemetry {
    pub engine: EngineKind,
    pub pid: Option<u32>,
    pub tokens_per_second: f64,
    pub prompt_tokens_total: u64,
    pub completion_tokens_total: u64,
    pub kv_cache_usage: f64,
    pub read_bytes_per_sec: u64,
    pub read_ops_per_sec: u64,
    pub rss_bytes: u64,
    /// Replies the engine has finished (`janas:replies_total`).
    pub replies_total: u64,
    /// Bytes in the expert cache's slots (`janas:expert_cache_bytes`).
    pub expert_cache_bytes: u64,
    /// Share of expert lookups found in memory, 0 to 1.
    pub expert_cache_hit_ratio: f64,
    /// Experts the background preload has loaded and the number it means to.
    pub expert_preload_done: u64,
    pub expert_preload_total: u64,
    /// Bytes of the card's own memory holding experts.
    pub gpu_tier_bytes: u64,
    pub sampled_at_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdapterWarningEvent {
    pub engine: EngineKind,
    pub message: String,
    pub version: Option<String>,
    pub adapter: String,
    /// Why the warning was raised. Older UI builds can ignore this and keep
    /// rendering `message` alone.
    pub kind: WarningKind,
    /// Set when this warning describes a GPU fallback rung.
    pub step: Option<FallbackStep>,
    /// The newly installed version that failed its first real launch.
    pub failed_version: Option<String>,
    /// The version the automatic rollback restored.
    pub restored_version: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WarningKind {
    /// The adapter chose a safer flag layout before launching.
    Adapter,
    /// A runtime crash moved the launch one rung down the GPU ladder.
    Fallback,
    /// An unverified update crashed and the previous binary was restored.
    AutoRollback,
}

/// One rung of the GPU launch ladder. `spawn_process` reports the rungs that
/// are still untried; the supervisor re-launches with the first one when the
/// child dies before it is ready.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FallbackStep {
    /// Keep the weights on the GPU and move the KV cache to system RAM.
    HostKv,
    /// Give up on offload and run the whole model on the CPU.
    Cpu,
}

impl FallbackStep {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::HostKv => "host-kv",
            Self::Cpu => "cpu",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::HostKv => "host KV split (-nkvo)",
            Self::Cpu => "full CPU (--device none)",
        }
    }

    /// The one flag that gets the user back to the previous behaviour.
    pub fn override_hint(self) -> &'static str {
        match self {
            Self::HostKv => {
                "Add `-kvo` to Extra llama arguments to force GPU KV offload (sliding-window and hybrid models abort), or `--device` to pin a specific device."
            }
            Self::Cpu => {
                "Add `--device` to Extra llama arguments to pin a specific device."
            }
        }
    }
}

#[async_trait]
pub trait EngineRunner<R: Runtime>: Send + Sync {
    /// Start the engine and begin forwarding stdout/stderr.
    async fn spawn_process(
        &self,
        app: &AppHandle<R>,
        settings: &AppSettings,
    ) -> AppResult<EngineLaunch>;

    /// Stop the process tree. Implementations are idempotent.
    async fn kill_process(&self, app: &AppHandle<R>, launch: &EngineLaunch) -> AppResult<()>;

    /// Publish live counters until the process exits.
    async fn monitor_telemetry(&self, app: &AppHandle<R>, launch: EngineLaunch) -> AppResult<()>;
}

struct ActiveEngine {
    info: ActiveEngineInfo,
    launch: EngineLaunch,
    /// Flipped by the health probe. A child that exits before this is a
    /// startup failure, not a normal stop.
    ready: Arc<AtomicBool>,
    /// The settings this launch used. A retry must reproduce the same model,
    /// port and flags even if the user edits the form in between.
    settings: AppSettings,
}

pub struct EngineSupervisor<R: Runtime = tauri::Wry> {
    active: Mutex<Option<ActiveEngine>>,
    /// Serializes switches. It is deliberately held across process shutdown
    /// and launch so two engines can never overlap.
    switch_lock: Mutex<()>,
    snapshot: RwLock<EngineSnapshot>,
    preferred: RwLock<EngineKind>,
    janas: Arc<EngineManager>,
    janas_runner: Arc<dyn EngineRunner<R>>,
    llama_runner: Arc<dyn EngineRunner<R>>,
    remote_runner: Arc<remote::RemoteRunner>,
}

impl EngineSupervisor<tauri::Wry> {
    pub fn new(janas: Arc<EngineManager>) -> Self {
        let snapshot = janas.snapshot();
        Self {
            active: Mutex::new(None),
            switch_lock: Mutex::new(()),
            snapshot: RwLock::new(snapshot),
            preferred: RwLock::new(EngineKind::Janas),
            janas_runner: Arc::new(janas::JanasRunner::new(janas.clone())),
            llama_runner: Arc::new(llama::LlamaRunner::new()),
            remote_runner: Arc::new(remote::RemoteRunner::new()),
            janas,
        }
    }
}

#[cfg(test)]
impl EngineSupervisor<tauri::test::MockRuntime> {
    pub fn new_mock(janas: Arc<EngineManager>) -> Self {
        let snapshot = janas.snapshot();
        Self {
            active: Mutex::new(None),
            switch_lock: Mutex::new(()),
            snapshot: RwLock::new(snapshot),
            preferred: RwLock::new(EngineKind::Llama),
            janas_runner: Arc::new(janas::JanasRunner::new(janas.clone())),
            llama_runner: Arc::new(llama::LlamaRunner::new()),
            remote_runner: Arc::new(remote::RemoteRunner::new()),
            janas,
        }
    }
}

impl<R: Runtime> EngineSupervisor<R> {
    pub fn preferred_kind(&self) -> EngineKind {
        *self
            .preferred
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn set_preferred(&self, kind: EngineKind) {
        if let Ok(mut guard) = self.preferred.write() {
            *guard = kind;
        }
    }

    pub async fn active_info(&self) -> Option<ActiveEngineInfo> {
        self.active
            .lock()
            .await
            .as_ref()
            .map(|active| active.info.clone())
    }

    /// Active engine metadata together with the API key its process was
    /// launched with, read under one lock so a switch cannot mix the two.
    pub async fn active_connection(&self) -> Option<(ActiveEngineInfo, String)> {
        let active = self.active.lock().await;
        active
            .as_ref()
            .map(|active| (active.info.clone(), active.launch.api_key.clone()))
    }

    /// Runtime details of the active Remote Link, including custom headers and
    /// the TLS setting. `None` for local engines and for a stopped link.
    pub fn active_remote(&self) -> Option<remote::RemoteRuntime> {
        self.remote_runner.runtime()
    }

    /// Clear the active Remote Link after its monitor or a chat stream sees a
    /// disconnect. Idempotent and safe when another engine is active.
    pub async fn notify_remote_disconnect(&self, app: &AppHandle<R>, detail: impl Into<String>) {
        let detail = detail.into();
        let mut guard = self.active.lock().await;
        let matches = guard
            .as_ref()
            .map(|active| active.info.kind == EngineKind::Remote)
            .unwrap_or(false);
        if !matches {
            self.remote_runner.clear();
            return;
        }
        let active = guard.take().expect("checked above");
        drop(guard);
        let _ = self.janas.cancel_all_streams();
        self.remote_runner.clear();
        remove_pidfile(app);
        self.publish_active(app, None);
        self.publish_snapshot(
            app,
            EngineSnapshot {
                status: EngineStatus::Disconnected,
                detail,
                pid: None,
                model: Some(active.info.model),
                port: active.info.port,
                started_at_ms: None,
            },
        );
    }

    /// The command layer uses this to refuse replacing a binary that is still
    /// mapped into a running process.
    pub async fn ensure_inactive(&self, kind: EngineKind) -> AppResult<()> {
        if let Some(active) = self.active_info().await {
            if active.kind == kind {
                if kind == EngineKind::Remote {
                    return Err(AppError::message(
                        "The Remote Link is still connected. Stop it before replacing a local engine binary.",
                    ));
                }
                return Err(AppError::message(format!(
                    "{} is still running (pid {}). Stop it before updating or rolling back its binary.",
                    kind.label(),
                    active.pid
                )));
            }
        }
        Ok(())
    }

    /// Proxy one explicit Janas calibration request to the active server.
    ///
    /// The server owns the measurement, its saved tuning profile and the
    /// hardware fingerprint. The key stays inside this launch record; only
    /// the request goes over loopback. Nothing here starts calibration on its
    /// own, and a running chat or agent turn blocks a new measurement.
    pub async fn janas_calibration(
        &self,
        action: janas::JanasCalibrationAction,
    ) -> AppResult<janas::JanasCalibrationState> {
        let (host, port, api_key) = {
            let active = self.active.lock().await;
            let Some(active) = active.as_ref() else {
                return Err(AppError::message(
                    "Start Janas with a model and wait for Ready before calibrating it.",
                ));
            };
            if active.info.kind != EngineKind::Janas {
                return Err(AppError::message(
                    "Calibration is available only while Janas is the active engine. Switch to Janas first.",
                ));
            }
            if !self.process_alive(active) {
                return Err(AppError::message(
                    "Janas is not running. Start it and wait for Ready before calibrating.",
                ));
            }
            (
                active.launch.host.clone(),
                active.launch.port,
                active.launch.api_key.clone(),
            )
        };
        if self.janas.snapshot().status != EngineStatus::Ready {
            return Err(AppError::message(
                "Janas is still loading the model. Wait for Ready before calibrating it.",
            ));
        }
        let starts = matches!(
            action,
            janas::JanasCalibrationAction::Start | janas::JanasCalibrationAction::Retune
        );
        if starts {
            if self.janas.calibration_active() {
                return Err(AppError::message(
                    "Janas calibration is already running. Wait for it to finish before starting another measurement.",
                ));
            }
            if self.janas.has_active_streams() || self.janas.active_chat_count() > 0 {
                return Err(AppError::message(
                    "A chat reply or agent run is still using Janas. Wait for it to finish before starting calibration.",
                ));
            }
            // Claim the gate before the HTTP request so a new chat cannot slip
            // in between the empty-registry check and the server starting.
            if !self.janas.try_begin_calibration() {
                return Err(AppError::message(
                    "A chat reply, agent run or another calibration is still using Janas. Wait for it to finish before starting calibration.",
                ));
            }
        }
        let result = janas::request_calibration(&host, port, &api_key, action).await;
        match &result {
            Ok(state) => self.janas.set_calibration_active(state.running),
            Err(_) if starts => self.janas.set_calibration_active(false),
            Err(_) => {}
        }
        result
    }

    pub async fn snapshot(&self) -> EngineSnapshot {
        let active = self.active.lock().await;
        if let Some(active) = active.as_ref() {
            if active.info.kind == EngineKind::Janas {
                return self.janas.snapshot();
            }
        }
        self.snapshot
            .read()
            .map(|guard| guard.clone())
            .unwrap_or_else(|poisoned| poisoned.into_inner().clone())
    }

    pub async fn switch(
        &self,
        app: &AppHandle<R>,
        settings: &AppSettings,
        target: Option<EngineKind>,
    ) -> AppResult<EngineSnapshot> {
        let _switch = self.switch_lock.lock().await;
        let previous = self.active.lock().await.take();

        if let Some(active) = previous {
            // Remote Link always re-handshakes on an explicit switch: the user
            // may have edited the active profile, URL or model in between.
            if target == Some(active.info.kind)
                && active.info.kind != EngineKind::Remote
                && self.process_alive(&active)
            {
                *self.active.lock().await = Some(active);
                return Ok(self.snapshot().await);
            }

            // Abort all chats before the old child dies so every stream ends
            // cleanly instead of waiting on a closed socket or a new engine.
            let _ = self.janas.cancel_all_streams();
            self.janas.set_calibration_active(false);
            let runner = self.runner(active.info.kind);
            let stop_result = runner.kill_process(app, &active.launch).await;
            if let Err(err) = stop_result {
                if pid_alive(active.launch.pid) {
                    let label = active.info.kind.label();
                    *self.active.lock().await = Some(active);
                    return Err(AppError::message(format!(
                        "Could not stop {label}. The other engine was not started because the hardware would stay locked: {err}"
                    )));
                }
            }
            remove_pidfile(app);
            self.publish_active(app, None);
        }

        if target.is_none() {
            let port = settings.port;
            let snapshot = EngineSnapshot {
                status: EngineStatus::Disconnected,
                detail: "Engine stopped".into(),
                pid: None,
                model: None,
                port,
                started_at_ms: None,
            };
            self.publish_snapshot(app, snapshot.clone());
            return Ok(snapshot);
        }

        let kind = target.expect("checked above");
        let runner = self.runner(kind);
        // `spawn_process` probes the binary and returns that probe with the
        // launch, so probing here as well would run --version, --help and
        // --list-devices twice on every engine start.
        let launch = match runner.spawn_process(app, settings).await {
            Ok(launch) => launch,
            Err(err) => {
                self.publish_start_failure(app, kind, settings, &err.to_string());
                return Err(err);
            }
        };

        if let Some(warning) = launch
            .probe
            .warning
            .as_deref()
            .filter(|text| !text.is_empty())
        {
            self.emit_adapter_warning(
                app,
                AdapterWarningEvent {
                    engine: kind,
                    message: warning.to_string(),
                    version: launch.probe.version.clone(),
                    adapter: launch.probe.adapter.clone(),
                    kind: WarningKind::Adapter,
                    step: None,
                    failed_version: None,
                    restored_version: None,
                },
            );
        }

        let info = ActiveEngineInfo::from(&launch);
        // A Remote Link handshake has already proved the endpoint during
        // `spawn_process`, so it becomes Ready immediately. Local engines still
        // start LoadingModel until `/health` answers.
        let remote_ready = kind == EngineKind::Remote;
        *self.active.lock().await = Some(ActiveEngine {
            info: info.clone(),
            launch: launch.clone(),
            ready: Arc::new(AtomicBool::new(remote_ready)),
            settings: settings.clone(),
        });
        self.set_preferred(kind);

        if !remote_ready {
            write_pidfile(app, &launch);
        }

        let detail = match kind {
            EngineKind::Janas => format!(
                "{} is reading the model on port {}",
                kind.label(),
                launch.port
            ),
            EngineKind::Llama => format!(
                "{} is loading the model on port {}",
                kind.label(),
                launch.port
            ),
            EngineKind::Remote => {
                let target = launch
                    .base_url
                    .clone()
                    .unwrap_or_else(|| format!("{}:{}", launch.host, launch.port));
                format!(
                    "{} link to {target} is ready with model {}",
                    kind.label(),
                    launch.model
                )
            }
        };
        let status = if remote_ready {
            EngineStatus::Ready
        } else {
            EngineStatus::LoadingModel
        };
        self.publish_snapshot(app, snapshot_from_launch(&launch, status, detail));
        self.publish_active(app, Some(info));

        // Only after the launch is published: a fast health response must not
        // be overwritten by the LoadingModel snapshot and strand the UI.
        if kind == EngineKind::Llama {
            llama::spawn_health_probe(
                app.clone(),
                launch.pid,
                launch.host.clone(),
                launch.port,
                launch.api_key.clone(),
            );
        }

        let runner_for_monitor = runner.clone();
        let app_for_monitor = app.clone();
        let launch_for_monitor = launch.clone();
        tauri::async_runtime::spawn(async move {
            if let Err(err) = runner_for_monitor
                .monitor_telemetry(&app_for_monitor, launch_for_monitor)
                .await
            {
                let _ = app_for_monitor.emit(
                    "engine://log",
                    EngineLog {
                        stream: "system".into(),
                        line: format!("Telemetry monitor stopped: {err}"),
                        timestamp_ms: now_ms(),
                    },
                );
            }
        });

        Ok(self.snapshot().await)
    }

    fn process_alive(&self, active: &ActiveEngine) -> bool {
        match active.info.kind {
            EngineKind::Janas => self.janas.is_running(),
            EngineKind::Llama => pid_alive(active.info.pid),
            EngineKind::Remote => self.remote_runner.is_connected(),
        }
    }

    fn runner(&self, kind: EngineKind) -> Arc<dyn EngineRunner<R>> {
        match kind {
            EngineKind::Janas => self.janas_runner.clone(),
            EngineKind::Llama => self.llama_runner.clone(),
            EngineKind::Remote => self.remote_runner.clone(),
        }
    }

    fn publish_start_failure(
        &self,
        app: &AppHandle<R>,
        kind: EngineKind,
        settings: &AppSettings,
        detail: &str,
    ) {
        let port = match kind {
            EngineKind::Janas => settings.port,
            EngineKind::Llama => settings.llama_port,
            EngineKind::Remote => settings
                .active_remote_profile()
                .and_then(|profile| reqwest::Url::parse(profile.base_url.trim()).ok())
                .and_then(|url| url.port_or_known_default())
                .unwrap_or(0),
        };
        let model = match kind {
            EngineKind::Janas => settings.model_display_name(),
            EngineKind::Llama => settings.llama_model_display_name(),
            EngineKind::Remote => settings
                .active_remote_profile()
                .and_then(|profile| profile.default_model.clone()),
        };
        self.publish_snapshot(
            app,
            EngineSnapshot {
                status: EngineStatus::Disconnected,
                detail: detail.to_string(),
                pid: None,
                model,
                port,
                started_at_ms: None,
            },
        );
        self.publish_active(app, None);
    }

    fn publish_snapshot(&self, app: &AppHandle<R>, snapshot: EngineSnapshot) {
        if let Ok(mut guard) = self.snapshot.write() {
            *guard = snapshot.clone();
        }
        let _ = app.emit("engine://status", snapshot);
    }

    fn publish_active(&self, app: &AppHandle<R>, info: Option<ActiveEngineInfo>) {
        let _ = app.emit("engine://active", info);
    }

    /// Returns true when this PID was the active llama engine and `Ready` was
    /// published. False means the switch has not published it yet (or another
    /// engine replaced it), so a readiness probe should keep waiting.
    pub async fn mark_llama_ready(&self, app: &AppHandle<R>, pid: u32) -> bool {
        let guard = self.active.lock().await;
        let Some(active) = guard.as_ref() else {
            return false;
        };
        if active.info.kind != EngineKind::Llama || active.info.pid != pid {
            return false;
        }
        let snapshot = snapshot_from_launch(
            &active.launch,
            EngineStatus::Ready,
            format!(
                "llama.cpp is ready on {}:{}",
                active.launch.host, active.launch.port
            ),
        );
        active.ready.store(true, Ordering::SeqCst);
        drop(guard);
        // The update just proved itself against a real model, so the crash-loop
        // watchdog must not roll it back on a later, unrelated exit.
        binary::clear_unverified_update(app, EngineKind::Llama);
        self.publish_snapshot(app, snapshot);
        true
    }

    pub async fn mark_llama_failed(&self, app: &AppHandle<R>, pid: u32, detail: impl Into<String>) {
        let mut guard = self.active.lock().await;
        let matches = guard
            .as_ref()
            .map(|active| active.info.kind == EngineKind::Llama && active.info.pid == pid)
            .unwrap_or(false);
        if !matches {
            return;
        }
        let active = guard.take().expect("checked above");
        drop(guard);
        self.publish_active(app, None);
        self.publish_snapshot(
            app,
            EngineSnapshot {
                status: EngineStatus::Disconnected,
                detail: detail.into(),
                pid: None,
                model: Some(active.info.model),
                port: active.info.port,
                started_at_ms: None,
            },
        );
    }

    /// Called by a child reaper. Returns true only if this PID was the active
    /// engine, which prevents an old reaper from clearing a newly started one.
    pub async fn clear_if_pid(&self, app: &AppHandle<R>, pid: u32, code: Option<i32>) -> bool {
        let mut guard = self.active.lock().await;
        let matches = guard
            .as_ref()
            .map(|active| active.info.pid == pid)
            .unwrap_or(false);
        if !matches {
            return false;
        }
        let active = guard.take().expect("checked above");
        drop(guard);

        remove_pidfile(app);

        // A startup crash is recoverable: an unverified update is rolled back,
        // and a GPU launch steps down the fallback ladder. Both paths publish
        // their own status, so returning early is what keeps a stale "exited"
        // snapshot from overwriting the replacement launch.
        if self.recover_llama(app, &active, code).await {
            return true;
        }

        self.publish_active(app, None);
        let detail = match code {
            Some(0) => format!("{} exited cleanly.", active.info.kind.label()),
            Some(code) => format!(
                "{} exited with code {code}. Check the engine log for details.",
                active.info.kind.label()
            ),
            None => format!(
                "{} exited unexpectedly. Check the engine log for details.",
                active.info.kind.label()
            ),
        };
        self.publish_snapshot(
            app,
            EngineSnapshot {
                status: EngineStatus::Disconnected,
                detail,
                pid: None,
                model: Some(active.info.model),
                port: active.info.port,
                started_at_ms: None,
            },
        );
        let _ = app.emit(
            "engine://exited",
            serde_json::json!({ "engine": active.info.kind, "pid": pid }),
        );
        true
    }

    /// Keep llama.cpp usable after it dies before `/health` ever answers.
    ///
    /// Two protections share this path:
    ///
    /// 1. The launch moves one rung down the GPU ladder first, so a build that
    ///    only fails on one GPU path can still prove itself.
    /// 2. Once no rung remains, a binary installed by an update that has never
    ///    reached `Ready` is treated as a regression and swapped back to `.bak`
    ///    once.
    ///
    /// Returns true when a replacement launch was started. Deliberately
    /// conservative: user-supplied flags and clean exits never trigger it.
    async fn recover_llama(
        &self,
        app: &AppHandle<R>,
        active: &ActiveEngine,
        code: Option<i32>,
    ) -> bool {
        if active.info.kind != EngineKind::Llama
            || active.ready.load(Ordering::SeqCst)
            || code == Some(0)
        {
            return false;
        }
        let exit = match code {
            Some(code) => format!("code {code}"),
            None => "a signal".to_string(),
        };
        let mut settings = active.settings.clone();
        let marker = binary::unverified_update(app, EngineKind::Llama);
        let backup = binary::has_rollback_backup(app, EngineKind::Llama);

        let has_fallback = !active.launch.fallbacks.is_empty();
        if should_auto_rollback(
            marker.is_some(),
            backup,
            &settings.llama_extra_args,
            has_fallback,
        ) {
            match binary::auto_rollback(app, EngineKind::Llama).await {
                Ok(result) => {
                    let failed = marker.and_then(|marker| marker.version);
                    let restored = result.version.clone();
                    settings.llama_launch_step = "auto".into();
                    let message = format!(
                        "The updated llama-server{} exited before it was ready ({exit}) and was rolled back automatically{}. Restarting with the previous build. Dismiss this warning once it is running, or install a different release in Settings → Automatic engine setup.",
                        failed
                            .as_deref()
                            .map(|version| format!(" ({version})"))
                            .unwrap_or_default(),
                        restored
                            .as_deref()
                            .map(|version| format!(" to {version}"))
                            .unwrap_or_default(),
                    );
                    self.emit_adapter_warning(
                        app,
                        AdapterWarningEvent {
                            engine: EngineKind::Llama,
                            message,
                            version: restored.clone(),
                            adapter: active.launch.probe.adapter.clone(),
                            kind: WarningKind::AutoRollback,
                            step: None,
                            failed_version: failed,
                            restored_version: restored,
                        },
                    );
                    return self
                        .switch(app, &settings, Some(EngineKind::Llama))
                        .await
                        .is_ok();
                }
                Err(err) => {
                    self.emit_adapter_warning(
                        app,
                        AdapterWarningEvent {
                            engine: EngineKind::Llama,
                            message: format!(
                                "The updated llama-server failed during startup ({exit}) but the automatic rollback did not complete: {err}. Reinstall a known-good release in Settings → Automatic engine setup."
                            ),
                            version: active.launch.probe.version.clone(),
                            adapter: active.launch.probe.adapter.clone(),
                            kind: WarningKind::AutoRollback,
                            step: None,
                            failed_version: marker.and_then(|marker| marker.version),
                            restored_version: None,
                        },
                    );
                }
            }
        }

        let Some(step) = active.launch.fallbacks.first().copied() else {
            return false;
        };
        settings.llama_launch_step = step.as_str().into();
        self.emit_adapter_warning(
            app,
            AdapterWarningEvent {
                engine: EngineKind::Llama,
                message: format!(
                    "The GPU launch of llama-server exited before it became ready ({exit}). Retrying with the {} fallback. {}",
                    step.label(),
                    step.override_hint()
                ),
                version: active.launch.probe.version.clone(),
                adapter: active.launch.probe.adapter.clone(),
                kind: WarningKind::Fallback,
                step: Some(step),
                failed_version: None,
                restored_version: None,
            },
        );
        self.switch(app, &settings, Some(EngineKind::Llama))
            .await
            .is_ok()
    }

    fn emit_adapter_warning(&self, app: &AppHandle<R>, event: AdapterWarningEvent) {
        let _ = app.emit("engine://adapter-warning", event);
    }

    pub async fn shutdown(&self, app: &AppHandle<R>) {
        let _switch = self.switch_lock.lock().await;
        let active = self.active.lock().await.take();
        if let Some(active) = active {
            let _ = self.janas.cancel_all_streams();
            self.janas.set_calibration_active(false);
            let runner = self.runner(active.info.kind);
            let _ = runner.kill_process(app, &active.launch).await;
            if pid_alive(active.launch.pid) {
                // The runner failed to stop it; do not leave the port held.
                signal_group(active.launch.pid, libc::SIGKILL);
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
            if pid_alive(active.launch.pid) {
                // Leave the pidfile so the next start retries the cleanup.
                return;
            }
        }
        remove_pidfile(app);
    }

    pub fn shutdown_blocking(&self, app: &AppHandle<R>) {
        let app = app.clone();
        let _ = tauri::async_runtime::block_on(async {
            tokio::time::timeout(Duration::from_secs(12), self.shutdown(&app)).await
        });
    }
}

/// An automatic rollback is only safe when the failing binary has never proved
/// itself, a previous build really exists to restore, no lower GPU fallback
/// rung is left to try, and the exit cannot be explained by flags the user
/// typed. A crash on a GPU build must first get the chance to run with the next
/// fallback; discarding the whole update on its first GPU launch throws away
/// builds that work on the CPU or host KV path. A crash caused by Extra llama
/// arguments must never discard the update silently.
fn should_auto_rollback(
    unverified_update: bool,
    has_backup: bool,
    extra_args: &str,
    has_fallback: bool,
) -> bool {
    unverified_update && has_backup && !has_fallback && extra_args.trim().is_empty()
}

fn snapshot_from_launch(
    launch: &EngineLaunch,
    status: EngineStatus,
    detail: impl Into<String>,
) -> EngineSnapshot {
    EngineSnapshot {
        status,
        detail: detail.into(),
        pid: if launch.kind == EngineKind::Remote {
            None
        } else {
            Some(launch.pid)
        },
        model: Some(launch.model.clone()),
        port: launch.port,
        started_at_ms: Some(launch.started_at_ms),
    }
}

/// Resolve the managed supervisor from an app handle, for background monitors
/// and chat streams that need to publish a clean `Disconnected` transition.
pub fn supervisor_handle<R: Runtime>(app: &AppHandle<R>) -> Option<Arc<EngineSupervisor<R>>> {
    app.try_state::<Arc<EngineSupervisor<R>>>()
        .map(|state| state.inner().clone())
}

// ---------------------------------------------------------------------------
// Managed paths
// ---------------------------------------------------------------------------

#[cfg(test)]
static TEST_BIN_DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// Point managed-path tests at a disposable directory instead of the real
/// application data directory. Production builds do not compile this.
#[cfg(test)]
pub fn set_test_bin_dir(path: PathBuf) {
    let _ = TEST_BIN_DIR.set(path);
}

/// The single writable root for engine binaries, backups, staging files and
/// the runtime pid file.
pub fn managed_bin_dir<R: Runtime>(app: &AppHandle<R>) -> AppResult<PathBuf> {
    #[cfg(test)]
    if let Some(dir) = TEST_BIN_DIR.get() {
        fs::create_dir_all(dir)
            .map_err(|err| io_error("Could not create the test engine bin directory", dir, err))?;
        return Ok(dir.clone());
    }

    let data = app.path().app_local_data_dir().map_err(|err| {
        AppError::message(format!(
            "Could not resolve the app's local data directory: {err}. On Linux this is normally ~/.local/share/dev.mikrotitan.studio."
        ))
    })?;
    let dir = data.join("bin");
    fs::create_dir_all(&dir)
        .map_err(|err| io_error("Could not create the engine bin directory", &dir, err))?;
    Ok(dir)
}

pub fn managed_binary_path<R: Runtime>(app: &AppHandle<R>, kind: EngineKind) -> AppResult<PathBuf> {
    Ok(managed_bin_dir(app)?.join(kind.binary_name()))
}

pub fn backup_path(target: &Path) -> PathBuf {
    let name = target
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| "engine".into());
    target.with_file_name(format!("{name}.bak"))
}

fn runtime_dir<R: Runtime>(app: &AppHandle<R>) -> AppResult<PathBuf> {
    let dir = managed_bin_dir(app)?.join(".runtime");
    fs::create_dir_all(&dir)
        .map_err(|err| io_error("Could not create the engine runtime directory", &dir, err))?;
    Ok(dir)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PidFile {
    kind: EngineKind,
    pid: u32,
    binary: String,
    started_at_ms: u64,
}

pub(crate) fn write_pidfile<R: Runtime>(app: &AppHandle<R>, launch: &EngineLaunch) {
    let Ok(dir) = runtime_dir(app) else {
        return;
    };
    let binary = managed_binary_path(app, launch.kind)
        .map(|path| path.to_string_lossy().to_string())
        .unwrap_or_default();
    let payload = PidFile {
        kind: launch.kind,
        pid: launch.pid,
        binary,
        started_at_ms: launch.started_at_ms,
    };
    let Ok(json) = serde_json::to_vec_pretty(&payload) else {
        return;
    };
    let path = dir.join(ENGINE_PID_FILE);
    let _ = fs::write(&path, json);
}

pub fn remove_pidfile<R: Runtime>(app: &AppHandle<R>) {
    if let Ok(dir) = runtime_dir(app) {
        let _ = fs::remove_file(dir.join(ENGINE_PID_FILE));
    }
}

/// Kill a process that survived a crash before the new process starts. It only
/// touches a PID when `/proc/<pid>/cmdline` still names the recorded engine
/// binary, so PID reuse cannot kill an unrelated program.
pub fn cleanup_stale_processes<R: Runtime>(app: &AppHandle<R>) -> AppResult<()> {
    let bin = managed_bin_dir(app)?;
    let runtime = runtime_dir(app)?;
    let pid_path = runtime.join(ENGINE_PID_FILE);

    if let Ok(raw) = fs::read_to_string(&pid_path) {
        let mut keep_pidfile = false;
        if let Ok(record) = serde_json::from_str::<PidFile>(&raw) {
            if record.pid > 1
                && pid_alive(record.pid)
                && process_matches(record.pid, &record.binary)
            {
                signal_group(record.pid, libc::SIGTERM);
                for _ in 0..10 {
                    if !pid_alive(record.pid) {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(150));
                }
                if pid_alive(record.pid) {
                    signal_group(record.pid, libc::SIGKILL);
                    for _ in 0..4 {
                        if !pid_alive(record.pid) {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(150));
                    }
                }
                // Keep the record when even SIGKILL did not stop it, so the
                // next launch retries instead of forgetting the port holder.
                keep_pidfile = pid_alive(record.pid);
            }
        }
        if !keep_pidfile {
            let _ = fs::remove_file(&pid_path);
        }
    }

    // A crash mid-install leaves a staging directory. Nothing else can be using
    // it during startup, so it is safe to discard.
    let staging = bin.join(".staging");
    if let Ok(entries) = fs::read_dir(&staging) {
        for entry in entries.flatten() {
            if entry.path().is_dir() {
                let _ = fs::remove_dir_all(entry.path());
            }
        }
    }

    Ok(())
}

#[cfg(target_os = "linux")]
fn process_matches(pid: u32, binary: &str) -> bool {
    let Ok(cmdline) = fs::read(format!("/proc/{pid}/cmdline")) else {
        return false;
    };
    let text = String::from_utf8_lossy(&cmdline);
    if text.is_empty() {
        return false;
    }
    let recorded = Path::new(binary);
    let Some(name) = recorded.file_name() else {
        return false;
    };
    text.contains(&*name.to_string_lossy()) || text.contains(binary)
}

#[cfg(not(target_os = "linux"))]
fn process_matches(_pid: u32, _binary: &str) -> bool {
    // PID reuse makes an unverified kill unsafe outside Linux's /proc. The
    // in-process reaper and normal exit path still stop engines correctly.
    false
}

// ---------------------------------------------------------------------------
// Process and telemetry helpers
// ---------------------------------------------------------------------------

pub fn pid_alive(pid: u32) -> bool {
    if pid <= 1 {
        return false;
    }
    #[cfg(unix)]
    {
        let result = unsafe { libc::kill(pid as i32, 0) };
        if result == 0 {
            return true;
        }
        std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }
    #[cfg(not(unix))]
    {
        // A conservative fallback: the reaper clears state on its own. Windows
        // support can be tightened with OpenProcess without changing callers.
        true
    }
}

pub fn signal_group(pid: u32, signal: libc::c_int) {
    if pid <= 1 {
        return;
    }
    #[cfg(unix)]
    unsafe {
        // New children are started with process_group(0), so their PGID
        // equals their PID and the whole tree is hit. Older Janas children
        // live in the app's own group, where `-pid` matches nothing: signal
        // the PID as well or those engines survive every kill attempt. Only
        // address the group when the PID really leads one, so an unrelated
        // group that happens to share the number is never hit.
        if libc::getpgid(pid as i32) == pid as i32 {
            libc::kill(-(pid as i32), signal);
        }
        libc::kill(pid as i32, signal);
    }
    #[cfg(not(unix))]
    {
        let _ = (pid, signal);
    }
}

#[cfg(all(test, unix))]
mod process_signal_tests {
    use super::*;

    /// The stale-engine reaper used to signal only `-pid`, which is a no-op
    /// for a child spawned in the app's process group. That left old Janas
    /// engines holding their port forever.
    #[test]
    fn signal_group_stops_a_child_that_is_not_a_group_leader() {
        let mut child = std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .expect("spawn sleep");
        let pid = child.id();
        let pgid = unsafe { libc::getpgid(pid as i32) };
        assert_ne!(pgid, pid as i32, "the test child must not lead a group");

        signal_group(pid, libc::SIGTERM);
        for _ in 0..80 {
            if child.try_wait().expect("wait for sleep").is_some() {
                return;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        let _ = child.kill();
        let _ = child.wait();
        panic!("signal_group left a non-group-leader child alive");
    }
}

pub async fn wait_for_exit(rx: &watch::Receiver<Option<i32>>, timeout: Duration) -> bool {
    let mut rx = rx.clone();
    if rx.borrow().is_some() {
        return true;
    }
    let wait = async {
        loop {
            if rx.changed().await.is_err() {
                return false;
            }
            if rx.borrow().is_some() {
                return true;
            }
        }
    };
    tokio::time::timeout(timeout, wait).await.unwrap_or(false)
}

pub fn spawn_log_reader<R, S>(app: AppHandle<R>, stream: S, stream_name: &'static str)
where
    R: Runtime,
    S: tokio::io::AsyncRead + Unpin + Send + 'static,
{
    tauri::async_runtime::spawn(async move {
        let mut lines = BufReader::new(stream).lines();
        loop {
            match lines.next_line().await {
                Ok(Some(line)) => {
                    let _ = app.emit(
                        "engine://log",
                        EngineLog {
                            stream: stream_name.into(),
                            line: truncate_line(&line, 4_000),
                            timestamp_ms: now_ms(),
                        },
                    );
                }
                Ok(None) => break,
                Err(_) => break,
            }
        }
    });
}

#[cfg(target_os = "linux")]
pub fn process_counters(pid: u32) -> (u64, u64, u64) {
    let (read_bytes, read_ops) = fs::read_to_string(format!("/proc/{pid}/io"))
        .ok()
        .map(|raw| {
            let mut bytes = 0;
            let mut ops = 0;
            for line in raw.lines() {
                if let Some(value) = line.strip_prefix("read_bytes:") {
                    bytes = value.trim().parse().unwrap_or(0);
                } else if let Some(value) = line.strip_prefix("syscr:") {
                    ops = value.trim().parse().unwrap_or(0);
                }
            }
            (bytes, ops)
        })
        .unwrap_or((0, 0));

    let rss_bytes = fs::read_to_string(format!("/proc/{pid}/statm"))
        .ok()
        .and_then(|raw| {
            raw.split_whitespace()
                .nth(1)
                .and_then(|value| value.parse::<u64>().ok())
        })
        .map(|pages| pages.saturating_mul(4_096))
        .unwrap_or(0);

    (read_bytes, read_ops, rss_bytes)
}

#[cfg(not(target_os = "linux"))]
pub fn process_counters(_pid: u32) -> (u64, u64, u64) {
    (0, 0, 0)
}

pub async fn run_cli_probe(binary: &Path, lib_dir: Option<&Path>) -> AppResult<ProbeOutput> {
    let (version_text, version_code) = run_flag(binary, "--version", lib_dir).await?;
    let (help_text, _help_code) = match run_flag(binary, "--help", lib_dir).await {
        Ok(value) => value,
        Err(_) => (String::new(), None),
    };

    if version_code == Some(127) {
        return Err(shared_library_error(binary, lib_dir));
    }

    let build = parse_build(&version_text).or_else(|| parse_build(&help_text));
    let version_line = first_version_line(&version_text)
        .or_else(|| first_version_line(&help_text))
        .map(|line| truncate_line(&line, 180));

    // `--list-devices` is the only reliable way to see which backend the build
    // will really use: a universal archive can ship CUDA, ROCm and Vulkan
    // plugins while only one of them has a usable device. It exits in tens of
    // milliseconds without loading a model, and builds that do not advertise
    // the flag are skipped.
    let devices = if advertises(&help_text, "--list-devices") {
        match run_flag(binary, "--list-devices", lib_dir).await {
            Ok((text, _)) => text,
            Err(_) => String::new(),
        }
    } else {
        String::new()
    };

    Ok(ProbeOutput {
        version_line,
        build,
        help_text,
        devices,
    })
}

#[derive(Debug, Clone, Default)]
pub struct ProbeOutput {
    pub version_line: Option<String>,
    pub build: Option<u64>,
    pub help_text: String,
    /// Output of `--list-devices`; empty when the build does not support it.
    pub devices: String,
}

async fn run_flag(
    binary: &Path,
    flag: &str,
    lib_dir: Option<&Path>,
) -> AppResult<(String, Option<i32>)> {
    let mut command = tokio::process::Command::new(binary);
    command
        .arg(flag)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    apply_library_path(&mut command, lib_dir);

    let output = tokio::time::timeout(Duration::from_secs(6), command.output())
        .await
        .map_err(|_| {
            AppError::message(format!(
                "{} {flag} did not finish within 6 seconds. The binary may be waiting for a model or a missing library.",
                binary.display()
            ))
        })?
        .map_err(|err| probe_spawn_error(binary, lib_dir, err))?;

    let mut text = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !stderr.trim().is_empty() {
        if !text.trim().is_empty() {
            text.push('\n');
        }
        text.push_str(&stderr);
    }
    Ok((text, output.status.code()))
}

#[cfg(target_os = "linux")]
pub(crate) fn apply_library_path(command: &mut tokio::process::Command, lib_dir: Option<&Path>) {
    let Some(lib_dir) = lib_dir else {
        return;
    };
    let mut paths = vec![lib_dir.to_path_buf()];
    if let Some(existing) = std::env::var_os("LD_LIBRARY_PATH") {
        paths.extend(std::env::split_paths(&existing));
    }
    if let Ok(joined) = std::env::join_paths(paths) {
        command.env("LD_LIBRARY_PATH", joined);
    }
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn apply_library_path(_command: &mut tokio::process::Command, _lib_dir: Option<&Path>) {}

pub(crate) fn probe_spawn_error(
    binary: &Path,
    lib_dir: Option<&Path>,
    err: std::io::Error,
) -> AppError {
    match err.kind() {
        std::io::ErrorKind::NotFound => shared_library_error(binary, lib_dir),
        std::io::ErrorKind::PermissionDenied => AppError::message(format!(
            "{} is not executable. Run `chmod 755 {}` or reinstall the binary from Settings.",
            binary.display(),
            binary.display()
        )),
        _ if err.raw_os_error() == Some(8) => AppError::message(format!(
            "{} was built for a different CPU architecture. Download the release that matches this machine.",
            binary.display()
        )),
        _ => AppError::message(format!(
            "Could not execute {}: {err}. Keep the release's shared libraries beside the binary in the managed bin folder.",
            binary.display()
        )),
    }
}

fn shared_library_error(binary: &Path, lib_dir: Option<&Path>) -> AppError {
    let dir = lib_dir
        .map(|path| path.display().to_string())
        .unwrap_or_else(|| "the managed bin folder".into());
    AppError::message(format!(
        "{} could not be executed because a runtime library is missing. llama.cpp release archives include libllama*/libggml* files; keep them in {dir} next to the binary, then retry.",
        binary.display()
    ))
}

pub fn parse_build(text: &str) -> Option<u64> {
    for line in text.lines() {
        let lower = line.to_ascii_lowercase();
        for marker in ["version:", "build:", "version ", "build "] {
            if let Some(index) = lower.find(marker) {
                let rest = &line[index + marker.len()..];
                if let Some(value) = first_digit_run(rest) {
                    return Some(value);
                }
            }
        }
    }
    for token in text.split(|character: char| !character.is_ascii_alphanumeric()) {
        if let Some(digits) = token.strip_prefix('b') {
            if digits.len() >= 3 && digits.chars().all(|character| character.is_ascii_digit()) {
                if let Ok(value) = digits.parse::<u64>() {
                    return Some(value);
                }
            }
        }
    }
    None
}

fn first_digit_run(text: &str) -> Option<u64> {
    let start = text.find(|character: char| character.is_ascii_digit())?;
    let digits: String = text[start..]
        .chars()
        .take_while(|character| character.is_ascii_digit())
        .collect();
    if digits.len() < 3 {
        return None;
    }
    digits.parse().ok()
}

fn first_version_line(text: &str) -> Option<String> {
    let candidate = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .find(|line| {
            let lower = line.to_ascii_lowercase();
            lower.contains("version") || lower.contains("build")
        })
        .or_else(|| text.lines().map(str::trim).find(|line| !line.is_empty()))?;
    Some(candidate.to_string())
}

/// True when `help` advertises an exact flag token. Substring checks are too
/// loose: `-c` appears inside `--cache-type-k` and would otherwise select the
/// wrong context flag.
/// True when a probe's `--list-devices` output names any accelerator. A build
/// that lists no device can only run on the CPU.
pub(crate) fn reports_gpu_device(devices: &str) -> bool {
    devices.lines().any(|line| {
        let line = line.to_ascii_lowercase();
        [
            "vulkan", "cuda", "rocm", "metal", "mtl", "sycl", "opencl", "gpu",
        ]
        .iter()
        .any(|backend| line.contains(backend))
    })
}

/// True when a probe's `--list-devices` output names a Vulkan device.
pub(crate) fn reports_vulkan(devices: &str) -> bool {
    devices
        .lines()
        .any(|line| line.to_ascii_lowercase().contains("vulkan"))
}

pub(crate) fn advertises(help: &str, flag: &str) -> bool {
    help.split(|character: char| {
        character.is_whitespace()
            || matches!(character, ',' | '[' | ']' | '|' | '(' | ')' | '{' | '}')
    })
    .any(|token| token == flag)
}

pub fn combine_warnings(base: Option<String>, extra: Vec<String>) -> Option<String> {
    let mut all = Vec::new();
    if let Some(base) = base.filter(|text| !text.trim().is_empty()) {
        all.push(base);
    }
    all.extend(extra.into_iter().filter(|text| !text.trim().is_empty()));
    if all.is_empty() {
        None
    } else {
        Some(truncate_line(&all.join(" "), 420))
    }
}

pub fn io_error(action: &str, path: &Path, err: std::io::Error) -> AppError {
    match err.kind() {
        std::io::ErrorKind::NotFound => AppError::message(format!(
            "{action}: {} was not found. Create the folder or reinstall the binary from Settings.",
            path.display()
        )),
        std::io::ErrorKind::PermissionDenied => AppError::message(format!(
            "{action}: permission denied for {}. Check the owner and mode (chmod 755) in the managed bin folder.",
            path.display()
        )),
        _ => AppError::message(format!("{action}: {}: {err}", path.display())),
    }
}

#[cfg(test)]
mod hardening_tests {
    use super::*;

    #[test]
    fn auto_rollback_needs_an_unverified_update_a_backup_no_fallback_and_no_user_flags() {
        assert!(should_auto_rollback(true, true, "", false));
        assert!(should_auto_rollback(true, true, "   ", false));
        // No update on probation, or nothing to restore.
        assert!(!should_auto_rollback(false, true, "", false));
        assert!(!should_auto_rollback(true, false, "", false));
        // A remaining GPU fallback rung gets a chance before the update is undone.
        assert!(!should_auto_rollback(true, true, "", true));
        // Flags the user typed could explain the crash on their own.
        assert!(!should_auto_rollback(true, true, "-nkvo", false));
    }

    #[test]
    fn cpu_fallback_hint_does_not_recommend_the_host_kv_rung_again() {
        let hint = FallbackStep::Cpu.override_hint();
        assert!(!hint.contains("-nkvo"));
        assert!(hint.contains("--device"));
    }

    #[test]
    fn hardening_payloads_keep_their_wire_names() {
        assert_eq!(
            serde_json::to_string(&FallbackStep::HostKv).unwrap(),
            "\"host-kv\""
        );
        assert_eq!(
            serde_json::to_string(&FallbackStep::Cpu).unwrap(),
            "\"cpu\""
        );
        assert_eq!(
            serde_json::to_string(&WarningKind::AutoRollback).unwrap(),
            "\"auto-rollback\""
        );
        assert_eq!(
            serde_json::to_string(&WarningKind::Adapter).unwrap(),
            "\"adapter\""
        );
    }

    #[tokio::test]
    async fn active_connection_and_chat_config_use_the_launch_key() {
        let supervisor = EngineSupervisor::new_mock(Arc::new(EngineManager::new(8080)));
        let launch = EngineLaunch {
            kind: EngineKind::Llama,
            pid: 42,
            host: "127.0.0.1".into(),
            port: 8081,
            model: "/models/test.gguf".into(),
            context_window: 4096,
            mmproj_path: None,
            started_at_ms: 0,
            probe: EngineProbe::default(),
            metrics_enabled: false,
            calibration_supported: false,
            api_key: "launch-key".into(),
            fallbacks: Vec::new(),
            exit_rx: None,
            base_url: None,
        };
        let info = ActiveEngineInfo::from(&launch);
        *supervisor.active.lock().await = Some(ActiveEngine {
            info: info.clone(),
            launch,
            ready: Arc::new(AtomicBool::new(true)),
            settings: AppSettings::default(),
        });

        let (active, key) = supervisor.active_connection().await.expect("active engine");
        assert_eq!(active.pid, 42);
        assert_eq!(key, "launch-key");

        let mut saved = AppSettings::default();
        saved.api_key = "new-saved-key".into();
        let config = active_chat_config(&saved, &active, &key);
        assert_eq!(config.api_key, "launch-key");
        assert_eq!(config.host, "127.0.0.1");
        assert_eq!(config.port, 8081);
        assert_eq!(config.ctx_size, 4096);
        assert_eq!(config.llama_ctx_size, 4096);
        assert_eq!(config.model_path, "/models/test.gguf");
    }

    #[tokio::test]
    async fn switching_engines_aborts_every_active_stream() {
        let manager = Arc::new(EngineManager::new(8080));
        let first = manager.register_test_stream("req-a", "chat-a");
        let second = manager.register_test_stream("req-b", "chat-b");
        let supervisor = EngineSupervisor::new_mock(manager.clone());
        let launch = EngineLaunch {
            kind: EngineKind::Remote,
            pid: 0,
            host: "127.0.0.1".into(),
            port: 8080,
            model: "remote-model".into(),
            context_window: 4096,
            mmproj_path: None,
            started_at_ms: 0,
            probe: EngineProbe::default(),
            metrics_enabled: false,
            calibration_supported: false,
            api_key: String::new(),
            fallbacks: Vec::new(),
            exit_rx: None,
            base_url: None,
        };
        let info = ActiveEngineInfo::from(&launch);
        *supervisor.active.lock().await = Some(ActiveEngine {
            info,
            launch,
            ready: Arc::new(AtomicBool::new(true)),
            settings: AppSettings::default(),
        });

        let app = tauri::test::mock_app();
        // No remote profile is configured, so the switch fails after the old
        // engine has been stopped. Every active stream must already be aborted.
        let result = supervisor
            .switch(app.handle(), &AppSettings::default(), Some(EngineKind::Remote))
            .await;
        assert!(first.load(Ordering::Relaxed));
        assert!(second.load(Ordering::Relaxed));
        assert_eq!(manager.active_stream_count(), 2);
        assert!(result.is_err());
    }
}
