//! Automatic engine provisioning.
//!
//! The app ships no engine or converter binaries and its read-only AppImage
//! mount can never be used for installs. This module runs once in the
//! background at startup, detects the host, resolves the matching release
//! assets, and places the tools in `app_local_data_dir()/bin`.
//!
//! The managed layout is deliberately the same as the one used by
//! [`crate::engines::binary`]:
//!
//! ```text
//! bin/
//!   llama-server
//!   janas-server
//!   janas-chat
//!   *.so / *.dylib / *.dll
//!   .staging/<uuid>/
//! ```
//!
//! `llama-server` goes through the existing verified installer, which performs
//! extraction guards, an executable probe and one-step rollback. Janas release
//! archives contain several executables, so the Janas path extracts once and
//! installs each requested tool atomically with the same path-safety checks.

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, RwLock,
    },
    time::{Duration, Instant},
};

use serde::{de::DeserializeOwned, Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Manager, State};
use tokio::sync::Mutex;
use uuid::Uuid;

use crate::{
    error::{AppError, AppResult},
    settings::{self, SettingsStore},
    util::{now_ms, truncate_line},
};

use crate::engines::{
    binary::{self, BinaryManager},
    managed_bin_dir, managed_binary_path, reports_gpu_device, run_cli_probe, EngineKind,
    EngineSupervisor,
};

pub const SETUP_STATUS_EVENT: &str = "setup://status";
// The project moved from ggerganov/llama.cpp to its current canonical owner.
// Using the canonical path avoids an API redirect on every release check.
const LLAMA_REPO: &str = "ggml-org/llama.cpp";
const JANAS_REPO: &str = "prabanta-dev/janas";
const GITHUB_API: &str = "https://api.github.com";
const RELEASE_LIST_LIMIT: usize = 30;

/// The last llama.cpp release this app was tested against. Automatic setup
/// installs it by default so onboarding does not depend on whatever daily tag
/// upstream published an hour ago. Settings → Automatic engine setup can opt
/// into "latest" per user.
pub const KNOWN_GOOD_LLAMA_TAG: &str = "b12236";

/// Optional, community-maintained escape hatch. It is fetched with a short
/// timeout and ignored entirely when it is missing, so an offline start or a
/// 404 behaves exactly like a release without it.
const COMPAT_MANIFEST_URL: &str =
    "https://raw.githubusercontent.com/adonaiongaia/MikroTitan/main/compat.json";
const COMPAT_TIMEOUT: Duration = Duration::from_secs(3);

/// Set from `compat.json`'s `vulkan_broken_above_build` and read by the llama
/// adapter, so a fixed upstream build can be re-enabled without an app update.
static VULKAN_KV_OFFLOAD_LIMIT: AtomicU64 =
    AtomicU64::new(crate::engines::llama::LAST_GOOD_VULKAN_KV_OFFLOAD_BUILD);

pub fn vulkan_kv_offload_limit() -> u64 {
    VULKAN_KV_OFFLOAD_LIMIT.load(Ordering::Relaxed)
}

/// Set from `compat.json`'s `vulkan_fixed_in_build` and read by the llama
/// adapter, so a build that fixes the scheduler abort can use Vulkan again.
static VULKAN_KV_FIXED_IN_BUILD: AtomicU64 =
    AtomicU64::new(crate::engines::llama::VULKAN_KV_FIXED_IN_BUILD);

pub fn vulkan_kv_fixed_in_build() -> u64 {
    VULKAN_KV_FIXED_IN_BUILD.load(Ordering::Relaxed)
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SetupStatus {
    #[default]
    Idle,
    Running,
    Ready,
    Degraded,
    Failed,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComponentStatus {
    #[default]
    Pending,
    Present,
    Installed,
    Skipped,
    Failed,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GpuInfo {
    pub vendor: String,
    pub backend: String,
    pub name: String,
    pub cuda_version: Option<String>,
    /// True for an integrated GPU that shares system RAM with the CPU.
    #[serde(default)]
    pub integrated: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PlatformProfile {
    pub os: String,
    pub arch: String,
    pub cpu_avx2: bool,
    pub apple_silicon: bool,
    pub gpus: Vec<GpuInfo>,
    pub preferred_backend: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReleaseChoice {
    pub repo: String,
    pub requested_tag: String,
    pub tag: String,
    pub asset: String,
    pub download_url: String,
    pub fallback: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProvisionedBinary {
    pub name: String,
    pub status: ComponentStatus,
    pub path: Option<String>,
    pub version: Option<String>,
    pub source: Option<String>,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SetupReport {
    pub status: SetupStatus,
    pub message: String,
    pub started_at_ms: Option<u64>,
    pub finished_at_ms: Option<u64>,
    pub platform: Option<PlatformProfile>,
    pub cache_dir: Option<String>,
    pub llama_release: Option<ReleaseChoice>,
    pub janas_release: Option<ReleaseChoice>,
    pub binaries: Vec<ProvisionedBinary>,
    pub warnings: Vec<String>,
    /// "baseline" (pinned KNOWN_GOOD_LLAMA_TAG) or "latest" (upstream HEAD).
    pub llama_update_channel: String,
    /// True when a `compat.json` manifest was fetched and applied this run.
    pub compat_applied: bool,
    /// A manifest-recommended tag that overrides [KNOWN_GOOD_LLAMA_TAG].
    pub compat_recommended_tag: Option<String>,
    /// Tags the manifest marks as broken.
    pub blocked_llama_tags: Vec<String>,
    /// Broken tags that automatic resolution actually skipped.
    pub skipped_llama_tags: Vec<String>,
    /// The tag the baseline channel asked for (manifest override or KNOWN_GOOD).
    pub llama_baseline_tag: String,
    /// Last llama.cpp build whose Vulkan KV offload is trusted.
    pub vulkan_kv_offload_limit: u64,
}

impl Default for SetupReport {
    fn default() -> Self {
        Self {
            status: SetupStatus::Idle,
            message: "Engine setup has not run yet.".into(),
            started_at_ms: None,
            finished_at_ms: None,
            platform: None,
            cache_dir: None,
            llama_release: None,
            janas_release: None,
            binaries: Vec::new(),
            warnings: Vec::new(),
            llama_update_channel: "baseline".into(),
            compat_applied: false,
            compat_recommended_tag: None,
            blocked_llama_tags: Vec::new(),
            skipped_llama_tags: Vec::new(),
            llama_baseline_tag: KNOWN_GOOD_LLAMA_TAG.into(),
            vulkan_kv_offload_limit: vulkan_kv_offload_limit(),
        }
    }
}

/// Shared startup state. The mutex serializes startup provisioning and a manual
/// retry so two downloads cannot race over the same managed files.
pub struct Provisioner {
    report: RwLock<SetupReport>,
    gate: Mutex<()>,
}

impl Provisioner {
    pub fn new() -> Self {
        Self {
            report: RwLock::new(SetupReport::default()),
            gate: Mutex::new(()),
        }
    }

    pub fn report(&self) -> SetupReport {
        self.report
            .read()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }

    fn publish(&self, app: &AppHandle, report: SetupReport) {
        if let Ok(mut guard) = self.report.write() {
            *guard = report.clone();
        }
        let _ = app.emit(SETUP_STATUS_EVENT, report);
    }

    /// Detect the host and install whichever managed tools are missing. Network
    /// failures are represented in the report; they never prevent the app from
    /// starting with the tools already installed in its managed bin folder.
    pub async fn run(
        &self,
        app: &AppHandle,
        manager: Arc<BinaryManager>,
        supervisor: Arc<EngineSupervisor>,
        force: bool,
    ) -> SetupReport {
        let _gate = self.gate.lock().await;
        let started = now_ms();
        let mut report = SetupReport {
            status: SetupStatus::Running,
            message: "Detecting hardware and checking managed engine binaries…".into(),
            started_at_ms: Some(started),
            ..SetupReport::default()
        };
        self.publish(app, report.clone());

        let platform = match tokio::task::spawn_blocking(detect_platform).await {
            Ok(profile) => profile,
            Err(err) => {
                report
                    .warnings
                    .push(format!("Hardware detection task failed: {err}"));
                PlatformProfile {
                    os: normalize_os(env::consts::OS),
                    arch: normalize_arch(env::consts::ARCH),
                    preferred_backend: "cpu".into(),
                    ..PlatformProfile::default()
                }
            }
        };
        report.platform = Some(platform.clone());

        match tokio::task::spawn_blocking(ensure_janas_cache).await {
            Ok(Ok(path)) => report.cache_dir = Some(path.to_string_lossy().to_string()),
            Ok(Err(err)) => report.warnings.push(format!(
                "Could not prepare the Janas cache directory: {err}"
            )),
            Err(err) => report
                .warnings
                .push(format!("Janas cache task failed: {err}")),
        }

        // The pinned baseline is resolved before any download starts, so the
        // report always says which tag the channel asked for even when the
        // network (or a manifest block) forces a different release.
        let channel = llama_update_channel(app);
        let rules = fetch_compat_rules().await;
        apply_compat_rules(&rules);
        report.llama_update_channel = channel.clone();
        report.compat_applied = rules.source_available;
        report.compat_recommended_tag = rules.recommended_tag.clone();
        report.blocked_llama_tags = rules.blocked_tags.clone();
        report.llama_baseline_tag = rules
            .recommended_tag
            .clone()
            .unwrap_or_else(|| KNOWN_GOOD_LLAMA_TAG.to_string());
        report.vulkan_kv_offload_limit = vulkan_kv_offload_limit();

        let (llama, llama_release) = provision_llama(
            app,
            manager,
            supervisor.clone(),
            &platform,
            force,
            &mut report.warnings,
            &channel,
            &rules,
            &mut report.skipped_llama_tags,
        )
        .await;
        report.llama_release = llama_release;
        report.binaries.push(llama);

        let (janas_binaries, janas_release) =
            provision_janas(app, supervisor, &platform, force, &mut report.warnings).await;
        report.janas_release = janas_release;
        report.binaries.extend(janas_binaries);

        report.finished_at_ms = Some(now_ms());
        report.status = overall_status(&report.binaries);
        report.message = match report.status {
            SetupStatus::Ready => "Managed engines are ready.".into(),
            SetupStatus::Degraded => {
                "One managed engine could not be provisioned; tools already in the managed bin folder remain usable.".into()
            }
            SetupStatus::Failed => {
                "Managed engine provisioning failed. Tools already in the managed bin folder remain usable.".into()
            }
            SetupStatus::Idle | SetupStatus::Running => "Engine setup is still running.".into(),
        };
        self.publish(app, report.clone());
        report
    }
}

fn overall_status(binaries: &[ProvisionedBinary]) -> SetupStatus {
    let failed = binaries
        .iter()
        .filter(|binary| binary.status == ComponentStatus::Failed)
        .count();
    if failed == 0 {
        return SetupStatus::Ready;
    }
    if failed == binaries.len() {
        SetupStatus::Failed
    } else {
        SetupStatus::Degraded
    }
}

fn llama_update_channel(app: &AppHandle) -> String {
    app.try_state::<Arc<SettingsStore>>()
        .map(|store| settings::normalize_llama_update_channel(&store.get().llama_update_channel))
        .unwrap_or_else(|| "baseline".into())
}

/// A GPU archive whose install failed its startup check. Setup remembers it so
/// a driver-only host does not download the same unusable build on every
/// launch; a new release or an explicit retry tries again.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
struct GpuFallbackMarker {
    asset: String,
    at_ms: u64,
}

fn gpu_fallback_path(bin: &Path) -> PathBuf {
    bin.join(".runtime").join("llama-gpu-fallback.json")
}

fn read_gpu_fallback(bin: &Path) -> Option<GpuFallbackMarker> {
    let raw = fs::read_to_string(gpu_fallback_path(bin)).ok()?;
    serde_json::from_str(&raw).ok()
}

/// A remembered GPU failure skips the download only while a managed binary is
/// still installed. If the binary was deleted, the marker is stale and setup
/// must be free to try the GPU build again rather than installing only a CPU
/// fallback.
fn skips_remembered_gpu_failure(
    existing: bool,
    force: bool,
    candidate: &AssetCandidate,
    marker: Option<&GpuFallbackMarker>,
) -> bool {
    existing
        && !force
        && candidate.backend != "cpu"
        && marker.is_some_and(|marker| marker.asset == candidate.asset.name)
}

fn write_gpu_fallback(bin: &Path, asset: &str) {
    let path = gpu_fallback_path(bin);
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let marker = GpuFallbackMarker {
        asset: asset.to_string(),
        at_ms: now_ms(),
    };
    if let Ok(json) = serde_json::to_vec_pretty(&marker) {
        let _ = fs::write(path, json);
    }
}

fn clear_gpu_fallback(bin: &Path) {
    let _ = fs::remove_file(gpu_fallback_path(bin));
}

#[allow(clippy::too_many_arguments)]
async fn provision_llama(
    app: &AppHandle,
    manager: Arc<BinaryManager>,
    supervisor: Arc<EngineSupervisor>,
    profile: &PlatformProfile,
    force: bool,
    warnings: &mut Vec<String>,
    channel: &str,
    rules: &CompatRules,
    skipped: &mut Vec<String>,
) -> (ProvisionedBinary, Option<ReleaseChoice>) {
    let path = match managed_binary_path(app, EngineKind::Llama) {
        Ok(path) => path,
        Err(err) => return (failed_llama(err.to_string()), None),
    };
    let bin = match managed_bin_dir(app) {
        Ok(bin) => bin,
        Err(err) => return (failed_llama(err.to_string()), None),
    };
    let existing = path.is_file();
    let library_cleanup = if existing {
        let bin_for_cleanup = bin.clone();
        match tokio::task::spawn_blocking(move || {
            binary::reconcile_runtime_libraries(&bin_for_cleanup, EngineKind::Llama)
        })
        .await
        {
            Ok(Ok(cleanup)) => cleanup,
            Ok(Err(err)) => {
                warnings.push(format!("Could not clean stale llama.cpp libraries: {err}"));
                binary::LibraryCleanup::default()
            }
            Err(err) => {
                warnings.push(format!("The llama.cpp library cleanup task failed: {err}"));
                binary::LibraryCleanup::default()
            }
        }
    } else {
        binary::LibraryCleanup::default()
    };
    if library_cleanup.removed > 0 {
        warnings.push(format!(
            "Removed {} stale llama.cpp libraries from the managed bin folder.",
            library_cleanup.removed
        ));
    }
    let existing_probe = if existing {
        run_cli_probe(&path, Some(&bin))
            .await
            .ok()
            .filter(probe_is_usable)
    } else {
        None
    };

    let resolution = resolve_llama_release(profile, channel, rules).await;
    if let Ok(value) = &resolution {
        for tag in &value.skipped {
            if !skipped.contains(tag) {
                skipped.push(tag.clone());
            }
        }
    }

    // A GPU host can be running a working CPU-only build. That passes every
    // health check, so the "already installed" shortcut would keep every token
    // on the CPU forever. Replace it with the accelerator build once; a GPU
    // archive that already failed is remembered so setup does not download the
    // same unusable build on every launch.
    let wants_gpu = profile.preferred_backend != "cpu";
    let gpu_candidate = resolution.as_ref().ok().and_then(|value| {
        value
            .candidates
            .iter()
            .find(|candidate| candidate.backend != "cpu")
    });
    let installed_has_gpu = existing_probe
        .as_ref()
        .map(|probe| reports_gpu_device(&probe.devices))
        .unwrap_or(false);
    let gpu_failure = read_gpu_fallback(&bin);
    let suppressed = gpu_candidate
        .zip(gpu_failure.as_ref())
        .map(|(candidate, marker)| marker.asset == candidate.asset.name)
        .unwrap_or(false);
    let gpu_reinstall = existing
        && !force
        && wants_gpu
        && !installed_has_gpu
        && gpu_candidate.is_some()
        && !suppressed;
    let mixed_repair = library_cleanup.legacy_mixed;
    if gpu_reinstall {
        if let Some(candidate) = gpu_candidate {
            warnings.push(format!(
                "The installed llama-server reports no {} device, so it can only run on the CPU. Installing the {} build from {}.",
                profile.preferred_backend, candidate.backend, candidate.asset.name
            ));
        }
    } else if mixed_repair {
        if let Some(candidate) = gpu_candidate {
            warnings.push(format!(
                "The managed llama.cpp libraries were mixed from different releases. Reinstalling the {} build from {}.",
                candidate.backend, candidate.asset.name
            ));
        }
    }

    if existing && !force && !gpu_reinstall && !mixed_repair {
        if let Some(probe) = existing_probe {
            if suppressed {
                if let Some(candidate) = gpu_candidate {
                    warnings.push(format!(
                        "The {} build ({}) installed on an earlier attempt but reported no {} device, so the installed binary was kept. Run setup again to retry it.",
                        candidate.backend, candidate.asset.name, profile.preferred_backend
                    ));
                }
            }
            let message = match &resolution {
                Ok(resolution) => format!(
                    "Already installed. Latest usable release is {} ({}); this binary was left unchanged.",
                    resolution.release.tag_name, resolution.candidates[0].asset.name
                ),
                Err(err) => format!(
                    "Already installed; the release check failed and the working binary was left unchanged: {err}"
                ),
            };
            if let Err(err) = &resolution {
                warnings.push(format!("llama.cpp update check failed: {err}"));
            }
            return (
                ProvisionedBinary {
                    name: "llama-server".into(),
                    status: ComponentStatus::Present,
                    path: Some(path.to_string_lossy().to_string()),
                    version: probe.version_line,
                    source: Some("managed".into()),
                    message,
                },
                resolution.ok().map(|value| value.choice()),
            );
        }
    }

    if let Err(err) = &resolution {
        if existing {
            if let Some(probe) = existing_probe.as_ref() {
                warnings.push(format!(
                    "llama.cpp release check failed; the installed binary was kept: {err}"
                ));
                return (
                    ProvisionedBinary {
                        name: "llama-server".into(),
                        status: ComponentStatus::Present,
                        path: Some(path.to_string_lossy().to_string()),
                        version: probe.version_line.clone(),
                        source: Some("managed".into()),
                        message: "Release resolution failed; the working managed binary was kept."
                            .into(),
                    },
                    None,
                );
            }
        }
    }
    let resolution = match resolution {
        Ok(value) => value,
        Err(err) => {
            let message = format!("Could not find a llama.cpp release asset: {err}");
            warnings.push(message.clone());
            return (failed_llama(message), None);
        }
    };
    let choice = resolution.choice();
    let candidates = resolution.candidates.clone();
    let mut last_error = String::new();
    for (index, candidate) in candidates.iter().enumerate() {
        // A GPU build that already failed is skipped without another download,
        // unless the managed binary is gone and there is nothing to preserve.
        if skips_remembered_gpu_failure(
            existing,
            force,
            candidate,
            read_gpu_fallback(&bin).as_ref(),
        ) {
            warnings.push(format!(
                "Skipped the {} build ({}): it failed its startup check on an earlier attempt. Run setup again to retry it.",
                candidate.backend, candidate.asset.name
            ));
            continue;
        }
        // llama.cpp publishes the CUDA user-space libraries as a second
        // archive. Install them first: the binary's startup check runs
        // `--version`, which cannot load without libcudart.
        let mut runtime_note = None;
        if let Some(runtime) = &candidate.runtime {
            if let Err(err) = supervisor.ensure_inactive(EngineKind::Llama).await {
                warnings.push(format!(
                    "Could not stop the engine before installing the CUDA runtime from {}: {err}",
                    runtime.name
                ));
            } else {
                match binary::install_runtime_libraries_from_url(
                    app,
                    &manager,
                    EngineKind::Llama,
                    runtime.browser_download_url.clone(),
                )
                .await
                {
                    Ok(count) => {
                        runtime_note = Some(format!(
                            "Installed {count} CUDA runtime libraries from {}.",
                            runtime.name
                        ));
                    }
                    Err(err) => warnings.push(format!(
                        "Could not install the CUDA runtime libraries from {}: {err}. The CUDA build may be rejected by its startup check.",
                        runtime.name
                    )),
                }
            }
        }
        let result = binary::install_engine_from_url(
            app,
            &manager,
            &supervisor,
            EngineKind::Llama,
            candidate.asset.browser_download_url.clone(),
        )
        .await;
        match result {
            Ok(installed) => {
                if candidate.backend != "cpu" {
                    // The install probe only proves the binary starts; a CUDA
                    // build without its runtime still answers `--version` and
                    // then reports no device. Ask the new binary which devices
                    // it can really use so a broken runtime is remembered
                    // instead of downloaded again on every launch.
                    let usable = run_cli_probe(Path::new(&installed.installed_path), Some(&bin))
                        .await
                        .ok()
                        .map(|probe| reports_gpu_device(&probe.devices))
                        .unwrap_or(false);
                    if usable {
                        clear_gpu_fallback(&bin);
                    } else {
                        write_gpu_fallback(&bin, &candidate.asset.name);
                        warnings.push(format!(
                            "The {} build installed but reports no {} device in `--list-devices`; its runtime libraries are missing from the managed bin folder. llama.cpp will run this model on the CPU until that is fixed.",
                            candidate.backend, profile.preferred_backend
                        ));
                    }
                }
                let mut message = if existing {
                    format!(
                        "Updated from {} ({}). Previous binary kept as {}.",
                        choice.tag,
                        candidate.asset.name,
                        installed.backup_path.as_deref().unwrap_or("none")
                    )
                } else {
                    format!("Installed from {} ({}).", choice.tag, candidate.asset.name)
                };
                if let Some(note) = runtime_note {
                    message.push(' ');
                    message.push_str(&note);
                }
                return (
                    ProvisionedBinary {
                        name: "llama-server".into(),
                        status: ComponentStatus::Installed,
                        path: Some(installed.installed_path),
                        version: installed.version,
                        source: Some("github".into()),
                        message,
                    },
                    Some(choice),
                );
            }
            Err(err) => {
                last_error = err.to_string();
                if candidate.backend != "cpu" {
                    write_gpu_fallback(&bin, &candidate.asset.name);
                }
                if index + 1 < candidates.len() {
                    warnings.push(format!(
                        "The {} llama.cpp build was rejected ({}); trying the CPU fallback.",
                        candidate.backend, last_error
                    ));
                }
            }
        }
    }

    // A failed forced update is rolled back by binary.rs. If the old binary is
    // still healthy, report it as present rather than taking the engine offline.
    if path.is_file() {
        if let Ok(probe) = run_cli_probe(&path, Some(&bin)).await {
            warnings.push(format!(
                "llama.cpp update failed; the working previous binary was kept: {last_error}"
            ));
            return (
                ProvisionedBinary {
                    name: "llama-server".into(),
                    status: ComponentStatus::Present,
                    path: Some(path.to_string_lossy().to_string()),
                    version: probe.version_line,
                    source: Some("managed".into()),
                    message: "Update failed; the previous working binary remains installed.".into(),
                },
                Some(choice),
            );
        }
    }

    let message = format!("Could not install llama-server: {last_error}");
    warnings.push(message.clone());
    (failed_llama(message), Some(choice))
}

fn failed_llama(message: String) -> ProvisionedBinary {
    ProvisionedBinary {
        name: "llama-server".into(),
        status: ComponentStatus::Failed,
        path: None,
        version: None,
        source: None,
        message,
    }
}

async fn provision_janas(
    app: &AppHandle,
    supervisor: Arc<EngineSupervisor>,
    profile: &PlatformProfile,
    force: bool,
    warnings: &mut Vec<String>,
) -> (Vec<ProvisionedBinary>, Option<ReleaseChoice>) {
    let bin = match managed_bin_dir(app) {
        Ok(bin) => bin,
        Err(err) => {
            let message = err.to_string();
            return (failed_janas_tools(&message), None);
        }
    };
    let server_path = bin.join("janas-server");
    let chat_path = bin.join("janas-chat");
    let converter_path = bin.join("gguf2jns");
    let mcp_path = bin.join("janas-mcp");
    let server_probe = if server_path.is_file() {
        run_cli_probe(&server_path, Some(&bin))
            .await
            .ok()
            .filter(probe_is_usable)
    } else {
        None
    };
    // The tools a model download and a conversion need beyond the four the
    // engine itself uses: the catalog client, the MTP head converter, the
    // panel pass, the file checker and the two checkpoint converters.
    let extra_tools: [(&str, PathBuf); 6] = [
        ("janas-get", bin.join("janas-get")),
        ("hf2jns_mtp", bin.join("hf2jns_mtp")),
        ("jns_planes", bin.join("jns_planes")),
        ("jns_check", bin.join("jns_check")),
        ("lamq2jns", bin.join("lamq2jns")),
        ("hf2jns_ds4", bin.join("hf2jns_ds4")),
    ];
    let extra_needs: Vec<bool> = extra_tools
        .iter()
        .map(|(_, path)| force || !path.is_file())
        .collect();
    let needs_extra = extra_needs.iter().any(|needs| *needs);

    let needs_server = force || !server_path.is_file() || server_probe.is_none();
    let needs_chat = force || !chat_path.is_file();
    let needs_converter = force || !converter_path.is_file();
    let needs_mcp = force || !mcp_path.is_file();

    if !needs_server && !needs_chat && !needs_converter && !needs_mcp && !needs_extra {
        let mut binaries = vec![
            present_janas(
                "janas-server",
                &server_path,
                server_probe.and_then(|probe| probe.version_line),
            ),
            present_janas("janas-chat", &chat_path, None),
            present_janas("gguf2jns", &converter_path, None),
            present_janas("janas-mcp", &mcp_path, None),
        ];
        binaries.extend(
            extra_tools
                .iter()
                .map(|(name, path)| present_janas(name, path, None)),
        );
        return (binaries, None);
    }

    let (release, asset) = match resolve_janas_release(profile).await {
        Ok(Some(value)) => value,
        Ok(None) => {
            let message = format!(
                "No pre-built Janas release archive exists for {} {}. Tools already in the managed bin folder remain available.",
                profile.os, profile.arch
            );
            let mut binaries = vec![
                skipped_janas("janas-server", &server_path, &message),
                skipped_janas("janas-chat", &chat_path, &message),
                skipped_janas("gguf2jns", &converter_path, &message),
                skipped_janas("janas-mcp", &mcp_path, &message),
            ];
            binaries.extend(
                extra_tools
                    .iter()
                    .map(|(name, path)| skipped_janas(name, path, &message)),
            );
            return (binaries, None);
        }
        Err(err) => {
            let message = format!("Could not resolve the latest Janas release: {err}");
            warnings.push(message.clone());
            return (failed_janas_tools(&message), None);
        }
    };

    if let Err(err) = supervisor.ensure_inactive(EngineKind::Janas).await {
        let message = err.to_string();
        return (failed_janas_tools(&message), None);
    }

    let url = match binary::validate_url(&asset.browser_download_url) {
        Ok(url) => url,
        Err(err) => {
            let message = format!("Invalid Janas download URL: {err}");
            warnings.push(message.clone());
            return (failed_janas_tools(&message), None);
        }
    };
    let staging_root = bin.join(".staging");
    if let Err(err) = tokio::fs::create_dir_all(&staging_root).await {
        let message = format!("Could not create the Janas staging folder: {err}");
        warnings.push(message.clone());
        return (failed_janas_tools(&message), None);
    }
    let work = staging_root.join(Uuid::new_v4().to_string());
    if let Err(err) = tokio::fs::create_dir_all(&work).await {
        let message = format!("Could not create the Janas download workspace: {err}");
        warnings.push(message.clone());
        return (failed_janas_tools(&message), None);
    }
    let archive = work.join("janas-release.tar.gz");
    if let Err(err) = binary::download_file(app, EngineKind::Janas, url, &archive).await {
        let message = format!("Could not download the Janas release: {err}");
        warnings.push(message.clone());
        let _ = tokio::fs::remove_dir_all(&work).await;
        return (failed_janas_tools(&message), None);
    }

    let payload_dir = work.join("payload");
    if let Err(err) = tokio::fs::create_dir_all(&payload_dir).await {
        let message = format!("Could not create the Janas extraction folder: {err}");
        warnings.push(message.clone());
        let _ = tokio::fs::remove_dir_all(&work).await;
        return (failed_janas_tools(&message), None);
    }

    let primary = if needs_server {
        "janas-server"
    } else if needs_chat {
        "janas-chat"
    } else if needs_converter {
        "gguf2jns"
    } else {
        "janas-mcp"
    };
    let archive_for_extract = archive.clone();
    let payload_for_extract = payload_dir.clone();
    let primary_owned = primary.to_string();
    let payload = match tokio::task::spawn_blocking(move || {
        binary::extract_archive(&archive_for_extract, &payload_for_extract, &primary_owned)
    })
    .await
    {
        Ok(Ok(payload)) => payload,
        Ok(Err(err)) => {
            let message = format!("Could not extract the Janas release: {err}");
            warnings.push(message.clone());
            let _ = tokio::fs::remove_dir_all(&work).await;
            return (failed_janas_tools(&message), None);
        }
        Err(err) => {
            let message = format!("The Janas extraction task failed: {err}");
            warnings.push(message.clone());
            let _ = tokio::fs::remove_dir_all(&work).await;
            return (failed_janas_tools(&message), None);
        }
    };

    let server_source = if needs_server {
        Some(payload.binary.clone())
    } else {
        None
    };
    let chat_source = if needs_chat {
        binary::find_binary(&payload_dir, "janas-chat")
    } else {
        None
    };
    let converter_source = if needs_converter {
        binary::find_binary(&payload_dir, "gguf2jns")
    } else {
        None
    };
    let mcp_source = if needs_mcp {
        binary::find_binary(&payload_dir, "janas-mcp")
    } else {
        None
    };
    let companions = payload.companions.clone();
    let choice = ReleaseChoice {
        repo: JANAS_REPO.into(),
        requested_tag: release.tag_name.clone(),
        tag: release.tag_name.clone(),
        asset: asset.name.clone(),
        download_url: asset.browser_download_url.clone(),
        fallback: false,
    };

    let mut binaries = Vec::new();
    if let Some(source) = server_source {
        match install_janas_file(app, &bin, "janas-server", &source, &companions, true).await {
            Ok(version) => binaries.push(ProvisionedBinary {
                name: "janas-server".into(),
                status: ComponentStatus::Installed,
                path: Some(server_path.to_string_lossy().to_string()),
                version,
                source: Some("github".into()),
                message: format!("Installed from {} ({}).", choice.tag, choice.asset),
            }),
            Err(err) => {
                let message = format!("Could not install janas-server: {err}");
                warnings.push(message.clone());
                binaries.push(failed_janas("janas-server", &message));
            }
        }
    } else {
        binaries.push(present_janas(
            "janas-server",
            &server_path,
            server_probe.and_then(|probe| probe.version_line),
        ));
    }

    if needs_chat {
        match chat_source {
            Some(source) => {
                match install_janas_file(app, &bin, "janas-chat", &source, &companions, false).await
                {
                    Ok(_) => binaries.push(ProvisionedBinary {
                        name: "janas-chat".into(),
                        status: ComponentStatus::Installed,
                        path: Some(chat_path.to_string_lossy().to_string()),
                        version: None,
                        source: Some("github".into()),
                        message: format!("Installed from {} ({}).", choice.tag, choice.asset),
                    }),
                    Err(err) => {
                        let message = format!("Could not install janas-chat: {err}");
                        warnings.push(message.clone());
                        binaries.push(failed_janas("janas-chat", &message));
                    }
                }
            }
            None => {
                let message = "The Janas release archive did not contain janas-chat.".to_string();
                warnings.push(message.clone());
                binaries.push(failed_janas("janas-chat", &message));
            }
        }
    } else {
        binaries.push(present_janas("janas-chat", &chat_path, None));
    }

    if needs_converter {
        match converter_source {
            Some(source) => {
                match install_janas_file(app, &bin, "gguf2jns", &source, &companions, false).await {
                    Ok(_) => binaries.push(ProvisionedBinary {
                        name: "gguf2jns".into(),
                        status: ComponentStatus::Installed,
                        path: Some(converter_path.to_string_lossy().to_string()),
                        version: None,
                        source: Some("github".into()),
                        message: format!("Installed from {} ({}).", choice.tag, choice.asset),
                    }),
                    Err(err) => {
                        let message = format!("Could not install gguf2jns: {err}");
                        warnings.push(message.clone());
                        binaries.push(failed_janas("gguf2jns", &message));
                    }
                }
            }
            None => {
                let message = "The Janas release archive did not contain gguf2jns.".to_string();
                warnings.push(message.clone());
                binaries.push(failed_janas("gguf2jns", &message));
            }
        }
    } else {
        binaries.push(present_janas("gguf2jns", &converter_path, None));
    }

    if needs_mcp {
        match mcp_source {
            Some(source) => {
                match install_janas_file(app, &bin, "janas-mcp", &source, &companions, false).await
                {
                    Ok(_) => binaries.push(ProvisionedBinary {
                        name: "janas-mcp".into(),
                        status: ComponentStatus::Installed,
                        path: Some(mcp_path.to_string_lossy().to_string()),
                        version: None,
                        source: Some("github".into()),
                        message: format!("Installed from {} ({}).", choice.tag, choice.asset),
                    }),
                    Err(err) => {
                        let message = format!("Could not install janas-mcp: {err}");
                        warnings.push(message.clone());
                        binaries.push(failed_janas("janas-mcp", &message));
                    }
                }
            }
            None => {
                let message = "The Janas release archive did not contain janas-mcp.".to_string();
                warnings.push(message.clone());
                binaries.push(failed_janas("janas-mcp", &message));
            }
        }
    } else {
        binaries.push(present_janas("janas-mcp", &mcp_path, None));
    }

    for ((name, path), needs) in extra_tools.iter().zip(extra_needs.iter()) {
        if !*needs {
            binaries.push(present_janas(name, path, None));
            continue;
        }
        match binary::find_binary(&payload_dir, name) {
            Some(source) => {
                match install_janas_file(app, &bin, name, &source, &companions, false).await {
                    Ok(_) => binaries.push(ProvisionedBinary {
                        name: (*name).into(),
                        status: ComponentStatus::Installed,
                        path: Some(path.to_string_lossy().to_string()),
                        version: None,
                        source: Some("github".into()),
                        message: format!("Installed from {} ({}).", choice.tag, choice.asset),
                    }),
                    Err(err) => {
                        let message = format!("Could not install {name}: {err}");
                        warnings.push(message.clone());
                        binaries.push(failed_janas(name, &message));
                    }
                }
            }
            // An older archive may not ship every helper. That is a gap, not
            // a broken setup: the engine keeps working and the catalog falls
            // back to its built-in table.
            None => {
                let message = format!("The Janas release archive did not contain {name}.");
                warnings.push(message.clone());
                binaries.push(skipped_janas(name, path, &message));
            }
        }
    }

    let _ = tokio::fs::remove_dir_all(&work).await;
    (binaries, Some(choice))
}

fn present_janas(name: &str, path: &Path, version: Option<String>) -> ProvisionedBinary {
    ProvisionedBinary {
        name: name.into(),
        status: ComponentStatus::Present,
        path: Some(path.to_string_lossy().to_string()),
        version,
        source: Some("managed".into()),
        message: "Already installed in the managed bin folder.".into(),
    }
}

fn skipped_janas(name: &str, path: &Path, message: &str) -> ProvisionedBinary {
    ProvisionedBinary {
        name: name.into(),
        status: ComponentStatus::Skipped,
        path: path.is_file().then(|| path.to_string_lossy().to_string()),
        version: None,
        source: path.is_file().then(|| "managed".to_string()),
        message: message.into(),
    }
}

fn failed_janas(name: &str, message: &str) -> ProvisionedBinary {
    ProvisionedBinary {
        name: name.into(),
        status: ComponentStatus::Failed,
        path: None,
        version: None,
        source: None,
        message: message.into(),
    }
}

fn failed_janas_tools(message: &str) -> Vec<ProvisionedBinary> {
    [
        "janas-server",
        "janas-chat",
        "gguf2jns",
        "janas-mcp",
        "janas-get",
        "hf2jns_mtp",
        "jns_planes",
        "jns_check",
        "lamq2jns",
        "hf2jns_ds4",
    ]
    .iter()
    .map(|name| failed_janas(name, message))
    .collect()
}

async fn install_janas_file(
    app: &AppHandle,
    bin: &Path,
    name: &str,
    source: &Path,
    companions: &[PathBuf],
    verify: bool,
) -> AppResult<Option<String>> {
    let bin_owned = bin.to_path_buf();
    let source_owned = source.to_path_buf();
    let name_owned = name.to_string();
    let companions_owned = companions.to_vec();
    let prepared = tokio::task::spawn_blocking(move || {
        prepare_janas_install(&bin_owned, &name_owned, &source_owned, &companions_owned)
    })
    .await
    .map_err(|err| AppError::message(format!("The {name} install task failed: {err}")))??;

    if !verify {
        return Ok(None);
    }

    let outcome = run_cli_probe(&prepared.target, Some(bin)).await;
    let version = match outcome {
        Ok(output) if output.version_line.is_some() || !output.help_text.trim().is_empty() => {
            output.version_line
        }
        Ok(_) => {
            let _ = restore_janas_install(&prepared);
            return Err(AppError::message(
                "janas-server started but produced no version or help output. It may be the wrong architecture or missing a runtime library.",
            ));
        }
        Err(err) => {
            let _ = restore_janas_install(&prepared);
            return Err(AppError::message(format!(
                "janas-server failed its startup probe: {err}"
            )));
        }
    };

    let _ = app.emit(
        "engine://binary-progress",
        serde_json::json!({
            "engine": "janas",
            "phase": "complete",
            "downloaded": 0,
            "total": null,
            "percent": 100.0,
            "message": format!("{name} installed and verified in the managed bin folder."),
        }),
    );
    Ok(version)
}

#[derive(Debug, Clone)]
struct PreparedJanasInstall {
    target: PathBuf,
    backup: Option<PathBuf>,
}

fn prepare_janas_install(
    bin: &Path,
    name: &str,
    source: &Path,
    companions: &[PathBuf],
) -> AppResult<PreparedJanasInstall> {
    fs::create_dir_all(bin)
        .map_err(|err| AppError::message(format!("Could not create {}: {err}", bin.display())))?;
    let target = bin.join(name);
    let backup = target.with_file_name(format!("{name}.bak"));
    let had_target = target.is_file();
    let temp = bin.join(format!(".{name}.{}.new", Uuid::new_v4()));

    let outcome = (|| -> AppResult<()> {
        if had_target {
            if backup.exists() {
                fs::remove_file(&backup).map_err(|err| {
                    AppError::message(format!(
                        "Could not remove old {} backup: {err}",
                        backup.display()
                    ))
                })?;
            }
            fs::rename(&target, &backup).map_err(|err| {
                AppError::message(format!("Could not move {} aside: {err}", target.display()))
            })?;
        }

        for companion in companions {
            let Some(file_name) = companion.file_name() else {
                continue;
            };
            let destination = bin.join(file_name);
            fs::copy(companion, &destination).map_err(|err| {
                AppError::message(format!(
                    "Could not install {}: {err}",
                    destination.display()
                ))
            })?;
            binary::set_executable(&destination)?;
        }

        fs::copy(source, &temp).map_err(|err| {
            AppError::message(format!("Could not stage {}: {err}", target.display()))
        })?;
        binary::set_executable(&temp)?;
        fs::rename(&temp, &target).map_err(|err| {
            AppError::message(format!(
                "Could not atomically install {}: {err}",
                target.display()
            ))
        })?;
        Ok(())
    })();

    match outcome {
        Ok(()) => Ok(PreparedJanasInstall {
            target,
            backup: had_target.then_some(backup),
        }),
        Err(err) => {
            let _ = fs::remove_file(&temp);
            let _ = restore_janas_target(&target, &backup, had_target);
            Err(err)
        }
    }
}

fn restore_janas_install(prepared: &PreparedJanasInstall) -> AppResult<()> {
    let backup = prepared.backup.clone().unwrap_or_else(|| {
        prepared.target.with_file_name(format!(
            "{}.bak",
            prepared
                .target
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_else(|| "janas".into())
        ))
    });
    restore_janas_target(&prepared.target, &backup, prepared.backup.is_some())
}

fn restore_janas_target(target: &Path, backup: &Path, had_target: bool) -> AppResult<()> {
    if target.is_file() {
        fs::remove_file(target).map_err(|err| {
            AppError::message(format!(
                "Could not remove failed {}: {err}",
                target.display()
            ))
        })?;
    }
    if had_target && backup.is_file() {
        fs::rename(backup, target).map_err(|err| {
            AppError::message(format!("Could not restore {}: {err}", target.display()))
        })?;
        binary::set_executable(target)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Hardware discovery
// ---------------------------------------------------------------------------

/// Detect OS, CPU capabilities and the GPU backends that have both a device and
/// a usable user-space stack. Detection is intentionally best-effort: a missing
/// tool means "not detected", not a fatal setup error.
pub fn detect_platform() -> PlatformProfile {
    let os = normalize_os(env::consts::OS);
    let arch = normalize_arch(env::consts::ARCH);
    let apple_silicon = os == "macos" && arch == "aarch64";
    let mut gpus = Vec::new();

    if apple_silicon {
        gpus.push(GpuInfo {
            vendor: "apple".into(),
            backend: "metal".into(),
            name: "Apple Silicon (Metal)".into(),
            cuda_version: None,
            integrated: true,
        });
    } else if os != "macos" {
        if let Some(gpu) = detect_nvidia() {
            gpus.push(gpu);
        }
        if let Some(gpu) = detect_rocm() {
            gpus.push(gpu);
        }
        if let Some(gpu) = detect_vulkan() {
            gpus.push(gpu);
        }
    }

    let preferred_backend = preferred_backend(&gpus, apple_silicon);
    PlatformProfile {
        os,
        arch,
        cpu_avx2: cpu_avx2(),
        apple_silicon,
        gpus,
        preferred_backend,
    }
}

fn probe_is_usable(probe: &crate::engines::ProbeOutput) -> bool {
    probe.version_line.is_some() || !probe.help_text.trim().is_empty()
}

fn normalize_os(value: &str) -> String {
    match value {
        "macos" => "macos",
        "windows" => "windows",
        _ => "linux",
    }
    .into()
}

fn normalize_arch(value: &str) -> String {
    match value {
        "aarch64" | "arm64" => "aarch64",
        "x86_64" | "amd64" => "x86_64",
        other => other,
    }
    .into()
}

fn preferred_backend(gpus: &[GpuInfo], apple_silicon: bool) -> String {
    if apple_silicon {
        return "metal".into();
    }
    for backend in ["cuda", "rocm", "vulkan"] {
        if gpus.iter().any(|gpu| gpu.backend == backend) {
            return backend.into();
        }
    }
    "cpu".into()
}

fn cpu_avx2() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return true;
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo") {
            return cpuinfo
                .lines()
                .filter(|line| line.to_ascii_lowercase().starts_with("flags"))
                .any(|line| {
                    line.split_whitespace()
                        .any(|flag| flag.eq_ignore_ascii_case("avx2"))
                });
        }
    }
    false
}

fn detect_nvidia() -> Option<GpuInfo> {
    let name = run_short(
        "nvidia-smi",
        &["--query-gpu=name", "--format=csv,noheader"],
        Duration::from_secs(3),
    )
    .and_then(|text| {
        text.lines()
            .map(str::trim)
            .find(|line| !line.is_empty())
            .map(str::to_string)
    });
    let full = run_short("nvidia-smi", &[], Duration::from_secs(3));
    let cuda_version = full.as_deref().and_then(parse_cuda_version);

    #[cfg(target_os = "linux")]
    let device_present = Path::new("/dev/nvidia0").exists();
    #[cfg(not(target_os = "linux"))]
    let device_present = false;

    if name.is_none() && cuda_version.is_none() && !device_present {
        return None;
    }
    Some(GpuInfo {
        vendor: "nvidia".into(),
        backend: "cuda".into(),
        name: name.unwrap_or_else(|| "NVIDIA CUDA GPU".into()),
        cuda_version,
        integrated: false,
    })
}

fn parse_cuda_version(text: &str) -> Option<String> {
    text.lines().find_map(|line| {
        let lower = line.to_ascii_lowercase();
        let marker = "cuda version:";
        let start = lower.find(marker)? + marker.len();
        let version = line[start..]
            .trim()
            .split_whitespace()
            .next()
            .unwrap_or_default()
            .trim_end_matches(',');
        parse_version(version).map(|_| version.to_string())
    })
}

/// Pick the first real GPU agent from `rocminfo`. `rocminfo` lists the CPU
/// agent first on every host and its `Name:` is often just the Ryzen model, so
/// look at `Device Type`/`Vendor Name`/`Uuid` instead of guessing from the
/// name. Missing output or a CPU-only host must not look like a ROCm GPU.
fn parse_rocm_gpu_name(text: &str) -> Option<String> {
    let mut blocks: Vec<Vec<&str>> = Vec::new();
    let mut current = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("Agent ") {
            if !rest.is_empty() && rest.chars().all(|character| character.is_ascii_digit()) {
                if !current.is_empty() {
                    blocks.push(std::mem::take(&mut current));
                }
                continue;
            }
        }
        current.push(trimmed);
    }
    if !current.is_empty() {
        blocks.push(current);
    }

    blocks.into_iter().find_map(|block| {
        let mut name = None;
        let mut marketing = None;
        let mut device_type = None;
        let mut vendor = None;
        let mut uuid = None;
        for line in block {
            if let Some(value) = line.strip_prefix("Name:") {
                name = Some(value.trim());
            } else if let Some(value) = line.strip_prefix("Marketing Name:") {
                marketing = Some(value.trim());
            } else if let Some(value) = line.strip_prefix("Device Type:") {
                device_type = Some(value.trim());
            } else if let Some(value) = line.strip_prefix("Vendor Name:") {
                vendor = Some(value.trim());
            } else if let Some(value) = line.strip_prefix("Uuid:") {
                uuid = Some(value.trim());
            }
        }
        let is_gpu = device_type
            .is_some_and(|value| value.eq_ignore_ascii_case("GPU"))
            || (vendor.is_some_and(|value| value.eq_ignore_ascii_case("AMD"))
                && uuid.is_some_and(|value| value.to_ascii_uppercase().starts_with("GPU-")));
        if !is_gpu {
            return None;
        }
        marketing
            .filter(|value| !value.is_empty())
            .or(name.filter(|value| !value.is_empty()))
            .map(str::to_string)
    })
}

fn detect_rocm() -> Option<GpuInfo> {
    let output = run_short("rocminfo", &[], Duration::from_secs(3)).or_else(|| {
        let tool = Path::new("/opt/rocm/bin/rocminfo");
        if tool.is_file() {
            run_short(tool.to_string_lossy().as_ref(), &[], Duration::from_secs(3))
        } else {
            None
        }
    })?;
    let name = parse_rocm_gpu_name(&output)?;
    Some(GpuInfo {
        vendor: "amd".into(),
        backend: "rocm".into(),
        name,
        cuda_version: None,
        integrated: false,
    })
}

/// Parse the first GPU block from `vulkaninfo --summary`. The device type is
/// what distinguishes an integrated GPU, whose "VRAM" is shared system RAM,
/// from a discrete card with its own memory.
fn parse_vulkan_summary(text: &str) -> Option<(String, bool)> {
    let mut name: Option<String> = None;
    let mut integrated = false;
    let mut inline_fallback: Option<String> = None;
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed
            .strip_prefix("GPU")
            .and_then(|rest| rest.strip_suffix(':'))
        {
            if !rest.is_empty() && rest.chars().all(|character| character.is_ascii_digit()) {
                if name.is_some() {
                    break;
                }
                integrated = false;
                continue;
            }
        }
        if let Some(value) = trimmed.strip_prefix("deviceType") {
            let value = value
                .trim_start_matches([' ', '=', '\t'])
                .trim();
            integrated = value.contains("INTEGRATED_GPU");
            continue;
        }
        if let Some(value) = trimmed.strip_prefix("deviceName") {
            let value = value
                .trim_start_matches([' ', '=', '\t'])
                .trim();
            if name.is_none() && !value.is_empty() {
                name = Some(value.to_string());
            }
            continue;
        }
        if inline_fallback.is_none() {
            if let Some(rest) = trimmed.strip_prefix("GPU0:") {
                let value = rest.trim();
                if !value.is_empty() {
                    inline_fallback = Some(value.to_string());
                }
            }
        }
    }
    name.map(|found| (found, integrated))
        .or_else(|| inline_fallback.map(|found| (found, false)))
}

fn detect_vulkan() -> Option<GpuInfo> {
    let output = run_short("vulkaninfo", &["--summary"], Duration::from_secs(4));
    let parsed = output.as_deref().and_then(parse_vulkan_summary);
    let name = parsed.as_ref().map(|(name, _)| name.clone());
    let integrated = parsed
        .as_ref()
        .is_some_and(|(_, integrated)| *integrated);

    let has_loader = {
        #[cfg(target_os = "linux")]
        {
            Path::new("/usr/lib/x86_64-linux-gnu/libvulkan.so.1").exists()
                || Path::new("/usr/lib/aarch64-linux-gnu/libvulkan.so.1").exists()
                || Path::new("/usr/lib/libvulkan.so.1").exists()
                || env::var_os("VK_ICD_FILENAMES").is_some()
                || Path::new("/usr/share/vulkan/icd.d").exists()
        }
        #[cfg(target_os = "windows")]
        {
            env::var_os("WINDIR")
                .map(PathBuf::from)
                .map(|dir| dir.join("System32").join("vulkan-1.dll").is_file())
                .unwrap_or(false)
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            false
        }
    };

    if output.is_none() && !has_loader {
        return None;
    }
    Some(GpuInfo {
        vendor: "unknown".into(),
        backend: "vulkan".into(),
        name: name.unwrap_or_else(|| "Vulkan-compatible GPU".into()),
        cuda_version: None,
        integrated,
    })
}

/// Run a short, best-effort probe command and return its combined output.
/// Shared with the fit estimator's `nvidia-smi` VRAM fallback.
pub(crate) fn run_short(program: &str, args: &[&str], timeout: Duration) -> Option<String> {
    let mut command = Command::new(program);
    command
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000);
    }
    let mut child = command.spawn().ok()?;
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => {
                let output = child.wait_with_output().ok()?;
                let mut text = String::from_utf8_lossy(&output.stdout).to_string();
                let stderr = String::from_utf8_lossy(&output.stderr);
                if !stderr.trim().is_empty() {
                    if !text.trim().is_empty() {
                        text.push('\n');
                    }
                    text.push_str(&stderr);
                }
                return Some(text);
            }
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(50));
            }
            Ok(None) => {
                let _ = child.kill();
                return None;
            }
            Err(_) => return None,
        }
    }
}

// ---------------------------------------------------------------------------
// Cache
// ---------------------------------------------------------------------------

/// Resolve the Janas engine cache without writing through a symlink. The
/// upstream engine uses `~/.cache/janas` on Linux; the platform equivalents are
/// used on macOS and Windows.
pub fn ensure_janas_cache() -> AppResult<PathBuf> {
    let base = if cfg!(target_os = "windows") {
        env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .or_else(|| {
                env::var_os("USERPROFILE")
                    .map(|home| PathBuf::from(home).join("AppData").join("Local"))
            })
            .ok_or_else(|| {
                AppError::message("Could not resolve LOCALAPPDATA for the Janas cache.")
            })?
            .join("janas")
            .join("cache")
    } else if cfg!(target_os = "macos") {
        env::var_os("HOME")
            .map(PathBuf::from)
            .ok_or_else(|| AppError::message("Could not resolve HOME for the Janas cache."))?
            .join("Library")
            .join("Caches")
            .join("janas")
    } else {
        env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")))
            .ok_or_else(|| {
                AppError::message("Could not resolve the user cache directory for Janas.")
            })?
            .join("janas")
    };

    if let Ok(metadata) = fs::symlink_metadata(&base) {
        if metadata.file_type().is_symlink() {
            return Err(AppError::message(format!(
                "Refusing to use the Janas cache through a symlink: {}",
                base.display()
            )));
        }
        if !metadata.is_dir() {
            return Err(AppError::message(format!(
                "The Janas cache path exists but is not a directory: {}",
                base.display()
            )));
        }
    }
    fs::create_dir_all(&base).map_err(|err| {
        AppError::message(format!(
            "Could not create the Janas cache directory {}: {err}",
            base.display()
        ))
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&base, fs::Permissions::from_mode(0o700)).map_err(|err| {
            AppError::message(format!(
                "Could not secure the Janas cache directory {}: {err}",
                base.display()
            ))
        })?;
    }
    Ok(base)
}

// ---------------------------------------------------------------------------
// GitHub release resolution
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
struct GhAsset {
    name: String,
    browser_download_url: String,
    #[serde(default)]
    size: u64,
}

#[derive(Debug, Clone, Deserialize)]
struct GhRelease {
    tag_name: String,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    assets: Vec<GhAsset>,
}

#[derive(Debug, Clone)]
struct AssetCandidate {
    backend: String,
    asset: GhAsset,
    /// The matching CUDA user-space runtime archive for a CUDA build. Upstream
    /// publishes the CUDA libraries separately from the llama.cpp binaries, so
    /// without this archive a CUDA build cannot start on a machine that only
    /// has the NVIDIA driver — and setup would silently fall back to the CPU
    /// build while the GPU sits idle.
    runtime: Option<GhAsset>,
}

#[derive(Debug, Clone)]
struct LlamaResolution {
    release: GhRelease,
    candidates: Vec<AssetCandidate>,
    stable_tag: String,
    fallback: bool,
    /// Broken tags the resolver walked past on the way to this release.
    skipped: Vec<String>,
}

/// The optional remote compatibility manifest. Every field is optional so a
/// single-purpose file (for example only `blocked_llama_tags`) is valid.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct CompatManifest {
    #[serde(default)]
    pub recommended_llama_tag: Option<String>,
    #[serde(default)]
    pub blocked_llama_tags: Vec<String>,
    /// Highest build whose Vulkan KV offload is still trusted.
    #[serde(default)]
    pub vulkan_broken_above_build: Option<u64>,
    /// First build after the broken range whose Vulkan KV offload is trusted
    /// again. Absent or 0 keeps the built-in default.
    #[serde(default)]
    pub vulkan_fixed_in_build: Option<u64>,
}

/// Normalized, validated view of [CompatManifest].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompatRules {
    /// True only when the manifest was fetched and parsed.
    pub source_available: bool,
    pub recommended_tag: Option<String>,
    pub blocked_tags: Vec<String>,
    pub vulkan_limit: Option<u64>,
    pub vulkan_fixed: Option<u64>,
}

/// Pure normalization so tests can exercise the manifest contract without a
/// network or a process-wide atomic.
fn compat_rules_from(manifest: &CompatManifest) -> CompatRules {
    let mut blocked_tags: Vec<String> = Vec::new();
    for tag in &manifest.blocked_llama_tags {
        let tag = tag.trim().to_string();
        if !tag.is_empty() && !blocked_tags.contains(&tag) {
            blocked_tags.push(tag);
        }
    }
    CompatRules {
        source_available: true,
        recommended_tag: manifest
            .recommended_llama_tag
            .as_ref()
            .map(|tag| tag.trim().to_string())
            .filter(|tag| !tag.is_empty()),
        blocked_tags,
        vulkan_limit: manifest
            .vulkan_broken_above_build
            .filter(|value| *value > 0),
        vulkan_fixed: manifest.vulkan_fixed_in_build.filter(|value| *value > 0),
    }
}

fn is_blocked_tag(rules: &CompatRules, tag: &str) -> bool {
    rules
        .blocked_tags
        .iter()
        .any(|blocked| blocked.eq_ignore_ascii_case(tag.trim()))
}

fn apply_compat_rules(rules: &CompatRules) {
    if let Some(limit) = rules.vulkan_limit {
        VULKAN_KV_OFFLOAD_LIMIT.store(limit, Ordering::Relaxed);
    }
    if let Some(fixed) = rules.vulkan_fixed {
        VULKAN_KV_FIXED_IN_BUILD.store(fixed, Ordering::Relaxed);
    }
}

async fn fetch_compat_rules() -> CompatRules {
    let fetched = tokio::time::timeout(COMPAT_TIMEOUT, fetch_compat_manifest()).await;
    match fetched {
        Ok(Ok(Some(manifest))) => compat_rules_from(&manifest),
        // Offline, slow, 404 or malformed: the pinned baseline is still a
        // valid answer, so the caller never sees an error.
        _ => CompatRules::default(),
    }
}

async fn fetch_compat_manifest() -> AppResult<Option<CompatManifest>> {
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(2))
        .timeout(COMPAT_TIMEOUT)
        .user_agent(concat!("MikroTitan/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|err| AppError::message(format!("Could not build the manifest client: {err}")))?;
    let response = client
        .get(COMPAT_MANIFEST_URL)
        .send()
        .await
        .map_err(|err| AppError::message(format!("Could not fetch compat.json: {err}")))?;
    if !response.status().is_success() {
        return Ok(None);
    }
    let body = response
        .text()
        .await
        .map_err(|err| AppError::message(format!("Could not read compat.json: {err}")))?;
    serde_json::from_str(&body)
        .map(Some)
        .map_err(|err| AppError::message(format!("Could not parse compat.json: {err}")))
}

impl LlamaResolution {
    fn choice(&self) -> ReleaseChoice {
        let asset = &self.candidates[0].asset;
        ReleaseChoice {
            repo: LLAMA_REPO.into(),
            requested_tag: self.stable_tag.clone(),
            tag: self.release.tag_name.clone(),
            asset: asset.name.clone(),
            download_url: asset.browser_download_url.clone(),
            fallback: self.fallback,
        }
    }
}

async fn github_json<T: DeserializeOwned>(path: &str) -> AppResult<T> {
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(20))
        .redirect(reqwest::redirect::Policy::limited(5))
        .user_agent(concat!(
            "MikroTitan/",
            env!("CARGO_PKG_VERSION"),
            " (+https://github.com/prabanta-dev/janas)"
        ))
        .build()
        .map_err(|err| AppError::message(format!("Could not build the GitHub client: {err}")))?;
    let response = client
        .get(github_url(path))
        .header("Accept", "application/vnd.github+json")
        .header("X-GitHub-Api-Version", "2022-11-28")
        .send()
        .await
        .map_err(|err| {
            AppError::message(format!(
                "Could not reach the GitHub release API: {err}. Check the network connection and retry."
            ))
        })?;
    let status = response.status();
    let body = response.text().await.unwrap_or_default();
    if !status.is_success() {
        let hint = if status.as_u16() == 403 {
            " The unauthenticated GitHub API rate limit may be exhausted."
        } else {
            ""
        };
        return Err(AppError::message(format!(
            "GitHub returned HTTP {status}.{hint} {}",
            truncate_line(&body, 300)
        )));
    }
    serde_json::from_str(&body).map_err(|err| {
        AppError::message(format!(
            "GitHub returned an unreadable release response: {err}"
        ))
    })
}

fn github_url(path: &str) -> String {
    format!("{GITHUB_API}/{path}")
}

async fn fetch_latest_release(repo: &str) -> AppResult<GhRelease> {
    github_json(&format!("repos/{repo}/releases/latest")).await
}

async fn fetch_release_by_tag(repo: &str, tag: &str) -> AppResult<GhRelease> {
    // Tags are interpolated into a URL path; refuse anything that could escape
    // it instead of relying on reqwest to encode the slash.
    if !tag
        .chars()
        .all(|character| character.is_ascii_alphanumeric() || matches!(character, '.' | '-' | '_'))
    {
        return Err(AppError::message(format!(
            "The release tag \"{tag}\" contains characters this app will not request."
        )));
    }
    github_json(&format!("repos/{repo}/releases/tags/{tag}")).await
}

async fn fetch_release_list(repo: &str) -> AppResult<Vec<GhRelease>> {
    github_json(&format!(
        "repos/{repo}/releases?per_page={RELEASE_LIST_LIMIT}"
    ))
    .await
}

/// Resolve the release to install.
///
/// `channel` is "baseline" (pin `KNOWN_GOOD_LLAMA_TAG`, or the manifest's
/// recommendation) or "latest" (track upstream). Every path filters
/// `blocked_llama_tags`, and every fall-through is recorded in `skipped` so
/// the setup report can explain why a different tag was installed.
async fn resolve_llama_release(
    profile: &PlatformProfile,
    channel: &str,
    rules: &CompatRules,
) -> AppResult<LlamaResolution> {
    let baseline = rules
        .recommended_tag
        .clone()
        .unwrap_or_else(|| KNOWN_GOOD_LLAMA_TAG.to_string());
    let requested_tag = if channel == "latest" {
        "latest".to_string()
    } else {
        baseline.clone()
    };
    let mut skipped = Vec::new();
    let mut ordered: Vec<GhRelease> = Vec::new();
    let mut first_error: Option<String> = None;

    // Fast path: the pinned baseline still publishes a matching asset. This is
    // one API call for the common case instead of a full release listing.
    if channel != "latest" {
        match fetch_release_by_tag(LLAMA_REPO, &baseline).await {
            Ok(release) => {
                if is_blocked_tag(rules, &release.tag_name) {
                    skipped.push(release.tag_name.clone());
                } else if let Some(candidates) = select_llama_candidates(&release, profile) {
                    return Ok(LlamaResolution {
                        release,
                        candidates,
                        stable_tag: baseline,
                        fallback: false,
                        skipped,
                    });
                } else {
                    push_release(&mut ordered, release);
                }
            }
            Err(err) => first_error = Some(err.to_string()),
        }
    }

    if let Ok(latest) = fetch_latest_release(LLAMA_REPO).await {
        push_release(&mut ordered, latest);
    }

    // A stable release can contain only a nightly-tag.txt pointer while the
    // platform builds live under prerelease tags, and a blocked tag can remove
    // the newest release entirely. Walk the list before giving up.
    if let Ok(releases) = fetch_release_list(LLAMA_REPO).await {
        for release in releases {
            if !release.draft {
                push_release(&mut ordered, release);
            }
        }
    }

    if ordered.is_empty() {
        return Err(AppError::message(first_error.unwrap_or_else(|| {
            "The GitHub release list was empty.".to_string()
        })));
    }

    match choose_resolution(ordered, profile, &requested_tag, rules, skipped) {
        Ok(resolution) => Ok(resolution),
        Err(skipped) => Err(AppError::message(format!(
            "No llama.cpp release (including {requested_tag}) has a build for {} {}.{}",
            profile.os,
            profile.arch,
            if skipped.is_empty() {
                String::new()
            } else {
                format!(" Skipped blocked tags: {}.", skipped.join(", "))
            }
        ))),
    }
}

/// Pick the first usable release, never a tag `compat.json` blocks. Split out
/// from the network path so tag filtering is unit-testable.
fn choose_resolution(
    ordered: Vec<GhRelease>,
    profile: &PlatformProfile,
    requested_tag: &str,
    rules: &CompatRules,
    mut skipped: Vec<String>,
) -> Result<LlamaResolution, Vec<String>> {
    for release in ordered {
        if is_blocked_tag(rules, &release.tag_name) {
            if !skipped.contains(&release.tag_name) {
                skipped.push(release.tag_name.clone());
            }
            continue;
        }
        if let Some(candidates) = select_llama_candidates(&release, profile) {
            let fallback = release.tag_name.as_str() != requested_tag;
            return Ok(LlamaResolution {
                release,
                candidates,
                stable_tag: requested_tag.to_string(),
                fallback,
                skipped,
            });
        }
    }
    Err(skipped)
}

fn push_release(ordered: &mut Vec<GhRelease>, release: GhRelease) {
    if ordered
        .iter()
        .any(|existing| existing.tag_name == release.tag_name)
    {
        return;
    }
    ordered.push(release);
}

async fn resolve_janas_release(
    profile: &PlatformProfile,
) -> AppResult<Option<(GhRelease, GhAsset)>> {
    let release = fetch_latest_release(JANAS_REPO).await?;
    let asset = release
        .assets
        .iter()
        .find(|asset| is_janas_asset(&asset.name, profile))
        .cloned();
    Ok(asset.map(|asset| (release, asset)))
}

fn select_llama_candidates(
    release: &GhRelease,
    profile: &PlatformProfile,
) -> Option<Vec<AssetCandidate>> {
    let backends = backend_preferences(profile);
    let mut seen = std::collections::HashSet::new();
    let mut candidates = Vec::new();
    for backend in backends {
        if let Some(asset) = best_llama_asset(&release.assets, profile, &backend) {
            if seen.insert(asset.name.clone()) {
                let runtime = cudart_asset(&release.assets, profile, &asset);
                candidates.push(AssetCandidate {
                    backend: backend.clone(),
                    asset,
                    runtime,
                });
            }
        }
    }
    (!candidates.is_empty()).then_some(candidates)
}

/// The CUDA runtime archive that belongs with a chosen CUDA build. The version
/// has to match exactly: a 12.8 build does not load CUDA 13 libraries.
fn cudart_asset(assets: &[GhAsset], profile: &PlatformProfile, main: &GhAsset) -> Option<GhAsset> {
    if asset_backend(&main.name) != "cuda" {
        return None;
    }
    let wanted = cuda_asset_version(&main.name);
    assets
        .iter()
        .find(|asset| {
            is_cudart_asset(&asset.name, profile) && cuda_asset_version(&asset.name) == wanted
        })
        .cloned()
}

fn is_cudart_asset(name: &str, profile: &PlatformProfile) -> bool {
    let lower = name.to_ascii_lowercase();
    if !lower.starts_with("cudart-")
        || !(lower.ends_with(".zip") || lower.ends_with(".tar.gz"))
        || !lower.contains("cuda-")
    {
        return false;
    }
    let platform_ok = match profile.os.as_str() {
        "linux" => lower.contains("ubuntu") || lower.contains("linux"),
        "windows" => lower.contains("-win-"),
        _ => false,
    };
    if !platform_ok {
        return false;
    }
    match profile.arch.as_str() {
        "x86_64" => lower.contains("-x64"),
        "aarch64" => lower.contains("-arm64"),
        _ => false,
    }
}

fn backend_preferences(profile: &PlatformProfile) -> Vec<String> {
    if profile.os == "macos" {
        return vec![if profile.apple_silicon {
            "metal".into()
        } else {
            "cpu".into()
        }];
    }
    let mut backends = Vec::new();
    if profile.gpus.iter().any(|gpu| gpu.backend == "cuda") {
        backends.push("cuda".into());
    }
    if profile.gpus.iter().any(|gpu| gpu.backend == "rocm") {
        backends.push("rocm".into());
    }
    if profile.gpus.iter().any(|gpu| gpu.backend == "vulkan") {
        backends.push("vulkan".into());
    }
    backends.push("cpu".into());
    backends
}

fn best_llama_asset(
    assets: &[GhAsset],
    profile: &PlatformProfile,
    backend: &str,
) -> Option<GhAsset> {
    let detected_cuda = profile
        .gpus
        .iter()
        .find(|gpu| gpu.backend == "cuda")
        .and_then(|gpu| gpu.cuda_version.as_deref())
        .and_then(parse_version);

    assets
        .iter()
        .filter(|asset| is_llama_main_asset(&asset.name, profile))
        .filter(|asset| match backend {
            "metal" | "cpu" => {
                asset_backend(&asset.name) == "none" || asset_backend(&asset.name) == backend
            }
            _ => asset_backend(&asset.name) == backend,
        })
        .filter(|asset| backend != "cuda" || cuda_compatible(&asset.name, detected_cuda))
        .max_by_key(|asset| {
            if backend == "cuda" {
                let version = cuda_asset_version(&asset.name);
                match (detected_cuda, version) {
                    (Some(_driver), Some((major, minor))) => {
                        (0i32, major as i32, minor as i32, asset.size)
                    }
                    (None, Some((major, minor))) => {
                        (1i32, -(major as i32), -(minor as i32), asset.size)
                    }
                    _ => (2i32, 0, 0, asset.size),
                }
            } else {
                (0, 0, 0, asset.size)
            }
        })
        .cloned()
}

fn is_llama_main_asset(name: &str, profile: &PlatformProfile) -> bool {
    let lower = name.to_ascii_lowercase();
    if !lower.starts_with("llama-")
        || !lower.contains("-bin-")
        || lower.contains("cudart")
        || lower.contains("xcframework")
        || lower.contains("android")
        || lower.contains("snapdragon")
        || lower.contains("s390x")
        || lower.contains("-ui.")
    {
        return false;
    }
    if !(lower.ends_with(".zip") || lower.ends_with(".tar.gz")) {
        return false;
    }
    let platform_ok = match profile.os.as_str() {
        "linux" => lower.contains("ubuntu") || lower.contains("linux"),
        "windows" => lower.contains("win-") || lower.contains("-win-"),
        "macos" => lower.contains("macos"),
        _ => false,
    };
    if !platform_ok {
        return false;
    }
    let arch_ok = match profile.arch.as_str() {
        "x86_64" => lower.contains("-x64.") || lower.contains("-x64-") || lower.contains("x86_64"),
        "aarch64" => lower.contains("-arm64.") || lower.contains("-arm64-"),
        _ => false,
    };
    arch_ok
}

fn asset_backend(name: &str) -> &'static str {
    let lower = name.to_ascii_lowercase();
    if lower.contains("cuda") {
        "cuda"
    } else if lower.contains("rocm") {
        "rocm"
    } else if lower.contains("vulkan") {
        "vulkan"
    } else if lower.contains("sycl") {
        "sycl"
    } else if lower.contains("openvino") {
        "openvino"
    } else if lower.contains("opencl") {
        "opencl"
    } else if lower.contains("-cpu-") || lower.ends_with("-cpu.zip") {
        "cpu"
    } else {
        "none"
    }
}

fn cuda_asset_version(name: &str) -> Option<(u32, u32)> {
    let lower = name.to_ascii_lowercase();
    let start = lower.find("cuda-")? + "cuda-".len();
    let version = lower[start..]
        .split(|ch: char| ch == '-' || ch == '.')
        .collect::<Vec<_>>();
    let major = version.first()?.parse::<u32>().ok()?;
    let minor = version.get(1)?.parse::<u32>().ok()?;
    Some((major, minor))
}

fn cuda_compatible(name: &str, detected: Option<(u32, u32)>) -> bool {
    match (cuda_asset_version(name), detected) {
        (Some(asset), Some(driver)) => asset <= driver,
        _ => true,
    }
}

fn parse_version(value: &str) -> Option<(u32, u32)> {
    let mut parts = value.trim().split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts.next()?.parse::<u32>().ok()?;
    Some((major, minor))
}

fn is_janas_asset(name: &str, profile: &PlatformProfile) -> bool {
    let lower = name.to_ascii_lowercase();
    if !lower.starts_with("janas-")
        || lower.ends_with(".sha256")
        || lower.contains("diag")
        || !(lower.ends_with(".zip") || lower.ends_with(".tar.gz"))
    {
        return false;
    }
    let platform_ok = match profile.os.as_str() {
        "linux" => lower.contains("linux"),
        "windows" => lower.contains("windows"),
        _ => false,
    };
    platform_ok
        && match profile.arch.as_str() {
            "x86_64" => lower.contains("x86_64"),
            "aarch64" => lower.contains("arm64") || lower.contains("aarch64"),
            _ => false,
        }
}

// ---------------------------------------------------------------------------
// IPC
// ---------------------------------------------------------------------------

#[tauri::command]
pub fn get_engine_setup_status(setup: State<'_, Arc<Provisioner>>) -> SetupReport {
    setup.report()
}

#[tauri::command]
pub async fn rerun_engine_setup(
    app: AppHandle,
    setup: State<'_, Arc<Provisioner>>,
    manager: State<'_, Arc<BinaryManager>>,
    supervisor: State<'_, Arc<EngineSupervisor>>,
) -> AppResult<SetupReport> {
    let setup = setup.inner().clone();
    let manager = manager.inner().clone();
    let supervisor = supervisor.inner().clone();
    Ok(setup.run(&app, manager, supervisor, true).await)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn release(tag: &str, names: &[&str]) -> GhRelease {
        GhRelease {
            tag_name: tag.into(),
            draft: false,
            assets: names
                .iter()
                .map(|name| GhAsset {
                    name: (*name).into(),
                    browser_download_url: format!("https://example.test/{name}"),
                    size: 1,
                })
                .collect(),
        }
    }

    fn profile(os: &str, arch: &str, backend: Option<&str>) -> PlatformProfile {
        PlatformProfile {
            os: os.into(),
            arch: arch.into(),
            cpu_avx2: true,
            apple_silicon: os == "macos" && arch == "aarch64",
            gpus: backend
                .map(|backend| {
                    vec![GpuInfo {
                        vendor: "test".into(),
                        backend: backend.into(),
                        name: "test GPU".into(),
                        cuda_version: (backend == "cuda").then(|| "12.8".into()),
                        integrated: false,
                    }]
                })
                .unwrap_or_default(),
            preferred_backend: backend.unwrap_or("cpu").into(),
        }
    }

    #[test]
    fn compat_manifest_is_optional_and_normalized() {
        // No manifest: nothing is overridden and no tag is blocked.
        assert_eq!(
            compat_rules_from(&CompatManifest::default()),
            CompatRules {
                source_available: true,
                ..CompatRules::default()
            }
        );

        let rules = compat_rules_from(&CompatManifest {
            recommended_llama_tag: Some("  b12900 ".into()),
            blocked_llama_tags: vec![" b13000 ".into(), String::new(), "b13000".into()],
            vulkan_broken_above_build: Some(12_500),
            vulkan_fixed_in_build: Some(13_132),
        });
        assert_eq!(rules.recommended_tag.as_deref(), Some("b12900"));
        assert_eq!(rules.blocked_tags, vec!["b13000".to_string()]);
        assert_eq!(rules.vulkan_limit, Some(12_500));
        assert_eq!(rules.vulkan_fixed, Some(13_132));

        // A zero would disable the Vulkan KV guard entirely, so it is ignored.
        let zero = compat_rules_from(&CompatManifest {
            vulkan_broken_above_build: Some(0),
            vulkan_fixed_in_build: Some(0),
            ..CompatManifest::default()
        });
        assert_eq!(zero.vulkan_limit, None);
        assert_eq!(zero.vulkan_fixed, None);
    }

    #[test]
    fn blocked_llama_tags_are_skipped_and_reported() {
        let rules = compat_rules_from(&CompatManifest {
            blocked_llama_tags: vec!["b13000".into(), "b12900".into()],
            ..CompatManifest::default()
        });
        let machine = profile("linux", "x86_64", Some("vulkan"));
        let ordered = vec![
            release("b13000", &["llama-b13000-bin-ubuntu-vulkan-x64.tar.gz"]),
            release("b12900", &["llama-b12900-bin-ubuntu-vulkan-x64.tar.gz"]),
            release("b12800", &["llama-b12800-bin-ubuntu-x64.tar.gz"]),
        ];

        let chosen = choose_resolution(ordered, &machine, "b13000", &rules, Vec::new())
            .expect("a non-blocked release should remain");
        assert_eq!(chosen.release.tag_name, "b12800");
        assert_eq!(
            chosen.skipped,
            vec!["b13000".to_string(), "b12900".to_string()]
        );
        assert!(chosen.fallback, "the pinned tag was skipped");
    }

    #[test]
    fn blocked_newest_release_falls_back_to_the_pinned_baseline() {
        let rules = compat_rules_from(&CompatManifest {
            blocked_llama_tags: vec!["b13000".into()],
            ..CompatManifest::default()
        });
        let machine = profile("linux", "x86_64", None);
        let ordered = vec![
            release("b13000", &["llama-b13000-bin-ubuntu-x64.tar.gz"]),
            release(
                KNOWN_GOOD_LLAMA_TAG,
                &["llama-b12236-bin-ubuntu-x64.tar.gz"],
            ),
        ];

        let chosen = choose_resolution(ordered, &machine, KNOWN_GOOD_LLAMA_TAG, &rules, Vec::new())
            .expect("the baseline should be usable");
        assert_eq!(chosen.release.tag_name, KNOWN_GOOD_LLAMA_TAG);
        assert_eq!(chosen.stable_tag, KNOWN_GOOD_LLAMA_TAG);
        assert_eq!(chosen.skipped, vec!["b13000".to_string()]);
        assert!(!chosen.fallback);
    }

    #[test]
    fn selects_cuda_for_compatible_linux_and_keeps_cpu_fallback() {
        let release = release(
            "b1",
            &[
                "cudart-llama-b1-bin-ubuntu-cuda-12.8-x64.tar.gz",
                "llama-b1-bin-ubuntu-cuda-12.8-x64.tar.gz",
                "llama-b1-bin-ubuntu-cuda-13.5-x64.tar.gz",
                "llama-b1-bin-ubuntu-vulkan-x64.tar.gz",
                "llama-b1-bin-ubuntu-x64.tar.gz",
                "llama-b1-bin-macos-arm64.tar.gz",
                "llama-b1-ui.tar.gz",
            ],
        );
        let candidates =
            select_llama_candidates(&release, &profile("linux", "x86_64", Some("cuda")))
                .expect("candidate list");
        assert_eq!(candidates[0].backend, "cuda");
        assert_eq!(
            candidates[0].asset.name,
            "llama-b1-bin-ubuntu-cuda-12.8-x64.tar.gz"
        );
        assert_eq!(
            candidates.last().unwrap().asset.name,
            "llama-b1-bin-ubuntu-x64.tar.gz"
        );
        assert!(!candidates
            .iter()
            .any(|candidate| candidate.asset.name.contains("cudart")));
    }

    #[test]
    fn cuda_builds_pin_the_matching_cudart_runtime() {
        let release = release(
            "b1",
            &[
                "cudart-llama-b1-bin-ubuntu-cuda-12.8-x64.tar.gz",
                "cudart-llama-b1-bin-ubuntu-cuda-13.5-x64.tar.gz",
                "llama-b1-bin-ubuntu-cuda-12.8-x64.tar.gz",
                "llama-b1-bin-ubuntu-x64.tar.gz",
            ],
        );
        let candidates =
            select_llama_candidates(&release, &profile("linux", "x86_64", Some("cuda")))
                .expect("candidate list");
        assert_eq!(candidates[0].backend, "cuda");
        assert_eq!(
            candidates[0]
                .runtime
                .as_ref()
                .map(|asset| asset.name.as_str()),
            Some("cudart-llama-b1-bin-ubuntu-cuda-12.8-x64.tar.gz"),
            "the runtime must match the CUDA build's version exactly"
        );
        assert!(
            candidates
                .iter()
                .find(|candidate| candidate.backend == "cpu")
                .expect("CPU fallback")
                .runtime
                .is_none(),
            "a CPU build must not download CUDA libraries"
        );
    }

    #[test]
    fn a_remembered_gpu_failure_does_not_block_a_missing_binary() {
        let cuda = AssetCandidate {
            backend: "cuda".into(),
            asset: GhAsset {
                name: "llama-b1-bin-ubuntu-cuda-12.8-x64.tar.gz".into(),
                browser_download_url: "https://example.test/cuda".into(),
                size: 1,
            },
            runtime: None,
        };
        let cpu = AssetCandidate {
            backend: "cpu".into(),
            asset: GhAsset {
                name: "llama-b1-bin-ubuntu-x64.tar.gz".into(),
                browser_download_url: "https://example.test/cpu".into(),
                size: 1,
            },
            runtime: None,
        };
        let marker = GpuFallbackMarker {
            asset: cuda.asset.name.clone(),
            at_ms: 0,
        };
        assert!(skips_remembered_gpu_failure(
            true,
            false,
            &cuda,
            Some(&marker)
        ));
        assert!(
            !skips_remembered_gpu_failure(false, false, &cuda, Some(&marker)),
            "a deleted binary must be allowed to retry the GPU build"
        );
        assert!(!skips_remembered_gpu_failure(
            true,
            true,
            &cuda,
            Some(&marker)
        ));
        assert!(!skips_remembered_gpu_failure(
            true,
            false,
            &cpu,
            Some(&marker)
        ));
        let mut other = cuda.clone();
        other.asset.name = "llama-b1-bin-ubuntu-cuda-13.5-x64.tar.gz".into();
        assert!(!skips_remembered_gpu_failure(
            true,
            false,
            &other,
            Some(&marker)
        ));
    }

    #[test]
    fn windows_cudart_archives_pair_without_a_build_number() {
        let release = release(
            "b2",
            &[
                "cudart-llama-bin-win-cuda-12.4-x64.zip",
                "cudart-llama-bin-win-cuda-13.5-x64.zip",
                "llama-b2-bin-win-cuda-12.4-x64.zip",
                "llama-b2-bin-win-cpu-x64.zip",
            ],
        );
        let candidates =
            select_llama_candidates(&release, &profile("windows", "x86_64", Some("cuda")))
                .expect("candidate list");
        assert_eq!(
            candidates[0]
                .runtime
                .as_ref()
                .map(|asset| asset.name.as_str()),
            Some("cudart-llama-bin-win-cuda-12.4-x64.zip")
        );
    }

    #[test]
    fn selects_arm64_windows_vulkan_and_cpu() {
        let release = release(
            "b2",
            &[
                "llama-b2-bin-win-vulkan-arm64.zip",
                "llama-b2-bin-win-cpu-arm64.zip",
                "llama-b2-bin-win-vulkan-x64.zip",
                "llama-b2-bin-win-cpu-x64.zip",
            ],
        );
        let candidates =
            select_llama_candidates(&release, &profile("windows", "aarch64", Some("vulkan")))
                .expect("candidate list");
        assert_eq!(
            candidates[0].asset.name,
            "llama-b2-bin-win-vulkan-arm64.zip"
        );
        assert_eq!(candidates[1].asset.name, "llama-b2-bin-win-cpu-arm64.zip");
    }

    #[test]
    fn selects_macos_metal_archive_without_a_backend_token() {
        let release = release(
            "b3",
            &[
                "llama-b3-bin-macos-arm64.tar.gz",
                "llama-b3-bin-macos-x64.tar.gz",
            ],
        );
        let candidates = select_llama_candidates(&release, &profile("macos", "aarch64", None))
            .expect("candidate list");
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].backend, "metal");
        assert_eq!(candidates[0].asset.name, "llama-b3-bin-macos-arm64.tar.gz");
    }

    #[test]
    fn no_asset_selection_when_cuda_driver_is_too_old() {
        let release = release(
            "b4",
            &[
                "llama-b4-bin-ubuntu-cuda-13.5-x64.tar.gz",
                "llama-b4-bin-ubuntu-x64.tar.gz",
            ],
        );
        let mut machine = profile("linux", "x86_64", Some("cuda"));
        machine.gpus[0].cuda_version = Some("12.8".into());
        let candidates = select_llama_candidates(&release, &machine).expect("candidate list");
        assert_eq!(candidates[0].backend, "cpu");
        assert_eq!(candidates[0].asset.name, "llama-b4-bin-ubuntu-x64.tar.gz");
    }

    #[test]
    fn janas_asset_is_platform_specific_and_excludes_diagnostics() {
        let release = release(
            "v1",
            &[
                "janas-diag-linux-x86_64.tar.gz",
                "janas-linux-x86_64.tar.gz",
                "janas-windows-x86_64.zip",
            ],
        );
        assert_eq!(
            release
                .assets
                .iter()
                .find(|asset| is_janas_asset(&asset.name, &profile("linux", "x86_64", None)))
                .unwrap()
                .name,
            "janas-linux-x86_64.tar.gz"
        );
        assert!(release
            .assets
            .iter()
            .find(|asset| is_janas_asset(&asset.name, &profile("macos", "aarch64", None)))
            .is_none());
    }

    #[test]
    fn parses_cuda_version_from_nvidia_smi_output() {
        assert_eq!(
            parse_cuda_version(
                "| NVIDIA-SMI 550.54.14 Driver Version: 550.54.14 CUDA Version: 12.4 |"
            ),
            Some("12.4".into())
        );
        assert_eq!(parse_cuda_version("no gpu here"), None);
    }

    #[test]
    fn parses_vulkan_integrated_and_discrete_devices() {
        let integrated = r#"
Devices:
========
GPU0:
	apiVersion         = 1.4.318
	vendorID           = 0x1002
	deviceType         = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
	deviceName         = AMD Radeon 660M (RADV REMBRANDT)
	deviceUUID         = 00000000-0300-0000-0000-000000000000
GPU1:
	deviceType         = PHYSICAL_DEVICE_TYPE_CPU
	deviceName         = llvmpipe (LLVM 20.1.2, 256 bits)
"#;
        assert_eq!(
            parse_vulkan_summary(integrated),
            Some(("AMD Radeon 660M (RADV REMBRANDT)".into(), true))
        );
        let discrete = r#"
Devices:
========
GPU0:
	deviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
	deviceName         = NVIDIA GeForce RTX 4070
"#;
        assert_eq!(
            parse_vulkan_summary(discrete),
            Some(("NVIDIA GeForce RTX 4070".into(), false))
        );
        assert_eq!(parse_vulkan_summary("no devices"), None);
    }

    #[test]
    fn parses_rocm_gpu_agent_and_rejects_cpu_only_output() {
        let output = r#"
*******
Agent 1
*******
  Name:                    AMD Ryzen 7 7840HS w/ Radeon 780M Graphics
  Uuid:                    CPU-XX
  Marketing Name:          AMD Ryzen 7 7840HS w/ Radeon 780M Graphics
  Vendor Name:             CPU
  Device Type:             CPU

*******
Agent 2
*******
  Name:                    gfx1103
  Uuid:                    GPU-XX
  Marketing Name:          AMD Radeon 780M Graphics
  Vendor Name:             AMD
  Device Type:             GPU
"#;
        assert_eq!(
            parse_rocm_gpu_name(output),
            Some("AMD Radeon 780M Graphics".into())
        );
        let cpu_only = output.split("Agent 2").next().unwrap_or(output);
        assert_eq!(parse_rocm_gpu_name(cpu_only), None);
        assert_eq!(parse_rocm_gpu_name("rocminfo: command not found"), None);
        assert_eq!(
            parse_rocm_gpu_name("Agent 1\nName: gfx1037\nDevice Type: GPU\n"),
            Some("gfx1037".into())
        );
    }

    #[test]
    fn github_url_contains_the_api_path_exactly_once() {
        assert_eq!(
            github_url("repos/ggml-org/llama.cpp/releases/latest"),
            "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
        );
        assert!(!github_url("repos/prabanta-dev/janas/releases/latest").contains("/repos/repos/"));
    }

    #[cfg(unix)]
    #[test]
    fn janas_install_backs_up_and_restores_the_previous_binary() {
        use std::os::unix::fs::PermissionsExt;

        let root = std::env::temp_dir().join(format!("janas-provision-test-{}", Uuid::new_v4()));
        let bin = root.join("bin");
        fs::create_dir_all(&bin).expect("create managed bin");
        let target = bin.join("janas-chat");
        fs::write(&target, "#!/bin/sh\nprintf 'old\\n'\n").expect("write old binary");
        fs::set_permissions(&target, fs::Permissions::from_mode(0o755)).expect("chmod old");
        let source = root.join("incoming-janas-chat");
        fs::write(&source, "#!/bin/sh\nprintf 'new\\n'\n").expect("write new binary");

        let prepared =
            prepare_janas_install(&bin, "janas-chat", &source, &[]).expect("prepare Janas install");
        assert_eq!(
            fs::read_to_string(&target).unwrap(),
            "#!/bin/sh\nprintf 'new\\n'\n"
        );
        assert!(prepared.backup.as_ref().expect("backup").exists());

        restore_janas_install(&prepared).expect("restore Janas binary");
        assert_eq!(
            fs::read_to_string(&target).unwrap(),
            "#!/bin/sh\nprintf 'old\\n'\n"
        );
        assert_ne!(
            fs::metadata(&target).unwrap().permissions().mode() & 0o111,
            0,
            "restored binary must stay executable"
        );

        let _ = fs::remove_dir_all(root);
    }
}
