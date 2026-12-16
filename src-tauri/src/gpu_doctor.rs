//! One-click diagnosis of the llama.cpp GPU path.
//!
//! The setup report answers "what was installed", and the fit estimator answers
//! "what should fit". This module joins those facts to the live launch and the
//! managed runtime libraries, then turns the common failure modes into a short
//! list of checks with fixes. It only reads local state; nothing is uploaded.

use std::{
    fs,
    process::Command,
    sync::Arc,
};

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, State};

use crate::{
    engines::{managed_bin_dir, ActiveEngineInfo, EngineKind, EngineSupervisor},
    error::{AppError, AppResult},
    fit::{hardware_profile, GpuBackend, HardwareProfile},
    provision::{GpuInfo, PlatformProfile, Provisioner, SetupReport, SetupStatus},
    settings::{AppSettings, SettingsStore, AUTO_GPU_LAYERS},
    util::now_ms,
};

const GIB: u64 = 1024 * 1024 * 1024;
const LOW_VRAM_HEADROOM: u64 = 3 * GIB / 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuDoctorStatus {
    Ok,
    Warn,
    Fail,
    Info,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuDoctorCheck {
    pub id: String,
    pub label: String,
    pub status: GpuDoctorStatus,
    pub detail: String,
    pub fix: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuDoctorReport {
    pub generated_at_ms: u64,
    pub overall: GpuDoctorStatus,
    pub summary: String,
    pub hardware: HardwareProfile,
    pub gpus: Vec<GpuInfo>,
    pub preferred_backend: String,
    pub installed_asset: Option<String>,
    pub installed_backend: String,
    pub active_engine: Option<ActiveEngineInfo>,
    pub checks: Vec<GpuDoctorCheck>,
}

#[tauri::command]
pub async fn run_gpu_doctor(
    app: AppHandle,
    store: State<'_, Arc<SettingsStore>>,
    setup: State<'_, Arc<Provisioner>>,
    supervisor: State<'_, Arc<EngineSupervisor>>,
) -> AppResult<GpuDoctorReport> {
    let settings = store.get();
    let setup_report = setup.report();
    let active = supervisor.active_info().await;
    let probe_app = app.clone();

    let (hardware, runtime, driver) = tauri::async_runtime::spawn_blocking(move || {
        (
            hardware_profile(),
            runtime_libraries(&probe_app),
            nvidia_driver(),
        )
    })
    .await
    .map_err(|error| AppError::message(format!("The GPU check could not finish: {error}")))?;

    Ok(build_report(
        &settings,
        setup_report,
        active,
        hardware,
        runtime,
        driver,
    ))
}

fn runtime_libraries(app: &AppHandle) -> Vec<String> {
    let mut names = Vec::new();
    if let Ok(bin) = managed_bin_dir(app) {
        if let Ok(entries) = fs::read_dir(bin) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                let lower = name.to_ascii_lowercase();
                if lower.contains("cudart") || lower.contains("cublas") {
                    names.push(name);
                }
            }
        }
    }
    if let Ok(output) = Command::new("ldconfig").arg("-p").output() {
        if output.status.success() {
            for line in String::from_utf8_lossy(&output.stdout).lines() {
                let lower = line.to_ascii_lowercase();
                if lower.contains("libcudart") {
                    names.push(line.trim().to_string());
                    break;
                }
            }
        }
    }
    names.sort();
    names.dedup();
    names
}

fn nvidia_driver() -> Option<String> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=driver_version",
            "--format=csv,noheader",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty() && !line.eq_ignore_ascii_case("N/A"))
        .map(str::to_string)
}

fn build_report(
    settings: &AppSettings,
    setup: SetupReport,
    active: Option<ActiveEngineInfo>,
    hardware: HardwareProfile,
    runtime: Vec<String>,
    driver: Option<String>,
) -> GpuDoctorReport {
    let platform = setup.platform.clone().unwrap_or_else(PlatformProfile::default);
    let gpus = platform.gpus.clone();
    let installed_asset = setup.llama_release.as_ref().map(|release| release.asset.clone());
    let installed_backend = installed_asset
        .as_deref()
        .map(backend_from_asset)
        .unwrap_or("unknown")
        .to_string();
    let gpu_present = hardware.gpu_backend != GpuBackend::None
        || gpus.iter().any(|gpu| !gpu.name.trim().is_empty());
    let backend_label = backend_label(hardware.gpu_backend);
    let gpu_name = hardware
        .gpu_name
        .clone()
        .or_else(|| gpus.first().map(|gpu| gpu.name.clone()))
        .unwrap_or_else(|| "GPU".into());

    let mut checks = Vec::new();

    checks.push(if gpu_present {
        GpuDoctorCheck {
            id: "gpu".into(),
            label: "GPU detected".into(),
            status: GpuDoctorStatus::Ok,
            detail: format!(
                "{} · {} backend · {} VRAM",
                gpu_name,
                backend_label,
                format_bytes(hardware.vram_total_bytes)
            ),
            fix: None,
        }
    } else {
        GpuDoctorCheck {
            id: "gpu".into(),
            label: "GPU detected".into(),
            status: GpuDoctorStatus::Fail,
            detail: "No usable GPU was detected, so llama.cpp will run on the CPU.".into(),
            fix: Some(
                "Install the vendor driver (NVIDIA, AMD or Intel), then re-run Automatic engine setup."
                    .into(),
            ),
        }
    });

    checks.push(if !gpu_present {
        GpuDoctorCheck {
            id: "driver".into(),
            label: "Driver check".into(),
            status: GpuDoctorStatus::Info,
            detail: "Skipped because no GPU was detected.".into(),
            fix: None,
        }
    } else if hardware.gpu_backend == GpuBackend::Cuda {
        match driver {
            Some(version) => GpuDoctorCheck {
                id: "driver".into(),
                label: "NVIDIA driver".into(),
                status: GpuDoctorStatus::Ok,
                detail: format!("nvidia-smi reports driver {version}."),
                fix: None,
            },
            None => GpuDoctorCheck {
                id: "driver".into(),
                label: "NVIDIA driver".into(),
                status: GpuDoctorStatus::Warn,
                detail: "A CUDA-capable GPU was detected, but nvidia-smi did not return a driver version.".into(),
                fix: Some(
                    "Update or reinstall the NVIDIA driver, then reboot and run this check again."
                        .into(),
                ),
            },
        }
    } else {
        GpuDoctorCheck {
            id: "driver".into(),
            label: "Driver check".into(),
            status: GpuDoctorStatus::Ok,
            detail: format!("The {backend_label} backend is available."),
            fix: None,
        }
    });

    checks.push(match installed_asset.as_deref() {
        Some(asset) if gpu_present && installed_backend == "cpu" => GpuDoctorCheck {
            id: "backend".into(),
            label: "llama.cpp build".into(),
            status: GpuDoctorStatus::Fail,
            detail: format!(
                "The installed CPU-only build ({asset}) cannot use the detected {} GPU.",
                backend_label
            ),
            fix: Some(
                "Open Settings → Automatic engine setup and re-run it to install the accelerator build."
                    .into(),
            ),
        },
        Some(asset) if gpu_present && installed_backend == "unknown" => GpuDoctorCheck {
            id: "backend".into(),
            label: "llama.cpp build".into(),
            status: GpuDoctorStatus::Warn,
            detail: format!("Could not tell which backend {asset} targets."),
            fix: Some(
                "Re-run Automatic engine setup so the release asset can be selected for this machine."
                    .into(),
            ),
        },
        Some(asset) => GpuDoctorCheck {
            id: "backend".into(),
            label: "llama.cpp build".into(),
            status: GpuDoctorStatus::Ok,
            detail: format!(
                "Installed asset: {asset} ({} build).",
                if installed_backend == "unknown" {
                    "unknown"
                } else {
                    installed_backend.as_str()
                }
            ),
            fix: None,
        },
        None => GpuDoctorCheck {
            id: "backend".into(),
            label: "llama.cpp build".into(),
            status: GpuDoctorStatus::Warn,
            detail: "No llama.cpp release is recorded in the setup report.".into(),
            fix: Some(
                "Open Settings → Automatic engine setup and re-run it to install llama.cpp.".into(),
            ),
        },
    });

    let cudart = runtime
        .iter()
        .any(|name| name.to_ascii_lowercase().contains("cudart"));
    checks.push(if !gpu_present {
        GpuDoctorCheck {
            id: "runtime".into(),
            label: "CUDA runtime".into(),
            status: GpuDoctorStatus::Info,
            detail: "Not needed without a GPU.".into(),
            fix: None,
        }
    } else if hardware.gpu_backend == GpuBackend::Cuda {
        if cudart {
            GpuDoctorCheck {
                id: "runtime".into(),
                label: "CUDA runtime".into(),
                status: GpuDoctorStatus::Ok,
                detail: format!(
                    "cudart is available: {}.",
                    runtime
                        .iter()
                        .find(|name| name.to_ascii_lowercase().contains("cudart"))
                        .cloned()
                        .unwrap_or_else(|| "managed runtime".into())
                ),
                fix: None,
            }
        } else {
            GpuDoctorCheck {
                id: "runtime".into(),
                label: "CUDA runtime".into(),
                status: GpuDoctorStatus::Fail,
                detail: "The CUDA build needs cudart, but no CUDA runtime library was found in the managed bin folder or ldconfig.".into(),
                fix: Some(
                    "Re-run Automatic engine setup; it installs the matching cudart archive. If the issue remains, install the CUDA runtime package for this driver."
                        .into(),
                ),
            }
        }
    } else {
        GpuDoctorCheck {
            id: "runtime".into(),
            label: "CUDA runtime".into(),
            status: GpuDoctorStatus::Info,
            detail: format!("Not required for the {backend_label} backend."),
            fix: None,
        }
    });

    checks.push(if active.as_ref().map(|info| info.kind) == Some(EngineKind::Janas) {
        GpuDoctorCheck {
            id: "offload".into(),
            label: "GPU offload".into(),
            status: GpuDoctorStatus::Info,
            detail: "Janas is active; this check applies to llama.cpp launches.".into(),
            fix: None,
        }
    } else if !gpu_present {
        GpuDoctorCheck {
            id: "offload".into(),
            label: "GPU offload".into(),
            status: GpuDoctorStatus::Info,
            detail: "Offload does not apply while running on the CPU.".into(),
            fix: None,
        }
    } else if settings.llama_gpu_layers == 0 {
        GpuDoctorCheck {
            id: "offload".into(),
            label: "GPU offload".into(),
            status: GpuDoctorStatus::Fail,
            detail: "llama.cpp is explicitly set to 0 GPU layers, so every token runs on the CPU.".into(),
            fix: Some(
                "Set Settings → llama.cpp engine → GPU offload to Auto, or run Auto-Tune.".into(),
            ),
        }
    } else if settings.llama_gpu_layers == AUTO_GPU_LAYERS {
        GpuDoctorCheck {
            id: "offload".into(),
            label: "GPU offload".into(),
            status: GpuDoctorStatus::Ok,
            detail: "Offload is Auto: llama.cpp fits as many layers as the free VRAM allows.".into(),
            fix: None,
        }
    } else {
        GpuDoctorCheck {
            id: "offload".into(),
            label: "GPU offload".into(),
            status: GpuDoctorStatus::Ok,
            detail: format!(
                "{} layer{} explicitly offloaded.",
                settings.llama_gpu_layers,
                if settings.llama_gpu_layers == 1 { "" } else { "s" }
            ),
            fix: Some(
                "Auto can fit the remaining layers to this machine; try it if usage is below the GPU's capacity."
                    .into(),
            ),
        }
    });

    checks.push(if !gpu_present {
        GpuDoctorCheck {
            id: "vram".into(),
            label: "VRAM headroom".into(),
            status: GpuDoctorStatus::Info,
            detail: "No VRAM to report.".into(),
            fix: None,
        }
    } else if hardware.vram_total_bytes == 0 {
        GpuDoctorCheck {
            id: "vram".into(),
            label: "VRAM headroom".into(),
            status: GpuDoctorStatus::Warn,
            detail: "The driver did not publish a VRAM total, so fit estimates will be conservative.".into(),
            fix: Some(
                "Update the GPU driver or use a desktop session that exposes the DRM memory counters."
                    .into(),
            ),
        }
    } else if hardware.vram_free_bytes == 0 {
        GpuDoctorCheck {
            id: "vram".into(),
            label: "VRAM headroom".into(),
            status: GpuDoctorStatus::Info,
            detail: format!(
                "{} total; the driver did not publish a free-memory counter.",
                format_bytes(hardware.vram_total_bytes)
            ),
            fix: None,
        }
    } else if hardware.vram_free_bytes < LOW_VRAM_HEADROOM {
        GpuDoctorCheck {
            id: "vram".into(),
            label: "VRAM headroom".into(),
            status: GpuDoctorStatus::Warn,
            detail: format!(
                "Only {} free of {}. A large context or another GPU app can force llama.cpp onto the CPU.",
                format_bytes(hardware.vram_free_bytes),
                format_bytes(hardware.vram_total_bytes)
            ),
            fix: Some(
                "Close other GPU-heavy apps, lower the context size, or let Auto-Tune choose a smaller offload."
                    .into(),
            ),
        }
    } else {
        GpuDoctorCheck {
            id: "vram".into(),
            label: "VRAM headroom".into(),
            status: GpuDoctorStatus::Ok,
            detail: format!(
                "{} free of {}.",
                format_bytes(hardware.vram_free_bytes),
                format_bytes(hardware.vram_total_bytes)
            ),
            fix: None,
        }
    });

    checks.push(match &active {
        Some(info) if info.kind == EngineKind::Janas => GpuDoctorCheck {
            id: "engine".into(),
            label: "Running engine".into(),
            status: GpuDoctorStatus::Info,
            detail: "Janas is running. This doctor checks the llama.cpp GPU path; Janas manages its own placement.".into(),
            fix: None,
        },
        Some(info) => GpuDoctorCheck {
            id: "engine".into(),
            label: "Running engine".into(),
            status: if info.warning.is_some() {
                GpuDoctorStatus::Warn
            } else {
                GpuDoctorStatus::Ok
            },
            detail: format!(
                "llama.cpp pid {} · {} · {} context{}",
                info.pid,
                info.model,
                info.context_window,
                info.warning
                    .as_ref()
                    .map(|warning| format!(" · {warning}"))
                    .unwrap_or_default()
            ),
            fix: info.warning.as_ref().map(|_| {
                "Open the engine logs for the adapter warning, or re-run Automatic engine setup to repair the binary."
                    .to_string()
            }),
        },
        None => GpuDoctorCheck {
            id: "engine".into(),
            label: "Running engine".into(),
            status: GpuDoctorStatus::Info,
            detail: "The engine is not running. Start it to verify the GPU path.".into(),
            fix: Some("Start llama.cpp from the chat engine panel, then run this check again.".into()),
        },
    });

    if gpu_present && settings.llama_launch_step != "auto" {
        checks.push(GpuDoctorCheck {
            id: "fallback".into(),
            label: "Last launch fallback".into(),
            status: GpuDoctorStatus::Warn,
            detail: format!(
                "The last llama.cpp launch used the \"{}\" fallback rung instead of the full GPU rung.",
                settings.llama_launch_step
            ),
            fix: Some(
                "Open the engine logs to see why the GPU launch failed. A driver or KV-cache issue is the usual cause."
                    .into(),
            ),
        });
    }

    let setup_warnings = setup
        .warnings
        .iter()
        .take(3)
        .cloned()
        .collect::<Vec<_>>()
        .join(" · ");
    let setup_check = match setup.status {
        SetupStatus::Ready => GpuDoctorCheck {
            id: "setup".into(),
            label: "Engine setup".into(),
            status: GpuDoctorStatus::Ok,
            detail: setup.message.clone(),
            fix: None,
        },
        SetupStatus::Degraded => GpuDoctorCheck {
            id: "setup".into(),
            label: "Engine setup".into(),
            status: GpuDoctorStatus::Warn,
            detail: if setup_warnings.is_empty() {
                setup.message.clone()
            } else {
                format!("{} {}", setup.message, setup_warnings)
            },
            fix: Some(
                "Open Settings → Automatic engine setup and re-run it; tools already in the bin folder remain usable."
                    .into(),
            ),
        },
        SetupStatus::Failed => GpuDoctorCheck {
            id: "setup".into(),
            label: "Engine setup".into(),
            status: GpuDoctorStatus::Fail,
            detail: if setup_warnings.is_empty() {
                setup.message.clone()
            } else {
                format!("{} {}", setup.message, setup_warnings)
            },
            fix: Some(
                "Open Settings → Automatic engine setup, run it again, and check the logs if it still fails."
                    .into(),
            ),
        },
        SetupStatus::Idle | SetupStatus::Running => GpuDoctorCheck {
            id: "setup".into(),
            label: "Engine setup".into(),
            status: GpuDoctorStatus::Info,
            detail: setup.message.clone(),
            fix: None,
        },
    };
    checks.push(setup_check);

    let overall = if checks.iter().any(|check| check.status == GpuDoctorStatus::Fail) {
        GpuDoctorStatus::Fail
    } else if checks.iter().any(|check| check.status == GpuDoctorStatus::Warn) {
        GpuDoctorStatus::Warn
    } else {
        GpuDoctorStatus::Ok
    };
    let summary = match checks
        .iter()
        .find(|check| check.status == overall)
        .map(|check| check.detail.clone())
    {
        Some(detail) if overall == GpuDoctorStatus::Fail => format!("A blocker was found: {detail}"),
        Some(detail) if overall == GpuDoctorStatus::Warn => {
            format!("The GPU path works with a caveat: {detail}")
        }
        Some(_) => "The GPU path looks healthy.".into(),
        None => "The GPU path looks healthy.".into(),
    };

    GpuDoctorReport {
        generated_at_ms: now_ms(),
        overall,
        summary,
        hardware,
        gpus,
        preferred_backend: platform.preferred_backend,
        installed_asset,
        installed_backend,
        active_engine: active,
        checks,
    }
}

fn backend_from_asset(asset: &str) -> &'static str {
    let lower = asset.to_ascii_lowercase();
    if lower.contains("cuda") {
        "cuda"
    } else if lower.contains("rocm") {
        "rocm"
    } else if lower.contains("vulkan") {
        "vulkan"
    } else if lower.contains("metal") {
        "metal"
    } else if lower.contains("cpu") || lower.contains("llama") {
        // The CPU assets are named `llama-b...-bin-ubuntu-x64.zip` (and the
        // Windows/macOS equivalents) without an accelerator marker. Any
        // accelerator asset was caught above.
        "cpu"
    } else {
        "unknown"
    }
}

fn backend_label(backend: GpuBackend) -> &'static str {
    match backend {
        GpuBackend::Cuda => "CUDA",
        GpuBackend::Rocm => "ROCm",
        GpuBackend::Vulkan => "Vulkan",
        GpuBackend::Metal => "Metal",
        GpuBackend::None => "CPU",
    }
}

fn format_bytes(bytes: u64) -> String {
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    if bytes == 0 {
        "unknown".into()
    } else if (bytes as f64) < GIB {
        format!("{:.0} MB", bytes as f64 / MIB)
    } else {
        format!("{:.1} GB", bytes as f64 / GIB)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provision::ReleaseChoice;

    fn cuda_machine() -> HardwareProfile {
        HardwareProfile {
            os: "linux".into(),
            arch: "x86_64".into(),
            gpu_backend: GpuBackend::Cuda,
            gpu_name: Some("NVIDIA GeForce GTX 1660 Ti".into()),
            vram_total_bytes: 6 * GIB,
            vram_free_bytes: 4 * GIB,
            ..HardwareProfile::default()
        }
    }

    fn cuda_setup() -> SetupReport {
        let mut platform = PlatformProfile::default();
        platform.preferred_backend = "cuda".into();
        platform.gpus.push(GpuInfo {
            vendor: "nvidia".into(),
            backend: "cuda".into(),
            name: "NVIDIA GeForce GTX 1660 Ti".into(),
            cuda_version: Some("12.4".into()),
            integrated: false,
        });
        SetupReport {
            status: SetupStatus::Ready,
            message: "Managed engines are ready.".into(),
            platform: Some(platform),
            llama_release: Some(ReleaseChoice {
                asset: "llama-b12236-bin-ubuntu-x64-cuda.zip".into(),
                ..ReleaseChoice::default()
            }),
            ..SetupReport::default()
        }
    }

    fn report_for(settings: &AppSettings, hardware: HardwareProfile, runtime: Vec<&str>) -> GpuDoctorReport {
        build_report(
            settings,
            cuda_setup(),
            None,
            hardware,
            runtime.into_iter().map(str::to_string).collect(),
            Some("550.54.14".into()),
        )
    }

    fn check<'a>(report: &'a GpuDoctorReport, id: &str) -> &'a GpuDoctorCheck {
        report
            .checks
            .iter()
            .find(|check| check.id == id)
            .expect("check exists")
    }

    #[test]
    fn recognises_backend_assets() {
        assert_eq!(backend_from_asset("llama-cuda-12.4.zip"), "cuda");
        assert_eq!(backend_from_asset("llama-rocm.zip"), "rocm");
        assert_eq!(backend_from_asset("llama-vulkan.zip"), "vulkan");
        assert_eq!(backend_from_asset("llama-cpu.zip"), "cpu");
        assert_eq!(backend_from_asset("llama.zip"), "cpu");
        assert_eq!(backend_from_asset("runtime.zip"), "unknown");
    }

    #[test]
    fn healthy_cuda_report_is_ok() {
        let mut settings = AppSettings::default();
        settings.llama_gpu_layers = AUTO_GPU_LAYERS;
        let report = report_for(&settings, cuda_machine(), vec!["libcudart.so.12"]);
        assert_eq!(report.overall, GpuDoctorStatus::Ok);
        assert_eq!(check(&report, "runtime").status, GpuDoctorStatus::Ok);
        assert_eq!(check(&report, "offload").status, GpuDoctorStatus::Ok);
    }

    #[test]
    fn missing_cudart_is_a_blocker() {
        let settings = AppSettings::default();
        let report = report_for(&settings, cuda_machine(), vec![]);
        assert_eq!(check(&report, "runtime").status, GpuDoctorStatus::Fail);
        assert_eq!(report.overall, GpuDoctorStatus::Fail);
    }

    #[test]
    fn explicit_zero_offload_is_reported_as_cpu_only() {
        let mut settings = AppSettings::default();
        settings.llama_gpu_layers = 0;
        let report = report_for(&settings, cuda_machine(), vec!["libcudart.so.12"]);
        assert_eq!(check(&report, "offload").status, GpuDoctorStatus::Fail);
        assert!(check(&report, "offload").fix.is_some());
    }

    #[test]
    fn cpu_build_on_a_gpu_machine_is_a_failure() {
        let mut setup = cuda_setup();
        setup.llama_release = Some(ReleaseChoice {
            asset: "llama-b12236-bin-ubuntu-x64.zip".into(),
            ..ReleaseChoice::default()
        });
        let settings = AppSettings::default();
        let report = build_report(
            &settings,
            setup,
            None,
            cuda_machine(),
            vec!["libcudart.so.12".into()],
            Some("550.54.14".into()),
        );
        assert_eq!(check(&report, "backend").status, GpuDoctorStatus::Fail);
    }
}
