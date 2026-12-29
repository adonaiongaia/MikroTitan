//! Local machine inspection: hardware telemetry, drive benchmarks, project
//! ingestion, web search, the model library and audio transcription. Everything
//! here talks to the machine or the local engine —
//! no third-party account is involved except the search providers the user
//! explicitly enables.

use std::{
    collections::HashMap,
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{Mutex, OnceLock},
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Manager, State};

use crate::{
    engines::{ActiveEngineInfo, EngineSupervisor},
    error::{AppError, AppResult},
    settings::{expand_home, AppSettings, SettingsStore},
    util::{now_ms, sha256_file},
};

// ---------------------------------------------------------------------------
// Artifact export
// ---------------------------------------------------------------------------
/// Persist an exported artifact after the native save dialog (or a chat
/// workspace write) has chosen the path. `base64` is used only for PNG data,
/// and a `data:image/...;base64,` prefix is accepted for convenience.
pub fn save_artifact_file(path: &str, contents: &str, base64: bool) -> AppResult<String> {
    const MAX_BYTES: usize = 32 * 1024 * 1024;
    // The webview can only send text or a base64 data URL. Reject an
    // over-large payload before base64 decoding allocates another copy.
    const MAX_INPUT_BYTES: usize = MAX_BYTES * 2;

    let target = path.trim();
    if target.is_empty() {
        return Err(AppError::message("Choose a file path before saving."));
    }
    if target.contains('\0') {
        return Err(AppError::message("That file path is not valid."));
    }
    if contents.len() > MAX_INPUT_BYTES {
        return Err(AppError::message(format!(
            "This artifact is larger than the {} MiB save limit.",
            MAX_BYTES / (1024 * 1024)
        )));
    }

    let bytes = if base64 {
        use base64::{engine::general_purpose::STANDARD, Engine as _};
        let payload = contents
            .split_once(',')
            .filter(|(head, _)| head.starts_with("data:") && head.ends_with(";base64"))
            .map(|(_, body)| body)
            .unwrap_or(contents);
        STANDARD.decode(payload.trim()).map_err(|error| {
            AppError::message(format!("The image data could not be decoded: {error}"))
        })?
    } else {
        contents.as_bytes().to_vec()
    };
    if bytes.len() > MAX_BYTES {
        return Err(AppError::message(format!(
            "This artifact is larger than the {} MiB save limit.",
            MAX_BYTES / (1024 * 1024)
        )));
    }

    let destination = PathBuf::from(target);
    if destination.is_dir() {
        return Err(AppError::message("That path is a directory, not a file."));
    }
    if let Some(parent) = destination.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(&destination, bytes)?;
    Ok(destination.display().to_string())
}

// ---------------------------------------------------------------------------
// Telemetry
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DeviceMetrics {
    pub present: bool,
    pub name: String,
    pub utilization: Option<f32>,
    pub memory_used: Option<u64>,
    pub memory_total: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareSummary {
    pub os: String,
    pub arch: String,
    pub cpu: String,
    pub cores: u32,
    pub mem_total_bytes: u64,
    pub gpu: DeviceMetrics,
    pub npu: DeviceMetrics,
}

/// A snapshot of the machine a benchmark ran on. It is stored with every
/// suite so a report copied months later still says which hardware produced it.
pub fn hardware_summary() -> HardwareSummary {
    let cpu = fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|text| {
            text.lines().find_map(|line| {
                let (key, value) = line.split_once(':')?;
                if key.trim().eq_ignore_ascii_case("model name") {
                    let value = value.trim();
                    (!value.is_empty()).then(|| value.to_string())
                } else {
                    None
                }
            })
        })
        .unwrap_or_else(|| "Unknown CPU".into());
    let meminfo = fs::read_to_string("/proc/meminfo").unwrap_or_default();

    HardwareSummary {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu,
        cores: std::thread::available_parallelism()
            .map(|value| value.get() as u32)
            .unwrap_or(1),
        mem_total_bytes: parse_kib_field(&meminfo, "MemTotal:").unwrap_or(0),
        gpu: gpu_metrics(),
        npu: npu_metrics(),
    }
}

// ---------------------------------------------------------------------------
// CPU topology
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct CpuSlot {
    package: u32,
    core: u32,
    capacity: Option<u32>,
}

/// Count physical performance cores: one thread per physical core, and on a
/// hybrid CPU (Intel P/E cores or Apple Silicon) only the fast cores. SMT
/// hyperthreads and efficiency cores make llama.cpp's CPU MoE compute slower
/// than one thread per P-core, so Auto-Tune passes this count to `--threads`.
/// Falls back to the logical CPU count when the topology cannot be read.
pub fn physical_performance_cores() -> u32 {
    #[cfg(target_os = "linux")]
    if let Some(count) =
        linux_performance_cores(Path::new("/sys/devices/system/cpu"))
    {
        if count > 0 {
            return count.clamp(1, 256);
        }
    }
    #[cfg(target_os = "macos")]
    if let Some(count) = macos_performance_cores() {
        if count > 0 {
            return count.clamp(1, 256);
        }
    }
    std::thread::available_parallelism()
        .map(|value| value.get() as u32)
        .unwrap_or(1)
        .clamp(1, 256)
}

#[cfg(target_os = "linux")]
fn read_u32_file(path: &Path) -> Option<u32> {
    fs::read_to_string(path)
        .ok()
        .and_then(|text| text.trim().parse::<u32>().ok())
}

/// Read the sysfs CPU topology. Online CPUs are grouped by (package, core id)
/// so SMT siblings count once. When `cpu_capacity` exposes heterogeneous cores
/// (P-cores high, E-cores low), only the fastest capacity group is kept.
#[cfg(target_os = "linux")]
fn linux_performance_cores(root: &Path) -> Option<u32> {
    let entries = fs::read_dir(root).ok()?;
    let mut cpus: Vec<CpuSlot> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if name
            .strip_prefix("cpu")
            .and_then(|rest| rest.parse::<u32>().ok())
            .is_none()
        {
            continue;
        }
        let dir = entry.path();
        // cpu0 has no `online` file and is always online.
        if let Ok(online) = fs::read_to_string(dir.join("online")) {
            if online.trim() == "0" {
                continue;
            }
        }
        let Some(core) = read_u32_file(&dir.join("topology/core_id")) else {
            continue;
        };
        let package = read_u32_file(&dir.join("topology/physical_package_id")).unwrap_or(0);
        let capacity = read_u32_file(&dir.join("cpu_capacity"));
        cpus.push(CpuSlot {
            package,
            core,
            capacity,
        });
    }
    if cpus.is_empty() {
        return None;
    }
    let max_capacity = cpus.iter().filter_map(|cpu| cpu.capacity).max();
    let heterogeneous = max_capacity
        .map(|max| {
            max > 0
                && cpus
                    .iter()
                    .any(|cpu| cpu.capacity.map(|capacity| capacity < max).unwrap_or(false))
        })
        .unwrap_or(false);
    let mut cores = std::collections::BTreeSet::new();
    for cpu in &cpus {
        if heterogeneous && cpu.capacity != max_capacity {
            continue;
        }
        cores.insert((cpu.package, cpu.core));
    }
    if cores.is_empty() {
        return None;
    }
    Some(cores.len() as u32)
}

#[cfg(target_os = "macos")]
fn macos_performance_cores() -> Option<u32> {
    for key in ["hw.perflevel0.physicalcpu", "hw.physicalcpu"] {
        let output = Command::new("sysctl").args(["-n", key]).output().ok()?;
        if output.status.success() {
            if let Ok(value) = String::from_utf8_lossy(&output.stdout)
                .trim()
                .parse::<u32>()
            {
                if value > 0 {
                    return Some(value);
                }
            }
        }
    }
    None
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Telemetry {
    pub pid: Option<u32>,
    pub process_rss_bytes: u64,
    pub process_cpu_percent: f32,
    pub read_bytes_per_sec: f64,
    pub read_ops_per_sec: f64,
    pub model_bytes: u64,
    pub model_name: String,
    pub resident_ratio: f32,
    pub cores: u32,
    pub mem_total_bytes: u64,
    pub mem_available_bytes: u64,
    pub gpu: DeviceMetrics,
    pub npu: DeviceMetrics,
    pub sampled_at_ms: u64,
}

#[derive(Clone)]
struct Sample {
    at: Instant,
    read_bytes: u64,
    read_ops: u64,
    cpu_ticks: u64,
    clock_ticks: f64,
}

static LAST_SAMPLE: OnceLock<Mutex<Option<Sample>>> = OnceLock::new();

fn last_sample() -> &'static Mutex<Option<Sample>> {
    LAST_SAMPLE.get_or_init(|| Mutex::new(None))
}

fn read_to_string(path: &str) -> Option<String> {
    fs::read_to_string(path).ok()
}

fn parse_kib_field(contents: &str, key: &str) -> Option<u64> {
    let line = contents.lines().find(|line| line.starts_with(key))?;
    line.split_whitespace()
        .nth(1)
        .and_then(|value| value.parse::<u64>().ok())
        .map(|kib| kib.saturating_mul(1024))
}

/// `/proc/<pid>/io` reports bytes actually read from block devices, which is
/// the closest honest measurement of SSD traffic without root access.
fn process_io(pid: u32) -> Option<(u64, u64)> {
    let contents = read_to_string(&format!("/proc/{pid}/io"))?;
    let read_bytes = contents
        .lines()
        .find_map(|line| line.strip_prefix("read_bytes:"))?
        .trim()
        .parse()
        .ok()?;
    let syscr = contents
        .lines()
        .find_map(|line| line.strip_prefix("syscr:"))?
        .trim()
        .parse()
        .ok()?;
    Some((read_bytes, syscr))
}

fn process_rss(pid: u32) -> u64 {
    read_to_string(&format!("/proc/{pid}/status"))
        .and_then(|contents| parse_kib_field(&contents, "VmRSS:"))
        .unwrap_or(0)
}

/// utime + stime from `/proc/<pid>/stat`, in clock ticks.
fn process_cpu_ticks(pid: u32) -> u64 {
    let Some(stat) = read_to_string(&format!("/proc/{pid}/stat")) else {
        return 0;
    };
    let Some(close) = stat.rfind(')') else {
        return 0;
    };
    let fields: Vec<&str> = stat[close + 1..].split_whitespace().collect();
    let utime = fields
        .get(11)
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(0);
    let stime = fields
        .get(12)
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(0);
    utime.saturating_add(stime)
}

fn clock_ticks_per_second() -> f64 {
    #[cfg(unix)]
    unsafe {
        let ticks = libc::sysconf(libc::_SC_CLK_TCK);
        if ticks > 0 {
            return ticks as f64;
        }
    }
    100.0
}

fn read_sysfs_number(path: &str) -> Option<f64> {
    fs::read_to_string(path).ok()?.trim().parse::<f64>().ok()
}

fn gpu_metrics() -> DeviceMetrics {
    let Ok(entries) = fs::read_dir("/sys/class/drm") else {
        return DeviceMetrics::default();
    };
    let mut cards: Vec<PathBuf> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .map(|name| name.to_string_lossy().starts_with("card"))
                .unwrap_or(false)
        })
        .collect();
    cards.sort();

    for card in cards {
        let device = card.join("device");
        if !device.exists() {
            continue;
        }
        let busy = read_sysfs_number(&device.join("gpu_busy_percent").to_string_lossy())
            .map(|value| value as f32);
        let used = read_sysfs_number(&device.join("mem_info_vram_used").to_string_lossy())
            .map(|value| value as u64);
        let total = read_sysfs_number(&device.join("mem_info_vram_total").to_string_lossy())
            .map(|value| value as u64);
        if busy.is_some() || used.is_some() {
            let name = read_to_string(&device.join("uevent").to_string_lossy())
                .and_then(|text| {
                    text.lines()
                        .find_map(|line| line.strip_prefix("DRIVER="))
                        .map(str::to_string)
                })
                .unwrap_or_else(|| {
                    card.file_name()
                        .map(|name| name.to_string_lossy().to_string())
                        .unwrap_or_else(|| "GPU".into())
                });
            return DeviceMetrics {
                present: true,
                name,
                utilization: busy,
                memory_used: used,
                memory_total: total,
            };
        }
    }
    DeviceMetrics::default()
}

fn npu_metrics() -> DeviceMetrics {
    let Ok(entries) = fs::read_dir("/sys/class/accel") else {
        return DeviceMetrics::default();
    };
    let mut devices: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
    devices.sort();
    for device in devices {
        let base = device.join("device");
        let mut utilization = None;
        for candidate in ["busy_percent", "utilization", "busy", "load"] {
            if let Some(value) =
                read_sysfs_number(&base.join(candidate).to_string_lossy()).filter(|v| *v <= 100.0)
            {
                utilization = Some(value as f32);
                break;
            }
        }
        let name = device
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
            .unwrap_or_else(|| "NPU".into());
        return DeviceMetrics {
            present: true,
            name,
            utilization,
            memory_used: None,
            memory_total: None,
        };
    }
    DeviceMetrics::default()
}

/// Sampling reads `/proc` and sysfs, which can block behind a busy or wedged
/// GPU driver. It runs on the blocking pool so a slow sample can never freeze
/// the webview; the panel polls this once a second.
#[tauri::command(rename_all = "snake_case")]
pub async fn get_telemetry(app: AppHandle, pid: Option<u32>, model_path: String) -> Telemetry {
    let supervisor = app
        .state::<std::sync::Arc<EngineSupervisor>>()
        .inner()
        .clone();
    // The RAM/disk cards estimate against the model the sampled child loaded,
    // not the model selected in the UI. Only the supervisor knows which launch
    // owns this pid; stopped, the selected engine's configured path is used.
    let launch_model =
        launch_model_for_pid(supervisor.active_info().await.as_ref(), pid).map(Path::to_path_buf);
    tauri::async_runtime::spawn_blocking(move || {
        sample_telemetry(pid, launch_model.as_deref(), &model_path)
    })
    .await
    .unwrap_or_default()
}

fn launch_model_for_pid<'a>(
    active: Option<&'a ActiveEngineInfo>,
    pid: Option<u32>,
) -> Option<&'a Path> {
    active
        .filter(|info| Some(info.pid) == pid)
        .map(|info| Path::new(&info.model))
        .filter(|path| !path.as_os_str().is_empty())
}

fn sample_telemetry(
    pid: Option<u32>,
    launch_model: Option<&Path>,
    selected_model: &str,
) -> Telemetry {
    let (model_bytes, model_name) = telemetry_model(launch_model, selected_model);

    let mut read_bytes_per_sec = 0.0;
    let mut read_ops_per_sec = 0.0;
    let mut process_cpu_percent = 0.0;
    let mut rss = 0u64;

    if let Some(pid) = pid {
        rss = process_rss(pid);
        let io = process_io(pid);
        let cpu_ticks = process_cpu_ticks(pid);

        if let Ok(mut guard) = last_sample().lock() {
            if let Some(previous) = guard.as_ref() {
                let elapsed = previous.at.elapsed().as_secs_f64().max(0.001);
                if let Some((read_bytes, read_ops)) = io {
                    read_bytes_per_sec =
                        read_bytes.saturating_sub(previous.read_bytes) as f64 / elapsed;
                    read_ops_per_sec = read_ops.saturating_sub(previous.read_ops) as f64 / elapsed;
                }
                let cpu_delta = cpu_ticks.saturating_sub(previous.cpu_ticks) as f64;
                process_cpu_percent = (cpu_delta / previous.clock_ticks / elapsed * 100.0) as f32;
            }
            *guard = Some(Sample {
                at: Instant::now(),
                read_bytes: io.map(|value| value.0).unwrap_or(0),
                read_ops: io.map(|value| value.1).unwrap_or(0),
                cpu_ticks,
                clock_ticks: clock_ticks_per_second(),
            });
        }
    }

    let meminfo = read_to_string("/proc/meminfo").unwrap_or_default();
    let mem_total_bytes = parse_kib_field(&meminfo, "MemTotal:").unwrap_or(0);
    let mem_available_bytes = parse_kib_field(&meminfo, "MemAvailable:").unwrap_or(0);
    let cores = std::thread::available_parallelism()
        .map(|value| value.get() as u32)
        .unwrap_or(1);

    Telemetry {
        pid,
        process_rss_bytes: rss,
        process_cpu_percent: process_cpu_percent.clamp(0.0, 100.0 * cores as f32),
        read_bytes_per_sec,
        read_ops_per_sec,
        model_bytes,
        model_name,
        resident_ratio: if model_bytes > 0 {
            (rss as f64 / model_bytes as f64).clamp(0.0, 1.0) as f32
        } else {
            0.0
        },
        cores,
        mem_total_bytes,
        mem_available_bytes,
        gpu: gpu_metrics(),
        npu: npu_metrics(),
        sampled_at_ms: now_ms(),
    }
}

fn telemetry_model(launch_model: Option<&Path>, selected_model: &str) -> (u64, String) {
    let model_path = if let Some(path) = launch_model {
        expand_home(&path.to_string_lossy())
    } else {
        let path = selected_model.trim();
        if path.is_empty() {
            return (0, "—".into());
        }
        expand_home(path)
    };
    let model_bytes = fs::metadata(&model_path)
        .map(|meta| meta.len())
        .unwrap_or(0);
    let model_name = model_path
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .filter(|stem| !stem.is_empty())
        .unwrap_or_else(|| "—".into());
    (model_bytes, model_name)
}

// ---------------------------------------------------------------------------
// Storage benchmark
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct StorageBenchmark {
    pub path: String,
    pub file_bytes: u64,
    pub sequential_mb_s: f64,
    pub random_read_iops: f64,
    pub random_read_mb_s: f64,
    pub average_latency_us: f64,
    pub elapsed_ms: u64,
    pub advice: String,
}

static LAST_STORAGE_BENCH: std::sync::OnceLock<Mutex<Option<StorageBenchmark>>> =
    std::sync::OnceLock::new();

fn last_storage_bench() -> &'static Mutex<Option<StorageBenchmark>> {
    LAST_STORAGE_BENCH.get_or_init(|| Mutex::new(None))
}

/// The most recent 64 MB benchmark, when one has run this session. The fit
/// estimator uses its sequential figure to tell a fast NVMe from a drive that
/// would make SSD streaming painful.
pub fn last_storage_benchmark() -> Option<StorageBenchmark> {
    last_storage_bench()
        .lock()
        .ok()
        .and_then(|guard| guard.clone())
}

/// Total and currently available system RAM. Available is 0 on platforms that
/// do not expose it (the fit estimator treats 0 as "use total").
pub fn memory_snapshot() -> (u64, u64) {
    #[cfg(target_os = "linux")]
    {
        let meminfo = fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let total = parse_kib_field(&meminfo, "MemTotal:").unwrap_or(0);
        let available = parse_kib_field(&meminfo, "MemAvailable:").unwrap_or(0);
        if total > 0 {
            return (total, available);
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(output) = Command::new("sysctl").args(["-n", "hw.memsize"]).output() {
            if let Ok(total) = String::from_utf8_lossy(&output.stdout)
                .trim()
                .parse::<u64>()
            {
                if total > 0 {
                    return (total, 0);
                }
            }
        }
    }
    (0, 0)
}

/// Which GPU's memory a caller needs. Hybrid laptops expose at least two DRM
/// cards, and an iGPU's small carve-out must never stand in for a discrete
/// card, so the caller names the backend it detected. Cards are only summed
/// across multiple devices of that same vendor (a multi-GPU CUDA/ROCm rig).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VramPreference {
    Cuda,
    Rocm,
    /// No backend match: report the largest single card.
    Any,
}

/// One DRM card that publishes a VRAM counter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramDevice {
    /// "nvidia", "amd", "intel" or "unknown".
    pub vendor: String,
    pub total_bytes: u64,
    pub used_bytes: u64,
}

impl VramDevice {
    fn free_bytes(&self) -> u64 {
        self.total_bytes.saturating_sub(self.used_bytes)
    }
}

/// Every DRM card that publishes a VRAM counter, with its vendor. The vendor
/// comes from the PCI id, falling back to the kernel driver name.
pub fn vram_devices() -> Vec<VramDevice> {
    vram_devices_in(Path::new("/sys/class/drm"))
}

fn vram_devices_in(root: &Path) -> Vec<VramDevice> {
    let Ok(entries) = fs::read_dir(root) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .map(|name| {
                    let name = name.to_string_lossy();
                    name.starts_with("card")
                        && name
                            .chars()
                            .skip(4)
                            .all(|character| character.is_ascii_digit())
                })
                .unwrap_or(false)
        })
        .collect();
    paths.sort();

    let mut devices = Vec::new();
    for path in paths {
        let device = path.join("device");
        let total = read_sysfs_number(&device.join("mem_info_vram_total").to_string_lossy())
            .map(|value| value as u64)
            .unwrap_or(0);
        if total == 0 {
            continue;
        }
        let used = read_sysfs_number(&device.join("mem_info_vram_used").to_string_lossy())
            .map(|value| value as u64)
            .unwrap_or(0);
        devices.push(VramDevice {
            vendor: device_vendor(&device),
            total_bytes: total,
            used_bytes: used.min(total),
        });
    }
    devices
}

fn device_vendor(device: &Path) -> String {
    if let Some(raw) = read_to_string(&device.join("vendor").to_string_lossy()) {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0x10de" => return "nvidia".into(),
            "0x1002" => return "amd".into(),
            "0x8086" => return "intel".into(),
            _ => {}
        }
    }
    let Some(uevent) = read_to_string(&device.join("uevent").to_string_lossy()) else {
        return "unknown".into();
    };
    let Some(driver) = uevent.lines().find_map(|line| line.strip_prefix("DRIVER=")) else {
        return "unknown".into();
    };
    match driver.trim().to_ascii_lowercase().as_str() {
        "nvidia" | "nvidia-drm" => "nvidia".into(),
        "amdgpu" | "radeon" => "amd".into(),
        "i915" | "xe" => "intel".into(),
        _ => "unknown".into(),
    }
}

/// The budget for one backend. `(0, 0)` means no card of that vendor publishes
/// counters, so the caller must try another source instead of borrowing a
/// different GPU's memory.
pub fn select_vram(devices: &[VramDevice], preference: VramPreference) -> (u64, u64) {
    let wanted = match preference {
        VramPreference::Cuda => Some("nvidia"),
        VramPreference::Rocm => Some("amd"),
        VramPreference::Any => None,
    };
    if let Some(vendor) = wanted {
        let mut total = 0u64;
        let mut free = 0u64;
        let mut matched = false;
        for device in devices.iter().filter(|device| device.vendor == vendor) {
            matched = true;
            total = total.saturating_add(device.total_bytes);
            free = free.saturating_add(device.free_bytes());
        }
        return if matched { (total, free) } else { (0, 0) };
    }
    devices
        .iter()
        .max_by_key(|device| device.total_bytes)
        .map(|device| (device.total_bytes, device.free_bytes()))
        .unwrap_or((0, 0))
}

/// Total and free VRAM for one backend. The DRM sysfs counters cover `amdgpu`,
/// `i915` and the NVIDIA proprietary driver; a driver that hides them (an
/// older driver, a sandboxed sysfs, a MIG-only view) is queried through
/// `nvidia-smi` instead, so a real GPU never looks like it has no memory.
pub fn vram_snapshot(preference: VramPreference) -> (u64, u64) {
    let selected = select_vram(&vram_devices(), preference);
    if selected.0 > 0 {
        return selected;
    }
    // `nvidia-smi` only ever speaks for NVIDIA. Asking it for a ROCm budget
    // would hand an AMD backend someone else's card.
    if preference == VramPreference::Rocm {
        return (0, 0);
    }
    nvidia_smi_vram().unwrap_or((0, 0))
}

/// Sum `nvidia-smi`'s per-GPU memory counters. Values are MiB; a device that
/// reports `[N/A]` or `[Not Supported]` is skipped rather than counted as 0.
fn parse_nvidia_smi_memory(text: &str) -> (u64, u64) {
    const MIB: u64 = 1024 * 1024;
    let mut total_mib = 0u64;
    let mut used_mib = 0u64;
    for line in text.lines() {
        let mut fields = line.split(',').map(str::trim);
        let (Some(total), Some(used)) = (fields.next(), fields.next()) else {
            continue;
        };
        let Ok(total) = total.parse::<u64>() else {
            continue;
        };
        let used = used.parse::<u64>().unwrap_or(0).min(total);
        total_mib = total_mib.saturating_add(total);
        used_mib = used_mib.saturating_add(used);
    }
    (
        total_mib.saturating_mul(MIB),
        total_mib.saturating_sub(used_mib).saturating_mul(MIB),
    )
}

fn nvidia_smi_vram() -> Option<(u64, u64)> {
    let text = crate::provision::run_short(
        "nvidia-smi",
        &[
            "--query-gpu=memory.total,memory.used",
            "--format=csv,noheader,nounits",
        ],
        Duration::from_secs(3),
    )?;
    let snapshot = parse_nvidia_smi_memory(&text);
    (snapshot.0 > 0).then_some(snapshot)
}

fn bench_seq_read(file: &mut File, size: u64) -> std::io::Result<f64> {
    file.seek(SeekFrom::Start(0))?;
    let mut buffer = vec![0u8; 1024 * 1024];
    let started = Instant::now();
    let mut read_total = 0u64;
    while read_total < size {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        read_total += read as u64;
    }
    let elapsed = started.elapsed().as_secs_f64().max(0.001);
    Ok(read_total as f64 / elapsed / (1024.0 * 1024.0))
}

#[cfg(unix)]
fn bench_random(file: &File, size: u64, count: usize) -> std::io::Result<f64> {
    use std::os::unix::fs::FileExt;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut buffer = [0u8; 4096];
    let mut bytes = 0u64;
    let started = Instant::now();
    for _ in 0..count {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let offset = seed % (size.saturating_sub(4096).max(1) / 4096) * 4096;
        let read = file.read_exact_at(&mut buffer, offset)?;
        let _ = read;
        bytes += buffer.len() as u64;
    }
    let elapsed = started.elapsed().as_secs_f64().max(0.001);
    Ok(bytes as f64 / elapsed / (1024.0 * 1024.0))
}

#[cfg(not(unix))]
fn bench_random(file: &File, size: u64, count: usize) -> std::io::Result<f64> {
    let mut buffer = [0u8; 4096];
    let mut bytes = 0u64;
    let started = Instant::now();
    for index in 0..count {
        let offset = (index as u64 * 4096 * 17) % size.max(1);
        let mut handle = file.try_clone()?;
        handle.seek(SeekFrom::Start(offset))?;
        handle.read_exact(&mut buffer)?;
        bytes += buffer.len() as u64;
    }
    let elapsed = started.elapsed().as_secs_f64().max(0.001);
    Ok(bytes as f64 / elapsed / (1024.0 * 1024.0))
}

#[tauri::command]
pub async fn benchmark_storage(
    store: State<'_, std::sync::Arc<SettingsStore>>,
    directory: Option<String>,
) -> AppResult<StorageBenchmark> {
    let target = directory
        .filter(|value| !value.trim().is_empty())
        .map(|value| expand_home(&value))
        .unwrap_or_else(|| expand_home(&store.get().models_dir));
    tauri::async_runtime::spawn_blocking(move || run_benchmark(target))
        .await
        .map_err(|err| AppError::message(format!("The benchmark stopped: {err}")))?
}

/// The 64 MB sequential/random pass behind `benchmark_storage`. It also stores
/// its result for the hardware fit estimator, so this is `pub(crate)` for the
/// manual hardware diagnostic.
pub(crate) fn run_benchmark(target: PathBuf) -> AppResult<StorageBenchmark> {
    fs::create_dir_all(&target)?;
    let path = target.join(format!(".janas-bench-{}.bin", std::process::id()));
    let size: u64 = 64 * 1024 * 1024;
    let started = Instant::now();

    {
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&path)?;
        let chunk = vec![0xA5u8; 1024 * 1024];
        let mut written = 0u64;
        while written < size {
            file.write_all(&chunk)?;
            written += chunk.len() as u64;
        }
        file.sync_all()?;
    }

    let result = (|| -> std::io::Result<(f64, f64, f64)> {
        let mut file = File::open(&path)?;
        let sequential = bench_seq_read(&mut file, size)?;
        let random_started = Instant::now();
        let random_mb_s = bench_random(&file, size, 1_500)?;
        let elapsed = random_started.elapsed().as_secs_f64().max(0.001);
        let iops = 1_500.0 / elapsed;
        Ok((sequential, random_mb_s, iops))
    })();

    let _ = fs::remove_file(&path);
    let (sequential_mb_s, random_read_mb_s, random_read_iops) = result?;
    let elapsed_secs = elapsed_from(size, sequential_mb_s, random_read_iops);
    let advice = if random_read_iops >= 60_000.0 && sequential_mb_s >= 1_800.0 {
        "NVMe-class. A 48 GB or 70 B+ mixture can stream experts without the drive becoming the bottleneck.".into()
    } else if random_read_iops >= 20_000.0 {
        "Solid NVMe/SATA SSD. Large mixtures will run, but expect the initial prompt read to be I/O-bound.".into()
    } else {
        "This drive will bottleneck large mixtures. Choose a smaller quantization, resident experts, or a faster NVMe drive.".into()
    };

    let benchmark = StorageBenchmark {
        path: path.to_string_lossy().to_string(),
        file_bytes: size,
        sequential_mb_s,
        random_read_iops,
        random_read_mb_s,
        average_latency_us: if random_read_iops > 0.0 {
            1_000_000.0 / random_read_iops
        } else {
            0.0
        },
        elapsed_ms: (started.elapsed().as_millis() as u64).max(elapsed_secs as u64),
        advice,
    };
    if let Ok(mut guard) = last_storage_bench().lock() {
        *guard = Some(benchmark.clone());
    }
    Ok(benchmark)
}

fn elapsed_from(size: u64, sequential_mb_s: f64, _iops: f64) -> f64 {
    if sequential_mb_s <= 0.0 {
        return 0.0;
    }
    size as f64 / (sequential_mb_s * 1024.0 * 1024.0)
}

// ---------------------------------------------------------------------------
// Project ingestion
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct ProjectIngest {
    pub root: String,
    pub name: String,
    pub files: usize,
    pub bytes: u64,
    pub tokens: u64,
    pub tree: String,
    pub bundle: String,
    pub truncated: bool,
}

pub(crate) const IGNORED_DIRS: &[&str] = &[
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "target",
    "dist",
    "build",
    ".next",
    ".nuxt",
    ".venv",
    "venv",
    "__pycache__",
    ".idea",
    ".vscode",
    ".cache",
    "vendor",
    "Pods",
];

const IGNORED_EXTENSIONS: &[&str] = &[
    "png",
    "jpg",
    "jpeg",
    "gif",
    "webp",
    "ico",
    "bmp",
    "pdf",
    "zip",
    "gz",
    "tgz",
    "tar",
    "7z",
    "rar",
    "mp4",
    "mov",
    "mkv",
    "mp3",
    "wav",
    "onnx",
    "bin",
    "so",
    "dylib",
    "dll",
    "exe",
    "o",
    "a",
    "woff",
    "woff2",
    "ttf",
    "otf",
    "class",
    "jar",
    "wasm",
    "pyc",
    "gguf",
    "jns",
    "safetensors",
];

fn collect_project_files(
    root: &Path,
    dir: &Path,
    depth: usize,
    out: &mut Vec<PathBuf>,
    truncated: &mut bool,
) {
    if depth > 12 || out.len() >= 320 {
        *truncated = true;
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = entries.flatten().collect();
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('.') && name != ".env.example" && depth == 0 && name != ".gitignore" {
            // Hidden folders are noise; hidden files at the root are skipped
            // too unless they are ordinary dotfiles like .gitignore.
            if path.is_dir() {
                continue;
            }
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            if IGNORED_DIRS
                .iter()
                .any(|ignored| ignored.eq_ignore_ascii_case(&name))
            {
                continue;
            }
            collect_project_files(root, &path, depth + 1, out, truncated);
            continue;
        }
        if !meta.is_file() {
            continue;
        }
        // Never bundle credentials or dotenv files into a model prompt.
        let lower_name = name.to_ascii_lowercase();
        if lower_name.starts_with(".env")
            && !matches!(
                lower_name.as_str(),
                ".env.example" | ".env.sample" | ".env.template"
            )
        {
            continue;
        }
        if matches!(
            lower_name.as_str(),
            ".npmrc" | ".netrc" | "id_rsa" | "id_ed25519" | "credentials.json"
        ) {
            continue;
        }
        if let Some(ext) = path.extension() {
            let ext = ext.to_string_lossy().to_ascii_lowercase();
            if IGNORED_EXTENSIONS.contains(&ext.as_str()) {
                continue;
            }
        }
        if meta.len() > 256 * 1024 {
            *truncated = true;
            continue;
        }
        out.push(path);
        if out.len() >= 320 {
            *truncated = true;
            return;
        }
    }
}

#[tauri::command]
pub async fn ingest_project(path: String) -> AppResult<ProjectIngest> {
    let input = expand_home(&path);
    tauri::async_runtime::spawn_blocking(move || build_project_bundle(input))
        .await
        .map_err(|err| AppError::message(format!("Project ingestion stopped: {err}")))?
}

fn build_project_bundle(input: PathBuf) -> AppResult<ProjectIngest> {
    if input.is_file() {
        return Err(AppError::message(
            "Drop a project folder, not a single file. Single files can still be pasted into the prompt.",
        ));
    }
    let root = input;
    if !root.is_dir() {
        return Err(AppError::message(format!(
            "{} is not a folder.",
            root.display()
        )));
    }
    let name = root
        .file_name()
        .map(|value| value.to_string_lossy().to_string())
        .unwrap_or_else(|| "project".into());

    let mut files = Vec::new();
    let mut truncated = false;
    collect_project_files(&root, &root, 0, &mut files, &mut truncated);

    let mut tree_lines = Vec::new();
    let mut bundle = String::new();
    let mut bytes = 0u64;
    let budget: u64 = 1_500_000;
    let per_file_budget: usize = 48 * 1024;

    for file in &files {
        let relative = file
            .strip_prefix(&root)
            .unwrap_or(file)
            .to_string_lossy()
            .replace('\\', "/");
        let depth = relative.matches('/').count();
        tree_lines.push(format!("{}{}", "  ".repeat(depth), relative));
        if bytes >= budget {
            truncated = true;
            continue;
        }
        let Ok(raw) = fs::read(file) else {
            continue;
        };
        let text = String::from_utf8_lossy(&raw);
        let clipped = if text.len() > per_file_budget {
            truncated = true;
            &text[..text
                .char_indices()
                .take_while(|(index, _)| *index < per_file_budget)
                .last()
                .map(|(index, _)| index)
                .unwrap_or(0)]
        } else {
            &text
        };
        if clipped.contains('\u{0}') {
            continue;
        }
        bytes += clipped.len() as u64;
        bundle.push_str(&format!("\n=== {relative} ===\n"));
        bundle.push_str(clipped.trim_end());
        bundle.push('\n');
    }

    let tokens = (bundle.chars().count() as u64 / 4).max(1);
    Ok(ProjectIngest {
        root: root.to_string_lossy().to_string(),
        name,
        files: files.len(),
        bytes,
        tokens,
        tree: tree_lines.join("\n"),
        bundle,
        truncated,
    })
}

// ---------------------------------------------------------------------------
// Web search pipeline
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct WebPageResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
    pub text: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct WebSearchResponse {
    pub query: String,
    pub provider: String,
    pub results: Vec<WebPageResult>,
    pub elapsed_ms: u64,
    pub bytes: u64,
    pub message: String,
}

fn search_client() -> reqwest::Client {
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::ACCEPT,
        reqwest::header::HeaderValue::from_static(
            "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        ),
    );
    headers.insert(
        reqwest::header::ACCEPT_LANGUAGE,
        reqwest::header::HeaderValue::from_static("en-US,en;q=0.9"),
    );
    reqwest::Client::builder()
        .user_agent(
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        )
        .default_headers(headers)
        .timeout(Duration::from_secs(12))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

fn decode_href(raw: &str) -> Option<String> {
    let mut href = raw
        .trim()
        .trim_matches(|character| character == '"' || character == '\'')
        .replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&#x2F;", "/")
        .replace("&#47;", "/");

    if href.starts_with("//") {
        href = format!("https:{href}");
    }
    if let Some(index) = href.find("uddg=") {
        let encoded = href[index + 5..].split('&').next().unwrap_or_default();
        if let Ok(decoded) = urlencoding::decode(encoded) {
            href = decoded.into_owned();
            if href.starts_with("//") {
                href = format!("https:{href}");
            }
        }
    }

    let parsed = reqwest::Url::parse(href.trim()).ok()?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return None;
    }
    if parsed.host_str().map(str::is_empty).unwrap_or(true) {
        return None;
    }
    Some(parsed.to_string())
}

fn strip_tags(fragment: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for ch in fragment.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ")
        .replace("&#x27;", "'")
        .replace("&hellip;", "…")
}

fn normalize_text(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Read one attribute from an opening tag. Both quote styles are accepted, and
/// the name has to be a real attribute boundary (`data-href` is not `href`).
fn html_attr(tag: &str, name: &str) -> Option<String> {
    let lower = tag.to_ascii_lowercase();
    let needle = name.to_ascii_lowercase();
    let mut cursor = 0usize;

    while let Some(offset) = lower[cursor..].find(&needle) {
        let start = cursor + offset;
        let after = start + needle.len();
        let boundary = start == 0
            || lower
                .as_bytes()
                .get(start - 1)
                .map(|byte| byte.is_ascii_whitespace() || *byte == b'<')
                .unwrap_or(false);
        if !boundary {
            cursor = after;
            continue;
        }

        let rest = tag[after..].trim_start();
        let Some(rest) = rest.strip_prefix('=') else {
            cursor = after;
            continue;
        };
        let rest = rest.trim_start();
        let value = if let Some(rest) = rest.strip_prefix('"') {
            let end = rest.find('"')?;
            &rest[..end]
        } else if let Some(rest) = rest.strip_prefix('\'') {
            let end = rest.find('\'')?;
            &rest[..end]
        } else {
            let end = rest
                .find(|character: char| {
                    character.is_whitespace() || character == '>' || character == '/'
                })
                .unwrap_or(rest.len());
            &rest[..end]
        };
        return Some(value.to_string());
    }
    None
}

fn tag_has_class(tag: &str, class_name: &str) -> bool {
    html_attr(tag, "class")
        .map(|value| {
            value
                .split_whitespace()
                .any(|token| token.eq_ignore_ascii_case(class_name))
        })
        .unwrap_or(false)
}

fn find_snippet(html: &str, from: usize) -> String {
    let end = (from + 6_000).min(html.len());
    let Some(window) = html.get(from..end) else {
        return String::new();
    };
    let Some(relative) = window.find("result__snippet") else {
        return String::new();
    };
    let before = &window[..relative];
    let Some(tag_start_relative) = before.rfind('<') else {
        return String::new();
    };
    // A CSS rule starts inside <style> and already has a closing '>'.
    if before[tag_start_relative..].contains('>') {
        return String::new();
    }
    let tag_start = from + tag_start_relative;
    let Some(open_relative) = html[tag_start..].find('>') else {
        return String::new();
    };
    let text_start = tag_start + open_relative + 1;
    let Some(close_relative) = html[text_start..].find("</") else {
        return String::new();
    };
    let snippet = normalize_text(&strip_tags(&html[text_start..text_start + close_relative]));
    snippet.chars().take(300).collect()
}

/// Walk opening `<a>` tags and keep only the ones whose class matches. This
/// avoids the old failure mode where the class name was found in a stylesheet
/// and an unrelated anchor (sometimes labelled "go") became the citation.
fn parse_search_results(html: &str, anchor_class: &str) -> Vec<(String, String, String)> {
    let mut results: Vec<(String, String, String)> = Vec::new();
    let mut cursor = 0usize;

    while results.len() < 6 {
        let Some(relative) = html[cursor..].find("<a") else {
            break;
        };
        let anchor = cursor + relative;
        let after_name = anchor + 2;
        let next = html[after_name..].chars().next();
        let is_anchor =
            matches!(next, Some(character) if character.is_whitespace() || character == '>');
        if !is_anchor {
            cursor = after_name;
            continue;
        }
        let Some(tag_end_relative) = html[anchor..].find('>') else {
            break;
        };
        let tag_end = anchor + tag_end_relative;
        let tag = &html[anchor..=tag_end];
        let after = tag_end + 1;
        if !tag_has_class(tag, anchor_class) {
            cursor = after;
            continue;
        }
        let Some(href) = html_attr(tag, "href") else {
            cursor = after;
            continue;
        };
        let Some(close_relative) = html[after..].find("</a>") else {
            break;
        };
        let title = normalize_text(&strip_tags(&html[after..after + close_relative]));
        let anchor_end = after + close_relative + 4;
        let snippet = find_snippet(html, anchor_end);

        if !title.is_empty() {
            if let Some(url) = decode_href(&href) {
                if !results
                    .iter()
                    .any(|(_, existing_url, _)| existing_url == &url)
                {
                    results.push((title, url, snippet));
                }
            }
        }
        cursor = anchor_end;
    }

    results
}

fn parse_bing_results(html: &str) -> Vec<(String, String, String)> {
    let mut results: Vec<(String, String, String)> = Vec::new();
    let mut cursor = 0usize;

    while results.len() < 6 {
        let Some(relative) = html[cursor..].find("b_algo") else {
            break;
        };
        let block_start = cursor + relative;
        let block_end = (block_start + 12_000).min(html.len());
        let Some(block) = html.get(block_start..block_end) else {
            break;
        };
        let Some(anchor_relative) = block.find("<a") else {
            cursor = block_start + 6;
            continue;
        };
        let anchor = block_start + anchor_relative;
        let Some(tag_end_relative) = html[anchor..].find('>') else {
            break;
        };
        let tag_end = anchor + tag_end_relative;
        let tag = &html[anchor..=tag_end];
        let Some(href) = html_attr(tag, "href") else {
            cursor = block_start + 6;
            continue;
        };
        let Some(close_relative) = html[tag_end + 1..].find("</a>") else {
            break;
        };
        let title = normalize_text(&strip_tags(
            &html[tag_end + 1..tag_end + 1 + close_relative],
        ));
        let with_title = tag_end + 1 + close_relative + 4;
        let snippet = find_paragraph(html, with_title);

        if !title.is_empty() {
            if let Some(url) = decode_href(&href) {
                if !results
                    .iter()
                    .any(|(_, existing_url, _)| existing_url == &url)
                {
                    results.push((title, url, snippet));
                }
            }
        }
        cursor = block_start + 6;
    }

    results
}

fn find_paragraph(html: &str, from: usize) -> String {
    let end = (from + 4_000).min(html.len());
    let Some(window) = html.get(from..end) else {
        return String::new();
    };
    let Some(relative) = window.find("<p") else {
        return String::new();
    };
    let start = from + relative;
    let Some(open_relative) = html[start..].find('>') else {
        return String::new();
    };
    let text_start = start + open_relative + 1;
    let Some(close_relative) = html[text_start..].find("</p>") else {
        return String::new();
    };
    normalize_text(&strip_tags(&html[text_start..text_start + close_relative]))
        .chars()
        .take(300)
        .collect()
}

/// Turn an HTML page into readable text: scripts, styles and navigation are
/// dropped, block tags become newlines, and whitespace is collapsed.
fn html_to_text(html: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let mut cleaned = String::with_capacity(html.len() / 4);
    let mut index = 0usize;
    while index < html.len() {
        if let Some(offset) = lower[index..].find("<script") {
            let start = index + offset;
            cleaned.push_str(&html[index..start]);
            match lower[start..].find("</script>") {
                Some(end) => index = start + end + 9,
                None => break,
            }
            continue;
        }
        cleaned.push_str(&html[index..]);
        break;
    }

    let lower = cleaned.to_ascii_lowercase();
    let mut without_style = String::with_capacity(cleaned.len());
    let mut index = 0usize;
    while index < cleaned.len() {
        if let Some(offset) = lower[index..].find("<style") {
            let start = index + offset;
            without_style.push_str(&cleaned[index..start]);
            match lower[start..].find("</style>") {
                Some(end) => index = start + end + 8,
                None => break,
            }
            continue;
        }
        without_style.push_str(&cleaned[index..]);
        break;
    }

    let mut text = String::with_capacity(without_style.len());
    let mut in_tag = false;
    for ch in without_style.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => {
                in_tag = false;
                text.push(' ');
            }
            '\n' | '\r' if !in_tag => text.push('\n'),
            _ if !in_tag => text.push(ch),
            _ => {}
        }
    }
    text = text
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ")
        .replace("&hellip;", "…");
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(14_000)
        .collect()
}

#[tauri::command]
pub async fn web_search(query: String, pages: Option<u32>) -> AppResult<WebSearchResponse> {
    let query = query.trim().to_string();
    if query.is_empty() {
        return Err(AppError::message("A web search needs a query."));
    }
    let started = Instant::now();
    let client = search_client();

    let mut found: Vec<(String, String, String)> = Vec::new();
    let mut provider = "DuckDuckGo".to_string();
    let mut notes: Vec<String> = Vec::new();

    match client
        .post("https://html.duckduckgo.com/html/")
        .form(&[("q", query.as_str())])
        .send()
        .await
    {
        Ok(response) if response.status().is_success() => {
            let html = response.text().await.unwrap_or_default();
            found = parse_search_results(&html, "result__a");
        }
        Ok(response) => notes.push(format!("DuckDuckGo answered HTTP {}.", response.status())),
        Err(err) => notes.push(format!("DuckDuckGo could not be reached: {err}")),
    }

    if found.is_empty() {
        match client
            .get("https://lite.duckduckgo.com/lite/")
            .query(&[("q", query.as_str())])
            .send()
            .await
        {
            Ok(response) if response.status().is_success() => {
                let html = response.text().await.unwrap_or_default();
                found = parse_search_results(&html, "result-link");
                if found.is_empty() {
                    found = parse_search_results(&html, "result__a");
                }
                if !found.is_empty() {
                    provider = "DuckDuckGo Lite".into();
                }
            }
            Ok(response) => notes.push(format!(
                "DuckDuckGo Lite answered HTTP {}.",
                response.status()
            )),
            Err(err) => notes.push(format!("DuckDuckGo Lite could not be reached: {err}")),
        }
    }

    if found.is_empty() {
        match client
            .get("https://www.bing.com/search")
            .query(&[("q", query.as_str()), ("setlang", "en")])
            .send()
            .await
        {
            Ok(response) if response.status().is_success() => {
                let html = response.text().await.unwrap_or_default();
                found = parse_bing_results(&html);
                if !found.is_empty() {
                    provider = "Bing".into();
                }
            }
            Ok(response) => notes.push(format!("Bing answered HTTP {}.", response.status())),
            Err(err) => notes.push(format!("Bing could not be reached: {err}")),
        }
    }

    if found.is_empty() {
        return Err(AppError::message(if notes.is_empty() {
            "The search returned no results. Check the connection and try a different query.".into()
        } else {
            format!("No readable search results. {}", notes.join(" "))
        }));
    }

    let wanted = pages.unwrap_or(3).clamp(1, 4) as usize;
    found.truncate(wanted);
    let mut results = Vec::new();
    let mut bytes = 0u64;

    for (title, url, snippet) in found {
        let mut page_bytes = 0u64;
        let mut text = String::new();

        match client.get(&url).send().await {
            Ok(response) if response.status().is_success() => {
                let content_type = response
                    .headers()
                    .get(reqwest::header::CONTENT_TYPE)
                    .and_then(|value| value.to_str().ok())
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                if content_type.is_empty()
                    || content_type.contains("html")
                    || content_type.contains("text")
                {
                    if let Ok(body) = response.bytes().await {
                        page_bytes = body.len() as u64;
                        let capped = &body[..body.len().min(512 * 1024)];
                        text = html_to_text(&String::from_utf8_lossy(capped));
                    }
                }
            }
            _ => {}
        }

        if text.trim().chars().count() < 40 {
            text = snippet.clone();
        }
        bytes = bytes.saturating_add(page_bytes);
        results.push(WebPageResult {
            title,
            url,
            snippet,
            text,
            bytes: page_bytes,
        });
    }

    let populated = results
        .iter()
        .filter(|result| !result.text.trim().is_empty())
        .count();
    Ok(WebSearchResponse {
        query: query.clone(),
        provider,
        results,
        elapsed_ms: started.elapsed().as_millis() as u64,
        bytes,
        message: format!(
            "Ingested {populated} page{} ({}) into the prefill bundle.",
            if populated == 1 { "" } else { "s" },
            format_bytes(bytes)
        ),
    })
}

fn format_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut size = bytes as f64;
    let mut unit = 0usize;
    while size >= 1024.0 && unit < UNITS.len() - 1 {
        size /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{} {}", bytes, UNITS[0])
    } else {
        format!("{size:.1} {}", UNITS[unit])
    }
}

// ---------------------------------------------------------------------------
// Audio transcription (uses the engine's speech model when one is loaded)
// ---------------------------------------------------------------------------

/// Transcribe a recording entirely on this machine with whisper.cpp.
///
/// `audio_base64` is normally the 16 kHz mono 16-bit WAV produced by the
/// Composer's Web Audio recorder. Raw 16-bit PCM and the compressed formats
/// whisper.cpp decodes itself (MP3, OGG, FLAC) are accepted too. The managed
/// floating text is passed through without envelope wrapping so each caller can
/// hand it to the frontend exactly as spoken.
#[tauri::command]
pub async fn transcribe_audio(
    app: AppHandle,
    store: State<'_, std::sync::Arc<SettingsStore>>,
    audio_base64: String,
    mime: Option<String>,
    file_name: Option<String>,
    model: Option<String>,
    language: Option<String>,
    strip_non_speech: Option<bool>,
) -> AppResult<crate::whisper::TranscriptionResult> {
    crate::whisper::transcribe_audio_payload(
        &app,
        &store.get(),
        &audio_base64,
        mime.as_deref(),
        file_name.as_deref(),
        model.as_deref(),
        language.as_deref(),
        strip_non_speech,
    )
    .await
}

/// Transcribe a dropped or attached audio file directly, without base64
/// crossing the IPC boundary.
#[tauri::command]
pub async fn transcribe_audio_file(
    app: AppHandle,
    store: State<'_, std::sync::Arc<SettingsStore>>,
    path: String,
    model: Option<String>,
    language: Option<String>,
) -> AppResult<crate::whisper::TranscriptionResult> {
    crate::whisper::transcribe_audio_path(
        &app,
        &store.get(),
        &path,
        model.as_deref(),
        language.as_deref(),
    )
    .await
}

// ---------------------------------------------------------------------------
// Model library
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct LibraryModel {
    pub name: String,
    pub path: String,
    pub format: String,
    pub size_bytes: u64,
    pub quant: String,
    pub architecture: String,
    pub parameters: String,
    pub publisher: String,
    pub repo: Option<String>,
    pub downloaded_at: Option<String>,
    pub thinking: bool,
    pub tools: bool,
    pub capabilities_source: String,
    /// Another file with the same model name and byte size exists.
    pub duplicate: bool,
    /// How many local files belong to the same Hugging Face repository.
    pub same_repo_count: usize,
    /// Whether this file fits in VRAM, needs a RAM/GPU split, or must stream.
    pub fit: crate::fit::ModelFitEstimate,
    /// A LoRA adapter GGUF. It cannot be launched as a base model; the UI
    /// disables Use and points at the Pair drawer instead.
    pub lora: bool,
    /// A vision projector (`--mmproj`). It is never a chat model, but the
    /// Library keeps its row so it can be paired and deleted.
    pub mmproj: bool,
    /// A Mixture-of-Experts GGUF: the header names experts or expert weights.
    /// Auto-Tune turns on Direct CPU MoE when this model does not fit VRAM.
    pub moe: bool,
    /// `<architecture>.expert_count`: routed experts, when the header has it.
    pub expert_count: Option<u32>,
    /// `<architecture>.expert_used_count`: active experts per token.
    pub expert_used_count: Option<u32>,
    /// A `<model>-mtp.jns` companion. The Library hides it from the model
    /// list; it belongs to its main model.
    pub mtp_sidecar: bool,
    /// A downloaded detached MTP head (`.gguf` or `.jns`). The Library hides
    /// it; it belongs to a main model and is not a standalone model.
    pub mtp_head: bool,
    /// The saved engine settings still name this model's MTP sidecar, even
    /// when the file is gone.
    pub mtp_configured: bool,
    /// The `<model>-mtp.jns` sidecar beside this `.jns` main, when present.
    pub mtp_sidecar_path: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelVerification {
    pub path: String,
    pub size_bytes: u64,
    pub sha256: String,
    pub expected: Option<String>,
    pub ok: bool,
    pub message: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct LibraryDisk {
    pub models_dir: String,
    pub total_bytes: u64,
    pub free_bytes: Option<u64>,
}

const QUANTS: &[&str] = &[
    "UD-Q6_K_XL",
    "UD-Q5_K_XL",
    "UD-Q4_K_XL",
    "UD-Q3_K_XL",
    "Q4_K_M",
    "Q4_K_S",
    "Q5_K_M",
    "Q5_K_S",
    "Q6_K",
    "Q8_0",
    "Q4_1",
    "Q4_0",
    "Q5_1",
    "Q3_K_M",
    "Q3_K_S",
    "Q3_K_L",
    "Q2_K",
    "IQ4_XS",
    "IQ4_NL",
    "IQ3_S",
    "IQ3_XXS",
    "IQ2_XXS",
    "IQ2_XS",
    "IQ2_S",
    "IQ1_S",
    "IQ1_M",
    "MXFP4_MOE",
    "MXFP4",
    "NVFP4",
    "PTQ1_0",
    "TQ2_0",
    "TQ1_0",
    "BF16",
    "F16",
    "Q6_K",
    "Q4_K",
    "Q5_K",
];

const FAMILIES: &[(&str, &str)] = &[
    // Newer names first: `infer_architecture` takes the first match, so
    // `qwen3.6` must be tested before `qwen3`.
    ("qwen4", "Qwen4"),
    ("qwen3.8", "Qwen3.8"),
    ("qwen3.6", "Qwen3.6"),
    ("qwen3.5", "Qwen3.5"),
    ("qwen3next", "Qwen3-Next"),
    ("qwen3-next", "Qwen3-Next"),
    ("qwen3moe", "Qwen3"),
    ("qwen3", "Qwen3"),
    ("qwen", "Qwen"),
    ("ternary-bonsai", "Ternary-Bonsai"),
    ("bonsai", "Ternary-Bonsai"),
    ("inkling", "Inkling"),
    ("nemotron", "Nemotron"),
    ("deepseek", "DeepSeek"),
    ("llama", "Llama"),
    ("gemma", "Gemma"),
    ("mixtral", "Mixtral"),
    ("mistral", "Mistral"),
    ("phi", "Phi"),
    ("glm", "GLM"),
    ("olmo", "OLMo"),
    ("mamba", "Mamba"),
    ("rwkv", "RWKV"),
    ("falcon", "Falcon"),
    ("gpt-oss", "GPT-OSS"),
];

fn infer_quant(name: &str) -> String {
    let upper = name.to_ascii_uppercase();
    QUANTS
        .iter()
        .find(|token| upper.contains(**token))
        .map(|token| token.to_string())
        .unwrap_or_else(|| "—".into())
}

/// `GGUF` is the file container, not a quantization, so a recorded value that
/// says only `GGUF` must not shadow what the header can prove.
fn is_specific_quant(value: &str) -> bool {
    let trimmed = value.trim();
    !trimmed.is_empty() && trimmed != "—" && !trimmed.eq_ignore_ascii_case("GGUF")
}

fn infer_architecture(name: &str) -> String {
    let lower = name.to_ascii_lowercase();
    FAMILIES
        .iter()
        .find(|(needle, _)| lower.contains(needle))
        .map(|(_, label)| label.to_string())
        .unwrap_or_else(|| "Unknown".into())
}

fn infer_parameters(name: &str) -> String {
    let lower = name.to_ascii_lowercase();
    let chars: Vec<char> = lower.chars().collect();
    for index in 0..chars.len() {
        if chars[index] != 'b' && chars[index] != 'm' {
            continue;
        }
        let mut start = index;
        while start > 0 && (chars[start - 1].is_ascii_digit() || chars[start - 1] == '.') {
            start -= 1;
        }
        if start == index {
            continue;
        }
        let number: String = chars[start..index].iter().collect();
        if number.starts_with('.') || number.matches('.').count() > 1 {
            continue;
        }
        if index + 1 < chars.len() && chars[index + 1].is_ascii_alphabetic() {
            continue;
        }
        let Ok(value) = number.parse::<f64>() else {
            continue;
        };
        if value < 0.1 || value > 1000.0 {
            continue;
        }
        return if chars[index] == 'b' {
            format!("{value}B")
        } else {
            format!("{value}M")
        };
    }
    "—".into()
}

fn template_capabilities(template: &str) -> (bool, bool) {
    let lower = template.to_ascii_lowercase();
    let thinking = [
        "enable_thinking",
        "reasoning_content",
        "reasoning_effort",
        "reasoning",
        "thinking",
        "<|think|>",
    ]
    .iter()
    .any(|needle| lower.contains(needle));
    let tools = [
        "tool_calls",
        "tool_call",
        "tool_choice",
        "function_call",
        "<tool_call>",
        "tools",
    ]
    .iter()
    .any(|needle| lower.contains(needle));
    (thinking, tools)
}

fn inferred_capabilities(name: &str) -> (bool, bool) {
    let lower = name.to_ascii_lowercase();
    let thinking = [
        "qwen3",
        "deepseek-r1",
        "deepseek-v3.1",
        "deepseek-v3.2",
        "reasoning",
        "thinking",
        "magistral",
        "phi-4-reasoning",
        "glm-4.5",
        "glm-4.6",
        "minimax-m2",
        "kimi-k2",
        "gpt-oss",
        "granite-4",
        "seed-oss",
    ]
    .iter()
    .any(|needle| lower.contains(needle));
    let tools = [
        "qwen",
        "llama-3.1",
        "llama-3.2",
        "llama-3.3",
        "llama-4",
        "mistral",
        "mixtral",
        "hermes",
        "deepseek",
        "command-r",
        "granite",
        "glm-4",
        "phi-4",
        "gpt-oss",
        "devstral",
        "kimi-k2",
        "minimax",
        "seed-oss",
    ]
    .iter()
    .any(|needle| lower.contains(needle));
    (thinking, tools)
}

fn detect_capabilities(
    features: Option<&crate::gguf::GgufFeatures>,
    haystack: &str,
) -> (bool, bool, String) {
    if let Some(template) = features
        .and_then(|value| value.chat_template.as_deref())
        .filter(|value| !value.trim().is_empty())
    {
        let (thinking, tools) = template_capabilities(template);
        (thinking, tools, "chat template".into())
    } else {
        let (thinking, tools) = inferred_capabilities(haystack);
        (thinking, tools, "model family".into())
    }
}

/// Split GGUF files are one model, not N models. Keep the first shard as the
/// library entry and hide the continuation files; the loader resolves the rest
/// when it opens the first shard.
fn is_secondary_gguf_shard(path: &Path) -> bool {
    if !path
        .extension()
        .map(|ext| ext.eq_ignore_ascii_case("gguf"))
        .unwrap_or(false)
    {
        return false;
    }
    let Some(stem) = path.file_stem().map(|stem| stem.to_string_lossy()) else {
        return false;
    };
    let stem = stem.to_ascii_lowercase();
    let Some((left, total)) = stem.rsplit_once("-of-") else {
        return false;
    };
    let Ok(total) = total.parse::<u32>() else {
        return false;
    };
    let Some(split_at) = left.rfind('-') else {
        return false;
    };
    let Ok(index) = left[split_at + 1..].parse::<u32>() else {
        return false;
    };
    total > 1 && index > 1
}

fn scan_library_files(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 4 || out.len() >= 400 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            scan_library_files(&path, depth + 1, out);
            continue;
        }
        if let Some(ext) = path.extension() {
            let ext = ext.to_string_lossy().to_ascii_lowercase();
            if ext == "jns" || ext == "gguf" {
                if is_secondary_gguf_shard(&path) {
                    continue;
                }
                out.push(path);
            }
        }
    }
}

/// Pick the value shown in the library's Quant column. A recorded download
/// wins, then the file/repository name, then the GGUF header's dominant tensor
/// type; `GGUF` is the container, not a quantization, so it never masks a real
/// value. Non-GGUF files keep the em dash when nothing is known.
fn choose_quant(
    record: Option<&str>,
    inferred: &str,
    header: Option<&str>,
    is_gguf: bool,
) -> String {
    record
        .filter(|value| is_specific_quant(value))
        .map(str::to_string)
        .or_else(|| is_specific_quant(inferred).then(|| inferred.to_string()))
        .or_else(|| {
            if !is_gguf {
                return None;
            }
            header
                .filter(|value| is_specific_quant(value))
                .map(str::to_string)
        })
        .unwrap_or_else(|| if is_gguf { "GGUF".into() } else { "—".into() })
}

/// Reading every GGUF header in the models folder is real disk work, so the
/// library scan runs on the blocking pool instead of the IPC thread.
#[tauri::command]
pub async fn library_models(app: AppHandle) -> Vec<LibraryModel> {
    let store = app.state::<std::sync::Arc<SettingsStore>>().inner().clone();
    tauri::async_runtime::spawn_blocking(move || library_models_snapshot(&store))
        .await
        .unwrap_or_default()
}

pub(crate) fn library_models_snapshot(store: &SettingsStore) -> Vec<LibraryModel> {
    let settings = store.get();
    let root = expand_home(&settings.models_dir);
    let mut files = Vec::new();
    scan_library_files(&root, 0, &mut files);
    let jns_siblings: Vec<crate::mtp_head::JnsSibling> = files
        .iter()
        .filter_map(|path| crate::mtp_head::jns_sibling_info(path))
        .collect();
    let jns_heads: HashMap<PathBuf, bool> = files
        .iter()
        .filter_map(|path| {
            let info = crate::mtp_head::jns_sibling_info(path)?;
            Some((
                path.clone(),
                crate::mtp_head::is_detached_jns_head(
                    &info.name,
                    info.size_bytes,
                    &jns_siblings,
                ),
            ))
        })
        .collect();

    let downloads = read_download_manifest(&root);
    let hardware = crate::fit::hardware_profile();
    let mut models: Vec<LibraryModel> = files
        .into_iter()
        .map(|path| {
            let name = path
                .file_stem()
                .map(|value| value.to_string_lossy().to_string())
                .unwrap_or_else(|| "model".into());
            let record = downloads.iter().find(|record| {
                record
                    .files
                    .iter()
                    .any(|file| path.ends_with(file.replace('/', std::path::MAIN_SEPARATOR_STR)))
            });
            let format = path
                .extension()
                .map(|ext| ext.to_string_lossy().to_ascii_uppercase())
                .unwrap_or_else(|| "—".into());
            let mtp_sidecar = format == "JNS"
                && path
                    .file_name()
                    .map(|name| {
                        name.to_string_lossy()
                            .to_ascii_lowercase()
                            .ends_with("-mtp.jns")
                    })
                    .unwrap_or(false);
            // A GGUF name is not a verdict: a native-MTP main can end in
            // `-mtp.gguf`, and a head can carry a neutral name. The row reads
            // the file's own header instead.
            let mtp_head = if mtp_sidecar {
                false
            } else if format == "JNS" {
                jns_heads.get(&path).copied().unwrap_or(false)
            } else if format == "GGUF" {
                crate::mtp_head::is_head_file(&path)
            } else {
                false
            };
            let mtp_sidecar_path = if format == "JNS" && !mtp_sidecar {
                let sidecar = crate::conversion_plan::sidecar_path(&path);
                sidecar
                    .is_file()
                    .then(|| sidecar.to_string_lossy().to_string())
            } else {
                None
            };
            let mtp_configured = if format == "JNS" && !mtp_sidecar && !mtp_head {
                let sidecar = crate::conversion_plan::sidecar_path(&path);
                settings.mtp_mode.eq_ignore_ascii_case("file")
                    && (crate::mtp_head::setting_matches_path(&settings.mtp_path, &sidecar)
                        || settings.model_bundles.iter().any(|bundle| {
                            crate::mtp_head::setting_matches_path(&bundle.mtp_path, &sidecar)
                        }))
            } else {
                false
            };
            let features = if format == "GGUF" {
                crate::gguf::features(path.to_string_lossy().as_ref())
            } else {
                None
            };
            let haystack = record
                .map(|value| value.repo.clone())
                .or_else(|| features.as_ref().and_then(|value| value.name.clone()))
                .unwrap_or_else(|| name.clone());
            let (thinking, tools, capabilities_source) =
                detect_capabilities(features.as_ref(), &haystack);
            let (moe, expert_count, expert_used_count) = features
                .as_ref()
                .map(|value| (value.moe, value.expert_count, value.expert_used_count))
                .unwrap_or((false, None, None));
            let size_bytes = fs::metadata(&path).map(|meta| meta.len()).unwrap_or(0);
            // The manifest only names a quantization for files this app
            // downloaded, and the repository name often omits it. A GGUF
            // copied in by hand therefore used to show "—" even though its
            // header names the dominant tensor type. Prefer, in order: the
            // recorded download, the file/repository name, then the header.
            let header_info = if format == "GGUF" {
                crate::companions::inspect_gguf_metadata(path.to_string_lossy().as_ref()).ok()
            } else {
                None
            };
            let header_quant = header_info.as_ref().map(|info| info.quant.clone());
            let lora = header_info
                .as_ref()
                .map(|info| info.role == crate::companions::ModelRole::LoraAdapter)
                .unwrap_or(false);
            let mmproj = header_info
                .as_ref()
                .map(|info| info.role == crate::companions::ModelRole::Mmproj)
                .unwrap_or(false)
                || (format == "JNS"
                    && path
                        .file_name()
                        .map(|name| {
                            crate::jns::is_vision_jns_name(&name.to_string_lossy())
                        })
                        .unwrap_or(false));
            // Expert tensors also name LoRA targets and CLIP layers; only a
            // runnable main model carries the MoE badge.
            let moe = moe && !lora && !mmproj;
            let (expert_count, expert_used_count) = if moe {
                (expert_count, expert_used_count)
            } else {
                (None, None)
            };
            let inferred =
                infer_quant(&format!("{} {} {}", name, haystack, path.to_string_lossy()));
            let quant = choose_quant(
                record.map(|value| value.quant.as_str()),
                &inferred,
                header_quant.as_deref(),
                format == "GGUF",
            );
            let fit = crate::fit::estimate_model_fit_parallel(
                size_bytes,
                features.as_ref().and_then(|value| value.layer_count),
                if format == "GGUF" {
                    settings.llama_ctx_size
                } else {
                    settings.ctx_size
                },
                &hardware,
                settings.parallel_slots,
            );
            LibraryModel {
                name,
                size_bytes,
                path: path.to_string_lossy().to_string(),
                format,
                quant,
                architecture: infer_architecture(&haystack),
                parameters: infer_parameters(&haystack),
                publisher: record
                    .and_then(|value| value.repo.split('/').next().map(str::to_string))
                    .unwrap_or_else(|| "local".into()),
                repo: record.map(|value| value.repo.clone()),
                downloaded_at: record.map(|value| value.saved_at.clone()),
                thinking,
                tools,
                capabilities_source,
                duplicate: false,
                same_repo_count: 1,
                fit,
                lora,
                mmproj,
                moe,
                expert_count,
                expert_used_count,
                mtp_sidecar,
                mtp_head,
                mtp_configured,
                mtp_sidecar_path,
            }
        })
        .collect();

    let mut repo_counts: HashMap<String, usize> = HashMap::new();
    let mut copy_counts: HashMap<(String, u64), usize> = HashMap::new();
    for model in &models {
        if model.mtp_sidecar || model.mtp_head {
            continue;
        }
        if let Some(repo) = &model.repo {
            *repo_counts.entry(repo.clone()).or_default() += 1;
        }
        *copy_counts
            .entry((model.name.to_lowercase(), model.size_bytes))
            .or_default() += 1;
    }
    for model in &mut models {
        if model.mtp_sidecar || model.mtp_head {
            continue;
        }
        model.same_repo_count = model
            .repo
            .as_ref()
            .and_then(|repo| repo_counts.get(repo).copied())
            .unwrap_or(1);
        model.duplicate = copy_counts
            .get(&(model.name.to_lowercase(), model.size_bytes))
            .copied()
            .unwrap_or(1)
            > 1;
    }

    // Detached heads and generated sidecars belong to a main model. They are
    // files in the folder, but they must not appear in any model picker.
    models.retain(|model| {
        !model.mtp_sidecar
            && !model.mtp_head
            && !(model.format == "JNS" && model.mmproj)
    });

    models.sort_by(|a, b| {
        b.size_bytes
            .cmp(&a.size_bytes)
            .then(a.name.to_lowercase().cmp(&b.name.to_lowercase()))
    });
    models
}

#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct DownloadRecord {
    pub repo: String,
    pub quant: String,
    pub files: Vec<String>,
    pub saved_at: String,
    #[serde(default)]
    pub size_bytes: u64,
    /// Expected SHA-256 for each repo-relative file, when Hugging Face's LFS
    /// metadata provides it.
    #[serde(default)]
    pub checksums: HashMap<String, String>,
}

fn manifest_path(root: &Path) -> PathBuf {
    root.join(".mikrotitan").join("downloads.json")
}

/// Download records written before the rename live in `.janas`. They are still
/// read so existing files keep verifying, and the next record written moves
/// them into the MikroTitan folder.
fn legacy_manifest_path(root: &Path) -> PathBuf {
    root.join(".janas").join("downloads.json")
}

pub fn read_download_manifest(root: &Path) -> Vec<DownloadRecord> {
    let path = manifest_path(root);
    let path = if path.is_file() {
        path
    } else {
        legacy_manifest_path(root)
    };
    fs::read_to_string(path)
        .ok()
        .and_then(|raw| serde_json::from_str::<Vec<DownloadRecord>>(&raw).ok())
        .unwrap_or_default()
}

pub fn record_download(root: &Path, record: DownloadRecord) {
    let mut records = read_download_manifest(root);
    if let Some(existing) = records
        .iter_mut()
        .find(|existing| existing.repo == record.repo && existing.quant == record.quant)
    {
        *existing = record;
    } else {
        records.push(record);
    }
    let path = manifest_path(root);
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(&records) {
        let _ = fs::write(path, json);
    }
}

/// Verify a local model against the checksum recorded when it was downloaded.
#[tauri::command]
pub async fn verify_local_model(
    store: State<'_, std::sync::Arc<SettingsStore>>,
    path: String,
) -> AppResult<ModelVerification> {
    let settings = store.get();
    let target = validate_model_file(&settings, &path)?;
    let size_bytes = fs::metadata(&target)?.len();
    let manifest = read_download_manifest(&expand_home(&settings.models_dir));
    let relative = manifest.iter().find_map(|record| {
        record
            .files
            .iter()
            .find(|file| target.ends_with(file.replace('/', std::path::MAIN_SEPARATOR_STR)))
            .map(|file| (record, file.clone()))
    });
    let expected = relative
        .as_ref()
        .and_then(|(record, file)| record.checksums.get(file).cloned());
    let hash_path = target.clone();
    let actual = tauri::async_runtime::spawn_blocking(move || {
        sha256_file(&hash_path).map_err(|err| {
            AppError::message(format!("Could not hash {}: {err}", hash_path.display()))
        })
    })
    .await
    .map_err(|err| AppError::message(format!("Could not hash that model: {err}")))??;
    let (ok, message) = match expected.as_deref() {
        Some(expected) if !expected.eq_ignore_ascii_case(&actual) => (
            false,
            "Checksum mismatch. This file may be corrupt or was not downloaded by MikroTitan."
                .to_string(),
        ),
        Some(_) => (true, "Verified against the download checksum.".to_string()),
        None => (
            true,
            "No upstream checksum is recorded; the SHA-256 is shown for comparison.".to_string(),
        ),
    };
    Ok(ModelVerification {
        path: target.to_string_lossy().to_string(),
        size_bytes,
        sha256: actual,
        expected,
        ok,
        message,
    })
}

#[tauri::command]
pub async fn delete_local_model(
    store: State<'_, std::sync::Arc<SettingsStore>>,
    supervisor: State<'_, std::sync::Arc<EngineSupervisor>>,
    path: String,
) -> AppResult<u64> {
    let mut settings = store.get();
    let target = validate_model_file(&settings, &path)?;

    // Only a child that is actually running owns a file. The old guard also
    // counted the other engine's saved path, so a model that was merely
    // selected once blocked the delete after the user switched engines.
    if let Some(active) = supervisor.inner().active_info().await {
        if active_engine_uses_path(&active, &target) {
            return Err(AppError::message(
                "That model is loaded by the running engine. Stop the engine before deleting it.",
            ));
        }
    }

    let bytes = fs::metadata(&target)?.len();
    // Deleting a model also drops the saved paths that name it. Otherwise the
    // next launch would fail on a file that no longer exists.
    if forget_model_paths(&mut settings, &target) {
        store.save(settings)?;
    }
    fs::remove_file(&target)?;
    Ok(bytes)
}

/// True when the running child was launched with this file as its main model
/// or vision projector. Draft, MTP and LoRA files are not in the public launch
/// summary; a running child already holds them open, so their saved paths are
/// cleared without blocking the delete.
fn active_engine_uses_path(active: &ActiveEngineInfo, target: &Path) -> bool {
    std::iter::once(active.model.as_str())
        .chain(active.mmproj_path.as_deref())
        .filter(|value| !value.trim().is_empty())
        .filter_map(|value| expand_home(value).canonicalize().ok())
        .any(|active| active == target)
}

fn path_is(value: &str, target: &Path) -> bool {
    !value.trim().is_empty()
        && expand_home(value).canonicalize().ok().as_deref() == Some(target)
}

/// Remove every saved reference to a file that is about to be deleted.
/// Returns true when the settings changed and must be persisted.
fn forget_model_paths(settings: &mut AppSettings, target: &Path) -> bool {
    let mut changed = false;
    for value in [&mut settings.model_path, &mut settings.llama_model_path] {
        if path_is(value, target) {
            value.clear();
            changed = true;
        }
    }
    if path_is(&settings.llama_mmproj_path, target) {
        settings.llama_mmproj_path.clear();
        changed = true;
    }
    if path_is(&settings.llama_draft_path, target) {
        settings.llama_draft_path.clear();
        changed = true;
    }
    if path_is(&settings.llama_mtp_path, target) {
        settings.llama_mtp_path.clear();
        settings.llama_mtp_mode = "off".into();
        changed = true;
    }
    if path_is(&settings.draft_path, target) {
        settings.draft_path.clear();
        changed = true;
    }
    if path_is(&settings.mtp_path, target) {
        settings.mtp_path.clear();
        settings.mtp_mode = "off".into();
        changed = true;
    }
    let loras = settings.llama_loras.len();
    settings
        .llama_loras
        .retain(|lora| !path_is(&lora.path, target));
    changed |= settings.llama_loras.len() != loras;

    let mut removed_bundle = false;
    settings.model_bundles.retain_mut(|bundle| {
        if path_is(&bundle.main_model_path, target) {
            removed_bundle = true;
            return false;
        }
        for value in [
            &mut bundle.mmproj_path,
            &mut bundle.draft_model_path,
            &mut bundle.mtp_path,
        ] {
            if path_is(value, target) {
                value.clear();
                changed = true;
            }
        }
        let loras = bundle.loras.len();
        bundle.loras.retain(|lora| !path_is(&lora.path, target));
        changed |= bundle.loras.len() != loras;
        true
    });
    if removed_bundle {
        changed = true;
        if !settings.active_bundle_id.is_empty()
            && !settings
                .model_bundles
                .iter()
                .any(|bundle| bundle.id == settings.active_bundle_id)
        {
            settings.active_bundle_id.clear();
        }
    }
    // The deleted model's profile must not outlive the file, and no other
    // profile may keep a companion path that now points at nothing.
    if crate::settings::forget_model_profile_paths(settings, target) {
        changed = true;
    }
    changed
}

#[tauri::command]
pub fn library_disk(store: State<'_, std::sync::Arc<SettingsStore>>) -> LibraryDisk {
    let settings = store.get();
    let root = expand_home(&settings.models_dir);
    let mut files = Vec::new();
    scan_library_files(&root, 0, &mut files);
    let total_bytes = files
        .iter()
        .filter_map(|path| fs::metadata(path).ok())
        .map(|meta| meta.len())
        .sum();
    LibraryDisk {
        models_dir: root.to_string_lossy().to_string(),
        total_bytes,
        free_bytes: free_disk_bytes(&root),
    }
}

fn validate_model_file(settings: &AppSettings, path: &str) -> AppResult<PathBuf> {
    let root = expand_home(&settings.models_dir)
        .canonicalize()
        .map_err(|_| AppError::message("Set an existing models folder in Settings first."))?;
    let target = expand_home(path)
        .canonicalize()
        .map_err(|err| AppError::message(format!("Could not find that model: {err}")))?;
    if !target.starts_with(&root) {
        return Err(AppError::message(
            "Only models inside the configured models folder can be managed here.",
        ));
    }
    let extension = target
        .extension()
        .map(|ext| ext.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    if extension != "gguf" && extension != "jns" {
        return Err(AppError::message(
            "Only .gguf and .jns model files can be managed.",
        ));
    }
    if !target.is_file() {
        return Err(AppError::message("That model path is not a file."));
    }
    Ok(target)
}

#[cfg(unix)]
pub(crate) fn free_disk_bytes(path: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let path = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(path.as_ptr(), &mut stat) } == 0 {
        Some((stat.f_bavail as u64).saturating_mul(stat.f_frsize as u64))
    } else {
        None
    }
}

#[cfg(not(unix))]
pub(crate) fn free_disk_bytes(_path: &Path) -> Option<u64> {
    None
}

// ---------------------------------------------------------------------------
// External source links
// ---------------------------------------------------------------------------

/// Open a citation in the user's real browser. The webview cannot navigate
/// away from the app, and target="_blank" links are silently ignored there.
#[tauri::command]
pub fn open_external(url: String) -> AppResult<()> {
    let target = validate_external_url(&url)?;
    launch_external(&target)
}

fn validate_external_url(input: &str) -> AppResult<String> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(AppError::message("The source link is empty."));
    }
    if trimmed.chars().count() > 4_096 {
        return Err(AppError::message("The source link is too long to open."));
    }
    let parsed = reqwest::Url::parse(trimmed)
        .map_err(|err| AppError::message(format!("That source link is not a valid URL: {err}")))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(AppError::message(
            "Only http and https source links can be opened.",
        ));
    }
    if parsed.host_str().map(str::is_empty).unwrap_or(true) {
        return Err(AppError::message("The source link has no host."));
    }
    Ok(parsed.to_string())
}

#[cfg(target_os = "linux")]
fn launch_external(url: &str) -> AppResult<()> {
    for program in ["xdg-open", "gio", "sensible-browser"] {
        let mut command = Command::new(program);
        if program == "gio" {
            command.arg("open");
        }
        command
            .arg(url)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        if command.spawn().is_ok() {
            return Ok(());
        }
    }
    Err(AppError::message(
        "No system URL handler was found. Install xdg-utils or open the source manually.",
    ))
}

#[cfg(target_os = "macos")]
fn launch_external(url: &str) -> AppResult<()> {
    Command::new("open")
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map(|_| ())
        .map_err(|err| AppError::message(format!("Could not open the source: {err}")))
}

#[cfg(target_os = "windows")]
fn launch_external(url: &str) -> AppResult<()> {
    Command::new("cmd")
        .args(["/C", "start", ""])
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map(|_| ())
        .map_err(|err| AppError::message(format!("Could not open the source: {err}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    const TYPE_UINT32: u32 = 4;
    const TYPE_STRING: u32 = 8;

    fn push_key(bytes: &mut Vec<u8>, key: &str) {
        bytes.extend((key.len() as u64).to_le_bytes());
        bytes.extend(key.as_bytes());
    }

    fn push_string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend((value.len() as u64).to_le_bytes());
        bytes.extend(value.as_bytes());
    }

    fn push_string_kv(bytes: &mut Vec<u8>, key: &str, value: &str) {
        push_key(bytes, key);
        bytes.extend(TYPE_STRING.to_le_bytes());
        push_string(bytes, value);
    }

    fn push_u32_kv(bytes: &mut Vec<u8>, key: &str, value: u32) {
        push_key(bytes, key);
        bytes.extend(TYPE_UINT32.to_le_bytes());
        bytes.extend(value.to_le_bytes());
    }

    fn push_tensor(bytes: &mut Vec<u8>, name: &str) {
        push_key(bytes, name);
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
    }

    /// Write a GGUF header with one `nextn` tensor in each listed block.
    fn write_gguf(path: &Path, architecture: &str, block_count: u32, blocks: &[u32]) {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend((blocks.len() as u64).to_le_bytes());
        bytes.extend(3u64.to_le_bytes());
        push_string_kv(&mut bytes, "general.architecture", architecture);
        push_u32_kv(
            &mut bytes,
            &format!("{architecture}.nextn_predict_layers"),
            1,
        );
        push_u32_kv(
            &mut bytes,
            &format!("{architecture}.block_count"),
            block_count,
        );
        for block in blocks {
            push_tensor(&mut bytes, &format!("blk.{block}.nextn.eh_proj.weight"));
        }
        fs::write(path, bytes).expect("write a GGUF header");
    }

    #[cfg(target_os = "linux")]
    fn topology_root(tag: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "mt-cpu-topology-{tag}-{}-{}",
            std::process::id(),
            crate::util::now_ms()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create topology root");
        root
    }

    #[cfg(target_os = "linux")]
    fn write_cpu(
        root: &Path,
        cpu: u32,
        package: u32,
        core: u32,
        capacity: Option<u32>,
        online: Option<bool>,
    ) {
        let dir = root.join(format!("cpu{cpu}"));
        fs::create_dir_all(dir.join("topology")).expect("create cpu dir");
        fs::write(dir.join("topology/core_id"), core.to_string()).expect("write core_id");
        fs::write(dir.join("topology/physical_package_id"), package.to_string())
            .expect("write package id");
        if let Some(capacity) = capacity {
            fs::write(dir.join("cpu_capacity"), capacity.to_string())
                .expect("write capacity");
        }
        if let Some(online) = online {
            fs::write(dir.join("online"), if online { "1" } else { "0" })
                .expect("write online state");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn performance_cores_skip_smt_siblings() {
        let root = topology_root("smt");
        // Six physical cores with two SMT threads each.
        for core in 0..6u32 {
            write_cpu(&root, core * 2, 0, core, Some(1024), None);
            write_cpu(&root, core * 2 + 1, 0, core, Some(1024), Some(true));
        }

        assert_eq!(linux_performance_cores(&root), Some(6));
        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn performance_cores_keep_only_p_cores_on_a_hybrid_cpu() {
        let root = topology_root("hybrid");
        // Two P-cores with SMT, four E-cores without it, one offline CPU.
        write_cpu(&root, 0, 0, 0, Some(1024), None);
        write_cpu(&root, 1, 0, 0, Some(1024), Some(true));
        write_cpu(&root, 2, 0, 1, Some(1024), Some(true));
        write_cpu(&root, 3, 0, 1, Some(1024), Some(true));
        for (index, core) in (2..6u32).enumerate() {
            write_cpu(&root, 4 + index as u32, 0, core, Some(512), Some(true));
        }
        write_cpu(&root, 10, 0, 0, Some(1024), Some(false));

        assert_eq!(linux_performance_cores(&root), Some(2));
        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn performance_cores_handle_multiple_packages_and_missing_sysfs() {
        let root = topology_root("packages");
        write_cpu(&root, 0, 0, 0, None, None);
        write_cpu(&root, 1, 0, 0, None, Some(true));
        write_cpu(&root, 2, 1, 0, None, Some(true));
        write_cpu(&root, 3, 1, 0, None, Some(true));

        assert_eq!(linux_performance_cores(&root), Some(2));

        let missing = root.join("does-not-exist");
        assert_eq!(linux_performance_cores(&missing), None);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn secondary_gguf_shards_are_not_library_entries() {
        let root = std::env::temp_dir().join(format!(
            "mt-shards-{}-{}",
            std::process::id(),
            crate::util::now_ms()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("model-00001-of-00003.gguf"), b"GGUF").unwrap();
        fs::write(root.join("model-00002-of-00003.gguf"), b"GGUF").unwrap();
        fs::write(root.join("single.gguf"), b"GGUF").unwrap();
        let mut files = Vec::new();
        scan_library_files(&root, 0, &mut files);
        let names = files
            .iter()
            .filter_map(|path| path.file_name())
            .map(|name| name.to_string_lossy().to_string())
            .collect::<Vec<_>>();
        assert_eq!(names.len(), 2);
        assert!(names.contains(&"model-00001-of-00003.gguf".into()));
        assert!(names.contains(&"single.gguf".into()));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn library_hides_mtp_heads_but_keeps_the_main_row() {
        let root = std::env::temp_dir().join(format!(
            "mikrotitan-mtp-library-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let store = SettingsStore::load(root.join("config"), root.join("data"), None)
            .expect("load settings");
        let models = root.join("models");
        fs::create_dir_all(&models).expect("create models folder");
        fs::write(models.join("qwen4.jns"), vec![0u8; 400]).expect("write main");
        fs::write(models.join("qwen4-mtp.jns"), b"sidecar").expect("write sidecar");
        fs::write(models.join("qwen4-mtp-q4k.jns"), b"head").expect("write jns head");
        write_gguf(&models.join("mtp-gemma.gguf"), "gemma4exp", 9, &[8]);
        write_gguf(&models.join("main.gguf"), "gemma4exp", 9, &[0, 1, 2]);
        let native_main = models.join(
            "Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q4_K_M.jns",
        );
        let native_sidecar = models.join(
            "Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q4_K_M-mtp.jns",
        );
        fs::write(&native_main, b"native main").expect("write native main");
        fs::write(&native_sidecar, b"native sidecar").expect("write native sidecar");
        let mut settings = store.get();
        settings.models_dir = models.to_string_lossy().to_string();
        settings.mtp_mode = "file".into();
        settings.mtp_path = models
            .join("qwen4-mtp.jns")
            .to_string_lossy()
            .to_string();
        store.save(settings).expect("save settings");

        let listed = library_models_snapshot(&store);
        let names: Vec<&str> = listed.iter().map(|model| model.name.as_str()).collect();
        assert!(names.contains(&"qwen4"));
        assert!(names.contains(&"main"));
        assert!(names.contains(&"Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q4_K_M"));
        assert!(!names.contains(&"qwen4-mtp-q4k"));
        assert!(!names.contains(&"mtp-gemma"));
        assert!(!names.contains(&"Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q4_K_M-mtp"));
        let qwen = listed
            .iter()
            .find(|model| model.name == "qwen4")
            .expect("the main row");
        assert!(qwen.mtp_sidecar_path.is_some());
        assert!(qwen.mtp_configured);
        let native = listed
            .iter()
            .find(|model| Path::new(&model.path) == native_main.as_path())
            .expect("the main row whose name carries MTP");
        assert!(native.mtp_sidecar_path.is_some());
        assert!(!native.mtp_head);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_deleted_model_is_forgotten_by_every_saved_setting() {
        let root = std::env::temp_dir().join(format!(
            "mikrotitan-forget-model-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create folder");
        let main = root.join("qwen4.gguf");
        let kept = root.join("qwen4-keep.gguf");
        fs::write(&main, b"GGUF").expect("write main");
        fs::write(&kept, b"GGUF").expect("write kept");
        let target = main.canonicalize().expect("canonical main");
        let main_text = target.to_string_lossy().to_string();
        let kept_text = kept
            .canonicalize()
            .expect("canonical kept")
            .to_string_lossy()
            .to_string();

        let mut settings = AppSettings::default();
        settings.model_path = main_text.clone();
        settings.llama_model_path = main_text.clone();
        settings.llama_mmproj_path = main_text.clone();
        settings.llama_draft_path = main_text.clone();
        settings.llama_mtp_path = main_text.clone();
        settings.llama_mtp_mode = "mtp".into();
        settings.draft_path = main_text.clone();
        settings.mtp_path = main_text.clone();
        settings.mtp_mode = "file".into();
        settings.llama_loras = vec![crate::companions::LoraAttachment {
            path: main_text.clone(),
            scale: 1.0,
        }];
        settings.model_bundles = vec![
            crate::companions::ModelBundle {
                id: "bundle-a".into(),
                main_model_path: main_text.clone(),
                ..Default::default()
            },
            crate::companions::ModelBundle {
                id: "bundle-b".into(),
                main_model_path: kept_text.clone(),
                mmproj_path: main_text.clone(),
                ..Default::default()
            },
        ];
        settings.active_bundle_id = "bundle-a".into();

        assert!(forget_model_paths(&mut settings, &target));
        assert!(settings.model_path.is_empty());
        assert!(settings.llama_model_path.is_empty());
        assert!(settings.llama_mmproj_path.is_empty());
        assert!(settings.llama_draft_path.is_empty());
        assert!(settings.llama_mtp_path.is_empty());
        assert_eq!(settings.llama_mtp_mode, "off");
        assert!(settings.draft_path.is_empty());
        assert!(settings.mtp_path.is_empty());
        assert_eq!(settings.mtp_mode, "off");
        assert!(settings.llama_loras.is_empty());
        assert!(settings.active_bundle_id.is_empty());
        assert_eq!(settings.model_bundles.len(), 1);
        assert_eq!(settings.model_bundles[0].id, "bundle-b");
        assert_eq!(settings.model_bundles[0].main_model_path, kept_text);
        assert!(settings.model_bundles[0].mmproj_path.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn library_keeps_a_main_named_mtp_with_a_quant() {
        let root = std::env::temp_dir().join(format!(
            "mikrotitan-mtp-main-name-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let store = SettingsStore::load(root.join("config"), root.join("data"), None)
            .expect("load settings");
        let models = root.join("models");
        fs::create_dir_all(&models).expect("create models folder");
        fs::write(
            models.join("Qwen3.6-35B-A3B-MTP-Q4_K_M.jns"),
            vec![0u8; 400],
        )
        .expect("write the main with MTP in its name");
        fs::write(
            models.join("Qwen3.6-35B-A3B-Q4_K_M.jns"),
            vec![0u8; 400],
        )
        .expect("write the plain main");
        fs::write(
            models.join("Qwen3.6-35B-A3B-mtp-q4k.jns"),
            vec![0u8; 10],
        )
        .expect("write the real head");
        let mut settings = store.get();
        settings.models_dir = models.to_string_lossy().to_string();
        store.save(settings).expect("save settings");

        let listed = library_models_snapshot(&store);
        let names: Vec<&str> = listed.iter().map(|model| model.name.as_str()).collect();
        assert!(names.contains(&"Qwen3.6-35B-A3B-MTP-Q4_K_M"));
        assert!(names.contains(&"Qwen3.6-35B-A3B-Q4_K_M"));
        assert!(!names.contains(&"Qwen3.6-35B-A3B-mtp-q4k"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn library_reads_the_gguf_header_instead_of_the_mtp_name() {
        let root = std::env::temp_dir().join(format!(
            "mikrotitan-gguf-header-row-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let store = SettingsStore::load(root.join("config"), root.join("data"), None)
            .expect("load settings");
        let models = root.join("models");
        fs::create_dir_all(&models).expect("create models folder");
        // A full model: its header names every block, so it is not a head
        // even though the file name ends in `-mtp.gguf`.
        let blocks: Vec<u32> = (0..9).collect();
        write_gguf(
            &models.join("Qwen3.6-35B-A3B-Native-MTP-Preserved-mtp.gguf"),
            "qwen4exp",
            9,
            &blocks,
        );
        // A real single-block head whose name does not mention MTP.
        write_gguf(&models.join("qwen4-helper.gguf"), "qwen4exp", 9, &[8]);
        let mut settings = store.get();
        settings.models_dir = models.to_string_lossy().to_string();
        store.save(settings).expect("save settings");

        let listed = library_models_snapshot(&store);
        let names: Vec<&str> = listed.iter().map(|model| model.name.as_str()).collect();
        let main = "Qwen3.6-35B-A3B-Native-MTP-Preserved-mtp";
        assert!(names.contains(&main), "{names:?}");
        assert!(!names.contains(&"qwen4-helper"), "{names:?}");
        let row = listed
            .iter()
            .find(|model| model.name == main)
            .expect("the main row");
        assert!(!row.mtp_head);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn parses_nvidia_smi_memory_across_devices() {
        let (total, free) = parse_nvidia_smi_memory("24576, 512\n24576, 1024\n");
        assert_eq!(total, 2 * 24_576 * 1024 * 1024);
        assert_eq!(free, (24_576 * 2 - 1_536) * 1024 * 1024);
    }

    #[test]
    fn nvidia_smi_memory_skips_unsupported_counters() {
        let (total, free) = parse_nvidia_smi_memory("[N/A], [N/A]\n12288, 4096\n");
        assert_eq!(total, 12_288 * 1024 * 1024);
        assert_eq!(free, (12_288 - 4_096) * 1024 * 1024);

        // A driver that hides both counters must yield "unknown", not "no GPU".
        assert_eq!(parse_nvidia_smi_memory("[Not Supported], [N/A]"), (0, 0));
        // A truncated row must not be counted at all.
        assert_eq!(parse_nvidia_smi_memory("8192"), (0, 0));
    }

    fn vram(vendor: &str, total_mib: u64, used_mib: u64) -> VramDevice {
        const MIB: u64 = 1024 * 1024;
        VramDevice {
            vendor: vendor.into(),
            total_bytes: total_mib * MIB,
            used_bytes: used_mib * MIB,
        }
    }

    #[test]
    fn cuda_preference_picks_the_discrete_card_on_a_hybrid_laptop() {
        const MIB: u64 = 1024 * 1024;
        let devices = [vram("intel", 512, 64), vram("nvidia", 8_188, 1_024)];

        assert_eq!(
            select_vram(&devices, VramPreference::Cuda),
            (8_188 * MIB, (8_188 - 1_024) * MIB)
        );
        // "Any" must not sum the carve-out into the discrete card either.
        assert_eq!(select_vram(&devices, VramPreference::Any).0, 8_188 * MIB);
    }

    #[test]
    fn a_backend_preference_never_borrows_another_vendors_memory() {
        let devices = [vram("intel", 512, 0)];
        assert_eq!(select_vram(&devices, VramPreference::Cuda), (0, 0));
        assert_eq!(select_vram(&devices, VramPreference::Rocm), (0, 0));
        assert_eq!(
            select_vram(&devices, VramPreference::Any).0,
            512 * 1024 * 1024
        );
    }

    #[test]
    fn rocm_sums_matching_cards_only() {
        const MIB: u64 = 1024 * 1024;
        let devices = [
            vram("intel", 512, 0),
            vram("amd", 8_188, 188),
            vram("amd", 8_188, 188),
        ];
        assert_eq!(
            select_vram(&devices, VramPreference::Rocm),
            (2 * 8_188 * MIB, 2 * (8_188 - 188) * MIB)
        );
    }

    #[test]
    fn sysfs_scan_finds_the_discrete_card_on_a_hybrid_laptop() {
        let root = std::env::temp_dir().join(format!("mt-drm-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let igpu = root.join("card0/device");
        fs::create_dir_all(&igpu).unwrap();
        fs::write(igpu.join("vendor"), "0x8086\n").unwrap();
        fs::write(igpu.join("mem_info_vram_total"), "536870912\n").unwrap();
        fs::write(igpu.join("mem_info_vram_used"), "5368709\n").unwrap();

        let dgpu = root.join("card1/device");
        fs::create_dir_all(&dgpu).unwrap();
        fs::write(dgpu.join("vendor"), "0x10de\n").unwrap();
        fs::write(dgpu.join("mem_info_vram_total"), "8589934592\n").unwrap();
        fs::write(dgpu.join("mem_info_vram_used"), "1073741824\n").unwrap();

        // Vendor only in uevent, as some drivers expose it.
        let amd = root.join("card2/device");
        fs::create_dir_all(&amd).unwrap();
        fs::write(amd.join("uevent"), "DRIVER=amdgpu\n").unwrap();
        fs::write(amd.join("mem_info_vram_total"), "4294967296\n").unwrap();

        // Connector entries and cards without a counter are not GPUs here.
        fs::create_dir_all(root.join("card1-DP-1")).unwrap();
        fs::create_dir_all(root.join("card3/device")).unwrap();

        let devices = vram_devices_in(&root);
        assert_eq!(devices.len(), 3);
        assert_eq!(devices[0].vendor, "intel");
        assert_eq!(devices[1].vendor, "nvidia");
        assert_eq!(devices[2].vendor, "amd");

        const GIB: u64 = 1024 * 1024 * 1024;
        assert_eq!(
            select_vram(&devices, VramPreference::Cuda),
            (8 * GIB, 7 * GIB)
        );
        // The iGPU carve-out is never substituted for a missing NVIDIA card.
        assert_eq!(select_vram(&devices[..1], VramPreference::Cuda), (0, 0));
        assert_eq!(select_vram(&devices, VramPreference::Rocm).0, 4 * GIB);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn library_quant_prefers_a_specific_value_and_falls_back_to_the_header() {
        // A hand-copied GGUF with a neutral name and no manifest record.
        assert_eq!(choose_quant(None, "—", Some("Q4_K"), true), "Q4_K");
        // Older manifests stored the container name; it must not hide the header.
        assert_eq!(choose_quant(Some("GGUF"), "—", Some("Q5_K"), true), "Q5_K");
        // The recorded download is the most exact source.
        assert_eq!(
            choose_quant(Some("Q4_K_M"), "—", Some("Q4_K"), true),
            "Q4_K_M"
        );
        // The file name is more specific than the dominant tensor type.
        assert_eq!(choose_quant(None, "Q8_0", Some("Q4_K"), true), "Q8_0");
        // Nothing known at all.
        assert_eq!(choose_quant(None, "—", None, true), "GGUF");
        assert_eq!(choose_quant(None, "—", Some("Q4_K"), false), "—");
    }

    #[test]
    fn detects_thinking_and_tool_capabilities_from_templates_and_names() {
        let qwen_template =
            "{%- if tools %}<tool_call>{% endif %}{%- if enable_thinking %}reasoning{% endif %}";
        assert_eq!(template_capabilities(qwen_template), (true, true));

        let llama_template = "{%- if tools %}<|python_tag|>{% endif %}";
        assert_eq!(template_capabilities(llama_template), (false, true));

        assert_eq!(inferred_capabilities("Qwen3-0.6B-Q4_K_M"), (true, true));
        assert_eq!(inferred_capabilities("llama-2-7b"), (false, false));
    }

    #[test]
    fn decodes_duckduckgo_redirects_and_rejects_unsafe_urls() {
        let url = decode_href(
            "//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpage%3Fa%3D1&rut=abc",
        )
        .unwrap();
        assert_eq!(url, "https://example.com/page?a=1");
        assert!(decode_href("javascript:alert(1)").is_none());
        assert!(decode_href("file:///etc/passwd").is_none());
        assert!(decode_href("/relative/path").is_none());
        assert!(decode_href("https://example.com/a?x=1&amp;y=2").is_some());
    }

    #[test]
    fn parses_results_from_anchors_not_css() {
        let html = r#"
          <style>.result__a { color: red } .result__snippet { font: serif }</style>
          <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fdocs&rut=x">Example docs</a>
          <a class="result__snippet" href="https://example.com/docs">A useful snippet.</a>
          <a class="result__a" href="https://rust-lang.org/">Rust</a>
        "#;
        let results = parse_search_results(html, "result__a");
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].0, "Example docs");
        assert_eq!(results[0].1, "https://example.com/docs");
        assert_eq!(results[0].2, "A useful snippet.");
        assert_eq!(results[1].1, "https://rust-lang.org/");
    }

    #[test]
    fn parses_bing_blocks() {
        let html = r#"
          <li class="b_algo"><h2><a href="https://example.org/story">Story title</a></h2>
          <div><p>A short summary of the story.</p></div></li>
        "#;
        let results = parse_bing_results(html);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, "Story title");
        assert_eq!(results[0].1, "https://example.org/story");
        assert_eq!(results[0].2, "A short summary of the story.");
    }

    #[test]
    fn validates_external_source_links() {
        assert!(validate_external_url("https://example.com/page").is_ok());
        assert!(validate_external_url("javascript:alert(1)").is_err());
        assert!(validate_external_url("file:///etc/passwd").is_err());
        assert!(validate_external_url("not a url").is_err());
    }

    #[test]
    fn hashes_model_files_with_sha256() {
        let path =
            std::env::temp_dir().join(format!("janas-sha-{}.bin", uuid::Uuid::new_v4().simple()));
        fs::write(&path, b"abc").expect("write fixture");
        assert_eq!(
            sha256_file(&path).expect("hash"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let _ = fs::remove_file(path);
    }

    #[tokio::test]
    #[ignore = "network-dependent smoke test"]
    async fn live_search_returns_openable_sources() {
        let response = web_search("Tauri 2 release notes".into(), Some(1))
            .await
            .expect("live search failed");
        assert!(!response.results.is_empty());
        assert!(response.results.iter().all(|result| {
            result.url.starts_with("http://") || result.url.starts_with("https://")
        }));
        assert!(response
            .results
            .iter()
            .all(|result| !result.title.eq_ignore_ascii_case("go")));
    }

    #[test]
    fn telemetry_prefers_the_launch_then_the_selected_model() {
        let root = std::env::temp_dir().join(format!(
            "mt-telemetry-model-{}-{}",
            std::process::id(),
            crate::util::now_ms()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let janas = root.join("janas.jns");
        let llama = root.join("qwen.gguf");
        fs::write(&janas, vec![0u8; 128]).unwrap();
        fs::write(&llama, vec![0u8; 4096]).unwrap();

        assert_eq!(
            telemetry_model(None, &janas.to_string_lossy()),
            (128, "janas".into())
        );
        let llama_path = llama.to_string_lossy().into_owned();
        assert_eq!(telemetry_model(None, &llama_path), (4096, "qwen".into()));
        assert_eq!(telemetry_model(None, ""), (0, "—".into()));
        assert_eq!(telemetry_model(None, "  "), (0, "—".into()));
        assert_eq!(
            telemetry_model(Some(&llama), "/models/other.jns"),
            (4096, "qwen".into())
        );
        assert_eq!(
            telemetry_model(Some(&root.join("missing.gguf")), &llama_path),
            (0, "missing".into())
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn launch_model_requires_the_sampled_pid() {
        let info = ActiveEngineInfo {
            kind: crate::engines::EngineKind::Llama,
            pid: 77,
            host: "127.0.0.1".into(),
            port: 8081,
            model: "/models/qwen.gguf".into(),
            context_window: 4096,
            mmproj_path: None,
            version: None,
            adapter: "test".into(),
            warning: None,
            started_at_ms: 0,
            calibration_supported: false,
            base_url: None,
        };

        assert_eq!(
            launch_model_for_pid(Some(&info), Some(77)),
            Some(Path::new("/models/qwen.gguf"))
        );
        assert_eq!(launch_model_for_pid(Some(&info), Some(78)), None);
        assert_eq!(launch_model_for_pid(Some(&info), None), None);
        assert_eq!(launch_model_for_pid(None, Some(77)), None);
    }
}
