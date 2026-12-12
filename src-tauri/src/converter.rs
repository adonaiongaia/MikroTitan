use std::{
    collections::HashMap,
    fs,
    io::{BufReader, Read},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{Arc, Mutex, OnceLock},
    time::Duration,
};

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Manager};

use crate::{
    conversion_plan::{self, PreflightReport},
    error::{AppError, AppResult},
    settings::{self, AppSettings, SettingsStore},
    util::{now_ms, truncate_line},
};

#[derive(Debug, Clone, Deserialize)]
pub struct ConvertRequest {
    pub input: String,
    pub output: String,
    #[serde(default)]
    pub overwrite: bool,
    /// `gguf2jns --panels`: move ternary `PTQ1_0` weights into eight-row
    /// panels. `None` decides from the file.
    #[serde(default)]
    pub panels: Option<bool>,
    /// `Some(false)` passes `--no-mtp`; `None` keeps the block.
    #[serde(default)]
    pub extract_mtp: Option<bool>,
    /// Remove the source `.gguf` after the `.jns` and its MTP sidecar verify.
    #[serde(default)]
    pub delete_source: bool,
    /// Accept the pre-flight warnings and convert anyway.
    #[serde(default)]
    pub acknowledge_warnings: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ConversionStarted {
    pub run_id: String,
    pub command: String,
    pub converter_path: String,
    pub output_path: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ConverterLog {
    pub run_id: String,
    pub stream: String,
    pub line: String,
    pub timestamp_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ConverterProgress {
    pub run_id: String,
    pub percent: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ConversionFinished {
    pub run_id: String,
    pub success: bool,
    pub code: Option<i32>,
    pub elapsed_ms: u64,
    pub output_path: String,
    pub output_size: u64,
    /// `<model>-mtp.jns`, when the converter wrote one.
    pub mtp_path: Option<String>,
    pub mtp_size: u64,
    pub deleted_source: bool,
    pub warnings: Vec<String>,
    pub message: String,
    /// `model` for a main conversion, `head` for a detached MTP head.
    pub kind: String,
}

/// What the resolved converter binary accepts. `gguf2jns` grew `--panels` and
/// `--no-mtp` over time, so the app asks instead of assuming.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct ConverterCapabilities {
    positional: bool,
    panels: bool,
    no_mtp: bool,
}

struct ActiveConversion {
    run_id: String,
    child: Arc<Mutex<Child>>,
}

#[derive(Default)]
pub struct ConverterManager {
    active: Mutex<Option<ActiveConversion>>,
}

impl ConverterManager {
    pub fn new() -> Self {
        Self::default()
    }

    fn ensure_idle(&self) -> AppResult<()> {
        if self
            .active
            .lock()
            .map(|guard| guard.is_some())
            .unwrap_or(false)
        {
            return Err(AppError::message(
                "A conversion is already running. Cancel it or wait for it to finish.",
            ));
        }
        Ok(())
    }

    pub fn start(
        &self,
        app: &AppHandle,
        settings: &AppSettings,
        request: ConvertRequest,
    ) -> AppResult<ConversionStarted> {
        self.start_inner(app, settings, request, None)
    }

    /// Start a model conversion that hands off to a detached MTP head when
    /// the `.jns` is written. The download tray uses this for one click.
    fn start_inner(
        &self,
        app: &AppHandle,
        settings: &AppSettings,
        request: ConvertRequest,
        follow_up_head: Option<PathBuf>,
    ) -> AppResult<ConversionStarted> {
        self.ensure_idle()?;

        let input = settings::expand_home(&request.input);
        let output = settings::expand_home(&request.output);

        if !input.is_file() {
            return Err(AppError::message(format!(
                "The input file does not exist: {}",
                input.display()
            )));
        }
        if !input
            .extension()
            .map(|ext| ext.eq_ignore_ascii_case("gguf"))
            .unwrap_or(false)
        {
            return Err(AppError::message(
                "Choose a .gguf file. Janas converts GGUF models into its .jns format.",
            ));
        }
        if output.as_os_str().is_empty() {
            return Err(AppError::message(
                "Choose an output file for the .jns model.",
            ));
        }
        if output == input {
            return Err(AppError::message(
                "The output file must be different from the input file.",
            ));
        }
        if !output
            .extension()
            .map(|ext| ext.eq_ignore_ascii_case("jns"))
            .unwrap_or(false)
        {
            return Err(AppError::message("The output file must end in .jns."));
        }
        if output.exists() && !request.overwrite {
            return Err(AppError::message(format!(
                "{} already exists. Enable overwrite or choose another name.",
                output.display()
            )));
        }

        let plan = build_preflight(&request)?;
        gate(&plan, request.acknowledge_warnings)?;

        if let Some(parent) = output.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        let (converter, is_positional) = resolve_converter(&settings.converter_path)?;
        let capabilities = capabilities_for(&converter, is_positional);
        // Only the first shard carries the metadata gguf2jns reads; a caller
        // that picked shard 3 is corrected here, not in the UI.
        let input_path = conversion_plan::canonical_first(&input).unwrap_or_else(|| input.clone());
        let keep_mtp = request.extract_mtp.unwrap_or(true);
        let args = command_args(capabilities, &input_path, &output, plan.panels, keep_mtp);

        let mut command = Command::new(&converter);
        command.args(&args);

        command
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x0800_0000);
        }

        let display_command = format_command(&converter, &args);

        let mut child = command.spawn().map_err(|err| {
            AppError::message(format!(
                "Could not start {}: {err}. Check the converter path in Settings.",
                converter.display()
            ))
        })?;

        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let child = Arc::new(Mutex::new(child));
        let run_id = uuid::Uuid::new_v4().to_string();
        let started_ms = now_ms();
        let run_id_for_state = run_id.clone();

        *self
            .active
            .lock()
            .map_err(|_| AppError::message("Converter state is locked."))? =
            Some(ActiveConversion {
                run_id: run_id.clone(),
                child: child.clone(),
            });

        let started_payload = ConversionStarted {
            run_id: run_id.clone(),
            command: display_command.clone(),
            converter_path: converter.to_string_lossy().to_string(),
            output_path: output.to_string_lossy().to_string(),
        };
        let _ = app.emit("convert://started", started_payload.clone());
        let _ = app.emit(
            "convert://log",
            ConverterLog {
                run_id: run_id.clone(),
                stream: "system".into(),
                line: format!("$ {display_command}"),
                timestamp_ms: started_ms,
            },
        );
        if request.extract_mtp == Some(false) && !capabilities.no_mtp {
            let _ = app.emit(
                "convert://log",
                ConverterLog {
                    run_id: run_id.clone(),
                    stream: "system".into(),
                    line: "This converter build has no --no-mtp flag, so the MTP block is kept."
                        .into(),
                    timestamp_ms: now_ms(),
                },
            );
        }
        if plan.panels && !capabilities.panels {
            let _ = app.emit(
                "convert://log",
                ConverterLog {
                    run_id: run_id.clone(),
                    stream: "system".into(),
                    line:
                        "This converter build has no --panels flag, so ternary weights stay flat."
                            .into(),
                    timestamp_ms: now_ms(),
                },
            );
        }
        if !plan.warnings.is_empty() {
            let _ = app.emit(
                "convert://log",
                ConverterLog {
                    run_id: run_id.clone(),
                    stream: "system".into(),
                    line: format!(
                        "Pre-flight accepted with {} warning(s): {}",
                        plan.warnings.len(),
                        plan.warnings.join(" ")
                    ),
                    timestamp_ms: now_ms(),
                },
            );
        }
        let last_percent = Arc::new(Mutex::new(None::<f64>));
        let mut readers = Vec::new();
        if let Some(stdout) = stdout {
            readers.push(spawn_reader(
                app.clone(),
                run_id.clone(),
                stdout,
                "stdout",
                last_percent.clone(),
            ));
        }
        if let Some(stderr) = stderr {
            readers.push(spawn_reader(
                app.clone(),
                run_id.clone(),
                stderr,
                "stderr",
                last_percent.clone(),
            ));
        }

        let store = app
            .try_state::<Arc<SettingsStore>>()
            .map(|state| state.inner().clone());
        let mtp_path = conversion_plan::sidecar_path(&output);
        spawn_monitor(
            app.clone(),
            self_arc(app),
            child,
            run_id_for_state,
            MonitorContext {
                output,
                input: input_path,
                mtp: mtp_path,
                mtp_expected: plan.mtp.expected,
                delete_source: request.delete_source,
                warnings: plan.warnings.clone(),
                store,
                started_ms,
                follow_up_head,
                head: false,
            },
            readers,
        );

        Ok(started_payload)
    }

    /// Convert a detached MTP head beside its model. The plan chooses the
    /// upstream tool from the head's own header.
    pub fn start_head(
        &self,
        app: &AppHandle,
        settings: &AppSettings,
        request: crate::mtp_head::HeadConvertRequest,
    ) -> AppResult<ConversionStarted> {
        self.ensure_idle()?;
        let plan = crate::mtp_head::plan(settings, &request)?;

        if let Some(parent) = plan.output.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        let mut command = Command::new(&plan.binary);
        command.args(&plan.args);
        command
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x0800_0000);
        }

        let display_command = format_command(&plan.binary, &plan.args);
        let mut child = command.spawn().map_err(|err| {
            AppError::message(format!(
                "Could not start {}: {err}. Install the Janas tools from Setup or check the converter path in Settings.",
                plan.binary.display()
            ))
        })?;

        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let child = Arc::new(Mutex::new(child));
        let run_id = uuid::Uuid::new_v4().to_string();
        let started_ms = now_ms();
        let run_id_for_state = run_id.clone();

        *self
            .active
            .lock()
            .map_err(|_| AppError::message("Converter state is locked."))? =
            Some(ActiveConversion {
                run_id: run_id.clone(),
                child: child.clone(),
            });

        let started_payload = ConversionStarted {
            run_id: run_id.clone(),
            command: display_command.clone(),
            converter_path: plan.binary.to_string_lossy().to_string(),
            output_path: plan.output.to_string_lossy().to_string(),
        };
        let _ = app.emit("convert://started", started_payload.clone());
        let _ = app.emit(
            "convert://log",
            ConverterLog {
                run_id: run_id.clone(),
                stream: "system".into(),
                line: format!("$ {display_command}"),
                timestamp_ms: started_ms,
            },
        );
        let _ = app.emit(
            "convert://log",
            ConverterLog {
                run_id: run_id.clone(),
                stream: "system".into(),
                line: format!(
                    "MTP head {} → {}. The engine finds it beside the model.",
                    plan.head.display(),
                    plan.output.display()
                ),
                timestamp_ms: now_ms(),
            },
        );

        let last_percent = Arc::new(Mutex::new(None::<f64>));
        let mut readers = Vec::new();
        if let Some(stdout) = stdout {
            readers.push(spawn_reader(
                app.clone(),
                run_id.clone(),
                stdout,
                "stdout",
                last_percent.clone(),
            ));
        }
        if let Some(stderr) = stderr {
            readers.push(spawn_reader(
                app.clone(),
                run_id.clone(),
                stderr,
                "stderr",
                last_percent.clone(),
            ));
        }

        let store = app
            .try_state::<Arc<SettingsStore>>()
            .map(|state| state.inner().clone());
        spawn_monitor(
            app.clone(),
            self_arc(app),
            child,
            run_id_for_state,
            MonitorContext {
                output: plan.output.clone(),
                input: plan.head.clone(),
                mtp: plan.output.clone(),
                mtp_expected: true,
                delete_source: false,
                warnings: Vec::new(),
                store,
                started_ms,
                follow_up_head: None,
                head: true,
            },
            readers,
        );

        Ok(started_payload)
    }

    /// Build a downloaded head in one action. When the main `.jns` is still
    /// missing, the model is converted first and the head follows it.
    pub fn start_head_after_download(
        &self,
        app: &AppHandle,
        settings: &AppSettings,
        request: crate::mtp_head::HeadAfterDownloadRequest,
    ) -> AppResult<ConversionStarted> {
        let head = settings::expand_home(request.head.trim());
        let main = settings::expand_home(request.main.trim());
        if !head.is_file() {
            return Err(AppError::message(format!(
                "The downloaded MTP head is not a file: {}",
                head.display()
            )));
        }
        if !head
            .extension()
            .map(|ext| ext.eq_ignore_ascii_case("gguf"))
            .unwrap_or(false)
        {
            return Err(AppError::message("The MTP head must be a .gguf file."));
        }
        if !main.is_file() {
            return Err(AppError::message(format!(
                "The downloaded main model is not a file: {}",
                main.display()
            )));
        }
        if !main
            .extension()
            .map(|ext| ext.eq_ignore_ascii_case("gguf"))
            .unwrap_or(false)
        {
            return Err(AppError::message("The main model must be a .gguf file."));
        }

        // The header decides, not the download's file name.
        let facts = crate::gguf::facts(&head.to_string_lossy())?;
        crate::mtp_head::classify(&facts)?;

        let model = main.with_extension("jns");
        let sidecar = crate::conversion_plan::sidecar_path(&model);
        if sidecar.is_file() {
            return Err(AppError::message(format!(
                "{} already exists, so this head is already built. Delete it first to convert it again.",
                sidecar.display()
            )));
        }
        if model.is_file() {
            return self.start_head(
                app,
                settings,
                crate::mtp_head::HeadConvertRequest {
                    head: head.to_string_lossy().to_string(),
                    model: model.to_string_lossy().to_string(),
                    output: sidecar.to_string_lossy().to_string(),
                    overwrite: false,
                },
            );
        }

        let convert = ConvertRequest {
            input: main.to_string_lossy().to_string(),
            output: model.to_string_lossy().to_string(),
            overwrite: false,
            panels: None,
            extract_mtp: Some(true),
            delete_source: false,
            // The user asked for this build by pressing the tray action.
            acknowledge_warnings: true,
        };
        self.start_inner(app, settings, convert, Some(head))
    }

    pub fn cancel(&self, app: &AppHandle) -> AppResult<()> {
        let Ok(guard) = self.active.lock() else {
            return Err(AppError::message("Converter state is locked."));
        };
        let Some(active) = guard.as_ref() else {
            return Ok(());
        };
        let run_id = active.run_id.clone();
        if let Ok(child) = active.child.lock() {
            #[cfg(unix)]
            unsafe {
                libc::kill(child.id() as i32, libc::SIGTERM);
            }
            #[cfg(not(unix))]
            {
                let mut child = child;
                let _ = child.kill();
            }
        }
        let _ = app.emit(
            "convert://log",
            ConverterLog {
                run_id,
                stream: "system".into(),
                line: "Cancellation requested — stopping the converter…".into(),
                timestamp_ms: now_ms(),
            },
        );
        Ok(())
    }

    fn clear(&self, run_id: &str) {
        if let Ok(mut guard) = self.active.lock() {
            if guard
                .as_ref()
                .map(|active| active.run_id == run_id)
                .unwrap_or(false)
            {
                *guard = None;
            }
        }
    }
}

/// Refuse to start unless the plan is clean, or the user accepted its
/// warnings. Hard errors (missing shard, no disk space, a LoRA file) are never
/// bypassed.
fn gate(plan: &PreflightReport, acknowledge_warnings: bool) -> AppResult<()> {
    if !plan.errors.is_empty() {
        return Err(AppError::message(plan.errors.join(" ")));
    }
    if plan.needs_acknowledgement && !acknowledge_warnings {
        return Err(AppError::message(format!(
            "{} Tick \"Convert anyway\" to continue.",
            plan.warnings.join(" ")
        )));
    }
    Ok(())
}

/// Build the pre-flight report for one request. The caller's choices are
/// honoured here, so the command and the report always agree.
pub fn build_preflight(request: &ConvertRequest) -> AppResult<PreflightReport> {
    let input = settings::expand_home(&request.input);
    let output = settings::expand_home(&request.output);

    let first = conversion_plan::canonical_first(&input);
    let facts = match first.as_deref() {
        Some(path) if path.is_file() => crate::gguf::facts(&path.to_string_lossy())?,
        _ => conversion_plan::GgufFacts::default(),
    };
    let input_bytes = first
        .as_deref()
        .and_then(|path| fs::metadata(path).ok())
        .map(|meta| meta.len())
        .unwrap_or(0);
    let free_bytes = output
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .and_then(crate::system::free_disk_bytes)
        .or_else(|| crate::system::free_disk_bytes(Path::new(".")));

    let name_quant = first
        .as_deref()
        .and_then(|path| path.file_name())
        .map(|name| name.to_string_lossy().to_string())
        .and_then(|name| crate::huggingface::detect_quant(&name));

    Ok(conversion_plan::evaluate(conversion_plan::PreflightInput {
        input: first
            .as_deref()
            .map(|path| path.to_string_lossy().to_string())
            .unwrap_or_else(|| input.to_string_lossy().to_string()),
        output: output.to_string_lossy().to_string(),
        facts,
        name_quant,
        input_bytes,
        free_bytes,
        panels: request.panels,
        extract_mtp: request.extract_mtp.unwrap_or(true),
    }))
}

/// The read-only command the Converter view calls before a run.
pub fn preflight(input: &str, output: &str) -> AppResult<PreflightReport> {
    build_preflight(&ConvertRequest {
        input: input.to_string(),
        output: output.to_string(),
        overwrite: false,
        panels: None,
        extract_mtp: None,
        delete_source: false,
        acknowledge_warnings: false,
    })
}

fn self_arc(app: &AppHandle) -> Arc<ConverterManager> {
    use tauri::Manager;
    app.state::<Arc<ConverterManager>>().inner().clone()
}

/// Upstream Janas ships `gguf2jns` (positional arguments); this studio also
/// accepts a `janas-convert` style binary with `--input/--output`.
fn resolve_converter(configured: &str) -> AppResult<(PathBuf, bool)> {
    let mut candidates = vec![configured.trim().to_string()];
    if configured.trim().is_empty() || configured.trim() == "janas-convert" {
        candidates.push("gguf2jns".into());
    }
    if configured.trim() == "janas-convert" {
        candidates.push("janas-converter".into());
    }

    for candidate in candidates {
        if candidate.is_empty() {
            continue;
        }
        if let Some(path) = settings::resolve_binary(&candidate) {
            let name = path
                .file_name()
                .map(|name| name.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            let positional = name.contains("gguf2jns") || name.contains("jns_planes");
            return Ok((path, positional));
        }
    }

    Err(AppError::message(
        "Could not find a converter. Set the full path to janas-convert (or upstream's gguf2jns) in Settings.",
    ))
}

static CAPABILITY_CACHE: OnceLock<Mutex<HashMap<String, ConverterCapabilities>>> = OnceLock::new();

/// Ask the binary what it accepts. `gguf2jns` with no arguments prints its
/// usage on stderr and exits 2; that text is the contract.
fn capabilities_for(path: &Path, positional: bool) -> ConverterCapabilities {
    let key = path.to_string_lossy().to_string();
    if let Ok(guard) = CAPABILITY_CACHE.get_or_init(Default::default).lock() {
        if let Some(cached) = guard.get(&key) {
            return *cached;
        }
    }
    let mut capabilities = ConverterCapabilities {
        positional,
        ..ConverterCapabilities::default()
    };
    // A converter that reads stdin would hang a plain `output()`, so the probe
    // gives up after three seconds and assumes the 2025 flag set.
    if let Some(text) =
        crate::provision::run_short(&path.to_string_lossy(), &[], Duration::from_secs(3))
    {
        capabilities.panels = text.contains("--panels") || text.contains("JANAS_PANELS");
        capabilities.no_mtp = text.contains("--no-mtp");
        if text.contains("--input") && text.contains("--output") {
            capabilities.positional = false;
        }
    }
    if let Ok(mut guard) = CAPABILITY_CACHE.get_or_init(Default::default).lock() {
        guard.insert(key, capabilities);
    }
    capabilities
}

/// The flags to put before the two paths. `--no-mtp` only goes to a build that
/// names it, and `--panels` only when the plan asks for it.
fn converter_flags(
    capabilities: ConverterCapabilities,
    panels: bool,
    keep_mtp: bool,
) -> Vec<String> {
    let mut flags = Vec::new();
    if !capabilities.positional {
        return flags;
    }
    if panels && capabilities.panels {
        flags.push("--panels".into());
    }
    if !keep_mtp && capabilities.no_mtp {
        flags.push("--no-mtp".into());
    }
    flags
}

/// Arguments after the binary: flags, then input and output. A `janas-convert`
/// style binary gets named options instead.
fn command_args(
    capabilities: ConverterCapabilities,
    input: &Path,
    output: &Path,
    panels: bool,
    keep_mtp: bool,
) -> Vec<String> {
    let mut args = converter_flags(capabilities, panels, keep_mtp);
    if capabilities.positional {
        args.push(input.to_string_lossy().to_string());
        args.push(output.to_string_lossy().to_string());
    } else {
        args.push("--input".into());
        args.push(input.to_string_lossy().to_string());
        args.push("--output".into());
        args.push(output.to_string_lossy().to_string());
    }
    args
}

/// The configured converter and its argv for one plain GGUF. A Gemma 4
/// assistant goes through the same binary as a main model.
pub(crate) fn converter_command(
    settings: &AppSettings,
    input: &Path,
    output: &Path,
) -> AppResult<(PathBuf, Vec<String>)> {
    let (binary, positional) = resolve_converter(&settings.converter_path)?;
    let capabilities = capabilities_for(&binary, positional);
    Ok((
        binary,
        command_args(capabilities, input, output, false, true),
    ))
}

struct MonitorContext {
    output: PathBuf,
    input: PathBuf,
    mtp: PathBuf,
    mtp_expected: bool,
    delete_source: bool,
    warnings: Vec<String>,
    store: Option<Arc<SettingsStore>>,
    started_ms: u64,
    /// A downloaded detached head to convert once the main `.jns` is ready.
    follow_up_head: Option<PathBuf>,
    /// This run writes an MTP sidecar, not a model.
    head: bool,
}

fn spawn_monitor(
    app: AppHandle,
    manager: Arc<ConverterManager>,
    child: Arc<Mutex<Child>>,
    run_id: String,
    context: MonitorContext,
    readers: Vec<std::thread::JoinHandle<()>>,
) {
    std::thread::spawn(move || {
        let code = loop {
            {
                let Ok(mut guard) = child.lock() else {
                    break None;
                };
                match guard.try_wait() {
                    Ok(Some(status)) => break status.code(),
                    Ok(None) => {}
                    Err(_) => break None,
                }
            }
            std::thread::sleep(Duration::from_millis(150));
        };

        // Let the pipe readers drain fully before announcing the result.
        for reader in readers {
            let _ = reader.join();
        }

        let output_size = fs::metadata(&context.output)
            .map(|meta| meta.len())
            .unwrap_or(0);
        let mtp_size = fs::metadata(&context.mtp)
            .map(|meta| meta.len())
            .unwrap_or(0);
        let mtp_present = mtp_size > 0;
        let success = code == Some(0) && context.output.is_file() && output_size > 0;
        let mut warnings = context.warnings.clone();
        if success && context.mtp_expected && !mtp_present {
            warnings.push(format!(
                "The converter did not write the expected MTP block ({}) beside the model. Speculative decoding will stay off for this file until you add it.",
                context.mtp.display()
            ));
        }

        let deleted_source = can_delete_source(
            success,
            context.mtp_expected,
            mtp_present,
            context.delete_source,
        );

        let mut message = if success {
            format!("Conversion complete — {}", human_size(output_size))
        } else if code == Some(0) {
            "The converter finished but no .jns file was written.".into()
        } else {
            format!(
                "The converter exited with {}.",
                code.map(|value| value.to_string())
                    .unwrap_or_else(|| "an unknown status".into())
            )
        };
        if mtp_present {
            message.push_str(&format!(
                " MTP block: {} ({}).",
                context.mtp.display(),
                human_size(mtp_size)
            ));
        }

        // Point the engine at the block the converter just wrote. Only when the
        // user has not chosen an MTP file already.
        if success && context.mtp_expected && mtp_present {
            if let Some(store) = context.store.as_ref() {
                let mut next = store.get();
                if next.mtp_mode.eq_ignore_ascii_case("auto") && next.mtp_path.trim().is_empty() {
                    next.mtp_path = context.mtp.to_string_lossy().to_string();
                    next.mtp_mode = "file".into();
                    if let Err(err) = store.save(next) {
                        warnings.push(format!(
                            "The MTP block was written but could not be bound in Settings: {err}"
                        ));
                    }
                }
            }
        }

        if deleted_source {
            // A split model is several files; the whole selection goes, not
            // only the shard that was handed to the converter.
            let mut removed = 0usize;
            let mut failures = Vec::new();
            for shard in conversion_plan::shard_status(&context.input) {
                let path = PathBuf::from(&shard.path);
                if !path.is_file() {
                    continue;
                }
                match fs::remove_file(&path) {
                    Ok(()) => removed += 1,
                    Err(err) => failures.push(format!("{}: {err}", path.display())),
                }
            }
            if removed > 0 {
                message.push_str(&format!(
                    " Deleted {removed} source file{}.",
                    if removed == 1 { "" } else { "s" }
                ));
            }
            if !failures.is_empty() {
                warnings.push(format!(
                    "Some source files could not be deleted: {}",
                    failures.join(", ")
                ));
            }
        }

        let _ = app.emit(
            "convert://finished",
            ConversionFinished {
                run_id: run_id.clone(),
                success,
                code,
                elapsed_ms: now_ms().saturating_sub(context.started_ms),
                output_path: context.output.to_string_lossy().to_string(),
                output_size,
                mtp_path: mtp_present.then(|| context.mtp.to_string_lossy().to_string()),
                mtp_size,
                deleted_source,
                warnings,
                message,
                kind: if context.head {
                    "head".into()
                } else {
                    "model".into()
                },
            },
        );
        manager.clear(&run_id);

        // The download tray's one click converts the model first and the
        // detached head after it, so the sidecar lands beside the new `.jns`.
        if success {
            if let Some(head) = context.follow_up_head {
                let sidecar = crate::conversion_plan::sidecar_path(&context.output);
                if sidecar.is_file() {
                    // The model already wrote its own block. The engine reads
                    // that file, so the head step is complete without it.
                    emit_system_log(
                        &app,
                        &run_id,
                        format!(
                            "The model already wrote {}. The detached head was not converted.",
                            sidecar.display()
                        ),
                    );
                    emit_head_outcome(
                        &app,
                        &run_id,
                        &sidecar,
                        context.started_ms,
                        true,
                        format!(
                            "The model conversion wrote {}. The detached head was not needed.",
                            sidecar.display()
                        ),
                    );
                } else if let Some(store) = context.store.as_ref() {
                    emit_system_log(
                        &app,
                        &run_id,
                        "The model is ready; converting the detached MTP head next.".into(),
                    );
                    let request = crate::mtp_head::HeadConvertRequest {
                        head: head.to_string_lossy().to_string(),
                        model: context.output.to_string_lossy().to_string(),
                        output: String::new(),
                        overwrite: false,
                    };
                    if let Err(err) = manager.start_head(&app, &store.get(), request) {
                        let message = format!(
                            "The model converted, but the MTP head could not start: {err}"
                        );
                        emit_system_log(&app, &run_id, message.clone());
                        emit_head_outcome(
                            &app,
                            &run_id,
                            &sidecar,
                            context.started_ms,
                            false,
                            message,
                        );
                    }
                } else {
                    let message = "The model converted, but the MTP head could not start: the converter settings are not available.".to_string();
                    emit_system_log(&app, &run_id, message.clone());
                    emit_head_outcome(
                        &app,
                        &run_id,
                        &sidecar,
                        context.started_ms,
                        false,
                        message,
                    );
                }
            }
        }
    });
}

/// Finish the one-click job at the head step, even when the head tool never
/// started. The Converter shows this as an MTP head result, not a model.
fn emit_head_outcome(
    app: &AppHandle,
    run_id: &str,
    sidecar: &Path,
    started_ms: u64,
    success: bool,
    message: String,
) {
    let size = if success {
        fs::metadata(sidecar).map(|meta| meta.len()).unwrap_or(0)
    } else {
        0
    };
    let _ = app.emit(
        "convert://finished",
        ConversionFinished {
            run_id: run_id.to_string(),
            success,
            code: None,
            elapsed_ms: now_ms().saturating_sub(started_ms),
            output_path: sidecar.to_string_lossy().to_string(),
            output_size: size,
            mtp_path: success.then(|| sidecar.to_string_lossy().to_string()),
            mtp_size: size,
            deleted_source: false,
            warnings: Vec::new(),
            message,
            kind: "head".into(),
        },
    );
}

fn emit_system_log(app: &AppHandle, run_id: &str, line: String) {
    let _ = app.emit(
        "convert://log",
        ConverterLog {
            run_id: run_id.to_string(),
            stream: "system".into(),
            line,
            timestamp_ms: now_ms(),
        },
    );
}

/// A source file goes only after the output exists and the sidecar the plan
/// expected is on disk. A converter exit code alone is not enough.
fn can_delete_source(
    success: bool,
    mtp_expected: bool,
    mtp_present: bool,
    requested: bool,
) -> bool {
    requested && success && (!mtp_expected || mtp_present)
}

fn spawn_reader(
    app: AppHandle,
    run_id: String,
    stream: impl Read + Send + 'static,
    stream_name: &'static str,
    last_percent: Arc<Mutex<Option<f64>>>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut reader = BufReader::new(stream);
        let mut pending: Vec<u8> = Vec::new();
        let mut buffer = [0u8; 8_192];

        // Converters commonly redraw a percentage with a bare carriage return.
        // Treat \r and \n both as line boundaries so progress is live.
        let handle_line = |bytes: &[u8]| {
            let line = truncate_line(String::from_utf8_lossy(bytes).trim_end(), 4_000);
            if line.is_empty() {
                return;
            }
            let _ = app.emit(
                "convert://log",
                ConverterLog {
                    run_id: run_id.clone(),
                    stream: stream_name.into(),
                    line: line.clone(),
                    timestamp_ms: now_ms(),
                },
            );
            if let Some(percent) = parse_percent(&line) {
                let should_emit = {
                    let mut guard = match last_percent.lock() {
                        Ok(guard) => guard,
                        Err(_) => return,
                    };
                    let changed = guard
                        .map(|previous| (previous - percent).abs() >= 0.25)
                        .unwrap_or(true);
                    if changed {
                        *guard = Some(percent);
                    }
                    changed
                };
                if should_emit {
                    let _ = app.emit(
                        "convert://progress",
                        ConverterProgress {
                            run_id: run_id.clone(),
                            percent: Some(percent),
                        },
                    );
                }
            }
        };

        loop {
            match reader.read(&mut buffer) {
                Ok(0) => break,
                Ok(read) => {
                    for byte in &buffer[..read] {
                        if *byte == b'\n' || *byte == b'\r' {
                            if !pending.is_empty() {
                                handle_line(&pending);
                                pending.clear();
                            }
                        } else {
                            pending.push(*byte);
                        }
                    }
                }
                Err(_) => break,
            }
        }
        if !pending.is_empty() {
            handle_line(&pending);
        }
    })
}

fn parse_percent(line: &str) -> Option<f64> {
    let bytes = line.as_bytes();
    for (index, byte) in bytes.iter().enumerate() {
        if *byte != b'%' {
            continue;
        }
        let mut start = index;
        while start > 0 && (bytes[start - 1].is_ascii_digit() || bytes[start - 1] == b'.') {
            start -= 1;
        }
        if start == index {
            continue;
        }
        if let Ok(value) = line[start..index].trim().parse::<f64>() {
            return Some(value.clamp(0.0, 100.0));
        }
    }
    None
}

fn format_command(binary: &Path, args: &[String]) -> String {
    format!(
        "{} {}",
        binary.display(),
        args.iter()
            .map(|argument| {
                if argument.contains(' ') {
                    format!("\"{argument}\"")
                } else {
                    argument.clone()
                }
            })
            .collect::<Vec<_>>()
            .join(" ")
    )
}

fn human_size(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KB", "MB", "GB"];
    let mut size = bytes as f64;
    let mut unit = 0;
    while size >= 1024.0 && unit < UNITS.len() - 1 {
        size /= 1024.0;
        unit += 1;
    }
    format!("{size:.1} {}", UNITS[unit])
}

#[cfg(test)]
mod tests {
    use super::*;
    use conversion_plan::{GgufFacts, PreflightInput};

    #[test]
    fn parses_progress_from_converter_output() {
        assert_eq!(parse_percent("converting tensors: 42%"), Some(42.0));
        assert_eq!(parse_percent("100.0% done"), Some(100.0));
        assert_eq!(parse_percent("72%"), Some(72.0));
        assert_eq!(parse_percent("loading model"), None);
        assert_eq!(parse_percent("150%"), Some(100.0));
    }

    #[test]
    fn rejects_malformed_percentages_without_panicking() {
        assert_eq!(parse_percent("%"), None);
        assert_eq!(parse_percent("abc%"), None);
        assert_eq!(parse_percent("naive 12%"), Some(12.0));
    }

    #[test]
    fn formats_sizes() {
        assert_eq!(human_size(512), "512.0 B");
        assert_eq!(human_size(2_500_000_000), "2.3 GB");
    }

    fn report(architecture: &str, nextn: Option<u32>) -> PreflightReport {
        conversion_plan::evaluate(PreflightInput {
            input: "/models/m.gguf".into(),
            output: "/models/m.jns".into(),
            facts: GgufFacts {
                architecture: Some(architecture.into()),
                nextn_predict_layers: nextn,
                quant_types: vec!["Q4_K".into()],
                lora: false,
                ..GgufFacts::default()
            },
            name_quant: Some("Q4_K_M".into()),
            input_bytes: 1024,
            free_bytes: Some(1024 * 1024 * 1024),
            panels: None,
            extract_mtp: true,
        })
    }

    #[test]
    fn a_known_architecture_needs_no_acknowledgement() {
        let plan = report("qwen4exp", Some(1));
        assert!(gate(&plan, false).is_ok());
        assert!(plan.mtp.expected);
    }

    #[test]
    fn an_unknown_architecture_waits_for_an_explicit_yes() {
        let plan = report("mysterymoe", None);
        assert!(plan.can_convert);
        let error = gate(&plan, false).unwrap_err().to_string();
        assert!(error.contains("mysterymoe"));
        assert!(error.contains("Convert anyway"));
        assert!(gate(&plan, true).is_ok());
    }

    #[test]
    fn a_missing_shard_is_never_bypassed() {
        let mut plan = report("qwen4exp", Some(1));
        plan.errors.push("shard 2 is missing".into());
        let error = gate(&plan, true).unwrap_err().to_string();
        assert!(error.contains("shard 2"));
    }

    #[test]
    fn positional_command_carries_panels_and_no_mtp_only_when_supported() {
        let caps = ConverterCapabilities {
            positional: true,
            panels: true,
            no_mtp: true,
        };
        let args = command_args(
            caps,
            Path::new("/m/in.gguf"),
            Path::new("/m/out.jns"),
            true,
            false,
        );
        assert_eq!(
            args,
            vec![
                "--panels".to_string(),
                "--no-mtp".to_string(),
                "/m/in.gguf".to_string(),
                "/m/out.jns".to_string()
            ]
        );

        let older = ConverterCapabilities {
            positional: true,
            ..ConverterCapabilities::default()
        };
        let args = command_args(
            older,
            Path::new("/m/in.gguf"),
            Path::new("/m/out.jns"),
            true,
            false,
        );
        assert_eq!(
            args,
            vec!["/m/in.gguf".to_string(), "/m/out.jns".to_string()]
        );
    }

    #[test]
    fn janas_convert_style_uses_named_options() {
        let caps = ConverterCapabilities::default();
        let args = command_args(
            caps,
            Path::new("/m/in.gguf"),
            Path::new("/m/out.jns"),
            true,
            true,
        );
        assert_eq!(
            args,
            vec![
                "--input".to_string(),
                "/m/in.gguf".to_string(),
                "--output".to_string(),
                "/m/out.jns".to_string()
            ]
        );
    }

    #[test]
    fn source_is_deleted_only_after_output_and_sidecar_verify() {
        assert!(can_delete_source(true, true, true, true));
        assert!(!can_delete_source(true, true, false, true));
        assert!(!can_delete_source(false, true, true, true));
        assert!(!can_delete_source(true, false, false, false));
        // A model with no MTP block only needs the .jns.
        assert!(can_delete_source(true, false, false, true));
    }
}
