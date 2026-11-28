//! In-app updates for the unsigned Linux AppImage.
//!
//! The Tauri updater plugin is deliberately not used: it requires a signing key
//! and a hosted update manifest, while MikroTitan ships an unsigned AppImage
//! from GitHub Releases. This module reads the public release list, compares
//! the newest version with `CARGO_PKG_VERSION`, and swaps a verified AppImage
//! in place next to the running one.
//!
//! ```text
//! ~/Apps/
//!   MikroTitan_0.2.0_amd64.AppImage          running executable ($APPIMAGE)
//!   .MikroTitan_0.2.0_amd64.AppImage.update  staged download (same filesystem)
//!   .MikroTitan_0.2.0_amd64.AppImage.bak     exactly one previous AppImage
//! ```
//!
//! An AppImage runtime mounts its payload read-only, so an installed update must
//! replace the AppImage file itself, never anything inside the mount. When the
//! app was not started from an AppImage (`tauri dev` or a source build), the
//! in-place swap is refused and the UI offers the release page instead.

use std::{
    env,
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Manager, State};
use tokio::io::AsyncWriteExt;

use crate::{
    converter::ConverterManager,
    engines::{binary, EngineSupervisor},
    error::{AppError, AppResult},
    gateway::GatewayManager,
};

const RELEASES_API: &str =
    "https://api.github.com/repos/adonaiongaia/MikroTitan/releases?per_page=30";
const RELEASE_PAGE: &str = "https://github.com/adonaiongaia/MikroTitan/releases";
const MAX_DOWNLOAD_BYTES: u64 = 4 * 1024 * 1024 * 1024;
const NOTES_LIMIT: usize = 1_200;

/// Emitted while an update downloads and installs.
pub const UPDATE_PROGRESS_EVENT: &str = "app://update-progress";
/// Emitted once at startup when a newer release exists.
pub const UPDATE_AVAILABLE_EVENT: &str = "app://update-available";

/// Serializes installs so two clicks cannot race over the same staging file.
static INSTALL_GATE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

// ---------------------------------------------------------------------------
// Versions
// ---------------------------------------------------------------------------

/// A plain `major.minor.patch` version. Pre-release and build metadata are
/// ignored: a `-rc1` tag is still its base version, and GitHub marks such
/// releases as pre-releases anyway, which the checker skips.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct AppVersion {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
}

impl AppVersion {
    pub const fn new(major: u64, minor: u64, patch: u64) -> Self {
        Self {
            major,
            minor,
            patch,
        }
    }
}

impl std::fmt::Display for AppVersion {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// Parse a release tag such as `v0.3.1`, `0.3.1`, or `v0.3.1-rc1`.
fn parse_version(raw: &str) -> Option<AppVersion> {
    let token = raw.trim();
    if token.is_empty() {
        return None;
    }
    let token = token
        .strip_prefix('v')
        .or_else(|| token.strip_prefix('V'))
        .unwrap_or(token);
    let token = token.split(['-', '+']).next().unwrap_or(token);
    let mut parts = token.split('.');
    let major = parse_version_part(parts.next()?)?;
    let minor = parse_version_part(parts.next()?)?;
    let patch = parse_version_part(parts.next()?)?;
    if parts.next().is_some() {
        return None;
    }
    Some(AppVersion::new(major, minor, patch))
}

fn parse_version_part(raw: &str) -> Option<u64> {
    if raw.is_empty() || !raw.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    raw.parse().ok()
}

/// A rolling release keeps the same tag (`MikroTitan`) and only changes its
/// assets, so the version has to come from
/// `MikroTitan_<version>_amd64.AppImage`.
fn version_from_asset_name(name: &str) -> Option<AppVersion> {
    let file_name = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let lower = file_name.to_ascii_lowercase();
    let marker = lower.find("mikrotitan")?;
    let rest = &file_name[marker + "mikrotitan".len()..];
    let rest = rest.trim_start_matches(['_', '-', ' ']);
    let rest = rest
        .strip_prefix('v')
        .or_else(|| rest.strip_prefix('V'))
        .unwrap_or(rest);
    let token: String = rest
        .chars()
        .take_while(|ch| ch.is_ascii_digit() || *ch == '.')
        .collect();
    parse_version(&token)
}

fn current_version() -> AppResult<AppVersion> {
    parse_version(env!("CARGO_PKG_VERSION")).ok_or_else(|| {
        AppError::message("The built-in app version is not a semantic version.")
    })
}

// ---------------------------------------------------------------------------
// GitHub releases
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Deserialize)]
struct GhAsset {
    name: String,
    browser_download_url: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct GhRelease {
    tag_name: String,
    #[serde(default)]
    html_url: String,
    #[serde(default)]
    body: String,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    prerelease: bool,
    #[serde(default)]
    published_at: Option<String>,
    #[serde(default)]
    assets: Vec<GhAsset>,
}

#[derive(Debug, Clone)]
struct UpdateCandidate {
    version: AppVersion,
    tag: String,
    asset: Option<GhAsset>,
    release_url: String,
    published_at: Option<String>,
    notes: String,
}

fn is_x86_64_appimage(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".appimage")
        && (lower.contains("amd64") || lower.contains("x86_64"))
}

/// Pick the x86-64 AppImage whose filename version matches the release. Both
/// are hard requirements, so the reported version cannot download a different
/// file and an ARM build is never installed.
fn pick_appimage<'a>(release: &'a GhRelease, version: &AppVersion) -> Option<&'a GhAsset> {
    release.assets.iter().find(|asset| {
        is_x86_64_appimage(&asset.name)
            && version_from_asset_name(&asset.name).as_ref() == Some(version)
            && validate_https_url(&asset.browser_download_url).is_ok()
    })
}

fn release_page_url(release: &GhRelease) -> String {
    let url = release.html_url.trim();
    if url.starts_with("https://github.com/") {
        url.to_string()
    } else {
        RELEASE_PAGE.to_string()
    }
}

fn update_candidate(release: &GhRelease) -> Option<UpdateCandidate> {
    let version = parse_version(&release.tag_name).or_else(|| {
        release
            .assets
            .iter()
            .filter_map(|asset| version_from_asset_name(&asset.name))
            .max()
    })?;
    Some(UpdateCandidate {
        version,
        tag: release.tag_name.trim().to_string(),
        asset: pick_appimage(release, &version).cloned(),
        release_url: release_page_url(release),
        published_at: release.published_at.clone(),
        notes: truncate_text(&release.body, NOTES_LIMIT),
    })
}

fn best_candidate(releases: &[GhRelease]) -> Option<UpdateCandidate> {
    releases
        .iter()
        .filter(|release| !release.draft && !release.prerelease)
        .filter_map(update_candidate)
        .max_by(|left, right| {
            left.version
                .cmp(&right.version)
                .then_with(|| left.asset.is_some().cmp(&right.asset.is_some()))
        })
}

fn http_client() -> AppResult<reqwest::Client> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(20 * 60))
        .redirect(reqwest::redirect::Policy::limited(10))
        .user_agent(format!("MikroTitan/{}", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|err| AppError::message(format!("Could not build the HTTP client: {err}")))
}

async fn fetch_releases() -> AppResult<Vec<GhRelease>> {
    let client = http_client()?;
    let response = client
        .get(RELEASES_API)
        .timeout(Duration::from_secs(20))
        .header(reqwest::header::ACCEPT, "application/vnd.github+json")
        .header("X-GitHub-Api-Version", "2022-11-28")
        .send()
        .await
        .map_err(|err| {
            AppError::message(format!(
                "Could not reach GitHub to check for updates: {err}. Check your network and try again."
            ))
        })?;

    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        let hint = match status.as_u16() {
            403 | 429 => {
                " GitHub is rate-limiting anonymous release checks; wait a few minutes and retry."
            }
            404 => " The MikroTitan release repository is not publicly readable.",
            _ => "",
        };
        return Err(AppError::message(format!(
            "GitHub returned HTTP {status} while checking for updates.{hint} {}",
            truncate_text(&body, 240)
        )));
    }

    response.json::<Vec<GhRelease>>().await.map_err(|err| {
        AppError::message(format!(
            "GitHub returned an unexpected release list: {err}"
        ))
    })
}

fn validate_https_url(raw: &str) -> AppResult<reqwest::Url> {
    let url = reqwest::Url::parse(raw.trim()).map_err(|err| {
        AppError::message(format!("The update download URL is not valid: {err}"))
    })?;
    if url.scheme() != "https" {
        return Err(AppError::message(format!(
            "Refusing a {} update download. MikroTitan only installs AppImages from https:// GitHub release URLs.",
            url.scheme()
        )));
    }
    if url.host_str().map(str::is_empty).unwrap_or(true) {
        return Err(AppError::message(
            "The update download URL has no host.",
        ));
    }
    Ok(url)
}

fn truncate_text(text: &str, limit: usize) -> String {
    let trimmed = text.trim();
    if trimmed.chars().count() <= limit {
        return trimmed.to_string();
    }
    let mut clipped: String = trimmed.chars().take(limit).collect();
    clipped.push('…');
    clipped
}

// ---------------------------------------------------------------------------
// Public state
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct UpdateInfo {
    pub current_version: String,
    pub latest_version: String,
    pub available: bool,
    pub tag: String,
    pub release_url: String,
    pub asset_name: Option<String>,
    pub published_at: Option<String>,
    pub notes: String,
    /// True only when the app runs from an AppImage and the release has a
    /// verified https download.
    pub can_install: bool,
    pub message: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct UpdateProgress {
    pub phase: String,
    pub downloaded: u64,
    pub total: Option<u64>,
    pub percent: Option<f64>,
    pub message: String,
}

/// Startup notices are queued here until the UI is mounted and listening. An
/// emit alone can race the webview's first render, so the frontend drains this
/// after its `app://update-available` listener is attached.
#[derive(Default)]
pub struct UpdaterState {
    notice: std::sync::Mutex<Option<UpdateInfo>>,
}

impl UpdaterState {
    fn queue_notice(&self, info: &UpdateInfo) {
        if !info.available {
            return;
        }
        let mut guard = self
            .notice
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = Some(info.clone());
    }

    fn take_notice(&self) -> Option<UpdateInfo> {
        let mut guard = self
            .notice
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.take()
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct UpdateInstallResult {
    pub installed_path: String,
    pub backup_path: Option<String>,
    pub message: String,
}

fn appimage_path() -> Option<PathBuf> {
    let raw = env::var_os("APPIMAGE")?;
    let path = PathBuf::from(raw);
    let resolved = fs::canonicalize(&path).unwrap_or(path);
    resolved.is_file().then_some(resolved)
}

fn emit_progress(
    app: &AppHandle,
    phase: &str,
    downloaded: u64,
    total: Option<u64>,
    message: String,
) {
    let percent = total
        .filter(|total| *total > 0)
        .map(|total| (downloaded as f64 / total as f64 * 100.0).clamp(0.0, 100.0));
    let _ = app.emit(
        UPDATE_PROGRESS_EVENT,
        UpdateProgress {
            phase: phase.into(),
            downloaded,
            total,
            percent,
            message,
        },
    );
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

#[tauri::command]
pub async fn check_app_update() -> AppResult<UpdateInfo> {
    check_for_update().await
}

/// Best-effort startup check. Offline starts and GitHub rate limits stay
/// silent; the Settings panel can retry on demand. An available update is both
/// queued for the UI to drain and emitted for a listener that already exists.
pub async fn check_on_startup(app: &AppHandle, state: Arc<UpdaterState>) {
    if let Ok(info) = check_for_update().await {
        if info.available {
            state.queue_notice(&info);
            let _ = app.emit(UPDATE_AVAILABLE_EVENT, info);
        }
    }
}

/// Returns the startup notice once. The frontend calls this only after its
/// event listener is attached, so a check that finished before the UI mounted
/// is still delivered.
#[tauri::command]
pub fn take_app_update_notice(state: State<'_, Arc<UpdaterState>>) -> Option<UpdateInfo> {
    state.take_notice()
}

pub async fn check_for_update() -> AppResult<UpdateInfo> {
    let current = current_version()?;
    let releases = fetch_releases().await?;
    let has_appimage = appimage_path().is_some();

    let Some(candidate) = best_candidate(&releases) else {
        return Ok(UpdateInfo {
            current_version: current.to_string(),
            latest_version: current.to_string(),
            available: false,
            tag: String::new(),
            release_url: RELEASE_PAGE.to_string(),
            asset_name: None,
            published_at: None,
            notes: String::new(),
            can_install: false,
            message: "No published MikroTitan releases were found on GitHub.".into(),
        });
    };

    let available = candidate.version > current;
    let has_asset = candidate.asset.is_some();
    let can_install = available && has_asset && has_appimage;
    let message = if !available {
        if candidate.version < current {
            format!(
                "This build ({current}) is newer than the latest published release ({}).",
                candidate.version
            )
        } else {
            format!("MikroTitan {current} is up to date.")
        }
    } else if !has_asset {
        format!(
            "MikroTitan {} is available, but that release has no matching x86-64 AppImage yet. Open the release page to check.",
            candidate.version
        )
    } else if !has_appimage {
        format!(
            "MikroTitan {} is available. In-place updates need an AppImage run; open the release page to download it.",
            candidate.version
        )
    } else {
        format!(
            "MikroTitan {} is available. The AppImage is replaced in place and the previous copy is kept as a hidden .bak file.",
            candidate.version
        )
    };

    Ok(UpdateInfo {
        current_version: current.to_string(),
        latest_version: candidate.version.to_string(),
        available,
        tag: candidate.tag,
        release_url: candidate.release_url,
        asset_name: candidate.asset.as_ref().map(|asset| asset.name.clone()),
        published_at: candidate.published_at,
        notes: candidate.notes,
        can_install,
        message,
    })
}

#[tauri::command]
pub async fn install_app_update(app: AppHandle) -> AppResult<UpdateInstallResult> {
    let _gate = INSTALL_GATE.lock().await;

    let target = appimage_path().ok_or_else(|| {
        AppError::message(
            "In-place updates are only available when MikroTitan runs from an AppImage. Open the release page and replace the file manually.",
        )
    })?;
    let current = current_version()?;
    let releases = fetch_releases().await?;
    let candidate = best_candidate(&releases).ok_or_else(|| {
        AppError::message("No published MikroTitan release was found on GitHub.")
    })?;
    if candidate.version <= current {
        return Err(AppError::message(format!(
            "MikroTitan {current} is already up to date."
        )));
    }
    let asset = candidate.asset.clone().ok_or_else(|| {
        AppError::message(format!(
            "MikroTitan {} has no matching x86-64 AppImage. Open the release page instead.",
            candidate.version
        ))
    })?;
    let url = validate_https_url(&asset.browser_download_url)?;

    let directory = target.parent().ok_or_else(|| {
        AppError::message("The running AppImage has no parent directory.")
    })?;
    let file_name = target
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .ok_or_else(|| AppError::message("The running AppImage has no file name."))?;
    let staged = directory.join(format!(".{file_name}.update"));
    let backup = directory.join(format!(".{file_name}.bak"));
    if staged.exists() {
        fs::remove_file(&staged).map_err(|err| {
            AppError::message(format!(
                "Could not clear the previous staging file {}: {err}",
                staged.display()
            ))
        })?;
    }

    let result = install_inner(
        &app,
        url,
        &staged,
        &target,
        &backup,
        candidate.version,
    )
    .await;

    if let Err(err) = &result {
        let _ = fs::remove_file(&staged);
        emit_progress(
            &app,
            "error",
            0,
            None,
            truncate_text(&err.to_string(), 400),
        );
    }
    result
}

/// Restarts the app after stopping every child process it owns. Engines,
/// the loopback gateway and an active conversion hold ports, VRAM or a child
/// process, so they must not survive into the new process image.
#[tauri::command]
pub async fn restart_app(app: AppHandle) -> AppResult<()> {
    let handle = app.clone();
    let _ = tauri::async_runtime::spawn_blocking(move || shutdown_children(&handle)).await;
    app.restart();
}

pub(crate) fn shutdown_children(app: &AppHandle) {
    // MCP stdio servers live in per-chat and per-agent sessions, so their Drop
    // never runs across the restart. Stop every registered child explicitly.
    crate::mcp::shutdown_all_servers();
    // A conversion is a direct child process; cancel before the process image
    // is replaced, or it would be reparented and keep writing.
    if let Some(converter) = app.try_state::<Arc<ConverterManager>>() {
        let _ = converter.inner().cancel(app);
    }
    // The gateway is an in-process server, but its port must be released so the
    // restarted app can bind it again immediately.
    if let Some(gateway) = app.try_state::<Arc<GatewayManager>>() {
        gateway.inner().stop_blocking();
    }
    // llama-server / janas-server hold the model in RAM/VRAM and a loopback
    // port. shutdown_blocking uses the same cleanup as RunEvent::Exit.
    if let Some(supervisor) = app.try_state::<Arc<EngineSupervisor>>() {
        supervisor.inner().shutdown_blocking(app);
    }
}

async fn install_inner(
    app: &AppHandle,
    url: reqwest::Url,
    staged: &Path,
    target: &Path,
    backup: &Path,
    version: AppVersion,
) -> AppResult<UpdateInstallResult> {
    emit_progress(
        app,
        "preparing",
        0,
        None,
        format!("Preparing MikroTitan {version}…"),
    );

    let downloaded = download_appimage(app, url, staged, version).await?;

    emit_progress(
        app,
        "verifying",
        downloaded,
        Some(downloaded),
        "Verifying the downloaded AppImage…".into(),
    );
    let staged_for_verify = staged.to_path_buf();
    tokio::task::spawn_blocking(move || verify_appimage(&staged_for_verify))
        .await
        .map_err(|err| {
            AppError::message(format!("The update verification task failed: {err}"))
        })??;

    let staged_for_permissions = staged.to_path_buf();
    tokio::task::spawn_blocking(move || binary::set_executable(&staged_for_permissions))
        .await
        .map_err(|err| {
            AppError::message(format!("The update permission task failed: {err}"))
        })??;

    emit_progress(
        app,
        "installing",
        downloaded,
        Some(downloaded),
        "Replacing the running AppImage…".into(),
    );
    let target_for_swap = target.to_path_buf();
    let staged_for_swap = staged.to_path_buf();
    let backup_for_swap = backup.to_path_buf();
    let backup_path = tokio::task::spawn_blocking(move || {
        swap_appimage(&target_for_swap, &staged_for_swap, &backup_for_swap)
    })
    .await
    .map_err(|err| AppError::message(format!("The AppImage install task failed: {err}")))??;

    emit_progress(
        app,
        "complete",
        downloaded,
        Some(downloaded),
        format!("MikroTitan {version} installed. Restart to use it."),
    );

    Ok(UpdateInstallResult {
        installed_path: target.to_string_lossy().to_string(),
        backup_path: backup_path.map(|path| path.to_string_lossy().to_string()),
        message: format!(
            "MikroTitan {version} is installed. Restart the app to run the new version."
        ),
    })
}

async fn download_appimage(
    app: &AppHandle,
    url: reqwest::Url,
    destination: &Path,
    version: AppVersion,
) -> AppResult<u64> {
    let client = http_client()?;
    let response = client.get(url).send().await.map_err(|err| {
        AppError::message(format!(
            "Could not start the update download: {err}. Check your network and try again."
        ))
    })?;

    if !response.status().is_success() {
        let status = response.status();
        let body = response.text().await.unwrap_or_default();
        return Err(AppError::message(format!(
            "The update server returned HTTP {status}: {}",
            truncate_text(&body, 300)
        )));
    }

    let total = response.content_length();
    if let Some(total) = total {
        if total == 0 {
            return Err(AppError::message(
                "The update server returned an empty AppImage.",
            ));
        }
        if total > MAX_DOWNLOAD_BYTES {
            return Err(AppError::message(format!(
                "The update is {total} bytes, which is larger than the {} byte safety limit.",
                MAX_DOWNLOAD_BYTES
            )));
        }
    }

    let mut file = tokio::fs::File::create(destination).await.map_err(|err| {
        AppError::message(format!(
            "Could not create the download file {}: {err}. Check that the AppImage folder is writable.",
            destination.display()
        ))
    })?;
    let mut stream = response.bytes_stream();
    let mut downloaded = 0u64;
    let mut last_emit = Instant::now();
    emit_progress(
        app,
        "downloading",
        0,
        total,
        format!("Downloading MikroTitan {version}…"),
    );

    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|err| {
            AppError::message(format!(
                "The update download was interrupted after {downloaded} bytes: {err}"
            ))
        })?;
        downloaded = downloaded.saturating_add(chunk.len() as u64);
        if downloaded > MAX_DOWNLOAD_BYTES {
            return Err(AppError::message(format!(
                "The update exceeded the {} byte safety limit.",
                MAX_DOWNLOAD_BYTES
            )));
        }
        file.write_all(&chunk).await.map_err(|err| {
            AppError::message(format!(
                "Could not write the update to {}: {err}",
                destination.display()
            ))
        })?;

        if last_emit.elapsed() >= Duration::from_millis(200) {
            emit_progress(
                app,
                "downloading",
                downloaded,
                total,
                format!(
                    "Downloading MikroTitan {version} … {}{}",
                    binary::format_bytes(downloaded),
                    total
                        .map(|total| format!(" / {}", binary::format_bytes(total)))
                        .unwrap_or_default()
                ),
            );
            last_emit = Instant::now();
        }
    }

    file.flush().await.map_err(|err| {
        AppError::message(format!("Could not flush the update download: {err}"))
    })?;
    file.sync_all().await.map_err(|err| {
        AppError::message(format!("Could not sync the update download: {err}"))
    })?;
    drop(file);

    if let Some(total) = total {
        if total != downloaded {
            return Err(AppError::message(format!(
                "The download ended early: received {downloaded} of {total} bytes."
            )));
        }
    }

    emit_progress(
        app,
        "downloading",
        downloaded,
        total.or(Some(downloaded)),
        format!("Downloaded {}.", binary::format_bytes(downloaded)),
    );
    Ok(downloaded)
}

/// Reject anything that is not a non-empty ELF executable before the running
/// AppImage is touched. GitHub error pages and archive assets fail here.
fn verify_appimage(path: &Path) -> AppResult<()> {
    let metadata = fs::metadata(path).map_err(|err| {
        AppError::message(format!("Could not inspect the downloaded AppImage: {err}"))
    })?;
    if !metadata.is_file() {
        return Err(AppError::message(
            "The downloaded update is not a regular file.",
        ));
    }
    if metadata.len() == 0 {
        return Err(AppError::message("The downloaded AppImage is empty."));
    }

    let mut file = File::open(path).map_err(|err| {
        AppError::message(format!("Could not open the downloaded AppImage: {err}"))
    })?;
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic).map_err(|err| {
        AppError::message(format!(
            "The downloaded AppImage is too small to be an executable: {err}"
        ))
    })?;
    if magic != *b"\x7fELF" {
        return Err(AppError::message(
            "The download is not an ELF executable. GitHub may have returned an error page or a different asset; retry the update.",
        ));
    }
    Ok(())
}

/// Move the current AppImage to a single hidden `.bak` and rename the staged
/// file into place. A failed rename restores the backup immediately.
fn swap_appimage(target: &Path, staged: &Path, backup: &Path) -> AppResult<Option<PathBuf>> {
    if !staged.is_file() {
        return Err(AppError::message(
            "The staged AppImage disappeared before it could be installed.",
        ));
    }
    let had_current = target.is_file();
    if backup.exists() {
        fs::remove_file(backup).map_err(|err| {
            AppError::message(format!(
                "Could not remove the old AppImage backup {}: {err}",
                backup.display()
            ))
        })?;
    }
    if had_current {
        fs::rename(target, backup).map_err(|err| {
            AppError::message(format!(
                "Could not move the running AppImage aside: {err}. Close other copies of MikroTitan and check that {} is writable.",
                target
                    .parent()
                    .map(|path| path.display().to_string())
                    .unwrap_or_else(|| "its folder".into())
            ))
        })?;
    }

    if let Err(err) = fs::rename(staged, target) {
        if had_current {
            let _ = fs::rename(backup, target);
        }
        return Err(AppError::message(format!(
            "Could not move the new AppImage into place: {err}. The previous AppImage was restored."
        )));
    }
    Ok(had_current.then(|| backup.to_path_buf()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn asset(name: &str, url: &str) -> GhAsset {
        GhAsset {
            name: name.into(),
            browser_download_url: url.into(),
        }
    }

    #[test]
    fn parses_release_tags() {
        assert_eq!(parse_version("v1.2.3"), Some(AppVersion::new(1, 2, 3)));
        assert_eq!(parse_version("0.2.0"), Some(AppVersion::new(0, 2, 0)));
        assert_eq!(parse_version("V10.0.12"), Some(AppVersion::new(10, 0, 12)));
        assert_eq!(parse_version("v0.4.0-rc1"), Some(AppVersion::new(0, 4, 0)));
        assert_eq!(parse_version("v0.4.0+build.7"), Some(AppVersion::new(0, 4, 0)));
        assert_eq!(parse_version("MikroTitan"), None);
        assert_eq!(parse_version("latest"), None);
        assert_eq!(parse_version("0.2"), None);
        assert_eq!(parse_version("0.2.0.1"), None);
        assert_eq!(parse_version("v0.2.x"), None);
    }

    #[test]
    fn parses_versions_from_appimage_file_names() {
        assert_eq!(
            version_from_asset_name("MikroTitan_0.3.1_amd64.AppImage"),
            Some(AppVersion::new(0, 3, 1))
        );
        assert_eq!(
            version_from_asset_name("MikroTitan_v0.3.1_amd64.AppImage"),
            Some(AppVersion::new(0, 3, 1))
        );
        assert_eq!(
            version_from_asset_name("/dist/MikroTitan_1.0.0_x86_64.AppImage"),
            Some(AppVersion::new(1, 0, 0))
        );
        assert_eq!(version_from_asset_name("MikroTitan_amd64.AppImage"), None);
        assert_eq!(version_from_asset_name("MikroTitan.AppImage"), None);
        assert_eq!(version_from_asset_name("notes.txt"), None);
    }

    #[test]
    fn compares_versions_by_numeric_segments() {
        assert!(AppVersion::new(0, 3, 0) > AppVersion::new(0, 2, 9));
        assert!(AppVersion::new(1, 0, 0) > AppVersion::new(0, 99, 99));
        assert!(AppVersion::new(0, 2, 10) > AppVersion::new(0, 2, 9));
        assert_eq!(AppVersion::new(0, 2, 0), parse_version("v0.2.0").unwrap());
    }

    #[test]
    fn rolling_release_uses_the_newest_appimage_name() {
        let releases = vec![
            GhRelease {
                tag_name: "MikroTitan".into(),
                assets: vec![asset(
                    "MikroTitan_0.2.0_amd64.AppImage",
                    "https://github.com/adonaiongaia/MikroTitan/releases/download/MikroTitan/MikroTitan_0.2.0_amd64.AppImage",
                )],
                ..GhRelease::default()
            },
            GhRelease {
                tag_name: "MikroTitan".into(),
                assets: vec![
                    asset(
                        "MikroTitan_0.3.0_amd64.AppImage",
                        "https://github.com/adonaiongaia/MikroTitan/releases/download/MikroTitan/MikroTitan_0.3.0_amd64.AppImage",
                    ),
                    asset("checksums.txt", "https://github.com/example/checksums.txt"),
                ],
                published_at: Some("2026-11-01T00:00:00Z".into()),
                ..GhRelease::default()
            },
        ];

        let candidate = best_candidate(&releases).expect("rolling release candidate");
        assert_eq!(candidate.version, AppVersion::new(0, 3, 0));
        assert_eq!(
            candidate.asset.as_ref().map(|asset| asset.name.as_str()),
            Some("MikroTitan_0.3.0_amd64.AppImage")
        );
    }

    #[test]
    fn prefers_the_asset_matching_the_rolling_release_version() {
        let release = GhRelease {
            tag_name: "MikroTitan".into(),
            assets: vec![
                asset(
                    "MikroTitan_0.2.0_amd64.AppImage",
                    "https://github.com/adonaiongaia/MikroTitan/releases/download/MikroTitan/MikroTitan_0.2.0_amd64.AppImage",
                ),
                asset(
                    "MikroTitan_0.3.0_amd64.AppImage",
                    "https://github.com/adonaiongaia/MikroTitan/releases/download/MikroTitan/MikroTitan_0.3.0_amd64.AppImage",
                ),
            ],
            ..GhRelease::default()
        };

        let candidate = update_candidate(&release).expect("rolling release candidate");
        assert_eq!(candidate.version, AppVersion::new(0, 3, 0));
        assert_eq!(
            candidate.asset.as_ref().map(|asset| asset.name.as_str()),
            Some("MikroTitan_0.3.0_amd64.AppImage")
        );
    }

    #[test]
    fn x86_64_wins_over_arm_for_the_same_version() {
        let release = GhRelease {
            tag_name: "v0.3.0".into(),
            assets: vec![
                asset(
                    "MikroTitan_0.3.0_arm64.AppImage",
                    "https://github.com/adonaiongaia/MikroTitan/releases/download/v0.3.0/MikroTitan_0.3.0_arm64.AppImage",
                ),
                asset(
                    "MikroTitan_0.3.0_amd64.AppImage",
                    "https://github.com/adonaiongaia/MikroTitan/releases/download/v0.3.0/MikroTitan_0.3.0_amd64.AppImage",
                ),
            ],
            ..GhRelease::default()
        };

        let candidate = update_candidate(&release).expect("release candidate");
        assert_eq!(candidate.version, AppVersion::new(0, 3, 0));
        assert_eq!(
            candidate.asset.as_ref().map(|asset| asset.name.as_str()),
            Some("MikroTitan_0.3.0_amd64.AppImage")
        );
    }

    #[test]
    fn never_pairs_a_reported_version_with_another_appimage_version() {
        let release = GhRelease {
            tag_name: "MikroTitan".into(),
            assets: vec![
                asset(
                    "MikroTitan_0.3.0_arm64.AppImage",
                    "https://github.com/adonaiongaia/MikroTitan/releases/download/MikroTitan/MikroTitan_0.3.0_arm64.AppImage",
                ),
                asset(
                    "MikroTitan_0.2.0_amd64.AppImage",
                    "https://github.com/adonaiongaia/MikroTitan/releases/download/MikroTitan/MikroTitan_0.2.0_amd64.AppImage",
                ),
            ],
            ..GhRelease::default()
        };

        let candidate = update_candidate(&release).expect("rolling release candidate");
        assert_eq!(candidate.version, AppVersion::new(0, 3, 0));
        assert!(
            candidate.asset.is_none(),
            "reporting 0.3.0 must not download the 0.2.0 AppImage or an ARM build"
        );
    }

    #[test]
    fn drafts_and_prereleases_are_ignored_and_http_assets_rejected() {
        let releases = vec![
            GhRelease {
                tag_name: "v0.9.0".into(),
                prerelease: true,
                assets: vec![asset(
                    "MikroTitan_0.9.0_amd64.AppImage",
                    "https://github.com/adonaiongaia/MikroTitan/releases/download/v0.9.0/MikroTitan_0.9.0_amd64.AppImage",
                )],
                ..GhRelease::default()
            },
            GhRelease {
                tag_name: "v0.3.0".into(),
                assets: vec![asset(
                    "MikroTitan_0.3.0_amd64.AppImage",
                    "http://github.com/adonaiongaia/MikroTitan/releases/download/v0.3.0/MikroTitan_0.3.0_amd64.AppImage",
                )],
                ..GhRelease::default()
            },
            GhRelease {
                tag_name: "v0.2.0".into(),
                assets: vec![asset(
                    "MikroTitan_0.2.0_amd64.AppImage",
                    "https://github.com/adonaiongaia/MikroTitan/releases/download/v0.2.0/MikroTitan_0.2.0_amd64.AppImage",
                )],
                ..GhRelease::default()
            },
        ];

        let candidate = best_candidate(&releases).expect("stable release candidate");
        // The newer stable release is still reported, but its http-only asset
        // must not be offered for download.
        assert_eq!(candidate.version, AppVersion::new(0, 3, 0));
        assert!(candidate.asset.is_none());
        assert!(validate_https_url("http://github.com/app.AppImage").is_err());
        assert!(validate_https_url(
            "https://github.com/adonaiongaia/MikroTitan/releases/download/v0.3.0/MikroTitan_0.3.0_amd64.AppImage"
        )
        .is_ok());
    }

    #[test]
    fn accepts_only_non_empty_elf_downloads() {
        let root = env::temp_dir().join(format!(
            "mikrotitan-update-verify-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).expect("create update test directory");

        let elf = root.join("MikroTitan_0.3.0_amd64.AppImage");
        fs::write(&elf, b"\x7fELF\x02\x01\x01\x00").expect("write ELF header");
        assert!(verify_appimage(&elf).is_ok(), "accept ELF");

        let html = root.join("download.html");
        fs::write(&html, b"<!doctype html><title>404</title>").expect("write HTML");
        assert!(verify_appimage(&html).is_err());

        let empty = root.join("empty.AppImage");
        fs::write(&empty, b"").expect("write empty file");
        assert!(verify_appimage(&empty).is_err());

        let _ = fs::remove_dir_all(root);
    }

    fn sample_info(latest: &str, available: bool) -> UpdateInfo {
        UpdateInfo {
            current_version: "0.2.0".into(),
            latest_version: latest.into(),
            available,
            tag: "MikroTitan".into(),
            release_url: "https://github.com/adonaiongaia/MikroTitan/releases".into(),
            asset_name: Some(format!("MikroTitan_{latest}_amd64.AppImage")),
            published_at: None,
            notes: String::new(),
            can_install: true,
            message: String::new(),
        }
    }

    #[test]
    fn startup_notice_survives_until_the_ui_takes_it_once() {
        let state = UpdaterState::default();
        state.queue_notice(&sample_info("0.3.0", true));
        assert_eq!(
            state.take_notice().map(|info| info.latest_version),
            Some("0.3.0".to_string())
        );
        assert!(state.take_notice().is_none(), "a notice is delivered once");

        state.queue_notice(&sample_info("0.2.0", false));
        assert!(
            state.take_notice().is_none(),
            "an up-to-date check must not queue a notice"
        );
    }

    #[cfg(unix)]
    #[test]
    fn swaps_the_appimage_and_keeps_one_backup() {
        use std::os::unix::fs::PermissionsExt;

        let root = env::temp_dir().join(format!(
            "mikrotitan-update-swap-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).expect("create swap test directory");
        let target = root.join("MikroTitan_0.2.0_amd64.AppImage");
        let staged = root.join(".MikroTitan_0.2.0_amd64.AppImage.update");
        let backup = root.join(".MikroTitan_0.2.0_amd64.AppImage.bak");
        fs::write(&target, b"old").expect("write old AppImage");
        fs::write(&staged, b"\x7fELF new").expect("write staged AppImage");
        fs::set_permissions(&staged, fs::Permissions::from_mode(0o755))
            .expect("set staged permissions");

        let kept = swap_appimage(&target, &staged, &backup)
            .expect("swap AppImage")
            .expect("previous AppImage backup");
        assert_eq!(fs::read(&target).expect("read installed"), b"\x7fELF new");
        assert_eq!(fs::read(&backup).expect("read backup"), b"old");
        assert_eq!(kept, backup);
        assert!(!staged.exists());
        assert_eq!(
            fs::metadata(&target)
                .expect("installed metadata")
                .permissions()
                .mode()
                & 0o777,
            0o755
        );

        let _ = fs::remove_dir_all(root);
    }
}
