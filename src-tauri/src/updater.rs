//! In-app updates for the unsigned Linux AppImage.
//!
//! The Tauri updater plugin is deliberately not used: it requires a signing key
//! and a hosted update manifest, while MikroTitan ships an unsigned AppImage
//! from GitHub Releases. This module reads the public release list, compares
//! the newest version with `CARGO_PKG_VERSION`, and installs a verified
//! AppImage next to the running one without moving the live path.
//!
//! ```text
//! ~/Apps/
//!   MikroTitan_0.2.1_amd64.AppImage          running executable ($APPIMAGE)
//!   .MikroTitan_0.2.1_amd64.AppImage.update  staged download (same filesystem)
//!   .MikroTitan_0.2.1_amd64.AppImage.bak     the previous AppImage for this filename
//!   MikroTitan_0.2.2_amd64.AppImage          installed release, launched on restart
//! ```
//!
//! The versioned destination is deliberate: desktop environments label an
//! AppImage by filename, so replacing only the contents would leave a 0.2.2
//! build looking like 0.2.0 forever.
//!
//! An AppImage runtime mounts its payload read-only, so an installed update must
//! replace the AppImage file itself, never anything inside the mount. When the
//! app was not started from an AppImage (`tauri dev` or a source build), the
//! in-place install is refused and the UI offers the release page instead.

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
    desktop_launcher,
    engines::{binary, EngineSupervisor},
    error::{AppError, AppResult},
    gateway::GatewayManager,
    util::sha256_file,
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

/// Serializes installs and reverts so two clicks cannot race over the same
/// staging or parked file.
pub(crate) static INSTALL_GATE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

pub mod backups;
mod relaunch;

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
pub(crate) fn parse_version(raw: &str) -> Option<AppVersion> {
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
pub(crate) fn version_from_asset_name(name: &str) -> Option<AppVersion> {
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

pub(crate) fn current_version() -> AppResult<AppVersion> {
    parse_version(env!("CARGO_PKG_VERSION"))
        .ok_or_else(|| AppError::message("The built-in app version is not a semantic version."))
}

// ---------------------------------------------------------------------------
// GitHub releases
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Deserialize)]
struct GhAsset {
    name: String,
    browser_download_url: String,
    /// GitHub's SHA-256 digest for the asset (`sha256:<hex>`), when present.
    #[serde(default)]
    digest: Option<String>,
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

pub(crate) fn is_x86_64_appimage(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".appimage") && (lower.contains("amd64") || lower.contains("x86_64"))
}

/// GitHub release asset digests use the form `sha256:<64 hex digits>`. Return
/// the lowercase hex when valid; any other algorithm, length or character is
/// rejected.
fn parse_sha256_digest(raw: &str) -> Option<String> {
    let (algorithm, hex) = raw.trim().split_once(':')?;
    if !algorithm.eq_ignore_ascii_case("sha256") {
        return None;
    }
    normalize_sha256_hex(hex)
}

fn normalize_sha256_hex(raw: &str) -> Option<String> {
    let hex = raw.trim();
    if hex.len() != 64 || !hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    Some(hex.to_ascii_lowercase())
}

fn asset_sha256(asset: &GhAsset) -> Option<String> {
    asset.digest.as_deref().and_then(parse_sha256_digest)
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
        AppError::message(format!("GitHub returned an unexpected release list: {err}"))
    })
}

fn validate_https_url(raw: &str) -> AppResult<reqwest::Url> {
    let url = reqwest::Url::parse(raw.trim())
        .map_err(|err| AppError::message(format!("The update download URL is not valid: {err}")))?;
    if url.scheme() != "https" {
        return Err(AppError::message(format!(
            "Refusing a {} update download. MikroTitan only installs AppImages from https:// GitHub release URLs.",
            url.scheme()
        )));
    }
    if url.host_str().map(str::is_empty).unwrap_or(true) {
        return Err(AppError::message("The update download URL has no host."));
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
    /// The versioned AppImage path that a completed install wants the next
    /// process to launch. Keeping it separate from the running path is what
    /// lets the desktop label change without breaking **Restart now**.
    restart_path: std::sync::Mutex<Option<PathBuf>>,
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

    fn set_restart_path(&self, path: PathBuf) {
        let mut guard = self
            .restart_path
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = Some(path);
    }

    fn restart_path(&self) -> Option<PathBuf> {
        self.restart_path
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct UpdateInstallResult {
    pub action: &'static str,
    pub installed_path: String,
    pub backup_path: Option<String>,
    pub cleanup_warning: Option<String>,
    pub message: String,
}

/// Filesystem outcome of installing one staged AppImage.
#[derive(Debug, Clone, PartialEq, Eq)]
struct InstallOutcome {
    installed: PathBuf,
    backup: Option<PathBuf>,
    /// The old versioned path. The caller records the new restart target,
    /// retargets desktop entries, and only then removes it.
    previous_target: Option<PathBuf>,
}

/// The result of a completed install plus the old path that the caller
/// retargets and removes after recording the new restart target.
struct InstalledUpdate {
    result: UpdateInstallResult,
    previous_target: Option<PathBuf>,
    downloaded: u64,
}

pub(crate) fn appimage_path() -> Option<PathBuf> {
    let raw = env::var_os("APPIMAGE")?;
    let path = PathBuf::from(raw);
    let resolved = fs::canonicalize(&path).unwrap_or(path);
    resolved.is_file().then_some(resolved)
}

/// Keep the installed path and the running process in sync after an install.
/// The old `$APPIMAGE` may now be a backup; leaving it in the environment would
/// make a check before Restart claim this is no longer an AppImage run.
pub(crate) fn record_installed_appimage(state: &UpdaterState, installed: &Path) {
    state.set_restart_path(installed.to_path_buf());
    env::set_var("APPIMAGE", installed);
}

/// The installed filename is also the label a desktop shows under the icon.
/// An older in-place updater changed only the contents, so a 0.2.2 binary can
/// still be sitting in `MikroTitan_0.2.0_amd64.AppImage`. Rename it to the
/// running version once at startup, and point the custom restart at the new
/// path. Symlinks, unknown names and an already-existing destination are left
/// alone.
fn migrated_appimage_path(raw: &Path, current: AppVersion) -> Option<PathBuf> {
    let file_name = raw.file_name()?.to_string_lossy();
    let file_version = version_from_asset_name(&file_name)?;
    if file_version == current {
        return None;
    }
    let parent = raw.parent()?;
    let destination = parent.join(format!("MikroTitan_{current}_amd64.AppImage"));
    (destination != raw).then_some(destination)
}

/// Rename one concrete running AppImage and record where the next process
/// should start. This half is filesystem-only so tests can exercise the rename,
/// collision and symlink cases without mutating the process environment.
fn migrate_appimage(state: &UpdaterState, raw: &Path, current: AppVersion) -> Option<PathBuf> {
    let metadata = fs::symlink_metadata(raw).ok()?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return None;
    }
    let raw = fs::canonicalize(raw).ok()?;
    let destination = migrated_appimage_path(&raw, current)?;
    if destination.exists() || fs::rename(&raw, &destination).is_err() {
        return None;
    }
    state.set_restart_path(destination.clone());
    Some(destination)
}

pub fn migrate_installed_filename(state: &UpdaterState) {
    let Some(raw) = env::var_os("APPIMAGE") else {
        return;
    };
    let Ok(current) = current_version() else {
        return;
    };
    if let Some(destination) = migrate_appimage(state, &PathBuf::from(raw), current) {
        record_installed_appimage(state, &destination);
    }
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
    let has_digest = candidate
        .asset
        .as_ref()
        .is_some_and(|asset| asset_sha256(asset).is_some());
    let can_install = available && has_asset && has_digest && has_appimage;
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
    } else if !has_digest {
        format!(
            "MikroTitan {} is available, but its release asset has no valid SHA-256 digest, so in-place install is disabled. Open the release page to download it.",
            candidate.version
        )
    } else if !has_appimage {
        format!(
            "MikroTitan {} is available. In-place updates need an AppImage run; open the release page to download it.",
            candidate.version
        )
    } else {
        format!(
            "MikroTitan {} is available. The versioned AppImage will be installed beside the running one and the previous copy kept as a hidden .bak file.",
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
pub async fn install_app_update(
    app: AppHandle,
    state: State<'_, Arc<UpdaterState>>,
) -> AppResult<UpdateInstallResult> {
    let _gate = INSTALL_GATE.lock().await;
    let state = state.inner().clone();

    let target = appimage_path().ok_or_else(|| {
        AppError::message(
            "In-place updates are only available when MikroTitan runs from an AppImage. Open the release page and replace the file manually.",
        )
    })?;
    let current = current_version()?;
    let releases = fetch_releases().await?;
    let candidate = best_candidate(&releases)
        .ok_or_else(|| AppError::message("No published MikroTitan release was found on GitHub."))?;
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
    let expected_sha256 = asset_sha256(&asset).ok_or_else(|| {
        AppError::message(format!(
            "MikroTitan {} has no valid SHA-256 digest on its GitHub release asset, so the update cannot be verified. Open the release page to download it.",
            candidate.version
        ))
    })?;
    let url = validate_https_url(&asset.browser_download_url)?;
    let installed_name = install_file_name(&asset.name).ok_or_else(|| {
        AppError::message("The release asset name is not a safe AppImage filename.")
    })?;

    let directory = target
        .parent()
        .ok_or_else(|| AppError::message("The running AppImage has no parent directory."))?;
    let file_name = target
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .ok_or_else(|| AppError::message("The running AppImage has no file name."))?;
    let installed = directory.join(installed_name);
    if installed != target && installed.exists() {
        return Err(AppError::message(format!(
            "{} already exists. Move it out of the way before installing this update.",
            installed.display()
        )));
    }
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

    let installed = match install_inner(
        &app,
        url,
        &staged,
        &target,
        &installed,
        &backup,
        candidate.version,
        &expected_sha256,
    )
    .await
    {
        Ok(installed) => installed,
        Err(err) => {
            let _ = fs::remove_file(&staged);
            emit_progress(&app, "error", 0, None, truncate_text(&err.to_string(), 400));
            return Err(err);
        }
    };

    let InstalledUpdate {
        result,
        previous_target,
        downloaded,
    } = installed;
    let installed_path = PathBuf::from(&result.installed_path);
    let result = finalize_install(&state, &installed_path, previous_target, result);
    emit_progress(
        &app,
        "complete",
        downloaded,
        Some(downloaded),
        format!(
            "MikroTitan {} installed. Restart to use it.",
            candidate.version
        ),
    );
    Ok(result)
}

/// Own the record-before-cleanup order. The restart target must be valid before
/// the old path is touched. Existing desktop entries are retargeted first; if
/// that fails, the old AppImage is kept so those shortcuts still launch a valid
/// binary, and the result explains why.
fn finalize_install(
    state: &UpdaterState,
    installed: &Path,
    previous_target: Option<PathBuf>,
    result: UpdateInstallResult,
) -> UpdateInstallResult {
    let dirs = desktop_launcher::shortcut_dirs();
    finalize_install_with_dirs(state, installed, previous_target, result, &dirs)
}

/// Retarget existing entries and then synchronize the managed entry. Keeping
/// this order in one place prevents install and revert finalization from
/// drifting apart. A failure leaves both the previous path and its launchers
/// usable.
pub(crate) fn retarget_and_sync(
    previous: &Path,
    installed: &Path,
    dirs: &[PathBuf],
) -> AppResult<()> {
    desktop_launcher::retarget_in_dirs(previous, installed, dirs)?;
    desktop_launcher::sync_managed_launcher_in_dirs(installed, dirs)?;
    Ok(())
}

fn finalize_install_with_dirs(
    state: &UpdaterState,
    installed: &Path,
    previous_target: Option<PathBuf>,
    mut result: UpdateInstallResult,
    shortcut_dirs: &[PathBuf],
) -> UpdateInstallResult {
    record_installed_appimage(state, installed);
    if let Some(previous) = previous_target {
        match retarget_and_sync(&previous, installed, shortcut_dirs) {
            Ok(()) => {
                if let Err(err) = fs::remove_file(&previous) {
                    result.cleanup_warning = Some(format!(
                        "MikroTitan is installed at {}, but the old AppImage {} could not be removed: {err}. It is safe to delete it manually.",
                        result.installed_path, previous.display()
                    ));
                }
            }
            Err(err) => {
                result.cleanup_warning = Some(format!(
                    "MikroTitan is installed at {}, but the old AppImage path {} was kept because a desktop shortcut could not be updated: {err}. Existing shortcuts will continue to launch the previous version until repaired.",
                    result.installed_path, previous.display()
                ));
            }
        }
    }
    // Keep the recovery folder bounded without waiting for the manual Clean up
    // action. Only valid .bak files above the cap are removed; parked builds and
    // invalid files stay for the explicit cleanup.
    let _ = backups::prune_backups_for(installed);
    result
}

/// Use the release asset basename, never a caller-controlled path. GitHub asset
/// names are not a trust boundary, so reject anything that is not a plain
/// x86-64 `.AppImage` filename.
fn install_file_name(asset_name: &str) -> Option<String> {
    let file_name = asset_name.rsplit(['/', '\\']).next()?.trim();
    if file_name.is_empty() || file_name.starts_with('.') || !is_x86_64_appimage(file_name) {
        return None;
    }
    Some(file_name.to_string())
}

/// Restarts the app after stopping every child process it owns. Engines,
/// the loopback gateway and an active conversion hold ports, VRAM or a child
/// process, so they must not survive into the new process image. An AppImage
/// relaunch uses a cleaned child environment, a safe working directory and
/// close-on-exec descriptors so the new AppRun starts outside the old mount.
#[tauri::command]
pub async fn restart_app(app: AppHandle, state: State<'_, Arc<UpdaterState>>) -> AppResult<()> {
    let restart_path = state.restart_path();
    if let Some(path) = restart_path.as_ref() {
        if !path.is_file() {
            return Err(AppError::message(format!(
                "The updated AppImage is missing at {}. Open the release page and install it again.",
                path.display()
            )));
        }
    }
    let handle = app.clone();
    let _ = tauri::async_runtime::spawn_blocking(move || shutdown_children(&handle)).await;
    // Prefer the installed target recorded by an update. A restart without a
    // pending path still relaunches the running AppImage through the same
    // clean helper; only a source run uses Tauri's generic restart.
    let target = restart_path.or_else(appimage_path);
    if let Some(path) = target {
        relaunch::spawn(&path).map_err(|err| {
            AppError::message(format!(
                "Could not launch the new AppImage {}: {err}. Open it manually.",
                path.display()
            ))
        })?;
        app.exit(0);
        return Ok(());
    }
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
    installed: &Path,
    backup: &Path,
    version: AppVersion,
    expected_sha256: &str,
) -> AppResult<InstalledUpdate> {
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
    let expected_for_verify = expected_sha256.to_string();
    tokio::task::spawn_blocking(move || {
        verify_downloaded_appimage(&staged_for_verify, &expected_for_verify)
    })
        .await
        .map_err(|err| {
            AppError::message(format!("The update verification task failed: {err}"))
        })??;

    let staged_for_permissions = staged.to_path_buf();
    tokio::task::spawn_blocking(move || binary::set_executable(&staged_for_permissions))
        .await
        .map_err(|err| AppError::message(format!("The update permission task failed: {err}")))??;

    emit_progress(
        app,
        "installing",
        downloaded,
        Some(downloaded),
        "Replacing the running AppImage…".into(),
    );
    let target_for_install = target.to_path_buf();
    let installed_for_install = installed.to_path_buf();
    let staged_for_install = staged.to_path_buf();
    let backup_for_install = backup.to_path_buf();
    let outcome = tokio::task::spawn_blocking(move || {
        install_appimage(
            &target_for_install,
            &installed_for_install,
            &staged_for_install,
            &backup_for_install,
        )
    })
    .await
    .map_err(|err| AppError::message(format!("The AppImage install task failed: {err}")))??;

    let InstallOutcome {
        installed: installed_path,
        backup,
        previous_target,
    } = outcome;
    let result = UpdateInstallResult {
        action: "installed",
        installed_path: installed_path.to_string_lossy().to_string(),
        backup_path: backup.map(|path| path.to_string_lossy().to_string()),
        cleanup_warning: None,
        message: format!(
            "MikroTitan {version} is installed at {}. Restart the app to run it.",
            installed_path
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_else(|| "the updated AppImage".into())
        ),
    };
    Ok(InstalledUpdate {
        result,
        previous_target,
        downloaded,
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

    file.flush()
        .await
        .map_err(|err| AppError::message(format!("Could not flush the update download: {err}")))?;
    file.sync_all()
        .await
        .map_err(|err| AppError::message(format!("Could not sync the update download: {err}")))?;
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
pub(crate) fn verify_appimage(path: &Path) -> AppResult<()> {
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

/// Verify a freshly downloaded update: the ELF check first, then the SHA-256
/// digest GitHub reports for the release asset. A renamed, substituted or
/// tampered file fails here before the running AppImage is touched.
pub(crate) fn verify_downloaded_appimage(path: &Path, expected_sha256: &str) -> AppResult<()> {
    let expected = normalize_sha256_hex(expected_sha256).ok_or_else(|| {
        AppError::message(
            "The release asset SHA-256 digest is not valid, so the update was not installed.",
        )
    })?;
    verify_appimage(path)?;
    let actual = sha256_file(path).map_err(|err| {
        AppError::message(format!(
            "Could not hash {} to verify its SHA-256 digest: {err}",
            path.display()
        ))
    })?;
    if actual != expected {
        return Err(AppError::message(format!(
            "The downloaded AppImage failed SHA-256 verification (expected {expected}, got {actual}). The update was not installed; retry the download."
        )));
    }
    Ok(())
}

/// Copy an AppImage without ever removing the source. A hard link is cheap and
/// preserves the exact inode; filesystems that do not support hard links fall
/// back to a copy and make sure the backup stays executable.
pub(crate) fn copy_or_link(source: &Path, destination: &Path) -> AppResult<()> {
    if fs::hard_link(source, destination).is_ok() {
        return Ok(());
    }
    if let Err(err) = fs::copy(source, destination) {
        let _ = fs::remove_file(destination);
        return Err(AppError::message(format!(
            "Could not copy the running AppImage to {}: {err}",
            destination.display()
        )));
    }
    if let Err(err) = binary::set_executable(destination) {
        let _ = fs::remove_file(destination);
        return Err(err);
    }
    Ok(())
}

/// Test-only checkpoints let the transaction tests prove that the running path
/// still exists at each point where a process could stop. Production always
/// passes a no-op checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InstallStage {
    AfterBackup,
    BeforeInstall,
    AfterInstall,
}

/// Back up the running file without moving it, then install the staged file.
/// The old path is left in place for the caller to retarget shortcuts and then
/// remove, so a failed rename or a process death can never leave `$APPIMAGE`
/// missing.
fn install_appimage(
    target: &Path,
    installed: &Path,
    staged: &Path,
    backup: &Path,
) -> AppResult<InstallOutcome> {
    install_appimage_with(target, installed, staged, backup, |_| Ok(()))
}

fn install_appimage_with<F>(
    target: &Path,
    installed: &Path,
    staged: &Path,
    backup: &Path,
    mut checkpoint: F,
) -> AppResult<InstallOutcome>
where
    F: FnMut(InstallStage) -> AppResult<()>,
{
    if !staged.is_file() {
        return Err(AppError::message(
            "The staged AppImage disappeared before it could be installed.",
        ));
    }
    if installed != target && installed.exists() {
        return Err(AppError::message(format!(
            "{} already exists. Move it out of the way before installing this update.",
            installed.display()
        )));
    }

    let had_current = target.is_file();
    if had_current {
        if backup.exists() {
            fs::remove_file(backup).map_err(|err| {
                AppError::message(format!(
                    "Could not remove the old AppImage backup {}: {err}",
                    backup.display()
                ))
            })?;
        }
        copy_or_link(target, backup)?;
    }

    if let Err(err) = checkpoint(InstallStage::AfterBackup) {
        if had_current {
            let _ = fs::remove_file(backup);
        }
        return Err(err);
    }

    if installed != target && installed.exists() {
        if had_current {
            let _ = fs::remove_file(backup);
        }
        return Err(AppError::message(format!(
            "{} appeared while installing. The previous AppImage was not moved.",
            installed.display()
        )));
    }

    if let Err(err) = checkpoint(InstallStage::BeforeInstall) {
        if had_current {
            let _ = fs::remove_file(backup);
        }
        return Err(err);
    }

    if let Err(err) = fs::rename(staged, installed) {
        if had_current {
            let _ = fs::remove_file(backup);
        }
        return Err(AppError::message(format!(
            "Could not move the new AppImage into place: {err}. The previous AppImage was not moved."
        )));
    }

    if let Err(err) = checkpoint(InstallStage::AfterInstall) {
        return Err(err);
    }

    Ok(InstallOutcome {
        installed: installed.to_path_buf(),
        backup: had_current.then(|| backup.to_path_buf()),
        previous_target: (had_current && installed != target).then(|| target.to_path_buf()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn asset(name: &str, url: &str) -> GhAsset {
        GhAsset {
            name: name.into(),
            browser_download_url: url.into(),
            digest: None,
        }
    }

    fn asset_with_digest(name: &str, url: &str, digest: &str) -> GhAsset {
        GhAsset {
            digest: Some(digest.into()),
            ..asset(name, url)
        }
    }

    #[test]
    fn parses_release_tags() {
        assert_eq!(parse_version("v1.2.3"), Some(AppVersion::new(1, 2, 3)));
        assert_eq!(parse_version("0.2.0"), Some(AppVersion::new(0, 2, 0)));
        assert_eq!(parse_version("V10.0.12"), Some(AppVersion::new(10, 0, 12)));
        assert_eq!(parse_version("v0.4.0-rc1"), Some(AppVersion::new(0, 4, 0)));
        assert_eq!(
            parse_version("v0.4.0+build.7"),
            Some(AppVersion::new(0, 4, 0))
        );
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
        let root =
            env::temp_dir().join(format!("mikrotitan-update-verify-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&root).expect("create update test directory");

        let elf = root.join("MikroTitan_0.3.0_amd64.AppImage");
        fs::write(&elf, b"\x7fELF\x02\x01\x01\x00").expect("write ELF header");
        let elf_digest = sha256_file(&elf).expect("hash ELF");
        assert!(verify_downloaded_appimage(&elf, &elf_digest).is_ok(), "accept ELF");

        let html = root.join("download.html");
        fs::write(&html, b"<!doctype html><title>404</title>").expect("write HTML");
        let html_digest = sha256_file(&html).expect("hash HTML");
        assert!(verify_downloaded_appimage(&html, &html_digest).is_err());

        let empty = root.join("empty.AppImage");
        fs::write(&empty, b"").expect("write empty file");
        let empty_digest = sha256_file(&empty).expect("hash empty file");
        assert!(verify_downloaded_appimage(&empty, &empty_digest).is_err());

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn parses_github_sha256_digests() {
        let valid = format!("sha256:{}", "0123456789abcdef".repeat(4));
        assert_eq!(
            parse_sha256_digest(&valid),
            Some("0123456789abcdef".repeat(4))
        );
        assert_eq!(
            parse_sha256_digest(&format!("SHA256:{}", "AB".repeat(32))),
            Some("ab".repeat(32))
        );
        assert_eq!(parse_sha256_digest("sha512:abcd"), None);
        assert_eq!(
            parse_sha256_digest(&format!("sha256:{}", "a".repeat(63))),
            None
        );
        assert_eq!(
            parse_sha256_digest(&format!("sha256:{}", "g".repeat(64))),
            None
        );
        assert_eq!(parse_sha256_digest(""), None);
        assert_eq!(parse_sha256_digest("abc"), None);
    }

    #[test]
    fn verifies_downloads_against_the_release_digest() {
        let root = env::temp_dir().join(format!(
            "mikrotitan-update-digest-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).expect("create digest test directory");
        let elf = root.join("MikroTitan_0.3.0_amd64.AppImage");
        fs::write(&elf, b"\x7fELF\x02\x01\x01\x00").expect("write ELF");
        let digest = sha256_file(&elf).expect("hash ELF");

        assert!(verify_downloaded_appimage(&elf, &digest).is_ok());
        assert!(
            verify_downloaded_appimage(&elf, &digest.to_ascii_uppercase()).is_ok(),
            "hex case must not matter"
        );
        let wrong = if digest.starts_with('0') {
            format!("1{}", &digest[1..])
        } else {
            format!("0{}", &digest[1..])
        };
        let error =
            verify_downloaded_appimage(&elf, &wrong).expect_err("a digest mismatch must fail");
        assert!(error.to_string().contains("SHA-256"), "{error}");
        assert!(
            verify_downloaded_appimage(&elf, "not-a-digest").is_err(),
            "a malformed digest must fail"
        );
        assert!(
            verify_downloaded_appimage(&elf, &format!("sha256:{digest}")).is_err(),
            "the raw digest must not include the algorithm prefix"
        );

        fs::write(&elf, b"\x7fELF\x02\x01\x01\x00tampered").expect("tamper with file");
        assert!(
            verify_downloaded_appimage(&elf, &digest).is_err(),
            "a changed download must fail"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn release_assets_need_a_valid_sha256_digest_to_install() {
        let url = "https://github.com/adonaiongaia/MikroTitan/releases/download/v0.3.0/MikroTitan_0.3.0_amd64.AppImage";
        let missing = asset("MikroTitan_0.3.0_amd64.AppImage", url);
        assert_eq!(asset_sha256(&missing), None);
        let bad = asset_with_digest("MikroTitan_0.3.0_amd64.AppImage", url, "sha512:abcd");
        assert_eq!(asset_sha256(&bad), None);
        let good = asset_with_digest(
            "MikroTitan_0.3.0_amd64.AppImage",
            url,
            &format!("sha256:{}", "a".repeat(64)),
        );
        assert_eq!(asset_sha256(&good), Some("a".repeat(64)));

        let release: GhRelease = serde_json::from_str(&format!(
            r#"{{
                "tag_name": "v0.3.0",
                "assets": [{{
                    "name": "MikroTitan_0.3.0_amd64.AppImage",
                    "browser_download_url": "{url}",
                    "digest": "sha256:{}"
                }}]
            }}"#,
            "b".repeat(64)
        ))
        .expect("release JSON");
        let candidate = update_candidate(&release).expect("candidate");
        assert_eq!(
            asset_sha256(candidate.asset.as_ref().expect("asset")),
            Some("b".repeat(64))
        );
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
    fn installs_in_place_and_keeps_a_backup() {
        use std::os::unix::fs::PermissionsExt;

        let root = env::temp_dir().join(format!(
            "mikrotitan-update-in-place-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).expect("create install test directory");
        let target = root.join("MikroTitan_0.2.0_amd64.AppImage");
        let staged = root.join(".MikroTitan_0.2.0_amd64.AppImage.update");
        let backup = root.join(".MikroTitan_0.2.0_amd64.AppImage.bak");
        fs::write(&target, b"old").expect("write old AppImage");
        fs::write(&staged, b"\x7fELF new").expect("write staged AppImage");
        fs::set_permissions(&staged, fs::Permissions::from_mode(0o755))
            .expect("set staged permissions");

        let outcome =
            install_appimage(&target, &target, &staged, &backup).expect("install AppImage");
        assert_eq!(outcome.installed, target);
        assert_eq!(outcome.backup.as_deref(), Some(backup.as_path()));
        assert!(outcome.previous_target.is_none());
        assert_eq!(fs::read(&target).expect("read installed"), b"\x7fELF new");
        assert_eq!(fs::read(&backup).expect("read backup"), b"old");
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

    #[cfg(unix)]
    #[test]
    fn installs_under_the_new_versioned_filename() {
        let root = env::temp_dir().join(format!(
            "mikrotitan-update-versioned-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).expect("create versioned test directory");
        let target = root.join("MikroTitan_0.2.1_amd64.AppImage");
        let installed = root.join("MikroTitan_0.2.2_amd64.AppImage");
        let staged = root.join(".MikroTitan_0.2.1_amd64.AppImage.update");
        let backup = root.join(".MikroTitan_0.2.1_amd64.AppImage.bak");
        fs::write(&target, b"old").expect("write old AppImage");
        fs::write(&staged, b"\x7fELF new").expect("write staged AppImage");

        let outcome = install_appimage(&target, &installed, &staged, &backup)
            .expect("install versioned AppImage");
        assert_eq!(outcome.installed, installed);
        assert_eq!(outcome.backup.as_deref(), Some(backup.as_path()));
        assert_eq!(
            outcome.previous_target.as_deref(),
            Some(target.as_path()),
            "the old target is removed only after the restart path is recorded"
        );
        assert!(target.exists());
        assert_eq!(
            fs::read(&installed).expect("read installed"),
            b"\x7fELF new"
        );
        assert_eq!(fs::read(&backup).expect("read backup"), b"old");
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn finalize_records_the_restart_target_before_rewriting_shortcuts() {
        let _guard = ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let root = env::temp_dir().join(format!(
            "mikrotitan-update-finalize-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).expect("create finalize test directory");
        let target = root.join("MikroTitan_0.2.0_amd64.AppImage");
        let installed = root.join("MikroTitan_0.2.1_amd64.AppImage");
        let staged = root.join(".MikroTitan_0.2.0_amd64.AppImage.update");
        let backup = root.join(".MikroTitan_0.2.0_amd64.AppImage.bak");
        let shortcuts = root.join("applications");
        fs::create_dir_all(&shortcuts).expect("create shortcuts directory");
        let entry = shortcuts.join("mikrotitan.desktop");
        fs::write(
            &entry,
            format!(
                "[Desktop Entry]\nExec=\"{}\" %U\n",
                target.to_string_lossy()
            ),
        )
        .expect("write desktop entry");
        fs::write(&target, b"old").expect("write old AppImage");
        fs::write(&staged, b"\x7fELF new").expect("write staged AppImage");

        let outcome = install_appimage(&target, &installed, &staged, &backup)
            .expect("install versioned AppImage");
        let result = UpdateInstallResult {
            action: "installed",
            installed_path: installed.to_string_lossy().to_string(),
            backup_path: None,
            cleanup_warning: None,
            message: "installed".into(),
        };
        let state = UpdaterState::default();
        let result = finalize_install_with_dirs(
            &state,
            &installed,
            outcome.previous_target,
            result,
            &[shortcuts],
        );

        assert_eq!(state.restart_path(), Some(installed.clone()));
        assert!(result.cleanup_warning.is_none());
        assert!(!target.exists(), "old path is removed after retargeting");
        assert!(fs::read_to_string(&entry)
            .expect("read retargeted entry")
            .contains(&installed.to_string_lossy().to_string()));
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn finalize_keeps_the_old_path_when_shortcut_rewrite_fails() {
        let _guard = ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let root = env::temp_dir().join(format!(
            "mikrotitan-update-shortcut-failure-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).expect("create shortcut failure directory");
        let target = root.join("MikroTitan_0.2.0_amd64.AppImage");
        let installed = root.join("MikroTitan_0.2.1_amd64.AppImage");
        let staged = root.join(".MikroTitan_0.2.0_amd64.AppImage.update");
        let backup = root.join(".MikroTitan_0.2.0_amd64.AppImage.bak");
        let shortcuts = root.join("applications");
        fs::create_dir_all(&shortcuts).expect("create shortcuts directory");
        let entry = shortcuts.join("mikrotitan.desktop");
        let entry_text = format!(
            "[Desktop Entry]\nExec=\"{}\" %U\n",
            target.to_string_lossy()
        );
        fs::write(&entry, &entry_text).expect("write desktop entry");
        fs::write(&target, b"old").expect("write old AppImage");
        fs::write(&staged, b"\x7fELF new").expect("write staged AppImage");
        fs::create_dir(shortcuts.join("mikrotitan.desktop.mikrotitan.bak"))
            .expect("block the desktop backup path with a directory");

        let outcome = install_appimage(&target, &installed, &staged, &backup)
            .expect("install versioned AppImage");
        let result = UpdateInstallResult {
            action: "installed",
            installed_path: installed.to_string_lossy().to_string(),
            backup_path: None,
            cleanup_warning: None,
            message: "installed".into(),
        };
        let state = UpdaterState::default();
        let result = finalize_install_with_dirs(
            &state,
            &installed,
            outcome.previous_target,
            result,
            &[shortcuts],
        );

        assert_eq!(state.restart_path(), Some(installed.clone()));
        assert!(result.cleanup_warning.is_some());
        assert_eq!(fs::read(&target).expect("old target survives"), b"old");
        assert_eq!(
            fs::read(&installed).expect("new copy survives"),
            b"\x7fELF new"
        );
        assert_eq!(
            fs::read_to_string(&entry).expect("shortcut remains unchanged"),
            entry_text
        );
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn backs_up_the_target_before_replacing_it() {
        let root = env::temp_dir().join(format!(
            "mikrotitan-update-backup-before-replace-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).expect("create backup checkpoint directory");
        let target = root.join("MikroTitan_0.2.0_amd64.AppImage");
        let staged = root.join(".MikroTitan_0.2.0_amd64.AppImage.update");
        let backup = root.join(".MikroTitan_0.2.0_amd64.AppImage.bak");
        fs::write(&target, b"old").expect("write old AppImage");
        fs::write(&staged, b"\x7fELF new").expect("write staged AppImage");

        let outcome = install_appimage_with(&target, &target, &staged, &backup, |stage| {
            if stage == InstallStage::AfterBackup {
                assert_eq!(fs::read(&target).expect("target at checkpoint"), b"old");
                assert_eq!(fs::read(&backup).expect("backup at checkpoint"), b"old");
            }
            Ok(())
        })
        .expect("install with checkpoint");

        assert_eq!(fs::read(&target).expect("installed target"), b"\x7fELF new");
        assert_eq!(fs::read(&backup).expect("kept backup"), b"old");
        assert!(outcome.previous_target.is_none());
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn an_error_after_the_backup_leaves_the_target_in_place() {
        let root = env::temp_dir().join(format!(
            "mikrotitan-update-backup-failure-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).expect("create backup failure directory");
        let target = root.join("MikroTitan_0.2.0_amd64.AppImage");
        let staged = root.join(".MikroTitan_0.2.0_amd64.AppImage.update");
        let backup = root.join(".MikroTitan_0.2.0_amd64.AppImage.bak");
        fs::write(&target, b"old").expect("write old AppImage");
        fs::write(&staged, b"\x7fELF new").expect("write staged AppImage");

        let result = install_appimage_with(&target, &target, &staged, &backup, |stage| {
            if stage == InstallStage::AfterBackup {
                return Err(AppError::message("injected backup interruption"));
            }
            Ok(())
        });

        assert!(result.is_err());
        assert_eq!(fs::read(&target).expect("target after failure"), b"old");
        assert!(!backup.exists(), "provisional backup is removed");
        assert_eq!(fs::read(&staged).expect("staged remains"), b"\x7fELF new");
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn an_error_before_install_leaves_the_target_in_place() {
        let root = env::temp_dir().join(format!(
            "mikrotitan-update-install-failure-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).expect("create install failure directory");
        let target = root.join("MikroTitan_0.2.0_amd64.AppImage");
        let staged = root.join(".MikroTitan_0.2.0_amd64.AppImage.update");
        let backup = root.join(".MikroTitan_0.2.0_amd64.AppImage.bak");
        fs::write(&target, b"old").expect("write old AppImage");
        fs::write(&staged, b"\x7fELF new").expect("write staged AppImage");

        let result = install_appimage_with(&target, &target, &staged, &backup, |stage| {
            if stage == InstallStage::BeforeInstall {
                return Err(AppError::message("injected install interruption"));
            }
            Ok(())
        });

        assert!(result.is_err());
        assert_eq!(fs::read(&target).expect("target after failure"), b"old");
        assert!(!backup.exists());
        assert_eq!(fs::read(&staged).expect("staged remains"), b"\x7fELF new");
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn an_error_after_install_leaves_both_launchable_copies() {
        let root = env::temp_dir().join(format!(
            "mikrotitan-update-after-install-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).expect("create after-install directory");
        let target = root.join("MikroTitan_0.2.0_amd64.AppImage");
        let installed = root.join("MikroTitan_0.2.1_amd64.AppImage");
        let staged = root.join(".MikroTitan_0.2.0_amd64.AppImage.update");
        let backup = root.join(".MikroTitan_0.2.0_amd64.AppImage.bak");
        fs::write(&target, b"old").expect("write old AppImage");
        fs::write(&staged, b"\x7fELF new").expect("write staged AppImage");

        let result = install_appimage_with(&target, &installed, &staged, &backup, |stage| {
            if stage == InstallStage::AfterInstall {
                return Err(AppError::message(
                    "injected interruption before restart record",
                ));
            }
            Ok(())
        });

        assert!(result.is_err());
        assert_eq!(fs::read(&target).expect("target survives"), b"old");
        assert_eq!(
            fs::read(&installed).expect("new copy survives"),
            b"\x7fELF new"
        );
        assert_eq!(fs::read(&backup).expect("backup survives"), b"old");
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn a_second_install_replaces_the_stale_backup() {
        let root = env::temp_dir().join(format!(
            "mikrotitan-update-stale-backup-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).expect("create stale backup directory");
        let target = root.join("MikroTitan_0.2.0_amd64.AppImage");
        let staged = root.join(".MikroTitan_0.2.0_amd64.AppImage.update");
        let backup = root.join(".MikroTitan_0.2.0_amd64.AppImage.bak");
        fs::write(&target, b"current").expect("write current AppImage");
        fs::write(&backup, b"stale").expect("write stale backup");
        fs::write(&staged, b"\x7fELF new").expect("write staged AppImage");

        install_appimage(&target, &target, &staged, &backup).expect("second install");

        assert_eq!(fs::read(&target).expect("installed target"), b"\x7fELF new");
        assert_eq!(fs::read(&backup).expect("replaced backup"), b"current");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn renames_an_old_versioned_filename_to_the_running_version() {
        assert_eq!(
            migrated_appimage_path(
                Path::new("/apps/MikroTitan_0.2.0_amd64.AppImage"),
                AppVersion::new(0, 2, 2)
            ),
            Some(PathBuf::from("/apps/MikroTitan_0.2.2_amd64.AppImage"))
        );
        assert_eq!(
            migrated_appimage_path(
                Path::new("/apps/MikroTitan_0.2.2_amd64.AppImage"),
                AppVersion::new(0, 2, 2)
            ),
            None
        );
        assert_eq!(
            migrated_appimage_path(
                Path::new("/apps/MikroTitan.AppImage"),
                AppVersion::new(0, 2, 2)
            ),
            None
        );
    }

    #[cfg(unix)]
    #[test]
    fn startup_migration_renames_the_old_file_and_sets_the_restart_path() {
        let root = env::temp_dir().join(format!(
            "mikrotitan-update-migrate-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).expect("create migration test directory");
        let old = root.join("MikroTitan_0.2.0_amd64.AppImage");
        let installed = root.join("MikroTitan_0.2.2_amd64.AppImage");
        fs::write(&old, b"\x7fELF 0.2.2").expect("write old AppImage");
        let state = UpdaterState::default();

        let moved = migrate_appimage(&state, &old, AppVersion::new(0, 2, 2))
            .expect("migrate old AppImage filename");

        assert_eq!(moved, installed);
        assert!(!old.exists());
        assert_eq!(
            fs::read(&installed).expect("read migrated"),
            b"\x7fELF 0.2.2"
        );
        assert_eq!(state.restart_path(), Some(installed));
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn production_migration_wrapper_updates_appimage_and_restart_path() {
        let _guard = ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let root = env::temp_dir().join(format!(
            "mikrotitan-update-wrapper-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).expect("create wrapper test directory");
        let old = root.join("MikroTitan_0.2.0_amd64.AppImage");
        let version = env!("CARGO_PKG_VERSION");
        let installed = root.join(format!("MikroTitan_{version}_amd64.AppImage"));
        fs::write(&old, format!("\x7fELF {version}")).expect("write old AppImage");
        let previous = env::var_os("APPIMAGE");
        env::set_var("APPIMAGE", &old);
        let state = UpdaterState::default();

        migrate_installed_filename(&state);

        assert_eq!(
            env::var_os("APPIMAGE"),
            Some(installed.clone().into_os_string())
        );
        assert_eq!(state.restart_path(), Some(installed.clone()));
        assert_eq!(
            fs::read(&installed).expect("read migrated"),
            format!("\x7fELF {version}").as_bytes()
        );
        assert!(!old.exists());

        match previous {
            Some(value) => env::set_var("APPIMAGE", value),
            None => env::remove_var("APPIMAGE"),
        }
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn records_the_installed_appimage_for_post_install_checks() {
        let _guard = ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let root =
            env::temp_dir().join(format!("mikrotitan-update-record-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&root).expect("create record test directory");
        let installed = root.join("MikroTitan_0.2.3_amd64.AppImage");
        fs::write(&installed, b"\x7fELF 0.2.3").expect("write installed AppImage");
        let previous = env::var_os("APPIMAGE");
        let state = UpdaterState::default();

        record_installed_appimage(&state, &installed);

        assert_eq!(state.restart_path(), Some(installed.clone()));
        assert_eq!(
            appimage_path(),
            Some(fs::canonicalize(&installed).expect("canonical installed path"))
        );

        match previous {
            Some(value) => env::set_var("APPIMAGE", value),
            None => env::remove_var("APPIMAGE"),
        }
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn startup_migration_skips_collisions_and_symlinks() {
        use std::os::unix::fs::symlink;

        let root = env::temp_dir().join(format!(
            "mikrotitan-update-migrate-skip-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).expect("create migration test directory");

        let old = root.join("MikroTitan_0.2.0_amd64.AppImage");
        let installed = root.join("MikroTitan_0.2.2_amd64.AppImage");
        fs::write(&old, b"old").expect("write old AppImage");
        fs::write(&installed, b"existing").expect("write existing AppImage");
        let state = UpdaterState::default();
        assert!(migrate_appimage(&state, &old, AppVersion::new(0, 2, 2)).is_none());
        assert_eq!(fs::read(&old).expect("read old"), b"old");
        assert_eq!(fs::read(&installed).expect("read existing"), b"existing");
        assert_eq!(state.restart_path(), None);

        let real = root.join("real.AppImage");
        let link = root.join("MikroTitan_0.1.9_amd64.AppImage");
        fs::write(&real, b"real").expect("write symlink target");
        symlink(&real, &link).expect("create AppImage symlink");
        assert!(migrate_appimage(&state, &link, AppVersion::new(0, 2, 2)).is_none());
        assert!(fs::symlink_metadata(&link)
            .expect("symlink metadata")
            .file_type()
            .is_symlink());
        assert_eq!(state.restart_path(), None);

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn refuses_a_destination_collision_without_moving_the_running_file() {
        let root = env::temp_dir().join(format!(
            "mikrotitan-update-collision-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).expect("create collision test directory");
        let target = root.join("MikroTitan_0.2.1_amd64.AppImage");
        let installed = root.join("MikroTitan_0.2.2_amd64.AppImage");
        let staged = root.join(".MikroTitan_0.2.1_amd64.AppImage.update");
        let backup = root.join(".MikroTitan_0.2.1_amd64.AppImage.bak");
        fs::write(&target, b"old").expect("write old AppImage");
        fs::write(&installed, b"existing").expect("write existing AppImage");
        fs::write(&staged, b"\x7fELF new").expect("write staged AppImage");

        assert!(install_appimage(&target, &installed, &staged, &backup).is_err());
        assert_eq!(fs::read(&target).expect("read target"), b"old");
        assert_eq!(fs::read(&installed).expect("read existing"), b"existing");
        assert_eq!(fs::read(&staged).expect("read staged"), b"\x7fELF new");
        assert!(!backup.exists());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn rejects_unsafe_release_asset_names() {
        assert_eq!(
            install_file_name("MikroTitan_0.2.2_amd64.AppImage"),
            Some("MikroTitan_0.2.2_amd64.AppImage".into())
        );
        assert_eq!(
            install_file_name("../../MikroTitan_0.2.2_amd64.AppImage"),
            Some("MikroTitan_0.2.2_amd64.AppImage".into())
        );
        assert_eq!(install_file_name(".hidden.AppImage"), None);
        assert_eq!(install_file_name("notes.txt"), None);
    }
}
