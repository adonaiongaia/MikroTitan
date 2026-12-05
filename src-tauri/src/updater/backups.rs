//! Managed AppImage backups, revert and retention cleanup.
//!
//! At most [`MAX_BACKUPS`] validated `.bak` recovery points are retained by
//! both the Clean up action and the automatic prune after an update.
//!
//! A backup is deliberately narrow: a regular, non-symlink file beside the
//! running AppImage whose name matches
//! `.MikroTitan_<major>.<minor>.<patch>_(amd64|x86_64).AppImage.bak`.
//! The frontend only sends that file name; the backend resolves it inside the
//! current AppImage directory and revalidates it before every destructive step.

use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::UNIX_EPOCH,
};

use serde::{Deserialize, Serialize};
use tauri::State;

use crate::{
    desktop_launcher,
    engines::binary,
    error::{AppError, AppResult},
};

use super::{
    appimage_path, copy_or_link, current_version, record_installed_appimage, verify_appimage,
    version_from_asset_name, AppVersion, UpdaterState, UpdateInstallResult, INSTALL_GATE,
};

/// Recovery points kept by both Clean up and the automatic prune after an
/// update. Newer `.bak` files are kept first.
pub(crate) const MAX_BACKUPS: usize = 2;

#[derive(Debug, Clone, Serialize)]
pub struct UpdateBackup {
    pub file_name: String,
    pub kind: &'static str,
    pub version: String,
    pub bytes: u64,
    pub modified_ms: Option<u64>,
    pub can_revert: bool,
    pub can_restore: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct RemovedBackup {
    pub file_name: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct UpdateCleanupResult {
    pub removed: Vec<RemovedBackup>,
    pub kept: Vec<String>,
    pub freed_bytes: u64,
}

/// What cleanup will do if it runs now. The frontend uses this instead of
/// recreating the retention rule from the backup list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateCleanupPreview {
    pub kept: Vec<String>,
    pub other_backup_count: usize,
    pub parked_count: usize,
    pub invalid_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ManagedBackupKind {
    Backup,
    Park,
}

impl ManagedBackupKind {
    fn label(self) -> &'static str {
        match self {
            Self::Backup => "backup",
            Self::Park => "park",
        }
    }
}

struct ManagedBackup {
    path: PathBuf,
    file_name: String,
    kind: ManagedBackupKind,
    version: AppVersion,
    bytes: u64,
    modified_ms: Option<u64>,
    valid: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RevertOutcome {
    installed: PathBuf,
    parked: PathBuf,
}

fn is_safe_file_name(name: &str) -> bool {
    !name.is_empty()
        && !name.contains(['/', '\\'])
        && name != "."
        && name != ".."
        && Path::new(name).file_name().is_some()
}

fn managed_stem_version(stem: &str) -> Option<AppVersion> {
    let version = stem
        .strip_suffix("_amd64")
        .or_else(|| stem.strip_suffix("_x86_64"))?;
    super::parse_version(version)
}

/// Parse the strict managed-backup name. This is intentionally narrower than
/// `version_from_asset_name`: only hidden `.bak` files can enter the list.
fn managed_backup_version(file_name: &str) -> Option<AppVersion> {
    if !is_safe_file_name(file_name) {
        return None;
    }
    let rest = file_name.strip_prefix('.')?;
    let rest = rest.strip_suffix(".AppImage.bak")?;
    let rest = rest.strip_prefix("MikroTitan_")?;
    managed_stem_version(rest)
}

/// Parsed parked current builds: `.<name>.park` and `.<name>.park.N`.
fn managed_park_version(file_name: &str) -> Option<AppVersion> {
    if !is_safe_file_name(file_name) {
        return None;
    }
    let rest = file_name.strip_prefix('.')?;
    let rest = rest.strip_prefix("MikroTitan_")?;
    let (stem, suffix) = rest.split_once(".AppImage.park")?;
    if !suffix.is_empty() {
        let index = suffix.strip_prefix('.')?;
        if index.is_empty() || !index.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
    }
    managed_stem_version(stem)
}

fn installed_version(target: &Path) -> AppResult<AppVersion> {
    let file_name = target
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .ok_or_else(|| AppError::message("The running AppImage has no file name."))?;
    Ok(version_from_asset_name(&file_name).unwrap_or(current_version()?))
}

fn modified_ms(metadata: &fs::Metadata) -> Option<u64> {
    metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|duration| duration.as_millis() as u64)
}

fn scan_backups(target: &Path) -> AppResult<Vec<ManagedBackup>> {
    let parent = target
        .parent()
        .ok_or_else(|| AppError::message("The running AppImage has no parent directory."))?;
    let entries = fs::read_dir(parent).map_err(|err| {
        AppError::message(format!(
            "Could not read the AppImage directory {}: {err}",
            parent.display()
        ))
    })?;
    let mut backups = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(file_name) = path
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
        else {
            continue;
        };
        let (version, kind) = match managed_backup_version(&file_name) {
            Some(version) => (version, ManagedBackupKind::Backup),
            None => match managed_park_version(&file_name) {
                Some(version) => (version, ManagedBackupKind::Park),
                None => continue,
            },
        };
        let Ok(metadata) = fs::symlink_metadata(&path) else {
            continue;
        };
        if metadata.file_type().is_symlink() || !metadata.is_file() {
            continue;
        }
        backups.push(ManagedBackup {
            path: path.clone(),
            file_name,
            kind,
            version,
            bytes: metadata.len(),
            modified_ms: modified_ms(&metadata),
            valid: verify_appimage(&path).is_ok(),
        });
    }
    backups.sort_by(|left, right| {
        right
            .version
            .cmp(&left.version)
            .then_with(|| right.modified_ms.cmp(&left.modified_ms))
    });
    Ok(backups)
}

fn resolve_managed(
    target: &Path,
    file_name: &str,
    parse: fn(&str) -> Option<AppVersion>,
    label: &str,
) -> AppResult<(PathBuf, AppVersion)> {
    let Some(version) = is_safe_file_name(file_name)
        .then(|| parse(file_name))
        .flatten()
    else {
        return Err(AppError::message(format!(
            "That file is not a managed MikroTitan AppImage {label}."
        )));
    };
    let parent = target
        .parent()
        .ok_or_else(|| AppError::message("The running AppImage has no parent directory."))?;
    let path = parent.join(file_name);
    if path.parent() != Some(parent) {
        return Err(AppError::message(format!(
            "The {label} path is outside the AppImage directory."
        )));
    }
    let metadata = fs::symlink_metadata(&path).map_err(|err| {
        AppError::message(format!(
            "Could not inspect the {label} {}: {err}",
            path.display()
        ))
    })?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(AppError::message(format!(
            "The {label} {} is not a regular file.",
            path.display()
        )));
    }
    verify_appimage(&path)?;
    Ok((path, version))
}

fn resolve_backup(target: &Path, file_name: &str) -> AppResult<(PathBuf, AppVersion)> {
    resolve_managed(target, file_name, managed_backup_version, "backup")
}

fn resolve_park(target: &Path, file_name: &str) -> AppResult<(PathBuf, AppVersion)> {
    resolve_managed(target, file_name, managed_park_version, "parked build")
}

fn park_destination(park: &Path) -> AppResult<PathBuf> {
    let parent = park
        .parent()
        .ok_or_else(|| AppError::message("The parked build has no parent directory."))?;
    let name = park
        .file_name()
        .map(|value| value.to_string_lossy().to_string())
        .ok_or_else(|| AppError::message("The parked build has no file name."))?;
    let base = name
        .strip_prefix('.')
        .and_then(|value| value.split_once(".AppImage.park").map(|(base, _)| base))
        .ok_or_else(|| AppError::message("The parked-build name is not managed."))?;
    Ok(parent.join(format!("{base}.AppImage")))
}

fn destination_for_backup(backup: &Path) -> AppResult<PathBuf> {
    let parent = backup
        .parent()
        .ok_or_else(|| AppError::message("The backup has no parent directory."))?;
    let name = backup
        .file_name()
        .map(|value| value.to_string_lossy().to_string())
        .ok_or_else(|| AppError::message("The backup has no file name."))?;
    let rest = name
        .strip_prefix('.')
        .and_then(|value| value.strip_suffix(".AppImage.bak"))
        .ok_or_else(|| AppError::message("The backup name is not managed."))?;
    Ok(parent.join(format!("{rest}.AppImage")))
}

fn park_path(target: &Path) -> AppResult<PathBuf> {
    let parent = target
        .parent()
        .ok_or_else(|| AppError::message("The running AppImage has no parent directory."))?;
    let name = target
        .file_name()
        .map(|value| value.to_string_lossy().to_string())
        .ok_or_else(|| AppError::message("The running AppImage has no file name."))?;
    let base = parent.join(format!(".{name}.park"));
    for index in 0..100 {
        let candidate = if index == 0 {
            base.clone()
        } else {
            parent.join(format!(".{name}.park.{index}"))
        };
        if fs::symlink_metadata(&candidate).is_err() {
            return Ok(candidate);
        }
    }
    Err(AppError::message(format!(
        "No free parking path is available beside {}. Remove an old .park file before reverting.",
        target.display()
    )))
}

fn ensure_absent(path: &Path, label: &str) -> AppResult<()> {
    if fs::symlink_metadata(path).is_ok() {
        return Err(AppError::message(format!(
            "{label} {} already exists. Move it out of the way before reverting.",
            path.display()
        )));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RevertStage {
    AfterPark,
    BeforeRename,
}

fn revert_appimage(target: &Path, backup: &Path, destination: &Path, park: &Path) -> AppResult<RevertOutcome> {
    revert_appimage_with(target, backup, destination, park, |_| Ok(()))
}

fn revert_appimage_with<F>(
    target: &Path,
    backup: &Path,
    destination: &Path,
    park: &Path,
    mut checkpoint: F,
) -> AppResult<RevertOutcome>
where
    F: FnMut(RevertStage) -> AppResult<()>,
{
    let target_meta = fs::symlink_metadata(target).map_err(|err| {
        AppError::message(format!(
            "Could not inspect the running AppImage {}: {err}",
            target.display()
        ))
    })?;
    if target_meta.file_type().is_symlink() || !target_meta.is_file() {
        return Err(AppError::message(
            "The running AppImage is not a regular file.",
        ));
    }
    let backup_meta = fs::symlink_metadata(backup).map_err(|err| {
        AppError::message(format!(
            "Could not inspect the backup {}: {err}",
            backup.display()
        ))
    })?;
    if backup_meta.file_type().is_symlink() || !backup_meta.is_file() {
        return Err(AppError::message(format!(
            "The backup {} is not a regular file.",
            backup.display()
        )));
    }
    ensure_absent(destination, "The revert destination")?;
    ensure_absent(park, "The revert parking path")?;
    verify_appimage(backup)?;
    binary::set_executable(backup)?;

    copy_or_link(target, park)?;
    if let Err(err) = checkpoint(RevertStage::AfterPark) {
        let _ = fs::remove_file(park);
        return Err(err);
    }
    if let Err(err) = checkpoint(RevertStage::BeforeRename) {
        let _ = fs::remove_file(park);
        return Err(err);
    }
    if let Err(err) = fs::rename(backup, destination) {
        let _ = fs::remove_file(park);
        return Err(AppError::message(format!(
            "Could not restore the backup to {}: {err}. The running AppImage and backup were left intact.",
            destination.display()
        )));
    }
    Ok(RevertOutcome {
        installed: destination.to_path_buf(),
        parked: park.to_path_buf(),
    })
}

pub fn list_backups_for(target: &Path) -> AppResult<Vec<UpdateBackup>> {
    let installed = installed_version(target)?;
    Ok(scan_backups(target)?
        .into_iter()
        .filter(|backup| backup.valid)
        .map(|backup| UpdateBackup {
            file_name: backup.file_name,
            kind: backup.kind.label(),
            version: backup.version.to_string(),
            bytes: backup.bytes,
            modified_ms: backup.modified_ms,
            can_revert: backup.kind == ManagedBackupKind::Backup
                && backup.version < installed,
            can_restore: backup.kind == ManagedBackupKind::Park
                && backup.version > installed,
        })
        .collect())
}

/// Names of the recovery points cleanup keeps: up to [`MAX_BACKUPS`] valid
/// backups, preferring ones older than the installed build so they can still
/// be reverted to. Newest first.
fn cleanup_keep(backups: &[ManagedBackup], installed: AppVersion) -> Vec<String> {
    let mut candidates: Vec<&ManagedBackup> = backups
        .iter()
        .filter(|backup| backup.kind == ManagedBackupKind::Backup && backup.valid)
        .collect();
    candidates.sort_by(|left, right| {
        right
            .version
            .cmp(&left.version)
            .then_with(|| right.modified_ms.cmp(&left.modified_ms))
    });

    let mut kept: Vec<String> = candidates
        .iter()
        .filter(|backup| backup.version < installed)
        .take(MAX_BACKUPS)
        .map(|backup| backup.file_name.clone())
        .collect();
    for backup in candidates {
        if kept.len() == MAX_BACKUPS {
            break;
        }
        if !kept.iter().any(|name| name == &backup.file_name) {
            kept.push(backup.file_name.clone());
        }
    }
    kept
}

struct CleanupPlan {
    backups: Vec<ManagedBackup>,
    keep: Vec<String>,
}

fn cleanup_plan(target: &Path) -> AppResult<CleanupPlan> {
    let installed = installed_version(target)?;
    let backups = scan_backups(target)?;
    let keep = cleanup_keep(&backups, installed);
    Ok(CleanupPlan { backups, keep })
}

fn cleanup_preview_from_plan(plan: &CleanupPlan) -> UpdateCleanupPreview {
    let kept = plan.keep.clone();
    let other_backup_count = plan
        .backups
        .iter()
        .filter(|backup| {
            backup.kind == ManagedBackupKind::Backup
                && backup.valid
                && !plan.keep.iter().any(|name| name == &backup.file_name)
        })
        .count();
    let parked_count = plan
        .backups
        .iter()
        .filter(|backup| backup.kind == ManagedBackupKind::Park && backup.valid)
        .count();
    let invalid_count = plan.backups.iter().filter(|backup| !backup.valid).count();
    UpdateCleanupPreview {
        kept,
        other_backup_count,
        parked_count,
        invalid_count,
    }
}

pub fn cleanup_preview_for(target: &Path) -> AppResult<UpdateCleanupPreview> {
    Ok(cleanup_preview_from_plan(&cleanup_plan(target)?))
}

#[cfg(test)]
pub fn cleanup_backups_for(target: &Path) -> AppResult<UpdateCleanupResult> {
    let plan = cleanup_plan(target)?;
    cleanup_from_plan(target, &plan)
}

fn cleanup_if_unchanged(
    target: &Path,
    expected: &UpdateCleanupPreview,
) -> AppResult<UpdateCleanupResult> {
    let plan = cleanup_plan(target)?;
    if cleanup_preview_from_plan(&plan) != *expected {
        return Err(AppError::message(
            "The recovery files changed while the confirmation was open. Close it and review cleanup again.",
        ));
    }
    cleanup_from_plan(target, &plan)
}

/// Remove one scanned managed file after revalidating its name, location and
/// type. Returns its size when it was removed, `None` when the entry no longer
/// matches the managed shape (for example, it changed mid-cleanup).
fn remove_managed_file(target: &Path, backup: &ManagedBackup) -> AppResult<Option<u64>> {
    let parsed = match backup.kind {
        ManagedBackupKind::Backup => managed_backup_version(&backup.file_name),
        ManagedBackupKind::Park => managed_park_version(&backup.file_name),
    };
    if parsed != Some(backup.version) {
        return Ok(None);
    }
    let Some(parent) = target.parent() else {
        return Ok(None);
    };
    if backup.path.parent() != Some(parent) {
        return Ok(None);
    }
    let Ok(metadata) = fs::symlink_metadata(&backup.path) else {
        return Ok(None);
    };
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Ok(None);
    }
    fs::remove_file(&backup.path).map_err(|err| {
        AppError::message(format!(
            "Could not remove the old backup {}: {err}",
            backup.path.display()
        ))
    })?;
    Ok(Some(backup.bytes))
}

fn cleanup_from_plan(
    target: &Path,
    plan: &CleanupPlan,
) -> AppResult<UpdateCleanupResult> {
    let mut removed = Vec::new();
    let mut freed_bytes = 0u64;
    for backup in &plan.backups {
        if plan.keep.iter().any(|name| name == &backup.file_name) {
            continue;
        }
        let Some(bytes) = remove_managed_file(target, backup)? else {
            continue;
        };
        freed_bytes = freed_bytes.saturating_add(bytes);
        removed.push(RemovedBackup {
            file_name: backup.file_name.clone(),
            bytes,
        });
    }
    Ok(UpdateCleanupResult {
        removed,
        kept: plan.keep.clone(),
        freed_bytes,
    })
}

/// Enforce the backup cap after an install. Invalid files and parked builds stay
/// for the explicit Clean up action: a revert may still need a park, and an
/// invalid file is not a recovery point.
pub(crate) fn prune_backups_for(target: &Path) -> AppResult<usize> {
    let installed = installed_version(target)?;
    let backups = scan_backups(target)?;
    let keep = cleanup_keep(&backups, installed);
    let mut removed = 0;
    for backup in backups
        .iter()
        .filter(|backup| backup.kind == ManagedBackupKind::Backup && backup.valid)
    {
        if keep.iter().any(|name| name == &backup.file_name) {
            continue;
        }
        if remove_managed_file(target, backup)?.is_some() {
            removed += 1;
        }
    }
    Ok(removed)
}

#[tauri::command]
pub fn list_update_backups() -> AppResult<Vec<UpdateBackup>> {
    let target = appimage_path().ok_or_else(|| {
        AppError::message("Backups are only available when MikroTitan runs from an AppImage.")
    })?;
    list_backups_for(&target)
}

#[tauri::command]
pub async fn preview_update_cleanup() -> AppResult<UpdateCleanupPreview> {
    let _gate = INSTALL_GATE.lock().await;
    let target = appimage_path().ok_or_else(|| {
        AppError::message("Backup cleanup is only available when MikroTitan runs from an AppImage.")
    })?;
    cleanup_preview_for(&target)
}

fn restore_for_target(
    target: &Path,
    file_name: &str,
    state: &UpdaterState,
    dirs: &[PathBuf],
) -> AppResult<UpdateInstallResult> {
    let installed = installed_version(target)?;
    let (park, park_version) = resolve_park(target, file_name)?;
    if park_version <= installed {
        return Err(AppError::message(format!(
            "The parked build {file_name} is not newer than the installed version {installed}."
        )));
    }
    let destination = park_destination(&park)?;
    let new_park = park_path(target)?;
    let outcome = revert_appimage(target, &park, &destination, &new_park)?;
    record_installed_appimage(state, &outcome.installed);

    let mut cleanup_warning = None;
    match super::retarget_and_sync(target, &outcome.installed, dirs) {
        Ok(()) => {
            if let Err(err) = fs::remove_file(target) {
                cleanup_warning = Some(format!(
                    "Restored {}, but the older AppImage {} could not be removed: {err}. It is safe to delete it manually.",
                    outcome.installed.display(),
                    target.display()
                ));
            }
        }
        Err(err) => {
            cleanup_warning = Some(format!(
                "Restored {}, but an existing desktop shortcut could not be updated: {err}. The older AppImage was kept.",
                outcome.installed.display()
            ));
        }
    }

    Ok(UpdateInstallResult {
        action: "restored",
        installed_path: outcome.installed.to_string_lossy().to_string(),
        backup_path: Some(outcome.parked.to_string_lossy().to_string()),
        cleanup_warning,
        message: format!(
            "MikroTitan restored the parked build {}. Restart the app to use it. The replaced build is parked at {}.",
            outcome
                .installed
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_else(|| "the parked version".into()),
            outcome
                .parked
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_else(|| "the parked AppImage".into())
        ),
    })
}

fn revert_for_target(
    target: &Path,
    file_name: &str,
    state: &UpdaterState,
    dirs: &[PathBuf],
) -> AppResult<UpdateInstallResult> {
    let installed = installed_version(target)?;
    let (backup, backup_version) = resolve_backup(target, file_name)?;
    if backup_version >= installed {
        return Err(AppError::message(format!(
            "The backup {file_name} is not older than the installed version {installed}."
        )));
    }
    let destination = destination_for_backup(&backup)?;
    let park = park_path(target)?;
    let outcome = revert_appimage(target, &backup, &destination, &park)?;
    record_installed_appimage(state, &outcome.installed);

    let mut cleanup_warning = None;
    match super::retarget_and_sync(target, &outcome.installed, dirs) {
        Ok(()) => {
            if let Err(err) = fs::remove_file(target) {
                cleanup_warning = Some(format!(
                    "Reverted to {}, but the newer AppImage {} could not be removed: {err}. It is safe to delete it manually.",
                    outcome.installed.display(),
                    target.display()
                ));
            }
        }
        Err(err) => {
            cleanup_warning = Some(format!(
                "Reverted to {}, but an existing desktop shortcut could not be updated: {err}. The newer AppImage was kept.",
                outcome.installed.display()
            ));
        }
    }

    Ok(UpdateInstallResult {
        action: "reverted",
        installed_path: outcome.installed.to_string_lossy().to_string(),
        backup_path: Some(outcome.parked.to_string_lossy().to_string()),
        cleanup_warning,
        message: format!(
            "MikroTitan reverted to {}. Restart the app to use it. The newer build is parked at {}.",
            outcome
                .installed
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_else(|| "the selected version".into()),
            outcome
                .parked
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_else(|| "the parked AppImage".into())
        ),
    })
}

#[tauri::command(rename_all = "snake_case")]
pub async fn revert_app_update(
    state: State<'_, Arc<UpdaterState>>,
    file_name: String,
) -> AppResult<UpdateInstallResult> {
    let _gate = INSTALL_GATE.lock().await;
    let target = appimage_path().ok_or_else(|| {
        AppError::message("Reverting is only available when MikroTitan runs from an AppImage.")
    })?;
    let dirs = desktop_launcher::shortcut_dirs();
    revert_for_target(&target, &file_name, state.inner(), &dirs)
}

#[tauri::command(rename_all = "snake_case")]
pub async fn restore_update_park(
    state: State<'_, Arc<UpdaterState>>,
    file_name: String,
) -> AppResult<UpdateInstallResult> {
    let _gate = INSTALL_GATE.lock().await;
    let target = appimage_path().ok_or_else(|| {
        AppError::message("Restoring a parked build is only available when MikroTitan runs from an AppImage.")
    })?;
    let dirs = desktop_launcher::shortcut_dirs();
    restore_for_target(&target, &file_name, state.inner(), &dirs)
}

#[tauri::command(rename_all = "snake_case")]
pub async fn cleanup_update_backups(
    expected_preview: UpdateCleanupPreview,
) -> AppResult<UpdateCleanupResult> {
    let _gate = INSTALL_GATE.lock().await;
    let target = appimage_path().ok_or_else(|| {
        AppError::message("Backup cleanup is only available when MikroTitan runs from an AppImage.")
    })?;
    cleanup_if_unchanged(&target, &expected_preview)
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use super::*;

    fn root(label: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "mikrotitan-backups-{label}-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&path).expect("create test directory");
        path
    }

    fn target(root: &Path) -> PathBuf {
        root.join("MikroTitan_0.2.2_amd64.AppImage")
    }

    fn backup(root: &Path, version: &str, payload: &[u8]) -> PathBuf {
        backup_for_arch(root, version, "amd64", payload)
    }

    fn backup_for_arch(root: &Path, version: &str, arch: &str, payload: &[u8]) -> PathBuf {
        let path = root.join(format!(".MikroTitan_{version}_{arch}.AppImage.bak"));
        fs::write(&path, payload).expect("write backup");
        path
    }

    fn park(root: &Path, version: &str, suffix: &str, payload: &[u8]) -> PathBuf {
        let path = root.join(format!(
            ".MikroTitan_{version}_amd64.AppImage.park{suffix}"
        ));
        fs::write(&path, payload).expect("write park");
        path
    }

    #[test]
    fn discovers_only_valid_managed_regular_backups() {
        let root = root("discovery");
        let target = target(&root);
        fs::write(&target, b"target").expect("write target");
        let valid = backup(&root, "0.2.1", b"\x7fELF valid");
        backup(&root, "0.2.0", b"not an elf");
        fs::write(root.join("foreign.AppImage.bak"), b"\x7fELF foreign")
            .expect("write foreign backup");
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            symlink(&valid, root.join(".MikroTitan_0.1.0_amd64.AppImage.bak"))
                .expect("link backup");
        }

        let listed = list_backups_for(&target).expect("list backups");

        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].file_name, ".MikroTitan_0.2.1_amd64.AppImage.bak");
        assert!(listed[0].can_revert);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn discovers_and_reverts_an_x86_64_backup() {
        let root = root("x86_64");
        let target = target(&root);
        let backup = backup_for_arch(&root, "0.2.1", "x86_64", b"\x7fELF old");
        fs::write(&target, b"\x7fELF new").expect("write target");
        let file_name = backup
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
            .expect("backup name");

        let listed = list_backups_for(&target).expect("list backups");
        assert_eq!(listed.len(), 1);
        assert!(listed[0].can_revert);

        let state = UpdaterState::default();
        let result = revert_for_target(&target, &file_name, &state, &[]).expect("revert");
        assert_eq!(result.action, "reverted");
        assert!(root.join("MikroTitan_0.2.1_x86_64.AppImage").is_file());
        assert!(!target.exists());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn cleanup_keeps_the_two_newest_older_backups_and_removes_the_rest() {
        let root = root("cleanup");
        let target = target(&root);
        fs::write(&target, b"target").expect("write target");
        let keep_newest = backup(&root, "0.2.1", b"\x7fELF keep newest");
        let keep_older = backup(&root, "0.2.0", b"\x7fELF keep older");
        let remove = backup(&root, "0.1.9", b"\x7fELF remove");
        let invalid = backup(&root, "0.1.0", b"not an elf");
        let foreign = root.join("foreign.AppImage.bak");
        fs::write(&foreign, b"\x7fELF foreign").expect("write foreign");

        let result = cleanup_backups_for(&target).expect("cleanup backups");

        assert_eq!(
            result.kept,
            vec![
                ".MikroTitan_0.2.1_amd64.AppImage.bak".to_string(),
                ".MikroTitan_0.2.0_amd64.AppImage.bak".to_string(),
            ]
        );
        assert!(keep_newest.exists());
        assert!(keep_older.exists());
        assert!(!remove.exists());
        assert!(!invalid.exists());
        assert!(foreign.exists());
        assert_eq!(result.removed.len(), 2);
        assert_eq!(
            result.freed_bytes,
            result.removed.iter().map(|item| item.bytes).sum::<u64>()
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn rejects_a_missing_or_non_elf_backup() {
        let root = root("reject");
        let target = target(&root);
        fs::write(&target, b"target").expect("write target");
        backup(&root, "0.2.1", b"not an elf");

        let missing = resolve_backup(&target, ".MikroTitan_0.2.0_amd64.AppImage.bak");
        let invalid = resolve_backup(&target, ".MikroTitan_0.2.1_amd64.AppImage.bak");
        let traversal = resolve_backup(&target, "../.MikroTitan_0.2.1_amd64.AppImage.bak");

        assert!(missing.is_err());
        assert!(invalid.is_err());
        assert!(traversal.is_err());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn revert_rejects_a_backup_that_is_not_older() {
        let root = root("revert-newer");
        let target = target(&root);
        let backup = backup(&root, "0.2.2", b"\x7fELF same");
        fs::write(&target, b"\x7fELF new").expect("write target");
        let file_name = backup
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
            .expect("backup name");
        let state = UpdaterState::default();

        let result = revert_for_target(&target, &file_name, &state, &[]);

        assert!(result.is_err());
        assert!(target.exists());
        assert!(backup.exists());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn discovers_parked_builds_without_offering_them_as_reverts() {
        let root = root("parks");
        let target = target(&root);
        fs::write(&target, b"target").expect("write target");
        park(&root, "0.2.2", "", b"\x7fELF parked");
        park(&root, "0.2.2", ".1", b"\x7fELF parked again");

        let listed = list_backups_for(&target).expect("list backups");

        assert_eq!(listed.len(), 2);
        assert!(listed.iter().all(|item| item.kind == "park"));
        assert!(listed.iter().all(|item| !item.can_revert));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn lists_a_newer_parked_build_as_restorable() {
        let root = root("park-restorable");
        let target = root.join("MikroTitan_0.2.1_amd64.AppImage");
        fs::write(&target, b"\x7fELF old").expect("write target");
        park(&root, "0.2.2", "", b"\x7fELF parked");

        let listed = list_backups_for(&target).expect("list backups");

        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].kind, "park");
        assert!(listed[0].can_restore);
        assert!(!listed[0].can_revert);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn restore_swaps_the_parked_build_back_into_place() {
        let root = root("park-restore");
        let target = root.join("MikroTitan_0.2.1_amd64.AppImage");
        let parked = park(&root, "0.2.2", "", b"\x7fELF parked");
        fs::write(&target, b"\x7fELF old").expect("write target");
        let file_name = parked
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
            .expect("park name");
        let state = UpdaterState::default();

        let result = restore_for_target(&target, &file_name, &state, &[])
            .expect("restore parked build");

        let destination = root.join("MikroTitan_0.2.2_amd64.AppImage");
        assert_eq!(result.action, "restored");
        assert!(!target.exists());
        assert_eq!(fs::read(&destination).expect("read restored"), b"\x7fELF parked");
        assert!(root.join(".MikroTitan_0.2.1_amd64.AppImage.park").is_file());
        assert_eq!(state.restart_path(), Some(destination));
        assert!(result.backup_path.is_some());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn restore_rejects_a_parked_build_that_is_not_newer() {
        let root = root("park-not-newer");
        let target = target(&root);
        let parked = park(&root, "0.2.2", "", b"\x7fELF parked");
        fs::write(&target, b"\x7fELF old").expect("write target");
        let file_name = parked
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
            .expect("park name");
        let state = UpdaterState::default();

        let result = restore_for_target(&target, &file_name, &state, &[]);

        assert!(result.is_err());
        assert!(target.exists());
        assert!(parked.exists());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn cleanup_removes_parked_builds_and_keeps_the_older_backup() {
        let root = root("cleanup-parks");
        let target = target(&root);
        fs::write(&target, b"target").expect("write target");
        let keep = backup(&root, "0.2.1", b"\x7fELF keep");
        let parked = park(&root, "0.2.2", "", b"\x7fELF parked");

        let result = cleanup_backups_for(&target).expect("cleanup");

        assert!(keep.exists());
        assert!(!parked.exists());
        assert_eq!(
            result.kept,
            vec![".MikroTitan_0.2.1_amd64.AppImage.bak".to_string()]
        );
        assert_eq!(result.removed.len(), 1);
        assert_eq!(result.removed[0].file_name, ".MikroTitan_0.2.2_amd64.AppImage.park");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn cleanup_preview_names_the_kept_backup_and_counts_removals() {
        let root = root("cleanup-preview");
        let target = target(&root);
        fs::write(&target, b"target").expect("write target");
        backup(&root, "0.2.1", b"\x7fELF keep");
        backup(&root, "0.2.0", b"\x7fELF older");
        backup(&root, "0.1.9", b"\x7fELF removed");
        park(&root, "0.2.2", "", b"\x7fELF parked");
        backup(&root, "0.1.0", b"not an elf");

        let preview = cleanup_preview_for(&target).expect("cleanup preview");

        assert_eq!(
            preview.kept,
            vec![
                ".MikroTitan_0.2.1_amd64.AppImage.bak".to_string(),
                ".MikroTitan_0.2.0_amd64.AppImage.bak".to_string(),
            ]
        );
        assert_eq!(preview.other_backup_count, 1);
        assert_eq!(preview.parked_count, 1);
        assert_eq!(preview.invalid_count, 1);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn cleanup_preview_says_no_backup_will_remain_when_only_parks_and_invalid_files_exist() {
        let root = root("cleanup-preview-none");
        let target = target(&root);
        fs::write(&target, b"target").expect("write target");
        park(&root, "0.2.2", "", b"\x7fELF parked");
        backup(&root, "0.1.0", b"not an elf");

        let preview = cleanup_preview_for(&target).expect("cleanup preview");

        assert!(preview.kept.is_empty());
        assert_eq!(preview.other_backup_count, 0);
        assert_eq!(preview.parked_count, 1);
        assert_eq!(preview.invalid_count, 1);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn cleanup_preview_matches_the_cleanup_plan() {
        let root = root("cleanup-plan-match");
        let target = target(&root);
        fs::write(&target, b"target").expect("write target");
        let keep = backup(&root, "0.2.1", b"\x7fELF keep");
        backup(&root, "0.2.0", b"\x7fELF older");
        let parked = park(&root, "0.2.2", "", b"\x7fELF parked");
        let invalid = backup(&root, "0.1.0", b"not an elf");

        let preview = cleanup_preview_for(&target).expect("cleanup preview");
        let cleanup = cleanup_backups_for(&target).expect("cleanup");

        assert_eq!(preview.kept, cleanup.kept);
        assert_eq!(
            preview.other_backup_count + preview.parked_count + preview.invalid_count,
            cleanup.removed.len()
        );
        assert!(keep.exists());
        assert!(!parked.exists());
        assert!(!invalid.exists());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn cleanup_refuses_a_plan_that_changed_after_the_preview() {
        let root = root("cleanup-plan-changed");
        let target = target(&root);
        fs::write(&target, b"target").expect("write target");
        let keep = backup(&root, "0.2.1", b"\x7fELF keep");
        let preview = cleanup_preview_for(&target).expect("cleanup preview");
        let added = backup(&root, "0.2.0", b"\x7fELF added later");

        let result = cleanup_if_unchanged(&target, &preview);

        assert!(result.is_err());
        assert!(keep.exists());
        assert!(added.exists());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn cleanup_removes_invalid_backups_when_no_valid_backup_exists() {
        let root = root("cleanup-invalid-only");
        let target = target(&root);
        fs::write(&target, b"target").expect("write target");
        let invalid = backup(&root, "0.2.1", b"not an elf");

        let result = cleanup_backups_for(&target).expect("cleanup");

        assert!(!invalid.exists());
        assert!(result.kept.is_empty());
        assert_eq!(result.removed.len(), 1);
        assert!(result.freed_bytes > 0);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn cleanup_keeps_two_newest_valid_backups_when_none_are_older() {
        let root = root("cleanup-no-older");
        let target = target(&root);
        fs::write(&target, b"target").expect("write target");
        let remove = backup(&root, "0.2.2", b"\x7fELF same");
        let keep_newer = backup(&root, "0.2.3", b"\x7fELF newer");
        let keep_newest = backup(&root, "0.2.4", b"\x7fELF newest");

        let result = cleanup_backups_for(&target).expect("cleanup");

        assert!(keep_newest.exists());
        assert!(keep_newer.exists());
        assert!(!remove.exists());
        assert_eq!(
            result.kept,
            vec![
                ".MikroTitan_0.2.4_amd64.AppImage.bak".to_string(),
                ".MikroTitan_0.2.3_amd64.AppImage.bak".to_string(),
            ]
        );
        assert_eq!(result.removed.len(), 1);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn prune_keeps_two_backups_and_leaves_parks_and_invalid_files_alone() {
        let root = root("prune");
        let target = target(&root);
        fs::write(&target, b"target").expect("write target");
        let keep_newest = backup(&root, "0.2.1", b"\x7fELF keep newest");
        let keep_older = backup(&root, "0.2.0", b"\x7fELF keep older");
        let remove = backup(&root, "0.1.9", b"\x7fELF removed");
        let invalid = backup(&root, "0.1.0", b"not an elf");
        let parked = park(&root, "0.2.2", "", b"\x7fELF parked");

        let removed = prune_backups_for(&target).expect("prune backups");

        assert_eq!(removed, 1);
        assert!(keep_newest.exists());
        assert!(keep_older.exists());
        assert!(!remove.exists());
        assert!(invalid.exists());
        assert!(parked.exists());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn revert_interruption_after_parking_leaves_the_target_and_backup() {
        let root = root("revert-after-park");
        let target = target(&root);
        let backup = backup(&root, "0.2.1", b"\x7fELF old");
        fs::write(&target, b"\x7fELF new").expect("write target");
        let destination = destination_for_backup(&backup).expect("destination");
        let park = park_path(&target).expect("park");

        let result = revert_appimage_with(&target, &backup, &destination, &park, |stage| {
            if stage == RevertStage::AfterPark {
                return Err(AppError::message("injected after-park interruption"));
            }
            Ok(())
        });

        assert!(result.is_err());
        assert_eq!(fs::read(&target).expect("target survives"), b"\x7fELF new");
        assert_eq!(fs::read(&backup).expect("backup survives"), b"\x7fELF old");
        assert!(!destination.exists());
        assert!(!park.exists());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn revert_interruption_before_rename_leaves_the_target_and_backup() {
        let root = root("revert-before-rename");
        let target = target(&root);
        let backup = backup(&root, "0.2.1", b"\x7fELF old");
        fs::write(&target, b"\x7fELF new").expect("write target");
        let destination = destination_for_backup(&backup).expect("destination");
        let park = park_path(&target).expect("park");

        let result = revert_appimage_with(&target, &backup, &destination, &park, |stage| {
            if stage == RevertStage::BeforeRename {
                return Err(AppError::message("injected before-rename interruption"));
            }
            Ok(())
        });

        assert!(result.is_err());
        assert_eq!(fs::read(&target).expect("target survives"), b"\x7fELF new");
        assert_eq!(fs::read(&backup).expect("backup survives"), b"\x7fELF old");
        assert!(!destination.exists());
        assert!(!park.exists());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn a_second_revert_uses_a_new_parking_path() {
        let root = root("revert-twice");
        let target = target(&root);
        let backup = backup(&root, "0.2.1", b"\x7fELF old");
        fs::write(&target, b"\x7fELF first new").expect("write first target");
        let file_name = backup
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
            .expect("backup name");
        let state = UpdaterState::default();
        revert_for_target(&target, &file_name, &state, &[]).expect("first revert");
        // A later forward install consumes the old destination path.
        fs::remove_file(root.join("MikroTitan_0.2.1_amd64.AppImage"))
            .expect("remove old destination");

        fs::write(&target, b"\x7fELF second new").expect("write second target");
        fs::write(&backup, b"\x7fELF old").expect("write second backup");
        revert_for_target(&target, &file_name, &state, &[]).expect("second revert");

        assert!(root.join(".MikroTitan_0.2.2_amd64.AppImage.park").is_file());
        assert!(root
            .join(".MikroTitan_0.2.2_amd64.AppImage.park.1")
            .is_file());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn revert_command_records_the_destination_and_retargets_shortcuts() {
        let root = root("revert-finalize");
        let target = target(&root);
        let backup = backup(&root, "0.2.1", b"\x7fELF old");
        fs::write(&target, b"\x7fELF new").expect("write target");
        let shortcuts = root.join("applications");
        fs::create_dir_all(&shortcuts).expect("create shortcuts");
        let entry = shortcuts.join("mikrotitan.desktop");
        fs::write(
            &entry,
            format!(
                "[Desktop Entry]\nName=MikroTitan\nExec=\"{}\" %U\n",
                target.to_string_lossy()
            ),
        )
        .expect("write shortcut");
        let file_name = backup
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
            .expect("backup name");
        let state = UpdaterState::default();

        let result = revert_for_target(&target, &file_name, &state, &[shortcuts.clone()])
            .expect("revert command");

        let destination = root.join("MikroTitan_0.2.1_amd64.AppImage");
        assert_eq!(result.action, "reverted");
        assert!(result.cleanup_warning.is_none());
        assert_eq!(state.restart_path(), Some(destination.clone()));
        assert!(!target.exists());
        assert_eq!(fs::read(&destination).expect("read destination"), b"\x7fELF old");
        assert!(fs::read_to_string(&entry)
            .expect("read shortcut")
            .contains(&destination.to_string_lossy().to_string()));
        assert!(result.backup_path.is_some());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn revert_parks_the_target_and_moves_the_backup_into_place() {
        let root = root("revert");
        let target = target(&root);
        let backup = backup(&root, "0.2.1", b"\x7fELF old");
        let mut permissions = fs::metadata(&backup).expect("backup metadata").permissions();
        permissions.set_mode(0o644);
        fs::set_permissions(&backup, permissions).expect("set backup permissions");
        fs::write(&target, b"\x7fELF new").expect("write target");
        let destination = destination_for_backup(&backup).expect("destination");
        let park = park_path(&target).expect("park");

        let result = revert_appimage(&target, &backup, &destination, &park);

        // The core only parks and renames; the command removes the target after
        // recording the restart path. This test supplies a target so it can
        // verify the parking copy.
        assert!(result.is_ok(), "{result:?}");
        assert!(!backup.exists());
        assert_eq!(fs::read(&destination).expect("read destination"), b"\x7fELF old");
        assert_eq!(fs::read(&park).expect("read park"), b"\x7fELF new");
        assert_eq!(
            fs::metadata(&destination)
                .expect("destination metadata")
                .permissions()
                .mode()
                & 0o777,
            0o755
        );
        let _ = fs::remove_dir_all(root);
    }
}
