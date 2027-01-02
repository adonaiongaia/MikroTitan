//! User-owned desktop entries for the AppImage.
//!
//! The install transaction retargets entries that already point at the old
//! filename. The full repair action is stricter: it only touches entries that
//! identify themselves as MikroTitan and point at an old AppImage beside the
//! current one. Creating or syncing the managed menu entry is explicit and only
//! ever rewrites entries carrying `X-MikroTitan-Managed=true`.

use std::{
    collections::HashSet,
    env,
    fs,
    path::{Path, PathBuf},
};

use serde::Serialize;
use tauri::command;

use crate::error::{AppError, AppResult};

const MAX_ENTRY_BYTES: u64 = 64 * 1024;
const MANAGED_NAME: &str = "mikrotitan.desktop";

#[derive(Debug, Clone, Serialize)]
pub struct DesktopLauncherStatus {
    pub managed_path: Option<String>,
    pub stale_count: usize,
    pub repaired_count: usize,
    pub message: String,
}

struct DesktopEntry {
    path: PathBuf,
    text: String,
    permissions: fs::Permissions,
}

/// User-owned directories that commonly hold AppImage desktop entries.
pub fn shortcut_dirs() -> Vec<PathBuf> {
    let Some(home) = env::var_os("HOME").map(PathBuf::from) else {
        return Vec::new();
    };
    let mut dirs = Vec::new();
    let data_home = env::var_os("XDG_DATA_HOME")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join(".local/share"));
    dirs.push(data_home.join("applications"));
    let desktop = env::var_os("XDG_DESKTOP_DIR")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join("Desktop"));
    dirs.push(desktop);
    dirs
}

fn canonical_current(current: &Path) -> AppResult<(PathBuf, PathBuf)> {
    let current = fs::canonicalize(current).map_err(|err| {
        AppError::message(format!(
            "Could not resolve the current AppImage {}: {err}",
            current.display()
        ))
    })?;
    let directory = current
        .parent()
        .ok_or_else(|| AppError::message("The current AppImage has no parent directory."))?
        .to_path_buf();
    Ok((current, directory))
}

fn key_value(line: &str) -> Option<(&str, &str)> {
    let line = line.trim_start();
    let (key, value) = line.split_once('=')?;
    Some((key.trim(), value.trim()))
}

fn in_desktop_group(text: &str) -> bool {
    text.lines()
        .any(|line| line.trim().eq_ignore_ascii_case("[Desktop Entry]"))
}

fn entry_field(text: &str, field: &str) -> Option<String> {
    let mut in_desktop_entry = false;
    for line in text.lines() {
        if line.trim_start().starts_with('[') {
            in_desktop_entry = line.trim().eq_ignore_ascii_case("[Desktop Entry]");
            continue;
        }
        if !in_desktop_entry {
            continue;
        }
        let Some((key, value)) = key_value(line) else {
            continue;
        };
        if key == field {
            return Some(value.to_string());
        }
    }
    None
}

fn entry_name_matches(text: &str) -> bool {
    ["Name", "X-AppImage-Name"].iter().any(|field| {
        entry_field(text, field)
            .map(|value| value.to_ascii_lowercase().contains("mikrotitan"))
            .unwrap_or(false)
    })
}

fn is_managed(text: &str) -> bool {
    entry_field(text, "X-MikroTitan-Managed")
        .map(|value| value.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

fn read_entries(dirs: &[PathBuf]) -> Vec<DesktopEntry> {
    let mut seen = HashSet::new();
    let mut entries = Vec::new();
    for dir in dirs {
        let Ok(read_dir) = fs::read_dir(dir) else {
            continue;
        };
        for entry in read_dir.flatten() {
            let path = entry.path();
            if path.extension().and_then(|value| value.to_str()) != Some("desktop") {
                continue;
            }
            let Ok(metadata) = fs::symlink_metadata(&path) else {
                continue;
            };
            if metadata.file_type().is_symlink()
                || !metadata.is_file()
                || metadata.len() > MAX_ENTRY_BYTES
            {
                continue;
            }
            let identity = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            if !seen.insert(identity) {
                continue;
            }
            let Ok(original) = fs::read(&path) else {
                continue;
            };
            let Ok(text) = String::from_utf8(original) else {
                continue;
            };
            if !in_desktop_group(&text) {
                continue;
            }
            entries.push(DesktopEntry {
                path,
                text,
                permissions: metadata.permissions(),
            });
        }
    }
    entries
}

fn token_needs_quoting(token: &str) -> bool {
    token
        .chars()
        .any(|ch| ch.is_whitespace() || matches!(ch, '"' | '`' | '$' | '\\'))
}

fn escape_desktop_token(token: &str) -> String {
    let mut escaped = String::with_capacity(token.len());
    for ch in token.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '`' => escaped.push_str("\\`"),
            '$' => escaped.push_str("\\$"),
            _ => escaped.push(ch),
        }
    }
    escaped
}

fn encode_token(token: &str) -> String {
    if token_needs_quoting(token) {
        format!("\"{}\"", escape_desktop_token(token))
    } else {
        token.to_string()
    }
}

fn quote_path(path: &Path) -> String {
    format!("\"{}\"", escape_desktop_token(&path.to_string_lossy()))
}

fn encode_exec(tokens: &[String]) -> String {
    tokens
        .iter()
        .map(|token| encode_token(token))
        .collect::<Vec<_>>()
        .join(" ")
}

fn exec_tokens(value: &str) -> Option<Vec<String>> {
    let tokens = shell_words::split(value).ok()?;
    (!tokens.is_empty()).then_some(tokens)
}

fn try_exec_path(value: &str) -> Option<String> {
    let tokens = shell_words::split(value).ok()?;
    (tokens.len() == 1).then(|| tokens[0].clone())
}

fn appimage_name(path: &Path) -> Option<&str> {
    path.file_name()?.to_str()
}

fn stale_appimage_path(token: &str, current: &Path, directory: &Path) -> bool {
    let path = Path::new(token);
    if !path.is_absolute() || path == current {
        return false;
    }
    let Some(parent) = path.parent() else {
        return false;
    };
    let same_parent = fs::canonicalize(parent)
        .map(|resolved| resolved == directory)
        .unwrap_or(false);
    if !same_parent {
        return false;
    }
    let Some(name) = appimage_name(path) else {
        return false;
    };
    super::updater::is_x86_64_appimage(name)
        && super::updater::version_from_asset_name(name).is_some()
}

/// Rewrite one desktop file's stale AppImage token. The `managed_only` mode is
/// used by the startup/install sync and never touches a foreign entry.
fn rewrite_entry(
    text: &str,
    current: &Path,
    directory: &Path,
    managed_only: bool,
) -> Option<String> {
    if managed_only && !is_managed(text) {
        return None;
    }
    let mut in_group = false;
    let mut changed = false;
    let mut output = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        let (body, ending) = match line.strip_suffix('\n') {
            Some(body) => {
                let (body, ending) = match body.strip_suffix('\r') {
                    Some(body) => (body, "\r\n"),
                    None => (body, "\n"),
                };
                (body, ending)
            }
            None => (line, ""),
        };
        if body.trim().starts_with('[') {
            in_group = body.trim().eq_ignore_ascii_case("[Desktop Entry]");
        }
        let Some((key, value)) = key_value(body) else {
            output.push_str(line);
            continue;
        };
        if !in_group {
            output.push_str(line);
            continue;
        }

        let rewritten = match key {
            "Exec" => exec_tokens(value).and_then(|mut tokens| {
                let index = tokens
                    .iter()
                    .position(|token| stale_appimage_path(token, current, directory))?;
                tokens[index] = current.to_string_lossy().to_string();
                Some(encode_exec(&tokens))
            }),
            "TryExec" => try_exec_path(value).and_then(|token| {
                stale_appimage_path(&token, current, directory).then(|| {
                    quote_path(current)
                })
            }),
            _ => None,
        };
        if let Some(value) = rewritten {
            let prefix = &body[..body.find('=')? + 1];
            output.push_str(prefix);
            output.push_str(&value);
            output.push_str(ending);
            changed = true;
        } else {
            output.push_str(line);
        }
    }
    changed.then_some(output)
}

fn ensure_regular_or_missing(path: &Path) -> AppResult<()> {
    if let Ok(metadata) = fs::symlink_metadata(path) {
        if metadata.file_type().is_symlink() || !metadata.is_file() {
            return Err(AppError::message(format!(
                "Refusing to replace {}: it is not a regular file.",
                path.display()
            )));
        }
    }
    Ok(())
}

fn write_entry(
    path: &Path,
    original: Option<&str>,
    updated: &str,
    permissions: Option<fs::Permissions>,
) -> AppResult<()> {
    let parent = path
        .parent()
        .ok_or_else(|| AppError::message("A desktop entry has no parent directory."))?;
    let name = path
        .file_name()
        .map(|value| value.to_string_lossy().to_string())
        .ok_or_else(|| AppError::message("A desktop entry has no file name."))?;
    if let Some(original) = original {
        let backup = parent.join(format!("{name}.mikrotitan.bak"));
        ensure_regular_or_missing(&backup)?;
        fs::write(&backup, original).map_err(|err| {
            AppError::message(format!(
                "Could not back up the desktop entry {}: {err}",
                path.display()
            ))
        })?;
    }

    let temporary = parent.join(format!(".{name}.mikrotitan.tmp"));
    ensure_regular_or_missing(&temporary)?;
    fs::write(&temporary, updated).map_err(|err| {
        AppError::message(format!(
            "Could not write the updated desktop entry {}: {err}",
            path.display()
        ))
    })?;
    if let Some(permissions) = permissions {
        if let Err(err) = fs::set_permissions(&temporary, permissions) {
            let _ = fs::remove_file(&temporary);
            return Err(AppError::message(format!(
                "Could not preserve permissions for {}: {err}",
                path.display()
            )));
        }
    }
    if let Err(err) = fs::rename(&temporary, path) {
        let _ = fs::remove_file(&temporary);
        return Err(AppError::message(format!(
            "Could not replace the desktop entry {}: {err}",
            path.display()
        )));
    }
    Ok(())
}

fn status_from(
    entries: &[DesktopEntry],
    current: &Path,
    directory: &Path,
    repaired_count: usize,
    action: &str,
) -> DesktopLauncherStatus {
    let managed_path = entries
        .iter()
        .find(|entry| is_managed(&entry.text))
        .map(|entry| entry.path.to_string_lossy().to_string());
    let stale_count = entries
        .iter()
        .filter(|entry| {
            entry_name_matches(&entry.text)
                && rewrite_entry(&entry.text, current, directory, false).is_some()
        })
        .count();
    let message = if repaired_count > 0 {
        format!("{action} {repaired_count} desktop shortcut(s).")
    } else if stale_count > 0 {
        format!(
            "{stale_count} desktop shortcut(s) point at another AppImage. Repair them to use the installed build."
        )
    } else {
        "No repairable shortcuts found.".to_string()
    };
    DesktopLauncherStatus {
        managed_path,
        stale_count,
        repaired_count,
        message,
    }
}

pub(crate) fn status_in_dirs(
    current: &Path,
    dirs: &[PathBuf],
) -> AppResult<DesktopLauncherStatus> {
    let (current, directory) = canonical_current(current)?;
    let entries = read_entries(dirs);
    Ok(status_from(&entries, &current, &directory, 0, "Repaired"))
}

pub(crate) fn repair_in_dirs(
    current: &Path,
    dirs: &[PathBuf],
) -> AppResult<DesktopLauncherStatus> {
    let (current, directory) = canonical_current(current)?;
    let entries = read_entries(dirs);
    let mut repaired = 0usize;
    for entry in &entries {
        if !entry_name_matches(&entry.text) {
            continue;
        }
        let Some(updated) = rewrite_entry(&entry.text, &current, &directory, false) else {
            continue;
        };
        write_entry(
            &entry.path,
            Some(&entry.text),
            &updated,
            Some(entry.permissions.clone()),
        )?;
        repaired += 1;
    }
    let entries = read_entries(dirs);
    Ok(status_from(&entries, &current, &directory, repaired, "Repaired"))
}

pub(crate) fn sync_managed_launcher_in_dirs(
    current: &Path,
    dirs: &[PathBuf],
) -> AppResult<DesktopLauncherStatus> {
    let (current, directory) = canonical_current(current)?;
    let entries = read_entries(dirs);
    let mut repaired = 0usize;
    for entry in &entries {
        if !is_managed(&entry.text) {
            continue;
        }
        let Some(updated) = rewrite_entry(&entry.text, &current, &directory, true) else {
            continue;
        };
        write_entry(
            &entry.path,
            Some(&entry.text),
            &updated,
            Some(entry.permissions.clone()),
        )?;
        repaired += 1;
    }
    let entries = read_entries(dirs);
    Ok(status_from(&entries, &current, &directory, repaired, "Updated"))
}

/// Focused install-time retarget: replace every occurrence of the old AppImage
/// path in an entry's Exec/TryExec with the installed path. This does not
/// require the entry to be named MikroTitan, because the old path is already an
/// unambiguous match; the full repair action is the strict scanner.
pub(crate) fn retarget_in_dirs(
    previous: &Path,
    installed: &Path,
    dirs: &[PathBuf],
) -> AppResult<Vec<PathBuf>> {
    let old = previous.to_string_lossy();
    let new = installed.to_string_lossy();
    let entries = read_entries(dirs);
    let mut changed = Vec::new();
    for entry in &entries {
        let mut output = String::with_capacity(entry.text.len());
        let mut entry_changed = false;
        for line in entry.text.split_inclusive('\n') {
            let key = line.trim_start();
            if (key.starts_with("Exec=") || key.starts_with("TryExec="))
                && key.contains(old.as_ref())
            {
                output.push_str(&line.replace(old.as_ref(), new.as_ref()));
                entry_changed = true;
            } else {
                output.push_str(line);
            }
        }
        if !entry_changed {
            continue;
        }
        write_entry(
            &entry.path,
            Some(&entry.text),
            &output,
            Some(entry.permissions.clone()),
        )?;
        changed.push(entry.path.clone());
    }
    Ok(changed)
}

pub(crate) fn create_managed_in_dirs(
    current: &Path,
    dirs: &[PathBuf],
) -> AppResult<DesktopLauncherStatus> {
    let (current, directory) = canonical_current(current)?;
    let applications = dirs
        .first()
        .ok_or_else(|| AppError::message("No user application directory is available."))?;
    fs::create_dir_all(applications).map_err(|err| {
        AppError::message(format!(
            "Could not create the application menu directory {}: {err}",
            applications.display()
        ))
    })?;
    let path = applications.join(MANAGED_NAME);
    ensure_regular_or_missing(&path)?;
    let original = if fs::symlink_metadata(&path).is_ok() {
        let bytes = fs::read(&path).map_err(|err| {
            AppError::message(format!(
                "Could not read the existing desktop entry {}: {err}",
                path.display()
            ))
        })?;
        Some(String::from_utf8(bytes).map_err(|_| {
            AppError::message(format!(
                "The existing desktop entry {} is not valid UTF-8.",
                path.display()
            ))
        })?)
    } else {
        None
    };
    let content = format!(
        "[Desktop Entry]\nType=Application\nName=MikroTitan\nExec={} %U\nTryExec={}\nIcon=mikrotitan\nStartupWMClass=MikroTitan\nX-MikroTitan-Managed=true\n",
        quote_path(&current),
        quote_path(&current)
    );
    if let Some(existing) = original.as_deref() {
        if !is_managed(existing) {
            return Err(AppError::message(format!(
                "{} already exists and is not managed by MikroTitan. Move it before creating the menu shortcut.",
                path.display()
            )));
        }
        if existing == content {
            let entries = read_entries(dirs);
            let mut status = status_from(&entries, &current, &directory, 0, "Created");
            status.message = "The managed desktop shortcut is already up to date.".into();
            return Ok(status);
        }
    }
    let permissions = fs::metadata(&path).ok().map(|metadata| metadata.permissions());
    write_entry(&path, original.as_deref(), &content, permissions)?;
    let entries = read_entries(dirs);
    Ok(status_from(&entries, &current, &directory, 1, "Created"))
}

pub fn sync_managed_launcher(current: &Path) -> AppResult<DesktopLauncherStatus> {
    sync_managed_launcher_in_dirs(current, &shortcut_dirs())
}

fn launcher_status_for_current() -> AppResult<DesktopLauncherStatus> {
    let current = super::updater::appimage_path().ok_or_else(|| {
        AppError::message("Desktop shortcuts are only available when MikroTitan runs from an AppImage.")
    })?;
    status_in_dirs(&current, &shortcut_dirs())
}

fn repair_for_current() -> AppResult<DesktopLauncherStatus> {
    let current = super::updater::appimage_path().ok_or_else(|| {
        AppError::message("Desktop shortcuts are only available when MikroTitan runs from an AppImage.")
    })?;
    repair_in_dirs(&current, &shortcut_dirs())
}

fn create_for_current() -> AppResult<DesktopLauncherStatus> {
    let current = super::updater::appimage_path().ok_or_else(|| {
        AppError::message("Desktop shortcuts are only available when MikroTitan runs from an AppImage.")
    })?;
    create_managed_in_dirs(&current, &shortcut_dirs())
}

#[command]
pub fn get_desktop_launcher_status() -> AppResult<DesktopLauncherStatus> {
    launcher_status_for_current()
}

#[command]
pub async fn repair_desktop_shortcuts() -> AppResult<DesktopLauncherStatus> {
    let _gate = super::updater::INSTALL_GATE.lock().await;
    repair_for_current()
}

#[command]
pub async fn create_desktop_shortcut() -> AppResult<DesktopLauncherStatus> {
    let _gate = super::updater::INSTALL_GATE.lock().await;
    create_for_current()
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::{symlink, PermissionsExt};

    use super::*;

    fn test_directory(label: &str) -> PathBuf {
        let root = env::temp_dir().join(format!(
            "mikrotitan-{label}-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).expect("create test directory");
        root
    }

    fn current(root: &Path) -> PathBuf {
        let path = root.join("MikroTitan_0.2.2_amd64.AppImage");
        fs::write(&path, b"\x7fELF current").expect("write current AppImage");
        path
    }

    fn stale(root: &Path) -> PathBuf {
        let path = root.join("MikroTitan_0.2.1_amd64.AppImage");
        fs::write(&path, b"\x7fELF old").expect("write old AppImage");
        path
    }

    #[test]
    fn full_repair_rewrites_a_matching_stale_shortcut_and_preserves_arguments() {
        let root = test_directory("full-repair");
        let current = current(&root);
        let old = stale(&root);
        let entry = root.join("MikroTitan.desktop");
        let original = format!(
            "[Desktop Entry]\nType=Application\nName=MikroTitan\nExec=\"{}\" --foo %U\nTryExec=\"{}\"\n",
            old.to_string_lossy(),
            old.to_string_lossy()
        );
        fs::write(&entry, &original).expect("write desktop entry");
        fs::set_permissions(&entry, fs::Permissions::from_mode(0o640)).expect("set permissions");

        let status = repair_in_dirs(&current, std::slice::from_ref(&root)).expect("repair");

        assert_eq!(status.repaired_count, 1);
        let text = fs::read_to_string(&entry).expect("read entry");
        assert!(text.contains(&format!("{} --foo %U", current.to_string_lossy())));
        assert!(text.contains(&format!("TryExec=\"{}\"", current.to_string_lossy())));
        assert_eq!(
            fs::metadata(&entry).expect("metadata").permissions().mode() & 0o777,
            0o640
        );
        assert!(root.join("MikroTitan.desktop.mikrotitan.bak").is_file());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn action_groups_do_not_make_an_entry_managed_or_named_mikrotitan() {
        let root = test_directory("desktop-action-group");
        let current = current(&root);
        let old = stale(&root);
        let entry = root.join("other.desktop");
        let original = format!(
            "[Desktop Entry]\nType=Application\nName=Other\nExec=/usr/bin/other\n[Desktop Action Old]\nName=MikroTitan\nX-MikroTitan-Managed=true\nExec=\"{}\"\n",
            old.to_string_lossy()
        );
        fs::write(&entry, &original).expect("write action-group entry");

        let repaired = repair_in_dirs(&current, std::slice::from_ref(&root)).expect("repair");
        let synced = sync_managed_launcher_in_dirs(&current, std::slice::from_ref(&root))
            .expect("sync");

        assert_eq!(repaired.repaired_count, 0);
        assert_eq!(synced.repaired_count, 0);
        assert_eq!(fs::read_to_string(&entry).expect("read entry"), original);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn full_repair_skips_foreign_entries_and_symlinks() {
        let root = test_directory("full-foreign");
        let current = current(&root);
        stale(&root);
        let foreign = root.join("other.desktop");
        fs::write(&foreign, "[Desktop Entry]\nName=Other\nExec=/usr/bin/other\n")
            .expect("write foreign");
        let target = root.join("target.txt");
        fs::write(&target, "[Desktop Entry]\nName=MikroTitan\nExec=/apps/Old.AppImage\n")
            .expect("write target");
        symlink(&target, root.join("linked.desktop")).expect("link");

        let status = repair_in_dirs(&current, std::slice::from_ref(&root)).expect("repair");

        assert_eq!(status.repaired_count, 0);
        assert_eq!(
            fs::read_to_string(&foreign).expect("read foreign"),
            "[Desktop Entry]\nName=Other\nExec=/usr/bin/other\n"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn exec_encoder_quotes_specials_and_keeps_field_codes() {
        let tokens = vec![
            "/Apps/My App/MikroTitan.AppImage".into(),
            "$HOME".into(),
            "quote\"here".into(),
            "%U".into(),
        ];
        let encoded = encode_exec(&tokens);
        assert_eq!(
            encoded,
            "\"/Apps/My App/MikroTitan.AppImage\" \"\\$HOME\" \"quote\\\"here\" %U"
        );
    }

    #[test]
    fn create_writes_a_managed_shortcut_and_sync_only_updates_managed_entries() {
        let root = test_directory("managed-create");
        let current = current(&root);
        let dirs = vec![root.join("applications")];
        let created = create_managed_in_dirs(&current, &dirs).expect("create shortcut");
        assert_eq!(
            created.managed_path.as_deref(),
            Some(root.join("applications/mikrotitan.desktop").to_str().unwrap())
        );
        let managed = root.join("applications/mikrotitan.desktop");
        let text = fs::read_to_string(&managed).expect("read managed");
        assert!(text.contains("X-MikroTitan-Managed=true"));
        assert!(text.contains("Icon=mikrotitan"));
        assert!(text.contains(&format!("Exec=\"{}\" %U", current.to_string_lossy())));

        let second = create_managed_in_dirs(&current, &dirs).expect("create shortcut again");
        assert_eq!(second.repaired_count, 0);
        assert!(second.message.contains("already up to date"));
        assert!(!root
            .join("applications/mikrotitan.desktop.mikrotitan.bak")
            .exists());

        let updated = sync_managed_launcher_in_dirs(&current, &dirs).expect("sync");
        assert_eq!(updated.repaired_count, 0);

        let old = root.join("MikroTitan_0.2.1_amd64.AppImage");
        let stale = text.replace(
            &current.to_string_lossy().to_string(),
            &old.to_string_lossy().to_string(),
        );
        fs::write(&managed, stale).expect("make managed entry stale");
        let updated = sync_managed_launcher_in_dirs(&current, &dirs).expect("sync stale managed");
        assert_eq!(updated.repaired_count, 1);
        assert!(fs::read_to_string(&managed)
            .expect("read synced managed")
            .contains(&current.to_string_lossy().to_string()));

        let foreign = root.join("applications/foreign.desktop");
        fs::write(
            &foreign,
            "[Desktop Entry]\nName=MikroTitan\nExec=/apps/MikroTitan_0.2.1_amd64.AppImage\n",
        )
        .expect("write foreign");
        let updated = sync_managed_launcher_in_dirs(&current, &dirs).expect("sync");
        assert_eq!(updated.repaired_count, 0);
        assert!(fs::read_to_string(&foreign)
            .expect("read foreign")
            .contains("Exec=/apps/MikroTitan_0.2.1_amd64.AppImage"));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn retargets_exec_and_try_exec_paths_and_keeps_a_backup() {
        let root = test_directory("shortcut-rewrite");
        let old = root.join("MikroTitan_0.2.0_amd64.AppImage");
        let new = root.join("MikroTitan_0.2.1_amd64.AppImage");
        let entry = root.join("mikrotitan.desktop");
        let old_text = old.to_string_lossy();
        let entry_text = format!(
            "[Desktop Entry]\nType=Application\nName=MikroTitan\nExec=\"{old_text}\" %U\nTryExec=\"{old_text}\"\n"
        );
        fs::write(&entry, entry_text).expect("write desktop entry");

        let changed = retarget_in_dirs(&old, &new, std::slice::from_ref(&root))
            .expect("retarget desktop entry");

        assert_eq!(changed, vec![entry.clone()]);
        let text = fs::read_to_string(&entry).expect("read updated entry");
        assert!(text.contains("MikroTitan_0.2.1_amd64.AppImage"));
        assert!(!text.contains("MikroTitan_0.2.0_amd64.AppImage"));
        assert!(root.join("mikrotitan.desktop.mikrotitan.bak").is_file());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn leaves_foreign_and_symlinked_entries_alone() {
        let root = test_directory("shortcut-foreign");
        let old = root.join("MikroTitan_0.2.0_amd64.AppImage");
        let new = root.join("MikroTitan_0.2.1_amd64.AppImage");
        let foreign = root.join("other.desktop");
        fs::write(&foreign, "[Desktop Entry]\nExec=/usr/bin/other\n").expect("write foreign entry");

        let changed = retarget_in_dirs(&old, &new, std::slice::from_ref(&root))
            .expect("scan desktop directory");

        assert!(changed.is_empty());
        assert!(!root.join("other.desktop.mikrotitan.bak").exists());
        assert_eq!(
            fs::read_to_string(&foreign).expect("read foreign entry"),
            "[Desktop Entry]\nExec=/usr/bin/other\n"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn refuses_a_symlinked_backup_path() {
        let root = test_directory("shortcut-backup-symlink");
        let old = root.join("MikroTitan_0.2.0_amd64.AppImage");
        let new = root.join("MikroTitan_0.2.1_amd64.AppImage");
        let entry = root.join("mikrotitan.desktop");
        let target = root.join("sensitive.txt");
        let backup = root.join("mikrotitan.desktop.mikrotitan.bak");
        fs::write(
            &entry,
            format!("[Desktop Entry]\nExec={}\n", old.to_string_lossy()),
        )
        .expect("write desktop entry");
        fs::write(&target, "do not touch").expect("write sensitive target");
        symlink(&target, &backup).expect("link backup path");

        let result = retarget_in_dirs(&old, &new, std::slice::from_ref(&root));

        assert!(result.is_err());
        assert_eq!(fs::read_to_string(&target).expect("read target"), "do not touch");
        assert!(fs::read_to_string(&entry)
            .expect("read unchanged entry")
            .contains("MikroTitan_0.2.0_amd64.AppImage"));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn skips_symlinked_desktop_entries() {
        let root = test_directory("shortcut-symlink");
        let old = root.join("MikroTitan_0.2.0_amd64.AppImage");
        let new = root.join("MikroTitan_0.2.1_amd64.AppImage");
        let target = root.join("target.txt");
        let link = root.join("linked.desktop");
        let old_text = old.to_string_lossy();
        fs::write(&target, format!("[Desktop Entry]\nExec={old_text}\n"))
            .expect("write target entry");
        symlink(&target, &link).expect("link desktop entry");

        let changed = retarget_in_dirs(&old, &new, std::slice::from_ref(&root))
            .expect("scan desktop directory");

        assert!(changed.is_empty());
        assert_eq!(
            fs::read_to_string(&target).expect("read target"),
            format!("[Desktop Entry]\nExec={old_text}\n")
        );
        let _ = fs::remove_dir_all(root);
    }
}
