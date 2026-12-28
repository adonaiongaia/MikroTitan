//! Clean relaunch of a Linux AppImage from inside the running AppImage.
//!
//! The AppImage runtime and AppRun hooks point `LD_LIBRARY_PATH`, `PATH`,
//! `XDG_DATA_DIRS` and several toolkit variables into the current mount. A
//! child that inherits them can fail before the new AppRun starts: an old
//! bundled `libsystemd.so.0` breaks the host `/usr/bin/env` on newer
//! distributions. Inherited AppImage keep-alive descriptors also keep the old
//! mount alive. This module strips the stale paths, starts the child outside
//! the mount and marks inherited descriptors close-on-exec before spawning.

use std::{
    env,
    ffi::{OsStr, OsString},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
};

#[cfg(unix)]
use std::os::unix::process::CommandExt;

/// Variables set by the AppImage runtime or AppRun for the current mount.
const RUNTIME_VARS: &[&str] = &["APPDIR", "APPIMAGE", "ARGV0", "OWD", "PWD", "OLDPWD"];

/// Variables whose value is a `:`-separated list of paths.
const PATH_LIST_VARS: &[&str] = &[
    "PATH",
    "LD_LIBRARY_PATH",
    "XDG_DATA_DIRS",
    "XDG_CONFIG_DIRS",
    "GIO_EXTRA_MODULES",
    "GI_TYPELIB_PATH",
    "PYTHONPATH",
    "LOCPATH",
    "LIBGL_DRIVERS_PATH",
    "GST_PLUGIN_SYSTEM_PATH",
    "GST_PLUGIN_SYSTEM_PATH_1_0",
    "GST_PLUGIN_PATH",
    "GST_PLUGIN_PATH_1_0",
];

fn key_is(key: &OsStr, names: &[&str]) -> bool {
    names.iter().any(|name| key == OsStr::new(name))
}

/// True for the current mount and for any older AppImage mount that leaked
/// into the environment of an earlier relaunch.
fn is_stale_mount_path(path: &Path, old_appdir: Option<&Path>) -> bool {
    if let Some(old) = old_appdir {
        if path == old || path.starts_with(old) {
            return true;
        }
    }
    path.components().any(|component| match component {
        std::path::Component::Normal(part) => {
            let name = part.to_string_lossy();
            name.starts_with(".mount_") || name.starts_with("appimage_extracted_")
        }
        _ => false,
    })
}

/// Remove stale mount entries from one path-list variable. When no host entry
/// remains, the variable is dropped instead of being left empty.
fn clean_path_list(value: &OsStr, old_appdir: Option<&Path>) -> Option<OsString> {
    let kept: Vec<PathBuf> = env::split_paths(value)
        .filter(|entry| !entry.as_os_str().is_empty() && !is_stale_mount_path(entry, old_appdir))
        .collect();
    if kept.is_empty() {
        None
    } else {
        env::join_paths(kept).ok()
    }
}

/// True when a scalar variable points directly into an AppImage mount, such as
/// `GTK_DATA_PREFIX` or `GSETTINGS_SCHEMA_DIR`.
fn is_stale_scalar(value: &OsStr, old_appdir: Option<&Path>) -> bool {
    let path = Path::new(value);
    path.is_absolute() && is_stale_mount_path(path, old_appdir)
}

fn clean_environment(
    vars: impl IntoIterator<Item = (OsString, OsString)>,
    old_appdir: Option<&Path>,
) -> Vec<(OsString, OsString)> {
    let mut cleaned = Vec::new();
    for (key, value) in vars {
        if key_is(&key, RUNTIME_VARS) {
            continue;
        }
        if key_is(&key, PATH_LIST_VARS) {
            if let Some(value) = clean_path_list(&value, old_appdir) {
                cleaned.push((key, value));
            }
            continue;
        }
        if is_stale_scalar(&value, old_appdir) {
            continue;
        }
        cleaned.push((key, value));
    }
    cleaned
}

fn usable_cwd(path: &Path, old_appdir: Option<&Path>) -> bool {
    if !path.is_absolute() || !path.is_dir() || is_stale_mount_path(path, old_appdir) {
        return false;
    }
    match std::fs::canonicalize(path) {
        Ok(real) => !is_stale_mount_path(&real, old_appdir),
        Err(_) => false,
    }
}

/// Prefer the caller's original directory, then the home directory. Never run
/// the child from inside a mount that is about to disappear.
fn choose_cwd(owd: Option<&OsStr>, home: Option<&OsStr>, old_appdir: Option<&Path>) -> PathBuf {
    for candidate in [owd, home].into_iter().flatten() {
        let path = Path::new(candidate);
        if usable_cwd(path, old_appdir) {
            return path.to_path_buf();
        }
    }
    PathBuf::from("/")
}

/// Mark every inherited descriptor above stdio close-on-exec. `CLOEXEC` keeps
/// the descriptor usable until `exec`, so Rust's own exec-error pipe still
/// works during spawn, and the AppImage FUSE keep-alive fd closes when the new
/// AppRun takes over.
#[cfg(target_os = "linux")]
fn mark_inherited_fds_close_on_exec() {
    let result = unsafe {
        libc::syscall(
            libc::SYS_close_range,
            3u32,
            u32::MAX,
            libc::CLOSE_RANGE_CLOEXEC,
        )
    };
    if result == 0 {
        return;
    }

    // Kernels older than 5.11 do not know close_range. Fall back to fcntl;
    // fcntl is async-signal-safe and the loop stays bounded.
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    let mut max_fd = 65_536i32;
    if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } == 0
        && limit.rlim_cur != libc::RLIM_INFINITY
    {
        let current = limit.rlim_cur.min(65_536) as i32;
        if current > 3 {
            max_fd = current;
        }
    }
    for fd in 3..max_fd {
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
        if flags >= 0 && (flags & libc::FD_CLOEXEC) == 0 {
            unsafe { libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) };
        }
    }
}

fn build_command(
    program: &Path,
    vars: &[(OsString, OsString)],
    old_appdir: Option<&Path>,
    owd: Option<&OsStr>,
    home: Option<&OsStr>,
) -> Command {
    let mut command = Command::new(program);
    command
        .env_clear()
        .envs(clean_environment(vars.iter().cloned(), old_appdir))
        .current_dir(choose_cwd(owd, home, old_appdir))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(unix)]
    command.process_group(0);
    #[cfg(target_os = "linux")]
    {
        // SAFETY: the closure only calls async-signal-safe libc functions and
        // allocates nothing between fork and exec.
        unsafe {
            command.pre_exec(|| {
                mark_inherited_fds_close_on_exec();
                Ok(())
            });
        }
    }
    command
}

/// Spawn a fresh AppImage process with a clean environment and a safe cwd.
pub(super) fn spawn(program: &Path) -> std::io::Result<Child> {
    let vars: Vec<(OsString, OsString)> = env::vars_os().collect();
    let old_appdir = env::var_os("APPDIR").map(PathBuf::from);
    let owd = env::var_os("OWD");
    let home = env::var_os("HOME");
    build_command(
        program,
        &vars,
        old_appdir.as_deref(),
        owd.as_deref(),
        home.as_deref(),
    )
    .spawn()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn var(key: &str, value: &str) -> (OsString, OsString) {
        (OsString::from(key), OsString::from(value))
    }

    fn lookup<'a>(
        env: &'a [(OsString, OsString)],
        key: &str,
    ) -> Option<&'a OsStr> {
        env.iter()
            .find(|(name, _)| name == OsStr::new(key))
            .map(|(_, value)| value.as_os_str())
    }

    fn temp_root(name: &str) -> PathBuf {
        let root = env::temp_dir().join(format!(
            "mikrotitan-relaunch-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&root).expect("temp root");
        root
    }

    #[test]
    fn cleans_appimage_runtime_paths_and_keeps_host_session() {
        let old = Path::new("/tmp/.mount_MikroOld");
        let vars = vec![
            var("APPDIR", "/tmp/.mount_MikroOld"),
            var("APPIMAGE", "/apps/MikroTitan_0.3.8_amd64.AppImage"),
            var("OWD", "/tmp/.mount_MikroOld/usr"),
            var("ARGV0", "/tmp/.mount_MikroOld/AppRun"),
            var("PWD", "/tmp/.mount_MikroOld/usr"),
            var("OLDPWD", "/home/tester"),
            var(
                "PATH",
                "/tmp/.mount_MikroOld/usr/bin:/usr/local/bin:/usr/bin",
            ),
            var("LD_LIBRARY_PATH", "/tmp/.mount_MikroOld/usr/lib:/usr/lib"),
            var(
                "XDG_DATA_DIRS",
                "/tmp/.mount_MikroOld/usr/share:/usr/share:/usr/local/share",
            ),
            var("GTK_DATA_PREFIX", "/tmp/.mount_MikroOld"),
            var(
                "GSETTINGS_SCHEMA_DIR",
                "/tmp/.mount_MikroOld//usr/share/glib-2.0/schemas",
            ),
            var("GIO_MODULE_DIR", "/tmp/.mount_MikroOld//usr/lib/gio/modules"),
            var(
                "GST_PLUGIN_SYSTEM_PATH_1_0",
                "/tmp/.mount_MikroOld/usr/lib/gstreamer-1.0:/usr/lib/x86_64-linux-gnu/gstreamer-1.0",
            ),
            var(
                "GST_PLUGIN_SCANNER_1_0",
                "/tmp/.mount_MikroOld/usr/lib/gstreamer1.0/gstreamer-1.0/gst-plugin-scanner",
            ),
            var("HOME", "/home/tester"),
            var("DISPLAY", ":0"),
            var("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/1000/bus"),
            var("XDG_RUNTIME_DIR", "/run/user/1000"),
            var("LANG", "C.UTF-8"),
            var("SOME_USER_VAR", "keep-me"),
        ];
        let cleaned = clean_environment(vars, Some(old));

        for key in [
            "APPDIR",
            "APPIMAGE",
            "OWD",
            "ARGV0",
            "PWD",
            "OLDPWD",
            "GTK_DATA_PREFIX",
            "GSETTINGS_SCHEMA_DIR",
            "GIO_MODULE_DIR",
            "GST_PLUGIN_SCANNER_1_0",
        ] {
            assert!(lookup(&cleaned, key).is_none(), "{key} must be removed");
        }
        assert_eq!(
            lookup(&cleaned, "PATH"),
            Some(OsStr::new("/usr/local/bin:/usr/bin"))
        );
        assert_eq!(
            lookup(&cleaned, "LD_LIBRARY_PATH"),
            Some(OsStr::new("/usr/lib"))
        );
        assert_eq!(
            lookup(&cleaned, "XDG_DATA_DIRS"),
            Some(OsStr::new("/usr/share:/usr/local/share"))
        );
        assert_eq!(
            lookup(&cleaned, "GST_PLUGIN_SYSTEM_PATH_1_0"),
            Some(OsStr::new("/usr/lib/x86_64-linux-gnu/gstreamer-1.0"))
        );
        for (key, value) in [
            ("HOME", "/home/tester"),
            ("DISPLAY", ":0"),
            ("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/1000/bus"),
            ("XDG_RUNTIME_DIR", "/run/user/1000"),
            ("LANG", "C.UTF-8"),
            ("SOME_USER_VAR", "keep-me"),
        ] {
            assert_eq!(lookup(&cleaned, key), Some(OsStr::new(value)));
        }
    }

    #[test]
    fn strips_sibling_appimage_mounts_left_by_older_relaunches() {
        let vars = vec![
            var("PATH", "/tmp/.mount_MikroOlder/usr/bin:/usr/bin"),
            var(
                "LD_LIBRARY_PATH",
                "/tmp/appimage_extracted_abc/usr/lib:/opt/lib",
            ),
            var("PYTHONHOME", "/tmp/.mount_MikroOlder/usr"),
            var("XDG_DATA_DIRS", "/tmp/.mount_MikroOlder/usr/share"),
            var("DISPLAY", ":0"),
        ];
        let cleaned = clean_environment(vars, None);

        assert_eq!(lookup(&cleaned, "PATH"), Some(OsStr::new("/usr/bin")));
        assert_eq!(
            lookup(&cleaned, "LD_LIBRARY_PATH"),
            Some(OsStr::new("/opt/lib"))
        );
        assert!(lookup(&cleaned, "PYTHONHOME").is_none());
        assert!(lookup(&cleaned, "XDG_DATA_DIRS").is_none());
        assert_eq!(lookup(&cleaned, "DISPLAY"), Some(OsStr::new(":0")));
    }

    #[test]
    fn chooses_a_working_directory_outside_the_mount() {
        let root = temp_root("cwd");
        let mount = root.join(".mount_MikroOld");
        let work = root.join("work");
        let home = root.join("home");
        let inside = mount.join("usr");
        for dir in [&mount, &work, &home, &inside] {
            std::fs::create_dir_all(dir).expect("mkdir");
        }

        assert_eq!(
            choose_cwd(
                Some(work.as_os_str()),
                Some(home.as_os_str()),
                Some(&mount)
            ),
            work
        );
        assert_eq!(
            choose_cwd(
                Some(inside.as_os_str()),
                Some(home.as_os_str()),
                Some(&mount)
            ),
            home
        );
        assert_eq!(
            choose_cwd(
                Some(OsStr::new("/no/such/mikrotitan-dir")),
                Some(home.as_os_str()),
                Some(&mount)
            ),
            home
        );
        assert_eq!(
            choose_cwd(
                Some(OsStr::new("/no/such/mikrotitan-dir")),
                Some(OsStr::new("/no/such/mikrotitan-home")),
                Some(&mount)
            ),
            PathBuf::from("/")
        );

        std::fs::remove_dir_all(&root).expect("cleanup");
    }

    #[test]
    fn builds_command_with_clean_environment_and_safe_cwd() {
        let root = temp_root("command");
        let mount = root.join(".mount_MikroOld");
        let work = root.join("work");
        let home = root.join("home");
        for dir in [&mount, &work, &home] {
            std::fs::create_dir_all(dir).expect("mkdir");
        }
        let mount_text = mount.to_string_lossy().into_owned();
        let vars = vec![
            var("APPDIR", &mount_text),
            var("APPIMAGE", "/apps/MikroTitan_0.3.8_amd64.AppImage"),
            var("HOME", home.to_str().expect("utf8 home")),
            var("DISPLAY", ":0"),
            var("PATH", &format!("{mount_text}/usr/bin:/usr/bin")),
            var("LD_LIBRARY_PATH", &format!("{mount_text}/usr/lib:/usr/lib")),
            var("GTK_DATA_PREFIX", &mount_text),
        ];
        let command = build_command(
            Path::new("/tmp/MikroTitan_0.3.9_amd64.AppImage"),
            &vars,
            Some(&mount),
            Some(work.as_os_str()),
            Some(home.as_os_str()),
        );

        assert_eq!(
            command.get_program(),
            OsStr::new("/tmp/MikroTitan_0.3.9_amd64.AppImage")
        );
        assert_eq!(command.get_current_dir(), Some(work.as_path()));
        let envs: HashMap<OsString, Option<OsString>> = command
            .get_envs()
            .map(|(key, value)| (key.to_os_string(), value.map(OsStr::to_os_string)))
            .collect();
        assert!(!envs.contains_key(OsStr::new("APPDIR")));
        assert!(!envs.contains_key(OsStr::new("APPIMAGE")));
        assert!(!envs.contains_key(OsStr::new("GTK_DATA_PREFIX")));
        assert_eq!(
            envs.get(OsStr::new("LD_LIBRARY_PATH"))
                .and_then(|value| value.as_deref()),
            Some(OsStr::new("/usr/lib"))
        );
        assert_eq!(
            envs.get(OsStr::new("PATH"))
                .and_then(|value| value.as_deref()),
            Some(OsStr::new("/usr/bin"))
        );
        assert_eq!(
            envs.get(OsStr::new("DISPLAY")).and_then(|value| value.as_deref()),
            Some(OsStr::new(":0"))
        );

        std::fs::remove_dir_all(&root).expect("cleanup");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn marks_inherited_descriptors_close_on_exec() {
        use std::fs::File;
        use std::os::fd::AsRawFd;

        let file = File::open("/dev/null").expect("open /dev/null");
        let fd = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_DUPFD, 900) };
        assert!(fd >= 900, "expected a high duplicate descriptor, got {fd}");
        assert_eq!(unsafe { libc::fcntl(fd, libc::F_SETFD, 0) }, 0);
        struct CloseFd(i32);
        impl Drop for CloseFd {
            fn drop(&mut self) {
                unsafe { libc::close(self.0) };
            }
        }
        let _guard = CloseFd(fd);

        let path = format!("/proc/self/fd/{fd}");
        let inherited = Command::new("/usr/bin/test")
            .args(["-e", &path])
            .status()
            .expect("run test probe");
        assert!(
            inherited.success(),
            "setup check: an unmarked descriptor must stay open across exec"
        );

        let mut command = Command::new("/usr/bin/test");
        command.args(["-e", &path]);
        // SAFETY: the closure only calls async-signal-safe libc functions.
        unsafe {
            command.pre_exec(|| {
                mark_inherited_fds_close_on_exec();
                Ok(())
            });
        }
        let cleaned = command.status().expect("run marked probe");
        assert!(
            !cleaned.success(),
            "an inherited descriptor must close on exec"
        );
    }
}
