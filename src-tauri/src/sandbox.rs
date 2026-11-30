//! Optional OS-level isolation for the agent's built-in shell tool.
//!
//! The file, search and edit tools are already forced inside the workspace by
//! `agent::sandbox_path`. This module protects the shell subprocess as well:
//! a workspace-write scope cannot modify the rest of the home folder, and the
//! strict scope also removes network access. A sandbox that cannot be started
//! is reported instead of silently falling back to an unsandboxed command.

use std::process::Command;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SandboxMode {
    /// Existing behaviour: approvals and workspace path checks only.
    #[default]
    Off,
    /// Read-only host filesystem, workspace mounted read-write, network shared.
    Workspace,
    /// Minimal read-only system view, workspace mounted read-write, no network.
    Strict,
}

impl SandboxMode {
    pub fn parse(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "workspace" => Self::Workspace,
            "strict" => Self::Strict,
            _ => Self::Off,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Workspace => "workspace",
            Self::Strict => "strict",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Workspace => "Workspace only",
            Self::Strict => "Strict (no network)",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SandboxStatus {
    pub available: bool,
    pub backend: String,
    pub version: Option<String>,
    pub reason: String,
}

#[tauri::command]
pub async fn get_sandbox_status() -> SandboxStatus {
    tauri::async_runtime::spawn_blocking(detect)
        .await
        .unwrap_or_else(|error| SandboxStatus {
            available: false,
            backend: "none".into(),
            version: None,
            reason: format!("Sandbox detection failed: {error}"),
        })
}

/// Detect bubblewrap without launching an engine or touching the workspace.
/// The result is intentionally cheap enough for the Settings panel to poll.
pub fn detect() -> SandboxStatus {
    #[cfg(not(target_os = "linux"))]
    {
        SandboxStatus {
            available: false,
            backend: "none".into(),
            version: None,
            reason: "The OS sandbox is currently Linux-only. File tools still stay inside the workspace.".into(),
        }
    }

    #[cfg(target_os = "linux")]
    {
        match Command::new("bwrap").arg("--version").output() {
            Ok(output) if output.status.success() => {
                let stdout = String::from_utf8_lossy(&output.stdout);
                let version = stdout
                    .lines()
                    .next()
                    .map(str::trim)
                    .filter(|line| !line.is_empty())
                    .map(str::to_string);
                SandboxStatus {
                    available: true,
                    backend: "bubblewrap".into(),
                    version,
                    reason: "Bubblewrap is installed. Shell commands can be isolated from the rest of the home folder and, in strict mode, from the network.".into(),
                }
            }
            Ok(output) => {
                let stderr = String::from_utf8_lossy(&output.stderr);
                SandboxStatus {
                    available: false,
                    backend: "none".into(),
                    version: None,
                    reason: format!(
                        "bubblewrap is installed but could not start: {}",
                        stderr.trim()
                    ),
                }
            }
            Err(_) => SandboxStatus {
                available: false,
                backend: "none".into(),
                version: None,
                reason: "Install bubblewrap to enable the sandbox (for example: sudo apt install bubblewrap).".into(),
            },
        }
    }
}

/// Build the shell command for the requested scope. The returned process is
/// ready to spawn; callers own process-group and timeout handling.
pub fn shell_command(
    mode: SandboxMode,
    cwd: &std::path::Path,
    command: &str,
) -> Result<Command, String> {
    if mode == SandboxMode::Off {
        let mut process = Command::new(if cfg!(windows) { "cmd" } else { "sh" });
        if cfg!(windows) {
            process.args(["/C", command]);
        } else {
            process.args(["-c", command]);
        }
        process.current_dir(cwd);
        return Ok(process);
    }

    #[cfg(not(target_os = "linux"))]
    {
        let _ = cwd;
        let _ = command;
        Err("The OS sandbox is currently Linux-only. Set Agent shell sandbox to Off or use approvals.".into())
    }

    #[cfg(target_os = "linux")]
    {
        let status = detect();
        if !status.available {
            return Err(format!(
                "The agent shell sandbox is set to {}, but it is unavailable. {}",
                mode.label(),
                status.reason
            ));
        }
        let cwd = cwd
            .canonicalize()
            .map_err(|error| format!("Could not resolve the workspace for the sandbox: {error}"))?;
        let mut process = Command::new("bwrap");
        for argument in bwrap_args(mode, &cwd) {
            process.arg(argument);
        }
        process
            .arg("/bin/sh")
            .arg("-c")
            .arg(command)
            .current_dir(&cwd);
        Ok(process)
    }
}

/// Arguments are separated from `shell_command` so they can be tested without
/// requiring bubblewrap on the build machine.
#[cfg(target_os = "linux")]
pub fn bwrap_args(mode: SandboxMode, cwd: &std::path::Path) -> Vec<String> {
    let mut arguments = vec![
        "--die-with-parent".into(),
        "--new-session".into(),
        "--unshare-pid".into(),
        "--unshare-ipc".into(),
        "--unshare-uts".into(),
        "--cap-drop".into(),
        "ALL".into(),
    ];

    match mode {
        SandboxMode::Workspace => {
            // Everything outside the workspace is readable but not writable.
            // This protects writes, not secrets: use strict mode to hide the
            // rest of the home folder from the model's shell commands.
            arguments.extend(["--ro-bind", "/", "/"].map(str::to_string));
        }
        SandboxMode::Strict => {
            // Do not expose the rest of the home folder. Commands still get
            // the usual system directories and a fresh workspace.
            for path in [
                "/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/etc", "/opt", "/nix",
            ] {
                if std::path::Path::new(path).exists() {
                    arguments.extend([
                        "--ro-bind".to_string(),
                        path.to_string(),
                        path.to_string(),
                    ]);
                }
            }
            arguments.extend([
                "--clearenv".into(),
                "--setenv".into(),
                "PATH".into(),
                "/usr/local/bin:/usr/bin:/bin".into(),
                "--setenv".into(),
                "HOME".into(),
                "/workspace".into(),
                "--setenv".into(),
                "TMPDIR".into(),
                "/tmp".into(),
                "--unshare-net".into(),
            ]);
        }
        SandboxMode::Off => {}
    }

    // Mount /dev and /proc after the base, so a read-only root does not hide
    // them. /tmp is a private tmpfs in both sandboxed modes.
    arguments.extend([
        "--dev".into(),
        "/dev".into(),
        "--proc".into(),
        "/proc".into(),
        "--tmpfs".into(),
        "/tmp".into(),
        "--tmpfs".into(),
        "/workspace".into(),
    ]);

    let workspace = cwd.to_string_lossy().to_string();
    arguments.extend([
        "--bind".into(),
        workspace,
        "/workspace".into(),
        "--chdir".into(),
        "/workspace".into(),
    ]);
    arguments
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_three_modes_and_defaults_to_off() {
        assert_eq!(SandboxMode::parse("workspace"), SandboxMode::Workspace);
        assert_eq!(SandboxMode::parse("STRICT"), SandboxMode::Strict);
        assert_eq!(SandboxMode::parse("off"), SandboxMode::Off);
        assert_eq!(SandboxMode::parse("something else"), SandboxMode::Off);
    }

    #[test]
    fn off_command_keeps_the_existing_shell_contract() {
        let command = shell_command(SandboxMode::Off, std::path::Path::new("/tmp"), "printf ok")
            .expect("off command");
        #[cfg(unix)]
        {
            let debug = format!("{command:?}");
            assert!(debug.contains("sh"));
            assert!(debug.contains("printf ok"));
        }
        #[cfg(windows)]
        {
            let debug = format!("{command:?}");
            assert!(debug.contains("cmd"));
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn workspace_args_keep_network_and_mount_the_workspace_read_write() {
        let args = bwrap_args(SandboxMode::Workspace, std::path::Path::new("/home/chris/project"));
        assert!(args
            .windows(2)
            .any(|pair| pair[0] == "--bind" && pair[1] == "/home/chris/project"));
        assert!(args
            .windows(2)
            .any(|pair| pair[0] == "--chdir" && pair[1] == "/workspace"));
        assert!(!args.iter().any(|arg| arg == "--unshare-net"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn strict_args_remove_network_and_hide_the_host_home() {
        let args = bwrap_args(SandboxMode::Strict, std::path::Path::new("/home/chris/project"));
        assert!(args.iter().any(|arg| arg == "--unshare-net"));
        assert!(args
            .windows(3)
            .any(|triple| triple[0] == "--setenv" && triple[1] == "HOME" && triple[2] == "/workspace"));
        assert!(args.iter().any(|arg| arg == "--clearenv"));
        assert!(!args.iter().any(|arg| arg == "/home/chris"));
    }
}
