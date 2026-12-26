//! Lightweight, workspace-scoped Git integration.
//!
//! Every command here shells out to the host's own `git` binary. The module
//! links no Git library, so the AppImage keeps its Ubuntu 22.04 glibc baseline
//! and the release build stays small.
//!
//! Missing Git, or a folder that is not inside a work tree, is a normal state
//! and not an error: the status report says `git_available: false` or
//! `is_repo: false`, and the UI hides the drawer. Every mutating command runs
//! inside the canonicalised workspace root after the same path checks the agent
//! sandbox uses, and a fixed allow-list refuses history-rewriting flags. Git's
//! own refusal message is passed through when uncommitted work would be
//! overwritten, so nothing is discarded silently.

use std::{
    io::Read,
    path::{Component, Path, PathBuf},
    process::Stdio,
    sync::Arc,
    time::Duration,
};

use serde::{Deserialize, Serialize};
use tauri::State;
use tokio::process::Command;

use crate::{
    engine::EngineStatus,
    engines::{remote, EngineKind, EngineSupervisor},
    error::{AppError, AppResult},
};

/// Long enough for a large `git add`, short enough that a hung credential
/// helper cannot leave the drawer spinning forever.
const GIT_TIMEOUT: Duration = Duration::from_secs(30);
const GIT_PROBE_TIMEOUT: Duration = Duration::from_secs(5);
/// A diff above this size is cut before it crosses the IPC boundary, so a
/// 200 MB generated file cannot freeze the webview.
const MAX_DIFF_BYTES: usize = 512 * 1024;
const MAX_COMMIT_MESSAGE_CHARS: usize = 10_000;
const MAX_LOG_LIMIT: u32 = 200;
const DEFAULT_LOG_LIMIT: u32 = 15;
const COMMIT_MESSAGE_MAX_TOKENS: u32 = 96;
/// A commit draft only needs the shape of the change, not every hunk.
const MAX_DIFF_FOR_MODEL_CHARS: usize = 24_000;
const LOG_FORMAT: &str = "%h%x1f%s%x1f%an%x1f%ar";

/// The only Git subcommands this module may run. `push`, `clean`, `rebase`,
/// `init`, `config` and friends are absent on purpose, so a future caller
/// cannot reach them. Tests create their fixture repository outside this guard.
const ALLOWED_SUBCOMMANDS: [&str; 12] = [
    "add",
    "branch",
    "checkout",
    "commit",
    "diff",
    "log",
    "reset",
    "restore",
    "rev-parse",
    "rm",
    "show",
    "status",
];

/// Flags that rewrite or discard work for any subcommand.
const GLOBAL_BLOCKED_FLAGS: [&str; 4] = ["--force", "-f", "--force-with-lease", "--mirror"];

/// Extra flags that would discard work for one subcommand. `git commit -m`
/// keeps its message flag because the value is text, not an option.
fn blocked_flags_for(subcommand: &str) -> &'static [&'static str] {
    match subcommand {
        "checkout" => &["-B", "--orphan", "-m", "--merge", "-p", "--patch"],
        "reset" => &["--hard", "--keep", "--merge", "-p", "--patch"],
        "branch" => &["-D", "-d", "--delete", "-m", "--move"],
        "rm" => &["-f", "--force", "--sparse"],
        _ => &[],
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitFileChange {
    /// Repository-relative path with forward slashes.
    pub path: String,
    /// Porcelain status code: `M`, `A`, `D`, `R`, `C`, `T` or `U`.
    pub status: String,
    /// The previous path of a rename or copy.
    pub original_path: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitCommitSummary {
    pub hash: String,
    pub subject: String,
    pub author: String,
    /// Git's own relative wording, e.g. "2 hours ago".
    pub relative_date: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitStatusReport {
    pub git_available: bool,
    pub is_repo: bool,
    pub branch: Option<String>,
    pub ahead: u32,
    pub behind: u32,
    pub staged: Vec<GitFileChange>,
    pub unstaged: Vec<GitFileChange>,
    pub untracked: Vec<String>,
    pub last_commit: Option<GitCommitSummary>,
    /// The pinned workspace is below the repository root, so a commit covers
    /// files outside it.
    pub is_subfolder: bool,
}

/// One read for the Review tab: the staged and unstaged workspace diffs plus an
/// all-added diff for every untracked file.
#[derive(Debug, Default, Serialize)]
pub struct GitReviewDiff {
    pub staged: String,
    pub unstaged: String,
    pub untracked: String,
    /// Untracked paths that could not be read.
    pub skipped: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitBranchList {
    /// HEAD is on a commit, not a branch.
    pub detached: bool,
    pub branches: Vec<String>,
}

struct GitOutput {
    stdout: String,
    stderr: String,
    success: bool,
}

fn git_missing() -> AppError {
    AppError::message(
        "Git is not installed on this computer. Install Git, then open this drawer again.",
    )
}

fn not_a_repo() -> AppError {
    AppError::message(
        "This folder is not inside a Git repository. Run `git init` in the workspace first.",
    )
}

fn base_command(root: &Path, args: &[String]) -> Command {
    let mut command = Command::new("git");
    command
        .current_dir(root)
        .args(args)
        // Never wait for a credential prompt: the UI has no terminal to answer
        // one, and a token must never be typed into a hidden helper.
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_ASKPASS", "")
        .env("GCM_INTERACTIVE", "never")
        // No pager means the pipe always closes by itself.
        .env("GIT_PAGER", "cat")
        // A `color.ui = always` in the user's config would inject escape codes
        // into parsed output, so force it off for every child. Status paths
        // stay relative to the folder the command runs in, so a global
        // `status.relativePaths = false` cannot make them unusable.
        .env("GIT_CONFIG_COUNT", "2")
        .env("GIT_CONFIG_KEY_0", "color.ui")
        .env("GIT_CONFIG_VALUE_0", "never")
        .env("GIT_CONFIG_KEY_1", "status.relativePaths")
        .env("GIT_CONFIG_VALUE_1", "true")
        .env("LC_ALL", "C")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    command
}

/// `scheme://user:secret@host` userinfo is dropped before any Git text reaches
/// the webview or the log file.
fn redact_credentials(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("://") {
        let after = &rest[start + 3..];
        let end = after
            .find(char::is_whitespace)
            .unwrap_or(after.len());
        let segment = &after[..end];
        output.push_str(&rest[..start + 3]);
        match segment.find('@') {
            Some(at) => output.push_str(&segment[at + 1..]),
            None => output.push_str(segment),
        }
        rest = &after[end..];
    }
    output.push_str(rest);
    output
}

fn ensure_allowed_invocation(args: &[String]) -> AppResult<()> {
    let Some(subcommand) = args.first() else {
        return Err(AppError::message("A Git subcommand is required."));
    };
    if !ALLOWED_SUBCOMMANDS.contains(&subcommand.as_str()) {
        return Err(AppError::message(format!(
            "Git subcommand \"{subcommand}\" is not available in MikroTitan."
        )));
    }
    let extra = blocked_flags_for(subcommand);
    // `git rm` may only drop an index entry; a plain `git rm` deletes the file.
    if subcommand == "rm" && !args.iter().any(|argument| argument == "--cached") {
        return Err(AppError::message(
            "Only `git rm --cached` is available in MikroTitan.",
        ));
    }
    // `-m` takes the commit message as its value, so a message that happens to
    // be "-f" is text, not a flag. Every other subcommand keeps its own `-m`
    // blocked (`checkout -m` and `branch -m` are handled above).
    let commit_message = subcommand == "commit";
    let mut skip_value = false;
    for argument in args.iter().skip(1) {
        // Everything after `--` is a path, even when it looks like a flag.
        if argument == "--" {
            break;
        }
        if skip_value {
            skip_value = false;
            continue;
        }
        if commit_message && argument == "-m" {
            skip_value = true;
            continue;
        }
        if GLOBAL_BLOCKED_FLAGS.contains(&argument.as_str())
            || extra.contains(&argument.as_str())
        {
            return Err(AppError::message(format!(
                "Git flag \"{argument}\" is blocked: it can discard work without a confirmation."
            )));
        }
    }
    Ok(())
}

async fn run_git(root: &Path, args: Vec<String>) -> AppResult<GitOutput> {
    ensure_allowed_invocation(&args)?;
    let output = tokio::time::timeout(GIT_TIMEOUT, base_command(root, &args).output())
        .await
        .map_err(|_| AppError::message("Git did not answer within 30 seconds."))?
        .map_err(|error| match error.kind() {
            std::io::ErrorKind::NotFound => git_missing(),
            _ => AppError::message(format!("Git could not start: {error}")),
        })?;
    Ok(GitOutput {
        stdout: redact_credentials(&String::from_utf8_lossy(&output.stdout)),
        stderr: redact_credentials(&String::from_utf8_lossy(&output.stderr)),
        success: output.status.success(),
    })
}

const HOOK_REASON: &str = "A Git hook rejected this commit. Fix what the hook reports, or run git commit in a terminal to see its output.";
const SIGNING_REASON: &str = "This repository signs commits with GPG, and the signature failed. Unlock your key or turn off commit signing, then try again.";

/// A short reason when a hook, signing or setup rejected a commit. Their raw
/// output is long and usually names files the drawer cannot act on.
fn commit_failure_reason(text: &str) -> Option<&'static str> {
    let text = text.to_lowercase();
    if text.contains("gpg failed to sign")
        || text.contains("signing failed")
        || text.contains("secret key not available")
        || text.contains("no secret key")
        || text.contains("inappropriate ioctl for device")
    {
        return Some(SIGNING_REASON);
    }
    if text.contains("hook declined")
        || text.contains("pre-commit hook")
        || text.contains("prepare-commit-msg")
        || text.contains("commit-msg hook")
        || text.contains(".git/hooks/")
        || text.contains("husky")
    {
        return Some(HOOK_REASON);
    }
    if text.contains("unable to auto-detect email") || text.contains("tell me who you are") {
        return Some(
            "Git does not know your name or email. Set user.name and user.email, then try again.",
        );
    }
    if text.contains("nothing to commit") || text.contains("no changes added to commit") {
        return Some("There is nothing staged to commit. Stage a file first.");
    }
    None
}

/// A custom hook can exit without printing its name, so a failed commit also
/// checks whether the repository has a hook that could have blocked it.
async fn has_commit_hook(root: &Path) -> bool {
    let Ok(output) = run_git(
        root,
        vec![
            "rev-parse".to_string(),
            "--git-path".into(),
            "hooks".into(),
        ],
    )
    .await
    else {
        return false;
    };
    let path = output.stdout.trim();
    if !output.success || path.is_empty() {
        return false;
    }
    let hooks = root.join(path);
    ["pre-commit", "commit-msg", "prepare-commit-msg"]
        .iter()
        .any(|name| hooks.join(name).is_file())
}

fn git_failure(action: &str, output: &GitOutput) -> String {
    let source = if output.stderr.trim().is_empty() {
        &output.stdout
    } else {
        &output.stderr
    };
    let detail = source
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .take(3)
        .collect::<Vec<_>>()
        .join(" ");
    if detail.is_empty() {
        format!("Git could not {action}.")
    } else {
        format!("Git could not {action}: {detail}")
    }
}

async fn run_git_expect(root: &Path, args: Vec<String>, action: &str) -> AppResult<()> {
    let output = run_git(root, args).await?;
    if output.success {
        return Ok(());
    }
    Err(AppError::message(git_failure(action, &output)))
}

/// Canonicalise the workspace exactly like `agent_validate_workspace` does, so
/// a pinned chat folder is the only place Git may run.
fn resolve_workspace(raw: &str) -> AppResult<PathBuf> {
    match crate::agent::prepare_workspace(raw) {
        Ok(Some(path)) => Ok(path),
        Ok(None) => Err(AppError::message(
            "Choose a workspace folder before using Git.",
        )),
        Err(error) => Err(AppError::message(error)),
    }
}

/// Resolve one repository-relative path and refuse anything that leaves the
/// workspace root, including a symlink that points outside it. A path that does
/// not exist yet is resolved through its nearest existing parent, so a symlinked
/// directory cannot carry the name past the root.
fn resolve_repo_path(root: &Path, raw: &str) -> AppResult<PathBuf> {
    let raw = raw.trim();
    if raw.is_empty() {
        return Err(AppError::message("A file path is required."));
    }
    let relative = Path::new(raw);
    if relative.is_absolute() {
        return Err(AppError::message(format!(
            "Path \"{raw}\" is absolute. Use a path inside the workspace."
        )));
    }
    let mut cleaned = PathBuf::new();
    for component in relative.components() {
        match component {
            Component::Normal(value) => cleaned.push(value),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(AppError::message(format!(
                    "Path \"{raw}\" leaves the workspace root."
                )))
            }
        }
    }
    if cleaned.as_os_str().is_empty() {
        return Err(AppError::message("A file path is required."));
    }
    let joined = root.join(&cleaned);
    let mut ancestor = joined.as_path();
    loop {
        match std::fs::symlink_metadata(ancestor) {
            Ok(_) => {
                let canonical = std::fs::canonicalize(ancestor).map_err(|error| {
                    AppError::message(format!(
                        "Could not resolve {}: {error}",
                        ancestor.display()
                    ))
                })?;
                if canonical != root && !canonical.starts_with(root) {
                    return Err(AppError::message(format!(
                        "Path \"{raw}\" resolves outside the workspace root."
                    )));
                }
                return Ok(cleaned);
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                ancestor = ancestor.parent().ok_or_else(|| {
                    AppError::message(format!(
                        "Could not resolve a parent for {}",
                        joined.display()
                    ))
                })?;
            }
            Err(error) => {
                return Err(AppError::message(format!(
                    "Could not resolve {}: {error}",
                    ancestor.display()
                )))
            }
        }
    }
}

/// A repository-relative path in Git's own spelling: forward slashes and no
/// leading separator.
fn path_string(path: &Path) -> String {
    path.components()
        .map(|component| component.as_os_str().to_string_lossy().to_string())
        .collect::<Vec<_>>()
        .join("/")
}

fn repo_relative(root: &Path, raw: &str) -> AppResult<String> {
    Ok(path_string(&resolve_repo_path(root, raw)?))
}

fn validate_paths(root: &Path, paths: &[String]) -> AppResult<Vec<String>> {
    if paths.is_empty() {
        return Err(AppError::message("Choose at least one file."));
    }
    paths
        .iter()
        .map(|path| repo_relative(root, path))
        .collect()
}

fn cap_diff(mut text: String) -> String {
    if text.len() <= MAX_DIFF_BYTES {
        return text;
    }
    let mut end = MAX_DIFF_BYTES;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text.truncate(end);
    text.push_str("\n… diff truncated at 512 KiB. Open the file in your editor to see the rest.\n");
    text
}

fn truncate_for_model(text: &str) -> String {
    if text.chars().count() <= MAX_DIFF_FOR_MODEL_CHARS {
        return text.to_string();
    }
    text.chars().take(MAX_DIFF_FOR_MODEL_CHARS).collect()
}

fn unescape_c_quoted(raw: &str) -> String {
    let mut bytes: Vec<u8> = Vec::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(character) = chars.next() {
        if character != '\\' {
            let mut buffer = [0u8; 4];
            bytes.extend_from_slice(character.encode_utf8(&mut buffer).as_bytes());
            continue;
        }
        match chars.next() {
            Some('t') => bytes.push(b'\t'),
            Some('n') => bytes.push(b'\n'),
            Some('r') => bytes.push(b'\r'),
            Some('\\') => bytes.push(b'\\'),
            Some('"') => bytes.push(b'"'),
            Some(first @ '0'..='7') => {
                let mut value = first.to_digit(8).unwrap_or(0);
                for _ in 0..2 {
                    match chars.peek().and_then(|next| next.to_digit(8)) {
                        Some(digit) => {
                            chars.next();
                            value = value * 8 + digit;
                        }
                        None => break,
                    }
                }
                bytes.push(value as u8);
            }
            Some(other) => {
                let mut buffer = [0u8; 4];
                bytes.extend_from_slice(other.encode_utf8(&mut buffer).as_bytes());
            }
            None => bytes.push(b'\\'),
        }
    }
    String::from_utf8_lossy(&bytes).to_string()
}

/// Undo Git's C-style quoting. A path may begin or end with a space, so this
/// never trims the value.
fn unquote_path(raw: &str) -> String {
    if raw.len() >= 2 && raw.starts_with('"') && raw.ends_with('"') {
        unescape_c_quoted(&raw[1..raw.len() - 1])
    } else {
        raw.to_string()
    }
}

fn push_change(report: &mut GitStatusReport, code: &str, path: String, original: Option<String>) {
    let mut chars = code.chars();
    let index = chars.next().unwrap_or('.');
    let worktree = chars.next().unwrap_or('.');
    if index != '.' && index != ' ' {
        report.staged.push(GitFileChange {
            path: path.clone(),
            status: index.to_string(),
            original_path: original.clone(),
        });
    }
    if worktree != '.' && worktree != ' ' {
        report.unstaged.push(GitFileChange {
            path,
            status: worktree.to_string(),
            original_path: original,
        });
    }
}

/// Parse `git status --porcelain=v2 --branch`. Field layouts are the porcelain
/// v2 ones; a path Git quoted with C escapes is unquoted so the UI gets the
/// real name.
fn parse_status_output(output: &str) -> GitStatusReport {
    let mut report = GitStatusReport {
        git_available: true,
        is_repo: true,
        ..GitStatusReport::default()
    };
    for line in output.lines() {
        if line.is_empty() {
            continue;
        }
        if let Some(header) = line.strip_prefix("# ") {
            if let Some(value) = header.strip_prefix("branch.head ") {
                let value = unquote_path(value.trim());
                if value != "(detached)" {
                    report.branch = Some(value);
                }
            } else if let Some(value) = header.strip_prefix("branch.ab ") {
                for token in value.split_whitespace() {
                    match token.chars().next() {
                        Some('+') => report.ahead = token[1..].parse().unwrap_or(0),
                        Some('-') => report.behind = token[1..].parse().unwrap_or(0),
                        _ => {}
                    }
                }
            }
            continue;
        }
        let mut split = line.splitn(2, ' ');
        let kind = split.next().unwrap_or_default();
        // Only the one separator space is removed: a file name may start with
        // a space itself.
        let rest = split.next().unwrap_or_default();
        match kind {
            "1" => {
                let fields: Vec<&str> = rest.splitn(8, ' ').collect();
                if fields.len() == 8 {
                    push_change(&mut report, fields[0], unquote_path(fields[7]), None);
                }
            }
            "2" => {
                let fields: Vec<&str> = rest.splitn(9, ' ').collect();
                if fields.len() == 9 {
                    let tail = fields[8];
                    let (path, original) = match tail.split_once('\t') {
                        Some((path, original)) => (unquote_path(path), Some(unquote_path(original))),
                        None => (unquote_path(tail), None),
                    };
                    push_change(&mut report, fields[0], path, original);
                }
            }
            "u" => {
                let fields: Vec<&str> = rest.splitn(10, ' ').collect();
                if fields.len() == 10 {
                    report.unstaged.push(GitFileChange {
                        path: unquote_path(fields[9]),
                        status: "U".into(),
                        original_path: None,
                    });
                }
            }
            "?" => {
                let path = unquote_path(rest);
                if !path.is_empty() {
                    report.untracked.push(path);
                }
            }
            _ => {}
        }
    }
    report
}

fn parse_commit_lines(output: &str) -> Vec<GitCommitSummary> {
    output
        .lines()
        .filter_map(|line| {
            let mut fields = line.splitn(4, '\u{1f}');
            let hash = fields.next()?.trim().to_string();
            let subject = fields.next().unwrap_or_default().trim().to_string();
            let author = fields.next().unwrap_or_default().trim().to_string();
            let relative_date = fields.next().unwrap_or_default().trim().to_string();
            if hash.is_empty() {
                return None;
            }
            Some(GitCommitSummary {
                hash,
                subject,
                author,
                relative_date,
            })
        })
        .collect()
}

fn is_commit_hash(value: &str) -> bool {
    (4..=40).contains(&value.len()) && value.chars().all(|character| character.is_ascii_hexdigit())
}

fn validate_branch_name(raw: &str) -> AppResult<String> {
    let name = raw.trim();
    if name.is_empty() {
        return Err(AppError::message("Enter a branch name."));
    }
    if name.len() > 200 {
        return Err(AppError::message("That branch name is too long."));
    }
    let invalid = name.starts_with('-')
        || name.starts_with('.')
        || name.ends_with('.')
        || name.ends_with(".lock")
        || name.contains("..")
        || name.contains("@{")
        || name.contains("//")
        || name.chars().any(|character| {
            character.is_control()
                || character.is_whitespace()
                || matches!(character, '~' | '^' | ':' | '?' | '*' | '[' | '\\' | '\x7f')
        });
    if invalid {
        return Err(AppError::message(format!(
            "\"{name}\" is not a valid branch name."
        )));
    }
    Ok(name.to_string())
}

fn clean_commit_subject(raw: &str) -> String {
    let line = raw
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty() && !line.starts_with("```"))
        .unwrap_or_default();
    let trimmed = line
        .trim_start_matches(|character: char| {
            matches!(character, '-' | '*' | '`' | '"' | '\'' | '#' | ' ')
        })
        .trim_end_matches(|character: char| matches!(character, '`' | '"' | '\'' | ' '))
        .trim_end_matches('.')
        .trim();
    trimmed
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(100)
        .collect()
}

async fn git_available(root: &Path) -> bool {
    matches!(
        tokio::time::timeout(
            GIT_PROBE_TIMEOUT,
            base_command(root, &["--version".to_string()]).output()
        )
        .await,
        Ok(Ok(output)) if output.status.success()
    )
}

async fn is_work_tree(root: &Path) -> bool {
    match run_git(
        root,
        vec!["rev-parse".to_string(), "--is-inside-work-tree".into()],
    )
    .await
    {
        Ok(output) => output.success && output.stdout.trim() == "true",
        Err(_) => false,
    }
}

/// A pinned subfolder still commits the whole repository index, so the drawer
/// needs to know when the workspace sits below the work tree root.
async fn is_subdirectory(root: &Path) -> bool {
    let Ok(output) = run_git(
        root,
        vec!["rev-parse".to_string(), "--show-toplevel".into()],
    )
    .await
    else {
        return false;
    };
    if !output.success {
        return false;
    }
    let raw = PathBuf::from(output.stdout.trim());
    std::fs::canonicalize(&raw).unwrap_or(raw) != root
}

/// The paths Git lists as untracked under one repository-relative path.
async fn untracked_entries(root: &Path, relative: &str) -> AppResult<Vec<String>> {
    let output = run_git(
        root,
        vec![
            "status".to_string(),
            "--porcelain=v2".into(),
            "--untracked-files=all".into(),
            "--".into(),
            relative.to_string(),
        ],
    )
    .await?;
    if !output.success {
        return Err(AppError::message(git_failure(
            "read that file's status",
            &output,
        )));
    }
    Ok(parse_status_output(&output.stdout).untracked)
}

/// `Ok(None)` means "no Git, or no repository": a clean state, not an error.
async fn repo_root(workspace_path: &str) -> AppResult<Option<PathBuf>> {
    let root = resolve_workspace(workspace_path)?;
    if !git_available(&root).await {
        return Ok(None);
    }
    if !is_work_tree(&root).await {
        return Ok(None);
    }
    Ok(Some(root))
}

async fn require_repo(workspace_path: &str) -> AppResult<PathBuf> {
    if let Some(root) = repo_root(workspace_path).await? {
        return Ok(root);
    }
    // The probe above already finished; this extra read only runs on the error
    // path, and it keeps "Git is missing" separate from "not a repository".
    let root = resolve_workspace(workspace_path)?;
    Err(if git_available(&root).await {
        not_a_repo()
    } else {
        git_missing()
    })
}

async fn last_commit_summary(root: &Path) -> Option<GitCommitSummary> {
    let output = run_git(
        root,
        vec![
            "log".to_string(),
            "-n".into(),
            "1".into(),
            "--no-color".into(),
            // A signed commit would otherwise print its signature first and
            // break the field parse.
            "--no-show-signature".into(),
            format!("--pretty=format:{LOG_FORMAT}"),
        ],
    )
    .await
    .ok()?;
    if !output.success {
        return None;
    }
    parse_commit_lines(&output.stdout).into_iter().next()
}

pub async fn status_report(workspace_path: &str) -> AppResult<GitStatusReport> {
    let root = resolve_workspace(workspace_path)?;
    if !git_available(&root).await {
        return Ok(GitStatusReport::default());
    }
    if !is_work_tree(&root).await {
        return Ok(GitStatusReport {
            git_available: true,
            ..GitStatusReport::default()
        });
    }
    // The pathspec keeps a pinned subfolder from reporting edits above it, and
    // `-uall` lists the files inside a new folder instead of `dir/`, so every
    // row is a path this workspace can stage or delete.
    let output = run_git(
        &root,
        vec![
            "status".to_string(),
            "--porcelain=v2".into(),
            "--branch".into(),
            "--untracked-files=all".into(),
            "--".into(),
            ".".into(),
        ],
    )
    .await?;
    if !output.success {
        return Err(AppError::message(git_failure(
            "read the working tree",
            &output,
        )));
    }
    let mut report = parse_status_output(&output.stdout);
    report.last_commit = last_commit_summary(&root).await;
    report.is_subfolder = is_subdirectory(&root).await;
    Ok(report)
}

pub async fn diff_report(
    workspace_path: &str,
    file_path: Option<String>,
    staged: bool,
) -> AppResult<String> {
    let Some(root) = repo_root(workspace_path).await? else {
        return Ok(String::new());
    };
    let requested = file_path
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(|path| repo_relative(&root, path))
        .transpose()?;
    let mut args = vec![
        "diff".to_string(),
        "--no-color".into(),
        "--no-ext-diff".into(),
    ];
    if staged {
        args.push("--cached".into());
    }
    args.push("--".into());
    if let Some(path) = requested.as_deref() {
        args.push(path.to_string());
    }
    let output = run_git(&root, args).await?;
    if !output.success {
        return Err(AppError::message(git_failure("show the diff", &output)));
    }
    // `git diff` prints nothing for a file that is not in the index yet, so
    // build the all-added diff the viewer expects from the file itself.
    if !staged && output.stdout.trim().is_empty() {
        if let Some(path) = requested.as_deref() {
            if untracked_entries(&root, path)
                .await?
                .iter()
                .any(|entry| entry == path)
            {
                return untracked_file_diff(&root, path);
            }
        }
    }
    Ok(cap_diff(output.stdout))
}

/// A `new file` diff for an untracked path, read from the working tree and
/// bounded like every other diff. Only the needed bytes are read, so a huge
/// file never lands in memory.
fn untracked_file_diff(root: &Path, relative: &str) -> AppResult<String> {
    let target = root.join(relative);
    let file = std::fs::File::open(&target).map_err(|error| {
        AppError::message(format!("Could not read {relative}: {error}"))
    })?;
    let mut bytes = Vec::new();
    file.take(MAX_DIFF_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| {
            AppError::message(format!("Could not read {relative}: {error}"))
        })?;
    let truncated = bytes.len() > MAX_DIFF_BYTES;
    bytes.truncate(MAX_DIFF_BYTES);
    if bytes.contains(&0) {
        return Ok(format!(
            "Binary files /dev/null and b/{relative} differ\n"
        ));
    }
    let text = String::from_utf8_lossy(&bytes).replace("\r\n", "\n");
    let body = text.strip_suffix('\n').unwrap_or(&text);
    let mut diff = format!(
        "diff --git a/{relative} b/{relative}\nnew file mode 100644\n--- /dev/null\n+++ b/{relative}\n"
    );
    if !body.is_empty() {
        let lines: Vec<&str> = body.split('\n').collect();
        diff.push_str(&format!("@@ -0,0 +1,{} @@\n", lines.len()));
        for line in lines {
            diff.push('+');
            diff.push_str(line);
            diff.push('\n');
        }
    }
    if truncated {
        diff.push_str("\nFile truncated at 512 KiB.\n");
    }
    Ok(cap_diff(diff))
}

/// The staged or unstaged diff of the whole workspace, limited to its folder.
async fn review_workspace_diff(root: &Path, staged: bool) -> AppResult<String> {
    let mut args = vec![
        "diff".to_string(),
        "--no-color".into(),
        "--no-ext-diff".into(),
    ];
    if staged {
        args.push("--cached".into());
    }
    args.extend(["--".to_string(), ".".to_string()]);
    let output = run_git(root, args).await?;
    if !output.success {
        return Err(AppError::message(git_failure("show the diff", &output)));
    }
    Ok(cap_diff(output.stdout))
}

/// One read for the Review tab. It lists untracked files once and then builds
/// each all-added diff from the working tree, so the number of Git processes
/// does not grow with the number of new files.
pub async fn review_diff(workspace_path: &str) -> AppResult<GitReviewDiff> {
    let Some(root) = repo_root(workspace_path).await? else {
        return Ok(GitReviewDiff::default());
    };
    let staged = review_workspace_diff(&root, true).await?;
    let unstaged = review_workspace_diff(&root, false).await?;
    let mut untracked = String::new();
    let mut skipped = 0usize;
    let mut truncated = false;
    for path in untracked_entries(&root, ".").await? {
        if untracked.len() >= MAX_DIFF_BYTES {
            truncated = true;
            break;
        }
        match untracked_file_diff(&root, &path) {
            Ok(diff) => {
                if diff.trim().is_empty() {
                    continue;
                }
                if !untracked.is_empty() {
                    untracked.push('\n');
                }
                untracked.push_str(&diff);
            }
            Err(_) => skipped += 1,
        }
    }
    if truncated {
        untracked.push_str("\nReview truncated at 512 KiB.\n");
    }
    Ok(GitReviewDiff {
        staged,
        unstaged,
        untracked,
        skipped,
    })
}

pub async fn show_commit(workspace_path: &str, hash: &str) -> AppResult<String> {
    let Some(root) = repo_root(workspace_path).await? else {
        return Ok(String::new());
    };
    let hash = hash.trim();
    if !is_commit_hash(hash) {
        return Err(AppError::message("That is not a commit hash."));
    }
    let output = run_git(
        &root,
        vec![
            "show".to_string(),
            "--no-color".into(),
            "--no-show-signature".into(),
            "--stat".into(),
            "--patch".into(),
            "--format=medium".into(),
            hash.to_string(),
        ],
    )
    .await?;
    if !output.success {
        return Err(AppError::message(git_failure("open that commit", &output)));
    }
    Ok(cap_diff(output.stdout))
}

pub async fn stage_files(workspace_path: &str, paths: Vec<String>) -> AppResult<()> {
    let root = require_repo(workspace_path).await?;
    let relative = validate_paths(&root, &paths)?;
    let mut args = vec!["add".to_string(), "--".into()];
    args.extend(relative);
    run_git_expect(&root, args, "stage those files").await
}

pub async fn unstage_files(workspace_path: &str, paths: Vec<String>) -> AppResult<()> {
    let root = require_repo(workspace_path).await?;
    let relative = validate_paths(&root, &paths)?;
    let mut args = vec!["reset".to_string(), "HEAD".into(), "--".into()];
    args.extend(relative.clone());
    let output = run_git(&root, args).await?;
    if output.success {
        return Ok(());
    }
    // A repository with no first commit has no HEAD to reset against. Dropping
    // the index entry is the same result without touching the working tree.
    let no_head = output.stderr.contains("ambiguous argument")
        || output.stderr.contains("unknown revision")
        || output.stderr.contains("does not have any commits yet")
        || output.stdout.contains("does not have any commits yet");
    if !no_head {
        return Err(AppError::message(git_failure(
            "unstage those files",
            &output,
        )));
    }
    let mut fallback = vec![
        "rm".to_string(),
        "--cached".into(),
        "-r".into(),
        "--quiet".into(),
        "--ignore-unmatch".into(),
        "--".into(),
    ];
    fallback.extend(relative);
    run_git_expect(&root, fallback, "unstage those files").await
}

/// Delete one untracked file. A tracked change is refused: `git restore` owns
/// that path, and a directory is refused because removing one recursively is
/// exactly the `git clean -fd` this module never runs.
pub async fn discard_untracked_file(workspace_path: &str, path: &str) -> AppResult<()> {
    let root = require_repo(workspace_path).await?;
    let relative_path = resolve_repo_path(&root, path)?;
    let relative = path_string(&relative_path);
    let target = root.join(&relative_path);
    let metadata = std::fs::symlink_metadata(&target).map_err(|error| {
        AppError::message(format!("Could not read {relative}: {error}"))
    })?;
    if metadata.is_dir() {
        return Err(AppError::message(
            "That is an untracked folder. Remove it in your file manager.",
        ));
    }
    let untracked = untracked_entries(&root, &relative).await?;
    if !untracked.iter().any(|entry| entry == &relative) {
        return Err(AppError::message(
            "Git does not report that file as untracked. Discard a tracked change from its own row.",
        ));
    }
    std::fs::remove_file(&target).map_err(|error| {
        AppError::message(format!("Could not delete {relative}: {error}"))
    })?;
    Ok(())
}

pub async fn discard_file(workspace_path: &str, path: &str) -> AppResult<()> {
    let root = require_repo(workspace_path).await?;
    let relative = repo_relative(&root, path)?;
    let restore = run_git(
        &root,
        vec!["restore".to_string(), "--".into(), relative.clone()],
    )
    .await?;
    if restore.success {
        return Ok(());
    }
    // `git restore` arrived in 2.23; older hosts still have `checkout`.
    run_git_expect(
        &root,
        vec!["checkout".to_string(), "--".into(), relative],
        "discard that change",
    )
    .await
}

pub async fn create_commit(workspace_path: &str, message: &str) -> AppResult<GitCommitSummary> {
    let root = require_repo(workspace_path).await?;
    let message = message.trim();
    if message.is_empty() {
        return Err(AppError::message("Write a commit message first."));
    }
    if message.chars().count() > MAX_COMMIT_MESSAGE_CHARS {
        return Err(AppError::message("That commit message is too long."));
    }
    let output = run_git(
        &root,
        vec![
            "commit".to_string(),
            "-m".into(),
            message.to_string(),
        ],
    )
    .await?;
    if !output.success {
        let text = format!("{}\n{}", output.stdout, output.stderr);
        if let Some(reason) = commit_failure_reason(&text) {
            return Err(AppError::message(reason));
        }
        if text.trim().is_empty() || has_commit_hook(&root).await {
            return Err(AppError::message(HOOK_REASON));
        }
        return Err(AppError::message(git_failure("create the commit", &output)));
    }
    last_commit_summary(&root)
        .await
        .ok_or_else(|| AppError::message("Git did not report the new commit."))
}

pub async fn commit_log(workspace_path: &str, limit: u32) -> AppResult<Vec<GitCommitSummary>> {
    let Some(root) = repo_root(workspace_path).await? else {
        return Ok(Vec::new());
    };
    let limit = if limit == 0 {
        DEFAULT_LOG_LIMIT
    } else {
        limit.min(MAX_LOG_LIMIT)
    };
    let output = run_git(
        &root,
        vec![
            "log".to_string(),
            "-n".into(),
            limit.to_string(),
            "--no-color".into(),
            "--no-show-signature".into(),
            format!("--pretty=format:{LOG_FORMAT}"),
        ],
    )
    .await?;
    if !output.success {
        // A fresh repository has no commits yet; show an empty list.
        if output.stderr.contains("does not have any commits")
            || output.stderr.contains("unknown revision")
        {
            return Ok(Vec::new());
        }
        return Err(AppError::message(git_failure(
            "read the commit history",
            &output,
        )));
    }
    Ok(parse_commit_lines(&output.stdout))
}

pub async fn branch_list(workspace_path: &str) -> AppResult<GitBranchList> {
    let Some(root) = repo_root(workspace_path).await? else {
        return Ok(GitBranchList::default());
    };
    // The status report already carries the branch name; this only answers
    // whether HEAD is on a commit, where Git prints the literal word `HEAD`.
    let detached = matches!(
        run_git(
            &root,
            vec![
                "rev-parse".to_string(),
                "--abbrev-ref".into(),
                "HEAD".into(),
            ],
        )
        .await,
        Ok(output) if output.success && output.stdout.trim() == "HEAD"
    );
    let output = run_git(
        &root,
        vec![
            "branch".to_string(),
            "--no-color".into(),
            "--format=%(refname:short)".into(),
        ],
    )
    .await?;
    let branches = if output.success {
        output
            .stdout
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .map(str::to_string)
            .collect()
    } else {
        Vec::new()
    };
    Ok(GitBranchList { detached, branches })
}

pub async fn checkout_branch(
    workspace_path: &str,
    branch: &str,
    create: bool,
) -> AppResult<()> {
    let root = require_repo(workspace_path).await?;
    let branch = validate_branch_name(branch)?;
    let mut args = vec!["checkout".to_string()];
    if create {
        args.push("-b".into());
    }
    args.push(branch);
    // No force flag: Git refuses by itself when local changes would be
    // overwritten, and its message goes straight to the drawer.
    run_git_expect(&root, args, "switch branches").await
}

/// Draft one Conventional Commit subject from the current change, through the
/// running local model. This is a one-shot request: it emits no `chat://`
/// events and never touches the chat history.
pub async fn draft_commit_message(
    supervisor: &EngineSupervisor,
    workspace_path: &str,
) -> AppResult<String> {
    let root = require_repo(workspace_path).await?;
    let staged = run_git(
        &root,
        vec![
            "diff".to_string(),
            "--cached".into(),
            "--no-color".into(),
            "--no-ext-diff".into(),
            "--".into(),
        ],
    )
    .await?;
    let diff = if staged.success && !staged.stdout.trim().is_empty() {
        staged.stdout
    } else {
        let unstaged = run_git(
            &root,
            vec![
                "diff".to_string(),
                "--no-color".into(),
                "--no-ext-diff".into(),
                "--".into(),
            ],
        )
        .await?;
        if !unstaged.success {
            return Err(AppError::message(git_failure("show the diff", &unstaged)));
        }
        unstaged.stdout
    };
    if diff.trim().is_empty() {
        return Err(AppError::message(
            "There is no change to summarize. Edit or stage a file first.",
        ));
    }

    let (active, launch_key) = supervisor
        .active_connection()
        .await
        .ok_or(AppError::EngineNotReady)?;
    if supervisor.snapshot().await.status != EngineStatus::Ready {
        return Err(AppError::EngineNotReady);
    }

    let is_remote = active.kind == EngineKind::Remote;
    let remote_runtime = if is_remote {
        supervisor.active_remote()
    } else {
        None
    };
    let base_url = if is_remote {
        remote_runtime
            .as_ref()
            .map(|runtime| runtime.base_url.clone())
            .or_else(|| active.base_url.clone())
            .unwrap_or_else(|| format!("http://{}:{}", active.host, active.port))
    } else {
        format!("http://{}:{}", active.host, active.port)
    };
    let model = if is_remote {
        active.model.trim().to_string()
    } else {
        active.model.clone()
    };
    request_commit_subject(
        &base_url,
        &launch_key,
        &model,
        &diff,
        remote_runtime.as_ref(),
    )
    .await
}

/// One non-streaming completion against the engine. It takes plain values, not
/// the supervisor, so the fake-engine test can call it directly.
async fn request_commit_subject(
    base_url: &str,
    api_key: &str,
    model: &str,
    diff: &str,
    remote_runtime: Option<&remote::RemoteRuntime>,
) -> AppResult<String> {
    let body = serde_json::json!({
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You write one Conventional Commit subject line. Reply with the subject only: no quotes, no code fence, no body."
            },
            {
                "role": "user",
                "content": format!(
                    "Write one Conventional Commit subject (imperative mood, 72 characters at most) for this diff.\n\n{}",
                    truncate_for_model(diff)
                )
            }
        ],
        "temperature": 0.2,
        "top_p": 0.9,
        "max_tokens": COMMIT_MESSAGE_MAX_TOKENS,
        "stream": false
    });
    let client = match remote_runtime {
        Some(runtime) => remote::build_chat_client(runtime)?,
        None => reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(3))
            .timeout(Duration::from_secs(60))
            .no_proxy()
            .build()
            .map_err(|error| AppError::message(format!("Could not prepare the request: {error}")))?,
    };
    let url = remote::chat_completions_url(base_url);
    let mut request = client
        .post(url)
        .timeout(Duration::from_secs(60))
        .json(&body);
    if let Some(runtime) = remote_runtime {
        request = remote::authorize(request, runtime);
    } else if !api_key.trim().is_empty() {
        request = request.bearer_auth(api_key.trim());
    }
    let label = if remote_runtime.is_some() {
        "remote model"
    } else {
        "local model"
    };
    let response = request
        .send()
        .await
        .map_err(|error| AppError::message(format!("The {label} did not answer: {error}")))?;
    if !response.status().is_success() {
        return Err(AppError::message(format!(
            "The {label} returned HTTP {}.",
            response.status().as_u16()
        )));
    }
    let value: serde_json::Value = response
        .json()
        .await
        .map_err(|error| AppError::message(format!("The {label} sent an invalid reply: {error}")))?;
    let content = value
        .pointer("/choices/0/message/content")
        .and_then(|value| value.as_str())
        .unwrap_or_default();
    let subject = clean_commit_subject(content);
    if subject.is_empty() {
        return Err(AppError::message(format!(
            "The {label} returned an empty message. Write one yourself."
        )));
    }
    Ok(subject)
}

/// Soft-reset the last commit, so its tree becomes staged work again. Nothing
/// is discarded: `--soft` leaves both the index and the working tree alone.
/// The root commit is refused, because it has no parent to reset to.
pub async fn undo_last_commit(workspace_path: &str) -> AppResult<()> {
    let root = require_repo(workspace_path).await?;
    let parent = run_git(
        &root,
        vec![
            "rev-parse".to_string(),
            "--verify".into(),
            "HEAD~1".into(),
        ],
    )
    .await?;
    if !parent.success {
        return Err(AppError::message(
            "The first commit cannot be undone from here. Undo it in a terminal if you need to.",
        ));
    }
    run_git_expect(
        &root,
        vec!["reset".to_string(), "--soft".into(), "HEAD~1".into()],
        "undo the last commit",
    )
    .await
}

/// The absolute path of one workspace file. `resolve_repo_path` returns a
/// workspace-relative path, so joining it is what makes it openable.
fn workspace_file(root: &Path, raw: &str) -> AppResult<PathBuf> {
    let target = root.join(resolve_repo_path(root, raw)?);
    if !target.is_file() {
        return Err(AppError::message(
            "That file does not exist. Refresh the status to update the list.",
        ));
    }
    Ok(target)
}

/// Open one workspace file in the system's default editor. The path stays
/// inside the workspace, exactly like every other Git command.
pub async fn open_file(
    workspace_path: &str,
    path: &str,
    editor: Option<String>,
) -> AppResult<()> {
    let root = resolve_workspace(workspace_path)?;
    let target = workspace_file(&root, path)?;
    launch_in_editor(&target, editor.as_deref())
}

/// A file's default handler can be an office suite or a browser, which cannot
/// edit code, so only a desktop text editor is used.
#[cfg(target_os = "linux")]
const LINUX_EDITORS: [&str; 8] = [
    "xed",
    "gedit",
    "kate",
    "kwrite",
    "mousepad",
    "pluma",
    "leafpad",
    "geany",
];

/// The AppImage exports its own `LD_LIBRARY_PATH`, `PYTHONHOME` and
/// `PYTHONPATH`. A system editor then loads the wrong libraries or the wrong
/// Python and fails before it draws a window, so a system program must start
/// with the desktop's own environment.
#[cfg(target_os = "linux")]
fn system_command(program: &str) -> std::process::Command {
    let mut command = std::process::Command::new(program);
    for key in [
        "LD_LIBRARY_PATH",
        "LD_PRELOAD",
        "APPDIR",
        "APPIMAGE",
        "ARGV0",
        "OWD",
        "GIO_EXTRA_MODULES",
        "GDK_PIXBUF_MODULE_FILE",
        "GTK_PATH",
        "GTK_EXE_PREFIX",
        "GTK_DATA_PREFIX",
        "PYTHONHOME",
        "PYTHONPATH",
    ] {
        command.env_remove(key);
    }
    command
}

/// Start one editor. A missing program, or a start that fails at once, returns
/// false so the next editor is tried. An editor that hands the file to a
/// running instance exits 0 and still counts as success.
#[cfg(target_os = "linux")]
fn start_editor(program: &str, path: &Path) -> bool {
    let mut command = system_command(program);
    command
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let Ok(mut child) = command.spawn() else {
        return false;
    };
    // A startup crash shows up well inside half a second; a real editor stays
    // up, so this wait only covers the failure case.
    std::thread::sleep(Duration::from_millis(500));
    match child.try_wait() {
        Ok(None) => true,
        Ok(Some(status)) => status.success(),
        Err(_) => false,
    }
}

#[cfg(target_os = "linux")]
fn launch_in_editor(path: &Path, editor: Option<&str>) -> AppResult<()> {
    if let Some(name) = editor.map(str::trim).filter(|value| !value.is_empty()) {
        if !LINUX_EDITORS.contains(&name) {
            return Err(AppError::message(format!(
                "{name} is not a supported text editor."
            )));
        }
        return if start_editor(name, path) {
            Ok(())
        } else {
            Err(AppError::message(format!(
                "{name} could not start. Choose another editor, or open the file from its folder."
            )))
        };
    }
    for program in LINUX_EDITORS {
        if start_editor(program, path) {
            return Ok(());
        }
    }
    // The system handler is not used on purpose: it may open a browser or an
    // office suite, which looks like nothing happened and hides the failure.
    Err(AppError::message(
        "No text editor could start. Install xed, gedit or kate, or open the file from its folder.",
    ))
}

#[cfg(target_os = "macos")]
fn launch_in_editor(path: &Path, _editor: Option<&str>) -> AppResult<()> {
    std::process::Command::new("open")
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map(|_| ())
        .map_err(|error| AppError::message(format!("Could not open the file: {error}")))
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn launch_in_editor(path: &Path, _editor: Option<&str>) -> AppResult<()> {
    std::process::Command::new("cmd")
        .args(["/C", "start", ""])
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map(|_| ())
        .map_err(|error| AppError::message(format!("Could not open the file: {error}")))
}

// ---------------------------------------------------------------------------
// Tauri commands
// ---------------------------------------------------------------------------

#[tauri::command(rename_all = "snake_case")]
pub async fn git_status(workspace_path: String) -> AppResult<GitStatusReport> {
    status_report(&workspace_path).await
}

#[tauri::command(rename_all = "snake_case")]
pub async fn git_diff(
    workspace_path: String,
    file_path: Option<String>,
    staged: bool,
) -> AppResult<String> {
    diff_report(&workspace_path, file_path, staged).await
}

#[tauri::command(rename_all = "snake_case")]
pub async fn git_review_diff(workspace_path: String) -> AppResult<GitReviewDiff> {
    review_diff(&workspace_path).await
}

#[tauri::command(rename_all = "snake_case")]
pub async fn git_open_file(
    workspace_path: String,
    path: String,
    editor: Option<String>,
) -> AppResult<()> {
    open_file(&workspace_path, &path, editor).await
}

#[tauri::command(rename_all = "snake_case")]
pub async fn git_show(workspace_path: String, hash: String) -> AppResult<String> {
    show_commit(&workspace_path, &hash).await
}

#[tauri::command(rename_all = "snake_case")]
pub async fn git_stage_files(workspace_path: String, paths: Vec<String>) -> AppResult<()> {
    stage_files(&workspace_path, paths).await
}

#[tauri::command(rename_all = "snake_case")]
pub async fn git_unstage_files(workspace_path: String, paths: Vec<String>) -> AppResult<()> {
    unstage_files(&workspace_path, paths).await
}

#[tauri::command(rename_all = "snake_case")]
pub async fn git_discard_file(workspace_path: String, path: String) -> AppResult<()> {
    discard_file(&workspace_path, &path).await
}

#[tauri::command(rename_all = "snake_case")]
pub async fn git_discard_untracked_file(workspace_path: String, path: String) -> AppResult<()> {
    discard_untracked_file(&workspace_path, &path).await
}

#[tauri::command(rename_all = "snake_case")]
pub async fn git_undo_last_commit(workspace_path: String) -> AppResult<()> {
    undo_last_commit(&workspace_path).await
}

#[tauri::command(rename_all = "snake_case")]
pub async fn git_commit(workspace_path: String, message: String) -> AppResult<GitCommitSummary> {
    create_commit(&workspace_path, &message).await
}

#[tauri::command(rename_all = "snake_case")]
pub async fn git_log(workspace_path: String, limit: u32) -> AppResult<Vec<GitCommitSummary>> {
    commit_log(&workspace_path, limit).await
}

#[tauri::command(rename_all = "snake_case")]
pub async fn git_branches(workspace_path: String) -> AppResult<GitBranchList> {
    branch_list(&workspace_path).await
}

#[tauri::command(rename_all = "snake_case")]
pub async fn git_checkout(
    workspace_path: String,
    branch: String,
    create: bool,
) -> AppResult<()> {
    checkout_branch(&workspace_path, &branch, create).await
}

#[tauri::command(rename_all = "snake_case")]
pub async fn git_draft_commit_message(
    supervisor: State<'_, Arc<EngineSupervisor>>,
    workspace_path: String,
) -> AppResult<String> {
    draft_commit_message(supervisor.inner().as_ref(), &workspace_path).await
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Test setup runs Git directly: `init` and `config` are intentionally not
    /// in the allow-list the application uses.
    fn setup_repo(root: &Path) {
        for arguments in [
            vec!["init", "-q"],
            vec!["config", "user.email", "test@example.com"],
            vec!["config", "user.name", "MikroTitan Test"],
        ] {
            let status = std::process::Command::new("git")
                .current_dir(root)
                .args(&arguments)
                .status()
                .expect("git setup command");
            assert!(status.success(), "{arguments:?} failed");
        }
    }

    const PORCELAIN: &str = concat!(
        "# branch.oid 1a2b3c4d\n",
        "# branch.head main\n",
        "# branch.upstream origin/main\n",
        "# branch.ab +2 -3\n",
        "1 M. N... 100644 100644 100644 aaaa bbbb src/main.rs\n",
        "1 .M N... 100644 100644 100644 aaaa bbbb README.md\n",
        "2 R. N... 100644 100644 100644 aaaa bbbb R100 src/new name.rs\tsrc/old name.rs\n",
        "? notes.txt\n",
        "? \"quoted\\tname.txt\"\n",
    );

    #[test]
    fn parses_porcelain_v2_branch_and_changes() {
        let report = parse_status_output(PORCELAIN);
        assert!(report.git_available);
        assert!(report.is_repo);
        assert_eq!(report.branch.as_deref(), Some("main"));
        assert_eq!(report.ahead, 2);
        assert_eq!(report.behind, 3);
        assert_eq!(
            report.staged,
            vec![
                GitFileChange {
                    path: "src/main.rs".into(),
                    status: "M".into(),
                    original_path: None,
                },
                GitFileChange {
                    path: "src/new name.rs".into(),
                    status: "R".into(),
                    original_path: Some("src/old name.rs".into()),
                },
            ]
        );
        assert_eq!(
            report.unstaged,
            vec![GitFileChange {
                path: "README.md".into(),
                status: "M".into(),
                original_path: None,
            }]
        );
        assert_eq!(report.untracked, vec!["notes.txt", "quoted\tname.txt"]);
    }

    #[test]
    fn parses_a_detached_head_and_an_empty_repository() {
        let report = parse_status_output("# branch.head (detached)\n# branch.ab +0 -0\n");
        assert_eq!(report.branch, None);
        assert_eq!(report.ahead, 0);
        assert_eq!(report.behind, 0);
        assert!(report.staged.is_empty());
    }

    #[test]
    fn keeps_a_leading_space_in_a_file_name() {
        let report = parse_status_output("? \" lead.txt\"\n");
        assert_eq!(report.untracked, vec![" lead.txt"]);
    }

    #[cfg(unix)]
    #[test]
    fn refuses_a_symlinked_directory_that_leaves_the_workspace() {
        use std::os::unix::fs::symlink;
        let directory = tempfile::tempdir().expect("temp dir");
        let outside = tempfile::tempdir().expect("outside dir");
        let root = directory.path();
        symlink(outside.path(), root.join("escape")).expect("symlink");
        // The file does not exist; the symlinked parent must still be caught.
        assert!(resolve_repo_path(root, "escape/new.txt").is_err());
        assert!(resolve_repo_path(root, "escape").is_err());
    }

    #[test]
    fn parses_commit_lines() {
        let commits = parse_commit_lines("abc1234\u{1f}feat: add git\u{1f}Chris\u{1f}2 hours ago\n");
        assert_eq!(
            commits,
            vec![GitCommitSummary {
                hash: "abc1234".into(),
                subject: "feat: add git".into(),
                author: "Chris".into(),
                relative_date: "2 hours ago".into(),
            }]
        );
    }

    #[test]
    fn rejects_paths_outside_the_workspace() {
        let directory = tempfile::tempdir().expect("temp dir");
        let root = directory.path();
        for path in ["../escape.txt", "src/../../escape.txt", "/etc/passwd"] {
            assert!(
                resolve_repo_path(root, path).is_err(),
                "{path} must be refused"
            );
        }
        assert_eq!(
            resolve_repo_path(root, "./src/app.ts").expect("inside path"),
            PathBuf::from("src/app.ts")
        );
        assert_eq!(
            repo_relative(root, "src/app.ts").expect("nested path"),
            "src/app.ts"
        );
    }

    fn strings(arguments: &[&str]) -> Vec<String> {
        arguments.iter().map(|value| value.to_string()).collect()
    }

    #[test]
    fn refuses_destructive_invocations() {
        let cases = [
            strings(&["push"]),
            strings(&["init"]),
            strings(&["config", "--global", "user.name", "x"]),
            strings(&["reset", "--hard"]),
            strings(&["clean", "-fd"]),
            strings(&["branch", "-D", "main"]),
            strings(&["checkout", "-B", "main"]),
            strings(&["checkout", "--orphan", "fresh"]),
            strings(&["checkout", "-m", "main"]),
            strings(&["reset", "--merge"]),
            strings(&["rm", "-f", "file"]),
            strings(&["rm", "file"]),
            strings(&["add", "--force", "."]),
        ];
        for args in cases {
            assert!(
                ensure_allowed_invocation(&args).is_err(),
                "{args:?} must be refused"
            );
        }
    }

    #[test]
    fn allows_the_invocations_the_module_needs() {
        for args in [
            strings(&["add", "--", "a.txt"]),
            strings(&["reset", "HEAD", "--", "a.txt"]),
            strings(&["restore", "--", "a.txt"]),
            strings(&["commit", "-m", "fix: guard the parser"]),
            strings(&["rm", "--cached", "-r", "--", "a.txt"]),
            // A file whose name looks like a flag is still a path after `--`.
            strings(&["add", "--", "-f"]),
            // A commit message is text, not a flag, even when it looks like one.
            strings(&["commit", "-m", "-f"]),
        ] {
            assert!(
                ensure_allowed_invocation(&args).is_ok(),
                "{args:?} must be allowed"
            );
        }
    }

    #[test]
    fn validates_branch_names() {
        assert_eq!(
            validate_branch_name("feature/git-drawer").expect("valid name"),
            "feature/git-drawer"
        );
        for name in ["-f", "a b", "a..b", "a~b", "main.lock", ""] {
            assert!(validate_branch_name(name).is_err(), "{name} must be refused");
        }
    }

    #[test]
    fn cleans_a_model_subject() {
        assert_eq!(clean_commit_subject("feat: add a drawer"), "feat: add a drawer");
        assert_eq!(
            clean_commit_subject("```\nfix: guard the parser\n```"),
            "fix: guard the parser"
        );
        assert_eq!(clean_commit_subject("\"chore: bump deps.\""), "chore: bump deps");
        assert_eq!(clean_commit_subject("   \n\n"), "");
    }

    #[test]
    fn redacts_credentials_in_git_text() {
        assert_eq!(
            redact_credentials("fatal: could not read https://user:secret@example.com/repo.git"),
            "fatal: could not read https://example.com/repo.git"
        );
        assert_eq!(redact_credentials("nothing to hide"), "nothing to hide");
    }

    #[test]
    fn caps_a_large_diff() {
        let text = "a".repeat(MAX_DIFF_BYTES + 10);
        let capped = cap_diff(text);
        assert!(capped.len() < MAX_DIFF_BYTES + 200);
        assert!(capped.contains("truncated at 512 KiB"));
    }

    #[tokio::test]
    async fn a_plain_directory_is_not_a_repository() {
        let directory = tempfile::tempdir().expect("temp dir");
        let workspace = directory.path().to_string_lossy().to_string();
        let report = status_report(&workspace).await.expect("status report");
        assert!(!report.is_repo);
        assert!(report.staged.is_empty());
        assert!(report.unstaged.is_empty());
        assert!(report.untracked.is_empty());
        assert!(report.last_commit.is_none());
        assert_eq!(commit_log(&workspace, 15).await.expect("log"), Vec::new());
        assert_eq!(diff_report(&workspace, None, false).await.expect("diff"), "");
    }

    #[tokio::test]
    async fn an_untracked_file_diffs_as_a_new_file_and_can_be_discarded() {
        let directory = tempfile::tempdir().expect("temp dir");
        let root = directory.path();
        if !git_available(root).await {
            return;
        }
        setup_repo(root);
        let workspace = root.to_string_lossy().to_string();
        std::fs::write(root.join("draft.txt"), "one\ntwo\n").expect("write file");

        let diff = diff_report(&workspace, Some("draft.txt".into()), false)
            .await
            .expect("untracked diff");
        assert!(diff.contains("new file mode 100644"));
        assert!(diff.contains("@@ -0,0 +1,2 @@"));
        assert!(diff.contains("+one"));

        discard_untracked_file(&workspace, "draft.txt")
            .await
            .expect("discard untracked");
        assert!(!root.join("draft.txt").exists());
        assert!(status_report(&workspace)
            .await
            .expect("status")
            .untracked
            .is_empty());
    }

    #[tokio::test]
    async fn untracked_discard_refuses_a_tracked_file_and_a_binary_diff_says_so() {
        let directory = tempfile::tempdir().expect("temp dir");
        let root = directory.path();
        if !git_available(root).await {
            return;
        }
        setup_repo(root);
        let workspace = root.to_string_lossy().to_string();
        std::fs::write(root.join("tracked.txt"), "keep\n").expect("write file");
        stage_files(&workspace, vec!["tracked.txt".into()])
            .await
            .expect("stage");
        assert!(discard_untracked_file(&workspace, "tracked.txt")
            .await
            .is_err());
        assert!(root.join("tracked.txt").exists());

        std::fs::write(root.join("blob.bin"), [0u8, 1, 2]).expect("write binary");
        let diff = diff_report(&workspace, Some("blob.bin".into()), false)
            .await
            .expect("binary diff");
        assert!(diff.contains("Binary files"));

        // An untracked folder is never deleted here; its files come first.
        std::fs::create_dir(root.join("drafts")).expect("create folder");
        std::fs::write(root.join("drafts/one.txt"), "one\n").expect("write file");
        assert!(discard_untracked_file(&workspace, "drafts").await.is_err());
        assert!(root.join("drafts/one.txt").exists());
    }

    #[tokio::test]
    async fn undoes_the_last_commit_and_keeps_its_changes_staged() {
        let directory = tempfile::tempdir().expect("temp dir");
        let root = directory.path();
        if !git_available(root).await {
            return;
        }
        setup_repo(root);
        let workspace = root.to_string_lossy().to_string();
        std::fs::write(root.join("first.txt"), "one\n").expect("write first");
        stage_files(&workspace, vec!["first.txt".into()])
            .await
            .expect("stage first");
        create_commit(&workspace, "test: first")
            .await
            .expect("commit first");
        std::fs::write(root.join("second.txt"), "two\n").expect("write second");
        stage_files(&workspace, vec!["second.txt".into()])
            .await
            .expect("stage second");
        create_commit(&workspace, "test: second")
            .await
            .expect("commit second");
        assert_eq!(commit_log(&workspace, 5).await.expect("log").len(), 2);

        undo_last_commit(&workspace).await.expect("undo commit");
        let log = commit_log(&workspace, 5).await.expect("log");
        assert_eq!(log.len(), 1);
        assert_eq!(log[0].subject, "test: first");
        let report = status_report(&workspace).await.expect("status");
        assert!(report.staged.iter().any(|file| file.path == "second.txt"));
        assert!(root.join("second.txt").exists());

        // The root commit has no parent, so a second undo is refused.
        assert!(undo_last_commit(&workspace).await.is_err());
    }

    #[tokio::test]
    async fn drafts_a_subject_through_the_fake_engine() {
        use std::net::{TcpListener, TcpStream};

        let directory = tempfile::tempdir().expect("temp dir");
        let bin = directory.path().join("bin");
        std::fs::create_dir_all(&bin).expect("create bin");
        let server = crate::dual_engine_harness::build_fake_server(&bin);
        let port = {
            let listener = TcpListener::bind(("127.0.0.1", 0)).expect("pick a port");
            listener.local_addr().expect("local address").port()
        };
        let mut child = std::process::Command::new(&server)
            .arg("--port")
            .arg(port.to_string())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("start fake engine");
        let mut ready = false;
        for _ in 0..100 {
            if TcpStream::connect(("127.0.0.1", port)).is_ok() {
                ready = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(ready, "the fake engine did not start");

        let subject = request_commit_subject(
            &format!("http://127.0.0.1:{port}"),
            "",
            "fake-model",
            "diff --git a/x.txt b/x.txt\n+one\n",
            None,
        )
        .await;
        let _ = child.kill();
        let _ = child.wait();
        assert_eq!(subject.expect("subject"), "feat: fake subject");
    }

    #[test]
    fn names_a_hook_a_signature_or_a_clean_tree() {
        assert_eq!(
            commit_failure_reason("husky - pre-commit hook exited with code 1"),
            Some(HOOK_REASON)
        );
        assert_eq!(
            commit_failure_reason("gpg: signing failed: No secret key"),
            Some(SIGNING_REASON)
        );
        assert!(commit_failure_reason("nothing to commit, working tree clean")
            .expect("clean tree reason")
            .contains("nothing staged"));
        assert!(commit_failure_reason("generic git error").is_none());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_rejected_commit_names_the_hook() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().expect("temp dir");
        let root = directory.path();
        if !git_available(root).await {
            return;
        }
        setup_repo(root);
        let workspace = root.to_string_lossy().to_string();
        std::fs::write(root.join("a.txt"), "one\n").expect("write a");
        stage_files(&workspace, vec!["a.txt".into()])
            .await
            .expect("stage a");
        let hook = root.join(".git/hooks/pre-commit");
        std::fs::write(&hook, "#!/bin/sh\necho 'lint failed'\nexit 1\n").expect("write hook");
        std::fs::set_permissions(&hook, std::fs::Permissions::from_mode(0o755))
            .expect("make hook executable");

        let error = create_commit(&workspace, "test: blocked")
            .await
            .expect_err("the hook must block the commit");
        assert!(
            error.to_string().contains("A Git hook rejected this commit"),
            "{error}"
        );
        let report = status_report(&workspace).await.expect("status");
        assert!(report.staged.iter().any(|file| file.path == "a.txt"));
    }

    #[tokio::test]
    async fn the_editor_open_stays_inside_the_workspace() {
        let directory = tempfile::tempdir().expect("temp dir");
        let root = directory.path();
        let outside = tempfile::tempdir().expect("outside dir");
        std::fs::write(outside.path().join("secret.txt"), "x\n").expect("write secret");
        std::fs::write(root.join("inside.txt"), "x\n").expect("write inside");
        let workspace = root.to_string_lossy().to_string();

        let inside = workspace_file(root, "inside.txt").expect("existing file resolves");
        assert!(inside.is_absolute());
        assert!(inside.is_file());
        assert!(inside.ends_with("inside.txt"));

        assert!(open_file(&workspace, "../secret.txt", None).await.is_err());
        let absolute = outside.path().join("secret.txt");
        assert!(open_file(&workspace, absolute.to_string_lossy().as_ref(), None)
            .await
            .is_err());
        assert!(open_file(&workspace, "missing.txt", None).await.is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn refuses_an_unsupported_editor_program() {
        let directory = tempfile::tempdir().expect("temp dir");
        let file = directory.path().join("file.txt");
        std::fs::write(&file, "x\n").expect("write file");

        let error = launch_in_editor(&file, Some("sh")).expect_err("sh is not allowed");
        assert!(
            error.to_string().contains("not a supported text editor"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn the_review_reads_staged_unstaged_and_untracked() {
        let directory = tempfile::tempdir().expect("temp dir");
        let root = directory.path();
        if !git_available(root).await {
            return;
        }
        setup_repo(root);
        let sub = root.join("sub");
        std::fs::create_dir_all(&sub).expect("create subfolder");
        std::fs::write(sub.join("a.txt"), "one\n").expect("write a");
        let workspace = sub.to_string_lossy().to_string();
        stage_files(&workspace, vec!["a.txt".into()])
            .await
            .expect("stage a");
        create_commit(&workspace, "test: start")
            .await
            .expect("commit");

        std::fs::write(sub.join("a.txt"), "two\n").expect("edit a");
        std::fs::write(sub.join("b.txt"), "staged\n").expect("write b");
        stage_files(&workspace, vec!["b.txt".into()])
            .await
            .expect("stage b");
        std::fs::write(sub.join("c.txt"), "new\n").expect("write c");
        std::fs::write(root.join("top.txt"), "outside\n").expect("write outside");

        let review = review_diff(&workspace).await.expect("review");
        assert!(review.staged.contains("b.txt"));
        assert!(!review.staged.contains("top.txt"));
        assert!(review.unstaged.contains("a.txt"));
        assert!(review.untracked.contains("diff --git a/c.txt b/c.txt"));
        assert!(review.untracked.contains("new file mode 100644"));
        assert!(review.untracked.contains("+new"));
        assert!(!review.untracked.contains("top.txt"));
        assert_eq!(review.skipped, 0);
    }

    #[tokio::test]
    async fn a_subfolder_status_stays_inside_the_workspace() {
        let directory = tempfile::tempdir().expect("temp dir");
        let root = directory.path();
        if !git_available(root).await {
            return;
        }
        setup_repo(root);
        let sub = root.join("sub");
        std::fs::create_dir_all(sub.join("nested")).expect("create subfolder");
        std::fs::write(sub.join("a.txt"), "one\n").expect("write a");
        let workspace = sub.to_string_lossy().to_string();
        stage_files(&workspace, vec!["a.txt".into()])
            .await
            .expect("stage a");
        create_commit(&workspace, "test: start")
            .await
            .expect("commit");

        // One edit outside the workspace, three inside it.
        std::fs::write(root.join("outside.txt"), "outside\n").expect("write outside");
        std::fs::write(sub.join("a.txt"), "two\n").expect("edit a");
        std::fs::write(sub.join("new.txt"), "new\n").expect("write new");
        std::fs::write(sub.join("nested/n.txt"), "nested\n").expect("write nested");

        let report = status_report(&workspace).await.expect("status");
        assert!(report.is_subfolder);
        assert_eq!(report.untracked, vec!["nested/n.txt", "new.txt"]);
        assert!(report.unstaged.iter().any(|file| file.path == "a.txt"));
        assert!(
            report
                .staged
                .iter()
                .chain(report.unstaged.iter())
                .all(|file| !file.path.starts_with("..") && !file.path.starts_with("./"))
        );

        // Every row the drawer shows must be stageable as one group.
        let mut paths: Vec<String> = report
            .unstaged
            .iter()
            .map(|file| file.path.clone())
            .chain(report.untracked.iter().cloned())
            .collect();
        paths.sort();
        stage_files(&workspace, paths)
            .await
            .expect("stage every reported change");
        let staged = status_report(&workspace).await.expect("status after add");
        assert!(staged.unstaged.is_empty());
        assert!(staged.untracked.is_empty());
        assert_eq!(staged.staged.len(), 3);
    }

    #[tokio::test]
    async fn a_subfolder_workspace_is_flagged() {
        let directory = tempfile::tempdir().expect("temp dir");
        let root = directory.path();
        if !git_available(root).await {
            return;
        }
        setup_repo(root);
        let nested = root.join("src");
        std::fs::create_dir(&nested).expect("create folder");

        let top = status_report(&root.to_string_lossy()).await.expect("status");
        assert!(!top.is_subfolder);

        let report = status_report(&nested.to_string_lossy())
            .await
            .expect("status");
        assert!(report.is_subfolder);
    }

    #[tokio::test]
    async fn stage_commit_and_log_round_trip() {
        let directory = tempfile::tempdir().expect("temp dir");
        let root = directory.path();
        if !git_available(root).await {
            // The host has no Git; the graceful-degradation path is covered by
            // the plain-directory test above.
            return;
        }
        let workspace = root.to_string_lossy().to_string();
        setup_repo(root);
        std::fs::write(root.join("notes.txt"), "one\n").expect("write file");

        let report = status_report(&workspace).await.expect("status");
        assert!(report.is_repo);
        assert_eq!(report.untracked, vec!["notes.txt"]);
        assert_eq!(report.staged.len(), 0);

        stage_files(&workspace, vec!["notes.txt".into()])
            .await
            .expect("stage");
        let staged = status_report(&workspace).await.expect("status after add");
        assert_eq!(staged.staged.len(), 1);
        assert_eq!(staged.staged[0].status, "A");
        assert!(staged.untracked.is_empty());

        let diff = diff_report(&workspace, Some("notes.txt".into()), true)
            .await
            .expect("staged diff");
        assert!(diff.contains("+one"));

        let commit = create_commit(&workspace, "test: add notes")
            .await
            .expect("commit");
        assert_eq!(commit.subject, "test: add notes");
        assert!(!commit.hash.is_empty());

        let log = commit_log(&workspace, 5).await.expect("log");
        assert_eq!(log.len(), 1);
        assert_eq!(log[0].hash, commit.hash);

        let branches = branch_list(&workspace).await.expect("branches");
        assert!(branches.branches.iter().any(|name| name == "main" || name == "master"));
        assert!(!branches.detached);

        checkout_branch(&workspace, "feature/test", true)
            .await
            .expect("create branch");
        let after_checkout = status_report(&workspace).await.expect("status");
        assert_eq!(after_checkout.branch.as_deref(), Some("feature/test"));

        // A traversal attempt is refused before Git ever sees it.
        assert!(stage_files(&workspace, vec!["../escape.txt".into()])
            .await
            .is_err());
    }
}
