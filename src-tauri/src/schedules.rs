//! Scheduled Agent Wakeup Timers.
//!
//! A background loop checks enabled tasks every 15 seconds, runs due jobs one
//! at a time, and waits for the user's chat/agent activity to go idle before
//! starting. Each job loads its model just in time, executes the normal agent
//! loop in unattended mode, and writes a dedicated `[Auto]` chat session so
//! every tool call and reply stays auditable. The store keeps one JSON file
//! per task with atomic writes and a newest-good copy in `backups/`, like the
//! chat store.

use std::{
    collections::VecDeque,
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tauri::{AppHandle, Emitter, State};

use crate::{
    agent::{
        self, AgentEventObserver, AgentManager, AgentRequest, AgentRunSummary, ApprovalPolicy,
        ApprovalRuleStore,
    },
    chat_store::{ChatStore, StoredSession},
    engine::{EngineManager, EngineStatus},
    engines::{remote, EngineKind, EngineSupervisor},
    error::{AppError, AppResult},
    mcp::McpServerSpec,
    rag::KnowledgeStore,
    settings::{self, AppSettings, SettingsStore},
    util::{now_ms, truncate_line},
};

pub const EVENT_RUN_QUEUED: &str = "schedule://run-queued";
pub const EVENT_RUN_STARTED: &str = "schedule://run-started";
pub const EVENT_RUN_FINISHED: &str = "schedule://run-finished";

const SCAN_INTERVAL: Duration = Duration::from_secs(15);
/// A due task later than this was missed while the app was closed or asleep.
const MISSED_GRACE_MS: u64 = 60_000;
const USER_ACTIVITY_IDLE_MS: u64 = 5 * 60_000;
const ENGINE_READY_TIMEOUT: Duration = Duration::from_secs(240);
const DEFAULT_MAX_AGENT_STEPS: u32 = 10;
const MAX_AGENT_STEPS_LIMIT: u32 = 100;
const DEFAULT_EXECUTION_TIMEOUT_SECS: u64 = 300;
const MIN_EXECUTION_TIMEOUT_SECS: u64 = 10;
const MAX_EXECUTION_TIMEOUT_SECS: u64 = 7200;
const MAX_SCHEDULE_BYTES: u64 = 1024 * 1024;
const CURRENT_SCHEMA_VERSION: u32 = 1;

fn default_true() -> bool {
    true
}
fn default_schema_version() -> u32 {
    CURRENT_SCHEMA_VERSION
}
fn default_engine() -> EngineKind {
    EngineKind::Janas
}
fn default_interval() -> u32 {
    60
}
fn default_daily_time() -> String {
    "08:00".into()
}
fn default_max_steps() -> u32 {
    DEFAULT_MAX_AGENT_STEPS
}
fn default_timeout() -> u64 {
    DEFAULT_EXECUTION_TIMEOUT_SECS
}
fn default_temperature() -> f32 {
    0.7
}
fn default_top_p() -> f32 {
    0.95
}
fn default_top_k() -> u32 {
    40
}

// ---------------------------------------------------------------------------
// Wire types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScheduleEngineConfig {
    #[serde(default = "default_engine")]
    pub engine: EngineKind,
    /// Main model path (`.jns` or `.gguf`). Empty uses the current settings
    /// model for the selected engine.
    #[serde(default)]
    pub model_path: String,
    /// Remote Link profile id when `engine` is `remote`. Accepts the
    /// snake_case spelling as an alias for API clients that send it directly.
    #[serde(default, alias = "remote_profile_id")]
    pub remote_profile_id: Option<String>,
    /// Remote model id override for a Remote Link task. `None` uses the
    /// profile's default model.
    #[serde(default, alias = "remote_model_id")]
    pub remote_model_id: Option<String>,
    /// llama.cpp companions. `None` keeps the model profile's value, while
    /// `Some("")` explicitly clears it for this job.
    #[serde(default)]
    pub mmproj_path: Option<String>,
    #[serde(default)]
    pub draft_path: Option<String>,
    #[serde(default)]
    pub mtp_path: Option<String>,
    #[serde(default)]
    pub draft_max: Option<u32>,
    #[serde(default)]
    pub context_size: Option<u32>,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default = "default_top_k")]
    pub top_k: u32,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub repeat_penalty: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub thinking: Option<bool>,
    #[serde(default)]
    pub system_prompt: String,
    /// Unattended policy. Mutating/destructive MCP tools always require
    /// approval, so they are skipped in unattended mode. With `destructive`
    /// built-in file edits and shell commands are skipped as well; `auto`
    /// allows them while irreversible/sensitive calls are still skipped.
    #[serde(default)]
    pub approval_policy: ApprovalPolicy,
}

impl Default for ScheduleEngineConfig {
    fn default() -> Self {
        Self {
            engine: default_engine(),
            model_path: String::new(),
            remote_profile_id: None,
            remote_model_id: None,
            mmproj_path: None,
            draft_path: None,
            mtp_path: None,
            draft_max: None,
            context_size: None,
            temperature: default_temperature(),
            top_p: default_top_p(),
            top_k: default_top_k(),
            min_p: None,
            repeat_penalty: None,
            max_tokens: None,
            thinking: None,
            system_prompt: String::new(),
            approval_policy: ApprovalPolicy::Destructive,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScheduleMcpScope {
    #[serde(default)]
    pub server_id: String,
    #[serde(default)]
    pub server_name: String,
    #[serde(default)]
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: String,
    #[serde(default)]
    pub cwd: String,
    /// Explicit allow-list of tools from this server. Empty exposes none.
    #[serde(default)]
    pub allowed_tools: Vec<String>,
}

fn default_schedule_type() -> String {
    "daily".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScheduledTask {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_schedule_type")]
    pub schedule_type: String,
    #[serde(default = "default_interval")]
    pub interval_minutes: u32,
    #[serde(default = "default_daily_time")]
    pub daily_time: String,
    /// 0 = Sunday … 6 = Saturday. Empty means every day.
    #[serde(default)]
    pub days_of_week: Vec<u8>,
    /// Epoch milliseconds for a one-time task.
    #[serde(default)]
    pub once_at: Option<u64>,
    #[serde(default)]
    pub run_if_missed: bool,
    #[serde(default)]
    pub starting_prompt: String,
    #[serde(default)]
    pub engine_config: ScheduleEngineConfig,
    #[serde(default)]
    pub workspace_id: String,
    #[serde(default)]
    pub mcp_tool_scopes: Vec<ScheduleMcpScope>,
    #[serde(default = "default_true")]
    pub unload_after_run: bool,
    #[serde(default = "default_max_steps")]
    pub max_agent_steps: u32,
    #[serde(default = "default_timeout")]
    pub execution_timeout_seconds: u64,
    /// Optional new-file cap override for this task. `None` uses the tighter
    /// scheduled default (5 files per run).
    #[serde(default)]
    pub max_new_files_per_run: Option<u32>,
    /// Optional shell file-spike limit override. `None` uses 10 for scheduled runs.
    #[serde(default)]
    pub shell_new_file_spike_limit: Option<u32>,
    #[serde(default)]
    pub last_run_at: Option<u64>,
    #[serde(default)]
    pub last_status: Option<String>,
    #[serde(default)]
    pub last_error: Option<String>,
    #[serde(default)]
    pub last_session_id: Option<String>,
    /// Next due instant. Persisted so a restart can tell a normal tick from a
    /// missed run and so the UI can show a countdown.
    #[serde(default)]
    pub next_run_at: Option<u64>,
    #[serde(default)]
    pub created_at: u64,
    #[serde(default)]
    pub updated_at: u64,
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct ScheduleRunEvent {
    pub task_id: String,
    pub name: String,
    pub status: String,
    pub session_id: Option<String>,
    pub message: String,
    pub at: u64,
}

// ---------------------------------------------------------------------------
// Local time helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct LocalParts {
    year: i32,
    month: u32,
    day: u32,
    hour: u32,
    minute: u32,
    weekday: u32,
}

#[cfg(unix)]
fn local_parts(ms: u64) -> LocalParts {
    let seconds = (ms / 1000) as libc::time_t;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    let ptr = unsafe { libc::localtime_r(&seconds, &mut tm) };
    if ptr.is_null() {
        return utc_parts(ms);
    }
    LocalParts {
        year: tm.tm_year + 1900,
        month: (tm.tm_mon + 1) as u32,
        day: tm.tm_mday as u32,
        hour: tm.tm_hour as u32,
        minute: tm.tm_min as u32,
        weekday: tm.tm_wday as u32,
    }
}

#[cfg(unix)]
fn local_to_ms(year: i32, month: u32, day: u32, hour: u32, minute: u32) -> Option<u64> {
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    tm.tm_year = year - 1900;
    tm.tm_mon = month as i32 - 1;
    tm.tm_mday = day as i32;
    tm.tm_hour = hour as i32;
    tm.tm_min = minute as i32;
    tm.tm_sec = 0;
    tm.tm_isdst = -1;
    let value = unsafe { libc::mktime(&mut tm) };
    if value == -1 {
        None
    } else {
        Some((value as u64).saturating_mul(1000))
    }
}

/// UTC fallback for platforms without `localtime_r`/`mktime`.
fn utc_parts(ms: u64) -> LocalParts {
    let total_seconds = (ms / 1000) as i64;
    let days = total_seconds.div_euclid(86_400);
    let seconds_of_day = total_seconds.rem_euclid(86_400);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = (if m <= 2 { y + 1 } else { y }) as i32;
    // 1970-01-01 was a Thursday (4).
    let weekday = (days + 4).rem_euclid(7) as u32;
    LocalParts {
        year,
        month: m as u32,
        day: d as u32,
        hour: (seconds_of_day / 3600) as u32,
        minute: ((seconds_of_day % 3600) / 60) as u32,
        weekday,
    }
}

#[cfg(not(unix))]
fn local_parts(ms: u64) -> LocalParts {
    utc_parts(ms)
}

#[cfg(not(unix))]
fn local_to_ms(year: i32, month: u32, day: u32, hour: u32, minute: u32) -> Option<u64> {
    let y = if month <= 2 { year - 1 } else { year } as i64;
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let m = month as i64;
    let d = day as i64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    let ms = days
        .checked_mul(86_400)?
        .checked_add(i64::from(hour) * 3600 + i64::from(minute) * 60)?;
    if ms < 0 {
        None
    } else {
        Some((ms as u64).saturating_mul(1000))
    }
}

fn format_local_datetime(ms: u64) -> String {
    let parts = local_parts(ms);
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}",
        parts.year, parts.month, parts.day, parts.hour, parts.minute
    )
}

fn parse_daily_time(raw: &str) -> Option<(u32, u32)> {
    let trimmed = raw.trim();
    let (hour, minute) = trimmed.split_once(':')?;
    if hour.is_empty() || hour.len() > 2 || minute.len() != 2 {
        return None;
    }
    let hour: u32 = hour.parse().ok()?;
    let minute: u32 = minute.parse().ok()?;
    if hour > 23 || minute > 59 {
        return None;
    }
    Some((hour, minute))
}

fn day_allowed(days: &[u8], weekday: u32) -> bool {
    days.is_empty() || days.iter().any(|day| u32::from(*day) == weekday)
}

fn next_daily_after(now_ms: u64, daily_time: &str, days: &[u8]) -> Option<u64> {
    let (hour, minute) = parse_daily_time(daily_time)?;
    let base = local_parts(now_ms);
    for offset in 0..=8i64 {
        let candidate = local_to_ms(
            base.year,
            base.month,
            base.day + offset as u32,
            hour,
            minute,
        )?;
        if candidate <= now_ms {
            continue;
        }
        let weekday = local_parts(candidate).weekday;
        if day_allowed(days, weekday) {
            return Some(candidate);
        }
    }
    None
}

fn compute_next_run(task: &ScheduledTask, from_ms: u64) -> Option<u64> {
    match task.schedule_type.as_str() {
        "interval" => {
            let minutes = u64::from(task.interval_minutes.max(1));
            Some(from_ms.saturating_add(minutes.saturating_mul(60_000)))
        }
        "daily" => next_daily_after(from_ms, &task.daily_time, &task.days_of_week),
        "once" => task.once_at.filter(|at| *at > 0),
        _ => None,
    }
}

/// Advance a task's schedule after it was claimed or skipped. A one-time task
/// has no next run after it fires.
fn advance_after_claim(task: &ScheduledTask, now: u64) -> Option<u64> {
    match task.schedule_type.as_str() {
        "interval" => compute_next_run(task, now),
        "daily" => next_daily_after(now, &task.daily_time, &task.days_of_week),
        "once" => None,
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Validation and normalization
// ---------------------------------------------------------------------------

fn validate_id(id: &str) -> AppResult<()> {
    let valid = !id.is_empty()
        && id.len() <= 128
        && id
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '-' || ch == '_');
    if valid {
        Ok(())
    } else {
        Err(AppError::message("That schedule id is not valid."))
    }
}

fn normalize_finite(value: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value
    } else {
        fallback
    }
}

fn normalize_task(
    mut task: ScheduledTask,
    existing: Option<&ScheduledTask>,
    now: u64,
) -> AppResult<ScheduledTask> {
    task.name = truncate_line(task.name.trim(), 120).trim().to_string();
    if task.name.is_empty() {
        return Err(AppError::message("Give the scheduled task a name."));
    }
    task.starting_prompt = task.starting_prompt.trim().to_string();
    if task.starting_prompt.is_empty() {
        return Err(AppError::message(
            "Give the scheduled task a starting prompt.",
        ));
    }
    if task.starting_prompt.chars().count() > 20_000 {
        return Err(AppError::message(
            "The starting prompt is too long. Keep it under 20,000 characters.",
        ));
    }

    task.schedule_type = task.schedule_type.trim().to_ascii_lowercase();
    match task.schedule_type.as_str() {
        "interval" => {
            if task.interval_minutes == 0 || task.interval_minutes > 525_600 {
                return Err(AppError::message(
                    "Interval must be between 1 minute and 365 days.",
                ));
            }
        }
        "daily" => {
            let (hour, minute) = parse_daily_time(&task.daily_time).ok_or_else(|| {
                AppError::message("Daily time must use the HH:MM format, for example 08:30.")
            })?;
            task.daily_time = format!("{hour:02}:{minute:02}");
            let mut days: Vec<u8> = Vec::new();
            for day in task.days_of_week.drain(..) {
                if day <= 6 && !days.contains(&day) {
                    days.push(day);
                }
            }
            days.sort_unstable();
            task.days_of_week = days;
        }
        "once" => {
            if task.once_at.unwrap_or(0) == 0 {
                return Err(AppError::message(
                    "Choose a date and time for a one-time task.",
                ));
            }
        }
        other => {
            return Err(AppError::message(format!(
                "Unknown schedule type \"{other}\". Use \"interval\", \"daily\" or \"once\"."
            )))
        }
    }

    task.max_agent_steps = task
        .max_agent_steps
        .clamp(1, MAX_AGENT_STEPS_LIMIT);
    task.execution_timeout_seconds = task
        .execution_timeout_seconds
        .clamp(MIN_EXECUTION_TIMEOUT_SECS, MAX_EXECUTION_TIMEOUT_SECS);
    task.max_new_files_per_run = task.max_new_files_per_run.map(|value| value.min(500));
    task.shell_new_file_spike_limit =
        task.shell_new_file_spike_limit.map(|value| value.min(500));

    task.workspace_id = task.workspace_id.trim().to_string();
    if !task.workspace_id.is_empty() {
        let expanded = settings::expand_home(&task.workspace_id);
        let canonical = fs::canonicalize(&expanded).map_err(|err| {
            AppError::message(format!(
                "The workspace folder could not be opened: {} ({err})",
                expanded.display()
            ))
        })?;
        if !canonical.is_dir() {
            return Err(AppError::message(
                "The scheduled task workspace must be a folder.",
            ));
        }
        task.workspace_id = canonical.to_string_lossy().to_string();
    }

    let config = &mut task.engine_config;
    config.model_path = config.model_path.trim().to_string();
    config.remote_profile_id = config
        .remote_profile_id
        .take()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    config.remote_model_id = config
        .remote_model_id
        .take()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    for slot in [
        &mut config.mmproj_path,
        &mut config.draft_path,
        &mut config.mtp_path,
    ] {
        if let Some(value) = slot.as_mut() {
            *value = value.trim().to_string();
        }
    }
    config.draft_max = config.draft_max.map(|value| value.clamp(1, 64));
    config.context_size = config
        .context_size
        .map(|value| value.clamp(512, 1_048_576));
    config.temperature = normalize_finite(config.temperature, default_temperature())
        .clamp(0.0, 2.0);
    config.top_p = normalize_finite(config.top_p, default_top_p()).clamp(0.001, 1.0);
    config.top_k = config.top_k.clamp(1, 100);
    config.min_p = config
        .min_p
        .map(|value| normalize_finite(value, 0.0))
        .filter(|value| *value > 0.0)
        .map(|value| value.clamp(0.0, 1.0));
    config.repeat_penalty = config
        .repeat_penalty
        .map(|value| normalize_finite(value, 0.0))
        .filter(|value| *value > 0.0)
        .map(|value| value.clamp(0.1, 4.0));
    config.max_tokens = config
        .max_tokens
        .filter(|value| *value > 0)
        .map(|value| value.min(1_048_576));
    config.system_prompt = config.system_prompt.trim().to_string();

    let mut scopes: Vec<ScheduleMcpScope> = Vec::new();
    for mut scope in task.mcp_tool_scopes.drain(..) {
        scope.server_id = scope.server_id.trim().to_string();
        scope.server_name = scope.server_name.trim().to_string();
        scope.command = scope.command.trim().to_string();
        if scope.command.is_empty() {
            return Err(AppError::message(
                "An MCP tool scope has no server command. Remove it or set the server command in MCP Hub.",
            ));
        }
        scope.cwd = scope.cwd.trim().to_string();
        let mut tools: Vec<String> = Vec::new();
        for tool in scope.allowed_tools.drain(..) {
            let tool = tool.trim().to_string();
            if !tool.is_empty() && !tools.contains(&tool) {
                tools.push(tool);
            }
        }
        scope.allowed_tools = tools;
        if scopes.len() >= 32 {
            break;
        }
        scopes.push(scope);
    }
    task.mcp_tool_scopes = scopes;

    if task.id.trim().is_empty() {
        task.id = uuid::Uuid::new_v4().to_string();
    }
    validate_id(&task.id)?;
    task.schema_version = CURRENT_SCHEMA_VERSION;

    let created_at = existing
        .map(|item| item.created_at)
        .filter(|value| *value > 0)
        .unwrap_or(now);
    task.created_at = created_at;
    task.updated_at = now;
    task.last_run_at = existing.and_then(|item| item.last_run_at);
    task.last_status = existing.and_then(|item| item.last_status.clone());
    task.last_error = existing.and_then(|item| item.last_error.clone());
    task.last_session_id = existing.and_then(|item| item.last_session_id.clone());

    let schedule_changed = existing
        .map(|item| {
            item.schedule_type != task.schedule_type
                || item.interval_minutes != task.interval_minutes
                || item.daily_time != task.daily_time
                || item.days_of_week != task.days_of_week
                || item.once_at != task.once_at
        })
        .unwrap_or(true);
    let reenabled = existing
        .map(|item| !item.enabled && task.enabled)
        .unwrap_or(true);
    if existing.is_none() || schedule_changed || reenabled {
        task.next_run_at = compute_next_run(&task, now);
    } else {
        task.next_run_at = existing.and_then(|item| item.next_run_at);
    }

    Ok(task)
}

// ---------------------------------------------------------------------------
// Crash-safe store (one JSON file per task, newest backup in backups/)
// ---------------------------------------------------------------------------

pub struct ScheduleStore {
    root: PathBuf,
    save_lock: Mutex<()>,
}

impl ScheduleStore {
    pub fn load(root: PathBuf) -> Self {
        let _ = fs::create_dir_all(&root);
        let _ = fs::create_dir_all(root.join("backups"));
        Self {
            root,
            save_lock: Mutex::new(()),
        }
    }

    fn task_path(&self, id: &str) -> AppResult<PathBuf> {
        validate_id(id)?;
        Ok(self.root.join(format!("{id}.json")))
    }

    fn backup_path(&self, id: &str) -> AppResult<PathBuf> {
        validate_id(id)?;
        Ok(self.root.join("backups").join(format!("{id}.json")))
    }

    fn read_path(&self, path: &Path, expected_id: &str) -> AppResult<ScheduledTask> {
        let metadata = fs::metadata(path)?;
        if metadata.len() > MAX_SCHEDULE_BYTES {
            return Err(AppError::message("That scheduled task file is too large."));
        }
        let raw = fs::read_to_string(path)?;
        let mut task: ScheduledTask = serde_json::from_str(&raw)
            .map_err(|err| AppError::message(format!("Could not read that scheduled task: {err}")))?;
        if task.id != expected_id {
            return Err(AppError::message(
                "That scheduled task file does not match its id.",
            ));
        }
        if task.schema_version > CURRENT_SCHEMA_VERSION {
            return Err(AppError::message(format!(
                "That scheduled task uses a newer schema ({}).",
                task.schema_version
            )));
        }
        task.schema_version = CURRENT_SCHEMA_VERSION;
        Ok(task)
    }

    fn read(&self, id: &str) -> AppResult<ScheduledTask> {
        let path = self.task_path(id)?;
        match self.read_path(&path, id) {
            Ok(task) => Ok(task),
            Err(primary_error) => {
                // A crash between writes must not lose the last good copy.
                let backup = self.backup_path(id)?;
                let task = self.read_path(&backup, id).map_err(|_| primary_error)?;
                let _ = fs::copy(&backup, &path);
                Ok(task)
            }
        }
    }

    pub fn list(&self) -> Vec<ScheduledTask> {
        let Ok(entries) = fs::read_dir(&self.root) else {
            return Vec::new();
        };
        let mut tasks = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|value| value.to_str()) != Some("json") {
                continue;
            }
            let Some(id) = path.file_stem().and_then(|value| value.to_str()) else {
                continue;
            };
            if let Ok(task) = self.read(id) {
                tasks.push(task);
            }
        }
        tasks.sort_by(|left, right| {
            right
                .created_at
                .cmp(&left.created_at)
                .then_with(|| left.name.cmp(&right.name))
        });
        tasks
    }

    pub fn get(&self, id: &str) -> AppResult<Option<ScheduledTask>> {
        let path = self.task_path(id)?;
        if !path.exists() && !self.backup_path(id)?.exists() {
            return Ok(None);
        }
        self.read(id).map(Some)
    }

    pub fn save(&self, mut task: ScheduledTask) -> AppResult<ScheduledTask> {
        let _guard = self
            .save_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        validate_id(&task.id)?;
        task.schema_version = CURRENT_SCHEMA_VERSION;
        let path = self.task_path(&task.id)?;
        if path.exists() {
            let backup = self.backup_path(&task.id)?;
            if let Some(parent) = backup.parent() {
                let _ = fs::create_dir_all(parent);
            }
            // Keep the previous on-disk version before replacing it.
            let _ = fs::copy(&path, &backup);
        }
        let bytes = serde_json::to_vec_pretty(&task)
            .map_err(|err| AppError::message(format!("Could not encode that task: {err}")))?;
        if bytes.len() as u64 > MAX_SCHEDULE_BYTES {
            return Err(AppError::message(
                "That scheduled task is too large to save. Shorten the starting prompt.",
            ));
        }
        write_atomic(&path, &bytes)?;
        Ok(task)
    }

    pub fn delete(&self, id: &str) -> AppResult<bool> {
        let _guard = self
            .save_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let path = self.task_path(id)?;
        let removed = match fs::remove_file(&path) {
            Ok(()) => true,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => false,
            Err(err) => return Err(err.into()),
        };
        let _ = fs::remove_file(self.backup_path(id)?);
        Ok(removed)
    }
}

fn write_atomic(path: &Path, bytes: &[u8]) -> AppResult<()> {
    let temporary = path.with_file_name(format!(
        ".{}.{}.tmp",
        path.file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("schedule"),
        uuid::Uuid::new_v4().simple()
    ));
    fs::write(&temporary, bytes)?;
    #[cfg(windows)]
    {
        if path.exists() {
            fs::remove_file(path)?;
        }
    }
    match fs::rename(&temporary, path) {
        Ok(()) => Ok(()),
        Err(err) => {
            let _ = fs::remove_file(&temporary);
            Err(err.into())
        }
    }
}

// ---------------------------------------------------------------------------
// Manager (store + runtime queue/activity state)
// ---------------------------------------------------------------------------

pub struct ScheduleManager {
    store: ScheduleStore,
    queue: Mutex<VecDeque<String>>,
    active_task_id: Mutex<Option<String>>,
    active_run_id: Mutex<Option<String>>,
    stopped: AtomicBool,
    last_user_activity_ms: AtomicU64,
}

impl ScheduleManager {
    pub fn load(root: PathBuf) -> Self {
        Self {
            store: ScheduleStore::load(root),
            queue: Mutex::new(VecDeque::new()),
            active_task_id: Mutex::new(None),
            active_run_id: Mutex::new(None),
            stopped: AtomicBool::new(false),
            last_user_activity_ms: AtomicU64::new(0),
        }
    }

    pub fn list(&self) -> Vec<ScheduledTask> {
        self.store.list()
    }

    pub fn get(&self, id: &str) -> AppResult<Option<ScheduledTask>> {
        self.store.get(id)
    }

    pub fn save_task(&self, input: ScheduledTask) -> AppResult<ScheduledTask> {
        let now = now_ms();
        let existing = if input.id.trim().is_empty() {
            None
        } else {
            validate_id(input.id.trim())?;
            self.store.get(input.id.trim())?
        };
        let mut task = normalize_task(input, existing.as_ref(), now)?;
        // A schedule edit cancels a queued run of the old version; the user
        // will get the new schedule on its next due time or with Run Now.
        if let Ok(mut queue) = self.queue.lock() {
            queue.retain(|queued| queued != &task.id);
        }
        task.updated_at = now;
        self.store.save(task)
    }

    pub fn delete_task(&self, id: &str) -> AppResult<bool> {
        validate_id(id)?;
        if let Ok(mut queue) = self.queue.lock() {
            queue.retain(|queued| queued != id);
        }
        self.store.delete(id)
    }

    /// Mark user chat/agent activity. The unload-after-run rule keeps the model
    /// loaded when this is recent.
    pub fn note_user_activity(&self) {
        self.last_user_activity_ms
            .store(now_ms().max(1), Ordering::SeqCst);
    }

    pub fn last_user_activity_ms(&self) -> u64 {
        self.last_user_activity_ms.load(Ordering::SeqCst)
    }

    pub fn recent_user_activity(&self) -> bool {
        let last = self.last_user_activity_ms();
        last > 0 && now_ms().saturating_sub(last) < USER_ACTIVITY_IDLE_MS
    }

    fn enqueue(&self, id: &str) -> bool {
        if self.is_stopped() || self.is_active(id) {
            return false;
        }
        let Ok(mut queue) = self.queue.lock() else {
            return false;
        };
        if queue.iter().any(|queued| queued == id) {
            return false;
        }
        queue.push_back(id.to_string());
        true
    }

    fn has_queued(&self) -> bool {
        self.queue
            .lock()
            .map(|queue| !queue.is_empty())
            .unwrap_or(false)
    }

    fn dequeue(&self) -> Option<String> {
        self.queue
            .lock()
            .ok()
            .and_then(|mut queue| queue.pop_front())
    }

    fn is_active(&self, id: &str) -> bool {
        self.active_task_id
            .lock()
            .map(|active| active.as_deref() == Some(id))
            .unwrap_or(false)
    }

    fn has_active(&self) -> bool {
        self.active_task_id
            .lock()
            .map(|active| active.is_some())
            .unwrap_or(false)
    }

    fn set_active(&self, task_id: Option<String>, run_id: Option<String>) {
        if let Ok(mut active) = self.active_task_id.lock() {
            *active = task_id;
        }
        if let Ok(mut active) = self.active_run_id.lock() {
            *active = run_id;
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::SeqCst)
    }

    /// Stop scheduling new runs and return the active agent run id so the exit
    /// handler can cancel it.
    pub fn shutdown(&self) -> Option<String> {
        self.stopped.store(true, Ordering::SeqCst);
        if let Ok(mut queue) = self.queue.lock() {
            queue.clear();
        }
        self.active_run_id
            .lock()
            .ok()
            .and_then(|active| active.clone())
    }
}

// ---------------------------------------------------------------------------
// Tauri commands
// ---------------------------------------------------------------------------

#[tauri::command]
pub fn schedule_list(manager: State<'_, Arc<ScheduleManager>>) -> Vec<ScheduledTask> {
    manager.list()
}

#[tauri::command]
pub fn schedule_save(
    manager: State<'_, Arc<ScheduleManager>>,
    task: ScheduledTask,
) -> AppResult<ScheduledTask> {
    manager.save_task(task)
}

#[tauri::command]
pub fn schedule_delete(manager: State<'_, Arc<ScheduleManager>>, id: String) -> AppResult<bool> {
    manager.delete_task(&id)
}

/// Queue a task for immediate execution. It respects the same idle lock as a
/// timer, so Run Now never interrupts a streaming chat or an active agent run.
#[tauri::command(rename_all = "snake_case")]
pub fn schedule_run_now(
    manager: State<'_, Arc<ScheduleManager>>,
    id: String,
) -> AppResult<bool> {
    validate_id(&id)?;
    if manager.get(&id)?.is_none() {
        return Err(AppError::message("That scheduled task no longer exists."));
    }
    Ok(manager.enqueue(&id))
}

// ---------------------------------------------------------------------------
// Scheduler loop
// ---------------------------------------------------------------------------

pub async fn run_scheduler_loop(
    app: AppHandle,
    manager: Arc<ScheduleManager>,
    supervisor: Arc<EngineSupervisor>,
    settings_store: Arc<SettingsStore>,
    chat_store: Arc<ChatStore>,
    agent_manager: Arc<AgentManager>,
    approvals: Arc<ApprovalRuleStore>,
    knowledge: Arc<KnowledgeStore>,
    engine_manager: Arc<EngineManager>,
) {
    let mut next_scan = std::time::Instant::now();
    loop {
        if manager.is_stopped() {
            break;
        }
        if std::time::Instant::now() >= next_scan {
            next_scan = std::time::Instant::now() + SCAN_INTERVAL;
            scan_due_tasks(&app, &manager);
        }
        if manager.has_queued() && !manager.has_active() {
            let user_busy = engine_manager.active_chat_count() > 0
                || agent_manager.active_run_count() > 0;
            if !user_busy {
                if let Some(task_id) = manager.dequeue() {
                    // Mark the task active before the spawned future polls so
                    // this loop cannot dequeue a second task while the first
                    // one is loading its model or starting the agent.
                    manager.set_active(Some(task_id.clone()), None);
                    let app_for_task = app.clone();
                    let manager_for_task = manager.clone();
                    let supervisor_for_task = supervisor.clone();
                    let settings_for_task = settings_store.clone();
                    let chats_for_task = chat_store.clone();
                    let agent_for_task = agent_manager.clone();
                    let approvals_for_task = approvals.clone();
                    let knowledge_for_task = knowledge.clone();
                    let engine_for_task = engine_manager.clone();
                    tauri::async_runtime::spawn(async move {
                        execute_task(
                            &app_for_task,
                            &manager_for_task,
                            &supervisor_for_task,
                            &settings_for_task,
                            &chats_for_task,
                            &agent_for_task,
                            &approvals_for_task,
                            &knowledge_for_task,
                            &engine_for_task,
                            &task_id,
                        )
                        .await;
                    });
                    next_scan = std::time::Instant::now();
                }
            }
        }
        tokio::time::sleep(Duration::from_millis(1000)).await;
    }
}

fn scan_due_tasks(app: &AppHandle, manager: &ScheduleManager) {
    let now = now_ms();
    for mut task in manager.store.list() {
        if !task.enabled || manager.is_stopped() {
            continue;
        }
        let Some(due) = task.next_run_at else {
            continue;
        };
        if due > now {
            continue;
        }
        let late = now.saturating_sub(due);
        let missed = late > MISSED_GRACE_MS;
        if missed && !task.run_if_missed {
            task.last_run_at = Some(now);
            task.last_status = Some("skipped".into());
            task.last_error = Some(format!(
                "Missed while the app was not running (was due {}).",
                format_local_datetime(due)
            ));
            task.next_run_at = advance_after_claim(&task, now);
            task.updated_at = now;
            if let Err(err) = manager.store.save(task.clone()) {
                let _ = app.emit(
                    EVENT_RUN_FINISHED,
                    &ScheduleRunEvent {
                        task_id: task.id.clone(),
                        name: task.name.clone(),
                        status: "error".into(),
                        session_id: None,
                        message: format!("Could not record the skipped run: {err}"),
                        at: now,
                    },
                );
                continue;
            }
            let _ = app.emit(
                EVENT_RUN_FINISHED,
                &ScheduleRunEvent {
                    task_id: task.id.clone(),
                    name: task.name.clone(),
                    status: "skipped".into(),
                    session_id: None,
                    message: "Missed run skipped".into(),
                    at: now,
                },
            );
            continue;
        }
        // Claim the task before queueing so a later tick cannot queue it twice.
        task.next_run_at = advance_after_claim(&task, now);
        task.updated_at = now;
        if let Err(err) = manager.store.save(task.clone()) {
            let _ = app.emit(
                EVENT_RUN_FINISHED,
                &ScheduleRunEvent {
                    task_id: task.id.clone(),
                    name: task.name.clone(),
                    status: "error".into(),
                    session_id: None,
                    message: format!("Could not claim the scheduled task: {err}"),
                    at: now,
                },
            );
            continue;
        }
        let queued = manager.enqueue(&task.id);
        if queued || manager.is_active(&task.id) {
            let _ = app.emit(
                EVENT_RUN_QUEUED,
                &ScheduleRunEvent {
                    task_id: task.id.clone(),
                    name: task.name.clone(),
                    status: "queued".into(),
                    session_id: None,
                    message: if missed {
                        "Missed run queued (runIfMissed)".into()
                    } else {
                        "Due".into()
                    },
                    at: now,
                },
            );
        }
    }
}

// ---------------------------------------------------------------------------
// JIT model loading and readiness
// ---------------------------------------------------------------------------

fn same_model_path(left: &str, right: &Path) -> bool {
    let left = settings::expand_home(left.trim());
    if left.as_os_str().is_empty() {
        return false;
    }
    let left = fs::canonicalize(&left).unwrap_or(left);
    left == right
}

async fn wait_for_ready(
    supervisor: &Arc<EngineSupervisor>,
    kind: EngineKind,
    target: &Path,
) -> AppResult<()> {
    let started = std::time::Instant::now();
    let mut saw_loading = false;
    loop {
        let snapshot = supervisor.snapshot().await;
        match snapshot.status {
            EngineStatus::Ready => {
                if let Some(active) = supervisor.active_info().await {
                    if active.kind == kind && same_model_path(&active.model, target) {
                        return Ok(());
                    }
                }
                return Err(AppError::message(
                    "The engine reported ready for a different model than the scheduled task asked for.",
                ));
            }
            EngineStatus::Disconnected => {
                if saw_loading || started.elapsed() > Duration::from_secs(2) {
                    return Err(AppError::message(format!(
                        "The engine stopped while loading the scheduled task's model: {}",
                        snapshot.detail
                    )));
                }
            }
            _ => saw_loading = true,
        }
        if started.elapsed() > ENGINE_READY_TIMEOUT {
            return Err(AppError::message(format!(
                "The engine did not become ready within {}s. Check the engine log.",
                ENGINE_READY_TIMEOUT.as_secs()
            )));
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
}

/// Resolve the Remote Link profile a task targets, applying the task's model
/// and context overrides without writing them back to the saved profile.
fn configured_remote_profile(
    base: &AppSettings,
    task: &ScheduledTask,
) -> AppResult<settings::RemoteProfile> {
    let profile_id = task
        .engine_config
        .remote_profile_id
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .or_else(|| {
            base.active_remote_profile_id
                .as_deref()
                .map(str::trim)
                .filter(|value| !value.is_empty())
        })
        .ok_or_else(|| {
            AppError::message(
                "This scheduled task targets a Remote Link but has no Remote Link profile. Choose a profile in the schedule editor.",
            )
        })?;
    let mut profile = base.remote_profile(profile_id).cloned().ok_or_else(|| {
        AppError::message(format!(
            "The scheduled task's Remote Link profile \"{profile_id}\" no longer exists."
        ))
    })?;
    if let Some(model) = task
        .engine_config
        .remote_model_id
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        profile.default_model = Some(model.to_string());
    }
    if let Some(context) = task.engine_config.context_size {
        profile.context_window_override = Some(context.clamp(512, 1_048_576));
    }
    Ok(profile)
}

async fn wait_for_remote_ready(
    supervisor: &Arc<EngineSupervisor>,
    expected_model: Option<&str>,
) -> AppResult<()> {
    let started = std::time::Instant::now();
    loop {
        let snapshot = supervisor.snapshot().await;
        match snapshot.status {
            EngineStatus::Ready => {
                if let Some(active) = supervisor.active_info().await {
                    if active.kind == EngineKind::Remote
                        && expected_model
                            .map(|expected| active.model == expected)
                            .unwrap_or(true)
                    {
                        return Ok(());
                    }
                }
                return Err(AppError::message(
                    "The Remote Link answered for a different model than the scheduled task asked for.",
                ));
            }
            EngineStatus::Disconnected => {
                return Err(AppError::message(format!(
                    "The Remote Link stopped: {}",
                    snapshot.detail
                )));
            }
            _ => {}
        }
        if started.elapsed() > ENGINE_READY_TIMEOUT {
            return Err(AppError::message(format!(
                "The Remote Link did not become ready within {}s.",
                ENGINE_READY_TIMEOUT.as_secs()
            )));
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}

/// Make sure the task's engine and model are loaded and ready. Returns
/// immediately when the configured model is already active; otherwise stops
/// the previous engine and launches the task's model with its mmproj and
/// speculative decoder overrides.
async fn ensure_engine_ready(
    app: &AppHandle,
    supervisor: &Arc<EngineSupervisor>,
    settings_store: &Arc<SettingsStore>,
    task: &ScheduledTask,
) -> AppResult<()> {
    let kind = task.engine_config.engine;
    let base = settings_store.get();
    if kind == EngineKind::Remote {
        let profile = configured_remote_profile(&base, task)?;
        let profile_id = profile.id.clone();
        // A saved TTS, embedding or image default is replaced by a chat model
        // during the handshake, so the task must accept the resolved model
        // instead of waiting for the non-chat id.
        let expected_model = remote::expected_chat_model(profile.default_model.as_deref());
        let expected_base = remote::normalize_base_url(&profile.base_url).ok();
        let active = supervisor.active_info().await;
        if let Some(active) = active.as_ref() {
            if active.kind == EngineKind::Remote
                && supervisor.snapshot().await.status == EngineStatus::Ready
                && expected_base.as_deref() == active.base_url.as_deref()
            {
                let same_model = expected_model
                    .as_deref()
                    .map(|expected| active.model == expected)
                    .unwrap_or(true);
                if same_model {
                    return Ok(());
                }
            }
        }
        let mut next = base.clone();
        match next
            .remote_profiles
            .iter_mut()
            .find(|existing| existing.id == profile.id)
        {
            Some(existing) => *existing = profile.clone(),
            None => next.remote_profiles.push(profile.clone()),
        }
        next.active_remote_profile_id = Some(profile_id);
        if active.is_some() {
            supervisor
                .switch(app, &next, None)
                .await
                .map_err(|err| {
                    AppError::message(format!("Could not stop the previous engine: {err}"))
                })?;
        }
        supervisor
            .switch(app, &next, Some(EngineKind::Remote))
            .await
            .map_err(|err| AppError::message(format!("Could not connect the Remote Link: {err}")))?;
        return wait_for_remote_ready(supervisor, expected_model.as_deref()).await;
    }
    let raw_model = {
        let configured = task.engine_config.model_path.trim();
        if configured.is_empty() {
            match kind {
                EngineKind::Janas => base.model_path.trim().to_string(),
                EngineKind::Llama => base.llama_model_path.trim().to_string(),
                EngineKind::Remote => String::new(),
            }
        } else {
            configured.to_string()
        }
    };
    if raw_model.is_empty() {
        return Err(AppError::message(format!(
            "This task has no {} model configured. Choose a model in the schedule editor.",
            kind.label()
        )));
    }
    let expanded = settings::expand_home(&raw_model);
    let target = fs::canonicalize(&expanded).unwrap_or_else(|_| expanded.clone());
    if !target.is_file() {
        return Err(AppError::message(format!(
            "The scheduled task's model file is missing: {}",
            target.display()
        )));
    }

    let active = supervisor.active_info().await;
    if let Some(active) = active.as_ref() {
        if active.kind == kind && same_model_path(&active.model, &target) {
            let snapshot = supervisor.snapshot().await;
            match snapshot.status {
                EngineStatus::Ready => return Ok(()),
                // A crashed or stopped engine still has stale active info
                // until the monitor clears it; fall through and start it again.
                EngineStatus::Disconnected => {}
                _ => return wait_for_ready(supervisor, kind, &target).await,
            }
        }
    }

    let mut next = base.clone();
    settings::activate_model(&mut next, &target.to_string_lossy())
        .map_err(|err| AppError::message(format!("Could not prepare the model: {err}")))?;

    match kind {
        EngineKind::Llama => {
            if let Some(value) = &task.engine_config.mmproj_path {
                next.llama_mmproj_path = if value.trim().is_empty() {
                    String::new()
                } else {
                    settings::expand_home(value.trim())
                        .to_string_lossy()
                        .to_string()
                };
            }
            if let Some(value) = &task.engine_config.draft_path {
                next.llama_draft_path = if value.trim().is_empty() {
                    String::new()
                } else {
                    settings::expand_home(value.trim())
                        .to_string_lossy()
                        .to_string()
                };
            }
            if let Some(value) = &task.engine_config.mtp_path {
                next.llama_mtp_path = if value.trim().is_empty() {
                    String::new()
                } else {
                    settings::expand_home(value.trim())
                        .to_string_lossy()
                        .to_string()
                };
            }
            if let Some(value) = task.engine_config.draft_max {
                next.llama_draft_max = value.clamp(1, 64);
            }
            if let Some(value) = task.engine_config.context_size {
                next.llama_ctx_size = value.clamp(512, 1_048_576);
            }
            if !next.llama_mtp_path.trim().is_empty() && next.llama_mtp_mode == "off" {
                next.llama_mtp_mode = "auto".into();
            }
        }
        EngineKind::Janas => {
            if let Some(value) = task.engine_config.context_size {
                next.ctx_size = value.clamp(512, 1_048_576);
            }
        }
        EngineKind::Remote => {}
    }

    // The supervisor treats a same-kind switch as a no-op, which is right for
    // the Start button but wrong when the model changes. Stop first so the
    // task's model is always launched.
    if active.is_some() {
        supervisor
            .switch(app, &next, None)
            .await
            .map_err(|err| AppError::message(format!("Could not stop the previous engine: {err}")))?;
    }
    supervisor
        .switch(app, &next, Some(kind))
        .await
        .map_err(|err| AppError::message(format!("Could not start {}: {err}", kind.label())))?;
    wait_for_ready(supervisor, kind, &target).await
}

// ---------------------------------------------------------------------------
// Execution
// ---------------------------------------------------------------------------

fn build_agent_request(task: &ScheduledTask, run_id: &str, session_id: &str) -> AgentRequest {
    let config = &task.engine_config;
    let mcp_servers = task
        .mcp_tool_scopes
        .iter()
        .filter(|scope| !scope.command.trim().is_empty())
        .map(|scope| McpServerSpec {
            name: if scope.server_name.trim().is_empty() {
                scope.server_id.clone()
            } else {
                scope.server_name.clone()
            },
            command: scope.command.trim().to_string(),
            args: scope.args.clone(),
            env: scope.env.clone(),
            cwd: scope.cwd.clone(),
            auto_approve: false,
            allowed_tools: Some(scope.allowed_tools.clone()),
        })
        .collect();
    AgentRequest {
        run_id: run_id.to_string(),
        conversation_id: session_id.to_string(),
        goal: task.starting_prompt.trim().to_string(),
        history: Vec::new(),
        system_prompt: if config.system_prompt.trim().is_empty() {
            None
        } else {
            Some(config.system_prompt.trim().to_string())
        },
        temperature: config.temperature,
        top_p: config.top_p,
        top_k: Some(config.top_k),
        min_p: config.min_p,
        repeat_penalty: config.repeat_penalty,
        thinking: config.thinking,
        max_tokens: config.max_tokens,
        max_iterations: task
            .max_agent_steps
            .clamp(1, MAX_AGENT_STEPS_LIMIT),
        runtime_budget_secs: task
            .execution_timeout_seconds
            .clamp(MIN_EXECUTION_TIMEOUT_SECS, MAX_EXECUTION_TIMEOUT_SECS),
        token_budget: 0,
        approval_policy: config.approval_policy,
        workspace_root: task.workspace_id.clone(),
        planning_step: true,
        auto_compact: true,
        compaction_threshold: 0.75,
        web_search: false,
        verify_command: String::new(),
        mcp_servers,
        rag_collections: Vec::new(),
        rag_top_k: None,
        rag_max_tokens: None,
        unattended: true,
        max_new_files_per_run: Some(task.max_new_files_per_run.unwrap_or(5).min(500)),
        max_mutations_per_run: None,
        shell_new_file_spike_limit: Some(
            task.shell_new_file_spike_limit.unwrap_or(10).min(500),
        ),
        strict_read_before_edit: None,
        post_edit_syntax_check: None,
    }
}

fn tail_chars(text: &str, max: usize) -> String {
    let count = text.chars().count();
    if count <= max {
        text.to_string()
    } else {
        text.chars().skip(count - max).collect()
    }
}

/// Reconstructs the same trace shape the live Agent card builds from events.
struct TraceState {
    run_id: String,
    max_iterations: u32,
    workspace_root: String,
    started_at: u64,
    plan: Vec<String>,
    steps: Vec<Value>,
    compactions: Vec<Value>,
    live_text: String,
    live_reasoning: String,
    notice: Option<String>,
    error: Option<String>,
    stop_reason: Option<String>,
    status: String,
    iterations: u32,
    final_content: String,
    changed_files: u32,
    changes: Vec<Value>,
    handoff_written: bool,
    rag_sources: Vec<Value>,
    finished_at: Option<u64>,
}

impl TraceState {
    fn new(run_id: &str, max_iterations: u32, workspace_root: String, started_at: u64) -> Self {
        Self {
            run_id: run_id.to_string(),
            max_iterations,
            workspace_root,
            started_at,
            plan: Vec::new(),
            steps: Vec::new(),
            compactions: Vec::new(),
            live_text: String::new(),
            live_reasoning: String::new(),
            notice: None,
            error: None,
            stop_reason: None,
            status: "running".into(),
            iterations: 0,
            final_content: String::new(),
            changed_files: 0,
            changes: Vec::new(),
            handoff_written: false,
            rag_sources: Vec::new(),
            finished_at: None,
        }
    }

    fn observe(&mut self, name: &str, payload: &Value) {
        match name {
            "agent:plan" => {
                if let Some(plan) = payload.get("plan").and_then(Value::as_array) {
                    self.plan = plan
                        .iter()
                        .filter_map(Value::as_str)
                        .take(20)
                        .map(str::to_string)
                        .collect();
                }
            }
            "agent:thought" => {
                let delta = payload
                    .get("delta")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let reasoning = payload
                    .get("reasoning")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                self.live_text = tail_chars(&format!("{}{}", self.live_text, delta), 8_000);
                self.live_reasoning =
                    tail_chars(&format!("{}{}", self.live_reasoning, reasoning), 4_000);
                self.notice = None;
            }
            "agent:tool_start" => {
                let thought = if !self.live_text.is_empty() {
                    tail_chars(&self.live_text, 4_000)
                } else {
                    tail_chars(&self.live_reasoning, 4_000)
                };
                let requires_approval = payload
                    .get("requires_approval")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let step = json!({
                    "id": payload.get("step_id").and_then(Value::as_str).unwrap_or_default(),
                    "iteration": payload.get("iteration").and_then(Value::as_u64).unwrap_or(0),
                    "thought": thought,
                    "tool": payload.get("tool").and_then(Value::as_str).unwrap_or("tool"),
                    "arguments": payload.get("arguments").and_then(Value::as_str).unwrap_or("{}"),
                    "risk": payload.get("risk").and_then(Value::as_str).unwrap_or("read_only"),
                    "status": if requires_approval { "awaiting_approval" } else { "running" },
                    "output": Value::Null,
                    "duration_ms": Value::Null,
                    "truncated": false,
                    "created_at": now_ms(),
                    "subagent": Value::Null,
                });
                self.steps.push(step);
                if self.steps.len() > 60 {
                    self.steps.remove(0);
                }
                self.live_text.clear();
                self.live_reasoning.clear();
                self.notice = None;
            }
            "agent:tool_result" => {
                let step_id = payload
                    .get("step_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let ok = payload.get("ok").and_then(Value::as_bool).unwrap_or(false);
                let rejected = payload
                    .get("rejected")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let blocked = payload
                    .get("blocked")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let status = if ok {
                    "succeeded"
                } else if rejected {
                    "rejected"
                } else if blocked {
                    "blocked"
                } else {
                    "failed"
                };
                if let Some(step) = self.steps.iter_mut().rev().find(|step| {
                    step.get("id").and_then(Value::as_str) == Some(step_id)
                }) {
                    step["status"] = json!(status);
                    step["output"] = payload
                        .get("output")
                        .cloned()
                        .unwrap_or_else(|| Value::String(String::new()));
                    step["duration_ms"] = payload
                        .get("duration_ms")
                        .cloned()
                        .unwrap_or(Value::Null);
                    step["truncated"] = json!(payload
                        .get("truncated")
                        .and_then(Value::as_bool)
                        .unwrap_or(false));
                    step["subagent"] = payload.get("subagent").cloned().unwrap_or(Value::Null);
                }
            }
            "agent:context_compacted" => {
                let compaction = json!({
                    "id": format!("{}-{}", self.run_id, now_ms()),
                    "dropped_messages": payload.get("dropped_messages").and_then(Value::as_u64).unwrap_or(0),
                    "estimated_tokens": payload.get("estimated_tokens").and_then(Value::as_u64).unwrap_or(0),
                    "context_window": payload.get("context_window").and_then(Value::as_u64).unwrap_or(0),
                    "summary": payload.get("summary").and_then(Value::as_str).unwrap_or_default(),
                    "pinned": payload.get("pinned").and_then(Value::as_bool).unwrap_or(false),
                    "pinned_files": payload.get("pinned_files").cloned().unwrap_or_else(|| json!([])),
                    "pinned_chars": payload.get("pinned_chars").and_then(Value::as_u64).unwrap_or(0),
                    "memory": payload.get("memory").and_then(Value::as_str).unwrap_or_default(),
                    "handoff_written": payload.get("handoff_written").and_then(Value::as_bool).unwrap_or(false),
                    "created_at": now_ms(),
                });
                self.compactions.push(compaction);
                if self.compactions.len() > 12 {
                    self.compactions.remove(0);
                }
            }
            "agent:notice" => {
                if let Some(message) = payload.get("message").and_then(Value::as_str) {
                    self.notice = Some(message.to_string());
                }
            }
            "agent:error" => {
                if let Some(message) = payload.get("message").and_then(Value::as_str) {
                    self.error = Some(message.to_string());
                }
            }
            "agent:done" => {
                if let Some(status) = payload.get("status").and_then(Value::as_str) {
                    self.status = status.to_string();
                }
                if let Some(iterations) = payload.get("iterations").and_then(Value::as_u64) {
                    self.iterations = iterations as u32;
                }
                if payload.get("stop_reason").is_some_and(|value| !value.is_null()) {
                    self.stop_reason = payload
                        .get("stop_reason")
                        .and_then(Value::as_str)
                        .map(str::to_string);
                }
                if let Some(content) = payload.get("final_content").and_then(Value::as_str) {
                    self.final_content = content.to_string();
                }
                if let Some(changed) = payload.get("changed_files").and_then(Value::as_u64) {
                    self.changed_files = changed as u32;
                }
                if let Some(changes) = payload.get("changes").and_then(Value::as_array) {
                    self.changes = changes.clone();
                }
                if let Some(root) = payload.get("workspace_root").and_then(Value::as_str) {
                    if !root.is_empty() {
                        self.workspace_root = root.to_string();
                    }
                }
                if let Some(sources) = payload.get("rag_sources").and_then(Value::as_array) {
                    self.rag_sources = sources.clone();
                }
                self.handoff_written = payload
                    .get("handoff_written")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
            }
            _ => {}
        }
    }

    fn apply_summary(&mut self, summary: &AgentRunSummary, finished_at: u64) {
        if summary.status != "completed" || self.status == "running" {
            self.status = summary.status.clone();
        }
        self.iterations = summary.iterations;
        self.stop_reason = summary.stop_reason.clone();
        if !summary.final_content.is_empty() {
            self.final_content = summary.final_content.clone();
        }
        if let Some(error) = &summary.error {
            self.error = Some(error.clone());
        }
        self.changed_files = summary.changed_files;
        self.changes = serde_json::to_value(&summary.changes)
            .ok()
            .and_then(|value| value.as_array().cloned())
            .unwrap_or_default();
        if let Some(root) = &summary.workspace_root {
            self.workspace_root = root.clone();
        }
        self.handoff_written = summary.handoff_written;
        self.rag_sources = serde_json::to_value(&summary.rag_sources)
            .ok()
            .and_then(|value| value.as_array().cloned())
            .unwrap_or_default();
        self.finished_at = Some(finished_at);
    }

    fn fail(&mut self, message: &str, finished_at: u64) {
        self.status = "error".into();
        self.error = Some(message.to_string());
        self.finished_at = Some(finished_at);
    }

    fn build(&self) -> (Value, String, String, Option<String>, Vec<Value>) {
        let status = if self.status.trim().is_empty() {
            "error".to_string()
        } else {
            self.status.clone()
        };
        let error_message = self.error.clone().or_else(|| {
            if status == "completed" {
                None
            } else {
                self.stop_reason
                    .clone()
                    .or_else(|| Some(format!("The run ended with status {status}.")))
            }
        });
        let final_content = if !self.final_content.trim().is_empty() {
            self.final_content.clone()
        } else if status == "completed" {
            "The scheduled run finished without a reply.".to_string()
        } else {
            error_message
                .clone()
                .unwrap_or_else(|| format!("The scheduled run ended with status {status}."))
        };
        let trace = json!({
            "run_id": self.run_id,
            "status": status,
            "iterations": self.iterations,
            "max_iterations": self.max_iterations,
            "plan": self.plan,
            "steps": self.steps,
            "compactions": self.compactions,
            "pending": Value::Null,
            "live_text": "",
            "live_reasoning": "",
            "notice": self.notice,
            "error": error_message,
            "stop_reason": self.stop_reason,
            "undo_available": self.changed_files > 0,
            "undone": false,
            "undo_error": Value::Null,
            "undo_summary": Value::Null,
            "undo_files": [],
            "changes": self.changes,
            "workspace_root": self.workspace_root,
            "handoff_written": self.handoff_written,
            "started_at": self.started_at,
            "finished_at": self.finished_at.unwrap_or_else(now_ms),
        });
        (
            trace,
            final_content,
            status,
            error_message,
            self.rag_sources.clone(),
        )
    }
}

fn build_auto_session(
    task: &ScheduledTask,
    session_id: &str,
    run_id: &str,
    started_at: u64,
) -> StoredSession {
    let title = format!(
        "[Auto] {} - {}",
        truncate_line(task.name.trim(), 60),
        format_local_datetime(started_at)
    );
    let user_message = json!({
        "id": uuid::Uuid::new_v4().simple().to_string(),
        "role": "user",
        "content": task.starting_prompt.trim(),
        "reasoning": "",
        "created_at": started_at,
    });
    let mut trace = TraceState::new(
        run_id,
        task.max_agent_steps,
        task.workspace_id.clone(),
        started_at,
    );
    trace.status = "running".into();
    let (trace_json, _, _, _, _) = trace.build();
    let assistant_message = json!({
        "id": run_id,
        "role": "assistant",
        "content": "",
        "reasoning": "",
        "created_at": started_at,
        "agentTrace": trace_json,
    });
    let mut extra = serde_json::Map::new();
    extra.insert("workspace_root".into(), json!(task.workspace_id));
    extra.insert(
        "mcp_server_ids".into(),
        json!(task
            .mcp_tool_scopes
            .iter()
            .map(|scope| scope.server_id.clone())
            .collect::<Vec<_>>()),
    );
    let mut names = serde_json::Map::new();
    for scope in &task.mcp_tool_scopes {
        if !scope.server_id.trim().is_empty() && !scope.server_name.trim().is_empty() {
            names.insert(scope.server_id.clone(), json!(scope.server_name));
        }
    }
    extra.insert("mcp_server_names".into(), Value::Object(names));
    extra.insert("auto_schedule_id".into(), json!(task.id));
    StoredSession {
        id: session_id.to_string(),
        schema_version: 2,
        title,
        created_at: started_at,
        updated_at: started_at,
        pinned: false,
        messages: vec![user_message, assistant_message],
        archived_messages: Vec::new(),
        pinned_context: Vec::new(),
        evicted_context_ids: Vec::new(),
        extra,
    }
}

async fn execute_task(
    app: &AppHandle,
    manager: &Arc<ScheduleManager>,
    supervisor: &Arc<EngineSupervisor>,
    settings_store: &Arc<SettingsStore>,
    chat_store: &Arc<ChatStore>,
    agent_manager: &Arc<AgentManager>,
    approvals: &Arc<ApprovalRuleStore>,
    knowledge: &Arc<KnowledgeStore>,
    engine_manager: &Arc<EngineManager>,
    task_id: &str,
) {
    let Ok(Some(task)) = manager.get(task_id) else {
        manager.set_active(None, None);
        return;
    };
    if manager.is_stopped() {
        manager.set_active(None, None);
        return;
    }
    let run_id = uuid::Uuid::new_v4().to_string();
    let session_id = uuid::Uuid::new_v4().simple().to_string();
    let started_at = now_ms();
    let timeout_secs = task
        .execution_timeout_seconds
        .clamp(MIN_EXECUTION_TIMEOUT_SECS, MAX_EXECUTION_TIMEOUT_SECS);
    manager.set_active(Some(task.id.clone()), Some(run_id.clone()));

    let _ = app.emit(
        EVENT_RUN_STARTED,
        &ScheduleRunEvent {
            task_id: task.id.clone(),
            name: task.name.clone(),
            status: "started".into(),
            session_id: Some(session_id.clone()),
            message: format!("Scheduled task started: {}", task.name),
            at: started_at,
        },
    );

    // Save the isolated audit session before loading the model, so even a
    // failed launch leaves a visible record in the chat history.
    let mut session = build_auto_session(&task, &session_id, &run_id, started_at);
    if let Err(err) = chat_store.save(session.clone()) {
        session = build_auto_session(&task, &session_id, &run_id, started_at);
        let _ = app.emit(
            EVENT_RUN_FINISHED,
            &ScheduleRunEvent {
                task_id: task.id.clone(),
                name: task.name.clone(),
                status: "error".into(),
                session_id: Some(session_id.clone()),
                message: format!("Could not create the audit chat session: {err}"),
                at: now_ms(),
            },
        );
    }

    let collector = Arc::new(Mutex::new(TraceState::new(
        &run_id,
        task.max_agent_steps,
        task.workspace_id.clone(),
        started_at,
    )));
    let mut summary: Option<AgentRunSummary> = None;
    let mut failure: Option<String> = None;
    let mut timed_out = false;

    match ensure_engine_ready(app, supervisor, settings_store, &task).await {
        Ok(()) => {
            let request = build_agent_request(&task, &run_id, &session_id);
            let observer: AgentEventObserver = {
                let collector = collector.clone();
                Arc::new(move |name, payload| {
                    if let Ok(mut state) = collector.lock() {
                        state.observe(name, payload);
                    }
                })
            };
            match agent::spawn_unattended_run(
                app,
                agent_manager.clone(),
                supervisor.clone(),
                settings_store.clone(),
                approvals.clone(),
                knowledge.clone(),
                request,
                observer,
            )
            .await
            {
                Ok(mut handle) => {
                    let timeout = Duration::from_secs(timeout_secs);
                    match tokio::time::timeout(timeout, &mut handle).await {
                        Ok(joined) => match joined {
                            Ok(run_summary) => summary = Some(run_summary),
                            Err(err) => {
                                failure = Some(format!("The agent task stopped unexpectedly: {err}"))
                            }
                        },
                        Err(_) => {
                            timed_out = true;
                            agent_manager.cancel(&run_id);
                            if let Ok(Ok(run_summary)) =
                                tokio::time::timeout(Duration::from_secs(10), &mut handle).await
                            {
                                summary = Some(run_summary);
                            }
                        }
                    }
                }
                Err(err) => failure = Some(err.to_string()),
            }
        }
        Err(err) => failure = Some(err.to_string()),
    }

    let finished_at = now_ms();
    let (trace, final_content, run_status, trace_error, rag_sources) = {
        let mut state = collector
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match summary.as_ref() {
            Some(run_summary) => {
                state.apply_summary(run_summary, finished_at);
                // Cancelling a timed-out run returns an "aborted" summary.
                // Record the timeout itself so the audit trace says why the
                // run stopped, matching the task's lastStatus error.
                if timed_out {
                    let message = format!(
                        "The task exceeded its {timeout_secs}s execution timeout and was stopped."
                    );
                    state.status = "error".into();
                    state.error = Some(message);
                    state.finished_at = Some(finished_at);
                }
            }
            None => {
                let message = if timed_out {
                    format!(
                        "The task exceeded its {timeout_secs}s execution timeout and was stopped."
                    )
                } else {
                    failure
                        .clone()
                        .unwrap_or_else(|| "The scheduled run failed.".into())
                };
                state.fail(&message, finished_at);
            }
        }
        state.build()
    };

    let success = summary
        .as_ref()
        .map(|run_summary| run_summary.status == "completed")
        .unwrap_or(false)
        && failure.is_none()
        && !timed_out
        && run_status == "completed";
    let last_error = if success {
        None
    } else if timed_out {
        Some(format!(
            "The task exceeded its {timeout_secs}s execution timeout and was stopped."
        ))
    } else {
        failure
            .clone()
            .or_else(|| summary.as_ref().and_then(|item| item.error.clone()))
            .or(trace_error)
            .or_else(|| {
                summary
                    .as_ref()
                    .and_then(|item| item.stop_reason.clone())
                    .map(|reason| format!("The run stopped: {reason}"))
            })
            .or_else(|| {
                summary
                    .as_ref()
                    .map(|item| format!("The run ended with status {}.", item.status))
            })
            .or_else(|| Some(format!("The run ended with status {run_status}.")))
    };

    // Update the audit session with the final reply and trace.
    if let Some(message) = session.messages.get_mut(1) {
        message["content"] = json!(final_content);
        message["agentTrace"] = trace;
        if !rag_sources.is_empty() {
            message["rag_sources"] = Value::Array(rag_sources);
        }
    }
    session.updated_at = finished_at;
    if let Err(err) = chat_store.save(session) {
        let _ = app.emit(
            EVENT_RUN_FINISHED,
            &ScheduleRunEvent {
                task_id: task.id.clone(),
                name: task.name.clone(),
                status: "error".into(),
                session_id: Some(session_id.clone()),
                message: format!("Could not save the audit chat session: {err}"),
                at: finished_at,
            },
        );
    }

    // Update the task from the newest stored copy so a concurrent edit keeps
    // its schedule changes; only the run-result fields are replaced.
    let mut unload_after_run = task.unload_after_run;
    match manager.store.get(&task.id) {
        Ok(Some(mut latest)) => {
            latest.last_run_at = Some(finished_at);
            latest.last_status = Some(if success { "success" } else { "error" }.to_string());
            latest.last_error = last_error.clone();
            latest.last_session_id = Some(session_id.clone());
            latest.updated_at = finished_at;
            if latest.schedule_type == "once" {
                latest.next_run_at = None;
            }
            unload_after_run = latest.unload_after_run;
            if let Err(err) = manager.store.save(latest) {
                let _ = app.emit(
                    EVENT_RUN_FINISHED,
                    &ScheduleRunEvent {
                        task_id: task.id.clone(),
                        name: task.name.clone(),
                        status: "error".into(),
                        session_id: Some(session_id.clone()),
                        message: format!("Could not save the task status: {err}"),
                        at: finished_at,
                    },
                );
            }
        }
        // The user deleted the timer while it was running. Keep the audit
        // chat and its result, but never recreate the deleted task file.
        Ok(None) => {}
        Err(err) => {
            let _ = app.emit(
                EVENT_RUN_FINISHED,
                &ScheduleRunEvent {
                    task_id: task.id.clone(),
                    name: task.name.clone(),
                    status: "error".into(),
                    session_id: Some(session_id.clone()),
                    message: format!("Could not read the task status: {err}"),
                    at: finished_at,
                },
            );
        }
    }

    // Free VRAM/RAM after the run unless the user was active in the last five
    // minutes or another chat/agent turn currently owns the engine. Keep the
    // task active until the engine stop finishes so the scheduler cannot
    // dequeue the next task onto an engine that is about to shut down.
    if unload_after_run
        && !manager.is_stopped()
        && !manager.recent_user_activity()
        && engine_manager.active_chat_count() == 0
        && agent_manager.active_run_count() == 0
    {
        let settings = settings_store.get();
        let _ = supervisor.switch(app, &settings, None).await;
    }

    manager.set_active(None, None);

    let _ = app.emit(
        EVENT_RUN_FINISHED,
        &ScheduleRunEvent {
            task_id: task.id.clone(),
            name: task.name.clone(),
            status: if success { "success" } else { "error" }.into(),
            session_id: Some(session_id),
            message: last_error
                .clone()
                .unwrap_or_else(|| format!("Scheduled task finished: {}", task.name)),
            at: finished_at,
        },
    );
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_task() -> ScheduledTask {
        ScheduledTask {
            id: String::new(),
            name: "Morning digest".into(),
            enabled: true,
            schedule_type: "interval".into(),
            interval_minutes: 30,
            daily_time: "08:00".into(),
            days_of_week: Vec::new(),
            once_at: None,
            run_if_missed: false,
            starting_prompt: "Summarise the repository.".into(),
            engine_config: ScheduleEngineConfig::default(),
            workspace_id: String::new(),
            mcp_tool_scopes: Vec::new(),
            unload_after_run: true,
            max_agent_steps: 0,
            execution_timeout_seconds: 1,
            max_new_files_per_run: None,
            shell_new_file_spike_limit: None,
            last_run_at: None,
            last_status: None,
            last_error: None,
            last_session_id: None,
            next_run_at: None,
            created_at: 0,
            updated_at: 0,
            schema_version: CURRENT_SCHEMA_VERSION,
        }
    }

    fn temp_root(label: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "janas-schedules-{label}-{}",
            uuid::Uuid::new_v4().simple()
        ))
    }

    #[test]
    fn normalizes_defaults_and_clamps_guardrails() {
        let now = 1_700_000_000_000;
        let task = normalize_task(sample_task(), None, now).expect("valid task");
        assert!(uuid::Uuid::parse_str(&task.id).is_ok());
        assert_eq!(task.max_agent_steps, 1);
        assert_eq!(task.execution_timeout_seconds, MIN_EXECUTION_TIMEOUT_SECS);
        assert_eq!(task.next_run_at, Some(now + 30 * 60_000));
        assert!(task.unload_after_run);
    }

    #[test]
    fn scheduled_requests_default_to_tighter_file_guardrails() {
        let now = 1_700_000_000_000;
        let task = normalize_task(sample_task(), None, now).expect("valid task");
        let request = build_agent_request(&task, "run-1", "sess-1");
        assert_eq!(request.max_new_files_per_run, Some(5));
        assert_eq!(request.shell_new_file_spike_limit, Some(10));
        assert_eq!(request.max_mutations_per_run, None);
        assert_eq!(request.strict_read_before_edit, None);
        assert_eq!(request.post_edit_syntax_check, None);
        assert!(request.unattended);

        let mut custom = sample_task();
        custom.max_new_files_per_run = Some(3);
        custom.shell_new_file_spike_limit = Some(0);
        let task = normalize_task(custom, None, now).expect("valid custom task");
        let request = build_agent_request(&task, "run-2", "sess-2");
        assert_eq!(request.max_new_files_per_run, Some(3));
        assert_eq!(request.shell_new_file_spike_limit, Some(0));
    }

    #[test]
    fn a_saved_tts_default_does_not_pin_scheduled_remote_tasks() {
        let mut base = AppSettings::default();
        base.remote_profiles.push(settings::RemoteProfile {
            id: "profile-1".into(),
            name: "Gemini".into(),
            base_url: "https://generativelanguage.googleapis.com/v1beta/openai".into(),
            api_key: Some("key".into()),
            default_model: Some("models/gemini-2.5-flash-preview-tts".into()),
            context_window_override: None,
            tls_insecure_skip_verify: false,
            custom_headers: None,
        });
        let mut task = sample_task();
        task.engine_config.engine = EngineKind::Remote;
        task.engine_config.remote_profile_id = Some("profile-1".into());

        let profile = configured_remote_profile(&base, &task).expect("profile");
        assert_eq!(
            remote::expected_chat_model(profile.default_model.as_deref()),
            None
        );
        assert_eq!(
            remote::normalize_base_url(&profile.base_url).expect("base URL"),
            "https://generativelanguage.googleapis.com/v1beta/openai"
        );

        task.engine_config.remote_model_id = Some("models/gemini-3.8-flash".into());
        let profile = configured_remote_profile(&base, &task).expect("profile");
        assert_eq!(
            remote::expected_chat_model(profile.default_model.as_deref()).as_deref(),
            Some("models/gemini-3.8-flash")
        );
    }

    #[test]
    fn rejects_bad_schedule_and_prompt() {
        let now = 1_700_000_000_000;
        let mut task = sample_task();
        task.starting_prompt = "   ".into();
        assert!(normalize_task(task, None, now).is_err());

        let mut task = sample_task();
        task.schedule_type = "daily".into();
        task.daily_time = "25:00".into();
        assert!(normalize_task(task, None, now).is_err());

        let mut task = sample_task();
        task.schedule_type = "once".into();
        task.once_at = None;
        assert!(normalize_task(task, None, now).is_err());
    }

    #[test]
    fn store_round_trips_and_falls_back_to_backup() {
        let root = temp_root("store");
        let store = ScheduleStore::load(root.clone());
        let now = now_ms();
        let saved = store
            .save(normalize_task(sample_task(), None, now).expect("normalize"))
            .expect("save");
        let loaded = store.get(&saved.id).expect("get").expect("task");
        assert_eq!(loaded.name, "Morning digest");

        // A newer save keeps the previous version; corrupting the primary file
        // must still recover the last good copy.
        let mut second = loaded.clone();
        second.name = "Renamed digest".into();
        store.save(second).expect("second save");
        let path = root.join(format!("{}.json", saved.id));
        fs::write(&path, b"{ not json").expect("corrupt primary");
        let recovered = store.get(&saved.id).expect("recover").expect("task");
        assert!(recovered.name == "Renamed digest" || recovered.name == "Morning digest");
        assert!(store.delete(&saved.id).expect("delete"));
        assert!(store.get(&saved.id).expect("get deleted").is_none());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn only_one_queued_copy_per_task() {
        let root = temp_root("queue");
        let manager = ScheduleManager::load(root.clone());
        assert!(manager.enqueue("task-1"));
        assert!(!manager.enqueue("task-1"));
        assert_eq!(manager.dequeue().as_deref(), Some("task-1"));
        assert!(manager.dequeue().is_none());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn daily_schedule_finds_next_allowed_weekday() {
        let now = now_ms();
        let next = next_daily_after(now, "12:34", &[]).expect("next daily");
        assert!(next > now);
        let parts = local_parts(next);
        assert_eq!((parts.hour, parts.minute), (12, 34));
        let monday = next_daily_after(now, "12:34", &[1]).expect("next monday");
        assert_eq!(local_parts(monday).weekday, 1);
    }

    #[test]
    fn trace_state_reconstructs_events_into_the_audit_trace() {
        let started = now_ms();
        let mut state = TraceState::new("run-1", 10, "/tmp/ws".into(), started);
        state.observe(
            "agent:plan",
            &json!({ "plan": ["Inspect the repo", "Summarize"] }),
        );
        state.observe(
            "agent:thought",
            &json!({ "delta": "Checking README...", "reasoning": "Read the docs first" }),
        );
        state.observe(
            "agent:tool_start",
            &json!({
                "step_id": "step-1",
                "iteration": 1,
                "tool": "read_file",
                "arguments": "{\"path\":\"README.md\"}",
                "risk": "read_only",
                "requires_approval": false
            }),
        );
        state.observe(
            "agent:tool_result",
            &json!({
                "step_id": "step-1",
                "tool": "read_file",
                "ok": true,
                "output": "hello from readme",
                "duration_ms": 12,
                "truncated": false,
                "blocked": false,
                "rejected": false
            }),
        );
        state.observe(
            "agent:thought",
            &json!({ "delta": "Done.", "reasoning": "" }),
        );
        state.observe(
            "agent:context_compacted",
            &json!({
                "dropped_messages": 2,
                "estimated_tokens": 1000,
                "context_window": 4096,
                "summary": "short summary",
                "memory": "full memory",
                "pinned": true,
                "pinned_files": ["README.md"],
                "pinned_chars": 42,
                "handoff_written": false
            }),
        );
        state.observe(
            "agent:done",
            &json!({
                "status": "completed",
                "iterations": 1,
                "stop_reason": null,
                "final_content": "Repository summary.",
                "changed_files": 0,
                "changes": [],
                "workspace_root": "/tmp/ws",
                "rag_sources": [],
                "handoff_written": false
            }),
        );

        let (trace, content, status, error, rag_sources) = state.build();
        assert_eq!(status, "completed");
        assert_eq!(content, "Repository summary.");
        assert!(error.is_none());
        assert!(rag_sources.is_empty());
        assert_eq!(trace["run_id"], "run-1");
        assert_eq!(trace["status"], "completed");
        assert_eq!(trace["iterations"], 1);
        assert_eq!(trace["max_iterations"], 10);
        assert_eq!(trace["plan"], json!(["Inspect the repo", "Summarize"]));
        assert_eq!(trace["steps"][0]["tool"], "read_file");
        assert_eq!(trace["steps"][0]["status"], "succeeded");
        assert_eq!(trace["steps"][0]["thought"], "Checking README...");
        assert_eq!(trace["steps"][0]["output"], "hello from readme");
        assert_eq!(trace["steps"][0]["duration_ms"], 12);
        assert_eq!(trace["compactions"][0]["pinned"], true);
        assert_eq!(trace["compactions"][0]["pinned_files"], json!(["README.md"]));
        assert_eq!(trace["compactions"][0]["memory"], "full memory");
        assert_eq!(trace["live_text"], "");
        assert_eq!(trace["started_at"], started);
        assert!(trace["finished_at"].is_u64());
    }

    #[test]
    fn trace_state_records_blocked_unattended_step_and_timeout_failure() {
        let started = now_ms();
        let mut state = TraceState::new("run-2", 10, "/tmp/ws".into(), started);
        state.observe(
            "agent:tool_start",
            &json!({
                "step_id": "step-9",
                "iteration": 2,
                "tool": "write_file",
                "arguments": "{}",
                "risk": "mutating",
                "requires_approval": true
            }),
        );
        state.observe(
            "agent:tool_result",
            &json!({
                "step_id": "step-9",
                "tool": "write_file",
                "ok": false,
                "output": "Skipped by unattended safety policy",
                "duration_ms": 0,
                "truncated": false,
                "blocked": true,
                "rejected": false
            }),
        );
        let finished = started + 5000;
        state.fail(
            "The task exceeded its 300s execution timeout and was stopped.",
            finished,
        );

        let (trace, content, status, error, _) = state.build();
        assert_eq!(status, "error");
        assert_eq!(trace["status"], "error");
        assert_eq!(trace["steps"][0]["status"], "blocked");
        assert_eq!(
            trace["steps"][0]["output"],
            "Skipped by unattended safety policy"
        );
        assert_eq!(
            trace["error"],
            "The task exceeded its 300s execution timeout and was stopped."
        );
        assert_eq!(
            error.as_deref(),
            Some("The task exceeded its 300s execution timeout and was stopped.")
        );
        assert!(content.contains("execution timeout"));
        assert_eq!(trace["finished_at"], finished);
    }

    #[test]
    fn trace_state_applies_summary_for_headless_runs() {
        let started = now_ms();
        let mut state = TraceState::new("run-3", 4, String::new(), started);
        let summary = AgentRunSummary {
            status: "max_iterations".into(),
            final_content: "Partial result.".into(),
            iterations: 4,
            stop_reason: Some("Reached the step limit.".into()),
            error: None,
            changed_files: 1,
            changes: Vec::new(),
            workspace_root: Some("/tmp/ws".into()),
            handoff_written: true,
            rag_sources: Vec::new(),
        };
        state.apply_summary(&summary, started + 100);

        let (trace, content, status, error, _) = state.build();
        assert_eq!(status, "max_iterations");
        assert_eq!(content, "Partial result.");
        assert_eq!(trace["iterations"], 4);
        assert_eq!(trace["workspace_root"], "/tmp/ws");
        assert_eq!(trace["undo_available"], true);
        assert_eq!(trace["handoff_written"], true);
        assert_eq!(trace["stop_reason"], "Reached the step limit.");
        assert!(error.is_some());
        assert_eq!(trace["finished_at"], started + 100);
    }

    #[test]
    fn auto_session_has_label_scope_metadata_and_initial_trace() {
        let now = now_ms();
        let task = normalize_task(sample_task(), None, now).expect("valid task");
        let mut task = task;
        task.mcp_tool_scopes = vec![ScheduleMcpScope {
            server_id: "srv-1".into(),
            server_name: "Docs".into(),
            command: "mcp-docs".into(),
            args: vec!["--stdio".into()],
            env: String::new(),
            cwd: String::new(),
            allowed_tools: vec!["search".into()],
        }];
        let session = build_auto_session(&task, "sess-1", "run-1", now);
        assert!(session.title.starts_with("[Auto] Morning digest - "));
        assert_eq!(session.messages.len(), 2);
        assert_eq!(session.messages[0]["role"], "user");
        assert_eq!(session.messages[0]["content"], "Summarise the repository.");
        assert_eq!(session.messages[1]["role"], "assistant");
        assert_eq!(session.messages[1]["id"], "run-1");
        assert_eq!(session.messages[1]["agentTrace"]["run_id"], "run-1");
        assert_eq!(session.messages[1]["agentTrace"]["status"], "running");
        assert_eq!(session.extra.get("auto_schedule_id"), Some(&json!(task.id)));
        assert_eq!(session.extra.get("mcp_server_ids"), Some(&json!(["srv-1"])));
        assert_eq!(
            session
                .extra
                .get("mcp_server_names")
                .and_then(|value| value.get("srv-1")),
            Some(&json!("Docs"))
        );
    }
}
