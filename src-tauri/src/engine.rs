use std::{
    collections::{HashMap, HashSet},
    io::{BufRead, BufReader, Read},
    net::TcpListener,
    path::Path,
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Manager, Runtime};
use tokio::sync::oneshot;

use crate::{
    engines::remote::{self, REMOTE_STREAM_IDLE_TIMEOUT_SECS},
    error::{AppError, AppResult},
    mcp::{McpActivityEvent, McpRuntime, McpServerSpec},
    memory::{tool_result_json, MemoryStore},
    rag::{self, KnowledgeStore, RagSourcesEvent},
    settings::{self, AppSettings},
    util::{now_ms, truncate_line},
};

/// How long the engine may take to answer with response headers. Prompt
/// processing happens before the first byte, so this stays generous.
const CHAT_RESPONSE_TIMEOUT_SECS: u64 = 180;
/// How long the stream may take to produce its first byte after the headers.
const CHAT_FIRST_TOKEN_TIMEOUT_SECS: u64 = 180;
/// How long an open stream may stay silent before it is treated as stalled.
const CHAT_IDLE_TIMEOUT_SECS: u64 = 90;

/// Resolves once the user cancels this request. `stream_chat` uses it to abort
/// waits that the SSE ticker cannot reach, such as the response-header wait.
async fn wait_for_cancel(cancel: &Arc<AtomicBool>) {
    while !cancel.load(Ordering::Relaxed) {
        tokio::time::sleep(Duration::from_millis(150)).await;
    }
}

enum ChatSendError {
    Cancelled,
    TimedOut,
    Transport(reqwest::Error),
}

/// Sends one completion request. The wait for response headers races the
/// cancel flag: without that race, Stop could not interrupt a server that
/// accepts the connection and then never answers, and the composer would stay
/// busy until the app was restarted.
async fn send_chat_request(
    builder: reqwest::RequestBuilder,
    cancel: &Arc<AtomicBool>,
    header_timeout: Duration,
) -> Result<reqwest::Response, ChatSendError> {
    tokio::select! {
        _ = wait_for_cancel(cancel) => Err(ChatSendError::Cancelled),
        result = tokio::time::timeout(header_timeout, builder.send()) => match result {
            Ok(Ok(response)) => Ok(response),
            Ok(Err(err)) => Err(ChatSendError::Transport(err)),
            Err(_) => Err(ChatSendError::TimedOut),
        },
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineStatus {
    Disconnected,
    Indexing,
    LoadingModel,
    Ready,
}

#[derive(Debug, Clone, Serialize)]
pub struct EngineSnapshot {
    pub status: EngineStatus,
    pub detail: String,
    pub pid: Option<u32>,
    pub model: Option<String>,
    pub port: u16,
    pub started_at_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EngineLog {
    pub stream: String,
    pub line: String,
    pub timestamp_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatDeltaEvent {
    pub chat_id: String,
    pub request_id: String,
    pub delta: String,
    pub reasoning: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatDoneEvent {
    pub chat_id: String,
    pub request_id: String,
    pub finish_reason: String,
    pub usage: Option<serde_json::Value>,
    pub elapsed_ms: u64,
    pub first_token_ms: Option<u64>,
    pub cancelled: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatErrorEvent {
    pub chat_id: String,
    pub request_id: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatNoticeEvent {
    pub chat_id: String,
    pub request_id: String,
    pub message: String,
    /// "error" keeps the existing banner behaviour; "info" is a progress line
    /// (for example a document-retrieval summary) that is not a failure.
    pub level: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatToolApprovalEvent {
    pub chat_id: String,
    pub request_id: String,
    pub call_id: String,
    pub server: String,
    pub tool: String,
    pub arguments: String,
    pub risk: String,
    pub reason: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChatApproval {
    Approved,
    Rejected,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WireMessage {
    pub role: String,
    pub content: String,
    /// The user pinned this turn. Budget trimming must never drop it.
    #[serde(default)]
    pub pinned: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatRequest {
    #[serde(default)]
    pub request_id: String,
    /// The chat session that owns this turn. Used by the stream registry to
    /// index and cancel streams per chat. Older callers may omit it.
    #[serde(default)]
    pub chat_id: String,
    pub messages: Vec<WireMessage>,
    #[serde(default)]
    pub system_prompt: Option<String>,
    pub temperature: f32,
    pub top_p: f32,
    #[serde(default)]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub repeat_penalty: Option<f32>,
    #[serde(default)]
    pub structured: bool,
    #[serde(default)]
    pub thinking: Option<bool>,
    #[serde(default)]
    pub images: Vec<String>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// Attached project/memory context the user pinned. Appended to the system
    /// prompt and never trimmed while it fits the window.
    #[serde(default)]
    pub pinned_context: Option<String>,
    #[serde(default)]
    pub mcp_servers: Vec<McpServerSpec>,
    /// Knowledge collections attached to this chat. Retrieval happens here,
    /// against the live `--ctx`, not in the webview.
    #[serde(default)]
    pub rag_collections: Vec<String>,
    #[serde(default)]
    pub rag_top_k: Option<usize>,
    #[serde(default)]
    pub rag_max_tokens: Option<usize>,
    /// Retrieved chunks the user evicted for this turn. They are removed before
    /// the prompt is assembled, so a noisy snippet can be dropped immediately.
    #[serde(default)]
    pub rag_excluded_chunks: Vec<String>,
    /// MCP servers whose tool schemas the user pinned. When the tool schemas
    /// do not fit the prompt budget, unpinned servers are dropped first.
    #[serde(default)]
    pub pinned_mcp_servers: Vec<String>,
}

/// One tracked chat stream. `stream_id` is the same value as the request id
/// the webview already knows; `chat_id` indexes streams for per-chat cancel.
struct StreamHandle {
    chat_id: String,
    cancel: Arc<AtomicBool>,
}

#[derive(Default)]
struct StreamRegistryInner {
    /// Active streams keyed by `stream_id` (the request id).
    streams: HashMap<String, StreamHandle>,
    /// `chat_id` -> stream ids, so Stop cancels only that chat's stream.
    by_chat: HashMap<String, HashSet<String>>,
    /// Cancellation flags for streams cancelled before they registered.
    pending: HashMap<String, Arc<AtomicBool>>,
}

/// Thread-safe active stream registry. Multiple `stream_chat` tasks can run
/// at once; each has its own cancellation flag and chat index entry.
#[derive(Default)]
pub struct StreamRegistry {
    inner: Mutex<StreamRegistryInner>,
}

impl StreamRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    fn register(&self, stream_id: &str, chat_id: &str) -> Arc<AtomicBool> {
        let Ok(mut guard) = self.inner.lock() else {
            return Arc::new(AtomicBool::new(false));
        };
        let cancel = guard
            .pending
            .remove(stream_id)
            .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
        guard.streams.insert(
            stream_id.to_string(),
            StreamHandle {
                chat_id: chat_id.to_string(),
                cancel: cancel.clone(),
            },
        );
        guard
            .by_chat
            .entry(chat_id.to_string())
            .or_default()
            .insert(stream_id.to_string());
        cancel
    }

    fn unregister(&self, stream_id: &str) {
        let Ok(mut guard) = self.inner.lock() else {
            return;
        };
        if let Some(handle) = guard.streams.remove(stream_id) {
            if let Some(ids) = guard.by_chat.get_mut(&handle.chat_id) {
                ids.remove(stream_id);
                if ids.is_empty() {
                    guard.by_chat.remove(&handle.chat_id);
                }
            }
        }
    }

    /// Cancel by request id, chat id, or both. Returns the request ids that
    /// were marked cancelled so their pending tool approvals can be released.
    fn cancel(&self, request_id: Option<&str>, chat_id: Option<&str>) -> Vec<String> {
        let Ok(mut guard) = self.inner.lock() else {
            return Vec::new();
        };
        let mut cancelled = Vec::new();
        if let Some(request_id) = request_id.filter(|id| !id.is_empty()) {
            if let Some(handle) = guard.streams.get(request_id) {
                handle.cancel.store(true, Ordering::SeqCst);
                cancelled.push(request_id.to_string());
            } else {
                if guard.pending.len() > 256 {
                    guard.pending.clear();
                }
                guard
                    .pending
                    .entry(request_id.to_string())
                    .or_insert_with(|| Arc::new(AtomicBool::new(false)))
                    .store(true, Ordering::SeqCst);
            }
        }
        if let Some(chat_id) = chat_id.filter(|id| !id.is_empty()) {
            let ids: Vec<String> = guard
                .by_chat
                .get(chat_id)
                .map(|ids| ids.iter().cloned().collect())
                .unwrap_or_default();
            for id in ids {
                if let Some(handle) = guard.streams.get(&id) {
                    handle.cancel.store(true, Ordering::SeqCst);
                    if !cancelled.contains(&id) {
                        cancelled.push(id);
                    }
                }
            }
        }
        cancelled
    }

    /// Mark every active stream cancelled. Called before an engine switch or
    /// stop kills the child process.
    fn cancel_all(&self) -> Vec<String> {
        let Ok(guard) = self.inner.lock() else {
            return Vec::new();
        };
        let ids: Vec<String> = guard.streams.keys().cloned().collect();
        for handle in guard.streams.values() {
            handle.cancel.store(true, Ordering::SeqCst);
        }
        ids
    }

    pub fn active_count(&self) -> usize {
        self.inner
            .lock()
            .map(|guard| guard.streams.len())
            .unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.active_count() == 0
    }
}

pub struct EngineManager {
    child: Mutex<Option<Child>>,
    snapshot: Mutex<EngineSnapshot>,
    streams: Arc<StreamRegistry>,
    approvals: Mutex<HashMap<String, oneshot::Sender<ChatApproval>>>,
    /// Number of chat turns currently streaming through this manager. The
    /// scheduled-task runner waits for this to reach zero so it never
    /// interrupts or shares the engine with an active user turn.
    active_chats: AtomicUsize,
    /// True while janas-server is calibrating; incoming chat turns reject
    /// cleanly instead of competing with the measurement passes.
    calibrating: AtomicBool,
    http: reqwest::Client,
    /// True once this launch printed a `janas-server: state:` line. From then
    /// on the log words are only a fallback for older builds and must not
    /// override the engine's own state machine.
    explicit_state: AtomicBool,
}

/// Removes one stream from the registry on every exit path, including errors
/// and cancellation returns, and releases any pending tool approval.
struct StreamRegistration<'a> {
    engine: &'a EngineManager,
    stream_id: String,
}

impl Drop for StreamRegistration<'_> {
    fn drop(&mut self) {
        self.engine.streams.unregister(&self.stream_id);
        self.engine.cancel_chat_approvals(&self.stream_id);
    }
}

/// Decrements the active-chat counter on every exit path, including errors
/// and cancellation returns.
struct ChatActivityGuard<'a>(&'a AtomicUsize);

impl Drop for ChatActivityGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl EngineManager {
    pub fn new(port: u16) -> Self {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            child: Mutex::new(None),
            snapshot: Mutex::new(EngineSnapshot {
                status: EngineStatus::Disconnected,
                detail: "Engine has not been started".into(),
                pid: None,
                model: None,
                port,
                started_at_ms: None,
            }),
            streams: Arc::new(StreamRegistry::new()),
            approvals: Mutex::new(HashMap::new()),
            active_chats: AtomicUsize::new(0),
            calibrating: AtomicBool::new(false),
            http,
            explicit_state: AtomicBool::new(false),
        }
    }

    /// Chat turns that are still streaming (or waiting for their first byte).
    pub fn active_chat_count(&self) -> usize {
        self.active_chats.load(Ordering::SeqCst)
    }

    /// Active streams tracked in the registry, across all chats.
    pub fn active_stream_count(&self) -> usize {
        self.streams.active_count()
    }

    pub fn has_active_streams(&self) -> bool {
        !self.streams.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn register_test_stream(
        &self,
        request_id: &str,
        chat_id: &str,
    ) -> Arc<AtomicBool> {
        self.streams.register(request_id, chat_id)
    }

    pub fn calibration_active(&self) -> bool {
        self.calibrating.load(Ordering::SeqCst)
    }

    pub fn set_calibration_active(&self, active: bool) {
        self.calibrating.store(active, Ordering::SeqCst);
    }

    /// Claim the calibration gate. Fails when a stream is already registered
    /// or another calibration claimed the gate first.
    pub fn try_begin_calibration(&self) -> bool {
        if self
            .calibrating
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return false;
        }
        if self.active_stream_count() > 0 || self.active_chats.load(Ordering::SeqCst) > 0 {
            self.calibrating.store(false, Ordering::SeqCst);
            return false;
        }
        true
    }

    pub fn snapshot(&self) -> EngineSnapshot {
        self.snapshot
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or(EngineSnapshot {
                status: EngineStatus::Disconnected,
                detail: "Engine state unavailable".into(),
                pid: None,
                model: None,
                port: 8080,
                started_at_ms: None,
            })
    }

    pub fn is_running(&self) -> bool {
        let Ok(mut guard) = self.child.lock() else {
            return false;
        };
        let Some(child) = guard.as_mut() else {
            return false;
        };
        match child.try_wait() {
            Ok(Some(_)) => {
                *guard = None;
                false
            }
            Ok(None) => true,
            Err(_) => false,
        }
    }

    fn publish<R: Runtime>(&self, app: &AppHandle<R>) {
        let _ = app.emit("engine://status", self.snapshot());
    }

    pub fn set_state<R: Runtime>(
        &self,
        app: &AppHandle<R>,
        status: EngineStatus,
        detail: impl Into<String>,
    ) {
        let Ok(mut guard) = self.snapshot.lock() else {
            return;
        };
        guard.status = status;
        guard.detail = detail.into();
        if status == EngineStatus::Disconnected {
            guard.pid = None;
            guard.started_at_ms = None;
        }
        drop(guard);
        self.publish(app);
    }

    fn mark_explicit_state(&self) {
        self.explicit_state.store(true, Ordering::Relaxed);
    }

    fn has_explicit_state(&self) -> bool {
        self.explicit_state.load(Ordering::Relaxed)
    }

    /// Promote the state only forward (Indexing → Loading → Ready) so a noisy
    /// server log line cannot overwrite a later stage.
    fn note_status<R: Runtime>(&self, app: &AppHandle<R>, status: EngineStatus, detail: &str) {
        let current = self.snapshot().status;
        if rank(status) > rank(current) && status != EngineStatus::Ready {
            self.set_state(app, status, detail);
        }
    }

    fn mark_started<R: Runtime>(&self, app: &AppHandle<R>, pid: u32, model: &str, port: u16) {
        if let Ok(mut guard) = self.snapshot.lock() {
            guard.pid = Some(pid);
            guard.model = Some(model.to_string());
            guard.port = port;
            guard.started_at_ms = Some(now_ms());
        }
        self.publish(app);
    }

    pub fn start<R: Runtime>(
        &self,
        app: &AppHandle<R>,
        settings: &AppSettings,
    ) -> AppResult<EngineSnapshot> {
        if self.is_running() {
            return Ok(self.snapshot());
        }
        self.explicit_state.store(false, Ordering::Relaxed);
        self.calibrating.store(false, Ordering::SeqCst);

        let binary = settings::resolve_binary(&settings.engine_path)
            .ok_or_else(|| AppError::BinaryNotFound {
                name: settings.engine_path.clone(),
            })?;

        let model_path = settings.model_path.trim();
        if model_path.is_empty() {
            return Err(AppError::message(
                "No model selected. Choose a .jns model in Settings (or convert a GGUF first).",
            ));
        }
        let model = Path::new(model_path);
        if !model.is_file() {
            return Err(AppError::message(format!(
                "The model file does not exist: {model_path}"
            )));
        }
        if !model
            .extension()
            .map(|ext| ext.eq_ignore_ascii_case("jns"))
            .unwrap_or(false)
        {
            return Err(AppError::message(
                "Janas needs a converted .jns model, not a .gguf file. Convert it in the Compiler tab first.",
            ));
        }

        let port = settings.port.clamp(1, 65535);
        let hosts = settings.engine_hosts(true);
        if TcpListener::bind((hosts.bind.as_str(), port)).is_err() {
            return Err(AppError::message(format!(
                "Port {port} is already in use. Stop the other process or pick another port in Settings."
            )));
        }

        let mut command = Command::new(&binary);
        command
            .arg(model)
            .arg("--host")
            .arg(&hosts.bind)
            .arg("--port")
            .arg(port.to_string())
            .arg("--name")
            .arg(
                model
                    .file_stem()
                    .map(|stem| stem.to_string_lossy().to_string())
                    .unwrap_or_else(|| "janas".into()),
            );

        let api_key = settings.usable_engine_api_key().to_string();
        apply_engine_settings(&mut command, settings);

        if !settings.extra_args.trim().is_empty() {
            let mut extra = shell_words::split(&settings.extra_args)
                .map_err(|err| AppError::message(format!("Invalid extra arguments: {err}")))?;
            settings::strip_managed_engine_args(&mut extra);
            command.args(extra);
        }
        // Clear any inherited key so only the launcher's usable key applies.
        command.env_remove("JANAS_API_KEY");
        if !api_key.is_empty() {
            // Pass the key through the environment so it does not appear in
            // the process command line.
            command.env("JANAS_API_KEY", &api_key);
        }

        command
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x0800_0000);
        }

        // Give the engine its own process group so a stale engine can be
        // stopped as a tree (and so Stop never signals the app's own group).
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }

        let mut child = command.spawn().map_err(|err| {
            AppError::message(format!(
                "Could not start {}: {err}. Check the binary path in Settings.",
                binary.display()
            ))
        })?;

        let pid = child.id();
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        *self
            .child
            .lock()
            .map_err(|_| AppError::message("Engine state is locked."))?
            = Some(child);

        self.mark_started(app, pid, model_path, port);
        self.set_state(
            app,
            EngineStatus::Indexing,
            format!("Starting {}. Reading the model index…", binary.display()),
        );

        if let Some(stdout) = stdout {
            spawn_log_reader(app.clone(), self_arc(app), stdout, "stdout");
        }
        if let Some(stderr) = stderr {
            spawn_log_reader(app.clone(), self_arc(app), stderr, "stderr");
        }
        spawn_health_probe(app.clone(), hosts.connect.clone(), port, api_key);
        spawn_exit_watcher(app.clone(), self_arc(app));

        Ok(self.snapshot())
    }

    pub fn stop<R: Runtime>(&self, app: &AppHandle<R>) -> AppResult<()> {
        // Abort every active chat stream before the child process goes away.
        let _ = self.cancel_all_streams();
        self.calibrating.store(false, Ordering::SeqCst);
        {
            let Ok(mut guard) = self.child.lock() else {
                return Err(AppError::message("Engine state is locked."));
            };
            if let Some(child) = guard.as_mut() {
                #[cfg(unix)]
                unsafe {
                    libc::kill(child.id() as i32, libc::SIGTERM);
                }
                #[cfg(not(unix))]
                {
                    let _ = child.kill();
                }

                let deadline = Instant::now() + Duration::from_secs(6);
                loop {
                    match child.try_wait() {
                        Ok(Some(_)) => break,
                        Ok(None) if Instant::now() < deadline => {
                            std::thread::sleep(Duration::from_millis(100));
                        }
                        Ok(None) => {
                            let _ = child.kill();
                            let _ = child.wait();
                            break;
                        }
                        Err(_) => break,
                    }
                }
            }
            *guard = None;
        }

        self.set_state(app, EngineStatus::Disconnected, "Engine stopped");
        Ok(())
    }

    /// Cancel one chat stream by request id. Other chats keep streaming.
    pub fn cancel_chat(&self, request_id: &str) {
        self.cancel_streams(Some(request_id), None);
    }

    /// Cancel every active stream that belongs to one chat.
    pub fn cancel_chat_by_chat(&self, chat_id: &str) {
        self.cancel_streams(None, Some(chat_id));
    }

    /// Cancel by request id, chat id, or both, and release only those streams'
    /// pending tool approvals. Returns how many active streams were marked.
    pub fn cancel_streams(&self, request_id: Option<&str>, chat_id: Option<&str>) -> usize {
        let cancelled = self.streams.cancel(request_id, chat_id);
        for id in &cancelled {
            self.cancel_chat_approvals(id);
        }
        cancelled.len()
    }

    /// Abort every active stream before an engine switch or stop kills the
    /// child process. All pending tool approvals are rejected too.
    pub fn cancel_all_streams(&self) -> usize {
        let cancelled = self.streams.cancel_all();
        for id in &cancelled {
            self.cancel_chat_approvals(id);
        }
        if let Ok(mut guard) = self.approvals.lock() {
            for (_, sender) in guard.drain() {
                let _ = sender.send(ChatApproval::Rejected);
            }
        }
        cancelled.len()
    }

    fn approval_key(request_id: &str, call_id: &str) -> String {
        format!("{request_id}:{call_id}")
    }

    fn request_chat_approval(
        &self,
        request_id: &str,
        call_id: &str,
    ) -> AppResult<oneshot::Receiver<ChatApproval>> {
        let (sender, receiver) = oneshot::channel();
        let mut guard = self
            .approvals
            .lock()
            .map_err(|_| AppError::message("The tool approval gate is locked."))?;
        guard.insert(Self::approval_key(request_id, call_id), sender);
        Ok(receiver)
    }

    pub fn resolve_chat_approval(
        &self,
        request_id: &str,
        call_id: &str,
        approve: bool,
    ) -> bool {
        let key = Self::approval_key(request_id, call_id);
        let sender = self
            .approvals
            .lock()
            .ok()
            .and_then(|mut guard| guard.remove(&key));
        match sender {
            Some(sender) => sender
                .send(if approve {
                    ChatApproval::Approved
                } else {
                    ChatApproval::Rejected
                })
                .is_ok(),
            None => false,
        }
    }

    fn cancel_chat_approvals(&self, request_id: &str) {
        let prefix = format!("{request_id}:");
        let Ok(mut guard) = self.approvals.lock() else {
            return;
        };
        let keys: Vec<String> = guard
            .keys()
            .filter(|key| key.starts_with(&prefix))
            .cloned()
            .collect();
        for key in keys {
            if let Some(sender) = guard.remove(&key) {
                let _ = sender.send(ChatApproval::Rejected);
            }
        }
    }


    pub async fn stream_chat<R: Runtime>(
        &self,
        app: &AppHandle<R>,
        settings: &AppSettings,
        memory: &MemoryStore,
        knowledge: Arc<KnowledgeStore>,
        mut request: ChatRequest,
    ) -> AppResult<()> {
        if request.request_id.trim().is_empty() {
            request.request_id = uuid::Uuid::new_v4().to_string();
        }
        if request.chat_id.trim().is_empty() {
            request.chat_id = request.request_id.clone();
        }
        let chat_id = request.chat_id.clone();
        let request_id = request.request_id.clone();
        if self.calibration_active() {
            emit_chat_error(
                app,
                &chat_id,
                &request_id,
                "Janas is calibrating for this machine. Wait for calibration to finish before sending another chat.",
            );
            return Ok(());
        }
        let mut messages = Vec::with_capacity(request.messages.len() + 1);
        // `pinned[i]` mirrors `messages[i]` for the budget checks below. The
        // system prompt is never a pinned *turn*; pinned attached context is
        // carried separately and appended after the instructions.
        let mut pinned: Vec<bool> = Vec::with_capacity(request.messages.len() + 1);
        if let Some(system) = request
            .system_prompt
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty())
        {
            messages.push(serde_json::json!({ "role": "system", "content": system }));
            pinned.push(false);
        }
        let pinned_context = request
            .pinned_context
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty());
        if let Some(context) = pinned_context {
            // Keep the pinned block at the end of the system message so the
            // retry path can preserve it without knowing where it starts.
            match messages
                .iter_mut()
                .find(|message| message["role"] == "system")
            {
                Some(system) => {
                    let base = system["content"].as_str().unwrap_or_default().to_string();
                    system["content"] =
                        serde_json::Value::String(format!("{base}\n\n{context}"));
                }
                None => {
                    messages.push(
                        serde_json::json!({ "role": "system", "content": context }),
                    );
                    pinned.push(false);
                }
            }
        }
        for message in &request.messages {
            messages.push(serde_json::json!({
                "role": message.role,
                "content": message.content,
            }));
            pinned.push(message.pinned);
        }
        // Vision input rides on the final user turn as OpenAI-style content
        // parts. Engines without a vision projector reject it, which surfaces
        // as a normal chat error instead of silently dropping the images.
        if !request.images.is_empty() {
            if let Some(last) = messages
                .iter_mut()
                .rev()
                .find(|message| message["role"] == "user")
            {
                last["content"] = user_content_with_images(
                    last["content"].as_str().unwrap_or_default(),
                    &request.images,
                );
            }
        }

        let remote_endpoint = settings.remote_endpoint.as_ref();
        let is_remote = remote_endpoint.is_some();
        let url = match remote_endpoint {
            Some(remote) => remote::chat_completions_url(&remote.base_url),
            None => format!("{}/v1/chat/completions", settings.base_url()),
        };
        // Remote Link traffic uses its own client so the 10 second connect
        // timeout, custom headers and self-signed TLS option follow the
        // profile. Local engines keep the shared loopback client.
        let http = match remote_endpoint {
            Some(remote) => remote::build_chat_client(remote)?,
            None => self.http.clone(),
        };
        let first_token_timeout_secs = if is_remote {
            REMOTE_STREAM_IDLE_TIMEOUT_SECS
        } else {
            CHAT_FIRST_TOKEN_TIMEOUT_SECS
        };
        let idle_timeout_secs = if is_remote {
            REMOTE_STREAM_IDLE_TIMEOUT_SECS
        } else {
            CHAT_IDLE_TIMEOUT_SECS
        };
        let cancel = self.streams.register(&request_id, &chat_id);
        let _registration = StreamRegistration {
            engine: self,
            stream_id: request_id.clone(),
        };
        self.active_chats.fetch_add(1, Ordering::SeqCst);
        let _activity = ChatActivityGuard(&self.active_chats);
        // Re-check after registration so a calibration that started between
        // the first check and registration is never raced by this stream.
        if self.calibration_active() {
            emit_chat_error(
                app,
                &chat_id,
                &request_id,
                "Janas is calibrating for this machine. Wait for calibration to finish before sending another chat.",
            );
            return Ok(());
        }
        let started = Instant::now();
        let mut first_token_ms: Option<u64> = None;
        let mut usage: Option<serde_json::Value> = None;
        let mut finish_reason = String::new();
        let mut cancelled = false;
        let mut saw_output = false;
        let mut malformed_total = 0usize;
        let mut last_problem: Option<String> = None;
        let mut tool_rounds = 0usize;
        let mut context_retry_done = false;

        // MCP servers are connected once for the turn. Their tools are added
        // to the model's tool list, and the same live stdio sessions execute
        // any calls the model makes while this response is streaming.
        let mut mcp_runtime = if request.mcp_servers.is_empty() {
            None
        } else {
            let specs = request.mcp_servers.clone();
            match tauri::async_runtime::spawn_blocking(move || McpRuntime::connect(&specs)).await {
                Ok(runtime) => Some(runtime),
                Err(err) => {
                    let _ = app.emit(
                        "chat://notice",
                        ChatNoticeEvent {
                            chat_id: chat_id.clone(),
                            request_id: request_id.clone(),
                            message: format!("MCP tools could not be prepared: {err}"),
                            level: "error".into(),
                        },
                    );
                    None
                }
            }
        };
        if let Some(runtime) = mcp_runtime.as_ref() {
            if !runtime.warnings().is_empty() {
                let _ = app.emit(
                    "chat://notice",
                    ChatNoticeEvent {
                        chat_id: chat_id.clone(),
                        request_id: request_id.clone(),
                        message: format!(
                            "MCP server warning: {}",
                            truncate_line(&runtime.warnings().join(" "), 900)
                        ),
                        level: "error".into(),
                    },
                );
            }
        }
        let mut mcp_tools = mcp_runtime
            .as_ref()
            .map(McpRuntime::tool_definitions)
            .unwrap_or_default();

        // Tool definitions are part of the prompt even though they are not
        // messages. A large MCP server can advertise more schema than the
        // whole context window, so drop its tools before the first request
        // rather than waiting for the engine to reject the turn.
        let context_window = settings.ctx_size.max(512) as usize;
        let prompt_budget = request_prompt_budget(context_window, request.max_tokens);
        // Pinned context is the one thing this turn cannot silently lose. If
        // it does not fit even before tool schemas and retrieval, refuse the
        // send with the names of the items instead of dropping them.
        if let Some(error) = pinned_budget_error(
            &messages,
            &pinned,
            prompt_budget,
            context_window,
            request.max_tokens,
            pinned_context.is_some(),
        ) {
            emit_chat_error(app, &chat_id,
                        &request_id, error);
            
            return Ok(());
        }
        let message_cost: usize = messages.iter().map(retry_message_cost).sum();
        if let Some(notice) = fit_mcp_tools(
            mcp_runtime.as_ref(),
            &mut mcp_tools,
            &request.pinned_mcp_servers,
            message_cost,
            prompt_budget,
            context_window,
        ) {
            emit_chat_notice(app, &chat_id,
                        &request_id, notice);
        }

        // Local document vault retrieval. It runs before the first request and
        // is capped by whatever is left of the engine's real prompt budget
        // after the system prompt, this turn's messages and any tool schema.
        // That is what keeps an attached collection from turning a chat into
        // an HTTP 400 when the context window is tight.
        if !request.rag_collections.is_empty() {
            let query = request
                .messages
                .iter()
                .rev()
                .find(|message| message.role == "user")
                .map(|message| message.content.trim().to_string())
                .unwrap_or_default();
            if query.is_empty() {
                emit_chat_notice_level(
                    app,
                    &chat_id,
                        &request_id,
                    "Document retrieval was skipped because this turn has no user message to search."
                        .into(),
                    "info",
                );
            } else {
                let essentials = message_cost + tool_schema_tokens(&mcp_tools);
                let available = prompt_budget
                    .saturating_sub(essentials)
                    .saturating_sub(rag::prompt_reserve_tokens())
                    .saturating_sub(64);
                let requested = request
                    .rag_max_tokens
                    .unwrap_or(rag::DEFAULT_MAX_TOKENS)
                    .min(rag::MAX_MAX_TOKENS);
                let budget = requested.min(available);
                if budget < rag::MIN_MAX_TOKENS {
                    emit_chat_notice_level(
                        app,
                        &chat_id,
                        &request_id,
                        format!(
                            "This {context_window}-token context has no room for document chunks after the system prompt, the conversation and the reply reserve, so the turn is running without vault context. Raise Context window, lower Max reply, or attach fewer collections."
                        ),
                        "info",
                    );
                } else {
                    let store = knowledge.clone();
                    let ids = request.rag_collections.clone();
                    let top_k = request.rag_top_k.unwrap_or(rag::DEFAULT_TOP_K);
                    let search = query.clone();
                    let outcome = tauri::async_runtime::spawn_blocking(move || {
                        store.query(&ids, &search, top_k, budget)
                    })
                    .await;
                    // Retrieval still ranks evicted chunks (they may be the best
                    // match), but they never reach the prompt.
                    let outcome = match outcome {
                        Ok(Ok(mut result)) => {
                            if !request.rag_excluded_chunks.is_empty() {
                                result.chunks.retain(|chunk| {
                                    !request
                                        .rag_excluded_chunks
                                        .iter()
                                        .any(|id| id == &chunk.chunk_id)
                                });
                                result.tokens_used = result
                                    .chunks
                                    .iter()
                                    .map(|chunk| chunk.token_estimate)
                                    .sum();
                            }
                            Ok(Ok(result))
                        }
                        other => other,
                    };
                    match outcome {
                        Ok(Ok(result)) if !result.chunks.is_empty() => {
                            let system_index = messages
                                .iter()
                                .position(|message| message["role"] == "system");
                            let current_system = request
                                .system_prompt
                                .as_deref()
                                .unwrap_or_default();
                            let (combined, _block_tokens) =
                                rag::append_to_system(current_system, &result.chunks);
                            match system_index {
                                Some(index) => {
                                    messages[index]["content"] =
                                        serde_json::Value::String(combined);
                                }
                                None => {
                                    messages.insert(
                                        0,
                                        serde_json::json!({ "role": "system", "content": combined }),
                                    );
                                    // Keep the pin flags aligned with the
                                    // messages after the inserted system turn.
                                    pinned.insert(0, false);
                                }
                            }
                            let sources = result.chunks.clone();
                            let _ = app.emit(
                                "chat://rag-sources",
                                RagSourcesEvent {
                                    chat_id: chat_id.clone(),
                                    request_id: request_id.clone(),
                                    chunks: sources,
                                    tokens_used: result.tokens_used,
                                    collections: result.collections.clone(),
                                },
                            );
                            let scope = if result.collections.is_empty() {
                                "the attached collections".to_string()
                            } else {
                                result.collections.join(", ")
                            };
                            let mut notice = format!(
                                "Retrieved {} document chunk{} (~{} tokens, {} of {} budget) from {} as [D1]–[D{}].",
                                result.chunks.len(),
                                if result.chunks.len() == 1 { "" } else { "s" },
                                result.tokens_used,
                                result.tokens_used,
                                budget,
                                scope,
                                result.chunks.len()
                            );
                            if let Some(note) = result.note {
                                notice.push(' ');
                                notice.push_str(&note);
                            }
                            emit_chat_notice_level(app, &chat_id,
                        &request_id, notice, "info");
                        }
                        Ok(Ok(result)) => emit_chat_notice_level(
                            app,
                            &chat_id,
                        &request_id,
                            format!(
                                "No document chunks matched this turn. {}",
                                result.note.unwrap_or_default()
                            ),
                            "info",
                        ),
                        Ok(Err(err)) => emit_chat_notice(
                            app,
                            &chat_id,
                        &request_id,
                            format!("Document retrieval failed: {err}"),
                        ),
                        Err(err) => emit_chat_notice(
                            app,
                            &chat_id,
                        &request_id,
                            format!("Document retrieval stopped: {err}"),
                        ),
                    }
                }
            }
        }

        use futures_util::StreamExt;
        let mut ticker = tokio::time::interval(Duration::from_millis(150));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

        // Each pass through this loop is one completion request. When the model
        // asks for the memory tool, the pass appends the assistant tool call and
        // its result to the history, then runs another pass so the model can
        // finish its reply. The loop is bounded so a confused model cannot spin
        // forever.
        loop {
            let mut body = serde_json::json!({
                "model": settings.chat_model_name().unwrap_or_else(|| "janas".into()),
                "messages": &messages,
                "temperature": request.temperature.clamp(0.0, 2.0),
                "top_p": request.top_p.clamp(0.001, 1.0),
                "stream": true,
                "stream_options": { "include_usage": true },
                "tools": tools_schema(&mcp_tools),
                "tool_choice": "auto",
                "parallel_tool_calls": false,
            });
            if let Some(max_tokens) = request.max_tokens.filter(|value| *value > 0) {
                body["max_tokens"] = serde_json::json!(max_tokens);
            }
            // `top_k`, `min_p`, `repeat_penalty` and the Jinja template kwarg
            // are llama.cpp/Janas sampling extensions. Strict OpenAI-compatible
            // cloud providers reject unknown fields with HTTP 400, so Remote
            // Link payloads omit them entirely.
            if !is_remote {
                if let Some(top_k) = request.top_k {
                    body["top_k"] = serde_json::json!(top_k.clamp(1, 100));
                }
                if let Some(min_p) = request.min_p.filter(|value| *value > 0.0) {
                    body["min_p"] = serde_json::json!(min_p.clamp(0.0, 1.0));
                }
                if let Some(penalty) = request.repeat_penalty.filter(|value| *value > 0.0) {
                    body["repeat_penalty"] = serde_json::json!(penalty.clamp(0.1, 4.0));
                }
                if let Some(thinking) = request.thinking {
                    body["chat_template_kwargs"] = serde_json::json!({ "enable_thinking": thinking });
                }
            }
            if request.structured {
                body["response_format"] = serde_json::json!({ "type": "json_object" });
            }

            let mut builder = http.post(&url).json(&body);
            if let Some(remote) = remote_endpoint {
                builder = remote::authorize(builder, remote);
            } else if !settings.api_key.trim().is_empty() {
                builder = builder.bearer_auth(settings.api_key.trim());
            }

            let response = match send_chat_request(
                builder,
                &cancel,
                Duration::from_secs(CHAT_RESPONSE_TIMEOUT_SECS),
            )
            .await
            {
                Ok(response) => response,
                Err(ChatSendError::Cancelled) => {
                    cancelled = true;
                    break;
                }
                Err(ChatSendError::TimedOut) => {
                    emit_chat_error(
                        app,
                        &chat_id,
                        &request_id,
                        format!(
                            "The inference engine did not respond within {CHAT_RESPONSE_TIMEOUT_SECS}s, so the turn was stopped. Check the engine log or restart the engine."
                        ),
                    );
                    if is_remote {
                        notify_remote_lost(app, "The remote endpoint timed out before it answered.").await;
                    }
                    
                    return Ok(());
                }
                Err(ChatSendError::Transport(err)) => {
                    let message = if is_remote {
                        format!("Could not reach the remote endpoint: {err}")
                    } else {
                        format!("Could not reach the local inference server: {err}")
                    };
                    emit_chat_error(app, &chat_id,
                        &request_id, message);
                    if is_remote {
                        notify_remote_lost(app, "The remote endpoint could not be reached.").await;
                    }
                    
                    return Ok(());
                }
            };

            if !response.status().is_success() {
                let status = response.status();
                let body = response.text().await.unwrap_or_default();
                let text = truncate_line(&body, 800);
                if status == reqwest::StatusCode::BAD_REQUEST && !context_retry_done {
                    if let Some(limit) = context_limit_from_error(&body) {
                        let mut changed = false;
                        if let Some(trimmed) = trim_messages_to_context(
                            &messages,
                            &pinned,
                            pinned_context.is_some(),
                            limit,
                            request.max_tokens,
                        ) {
                            messages = trimmed;
                            changed = true;
                        }
                        let budget = request_prompt_budget(limit as usize, request.max_tokens);
                        let message_cost: usize =
                            messages.iter().map(retry_message_cost).sum();
                        if let Some(notice) = fit_mcp_tools(
                            mcp_runtime.as_ref(),
                            &mut mcp_tools,
                            &request.pinned_mcp_servers,
                            message_cost,
                            budget,
                            limit as usize,
                        ) {
                            changed = true;
                            emit_chat_notice(app, &chat_id,
                        &request_id, notice);
                        }
                        if changed {
                            context_retry_done = true;
                            continue;
                        }
                    }
                }
                let mut message =
                    format!("The inference engine returned HTTP {status}: {text}");
                if is_remote {
                    if let Some(hint) = remote::non_chat_model_error_hint(
                        &settings.chat_model_name().unwrap_or_default(),
                        &body,
                    ) {
                        message.push_str("\n\n");
                        message.push_str(&hint);
                    }
                }
                emit_chat_error(app, &chat_id, &request_id, message);
                
                return Ok(());
            }

            let mut stream = response.bytes_stream();
            let mut decoder = SseDecoder::default();
            let mut round = StreamRound::default();
            let mut stream_done = false;
            let mut received_bytes = false;
            // The first wait is longer: prompt processing can be slow on a CPU.
            // Once bytes arrive, a longer silence means the stream stalled
            // rather than the model still thinking.
            let mut stall_at = tokio::time::Instant::now()
                + Duration::from_secs(first_token_timeout_secs);

            while !stream_done {
                let chunk = tokio::select! {
                    _ = tokio::time::sleep_until(stall_at) => {
                        if cancel.load(Ordering::Relaxed) {
                            cancelled = true;
                            break;
                        }
                        emit_chat_error(
                            app,
                            &chat_id,
                        &request_id,
                            if received_bytes {
                                format!(
                                    "The inference stream went silent for {idle_timeout_secs}s, so the turn was stopped. Try a shorter prompt or restart the engine."
                                )
                            } else {
                                format!(
                                    "The inference engine did not stream a first token within {first_token_timeout_secs}s, so the turn was stopped. The prompt may be too large for this context."
                                )
                            },
                        );
                        if is_remote {
                            notify_remote_lost(app, "The remote stream stalled and was stopped.").await;
                        }
                        
                        return Ok(());
                    }
                    _ = ticker.tick() => {
                        if cancel.load(Ordering::Relaxed) {
                            cancelled = true;
                            break;
                        }
                        continue;
                    }
                    next = stream.next() => match next {
                        Some(chunk) => chunk,
                        None => break,
                    },
                };
                received_bytes = true;
                stall_at = tokio::time::Instant::now()
                    + Duration::from_secs(idle_timeout_secs);
                if cancel.load(Ordering::Relaxed) {
                    cancelled = true;
                    break;
                }
                let chunk = match chunk {
                    Ok(chunk) => chunk,
                    Err(err) => {
                        emit_chat_error(
                            app,
                            &chat_id,
                        &request_id,
                            format!("The inference stream stopped: {err}"),
                        );
                        if is_remote {
                            notify_remote_lost(app, "The remote stream disconnected.").await;
                        }
                        
                        return Ok(());
                    }
                };

                let batch = drain_payloads(decoder.feed(&chunk), &mut round);
                emit_batch(
                    app,
                    &chat_id,
                        &request_id,
                    &batch,
                    &mut saw_output,
                    &mut first_token_ms,
                    started,
                );
                if let Some(message) = batch.error {
                    emit_chat_error(app, &chat_id,
                        &request_id, message);
                    
                    return Ok(());
                }
                if batch.done {
                    stream_done = true;
                }
            }

            // A server that closes without a blank SSE line still has a final
            // chunk in the decoder. Flush it instead of dropping the last words.
            if !stream_done && !cancelled {
                let batch = drain_payloads(decoder.finish(), &mut round);
                emit_batch(
                    app,
                    &chat_id,
                        &request_id,
                    &batch,
                    &mut saw_output,
                    &mut first_token_ms,
                    started,
                );
                if let Some(message) = batch.error {
                    emit_chat_error(app, &chat_id,
                        &request_id, message);
                    
                    return Ok(());
                }
            }

            if cancelled {
                break;
            }

            usage = round.usage.clone().or(usage);
            if !round.finish_reason.is_empty() {
                finish_reason = round.finish_reason.clone();
            }
            malformed_total += round.malformed;
            if round.last_problem.is_some() {
                last_problem = round.last_problem.clone();
            }

            let calls: Vec<ToolCallDraft> = round
                .tool_calls
                .iter()
                .filter(|call| !call.name.trim().is_empty())
                .cloned()
                .collect();

            if !calls.is_empty() && tool_rounds < MAX_TOOL_ROUNDS {
                if cancel.load(Ordering::Relaxed) {
                    cancelled = true;
                    break;
                }
                tool_rounds += 1;
                let tool_run = run_tools(
                    self,
                    app,
                    memory,
                    mcp_runtime.as_mut(),
                    &chat_id,
                        &request_id,
                    cancel.as_ref(),
                    &calls,
                )
                .await;
                messages.push(serde_json::json!({
                    "role": "assistant",
                    "content": round.content,
                    "tool_calls": tool_run.assistant_calls,
                }));
                messages.extend(tool_run.messages);
                finish_reason.clear();
                if cancel.load(Ordering::Relaxed) {
                    cancelled = true;
                    break;
                }
                continue;
            }

            if !calls.is_empty() && tool_rounds >= MAX_TOOL_ROUNDS && !saw_output {
                let note = "_The model reached the tool-round limit before writing a reply._";
                let _ = app.emit(
                    "chat://delta",
                    ChatDeltaEvent {
                        chat_id: chat_id.clone(),
                        request_id: request_id.clone(),
                        delta: note.into(),
                        reasoning: String::new(),
                    },
                );
                saw_output = true;
            }

            if !saw_output && !cancelled {
                let mut notes = Vec::new();
                if malformed_total > 0 {
                    notes.push(format!(
                        "ignored {malformed_total} malformed stream chunk(s)"
                    ));
                }
                if let Some(problem) = last_problem.as_deref() {
                    notes.push(truncate_line(problem, 240));
                }
                let detail = if notes.is_empty() {
                    String::new()
                } else {
                    format!(" The stream reported: {}.", notes.join("; "))
                };
                emit_chat_error(
                    app,
                    &chat_id,
                        &request_id,
                    format!("The engine closed the stream without sending any text.{detail}"),
                );
                
                return Ok(());
            }

            break;
        }

        
        let _ = app.emit(
            "chat://done",
            ChatDoneEvent {
                chat_id: chat_id.clone(),
                request_id: request_id.clone(),
                finish_reason: if cancelled {
                    "cancelled".into()
                } else if finish_reason.is_empty() {
                    "stop".into()
                } else {
                    finish_reason
                },
                usage,
                elapsed_ms: started.elapsed().as_millis() as u64,
                first_token_ms,
                cancelled,
            },
        );
        Ok(())
    }

}

impl Drop for EngineManager {
    fn drop(&mut self) {
        let _ = self.cancel_all_streams();
        if let Ok(mut guard) = self.child.lock() {
            if let Some(child) = guard.as_mut() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

/// The managed state is an `Arc<EngineManager>`, so worker threads can obtain
/// the same instance from the app handle.
fn self_arc<R: Runtime>(app: &AppHandle<R>) -> Arc<EngineManager> {
    app.state::<Arc<EngineManager>>().inner().clone()
}

fn spawn_log_reader<R: Runtime>(
    app: AppHandle<R>,
    engine: Arc<EngineManager>,
    stream: impl Read + Send + 'static,
    stream_name: &'static str,
) {
    std::thread::spawn(move || {
        for line in BufReader::new(stream).lines() {
            let Ok(line) = line else {
                break;
            };
            let line = truncate_line(&line, 4_000);
            let _ = app.emit(
                "engine://log",
                EngineLog {
                    stream: stream_name.into(),
                    line: line.clone(),
                    timestamp_ms: now_ms(),
                },
            );
            if let Some(state) = janas_state_line(&line) {
                engine.mark_explicit_state();
                match state {
                    JanasState::Opening => engine.note_status(
                        &app,
                        EngineStatus::LoadingModel,
                        "Opening the model with janas-server…",
                    ),
                    JanasState::Ready => {
                        let port = engine.snapshot().port;
                        engine.set_state(
                            &app,
                            EngineStatus::Ready,
                            format!("Janas is ready on port {port}"),
                        );
                    }
                    JanasState::Failed => engine.set_state(
                        &app,
                        EngineStatus::Disconnected,
                        "janas-server could not open the model. Check the engine log for the reason.",
                    ),
                    // The exit watcher publishes the stop once the child is
                    // gone, with its exit code.
                    JanasState::Stopping => {}
                }
            } else if !engine.has_explicit_state() {
                // Older builds print no state lines; keep the word-based
                // fallback for them alone.
                if let Some(status) = classify_log_line(&line) {
                    engine.note_status(&app, status, line.trim());
                }
            }
        }
    });
}

fn spawn_health_probe<R: Runtime>(app: AppHandle<R>, host: String, port: u16, api_key: String) {
    tauri::async_runtime::spawn(async move {
        let client = match reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(2))
            .build()
        {
            Ok(client) => client,
            Err(_) => reqwest::Client::new(),
        };
        let url = format!("http://{host}:{port}/health");

        for _ in 0..900 {
            let engine = app.state::<Arc<EngineManager>>().inner().clone();
            if !engine.is_running() {
                return;
            }
            let mut request = client.get(&url).timeout(Duration::from_secs(2));
            if !api_key.is_empty() {
                request = request.bearer_auth(&api_key);
            }
            if let Ok(response) = request.send().await {
                if response.status().is_success() && engine.is_running() {
                    // The server listens only once the model is open. `state`
                    // and `preload` say whether it is still filling the expert
                    // cache or calibrating; requests are answered either way.
                    let health = response
                        .text()
                        .await
                        .ok()
                        .and_then(|text| parse_janas_health(&text))
                        .unwrap_or_default();
                    let detail = janas_health_detail(&health, &host, port);
                    let snapshot = engine.snapshot();
                    if snapshot.status != EngineStatus::Ready || snapshot.detail != detail {
                        engine.set_state(&app, EngineStatus::Ready, detail);
                    }
                    if health.state == "calibrating" {
                        engine.set_calibration_active(true);
                    } else if health.state == "ready" {
                        engine.set_calibration_active(false);
                        return;
                    }
                }
            }
            tokio::time::sleep(Duration::from_millis(1_000)).await;
        }
    });
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct JanasHealth {
    state: String,
    preload_done: u64,
    preload_total: u64,
}

impl Default for JanasHealth {
    fn default() -> Self {
        Self {
            state: "ready".into(),
            preload_done: 0,
            preload_total: 0,
        }
    }
}

fn parse_janas_health(text: &str) -> Option<JanasHealth> {
    let value: serde_json::Value = serde_json::from_str(text).ok()?;
    let state = value
        .get("state")
        .and_then(serde_json::Value::as_str)
        .map(|state| state.trim().to_ascii_lowercase())
        .filter(|state| !state.is_empty())
        .unwrap_or_else(|| "ready".into());
    let preload = value.get("preload");
    let preload_done = preload
        .and_then(|preload| preload.get("done"))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let preload_total = preload
        .and_then(|preload| preload.get("total"))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    Some(JanasHealth {
        state,
        preload_done,
        preload_total,
    })
}

fn janas_health_detail(health: &JanasHealth, host: &str, port: u16) -> String {
    match health.state.as_str() {
        "warming" => format!(
            "Janas is ready on {host}:{port} and warming the expert cache ({} of {} experts preloaded). Replies are served meanwhile.",
            health.preload_done, health.preload_total
        ),
        "calibrating" => format!(
            "Janas is ready on {host}:{port} and calibrating the model for this machine. Chat requests wait until calibration finishes."
        ),
        _ => format!("Janas is ready on {host}:{port}"),
    }
}

fn spawn_exit_watcher<R: Runtime>(app: AppHandle<R>, engine: Arc<EngineManager>) {
    tauri::async_runtime::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_millis(1_200)).await;
            if !engine.is_running() {
                if engine.snapshot().status != EngineStatus::Disconnected {
                    engine.set_state(
                        &app,
                        EngineStatus::Disconnected,
                        "janas-server exited. Check the engine log for details.",
                    );
                    let _ = app.emit("engine://exited", ());
                }
                return;
            }
        }
    });
}

/// Publish a clean `Disconnected` transition when a remote chat stream fails.
async fn notify_remote_lost<R: Runtime>(app: &AppHandle<R>, detail: &str) {
    if let Some(supervisor) = crate::engines::supervisor_handle(app) {
        supervisor
            .notify_remote_disconnect(app, detail.to_string())
            .await;
    }
}

fn emit_chat_error<R: Runtime>(
    app: &AppHandle<R>,
    chat_id: &str,
    request_id: &str,
    message: impl Into<String>,
) {
    let _ = app.emit(
        "chat://error",
        ChatErrorEvent {
            chat_id: chat_id.to_string(),
            request_id: request_id.to_string(),
            message: message.into(),
        },
    );
}

/// Translate the studio's engine settings into the flags janas-server
/// documents, plus the JANAS_ATTN/JANAS_KV environment overrides its library
/// reads. Empty or "auto" values are left out so the engine keeps its own
/// defaults; extra_args are appended afterwards and win over these.
fn apply_engine_settings(command: &mut Command, settings: &AppSettings) {
    // The Janas adapter may choose `--ctx-size` when that is what the probed
    // build advertises. In that case do not also pass the legacy `--ctx`.
    let uses_long_ctx = shell_words::split(&settings.extra_args)
        .map(|arguments| arguments.iter().any(|argument| argument == "--ctx-size"))
        .unwrap_or(false);
    if settings.ctx_size >= 512 && !uses_long_ctx {
        command.arg("--ctx").arg(settings.ctx_size.to_string());
    }
    if settings.cache_gib > 0.0 {
        command
            .arg("--cache")
            .arg(format!("{:.1}", settings.cache_gib));
    }

    match settings.mtp_mode.trim().to_ascii_lowercase().as_str() {
        "off" => {
            command.arg("--no-mtp");
        }
        "file" => {
            let path = settings.mtp_path.trim();
            if !path.is_empty() {
                command.arg("--mtp").arg(crate::settings::expand_home(path));
            }
        }
        _ => {}
    }
    let draft = settings.draft_path.trim();
    if !draft.is_empty() {
        command.arg("--draft").arg(crate::settings::expand_home(draft));
    }

    for (flag, value) in [
        ("--prompt-on", &settings.prompt_on),
        ("--reply-on", &settings.reply_on),
        ("--drafts-on", &settings.drafts_on),
        ("--mode", &settings.engine_mode),
    ] {
        let value = value.trim();
        if !value.is_empty() && !value.eq_ignore_ascii_case("auto") {
            command.arg(flag).arg(value);
        }
    }

    let think = settings.think.trim().to_ascii_lowercase();
    if think == "on" || think == "off" {
        command.arg("--think").arg(think);
    }
    if settings.npu_int8 {
        command.arg("--npu-int8");
    }

    // Janas exposes attention and KV-cache precision through its environment
    // rather than command-line flags. Keep the UI values in the engine's own
    // vocabulary: exact is float attention and fast is the 16-bit query path.
    match settings::normalize_janas_attention(&settings.janas_attention).as_str() {
        "exact" => {
            command.env("JANAS_ATTN", "float");
        }
        "fast" => {
            command.env("JANAS_ATTN", "int16");
        }
        _ => {}
    }
    // Janas v2026.12.15 reads all six KV cache modes from JANAS_KV. Keep
    // llama.cpp's `--cache-type-k/v` flags out of the Janas command.
    let kv = settings::normalize_janas_kv_cache(&settings.janas_kv_cache);
    if kv != "auto" {
        command.env("JANAS_KV", kv);
    }

    // A benchmark target can carry `KEY=value` extra flags. They are applied
    // last so an explicit target override wins over the saved settings above.
    for (name, value) in &settings.launch_env {
        // The launcher owns the API key environment variable.
        if name.eq_ignore_ascii_case("JANAS_API_KEY") {
            continue;
        }
        command.env(name, value);
    }
}

fn rank(status: EngineStatus) -> u8 {
    match status {
        EngineStatus::Disconnected => 0,
        EngineStatus::Indexing => 1,
        EngineStatus::LoadingModel => 2,
        EngineStatus::Ready => 3,
    }
}

/// The state words janas-server has printed since v2026.12.14. They are a
/// contract with the program that starts it, unlike the older free-form log
/// text the fallback below reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JanasState {
    Opening,
    Ready,
    Failed,
    Stopping,
}

fn janas_state_line(line: &str) -> Option<JanasState> {
    let rest = line.trim().strip_prefix("janas-server: state:")?.trim();
    let word = rest.split_whitespace().next()?;
    match word {
        "opening" => Some(JanasState::Opening),
        "ready" => Some(JanasState::Ready),
        "failed" => Some(JanasState::Failed),
        "stopping" => Some(JanasState::Stopping),
        _ => None,
    }
}

fn classify_log_line(line: &str) -> Option<EngineStatus> {
    let lower = line.to_ascii_lowercase();
    if lower.contains("loading")
        || lower.contains("opening")
        || lower.contains("resident")
        || lower.contains("expert cache")
        || lower.contains("reading weights")
    {
        Some(EngineStatus::LoadingModel)
    } else if lower.contains("index") || lower.contains("scanning") || lower.contains("converting") {
        Some(EngineStatus::Indexing)
    } else {
        None
    }
}

const MAX_SSE_BUFFER: usize = 8 * 1024 * 1024;
pub(crate) const MAX_TOOL_CALLS: usize = 8;
const MAX_TOOL_ROUNDS: usize = 6;

#[derive(Debug, Clone, Default)]
pub(crate) struct ToolCallDraft {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) arguments: String,
    /// Provider metadata returned with the call. Gemini sends
    /// `extra_content.google.thought_signature` here and rejects the tool-loop
    /// follow-up unless it is echoed back verbatim on the assistant tool call.
    pub(crate) extra_content: Option<serde_json::Value>,
}

impl ToolCallDraft {
    /// Build the assistant `tool_calls` entry sent back to the server.
    pub(crate) fn assistant_entry(&self, id: &str, arguments: &str) -> serde_json::Value {
        let mut entry = serde_json::json!({
            "id": id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": arguments,
            },
        });
        if let Some(extra) = self.extra_content.as_ref().filter(|value| !value.is_null()) {
            entry["extra_content"] = extra.clone();
        }
        entry
    }
}

/// Shared with `agent.rs`: the agent loop speaks the same stream format and
/// reuses this accumulator instead of growing a second parser.
#[derive(Debug, Default)]
pub(crate) struct StreamRound {
    pub(crate) content: String,
    pub(crate) tool_calls: Vec<ToolCallDraft>,
    /// Parallel tool calls beyond `MAX_TOOL_CALLS` that were discarded, so the
    /// agent loop can warn the model about the excess batch.
    pub(crate) discarded_tool_calls: usize,
    finish_reason: String,
    usage: Option<serde_json::Value>,
    malformed: usize,
    last_problem: Option<String>,
}

enum PayloadOutcome {
    Continue(Option<(String, String)>),
    Done,
    EngineError(String),
}

#[derive(Default)]
pub(crate) struct PayloadBatch {
    pub(crate) deltas: Vec<(String, String)>,
    pub(crate) done: bool,
    pub(crate) error: Option<String>,
}

pub(crate) enum SseItem {
    Data(String),
    Warning(String),
}

/// A forgiving Server-Sent Events reader. It accepts `data:` lines with LF or
/// CRLF, waits for multi-line JSON to complete, tolerates comments and unknown
/// fields, and also accepts newline-delimited raw JSON from servers that do not
/// implement SSE framing. Nothing here indexes a string by byte offset.
#[derive(Default)]
pub(crate) struct SseDecoder {
    buffer: Vec<u8>,
    data: String,
    warned_overflow: bool,
}

impl SseDecoder {
    pub(crate) fn feed(&mut self, chunk: &[u8]) -> Vec<SseItem> {
        let mut items = Vec::new();
        self.buffer.extend_from_slice(chunk);

        while let Some(position) = self.buffer.iter().position(|byte| *byte == b'\n') {
            let line_bytes: Vec<u8> = self.buffer.drain(..=position).collect();
            let line = String::from_utf8_lossy(&line_bytes);
            self.consume_line(&line, &mut items);
        }

        if self.buffer.len() > MAX_SSE_BUFFER {
            self.buffer.clear();
            self.data.clear();
            if !self.warned_overflow {
                self.warned_overflow = true;
                items.push(SseItem::Warning(
                    "A stream line exceeded the 8 MiB safety limit and was discarded.".into(),
                ));
            }
        }

        items
    }

    pub(crate) fn finish(&mut self) -> Vec<SseItem> {
        let mut items = Vec::new();
        if !self.buffer.is_empty() {
            let line = String::from_utf8_lossy(&self.buffer).to_string();
            self.buffer.clear();
            self.consume_line(&line, &mut items);
        }
        if !self.data.is_empty() {
            items.push(SseItem::Data(std::mem::take(&mut self.data)));
        }
        items
    }

    fn consume_line(&mut self, line: &str, items: &mut Vec<SseItem>) {
        let line = line.trim_end_matches(|character| character == '\r' || character == '\n');

        if line.is_empty() {
            if !self.data.is_empty() {
                items.push(SseItem::Data(std::mem::take(&mut self.data)));
            }
            return;
        }
        if line.starts_with(':') {
            return;
        }
        if let Some(rest) = line.strip_prefix("data:") {
            if !self.data.is_empty() {
                self.data.push('\n');
            }
            self.data.push_str(rest.trim_start());
            let trimmed = self.data.trim();
            if trimmed == "[DONE]" || serde_json::from_str::<serde_json::Value>(trimmed).is_ok() {
                items.push(SseItem::Data(std::mem::take(&mut self.data)));
            }
            return;
        }
        if line.starts_with("event:") || line.starts_with("id:") || line.starts_with("retry:") {
            return;
        }

        // Non-SSE servers sometimes send one JSON object per line.
        let trimmed = line.trim();
        if trimmed.starts_with('{') || trimmed.starts_with('[') {
            if !self.data.is_empty() {
                items.push(SseItem::Data(std::mem::take(&mut self.data)));
            }
            items.push(SseItem::Data(trimmed.to_string()));
        } else if !trimmed.is_empty() {
            items.push(SseItem::Warning(format!(
                "Ignored an unrecognised stream line ({} characters).",
                trimmed.chars().count()
            )));
        }
    }
}

pub(crate) fn drain_payloads(items: Vec<SseItem>, round: &mut StreamRound) -> PayloadBatch {
    let mut batch = PayloadBatch::default();
    for item in items {
        match item {
            SseItem::Warning(warning) => {
                round.malformed += 1;
                round.last_problem = Some(warning);
            }
            SseItem::Data(payload) => match consume_payload(&payload, round) {
                PayloadOutcome::Continue(Some(delta)) => batch.deltas.push(delta),
                PayloadOutcome::Continue(None) => {}
                PayloadOutcome::Done => {
                    batch.done = true;
                    break;
                }
                PayloadOutcome::EngineError(message) => {
                    batch.error = Some(message);
                    break;
                }
            },
        }
    }
    batch
}

fn consume_payload(payload: &str, round: &mut StreamRound) -> PayloadOutcome {
    let trimmed = payload.trim();
    if trimmed.is_empty() {
        return PayloadOutcome::Continue(None);
    }
    if trimmed == "[DONE]" {
        return PayloadOutcome::Done;
    }

    let value: serde_json::Value = match serde_json::from_str(trimmed) {
        Ok(value) => value,
        Err(err) => {
            round.malformed += 1;
            round.last_problem = Some(format!("Malformed stream JSON: {err}"));
            return PayloadOutcome::Continue(None);
        }
    };

    if let Some(error) = value.get("error").filter(|error| !error.is_null()) {
        return PayloadOutcome::EngineError(error_text(error));
    }

    if let Some(usage) = value.get("usage").filter(|usage| !usage.is_null()) {
        round.usage = Some(usage.clone());
    }

    let Some(choice) = value
        .get("choices")
        .and_then(serde_json::Value::as_array)
        .and_then(|choices| choices.first())
    else {
        return PayloadOutcome::Continue(None);
    };

    let mut content = String::new();
    let mut reasoning = String::new();

    if let Some(delta) = choice.get("delta").filter(|delta| delta.is_object()) {
        if let Some(value) = delta.get("content") {
            content = text_from_value(value);
        }
        for key in ["reasoning_content", "reasoning", "reasoning_text"] {
            if let Some(value) = delta.get(key) {
                let text = text_from_value(value);
                if !text.is_empty() {
                    reasoning = text;
                    break;
                }
            }
        }
        collect_tool_calls(delta, round);
    }

    // Some servers put text directly on the choice for the final chunk.
    if content.is_empty() {
        if let Some(value) = choice.get("text") {
            content = text_from_value(value);
        }
    }

    if let Some(reason) = choice
        .get("finish_reason")
        .and_then(serde_json::Value::as_str)
        .filter(|reason| !reason.is_empty())
    {
        round.finish_reason = reason.to_string();
    }

    if !content.is_empty() {
        round.content.push_str(&content);
    }

    if content.is_empty() && reasoning.is_empty() {
        PayloadOutcome::Continue(None)
    } else {
        PayloadOutcome::Continue(Some((content, reasoning)))
    }
}

fn text_from_value(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::String(text) => text.clone(),
        serde_json::Value::Array(parts) => parts
            .iter()
            .filter_map(|part| {
                part.get("text")
                    .and_then(serde_json::Value::as_str)
                    .or_else(|| part.get("content").and_then(serde_json::Value::as_str))
            })
            .collect::<Vec<_>>()
            .join(""),
        serde_json::Value::Object(map) => map
            .get("text")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_string(),
        _ => String::new(),
    }
}

fn collect_tool_calls(delta: &serde_json::Value, round: &mut StreamRound) {
    if let Some(calls) = delta
        .get("tool_calls")
        .and_then(serde_json::Value::as_array)
    {
        round.discarded_tool_calls += calls.len().saturating_sub(MAX_TOOL_CALLS);
        for (position, call) in calls.iter().enumerate().take(MAX_TOOL_CALLS) {
            // Gemini's OpenAI-compatible stream can omit `index` and send each
            // call whole in its own chunk. Match by id in that case so parallel
            // calls do not merge into slot 0.
            let index = call
                .get("index")
                .and_then(serde_json::Value::as_u64)
                .map(|index| index as usize)
                .unwrap_or_else(|| {
                    let id = call
                        .get("id")
                        .and_then(serde_json::Value::as_str)
                        .map(str::trim)
                        .filter(|id| !id.is_empty());
                    match id {
                        Some(id) => round
                            .tool_calls
                            .iter()
                            .position(|slot| slot.id == id)
                            .unwrap_or(round.tool_calls.len()),
                        None if position >= round.tool_calls.len() => position,
                        None => round.tool_calls.len().saturating_sub(1),
                    }
                });
            merge_tool_call(round, index, call);
        }
    }

    // The legacy single-function shape is still emitted by some models.
    if let Some(function) = delta
        .get("function_call")
        .filter(|function| function.is_object())
    {
        let mut wrapped = serde_json::json!({
            "id": "",
            "type": "function",
            "function": function,
        });
        if let Some(extra) = delta
            .get("extra_content")
            .filter(|value| !value.is_null())
        {
            wrapped["extra_content"] = extra.clone();
        }
        merge_tool_call(round, 0, &wrapped);
    }
}

fn merge_tool_call(round: &mut StreamRound, index: usize, call: &serde_json::Value) {
    if index >= MAX_TOOL_CALLS {
        round.malformed += 1;
        round.discarded_tool_calls = round
            .discarded_tool_calls
            .max(index + 1 - MAX_TOOL_CALLS);
        round.last_problem = Some("A stream tried to open more than 8 tool calls.".into());
        return;
    }
    while round.tool_calls.len() <= index {
        round.tool_calls.push(ToolCallDraft::default());
    }
    let slot = &mut round.tool_calls[index];

    if let Some(extra) = call
        .get("extra_content")
        .filter(|value| !value.is_null())
    {
        if slot.extra_content.is_none() {
            slot.extra_content = Some(extra.clone());
        }
    }

    if let Some(id) = call
        .get("id")
        .and_then(serde_json::Value::as_str)
        .filter(|id| !id.is_empty())
    {
        if slot.id.is_empty() {
            slot.id = id.to_string();
        }
    }

    if let Some(function) = call.get("function").filter(|value| value.is_object()) {
        if let Some(name) = function
            .get("name")
            .and_then(serde_json::Value::as_str)
            .filter(|name| !name.is_empty())
        {
            if slot.name.is_empty() {
                slot.name = name.to_string();
            }
        }
        if let Some(arguments) = function.get("arguments").filter(|value| !value.is_null()) {
            match arguments {
                serde_json::Value::String(text) => slot.arguments.push_str(text),
                other => slot.arguments.push_str(&other.to_string()),
            }
        }
    }
}

const RETRY_CHARS_PER_TOKEN: usize = 3;
const RETRY_MESSAGE_OVERHEAD: usize = 8;
const RETRY_REQUEST_OVERHEAD: usize = 512;

fn request_output_reserve(context_window: usize, requested_max: Option<u32>) -> usize {
    let half = (context_window / 2).max(512);
    let requested = requested_max
        .filter(|value| *value > 0)
        .map(|value| value as usize)
        .unwrap_or_else(|| (context_window / 4).clamp(1_024, 4_096));
    requested.clamp(512, half)
}

pub(crate) fn request_prompt_budget(context_window: usize, requested_max: Option<u32>) -> usize {
    context_window
        .saturating_sub(request_output_reserve(context_window, requested_max))
        .saturating_sub(RETRY_REQUEST_OVERHEAD)
        .max(256)
}

fn tool_schema_tokens(tools: &[serde_json::Value]) -> usize {
    if tools.is_empty() {
        return 0;
    }
    retry_text_tokens(&tools_schema(tools).to_string())
}

/// Keep only the tool schemas owned by pinned MCP servers.
fn tools_for_pinned_servers(
    tools: &[serde_json::Value],
    owners: &HashMap<String, String>,
    pinned: &HashSet<String>,
) -> Vec<serde_json::Value> {
    tools
        .iter()
        .filter(|tool| {
            let name = tool
                .pointer("/function/name")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();
            owners
                .get(name)
                .map(|server| pinned.contains(server))
                .unwrap_or(false)
        })
        .cloned()
        .collect()
}

/// Make the MCP tool schemas fit the prompt budget. Pinned servers keep their
/// tools while unpinned servers are dropped first; if even the pinned set does
/// not fit, every tool is omitted. Returns the notice to show, if any.
fn fit_mcp_tools(
    runtime: Option<&McpRuntime>,
    tools: &mut Vec<serde_json::Value>,
    pinned_servers: &[String],
    message_cost: usize,
    budget: usize,
    context_window: usize,
) -> Option<String> {
    if tools.is_empty() {
        return None;
    }
    let tools_cost = tool_schema_tokens(tools);
    if message_cost + tools_cost <= budget {
        return None;
    }
    let pinned: HashSet<String> = pinned_servers
        .iter()
        .map(|name| name.trim().to_string())
        .filter(|name| !name.is_empty())
        .collect();
    if !pinned.is_empty() {
        if let Some(runtime) = runtime {
            let kept = tools_for_pinned_servers(tools, &runtime.tool_owners(), &pinned);
            if !kept.is_empty() && message_cost + tool_schema_tokens(&kept) <= budget {
                let omitted = tools.len() - kept.len();
                let names = pinned_servers.join(", ");
                *tools = kept;
                return Some(format!(
                    "The MCP tool schemas did not fit the remaining prompt budget, so {omitted} tool(s) from unpinned servers were omitted. Pinned server(s) {names} kept their tools."
                ));
            }
        }
    }
    let omitted = tools.len();
    tools.clear();
    let pinned_note = if pinned_servers.is_empty() {
        String::new()
    } else {
        format!(
            " Pinned server(s) {} could not be kept either; unpin them or raise the Context window.",
            pinned_servers.join(", ")
        )
    };
    Some(format!(
        "The enabled MCP server advertises {omitted} tools whose definitions need about {tools_cost} tokens. They do not fit in this {context_window}-token context, so this turn is running without MCP tools.{pinned_note} Disable the server in MCP Hub or use a smaller MCP server."
    ))
}

/// Conservative token count for the retry path. ASCII text is treated as three
/// characters per token; non-ASCII text is counted per character so CJK prompts
/// are not underestimated.
pub(crate) fn retry_text_tokens(text: &str) -> usize {
    let mut ascii = 0usize;
    let mut wide = 0usize;
    for character in text.chars() {
        if character.is_ascii() {
            ascii += 1;
        } else {
            wide += 1;
        }
    }
    (ascii + 2) / RETRY_CHARS_PER_TOKEN + wide
}

fn retry_message_cost(message: &serde_json::Value) -> usize {
    let content_cost = match message.get("content") {
        Some(serde_json::Value::String(text)) => retry_text_tokens(text),
        Some(serde_json::Value::Array(parts)) => parts
            .iter()
            .map(|part| {
                if part.get("type").and_then(serde_json::Value::as_str) == Some("text") {
                    retry_text_tokens(
                        part.get("text")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or_default(),
                    )
                } else {
                    512
                }
            })
            .sum(),
        _ => 0,
    };
    content_cost + RETRY_MESSAGE_OVERHEAD
}

fn clip_retry_text(text: &str, max_tokens: usize) -> String {
    let max_chars = max_tokens.saturating_mul(RETRY_CHARS_PER_TOKEN);
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let cut = text
        .char_indices()
        .nth(max_chars)
        .map(|(index, _)| index)
        .unwrap_or(text.len());
    format!(
        "{}\n\n[… older context trimmed to fit the engine window …]",
        text[..cut].trim_end()
    )
}

pub(crate) fn context_limit_from_error(body: &str) -> Option<u32> {
    let lower = body.to_ascii_lowercase();
    for marker in ["\"n_ctx\"", "context size (", "context ("] {
        let Some(start) = lower.find(marker) else {
            continue;
        };
        let digits: String = body[start + marker.len()..]
            .chars()
            .skip_while(|character| !character.is_ascii_digit())
            .take_while(char::is_ascii_digit)
            .collect();
        if let Ok(value) = digits.parse::<u32>() {
            if value >= 512 {
                return Some(value);
            }
        }
    }
    None
}

/// Rebuild a prompt around the current user turn when the server reports that
/// it allocates a smaller context than the one we budgeted for. The system
/// message keeps its opening instructions; older conversation and oversized
/// attached context are dropped. Tool-call fragments are omitted because a
/// partial assistant/tool pair is not valid chat history.
/// A pre-send error when the system prompt, pinned attached context and pinned
/// turns alone exceed the prompt budget. Naming the pinned items is deliberate:
/// the turn must not be sent with them silently dropped.
/// Build the OpenAI-style content array for the final user turn. Multi-image
/// batches keep the exact attachment order so the model can refer to "page 1",
/// "image 2", and so on.
fn user_content_with_images(text: &str, images: &[String]) -> serde_json::Value {
    if images.is_empty() {
        return serde_json::Value::String(text.to_string());
    }
    let mut parts = vec![serde_json::json!({ "type": "text", "text": text })];
    for image in images {
        parts.push(serde_json::json!({
            "type": "image_url",
            "image_url": { "url": image }
        }));
    }
    serde_json::Value::Array(parts)
}

fn message_role(message: &serde_json::Value) -> &str {
    message
        .get("role")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
}

fn pinned_budget_error(
    messages: &[serde_json::Value],
    pinned: &[bool],
    budget: usize,
    context_window: usize,
    requested_max: Option<u32>,
    has_pinned_context: bool,
) -> Option<String> {
    let system_cost = messages
        .iter()
        .find(|message| message_role(message) == "system")
        .map(retry_message_cost)
        .unwrap_or(0);
    let pinned_turns: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter(|(index, message)| {
            message_role(message) != "system" && pinned.get(*index).copied().unwrap_or(false)
        })
        .map(|(_, message)| retry_message_cost(message))
        .collect();
    let current_cost = messages
        .iter()
        .rposition(|message| message_role(message) == "user")
        .map(|index| retry_message_cost(&messages[index]))
        .unwrap_or(0);
    let pinned_total: usize = pinned_turns.iter().sum();
    let total = system_cost + pinned_total + current_cost;
    if total <= budget {
        return None;
    }
    let reserve = request_output_reserve(context_window, requested_max);
    let detail = match (has_pinned_context, pinned_turns.len()) {
        (true, 0) => "The pinned attached context needs".to_string(),
        (true, turns) => format!(
            "The pinned attached context and {turns} pinned turn(s) need"
        ),
        (false, turns) => format!("The {turns} pinned turn(s) need"),
    };
    Some(format!(
        "{detail} about {pinned_total} tokens, and the system prompt plus this message bring the request to {total} tokens. This {context_window}-token context leaves {budget} for input after reserving {reserve} tokens for the reply. Unpin or evict some pinned items, shorten the message, or raise the active Context window in Engine Settings."
    ))
}

/// Rebuild a prompt around the current user turn when the server reports that
/// it allocates a smaller context than the one we budgeted for. The system
/// message keeps its opening instructions; older conversation and oversized
/// attached context are dropped. Pinned turns are counted as essentials and
/// are never dropped. Tool-call fragments are omitted because a partial
/// assistant/tool pair is not valid chat history.
pub(crate) fn trim_messages_to_context(
    messages: &[serde_json::Value],
    pinned: &[bool],
    pinned_system: bool,
    context_window: u32,
    requested_max: Option<u32>,
) -> Option<Vec<serde_json::Value>> {
    let context_window = context_window as usize;
    if context_window < 512 {
        return None;
    }

    let reserve = request_output_reserve(context_window, requested_max);
    let budget = context_window
        .saturating_sub(reserve)
        .saturating_sub(RETRY_REQUEST_OVERHEAD);
    if budget < 256 {
        return None;
    }

    let is_pinned = |index: usize| pinned.get(index).copied().unwrap_or(false);

    let current_index = messages
        .iter()
        .rposition(|message| message_role(message) == "user")?;
    let current = messages[current_index].clone();
    let current_cost = retry_message_cost(&current);
    if current_cost > budget {
        return None;
    }

    let system_index = messages
        .iter()
        .position(|message| message_role(message) == "system");
    let mut system_message = None;
    let mut system_cost = 0usize;
    if let Some(index) = system_index {
        let mut message = messages[index].clone();
        if let Some(text) = message.get("content").and_then(serde_json::Value::as_str) {
            let allowance = (budget / 2)
                .min(budget.saturating_sub(current_cost))
                .max(256);
            // Pinned attached context sits at the end of the system message,
            // so clipping the prefix would cut it off. Keep the message whole
            // when it carries pinned context; the essentials check below is
            // what decides whether the turn can be sent at all.
            if !pinned_system && retry_message_cost(&message) > allowance {
                message["content"] = serde_json::Value::String(clip_retry_text(
                    text,
                    allowance.saturating_sub(RETRY_MESSAGE_OVERHEAD),
                ));
            }
        }
        system_cost = retry_message_cost(&message);
        system_message = Some(message);
    }

    // Pinned turns are essentials: keep every one of them, then fill the rest
    // of the budget with the newest unpinned turns.
    let pinned_prior: Vec<usize> = (0..current_index)
        .filter(|index| Some(*index) != system_index && is_pinned(*index))
        .collect();
    let pinned_cost: usize = pinned_prior
        .iter()
        .map(|index| retry_message_cost(&messages[*index]))
        .sum();
    if system_cost + pinned_cost + current_cost > budget {
        return None;
    }

    let mut remaining = budget - system_cost - pinned_cost - current_cost;
    let mut kept: Vec<(usize, serde_json::Value)> = pinned_prior
        .iter()
        .map(|index| (*index, messages[*index].clone()))
        .collect();
    for index in (0..current_index).rev() {
        if Some(index) == system_index || is_pinned(index) {
            continue;
        }
        let message = &messages[index];
        let role = message_role(message);
        if role == "tool" || message.get("tool_calls").is_some() {
            continue;
        }
        let cost = retry_message_cost(message);
        if cost <= remaining {
            kept.push((index, message.clone()));
            remaining -= cost;
        } else {
            break;
        }
    }
    kept.sort_by_key(|(index, _)| *index);

    let mut result = Vec::new();
    if let Some(system) = system_message {
        result.push(system);
    }
    result.extend(kept.into_iter().map(|(_, message)| message));
    result.push(current);
    Some(result)
}

fn error_text(error: &serde_json::Value) -> String {
    if let Some(message) = error
        .get("message")
        .and_then(serde_json::Value::as_str)
        .filter(|message| !message.is_empty())
    {
        return message.to_string();
    }
    if let Some(message) = error.as_str().filter(|message| !message.is_empty()) {
        return message.to_string();
    }
    truncate_line(&error.to_string(), 800)
}

fn emit_batch<R: Runtime>(
    app: &AppHandle<R>,
    chat_id: &str,
    request_id: &str,
    batch: &PayloadBatch,
    saw_output: &mut bool,
    first_token_ms: &mut Option<u64>,
    started: Instant,
) {
    for (delta, reasoning) in &batch.deltas {
        *saw_output = true;
        if first_token_ms.is_none() {
            *first_token_ms = Some(started.elapsed().as_millis() as u64);
        }
        let _ = app.emit(
            "chat://delta",
            ChatDeltaEvent {
                chat_id: chat_id.to_string(),
                request_id: request_id.to_string(),
                delta: delta.clone(),
                reasoning: reasoning.clone(),
            },
        );
    }
}

fn emit_chat_notice<R: Runtime>(
    app: &AppHandle<R>,
    chat_id: &str,
    request_id: &str,
    message: String,
) {
    emit_chat_notice_level(app, chat_id, request_id, message, "error");
}

fn emit_chat_notice_level<R: Runtime>(
    app: &AppHandle<R>,
    chat_id: &str,
    request_id: &str,
    message: String,
    level: &str,
) {
    let _ = app.emit(
        "chat://notice",
        ChatNoticeEvent {
            chat_id: chat_id.to_string(),
            request_id: request_id.to_string(),
            message,
            level: level.to_string(),
        },
    );
}

fn tools_schema(mcp_tools: &[serde_json::Value]) -> serde_json::Value {
    let mut tools = vec![serde_json::json!({
        "type": "function",
        "function": {
            "name": "save_to_memory_bank",
            "description": "Save one durable fact about the user, their preferences, their project, or a decision so it can be recalled in future chats. Call this proactively when you learn such a fact. Save exactly one concise standalone fact per call. Never save secrets, passwords, API keys, transient requests, or guesses.",
            "parameters": {
                "type": "object",
                "properties": {
                    "fact": {
                        "type": "string",
                        "description": "One concise, standalone fact, written so it makes sense without the current conversation."
                    }
                },
                "required": ["fact"],
                "additionalProperties": false
            }
        }
    })];
    tools.extend(mcp_tools.iter().cloned());
    serde_json::Value::Array(tools)
}

struct ToolRun {
    assistant_calls: Vec<serde_json::Value>,
    messages: Vec<serde_json::Value>,
}

async fn run_tools<R: Runtime>(
    engine: &EngineManager,
    app: &AppHandle<R>,
    memory: &MemoryStore,
    mut mcp: Option<&mut McpRuntime>,
    chat_id: &str,
    request_id: &str,
    cancel: &AtomicBool,
    calls: &[ToolCallDraft],
) -> ToolRun {
    let selected: Vec<ToolCallDraft> = calls.iter().take(MAX_TOOL_CALLS).cloned().collect();
    let mut assistant_calls = Vec::new();
    let mut ids = Vec::new();

    for call in &selected {
        let id = if call.id.trim().is_empty() {
            format!("call_{}", uuid::Uuid::new_v4().simple())
        } else {
            call.id.clone()
        };
        let arguments = if call.arguments.trim().is_empty() {
            "{}".to_string()
        } else {
            call.arguments.clone()
        };
        assistant_calls.push(call.assistant_entry(&id, &arguments));
        ids.push(id);
    }

    let mut messages = Vec::new();
    for (call, id) in selected.iter().zip(ids) {
        let result = if call.name == "save_to_memory_bank" {
            match parse_tool_arguments(&call.arguments) {
                Ok(arguments) => {
                    let fact = arguments
                        .get("fact")
                        .and_then(serde_json::Value::as_str)
                        .map(str::trim)
                        .unwrap_or_default();
                    if fact.is_empty() {
                        serde_json::json!({
                            "ok": false,
                            "error": "The 'fact' argument must be a non-empty string.",
                        })
                    } else {
                        let result = tool_result_json(memory, fact);
                        if result
                            .get("saved")
                            .and_then(serde_json::Value::as_bool)
                            .unwrap_or(false)
                        {
                            let _ = app.emit("memory://changed", memory.list());
                        }
                        result
                    }
                }
                Err(err) => serde_json::json!({
                    "ok": false,
                    "error": err,
                }),
            }
        } else if let Some(runtime) = mcp.as_deref_mut() {
            if let Some(route) = runtime.route(&call.name) {
                // A tool server can touch files or another system. Unless the
                // user opted this server out of the gate, pause the stream and
                // ask before executing it. Agent mode has its own policy.
                let approved = if runtime.auto_approves(&route.server) {
                    true
                } else {
                    match engine.request_chat_approval(request_id, &id) {
                        Ok(receiver) => {
                            let _ = app.emit(
                                "chat://tool-approval",
                                ChatToolApprovalEvent {
                                    chat_id: chat_id.to_string(),
                                    request_id: request_id.to_string(),
                                    call_id: id.clone(),
                                    server: route.server.clone(),
                                    tool: route.tool.clone(),
                                    arguments: truncate_line(&call.arguments, 2_000),
                                    risk: chat_mcp_risk(&route.tool).into(),
                                    reason: format!(
                                        "The model wants to run `{}` on the `{}` MCP server. The reply is paused until you approve or deny it.",
                                        route.tool, route.server
                                    ),
                                },
                            );
                            await_chat_approval(receiver, cancel).await
                                == ChatApproval::Approved
                        }
                        Err(_) => false,
                    }
                };

                if !approved {
                    let message = if cancel.load(Ordering::Relaxed) {
                        "The tool call was cancelled because the reply was stopped."
                    } else {
                        "The user rejected this tool call."
                    };
                    let _ = app.emit(
                        "mcp://activity",
                        McpActivityEvent {
                            server: route.server.clone(),
                            tool: route.tool.clone(),
                            level: "info".into(),
                            message: message.to_string(),
                        },
                    );
                    serde_json::json!({ "ok": false, "error": message })
                } else {
                    match parse_tool_arguments(&call.arguments) {
                        Ok(arguments) if arguments.is_object() => {
                            let _ = app.emit(
                                "mcp://activity",
                                McpActivityEvent {
                                    server: route.server.clone(),
                                    tool: route.tool.clone(),
                                    level: "info".into(),
                                    message: format!(
                                        "Calling {} on {}...",
                                        route.tool, route.server
                                    ),
                                },
                            );
                            match runtime.call_tool(&call.name, arguments) {
                                Ok(value) => {
                                    let is_error = value
                                        .get("isError")
                                        .and_then(serde_json::Value::as_bool)
                                        .unwrap_or(false);
                                    let summary = mcp_result_summary(&value);
                                    let _ = app.emit(
                                        "mcp://activity",
                                        McpActivityEvent {
                                            server: route.server.clone(),
                                            tool: route.tool.clone(),
                                            level: if is_error { "error".into() } else { "info".into() },
                                            message: if is_error {
                                                format!("{} returned an error: {summary}", route.tool)
                                            } else {
                                                format!("{} returned: {summary}", route.tool)
                                            },
                                        },
                                    );
                                    value
                                }
                                Err(err) => {
                                    let _ = app.emit(
                                        "mcp://activity",
                                        McpActivityEvent {
                                            server: route.server.clone(),
                                            tool: route.tool.clone(),
                                            level: "error".into(),
                                            message: format!("{} failed: {err}", route.tool),
                                        },
                                    );
                                    serde_json::json!({ "ok": false, "error": err })
                                }
                            }
                        }
                        Ok(_) => serde_json::json!({
                            "ok": false,
                            "error": "MCP tool arguments must be a JSON object.",
                        }),
                        Err(err) => serde_json::json!({ "ok": false, "error": err }),
                    }
                }
            } else {
                serde_json::json!({
                    "ok": false,
                    "error": format!("Unknown tool '{}'.", call.name),
                })
            }
        } else {
            serde_json::json!({
                "ok": false,
                "error": format!("Unknown tool '{}'.", call.name),
            })
        };

        messages.push(serde_json::json!({
            "role": "tool",
            "tool_call_id": id,
            "name": call.name,
            "content": result.to_string(),
        }));
    }

    ToolRun {
        assistant_calls,
        messages,
    }
}

async fn await_chat_approval(
    mut receiver: oneshot::Receiver<ChatApproval>,
    cancel: &AtomicBool,
) -> ChatApproval {
    let deadline = Instant::now() + Duration::from_secs(300);
    loop {
        if cancel.load(Ordering::Relaxed) {
            return ChatApproval::Rejected;
        }
        if Instant::now() >= deadline {
            return ChatApproval::Rejected;
        }
        tokio::select! {
            result = &mut receiver => {
                return result.unwrap_or(ChatApproval::Rejected);
            }
            _ = tokio::time::sleep(Duration::from_millis(200)) => {}
        }
    }
}

fn chat_mcp_risk(tool: &str) -> &'static str {
    const READ_PREFIXES: [&str; 14] = [
        "read", "list", "get", "search", "find", "stat", "cat", "head", "tail",
        "grep", "glob", "show", "describe", "inspect",
    ];
    let lower = tool.to_ascii_lowercase();
    for prefix in READ_PREFIXES {
        if lower == prefix
            || lower.starts_with(&format!("{prefix}_"))
            || lower.contains(&format!("_{prefix}"))
        {
            return "read_only";
        }
    }
    "mutating"
}

pub(crate) fn parse_tool_arguments(raw: &str) -> Result<serde_json::Value, String> {
    if raw.trim().is_empty() {
        return Ok(serde_json::json!({}));
    }
    serde_json::from_str(raw)
        .map_err(|err| format!("The tool arguments were not valid JSON: {err}"))
}

fn mcp_result_summary(value: &serde_json::Value) -> String {
    if let Some(text) = value
        .pointer("/content/0/text")
        .and_then(serde_json::Value::as_str)
        .filter(|text| !text.trim().is_empty())
    {
        return truncate_line(text, 220);
    }
    truncate_line(&value.to_string(), 220)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn janas_attention_and_kv_are_passed_as_environment_overrides() {
        let mut settings = AppSettings::default();
        settings.janas_attention = "fast".into();
        settings.janas_kv_cache = "16".into();
        settings.llama_direct_cpu_moe = true;
        settings.llama_cpu_threads = 8;

        let mut command = Command::new("janas-server");
        apply_engine_settings(&mut command, &settings);
        let env: Vec<(String, Option<String>)> = command
            .get_envs()
            .map(|(key, value)| {
                (
                    key.to_string_lossy().to_string(),
                    value.map(|value| value.to_string_lossy().to_string()),
                )
            })
            .collect();
        assert!(env.contains(&("JANAS_ATTN".into(), Some("int16".into()))));
        assert!(env.contains(&("JANAS_KV".into(), Some("16".into()))));

        // Every mode the Janas v2026.12.15 KV cache supports reaches the
        // server through JANAS_KV, never through llama.cpp's cache flags.
        for mode in ["8", "16", "k8v4", "fp16", "bf16"] {
            settings.janas_kv_cache = mode.into();
            let mut command = Command::new("janas-server");
            apply_engine_settings(&mut command, &settings);
            let kv = command
                .get_envs()
                .find(|(key, _)| key.to_string_lossy() == "JANAS_KV")
                .and_then(|(_, value)| value)
                .map(|value| value.to_string_lossy().to_string());
            assert_eq!(kv.as_deref(), Some(mode));
            let args: Vec<String> = command
                .get_args()
                .map(|arg| arg.to_string_lossy().to_string())
                .collect();
            assert!(
                !args
                    .iter()
                    .any(|arg| arg == "--cache-type-k" || arg == "--cache-type-v"),
                "leaked a llama.cpp cache flag for {mode}"
            );
        }

        // The llama-only direct-compute settings must never leak into Janas.
        let args: Vec<String> = command
            .get_args()
            .map(|arg| arg.to_string_lossy().to_string())
            .collect();
        for flag in [
            "--cpu-moe",
            "--moe-cache-mib",
            "--moe-cache-cpu-share",
            "--threads",
        ] {
            assert!(
                !args.iter().any(|arg| arg == flag),
                "leaked {flag} to the Janas command"
            );
        }

        settings.janas_attention = "auto".into();
        settings.janas_kv_cache = "auto".into();
        let mut auto = Command::new("janas-server");
        apply_engine_settings(&mut auto, &settings);
        assert!(auto.get_envs().next().is_none());
    }

    #[test]
    fn janas_launch_env_cannot_override_the_api_key() {
        let mut settings = AppSettings::default();
        settings.launch_env = vec![
            ("JANAS_API_KEY".into(), "injected".into()),
            ("janas_api_key".into(), "injected-lower".into()),
            ("JANAS_KV".into(), "8".into()),
        ];
        let mut command = Command::new("janas-server");
        apply_engine_settings(&mut command, &settings);
        let envs: Vec<(String, Option<String>)> = command
            .get_envs()
            .map(|(name, value)| {
                (
                    name.to_string_lossy().to_string(),
                    value.map(|value| value.to_string_lossy().to_string()),
                )
            })
            .collect();
        assert!(
            !envs
                .iter()
                .any(|(name, _)| name.eq_ignore_ascii_case("JANAS_API_KEY")),
            "launch_env leaked JANAS_API_KEY"
        );
        assert!(
            envs.iter()
                .any(|(name, value)| name == "JANAS_KV" && value.as_deref() == Some("8")),
            "other launch_env entries must still apply"
        );
    }

    #[test]
    fn janas_mtp_and_draft_settings_reach_the_command_line() {
        let args_of = |settings: &AppSettings| -> String {
            let mut command = Command::new("janas-server");
            apply_engine_settings(&mut command, settings);
            command
                .get_args()
                .map(|arg| arg.to_string_lossy().to_string())
                .collect::<Vec<String>>()
                .join(" ")
        };

        // Auto is the engine's own default: no speculation flags are added.
        let mut settings = AppSettings::default();
        let auto = args_of(&settings);
        assert!(!auto.contains("--mtp"));
        assert!(!auto.contains("--draft"));

        // Off asks janas-server to disable MTP explicitly.
        settings.mtp_mode = "off".into();
        let off = args_of(&settings);
        assert!(off.contains("--no-mtp"));
        assert!(!off.contains(" --mtp"));

        // A block file, a draft model and the draft device are all forwarded.
        settings.mtp_mode = "file".into();
        settings.mtp_path = "~/models/model-mtp.jns".into();
        settings.draft_path = "~/models/draft.jns".into();
        settings.drafts_on = "npu+gpu".into();
        // A Janas projector is discovered from `.vision.jns`; it must never
        // leak llama.cpp's `--mmproj` flag into the Janas command.
        settings.llama_mmproj_path = "~/models/model.vision.jns".into();
        let args = args_of(&settings);
        assert!(args.contains("--mtp"));
        assert!(args.contains("model-mtp.jns"));
        assert!(args.contains("--draft"));
        assert!(args.contains("draft.jns"));
        assert!(args.contains("--drafts-on npu+gpu"));
        assert!(!args.contains("--mmproj"), "{args}");

        // llama.cpp's speculative flags are a separate engine surface.
        assert!(!args.contains("--spec-type"));
        assert!(!args.contains("--spec-draft-model"));
    }

    #[test]
    fn reads_context_limits_from_both_engine_error_shapes() {
        let llama = r#"{"error":{"code":400,"message":"request (74373 tokens) exceeds the available context size (16384 tokens)","type":"exceed_context_size_error","n_prompt_tokens":74373,"n_ctx":16384}}"#;
        assert_eq!(context_limit_from_error(llama), Some(16_384));

        let janas = "The conversation (74373 tokens) and a reply do not fit in the context (16384 tokens)";
        assert_eq!(context_limit_from_error(janas), Some(16_384));
        assert_eq!(context_limit_from_error("HTTP 500: model failed"), None);
    }

    #[test]
    fn retry_trims_oversized_context_and_preserves_the_current_turn() {
        let mut messages = vec![serde_json::json!({
            "role": "system",
            "content": "Core instructions. ".repeat(2_000)
        })];
        for index in 0..20 {
            messages.push(serde_json::json!({
                "role": if index % 2 == 0 { "user" } else { "assistant" },
                "content": format!("Historical turn {index}. {}", "detail ".repeat(1_500))
            }));
        }
        messages.push(serde_json::json!({
            "role": "user",
            "content": "What should I do next?"
        }));

        let pinned = vec![false; messages.len()];
        let trimmed = trim_messages_to_context(&messages, &pinned, false, 16_384, None)
            .expect("trimmed prompt");
        assert!(trimmed.len() < messages.len());
        assert_eq!(trimmed.last().unwrap()["content"], "What should I do next?");
        assert!(trimmed[0]["content"]
            .as_str()
            .unwrap_or_default()
            .contains("older context trimmed"));
        let estimated: usize = trimmed.iter().map(retry_message_cost).sum();
        assert!(
            estimated <= 11_776,
            "retry prompt still too large: {estimated}"
        );
    }

    #[test]
    fn pinned_context_and_turns_survive_budget_trimming() {
        // A pinned attached project file lives at the end of the system
        // prompt; clipping the prefix would cut it off, so the whole system
        // message must survive.
        let mut messages = vec![serde_json::json!({
            "role": "system",
            "content": format!(
                "Core instructions.\n\n=== src/lib.rs ===\n{}",
                "pinned project file ".repeat(160)
            )
        })];
        let mut pinned = vec![false];
        for index in 0..20 {
            messages.push(serde_json::json!({
                "role": if index % 2 == 0 { "user" } else { "assistant" },
                "content": format!("Historical turn {index}. {}", "detail ".repeat(500))
            }));
            // One early turn is pinned; it is older than everything the
            // budget would normally keep.
            pinned.push(index == 2);
        }
        messages.push(serde_json::json!({
            "role": "user",
            "content": "What should I do next?"
        }));
        pinned.push(false);

        let trimmed = trim_messages_to_context(&messages, &pinned, true, 16_384, None)
            .expect("trimmed prompt");
        assert!(trimmed.len() < messages.len());
        assert!(
            trimmed[0]["content"]
                .as_str()
                .unwrap_or_default()
                .contains("=== src/lib.rs ==="),
            "pinned project file was truncated"
        );
        assert!(
            trimmed.iter().any(|message| message["content"]
                .as_str()
                .unwrap_or_default()
                .starts_with("Historical turn 2.")),
            "pinned turn was dropped"
        );
        assert_eq!(trimmed.last().unwrap()["content"], "What should I do next?");
        let estimated: usize = trimmed.iter().map(retry_message_cost).sum();
        assert!(
            estimated <= 11_776,
            "retry prompt still too large: {estimated}"
        );
    }

    #[test]
    fn oversized_pinned_turns_are_refused_before_sending() {
        let messages = vec![
            serde_json::json!({"role": "system", "content": "You are Janas."}),
            serde_json::json!({"role": "user", "content": "x".repeat(60_000)}),
            serde_json::json!({"role": "user", "content": "and now?"}),
        ];
        let pinned = vec![false, true, false];
        let budget = request_prompt_budget(8_192, Some(2_048));
        let error = pinned_budget_error(&messages, &pinned, budget, 8_192, Some(2_048), false)
            .expect("oversized pins must be refused");
        assert!(error.contains("1 pinned turn"), "unclear error: {error}");
        assert!(error.contains("Unpin or evict"), "unclear error: {error}");

        // The same shape fits comfortably when the pinned turn is small.
        let small = vec![
            serde_json::json!({"role": "system", "content": "You are Janas."}),
            serde_json::json!({"role": "user", "content": "short pinned turn"}),
            serde_json::json!({"role": "user", "content": "and now?"}),
        ];
        assert!(
            pinned_budget_error(&small, &pinned, budget, 8_192, Some(2_048), false).is_none()
        );
    }

    #[test]
    fn pinned_mcp_servers_keep_their_tools() {
        let tool = |name: &str| {
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": "x".repeat(2_000),
                    "parameters": { "type": "object", "properties": {} }
                }
            })
        };
        let tools = vec![tool("mcp_1_search"), tool("mcp_2_write")];
        let owners: HashMap<String, String> = [
            ("mcp_1_search".to_string(), "Docs".to_string()),
            ("mcp_2_write".to_string(), "Files".to_string()),
        ]
        .into_iter()
        .collect();
        let pinned: HashSet<String> = ["Files".to_string()].into_iter().collect();
        let kept = tools_for_pinned_servers(&tools, &owners, &pinned);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].pointer("/function/name").unwrap(), "mcp_2_write");
    }

    #[test]
    fn fit_mcp_tools_reports_why_pinned_tools_were_dropped() {
        let mut tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "mcp_1_search",
                "description": "x".repeat(4_000),
                "parameters": { "type": "object", "properties": {} }
            }
        })];
        let notice = fit_mcp_tools(None, &mut tools, &["Docs".to_string()], 0, 256, 8_192)
            .expect("oversized tools are reported");
        assert!(tools.is_empty());
        assert!(notice.contains("Pinned server(s) Docs could not be kept"));

        let mut small = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "mcp_1_search",
                "description": "short",
                "parameters": { "type": "object", "properties": {} }
            }
        })];
        assert!(fit_mcp_tools(None, &mut small, &[], 0, 8_192, 8_192).is_none());
    }

    #[test]
    fn multi_image_content_keeps_exact_attachment_order() {
        let content = user_content_with_images(
            "Compare these pages",
            &[
                "data:image/png;base64,page1".into(),
                "data:image/png;base64,page2".into(),
                "data:image/jpeg;base64,image3".into(),
            ],
        );
        let parts = content.as_array().expect("content array");
        assert_eq!(parts.len(), 4);
        assert_eq!(parts[0]["type"], "text");
        assert_eq!(parts[1]["image_url"]["url"], "data:image/png;base64,page1");
        assert_eq!(parts[2]["image_url"]["url"], "data:image/png;base64,page2");
        assert_eq!(parts[3]["image_url"]["url"], "data:image/jpeg;base64,image3");
        assert_eq!(user_content_with_images("plain", &[]) , serde_json::json!("plain"));
    }

    #[test]
    fn wire_messages_default_pinned_to_false() {
        let message: WireMessage =
            serde_json::from_str(r#"{"role":"user","content":"hi"}"#).expect("legacy message");
        assert!(!message.pinned);
        let message: WireMessage = serde_json::from_str(
            r#"{"role":"user","content":"hi","pinned":true}"#,
        )
        .expect("pinned message");
        assert!(message.pinned);
    }

    #[test]
    fn chat_approvals_resolve_and_cancel() {
        let manager = EngineManager::new(8080);
        let mut receiver = manager
            .request_chat_approval("request", "call")
            .expect("register approval");
        assert!(manager.resolve_chat_approval("request", "call", true));
        assert_eq!(receiver.try_recv().expect("decision"), ChatApproval::Approved);

        let mut receiver = manager
            .request_chat_approval("request-2", "call-2")
            .expect("register approval");
        manager.cancel_chat_approvals("request-2");
        assert_eq!(receiver.try_recv().expect("decision"), ChatApproval::Rejected);
        assert!(!manager.resolve_chat_approval("request-2", "call-2", true));
    }

    #[test]
    fn huge_mcp_tool_schema_is_recognized_as_unfit() {
        let huge = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "huge_tool",
                "description": "x".repeat(300_000),
                "parameters": { "type": "object", "properties": {} }
            }
        })];
        let small = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "small_tool",
                "description": "A short description",
                "parameters": { "type": "object", "properties": {} }
            }
        })];
        let budget = request_prompt_budget(16_384, Some(4_096));
        assert!(tool_schema_tokens(&huge) > budget);
        assert!(tool_schema_tokens(&small) < budget);
        let messages = vec![serde_json::json!({"role": "system", "content": "You are Janas."})];
        let message_cost: usize = messages.iter().map(retry_message_cost).sum();
        assert!(message_cost + tool_schema_tokens(&huge) > budget);
    }

    #[test]
    fn sse_decoder_joins_split_chunks_and_flushes_the_tail() {
        let mut decoder = SseDecoder::default();
        assert!(decoder
            .feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"hel")
            .is_empty());
        let items = decoder.feed(b"lo\"}}]}\r\n\r\n");
        assert_eq!(items.len(), 1);
        match &items[0] {
            SseItem::Data(payload) => assert!(payload.contains("hello")),
            SseItem::Warning(_) => panic!("expected data, got a warning"),
        }

        let items = decoder.feed(b"data: [DONE]\n\n");
        assert_eq!(items.len(), 1);
        assert!(matches!(&items[0], SseItem::Data(payload) if payload == "[DONE]"));

        let mut tail = SseDecoder::default();
        assert!(tail.feed(b"data: {\"usage\":{\"total_tokens\":3}}").is_empty());
        let items = tail.finish();
        assert_eq!(items.len(), 1);
        assert!(matches!(&items[0], SseItem::Data(_)));
    }

    #[test]
    fn malformed_stream_chunks_are_ignored_without_panicking() {
        let mut round = StreamRound::default();
        match consume_payload("not json", &mut round) {
            PayloadOutcome::Continue(None) => {}
            _ => panic!("malformed payload should be skipped"),
        }
        assert_eq!(round.malformed, 1);
        assert!(round.last_problem.is_some());

        match consume_payload("{\"error\":\"engine exploded\"}", &mut round) {
            PayloadOutcome::EngineError(message) => assert_eq!(message, "engine exploded"),
            _ => panic!("engine errors should surface"),
        }
    }

    #[test]
    fn reads_content_arrays_and_reasoning_aliases() {
        let mut round = StreamRound::default();
        let payload = r#"{"choices":[{"delta":{"content":[{"type":"text","text":"Hello"}],"reasoning_content":"thinking"},"finish_reason":"stop"}]}"#;
        match consume_payload(payload, &mut round) {
            PayloadOutcome::Continue(Some((content, reasoning))) => {
                assert_eq!(content, "Hello");
                assert_eq!(reasoning, "thinking");
            }
            _ => panic!("content parts should stream"),
        }
        assert_eq!(round.content, "Hello");
        assert_eq!(round.finish_reason, "stop");
    }

    #[test]
    fn assembles_tool_calls_from_fragments() {
        let mut round = StreamRound::default();
        let first = r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"save_to_memory_bank","arguments":"{\"fact\":\"The user"}}]},"finish_reason":null}]}"#;
        let second = r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":" likes Rust.\"}"}}]},"finish_reason":"tool_calls"}]}"#;
        let _ = consume_payload(first, &mut round);
        let _ = consume_payload(second, &mut round);
        assert_eq!(round.tool_calls.len(), 1);
        assert_eq!(round.tool_calls[0].id, "call_1");
        assert_eq!(round.tool_calls[0].name, "save_to_memory_bank");
        assert_eq!(round.tool_calls[0].arguments, "{\"fact\":\"The user likes Rust.\"}");
        assert_eq!(round.finish_reason, "tool_calls");
        assert_eq!(
            tools_schema(&[])[0]["function"]["name"],
            "save_to_memory_bank"
        );
    }

    #[test]
    fn preserves_gemini_thought_signature_on_tool_calls() {
        let mut round = StreamRound::default();
        let payload = r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"write_file","arguments":"{}"},"extra_content":{"google":{"thought_signature":"sig-abc"}}}]},"finish_reason":"tool_calls"}]}"#;
        let _ = consume_payload(payload, &mut round);
        assert_eq!(round.tool_calls.len(), 1);
        assert_eq!(
            round.tool_calls[0]
                .extra_content
                .as_ref()
                .and_then(|value| value.pointer("/google/thought_signature"))
                .and_then(serde_json::Value::as_str),
            Some("sig-abc")
        );
        let entry = round.tool_calls[0].assistant_entry("call_1", "{}");
        assert_eq!(entry["function"]["name"], "write_file");
        assert_eq!(
            entry["extra_content"]["google"]["thought_signature"],
            "sig-abc"
        );

        let plain = ToolCallDraft {
            id: "call_2".into(),
            name: "read_file".into(),
            arguments: "{}".into(),
            extra_content: None,
        };
        assert!(plain.assistant_entry("call_2", "{}").get("extra_content").is_none());
    }

    #[test]
    fn gemini_tool_calls_without_index_keep_separate_slots() {
        let mut round = StreamRound::default();
        let first = r#"{"choices":[{"delta":{"tool_calls":[{"id":"call_1","type":"function","function":{"name":"write_file","arguments":"{\"path\":\"a\"}"},"extra_content":{"google":{"thought_signature":"sig-1"}}}]}}]}"#;
        let second = r#"{"choices":[{"delta":{"tool_calls":[{"id":"call_2","type":"function","function":{"name":"write_file","arguments":"{\"path\":\"b\"}"}}]}}]}"#;
        let _ = consume_payload(first, &mut round);
        let _ = consume_payload(second, &mut round);
        assert_eq!(round.tool_calls.len(), 2);
        assert_eq!(round.tool_calls[0].id, "call_1");
        assert_eq!(round.tool_calls[0].arguments, "{\"path\":\"a\"}");
        assert_eq!(round.tool_calls[1].id, "call_2");
        assert_eq!(round.tool_calls[1].arguments, "{\"path\":\"b\"}");
    }

    #[test]
    fn discards_tool_calls_beyond_the_per_turn_limit() {
        let mut round = StreamRound::default();
        let calls: Vec<serde_json::Value> = (0..10)
            .map(|index| {
                serde_json::json!({
                    "index": index,
                    "id": format!("call_{index}"),
                    "function": { "name": format!("tool_{index}"), "arguments": "{}" }
                })
            })
            .collect();
        let payload = serde_json::json!({
            "choices": [{ "delta": { "tool_calls": calls } }]
        })
        .to_string();
        let _ = consume_payload(&payload, &mut round);
        assert_eq!(round.tool_calls.len(), MAX_TOOL_CALLS);
        assert_eq!(round.discarded_tool_calls, 2);
        assert_eq!(round.tool_calls[7].name, "tool_7");

        let mut overflow = StreamRound::default();
        let late = r#"{"choices":[{"delta":{"tool_calls":[{"index":9,"id":"call_9","function":{"name":"late","arguments":"{}"}}]}}]}"#;
        let _ = consume_payload(late, &mut overflow);
        assert!(overflow.tool_calls.is_empty());
        assert_eq!(overflow.discarded_tool_calls, 2);
        assert!(overflow.last_problem.is_some());
    }

    #[test]
    fn reads_the_state_lines_janas_prints() {
        assert_eq!(
            janas_state_line("janas-server: state: opening"),
            Some(JanasState::Opening)
        );
        assert_eq!(
            janas_state_line("  janas-server: state: ready  "),
            Some(JanasState::Ready)
        );
        assert_eq!(
            janas_state_line("janas-server: state: failed"),
            Some(JanasState::Failed)
        );
        assert_eq!(
            janas_state_line("janas-server: state: stopping"),
            Some(JanasState::Stopping)
        );
        assert_eq!(janas_state_line("janas-server: state: unknown"), None);
        assert_eq!(janas_state_line("loading model weights"), None);
    }

    #[test]
    fn reads_the_health_state_and_preload_progress() {
        let health = parse_janas_health(
            r#"{"status":"ok","state":"warming","preload":{"done":900,"total":1000}}"#,
        )
        .expect("health document");
        assert_eq!(health.state, "warming");
        assert_eq!(health.preload_done, 900);
        assert_eq!(health.preload_total, 1_000);

        let old = parse_janas_health(r#"{"status":"ok"}"#).expect("old health document");
        assert_eq!(old.state, "ready");

        assert!(parse_janas_health("not json").is_none());
        let detail = janas_health_detail(&health, "127.0.0.1", 8080);
        assert!(detail.contains("900 of 1000"));
        assert!(detail.contains("127.0.0.1:8080"));
    }

    #[test]
    fn classifies_engine_stages() {
        assert_eq!(
            classify_log_line("loading model weights"),
            Some(EngineStatus::LoadingModel)
        );
        assert_eq!(
            classify_log_line("expert cache: 8 GiB"),
            Some(EngineStatus::LoadingModel)
        );
        assert_eq!(classify_log_line("listening on 127.0.0.1"), None);
    }

    #[test]
    fn cancellation_flag_is_shared_with_the_stream() {
        let engine = EngineManager::new(8080);
        let flag = engine.streams.register("req-test", "chat-a");
        assert!(!flag.load(Ordering::Relaxed));
        engine.cancel_chat("req-test");
        assert!(flag.load(Ordering::Relaxed));
        engine.streams.unregister("req-test");
        assert!(!engine.streams.active_count() > 0);
        assert!(engine.streams.is_empty());
    }

    #[test]
    fn cancelling_one_chat_leaves_other_chats_running() {
        let engine = EngineManager::new(8080);
        let a = engine.streams.register("req-a", "chat-a");
        let b = engine.streams.register("req-b", "chat-b");
        engine.cancel_chat_by_chat("chat-a");
        assert!(a.load(Ordering::Relaxed));
        assert!(!b.load(Ordering::Relaxed));
        assert_eq!(engine.active_stream_count(), 2);
        let cancelled = engine.cancel_all_streams();
        assert_eq!(cancelled, 2);
        assert!(b.load(Ordering::Relaxed));
    }

    #[test]
    fn cancelling_one_request_leaves_sibling_streams_running() {
        let engine = EngineManager::new(8080);
        let a = engine.streams.register("req-a", "chat-a");
        let b = engine.streams.register("req-b", "chat-b");
        let c = engine.streams.register("req-c", "chat-a");
        engine.cancel_chat("req-a");
        assert!(a.load(Ordering::Relaxed));
        assert!(!b.load(Ordering::Relaxed));
        assert!(!c.load(Ordering::Relaxed));
        assert_eq!(engine.active_stream_count(), 3);
        assert_eq!(engine.cancel_all_streams(), 3);
        assert!(b.load(Ordering::Relaxed));
        assert!(c.load(Ordering::Relaxed));
    }

    #[test]
    fn calibration_requires_an_empty_stream_registry() {
        let engine = EngineManager::new(8080);
        let _flag = engine.streams.register("req-a", "chat-a");
        assert!(!engine.try_begin_calibration());
        engine.streams.unregister("req-a");
        assert!(engine.try_begin_calibration());
        assert!(engine.calibration_active());
        assert!(!engine.try_begin_calibration());
        engine.set_calibration_active(false);
    }

    #[test]
    fn status_order_only_moves_forward() {
        assert!(rank(EngineStatus::LoadingModel) > rank(EngineStatus::Indexing));
        assert!(rank(EngineStatus::Ready) > rank(EngineStatus::LoadingModel));
    }

    /// A server that accepts the connection but never sends response headers
    /// used to park the chat turn on the socket. Stop set a flag that only the
    /// stream loop checked, so the composer stayed busy until the app was
    /// restarted. The header wait now races the cancel flag and ends promptly.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancelled_header_wait_ends_the_turn_promptly() {
        use std::io::Read as _;
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind the fake engine");
        let port = listener.local_addr().expect("fake engine address").port();
        std::thread::spawn(move || {
            if let Ok((mut socket, _)) = listener.accept() {
                let mut sink = [0u8; 4096];
                let _ = socket.read(&mut sink);
                std::thread::sleep(Duration::from_secs(5));
            }
        });

        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .build()
            .expect("test client");
        let builder = client
            .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
            .json(&serde_json::json!({ "model": "test", "stream": true }));
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_for_task = cancel.clone();
        let task = tokio::spawn(async move {
            send_chat_request(
                builder,
                &cancel_for_task,
                Duration::from_secs(CHAT_RESPONSE_TIMEOUT_SECS),
            )
            .await
        });

        // Let the request reach the server and block on its headers.
        tokio::time::sleep(Duration::from_millis(400)).await;
        cancel.store(true, Ordering::Relaxed);
        let outcome = tokio::time::timeout(Duration::from_secs(2), task)
            .await
            .expect("a cancelled header wait must return instead of parking on the socket")
            .expect("the send task must not panic");
        assert!(
            matches!(outcome, Err(ChatSendError::Cancelled)),
            "Stop must abort the response-header wait"
        );
    }

    /// A wedged engine must end the turn on its own as well: the header wait
    /// expires and the error path releases the composer.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn header_wait_times_out_without_a_response() {
        use std::io::Read as _;
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind the fake engine");
        let port = listener.local_addr().expect("fake engine address").port();
        std::thread::spawn(move || {
            if let Ok((mut socket, _)) = listener.accept() {
                let mut sink = [0u8; 4096];
                let _ = socket.read(&mut sink);
                std::thread::sleep(Duration::from_secs(5));
            }
        });

        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .build()
            .expect("test client");
        let builder = client
            .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
            .json(&serde_json::json!({ "model": "test", "stream": true }));
        let cancel = Arc::new(AtomicBool::new(false));
        // The production timeout is three minutes; the mechanism is the same at
        // any duration, so the test uses a short one.
        let task = tokio::spawn(async move {
            send_chat_request(builder, &cancel, Duration::from_millis(250)).await
        });
        let outcome = tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .expect("the header timeout must finish the request")
            .expect("the send task must not panic");
        assert!(
            matches!(outcome, Err(ChatSendError::TimedOut)),
            "a silent engine must time out instead of parking the composer"
        );
    }
}
