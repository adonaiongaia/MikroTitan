#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod agent;
mod artifact_frame;
mod benchmark_runner;
mod capabilities;
mod chat_store;
mod companions;
mod conversion_plan;
mod converter;
mod desktop_launcher;
#[cfg(test)]
mod dual_engine_harness;
#[cfg(test)]
mod remote_link_smoke;
mod engine;
mod engines;
mod error;
mod fit;
mod gateway;
mod gguf;
mod git;
mod gpu_doctor;
mod huggingface;
mod janas_catalog;
mod jns;
mod linux_media;
mod logging;
mod mcp;
mod memory;
mod model_import;
mod mtp_head;
mod native_audio;
mod pdf_vision;
mod provision;
mod rag;
mod sandbox;
mod schedules;
mod settings;
mod symbols;
mod system;
mod tray;
mod updater;
mod util;
mod whisper;

use std::sync::Arc;

use tauri::{AppHandle, Emitter, Manager, State};

use benchmark_runner::BenchmarkRunner;
use chat_store::{ChatBackupInfo, ChatImportSummary, ChatStore, ChatStoreStats, StoredSession};
use converter::{ConversionStarted, ConvertRequest, ConverterManager};
use engine::{ChatRequest, EngineManager, EngineSnapshot, EngineStatus};
use engines::binary::BinaryManager;
use engines::janas::{JanasCalibrationAction, JanasCalibrationState};
use engines::{ActiveEngineInfo, EngineKind, EngineSupervisor};
use error::{AppError, AppResult};
use huggingface::{
    DownloadManager, DownloadRequest, DownloadStarted, HfModel, HfQuant, SearchRequest,
};
use memory::{MemoryFact, MemoryStore};
use provision::Provisioner;
use rag::{
    KnowledgeCollection, KnowledgeCollectionDetail, KnowledgeStore, RagIndexSummary, RagQueryResult,
};
use settings::{AppSettings, BinaryProbe, LocalModel, SettingsStore};

#[tauri::command]
fn get_settings(store: State<'_, Arc<SettingsStore>>) -> AppSettings {
    store.get()
}

#[tauri::command]
fn save_settings(
    store: State<'_, Arc<SettingsStore>>,
    mut next: AppSettings,
) -> AppResult<AppSettings> {
    // Model profiles have their own commands and their own writer. A webview
    // snapshot taken before a profile write must never delete it.
    let current = store.get();
    next.model_profiles = current.model_profiles;
    next.default_profile = current.default_profile;
    next.model_presets = current.model_presets;
    next.active_presets = current.active_presets;
    // Remote Link profiles have their own commands and writer.
    next.remote_profiles = current.remote_profiles;
    store.save(next)
}

#[tauri::command(rename_all = "snake_case")]
fn probe_binary(path: String) -> BinaryProbe {
    settings::probe_binary(&path)
}

/// Walking the models folder touches disk, so it runs on the blocking pool.
#[tauri::command]
async fn scan_local_models(app: AppHandle) -> Vec<LocalModel> {
    let store = app.state::<Arc<SettingsStore>>().inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let current = store.get();
        settings::scan_models(&current.models_dir, Some(&current.model_path), 4)
    })
    .await
    .unwrap_or_default()
}

#[tauri::command]
fn inspect_gguf_model(path: String) -> AppResult<gguf::GgufModelInfo> {
    gguf::inspect(&path)
}

#[tauri::command]
async fn get_engine_status(
    supervisor: State<'_, Arc<EngineSupervisor>>,
) -> AppResult<EngineSnapshot> {
    Ok(supervisor.inner().clone().snapshot().await)
}

/// Start the engine the user last selected. The supervisor owns the choice, so
/// the sidebar's single Start/Stop button works for both engines.
#[tauri::command]
async fn start_engine(
    app: AppHandle,
    supervisor: State<'_, Arc<EngineSupervisor>>,
    store: State<'_, Arc<SettingsStore>>,
) -> AppResult<EngineSnapshot> {
    let supervisor = supervisor.inner().clone();
    let settings = store.get();
    let target = supervisor.preferred_kind();
    supervisor.switch(&app, &settings, Some(target)).await
}

#[tauri::command]
async fn stop_engine(
    app: AppHandle,
    supervisor: State<'_, Arc<EngineSupervisor>>,
    store: State<'_, Arc<SettingsStore>>,
) -> AppResult<()> {
    let supervisor = supervisor.inner().clone();
    let settings = store.get();
    supervisor.switch(&app, &settings, None).await.map(|_| ())
}

#[tauri::command]
async fn switch_engine(
    app: AppHandle,
    supervisor: State<'_, Arc<EngineSupervisor>>,
    store: State<'_, Arc<SettingsStore>>,
    engine: String,
) -> AppResult<EngineSnapshot> {
    let target = match engine.trim().to_ascii_lowercase().as_str() {
        "janas" | "janas-server" => Some(EngineKind::Janas),
        "llama" | "llama.cpp" | "llamacpp" => Some(EngineKind::Llama),
        "remote" | "remote-link" | "link" => Some(EngineKind::Remote),
        "none" | "stop" => None,
        other => {
            return Err(AppError::message(format!(
                "Unknown engine \"{other}\". Use \"janas\", \"llama\", \"remote\", or \"none\"."
            )))
        }
    };
    let supervisor = supervisor.inner().clone();
    let settings = store.get();
    supervisor.switch(&app, &settings, target).await
}

#[tauri::command]
async fn get_active_engine(
    supervisor: State<'_, Arc<EngineSupervisor>>,
) -> AppResult<Option<ActiveEngineInfo>> {
    Ok(supervisor.inner().clone().active_info().await)
}

/// Read the active Janas model's calibration state. This only polls the
/// server's status; it never starts a calibration run.
#[tauri::command]
async fn get_janas_calibration(
    supervisor: State<'_, Arc<EngineSupervisor>>,
) -> AppResult<JanasCalibrationState> {
    supervisor
        .inner()
        .janas_calibration(JanasCalibrationAction::Status)
        .await
}

/// Start an explicit calibration run. `retune` forgets the saved choices
/// first (`/retune`); false continues or starts from what was measured.
#[tauri::command]
async fn start_janas_calibration(
    supervisor: State<'_, Arc<EngineSupervisor>>,
    retune: bool,
) -> AppResult<JanasCalibrationState> {
    let action = if retune {
        JanasCalibrationAction::Retune
    } else {
        JanasCalibrationAction::Start
    };
    supervisor.inner().janas_calibration(action).await
}

/// Stop the running calibration; janas-server keeps the passes it measured.
#[tauri::command]
async fn stop_janas_calibration(
    supervisor: State<'_, Arc<EngineSupervisor>>,
) -> AppResult<JanasCalibrationState> {
    supervisor
        .inner()
        .janas_calibration(JanasCalibrationAction::Stop)
        .await
}

/// Keep the current tuning choices after the server reports changed hardware.
#[tauri::command]
async fn accept_janas_calibration_hardware(
    supervisor: State<'_, Arc<EngineSupervisor>>,
) -> AppResult<JanasCalibrationState> {
    supervisor
        .inner()
        .janas_calibration(JanasCalibrationAction::Keep)
        .await
}

#[tauri::command(rename_all = "snake_case")]
async fn stream_chat(
    app: AppHandle,
    engine: State<'_, Arc<EngineManager>>,
    supervisor: State<'_, Arc<EngineSupervisor>>,
    store: State<'_, Arc<SettingsStore>>,
    memory: State<'_, Arc<MemoryStore>>,
    knowledge: State<'_, Arc<KnowledgeStore>>,
    schedules: State<'_, Arc<schedules::ScheduleManager>>,
    chat_id: Option<String>,
    request_id: Option<String>,
    mut request: ChatRequest,
) -> AppResult<()> {
    // Accept the identifiers either as top-level command arguments or inside
    // the ChatRequest payload. Both are normalized before registering a
    // stream so every event carries a chat_id and request_id.
    if request.chat_id.trim().is_empty() {
        if let Some(chat_id) = chat_id.filter(|id| !id.trim().is_empty()) {
            request.chat_id = chat_id;
        }
    }
    if let Some(request_id) = request_id.filter(|id| !id.trim().is_empty()) {
        request.request_id = request_id;
    }
    if request.request_id.trim().is_empty() {
        request.request_id = uuid::Uuid::new_v4().to_string();
    }
    if request.chat_id.trim().is_empty() {
        request.chat_id = request.request_id.clone();
    }
    schedules.note_user_activity();
    let result = run_stream_chat(
        &app,
        engine.inner(),
        supervisor.inner(),
        store.inner(),
        memory.inner(),
        knowledge.inner(),
        request,
    )
    .await;
    // A finished turn is recent user activity too, so the scheduled-task
    // unload rule does not stop an engine the user just finished using.
    schedules.note_user_activity();
    result
}

/// Shared chat entry used by the command and the live smoke harness. The SSE
/// proxy is provider-neutral; point it at whichever engine the supervisor has
/// active, and authenticate with that child's launch key so editing the saved
/// Local API key does not break a running engine.
pub(crate) async fn run_stream_chat<R: tauri::Runtime>(
    app: &AppHandle<R>,
    engine: &EngineManager,
    supervisor: &EngineSupervisor<R>,
    store: &SettingsStore,
    memory: &MemoryStore,
    knowledge: &Arc<KnowledgeStore>,
    mut request: ChatRequest,
) -> AppResult<()> {
    // Callers outside the Tauri command (smoke harness, tests, agent code)
    // may omit one or both ids; normalize here too before the registry sees it.
    if request.request_id.trim().is_empty() {
        request.request_id = uuid::Uuid::new_v4().to_string();
    }
    if request.chat_id.trim().is_empty() {
        request.chat_id = request.request_id.clone();
    }
    let (active, launch_key) = supervisor
        .active_connection()
        .await
        .ok_or(AppError::EngineNotReady)?;
    let status = supervisor.snapshot().await;
    if status.status != EngineStatus::Ready {
        return Err(AppError::EngineNotReady);
    }

    let mut config = engines::active_chat_config(&store.get(), &active, &launch_key);
    if active.kind == EngineKind::Remote {
        if let Some(runtime) = supervisor.active_remote() {
            config.remote_endpoint = Some(runtime);
        }
    }
    engine
        .stream_chat(app, &config, memory, knowledge.clone(), request)
        .await
}

// ---------------------------------------------------------------------------
// Local codebase symbol index
// ---------------------------------------------------------------------------

/// Index (or incrementally refresh) a workspace's symbols on the blocking
/// pool and stream `symbols://index-progress` to the composer pill and drawer.
#[tauri::command(rename_all = "snake_case")]
async fn symbols_index_workspace(
    app: AppHandle,
    store: State<'_, Arc<symbols::SymbolIndexStore>>,
    workspace_path: String,
    force: bool,
) -> AppResult<symbols::SymbolIndexStats> {
    let store = store.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let progress = |event: symbols::SymbolIndexProgress| {
            let _ = app.emit(symbols::PROGRESS_EVENT, event);
        };
        let stats = store.index_workspace(&workspace_path, force, Some(&progress))?;
        if let Err(error) = store.watch_workspace(&workspace_path) {
            eprintln!("Could not watch the workspace for symbol changes: {error}");
        }
        Ok::<_, AppError>(stats)
    })
    .await
    .map_err(|err| AppError::message(format!("Symbol indexing stopped: {err}")))?
}

#[tauri::command(rename_all = "snake_case")]
async fn symbols_search(
    store: State<'_, Arc<symbols::SymbolIndexStore>>,
    workspace_path: String,
    query: String,
    kind: Option<String>,
    limit: Option<usize>,
) -> AppResult<Vec<symbols::SymbolEntry>> {
    let store = store.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        store.search_symbols(&workspace_path, &query, kind.as_deref(), limit)
    })
    .await
    .map_err(|err| AppError::message(format!("The symbol search stopped: {err}")))?
}

#[tauri::command(rename_all = "snake_case")]
async fn symbols_file_outline(
    store: State<'_, Arc<symbols::SymbolIndexStore>>,
    workspace_path: String,
    file_path: String,
) -> AppResult<Vec<symbols::SymbolEntry>> {
    let store = store.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        store.get_file_outline(&workspace_path, &file_path)
    })
    .await
    .map_err(|err| AppError::message(format!("The outline task stopped: {err}")))?
}

#[tauri::command(rename_all = "snake_case")]
async fn symbols_repo_map(
    store: State<'_, Arc<symbols::SymbolIndexStore>>,
    workspace_path: String,
    max_tokens: Option<usize>,
) -> AppResult<String> {
    let store = store.inner().clone();
    tauri::async_runtime::spawn_blocking(move || store.get_repo_map(&workspace_path, max_tokens))
        .await
        .map_err(|err| AppError::message(format!("The repo map task stopped: {err}")))?
}

#[tauri::command(rename_all = "snake_case")]
async fn symbols_clear_cache(
    store: State<'_, Arc<symbols::SymbolIndexStore>>,
    workspace_path: String,
) -> AppResult<()> {
    let store = store.inner().clone();
    tauri::async_runtime::spawn_blocking(move || store.clear_cache(&workspace_path))
        .await
        .map_err(|err| AppError::message(format!("The symbol cache clear stopped: {err}")))?
}

#[tauri::command(rename_all = "snake_case")]
async fn symbols_unwatch_workspace(
    store: State<'_, Arc<symbols::SymbolIndexStore>>,
    workspace_path: String,
) -> AppResult<()> {
    let store = store.inner().clone();
    tauri::async_runtime::spawn_blocking(move || store.unwatch_workspace(&workspace_path))
        .await
        .map_err(|err| AppError::message(format!("The symbol watcher stop failed: {err}")))?
}

// ---------------------------------------------------------------------------
// Local document vault
// ---------------------------------------------------------------------------

#[tauri::command]
fn rag_list_collections(store: State<'_, Arc<KnowledgeStore>>) -> Vec<KnowledgeCollection> {
    store.list()
}

#[tauri::command]
fn rag_collection_detail(
    store: State<'_, Arc<KnowledgeStore>>,
    id: String,
) -> AppResult<KnowledgeCollectionDetail> {
    store.detail(&id)
}

#[tauri::command(rename_all = "snake_case")]
fn rag_create_collection(
    store: State<'_, Arc<KnowledgeStore>>,
    name: String,
    description: String,
    source_paths: Vec<String>,
) -> AppResult<KnowledgeCollection> {
    store.create(&name, &description, &source_paths)
}

#[tauri::command(rename_all = "snake_case")]
fn rag_delete_collection(store: State<'_, Arc<KnowledgeStore>>, id: String) -> AppResult<bool> {
    store.delete(&id)
}

/// Indexing reads and chunks files, so it runs on the blocking pool and streams
/// `rag://index-progress` back to the vault view. Cancelling sets a flag the
/// worker checks between files; the index keeps every file it finished.
#[tauri::command(rename_all = "snake_case")]
async fn rag_index_paths(
    app: AppHandle,
    store: State<'_, Arc<KnowledgeStore>>,
    collection_id: String,
    paths: Vec<String>,
) -> AppResult<RagIndexSummary> {
    let store = store.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        store.index_paths(Some(&app), &collection_id, &paths)
    })
    .await
    .map_err(|err| AppError::message(format!("Indexing stopped: {err}")))?
}

#[tauri::command(rename_all = "snake_case")]
async fn rag_reindex_collection(
    app: AppHandle,
    store: State<'_, Arc<KnowledgeStore>>,
    collection_id: String,
) -> AppResult<RagIndexSummary> {
    let store = store.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        // An empty path list re-walks the collection's source paths; unchanged
        // files are skipped by mtime and SHA-256.
        store.index_paths(Some(&app), &collection_id, &[])
    })
    .await
    .map_err(|err| AppError::message(format!("Re-indexing stopped: {err}")))?
}

#[tauri::command(rename_all = "snake_case")]
fn rag_cancel_index(store: State<'_, Arc<KnowledgeStore>>, collection_id: String) -> bool {
    store.cancel(&collection_id)
}

#[tauri::command(rename_all = "snake_case")]
async fn rag_query(
    store: State<'_, Arc<KnowledgeStore>>,
    collection_ids: Vec<String>,
    query: String,
    top_k: Option<usize>,
    max_tokens: Option<usize>,
) -> AppResult<RagQueryResult> {
    let store = store.inner().clone();
    let top_k = top_k.unwrap_or(rag::DEFAULT_TOP_K);
    let max_tokens = max_tokens.unwrap_or(rag::DEFAULT_MAX_TOKENS);
    tauri::async_runtime::spawn_blocking(move || {
        store.query(&collection_ids, &query, top_k, max_tokens)
    })
    .await
    .map_err(|err| AppError::message(format!("The knowledge search stopped: {err}")))?
}

#[tauri::command(rename_all = "snake_case")]
fn rag_remove_path(
    store: State<'_, Arc<KnowledgeStore>>,
    collection_id: String,
    path: String,
) -> AppResult<KnowledgeCollection> {
    store.remove_path(&collection_id, &path)
}

fn publish_memory(app: &AppHandle, memory: &MemoryStore) {
    let _ = app.emit("memory://changed", memory.list());
}

#[tauri::command]
fn memory_list(memory: State<'_, Arc<MemoryStore>>) -> Vec<MemoryFact> {
    memory.list()
}

/// The backend handler for the `save_to_memory_bank` chat tool. The streaming
/// loop calls the same `MemoryStore::save` method directly for model-initiated
/// saves; this command covers the UI and future callers.
#[tauri::command]
fn save_to_memory_bank(
    app: AppHandle,
    memory: State<'_, Arc<MemoryStore>>,
    fact: String,
) -> AppResult<MemoryFact> {
    let outcome = memory.save(&fact, "user")?;
    if outcome.created {
        publish_memory(&app, &memory);
    }
    Ok(outcome.fact)
}

#[tauri::command]
fn memory_update(
    app: AppHandle,
    memory: State<'_, Arc<MemoryStore>>,
    id: String,
    text: String,
) -> AppResult<MemoryFact> {
    let fact = memory.update(&id, &text)?;
    publish_memory(&app, &memory);
    Ok(fact)
}

#[tauri::command]
fn memory_delete(
    app: AppHandle,
    memory: State<'_, Arc<MemoryStore>>,
    id: String,
) -> AppResult<bool> {
    let removed = memory.delete(&id)?;
    if removed {
        publish_memory(&app, &memory);
    }
    Ok(removed)
}

#[tauri::command]
fn memory_clear(app: AppHandle, memory: State<'_, Arc<MemoryStore>>) -> AppResult<()> {
    memory.clear()?;
    publish_memory(&app, &memory);
    Ok(())
}

#[tauri::command(rename_all = "snake_case")]
fn cancel_chat(
    engine: State<'_, Arc<EngineManager>>,
    request_id: Option<String>,
    chat_id: Option<String>,
) {
    // Cancel by request id, chat id, or both. Only streams that belong to the
    // requested chat are aborted; other chats keep streaming.
    let request_id = request_id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty());
    let chat_id = chat_id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty());
    match (request_id, chat_id) {
        (Some(request_id), None) => engine.cancel_chat(request_id),
        (None, Some(chat_id)) => engine.cancel_chat_by_chat(chat_id),
        (request_id, chat_id) => {
            engine.cancel_streams(request_id, chat_id);
        }
    }
}

#[tauri::command(rename_all = "snake_case")]
fn chat_tool_approval(
    engine: State<'_, Arc<EngineManager>>,
    request_id: String,
    call_id: String,
    decision: String,
) -> bool {
    engine.resolve_chat_approval(&request_id, &call_id, decision == "approve")
}

/// Chat files can be large, and the store is read on startup and written after
/// every streamed turn. Both run on the blocking pool so serializing a big
/// session never stalls the webview.
#[tauri::command]
async fn chat_sessions_list(app: AppHandle) -> Vec<StoredSession> {
    let store = app.state::<Arc<ChatStore>>().inner().clone();
    tauri::async_runtime::spawn_blocking(move || store.list())
        .await
        .unwrap_or_default()
}

#[tauri::command]
async fn chat_session_save(
    store: State<'_, Arc<ChatStore>>,
    session: StoredSession,
) -> AppResult<StoredSession> {
    let store = store.inner().clone();
    tauri::async_runtime::spawn_blocking(move || store.save(session))
        .await
        .map_err(|err| AppError::message(format!("The chat could not be saved: {err}")))?
}

#[tauri::command(rename_all = "snake_case")]
fn chat_session_delete(store: State<'_, Arc<ChatStore>>, id: String) -> AppResult<bool> {
    store.delete(&id)
}

#[tauri::command]
async fn chat_asset_data_url(store: State<'_, Arc<ChatStore>>, asset: String) -> AppResult<String> {
    let store = store.inner().clone();
    tauri::async_runtime::spawn_blocking(move || store.asset_data_url(&asset))
        .await
        .map_err(|err| AppError::message(format!("That image could not be opened: {err}")))?
}

#[tauri::command(rename_all = "snake_case")]
fn artifact_save_file(path: String, contents: String, base64: bool) -> AppResult<String> {
    system::save_artifact_file(&path, &contents, base64)
}

#[tauri::command(rename_all = "snake_case")]
fn artifact_register_frame(
    frames: State<'_, artifact_frame::ArtifactFrames>,
    html: String,
    allow_network: bool,
) -> AppResult<String> {
    frames.register(html, allow_network)
}

#[tauri::command]
fn chat_export_session(
    store: State<'_, Arc<ChatStore>>,
    id: String,
    path: String,
) -> AppResult<()> {
    store.export(&id, &path)
}

#[tauri::command]
fn chat_import_session(store: State<'_, Arc<ChatStore>>, path: String) -> AppResult<StoredSession> {
    store.import(&path)
}

#[tauri::command(rename_all = "snake_case")]
fn chat_branch_session(
    store: State<'_, Arc<ChatStore>>,
    id: String,
    message_id: String,
) -> AppResult<StoredSession> {
    store.branch_session(&id, &message_id)
}

#[tauri::command(rename_all = "snake_case")]
fn chat_handoff_session(
    store: State<'_, Arc<ChatStore>>,
    id: String,
    draft: String,
) -> AppResult<StoredSession> {
    store.handoff_session(&id, &draft)
}

#[tauri::command]
fn chat_export_all(store: State<'_, Arc<ChatStore>>, path: String) -> AppResult<usize> {
    store.export_all(&path)
}

#[tauri::command]
fn chat_import_all(store: State<'_, Arc<ChatStore>>, path: String) -> AppResult<ChatImportSummary> {
    store.import_all(&path)
}

#[tauri::command]
fn chat_backup_list(store: State<'_, Arc<ChatStore>>) -> Vec<ChatBackupInfo> {
    store.backup_list()
}

#[tauri::command]
fn chat_restore_backup(store: State<'_, Arc<ChatStore>>, id: String) -> AppResult<StoredSession> {
    store.restore_backup(&id)
}

#[tauri::command]
fn chat_store_gc(store: State<'_, Arc<ChatStore>>) -> AppResult<u64> {
    store.gc_assets()
}

#[tauri::command]
fn chat_store_stats(store: State<'_, Arc<ChatStore>>) -> ChatStoreStats {
    store.stats()
}

#[tauri::command]
fn start_conversion(
    app: AppHandle,
    manager: State<'_, Arc<ConverterManager>>,
    store: State<'_, Arc<SettingsStore>>,
    request: ConvertRequest,
) -> AppResult<ConversionStarted> {
    manager.start(&app, &store.get(), request)
}

/// Convert a detached `mtp-*.gguf` head into `<model>-mtp.jns` beside the
/// main model. Gemma 4's assistant uses `gguf2jns`; a block head uses
/// `hf2jns_mtp`.
#[tauri::command]
fn start_head_conversion(
    app: AppHandle,
    manager: State<'_, Arc<ConverterManager>>,
    store: State<'_, Arc<SettingsStore>>,
    request: mtp_head::HeadConvertRequest,
) -> AppResult<ConversionStarted> {
    manager.start_head(&app, &store.get(), request)
}

/// Convert a downloaded main GGUF and its detached MTP head in one action.
/// The header decides what a head is; a renamed file still works.
#[tauri::command]
fn start_download_head_conversion(
    app: AppHandle,
    manager: State<'_, Arc<ConverterManager>>,
    store: State<'_, Arc<SettingsStore>>,
    request: mtp_head::HeadAfterDownloadRequest,
) -> AppResult<ConversionStarted> {
    manager.start_head_after_download(&app, &store.get(), request)
}

#[tauri::command]
fn cancel_conversion(app: AppHandle, manager: State<'_, Arc<ConverterManager>>) -> AppResult<()> {
    manager.cancel(&app)
}

/// Read-only check the Converter view runs before it starts a job: the
/// architecture, the weight types, the shards, the MTP block and the space the
/// job needs.
#[tauri::command]
fn conversion_preflight(request: ConvertRequest) -> AppResult<conversion_plan::PreflightReport> {
    converter::preflight(&request.input, &request.output)
}

/// The built-in `janas-get` catalog, with the CLI's own ids when it is
/// installed.
#[tauri::command]
async fn get_janas_catalog() -> janas_catalog::CatalogView {
    tauri::async_runtime::spawn_blocking(janas_catalog::view)
        .await
        .unwrap_or_else(|_| janas_catalog::CatalogView {
            entries: janas_catalog::CATALOG.to_vec(),
            cli_installed: false,
            cli_count: 0,
            cli_error: Some("The catalog task failed.".into()),
        })
}

#[tauri::command]
async fn catalog_quants(
    store: State<'_, Arc<SettingsStore>>,
    id: String,
) -> AppResult<huggingface::CatalogListing> {
    huggingface::catalog_quants(id, &store.get().hf_token).await
}

#[tauri::command]
async fn search_models(
    store: State<'_, Arc<SettingsStore>>,
    request: SearchRequest,
) -> AppResult<Vec<HfModel>> {
    huggingface::search(request, &store.get().hf_token).await
}

#[tauri::command]
async fn list_model_quants(
    store: State<'_, Arc<SettingsStore>>,
    repo: String,
) -> AppResult<Vec<HfQuant>> {
    huggingface::list_quants(repo, &store.get().hf_token).await
}

#[tauri::command]
async fn get_model_card(
    store: State<'_, Arc<SettingsStore>>,
    repo: String,
) -> AppResult<huggingface::HfModelCard> {
    huggingface::model_card(repo, &store.get().hf_token).await
}

/// Model-card images return as `data:` URLs, which the app's image policy
/// already allows. The webview never contacts the Hub itself.
#[tauri::command]
async fn get_model_card_image(
    store: State<'_, Arc<SettingsStore>>,
    repo: String,
    url: String,
) -> AppResult<String> {
    huggingface::model_card_image(repo, url, &store.get().hf_token).await
}

#[tauri::command]
async fn inspect_repo_bundles(
    store: State<'_, Arc<SettingsStore>>,
    repo: String,
) -> AppResult<huggingface::HfRepoBundles> {
    let store = store.inner().clone();
    let mut bundles = huggingface::inspect_repo_bundles(repo, &store.get().hf_token).await?;
    // A base-only repository has no adapter to pair, so it needs no Library
    // scan. The header reads are real disk work and run on the blocking pool.
    if !bundles.available_loras.is_empty() {
        let snapshot = {
            let store = store.clone();
            tauri::async_runtime::spawn_blocking(move || {
                crate::system::library_models_snapshot(&store)
            })
            .await
            .unwrap_or_default()
        };
        bundles.matching_local_bases = huggingface::matching_local_bases(
            bundles.base_model_hint.as_deref(),
            &bundles.repo,
            &snapshot,
        );
    }
    Ok(bundles)
}

#[tauri::command]
async fn update_live_lora_scales(
    supervisor: State<'_, Arc<EngineSupervisor>>,
    store: State<'_, Arc<SettingsStore>>,
    loras: Vec<companions::LoraAttachment>,
) -> AppResult<engines::llama::LoraApplyResult> {
    use engines::llama::LoraApplyResult;

    let Some((active, api_key)) = supervisor
        .active_connection()
        .await
        .filter(|(info, _)| info.kind == EngineKind::Llama)
    else {
        return Err(AppError::message(
            "Live LoRA scales are available only while llama.cpp is the active engine.",
        ));
    };
    if supervisor.snapshot().await.status != EngineStatus::Ready {
        return Ok(LoraApplyResult::RestartRequired);
    }

    let api_key = api_key.trim();
    let Some(loaded) =
        capabilities::fetch_live_lora_adapters(&active.host, active.port, api_key).await
    else {
        return Ok(LoraApplyResult::RestartRequired);
    };
    let requested = settings::normalize_llama_loras(&loras);
    let body = match engines::llama::plan_live_lora_update(&loaded, &requested) {
        Ok(body) => body,
        Err(result) => return Ok(result),
    };
    capabilities::post_live_lora_adapters(&active.host, active.port, api_key, &body)
        .await
        .map_err(AppError::message)?;
    companions::persist_live_lora_scales(store.inner(), &active.model, &requested)?;
    Ok(LoraApplyResult::AppliedLive)
}

#[tauri::command]
fn start_download(
    app: AppHandle,
    manager: State<'_, Arc<DownloadManager>>,
    store: State<'_, Arc<SettingsStore>>,
    request: DownloadRequest,
) -> AppResult<DownloadStarted> {
    let manager = manager.inner().clone();
    manager.start(app, &store.get(), request)
}

#[tauri::command(rename_all = "snake_case")]
fn cancel_download(manager: State<'_, Arc<DownloadManager>>, id: String) -> bool {
    manager.cancel(&id)
}

#[tauri::command(rename_all = "snake_case")]
fn pause_download(manager: State<'_, Arc<DownloadManager>>, id: String) -> bool {
    manager.pause(&id)
}

#[tauri::command(rename_all = "snake_case")]
fn resume_download(manager: State<'_, Arc<DownloadManager>>, id: String) -> bool {
    manager.resume(&id)
}

fn main() {
    // On Linux the GTK tray backend ignores TrayIcon::tooltip and tray hosts
    // (GNOME AppIndicator, waybar, …) fall back to g_get_prgname on hover. That
    // defaults to the Cargo binary name "mikrotitan", so pin it to the
    // product name (capitalized for the tray hover label) before GTK initializes.
    #[cfg(target_os = "linux")]
    webkit2gtk::glib::set_prgname(Some("MikroTitan"));
    if let Err(error) = logging::init() {
        eprintln!("{error}");
        std::process::exit(1);
    }
    let app = tauri::Builder::default()
        // Must be the first plugin: a second launch hands its arguments to the
        // running instance and exits, and the running instance restores its
        // window (also when it was hidden to the tray).
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            tray::show_main_window(app);
        }))
        .plugin(tauri_plugin_dialog::init())
        // A dedicated scheme is the only way to run generated inline scripts
        // under a strict app CSP: srcdoc inherits `script-src 'self'`.
        .register_uri_scheme_protocol(artifact_frame::SCHEME, |ctx, request| {
            use tauri::Manager;
            match ctx
                .app_handle()
                .try_state::<artifact_frame::ArtifactFrames>()
            {
                Some(frames) => artifact_frame::respond(frames.inner(), request),
                None => artifact_frame::unavailable(),
            }
        })
        .setup(|app| {
            let config_dir = app.path().app_config_dir()?;
            let data_dir = app.path().app_data_dir()?;
            let local_data_dir = app.path().app_local_data_dir()?;
            // The MikroTitan rename changed the bundle identifier, and Tauri
            // derives every default folder from it. Carry an existing profile
            // over before the stores open, and keep the absolute paths it
            // saved pointing at the moved files.
            let data_dir_migrated = settings::migrate_legacy_dir(&data_dir);
            settings::migrate_legacy_dir(&config_dir);
            settings::migrate_legacy_dir(&local_data_dir);
            let legacy_data_dir = data_dir_migrated
                .then(|| settings::legacy_sibling(&data_dir))
                .flatten();
            if let Ok(bin) = engines::managed_bin_dir(app.handle()) {
                settings::set_managed_dir(bin);
            }

            let store = Arc::new(SettingsStore::load(
                config_dir,
                data_dir.clone(),
                legacy_data_dir,
            )?);
            // WebKitGTK disables getUserMedia and denies permission requests by
            // default. Enable audio-only capture for this trusted app origin so
            // the Composer's microphone works on Linux without a sidecar.
            if let Some(window) = app.get_webview_window("main") {
                linux_media::enable_media_capture(window.as_ref());
            }
            // Build the tray before any close-to-tray path can hide the window.
            // A failed tray build aborts startup instead of leaving a hidden
            // window with no icon to restore it.
            tray::setup(app)?;
            app.manage(artifact_frame::ArtifactFrames::default());
            let port = store.get().port;
            let memory = Arc::new(MemoryStore::load(data_dir.join("memory.json")));
            let chat_store = Arc::new(ChatStore::load(data_dir.join("chat-sessions")));
            // The vault lives beside the chats in the *local* data directory, so
            // a roaming profile or a synced home never copies an index of the
            // user's documents to another machine.
            let knowledge = Arc::new(KnowledgeStore::load(local_data_dir.join("knowledge")));
            // The tree-sitter symbol cache lives beside the vault in the local
            // data directory; reopening a workspace loads it in milliseconds.
            let symbol_store = Arc::new(
                symbols::SymbolIndexStore::new(local_data_dir.join("symbol-cache"))
                    .with_progress_sink({
                        let app = app.handle().clone();
                        move |event| {
                            let _ = app.emit(symbols::PROGRESS_EVENT, event);
                        }
                    }),
            );
            app.manage(symbol_store.clone());
            // Benchmark suites live beside the chats in the local data dir so
            // a roaming profile never copies hardware measurements between
            // machines with different drives.
            let benchmarks = BenchmarkRunner::load(local_data_dir.join("benchmarks"))?;

            engines::cleanup_stale_processes(app.handle())?;
            let engine = Arc::new(EngineManager::new(port));
            let supervisor = Arc::new(EngineSupervisor::new(engine.clone()));
            let binaries = Arc::new(BinaryManager::new());
            let provisioner = Arc::new(Provisioner::new());

            app.manage(store.clone());
            app.manage(Arc::new(benchmarks));
            app.manage(chat_store.clone());
            app.manage(knowledge.clone());
            app.manage(memory.clone());
            app.manage(engine.clone());
            app.manage(supervisor.clone());
            app.manage(binaries.clone());
            app.manage(provisioner.clone());
            let updater_state = Arc::new(updater::UpdaterState::default());
            updater::migrate_installed_filename(&updater_state);
            if let Some(current) = updater::appimage_path() {
                let _ = desktop_launcher::sync_managed_launcher(&current);
            }
            app.manage(updater_state.clone());
            app.manage(Arc::new(ConverterManager::new()));
            app.manage(Arc::new(DownloadManager::new()));
            app.manage(Arc::new(whisper::WhisperManager::new()));
            app.manage(Arc::new(native_audio::NativeAudioCapture::new()));
            let agent_manager = Arc::new(
                agent::AgentManager::with_checkpoints(data_dir.join("agent-checkpoints"))
                    .with_symbols(symbol_store.clone()),
            );
            let approvals = Arc::new(agent::ApprovalRuleStore::load(
                data_dir.join("agent-approvals.json"),
            ));
            app.manage(agent_manager.clone());
            app.manage(approvals.clone());

            // Scheduled Agent Wakeup Timers live in the machine-local data
            // directory and run on a backend loop, independent of the webview.
            let schedule_manager = Arc::new(schedules::ScheduleManager::load(
                local_data_dir.join("schedules"),
            ));
            app.manage(schedule_manager.clone());
            let app_for_schedules = app.handle().clone();
            let schedules_for_boot = schedule_manager.clone();
            let supervisor_for_schedules = supervisor.clone();
            let store_for_schedules = store.clone();
            let chats_for_schedules = chat_store.clone();
            let agent_for_schedules = agent_manager.clone();
            let approvals_for_schedules = approvals.clone();
            let knowledge_for_schedules = knowledge.clone();
            let engine_for_schedules = engine.clone();
            tauri::async_runtime::spawn(async move {
                schedules::run_scheduler_loop(
                    app_for_schedules,
                    schedules_for_boot,
                    supervisor_for_schedules,
                    store_for_schedules,
                    chats_for_schedules,
                    agent_for_schedules,
                    approvals_for_schedules,
                    knowledge_for_schedules,
                    engine_for_schedules,
                )
                .await;
            });

            // The gateway is a local HTTP server that can opt into LAN access.
            // It is managed before the async boot so RunEvent::Exit can always
            // stop it, and it is started here when the user left it enabled.
            // Optionally reconnect the selected Remote Link on startup before
            // any local engine is provisioned. The switch path stops nothing
            // here because no local engine has started yet.
            let boot_settings = store.get();
            if boot_settings.auto_connect_remote_on_startup
                && boot_settings.active_remote_profile().is_some()
            {
                let app_for_remote = app.handle().clone();
                let supervisor_for_remote = supervisor.clone();
                let store_for_remote = store.clone();
                tauri::async_runtime::spawn(async move {
                    let settings = store_for_remote.get();
                    let _ = supervisor_for_remote
                        .switch(&app_for_remote, &settings, Some(EngineKind::Remote))
                        .await;
                });
            }

            let gateway_manager = Arc::new(gateway::GatewayManager::new());
            app.manage(gateway_manager.clone());
            let gateway_enabled = store.get().gateway_enabled;
            if gateway_enabled {
                let app_for_gateway = app.handle().clone();
                let gateway_for_boot = gateway_manager.clone();
                let store_for_gateway = store.clone();
                let supervisor_for_gateway = supervisor.clone();
                let memory_for_gateway = memory.clone();
                let knowledge_for_gateway = knowledge.clone();
                tauri::async_runtime::spawn(async move {
                    // A busy port must not abort the studio's boot; the status
                    // event carries the bind error to the Settings card.
                    let _ = gateway_for_boot
                        .start(
                            &app_for_gateway,
                            store_for_gateway,
                            supervisor_for_gateway,
                            memory_for_gateway,
                            knowledge_for_gateway,
                        )
                        .await;
                });
            }

            // Provisioning is intentionally silent and off the UI thread. The
            // report is available immediately via get_engine_setup_status and
            // is replayed over setup://status as the task advances.
            let app_for_setup = app.handle().clone();
            let provisioner_for_setup = provisioner.clone();
            let manager_for_setup = binaries.clone();
            let supervisor_for_setup = supervisor.clone();
            tauri::async_runtime::spawn(async move {
                provisioner_for_setup
                    .run(
                        &app_for_setup,
                        manager_for_setup,
                        supervisor_for_setup,
                        false,
                    )
                    .await;
            });

            // The update check runs beside provisioning and never blocks boot.
            // An offline start or a GitHub rate limit stays silent; Settings
            // can retry on demand and owns the actual install controls.
            let app_for_update = app.handle().clone();
            let state_for_update = updater_state.clone();
            tauri::async_runtime::spawn(async move {
                updater::check_on_startup(&app_for_update, state_for_update).await;
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_settings,
            save_settings,
            settings::remote_list_profiles,
            settings::remote_save_profile,
            settings::remote_delete_profile,
            settings::remote_test_connection,
            settings::remote_list_models,
            settings::get_model_profile,
            settings::save_model_profile,
            settings::reset_model_profile,
            settings::list_model_profiles,
            settings::save_global_default_profile,
            settings::list_model_presets,
            settings::save_model_preset,
            settings::activate_model_preset,
            settings::delete_model_preset,
            settings::activate_local_model,
            probe_binary,
            scan_local_models,
            inspect_gguf_model,
            get_engine_status,
            start_engine,
            stop_engine,
            switch_engine,
            get_active_engine,
            get_janas_calibration,
            start_janas_calibration,
            stop_janas_calibration,
            accept_janas_calibration_hardware,
            capabilities::get_backend_capabilities,
            update_live_lora_scales,
            stream_chat,
            cancel_chat,
            chat_tool_approval,
            chat_sessions_list,
            chat_session_save,
            chat_session_delete,
            chat_asset_data_url,
            pdf_vision::inspect_pdf_info,
            pdf_vision::render_pdf_pages_to_images,
            pdf_vision::stage_pdf_upload,
            pdf_vision::read_attachment_file,
            chat_export_session,
            artifact_save_file,
            artifact_register_frame,
            chat_import_session,
            chat_branch_session,
            chat_handoff_session,
            chat_export_all,
            chat_import_all,
            chat_backup_list,
            chat_restore_backup,
            chat_store_gc,
            chat_store_stats,
            symbols_index_workspace,
            symbols_search,
            symbols_file_outline,
            symbols_repo_map,
            symbols_clear_cache,
            symbols_unwatch_workspace,
            memory_list,
            save_to_memory_bank,
            memory_update,
            memory_delete,
            memory_clear,
            rag_list_collections,
            rag_collection_detail,
            rag_create_collection,
            rag_delete_collection,
            rag_index_paths,
            rag_reindex_collection,
            rag_cancel_index,
            rag_query,
            rag_remove_path,
            start_conversion,
            start_head_conversion,
            start_download_head_conversion,
            mtp_head::inspect_jns_mtp,
            cancel_conversion,
            conversion_preflight,
            get_janas_catalog,
            catalog_quants,
            search_models,
            list_model_quants,
            get_model_card,
            get_model_card_image,
            inspect_repo_bundles,
            start_download,
            cancel_download,
            pause_download,
            resume_download,
            system::get_telemetry,
            system::benchmark_storage,
            system::ingest_project,
            system::web_search,
            system::open_external,
            system::transcribe_audio,
            system::transcribe_audio_file,
            native_audio::start_native_capture,
            native_audio::stop_native_capture,
            native_audio::cancel_native_capture,
            native_audio::native_capture_level,
            whisper::get_whisper_status,
            whisper::install_whisper_binary,
            whisper::download_whisper_model,
            whisper::cancel_whisper_download,
            benchmark_runner::benchmark_workload_presets,
            benchmark_runner::start_benchmark_suite,
            benchmark_runner::cancel_benchmark,
            benchmark_runner::list_benchmark_suites,
            benchmark_runner::delete_benchmark_suite,
            benchmark_runner::export_benchmark_markdown,
            system::library_models,
            system::library_disk,
            system::verify_local_model,
            system::delete_local_model,
            gateway::start_gateway,
            gateway::stop_gateway,
            gateway::get_gateway_status,
            companions::inspect_gguf_companion,
            companions::inspect_model_companions,
            companions::library_companions,
            companions::validate_model_bundle,
            companions::save_model_bundle,
            companions::delete_model_bundle,
            companions::apply_model_bundle,
            companions::choose_llama_model,
            companions::pair_model_companions,
            companions::unpair_jns_companion,
            mcp::mcp_probe,
            engines::binary::download_and_extract_binary,
            engines::binary::rollback_binary,
            engines::binary::probe_managed_binary,
            provision::get_engine_setup_status,
            provision::rerun_engine_setup,
            updater::check_app_update,
            updater::install_app_update,
            updater::restart_app,
            tray::quit_app,
            updater::take_app_update_notice,
            updater::backups::list_update_backups,
            updater::backups::preview_update_cleanup,
            updater::backups::revert_app_update,
            updater::backups::restore_update_park,
            updater::backups::cleanup_update_backups,
            desktop_launcher::get_desktop_launcher_status,
            desktop_launcher::repair_desktop_shortcuts,
            desktop_launcher::create_desktop_shortcut,
            fit::get_hardware_profile,
            fit::estimate_quant_fit,
            fit::auto_tune_for_model,
            gpu_doctor::run_gpu_doctor,
            model_import::scan_importable_models,
            model_import::import_local_models,
            sandbox::get_sandbox_status,
            agent::agent_start,
            agent::agent_resolve_approval,
            agent::agent_approval_rules,
            agent::agent_forget_approval_rule,
            agent::agent_clear_approval_rules,
            agent::agent_validate_workspace,
            agent::agent_abort,
            agent::agent_undo,
            agent::agent_undo_file,
            agent::agent_keep_file,
            agent::agent_undo_availability,
            agent::agent_undo_state,
            agent::agent_write_handoff,
            agent::agent_read_handoff,
            agent::agent_clear_handoff,
            git::git_status,
            git::git_diff,
            git::git_review_diff,
            git::git_open_file,
            git::git_show,
            git::git_stage_files,
            git::git_unstage_files,
            git::git_discard_file,
            git::git_discard_untracked_file,
            git::git_undo_last_commit,
            git::git_commit,
            git::git_log,
            git::git_branches,
            git::git_checkout,
            git::git_draft_commit_message,
            schedules::schedule_list,
            schedules::schedule_save,
            schedules::schedule_delete,
            schedules::schedule_run_now,
        ])
        .build(tauri::generate_context!())
        .expect("failed to build MikroTitan");

    app.run(|app_handle, event| {
        if let tauri::RunEvent::Exit = event {
            // Stop scheduling and cancel an active scheduled agent run before
            // the shared engine shutdown below tears down its server.
            if let Some(manager) = app_handle.try_state::<Arc<schedules::ScheduleManager>>() {
                if let Some(run_id) = manager.shutdown() {
                    if let Some(agent) = app_handle.try_state::<Arc<agent::AgentManager>>() {
                        agent.cancel(&run_id);
                    }
                }
            }
            // One cleanup path for a normal quit and for `app.restart()`:
            // MCP servers, a converter child, the gateway and the engines all
            // stop before the process image goes away.
            updater::shutdown_children(app_handle);
        }
    });
}
