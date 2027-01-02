import { invoke } from "@tauri-apps/api/core";

import type {
  ActiveEngineInfo,
  AgentApprovalReply,
  AgentHandoffInfo,
  AgentHandoffWriteRequest,
  AppUpdateBackup,
  AppUpdateCleanupPreview,
  AppUpdateCleanupResult,
  AppUpdateInfo,
  AppUpdateInstallResult,
  DesktopLauncherStatus,
  AutoTuneResult,
  AgentRunRequest,
  AgentUndoResult,
  AppSettings,
  RemoteModelInfo,
  RemoteProfile,
  RemoteTestResult,
  BackendCapabilities,
  BinaryInstallResult,
  BinaryProbe,
  ChatRequestPayload,
  ChatSession,
  ChatBackupInfo,
  ChatImportSummary,
  ChatStoreStats,
  EngineKind,
  ManagedBinaryProbe,
  CatalogListing,
  CatalogView,
  ConversionStarted,
  ConvertRequest,
  HeadConvertRequest,
  HeadAfterDownloadRequest,
  JnsMtpInspection,
  MtpUnpairResult,
  PreflightReport,
  DownloadRequest,
  DownloadStarted,
  EngineSnapshot,
  GatewayStatus,
  GgufModelInfo,
  GitBranchList,
  GitCommitSummary,
  GitReviewDiff,
  GitStatusReport,
  HardwareProfile,
  JanasCalibrationState,
  ModelFitEstimate,
  HfModel,
  HfModelCard,
  HfQuant,
  HfRepoBundles,
  GpuDoctorReport,
  ImportResult,
  ImportScan,
  KnowledgeCollection,
  KnowledgeCollectionDetail,
  RagIndexSummary,
  RagQueryResult,
  CompanionPairing,
  GgufCompanionInfo,
  LibraryCompanions,
  LoraApplyResult,
  LoraAttachment,
  ModelBundle,
  ModelPresetResult,
  ModelPresetSource,
  ModelPresetState,
  ModelProfile,
  LocalAttachment,
  PdfInfo,
  PdfPageImage,
  StagedPdf,
  BundleCheck,
  LibraryModel,
  LibraryDisk,
  LocalModel,
  McpProbe,
  McpServerInput,
  ModelVerification,
  MemoryFact,
  ProjectIngest,
  SandboxStatus,
  ScheduledTask,
  SearchRequest,
  SetupReport,
  StorageBenchmark,
  SymbolEntry,
  SymbolIndexStats,
  Telemetry,
  TranscriptionResult,
  WebSearchResponse,
  WhisperInstallResult,
  WhisperModelDownload,
  WhisperStatus,
} from "../types";

export const Events = {
  engineStatus: "engine://status",
  engineLog: "engine://log",
  engineExited: "engine://exited",
  engineActive: "engine://active",
  engineTelemetry: "engine://telemetry",
  engineAdapterWarning: "engine://adapter-warning",
  engineBinaryProgress: "engine://binary-progress",
  whisperProgress: "whisper://progress",
  engineSetupStatus: "setup://status",
  gatewayStatus: "gateway://status",
  chatDelta: "chat://delta",
  chatDone: "chat://done",
  chatError: "chat://error",
  chatNotice: "chat://notice",
  chatToolApproval: "chat://tool-approval",
  memoryChanged: "memory://changed",
  convertStarted: "convert://started",
  convertLog: "convert://log",
  convertProgress: "convert://progress",
  convertFinished: "convert://finished",
  downloadProgress: "download://progress",
  mcpActivity: "mcp://activity",
  agentPlan: "agent:plan",
  agentThought: "agent:thought",
  agentToolStart: "agent:tool_start",
  agentApprovalNeeded: "agent:approval_needed",
  agentToolResult: "agent:tool_result",
  agentContextCompacted: "agent:context_compacted",
  agentDone: "agent:done",
  agentError: "agent:error",
  agentNotice: "agent:notice",
  ragIndexProgress: "rag://index-progress",
  symbolIndexProgress: "symbols://index-progress",
  chatRagSources: "chat://rag-sources",
  appUpdateProgress: "app://update-progress",
  appUpdateAvailable: "app://update-available",
  appQuitRequested: "app://quit-requested",
  modelImportProgress: "model-import://progress",
  modelProfileNotice: "model://profile-notice",
  scheduleRunQueued: "schedule://run-queued",
  scheduleRunStarted: "schedule://run-started",
  scheduleRunFinished: "schedule://run-finished",
} as const;

export const api = {
  getSettings: () => invoke<AppSettings>("get_settings"),
  saveSettings: (next: AppSettings) =>
    invoke<AppSettings>("save_settings", { next }),
  probeBinary: (path: string) =>
    invoke<BinaryProbe>("probe_binary", { path }),
  scanLocalModels: () => invoke<LocalModel[]>("scan_local_models"),
  inspectGgufModel: (path: string) =>
    invoke<GgufModelInfo>("inspect_gguf_model", { path }),

  getEngineStatus: () => invoke<EngineSnapshot>("get_engine_status"),
  getActiveEngine: () => invoke<ActiveEngineInfo | null>("get_active_engine"),
  /** Read the active Janas model's calibration state without starting it. */
  getJanasCalibration: () =>
    invoke<JanasCalibrationState>("get_janas_calibration"),
  /** Start calibration, or retune when `retune` forgets saved choices first. */
  startJanasCalibration: (retune: boolean) =>
    invoke<JanasCalibrationState>("start_janas_calibration", { retune }),
  /** Stop calibration; Janas keeps the passes already measured. */
  stopJanasCalibration: () =>
    invoke<JanasCalibrationState>("stop_janas_calibration"),
  /** Keep the current tuning after Janas reports that hardware changed. */
  acceptJanasCalibrationHardware: () =>
    invoke<JanasCalibrationState>("accept_janas_calibration_hardware"),
  getBackendCapabilities: () =>
    invoke<BackendCapabilities>("get_backend_capabilities"),
  updateLiveLoraScales: (loras: LoraAttachment[]) =>
    invoke<LoraApplyResult>("update_live_lora_scales", { loras }),
  stopEngine: () => invoke<void>("stop_engine"),
  switchEngine: (engine: EngineKind | "none") =>
    invoke<EngineSnapshot>("switch_engine", { engine }),
  remoteListProfiles: () =>
    invoke<RemoteProfile[]>("remote_list_profiles"),
  remoteSaveProfile: (profile: RemoteProfile) =>
    invoke<RemoteProfile>("remote_save_profile", { profile }),
  remoteDeleteProfile: (profileId: string) =>
    invoke<RemoteProfile[]>("remote_delete_profile", { profile_id: profileId }),
  remoteTestConnection: async (profile: RemoteProfile) => {
    const startedAt = performance.now();
    const result = await invoke<RemoteTestResult>("remote_test_connection", {
      profile,
    });
    return {
      ...result,
      latency_ms:
        typeof result.latency_ms === "number"
          ? result.latency_ms
          : Math.max(0, Math.round(performance.now() - startedAt)),
    };
  },
  remoteListModels: (profileId: string) =>
    invoke<RemoteModelInfo[]>("remote_list_models", { profile_id: profileId }),
  downloadAndExtractBinary: (engineType: EngineKind, downloadUrl: string) =>
    invoke<BinaryInstallResult>("download_and_extract_binary", {
      engine_type: engineType,
      download_url: downloadUrl,
    }),
  rollbackBinary: (engineType: EngineKind) =>
    invoke<BinaryInstallResult>("rollback_binary", {
      engine_type: engineType,
    }),
  probeManagedBinary: (engineType: EngineKind) =>
    invoke<ManagedBinaryProbe>("probe_managed_binary", {
      engine_type: engineType,
    }),
  getEngineSetupStatus: () =>
    invoke<SetupReport>("get_engine_setup_status"),
  rerunEngineSetup: () =>
    invoke<SetupReport>("rerun_engine_setup"),

  checkAppUpdate: () => invoke<AppUpdateInfo>("check_app_update"),
  installAppUpdate: () =>
    invoke<AppUpdateInstallResult>("install_app_update"),
  restartApp: () => invoke<void>("restart_app"),
  /** Flush finished; exit through Rust's normal shutdown path. */
  quitApp: () => invoke<void>("quit_app"),
  /** Drain a startup notice queued before the UI listener existed. */
  takeAppUpdateNotice: () =>
    invoke<AppUpdateInfo | null>("take_app_update_notice"),
  listUpdateBackups: () =>
    invoke<AppUpdateBackup[]>("list_update_backups"),
  revertAppUpdate: (fileName: string) =>
    invoke<AppUpdateInstallResult>("revert_app_update", {
      file_name: fileName,
    }),
  restoreUpdatePark: (fileName: string) =>
    invoke<AppUpdateInstallResult>("restore_update_park", {
      file_name: fileName,
    }),
  previewUpdateCleanup: () =>
    invoke<AppUpdateCleanupPreview>("preview_update_cleanup"),
  cleanupUpdateBackups: (expectedPreview: AppUpdateCleanupPreview) =>
    invoke<AppUpdateCleanupResult>("cleanup_update_backups", {
      expected_preview: expectedPreview,
    }),
  getDesktopLauncherStatus: () =>
    invoke<DesktopLauncherStatus>("get_desktop_launcher_status"),
  repairDesktopShortcuts: () =>
    invoke<DesktopLauncherStatus>("repair_desktop_shortcuts"),
  createDesktopShortcut: () =>
    invoke<DesktopLauncherStatus>("create_desktop_shortcut"),

  startGateway: () => invoke<GatewayStatus>("start_gateway"),
  stopGateway: () => invoke<GatewayStatus>("stop_gateway"),
  getGatewayStatus: () => invoke<GatewayStatus>("get_gateway_status"),

  streamChat: (request: ChatRequestPayload) =>
    invoke<void>("stream_chat", {
      request,
      chat_id: request.chat_id,
      request_id: request.request_id,
    }),
  cancelChat: (requestId: string, chatId?: string) =>
    invoke<void>("cancel_chat", {
      request_id: requestId,
      chat_id: chatId ?? null,
    }),
  resolveChatToolApproval: (
    requestId: string,
    callId: string,
    decision: "approve" | "reject",
  ) =>
    invoke<boolean>("chat_tool_approval", {
      request_id: requestId,
      call_id: callId,
      decision,
    }),

  chatSessionsList: () => invoke<ChatSession[]>("chat_sessions_list"),
  chatSessionSave: (session: ChatSession) =>
    invoke<ChatSession>("chat_session_save", { session }),
  chatSessionDelete: (id: string) =>
    invoke<boolean>("chat_session_delete", { id }),
  chatAssetDataUrl: (asset: string) =>
    invoke<string>("chat_asset_data_url", { asset }),
  stagePdfUpload: (fileName: string, dataBase64: string) =>
    invoke<StagedPdf>("stage_pdf_upload", {
      file_name: fileName,
      data_base64: dataBase64,
    }),
  inspectPdfInfo: (pdfPath: string) =>
    invoke<PdfInfo>("inspect_pdf_info", { pdf_path: pdfPath }),
  readAttachmentFile: (path: string) =>
    invoke<LocalAttachment>("read_attachment_file", {
      path,
    }),
  renderPdfPagesToImages: (
    pdfPath: string,
    pageRange?: string | null,
    dpi?: number | null,
    maxPages?: number | null,
  ) =>
    invoke<PdfPageImage[]>("render_pdf_pages_to_images", {
      pdf_path: pdfPath,
      page_range: pageRange ?? null,
      dpi: dpi ?? null,
      max_pages: maxPages ?? null,
    }),
  chatExportSession: (id: string, path: string) =>
    invoke<void>("chat_export_session", { id, path }),
  chatImportSession: (path: string) =>
    invoke<ChatSession>("chat_import_session", { path }),
  chatBranchSession: (id: string, messageId: string) =>
    invoke<ChatSession>("chat_branch_session", {
      id,
      message_id: messageId,
    }),
  chatHandoffSession: (id: string, draft: string) =>
    invoke<ChatSession>("chat_handoff_session", { id, draft }),
  chatExportAll: (path: string) =>
    invoke<number>("chat_export_all", { path }),
  chatImportAll: (path: string) =>
    invoke<ChatImportSummary>("chat_import_all", { path }),
  chatBackupList: () => invoke<ChatBackupInfo[]>("chat_backup_list"),
  chatRestoreBackup: (id: string) =>
    invoke<ChatSession>("chat_restore_backup", { id }),
  chatStoreGc: () => invoke<number>("chat_store_gc"),
  chatStoreStats: () => invoke<ChatStoreStats>("chat_store_stats"),

  startConversion: (request: ConvertRequest) =>
    invoke<ConversionStarted>("start_conversion", { request }),
  startHeadConversion: (request: HeadConvertRequest) =>
    invoke<ConversionStarted>("start_head_conversion", { request }),
  startHeadAfterDownload: (request: HeadAfterDownloadRequest) =>
    invoke<ConversionStarted>("start_download_head_conversion", { request }),
  inspectJnsMtp: (path: string, repo?: string | null) =>
    invoke<JnsMtpInspection>("inspect_jns_mtp", {
      path,
      repo: repo ?? null,
    }),
  unpairJnsCompanion: (mainPath: string, kind: "projector" | "mtp") =>
    invoke<MtpUnpairResult>("unpair_jns_companion", {
      main_path: mainPath,
      kind,
    }),
  cancelConversion: () => invoke<void>("cancel_conversion"),
  conversionPreflight: (request: ConvertRequest) =>
    invoke<PreflightReport>("conversion_preflight", { request }),

  /** The built-in janas-get catalog plus the CLI's ids, when installed. */
  janasCatalog: () => invoke<CatalogView>("get_janas_catalog"),
  catalogQuants: (id: string) =>
    invoke<CatalogListing>("catalog_quants", { id }),

  searchModels: (request: SearchRequest) =>
    invoke<HfModel[]>("search_models", { request }),
  listModelQuants: (repo: string) =>
    invoke<HfQuant[]>("list_model_quants", { repo }),
  getModelCard: (repo: string) =>
    invoke<HfModelCard>("get_model_card", { repo }),
  /** A Hub image as a `data:` URL; the backend fetches it, not the webview. */
  getModelCardImage: (repo: string, url: string) =>
    invoke<string>("get_model_card_image", { repo, url }),
  inspectRepoBundles: (repo: string) =>
    invoke<HfRepoBundles>("inspect_repo_bundles", { repo }),
  startDownload: (request: DownloadRequest) =>
    invoke<DownloadStarted>("start_download", { request }),
  cancelDownload: (id: string) => invoke<boolean>("cancel_download", { id }),
  pauseDownload: (id: string) => invoke<boolean>("pause_download", { id }),
  resumeDownload: (id: string) => invoke<boolean>("resume_download", { id }),

  ragListCollections: () =>
    invoke<KnowledgeCollection[]>("rag_list_collections"),
  ragCollectionDetail: (id: string) =>
    invoke<KnowledgeCollectionDetail>("rag_collection_detail", { id }),
  ragCreateCollection: (
    name: string,
    description: string,
    sourcePaths: string[],
  ) =>
    invoke<KnowledgeCollection>("rag_create_collection", {
      name,
      description,
      source_paths: sourcePaths,
    }),
  ragDeleteCollection: (id: string) =>
    invoke<boolean>("rag_delete_collection", { id }),
  ragIndexPaths: (collectionId: string, paths: string[]) =>
    invoke<RagIndexSummary>("rag_index_paths", {
      collection_id: collectionId,
      paths,
    }),
  ragReindexCollection: (collectionId: string) =>
    invoke<RagIndexSummary>("rag_reindex_collection", {
      collection_id: collectionId,
    }),
  ragCancelIndex: (collectionId: string) =>
    invoke<boolean>("rag_cancel_index", { collection_id: collectionId }),
  ragQuery: (
    collectionIds: string[],
    query: string,
    topK?: number,
    maxTokens?: number,
  ) =>
    invoke<RagQueryResult>("rag_query", {
      collection_ids: collectionIds,
      query,
      top_k: topK ?? null,
      max_tokens: maxTokens ?? null,
    }),
  ragRemovePath: (collectionId: string, path: string) =>
    invoke<KnowledgeCollection>("rag_remove_path", {
      collection_id: collectionId,
      path,
    }),

  memoryList: () => invoke<MemoryFact[]>("memory_list"),
  saveToMemoryBank: (fact: string) =>
    invoke<MemoryFact>("save_to_memory_bank", { fact }),
  memoryUpdate: (id: string, text: string) =>
    invoke<MemoryFact>("memory_update", { id, text }),
  memoryDelete: (id: string) => invoke<boolean>("memory_delete", { id }),
  memoryClear: () => invoke<void>("memory_clear"),
  openExternal: (url: string) => invoke<void>("open_external", { url }),

  getTelemetry: (pid: number | null, modelPath: string) =>
    invoke<Telemetry>("get_telemetry", { pid, model_path: modelPath }),

  benchmarkStorage: (directory?: string) =>
    invoke<StorageBenchmark>("benchmark_storage", {
      directory: directory ?? null,
    }),
  ingestProject: (path: string) =>
    invoke<ProjectIngest>("ingest_project", { path }),
  webSearch: (query: string, pages = 3) =>
    invoke<WebSearchResponse>("web_search", { query, pages }),
  transcribeAudio: (
    audioBase64: string,
    mime: string,
    fileName?: string | null,
    model?: string | null,
    language?: string | null,
    stripNonSpeech?: boolean,
  ) =>
    invoke<TranscriptionResult>("transcribe_audio", {
      audioBase64,
      mime,
      fileName: fileName ?? null,
      model: model ?? null,
      language: language ?? null,
      stripNonSpeech: stripNonSpeech ?? true,
    }),
  transcribeAudioFile: (
    path: string,
    model?: string | null,
    language?: string | null,
  ) =>
    invoke<TranscriptionResult>("transcribe_audio_file", {
      path,
      model: model ?? null,
      language: language ?? null,
    }),
  getWhisperStatus: () => invoke<WhisperStatus>("get_whisper_status"),
  startNativeCapture: () => invoke<void>("start_native_capture"),
  stopNativeCapture: () =>
    invoke<{
      audioBase64: string;
      mime: string;
      durationMs: number;
    }>("stop_native_capture"),
  cancelNativeCapture: () => invoke<boolean>("cancel_native_capture"),
  nativeCaptureLevel: () => invoke<number>("native_capture_level"),
  installWhisperBinary: (backend?: "auto" | "cpu" | "cuda" | "vulkan") =>
    invoke<WhisperInstallResult>("install_whisper_binary", {
      backend: backend ?? "auto",
    }),
  downloadWhisperModel: (modelId: string) =>
    invoke<WhisperModelDownload>("download_whisper_model", { modelId }),
  cancelWhisperDownload: () =>
    invoke<boolean>("cancel_whisper_download"),
  libraryModels: () => invoke<LibraryModel[]>("library_models"),
  libraryDisk: () => invoke<LibraryDisk>("library_disk"),
  getHardwareProfile: () => invoke<HardwareProfile>("get_hardware_profile"),
  runGpuDoctor: () => invoke<GpuDoctorReport>("run_gpu_doctor"),
  getSandboxStatus: () => invoke<SandboxStatus>("get_sandbox_status"),
  scanImportableModels: () => invoke<ImportScan>("scan_importable_models"),
  importLocalModels: (ids: string[]) =>
    invoke<ImportResult>("import_local_models", { ids }),
  /**
   * Estimate one quantization against this machine. `block_count` comes from a
   * GGUF header when one is available; otherwise the backend infers layers
   * from `parameters`. `context_size` null keeps the backend default.
   */
  estimateQuantFit: (
    fileSizeBytes: number,
    blockCount: number | null,
    contextSize: number | null,
    parameters: number | null,
    parallelSlots?: number | null,
  ) =>
    invoke<ModelFitEstimate>("estimate_quant_fit", {
      file_size_bytes: fileSizeBytes,
      block_count: blockCount,
      context_size: contextSize,
      parameters,
      parallel_slots: parallelSlots ?? null,
    }),
  autoTuneForModel: (modelPath: string | null) =>
    invoke<AutoTuneResult>("auto_tune_for_model", {
      model_path: modelPath,
    }),
  verifyLocalModel: (path: string) =>
    invoke<ModelVerification>("verify_local_model", { path }),
  deleteLocalModel: (path: string) =>
    invoke<number>("delete_local_model", { path }),

  inspectGgufCompanion: (path: string) =>
    invoke<GgufCompanionInfo>("inspect_gguf_companion", { path }),
  inspectModelCompanions: (path: string) =>
    invoke<CompanionPairing>("inspect_model_companions", { path }),
  libraryCompanions: () => invoke<LibraryCompanions>("library_companions"),
  validateModelBundle: (bundle: ModelBundle) =>
    invoke<BundleCheck>("validate_model_bundle", { bundle }),
  saveModelBundle: (bundle: ModelBundle) =>
    invoke<AppSettings>("save_model_bundle", { bundle }),
  deleteModelBundle: (id: string) =>
    invoke<AppSettings>("delete_model_bundle", { id }),
  applyModelBundle: (id: string) =>
    invoke<AppSettings>("apply_model_bundle", { id }),
  chooseLlamaModel: (path: string) =>
    invoke<AppSettings>("choose_llama_model", { path }),
  /** Activate a .gguf or .jns model and apply its saved profile. */
  activateLocalModel: (path: string) =>
    invoke<AppSettings>("activate_local_model", { path }),

  /** The saved settings profile for one model, or null when it uses globals. */
  getModelProfile: (modelPath: string) =>
    invoke<ModelProfile | null>("get_model_profile", {
      model_path: modelPath,
    }),
  saveModelProfile: (profile: ModelProfile) =>
    invoke<void>("save_model_profile", { profile }),
  /** Delete the profile and put the global baseline back on the settings. */
  resetModelProfile: (modelPath: string) =>
    invoke<AppSettings>("reset_model_profile", { model_path: modelPath }),
  /** The named presets for one model and the selected one. */
  listModelPresets: (modelPath: string) =>
    invoke<ModelPresetState>("list_model_presets", { model_path: modelPath }),
  /** Save the current values under a name and select it. */
  saveModelPreset: (
    modelPath: string,
    name: string,
    profile: ModelProfile,
    source: ModelPresetSource | null = null,
  ) =>
    invoke<ModelPresetResult>("save_model_preset", {
      model_path: modelPath,
      name,
      profile,
      source,
    }),
  /** Select a preset; null goes back to the model's base profile. */
  activateModelPreset: (modelPath: string, name: string | null) =>
    invoke<ModelPresetResult>("activate_model_preset", {
      model_path: modelPath,
      name,
    }),
  deleteModelPreset: (modelPath: string, name: string) =>
    invoke<ModelPresetResult>("delete_model_preset", {
      model_path: modelPath,
      name,
    }),
  listModelProfiles: () =>
    invoke<Record<string, ModelProfile>>("list_model_profiles"),
  /** Promote the active model's settings to the baseline for new models. */
  saveGlobalDefaultProfile: (modelPath: string) =>
    invoke<AppSettings>("save_global_default_profile", {
      model_path: modelPath,
    }),
  pairModelCompanions: (
    mainPath: string,
    mmprojPath?: string | null,
    draftPath?: string | null,
    draftMaxTokens?: number,
    mtpPath?: string | null,
    loras?: LoraAttachment[] | null,
  ) =>
    invoke<AppSettings>("pair_model_companions", {
      main_path: mainPath,
      mmproj_path: mmprojPath ?? null,
      draft_path: draftPath ?? null,
      draft_max_tokens: draftMaxTokens ?? null,
      mtp_path: mtpPath ?? null,
      loras: loras ?? null,
    }),
  mcpProbe: (server: McpServerInput) =>
    invoke<McpProbe>("mcp_probe", { server }),

  startAgent: (request: AgentRunRequest) =>
    invoke<void>("agent_start", { request }),
  resolveAgentApproval: (reply: AgentApprovalReply) =>
    invoke<void>("agent_resolve_approval", { reply }),
  abortAgent: (runId: string) =>
    invoke<void>("agent_abort", { run_id: runId }),
  undoAgent: (runId: string) =>
    invoke<AgentUndoResult>("agent_undo", { run_id: runId }),
  undoAgentFile: (runId: string, path: string) =>
    invoke<AgentUndoResult>("agent_undo_file", { run_id: runId, path }),
  keepAgentFile: (runId: string, path: string) =>
    invoke<AgentUndoResult>("agent_keep_file", { run_id: runId, path }),
  agentUndoAvailability: (runIds: string[]) =>
    invoke<string[]>("agent_undo_availability", { run_ids: runIds }),
  agentUndoState: (runId: string) =>
    invoke<AgentUndoResult>("agent_undo_state", { run_id: runId }),
  agentWriteHandoff: (request: AgentHandoffWriteRequest) =>
    invoke<AgentHandoffInfo>("agent_write_handoff", { request }),
  agentReadHandoff: (workspacePath: string) =>
    invoke<AgentHandoffInfo | null>("agent_read_handoff", {
      workspace_path: workspacePath,
    }),
  agentClearHandoff: (workspacePath: string) =>
    invoke<void>("agent_clear_handoff", { workspace_path: workspacePath }),
  agentValidateWorkspace: (path: string) =>
    invoke<string | null>("agent_validate_workspace", { path }),
  agentApprovalRules: (workspace: string) =>
    invoke<string[]>("agent_approval_rules", { workspace }),

  scheduleList: () => invoke<ScheduledTask[]>("schedule_list"),
  scheduleSave: (task: ScheduledTask) =>
    invoke<ScheduledTask>("schedule_save", { task }),
  scheduleDelete: (id: string) =>
    invoke<boolean>("schedule_delete", { id }),
  /** Queue a task for immediate execution; waits for the engine to be idle. */
  scheduleRunNow: (id: string) =>
    invoke<boolean>("schedule_run_now", { id }),

  /** Workspace-scoped Git. Every command runs inside the pinned folder. */
  gitStatus: (workspacePath: string) =>
    invoke<GitStatusReport>("git_status", { workspace_path: workspacePath }),
  gitDiff: (workspacePath: string, filePath: string | null, staged: boolean) =>
    invoke<string>("git_diff", {
      workspace_path: workspacePath,
      file_path: filePath,
      staged,
    }),
  /** One read for the Review tab: staged, unstaged and untracked diffs. */
  gitReviewDiff: (workspacePath: string) =>
    invoke<GitReviewDiff>("git_review_diff", {
      workspace_path: workspacePath,
    }),
  /** Open one workspace file in a text editor. `null` tries the built-in list. */
  gitOpenFile: (workspacePath: string, path: string, editor: string | null) =>
    invoke<void>("git_open_file", {
      workspace_path: workspacePath,
      path,
      editor,
    }),
  gitShow: (workspacePath: string, hash: string) =>
    invoke<string>("git_show", { workspace_path: workspacePath, hash }),
  gitStageFiles: (workspacePath: string, paths: string[]) =>
    invoke<void>("git_stage_files", {
      workspace_path: workspacePath,
      paths,
    }),
  gitUnstageFiles: (workspacePath: string, paths: string[]) =>
    invoke<void>("git_unstage_files", {
      workspace_path: workspacePath,
      paths,
    }),
  gitDiscardFile: (workspacePath: string, path: string) =>
    invoke<void>("git_discard_file", {
      workspace_path: workspacePath,
      path,
    }),
  /** Delete one untracked file after the UI confirmed it. */
  gitDiscardUntrackedFile: (workspacePath: string, path: string) =>
    invoke<void>("git_discard_untracked_file", {
      workspace_path: workspacePath,
      path,
    }),
  gitCommit: (workspacePath: string, message: string) =>
    invoke<GitCommitSummary>("git_commit", {
      workspace_path: workspacePath,
      message,
    }),
  /** Soft-reset the last commit; its changes stay staged. */
  gitUndoLastCommit: (workspacePath: string) =>
    invoke<void>("git_undo_last_commit", {
      workspace_path: workspacePath,
    }),
  gitLog: (workspacePath: string, limit = 15) =>
    invoke<GitCommitSummary[]>("git_log", {
      workspace_path: workspacePath,
      limit,
    }),
  gitBranches: (workspacePath: string) =>
    invoke<GitBranchList>("git_branches", { workspace_path: workspacePath }),
  gitCheckout: (workspacePath: string, branch: string, create: boolean) =>
    invoke<void>("git_checkout", {
      workspace_path: workspacePath,
      branch,
      create,
    }),
  /** One-shot subject draft from the running model; emits no chat events. */
  gitDraftCommitMessage: (workspacePath: string) =>
    invoke<string>("git_draft_commit_message", {
      workspace_path: workspacePath,
    }),
  forgetApprovalRule: (workspace: string, command: string) =>
    invoke<string[]>("agent_forget_approval_rule", { workspace, command }),
  clearApprovalRules: (workspace: string) =>
    invoke<string[]>("agent_clear_approval_rules", { workspace }),

  /** Index or incrementally refresh one workspace's symbols. */
  symbolsIndexWorkspace: (workspacePath: string, force = false) =>
    invoke<SymbolIndexStats>("symbols_index_workspace", {
      workspace_path: workspacePath,
      force,
    }),
  symbolsSearch: (
    workspacePath: string,
    query: string,
    kind?: string,
    limit?: number,
  ) =>
    invoke<SymbolEntry[]>("symbols_search", {
      workspace_path: workspacePath,
      query,
      kind: kind ?? null,
      limit: limit ?? null,
    }),
  symbolsFileOutline: (workspacePath: string, filePath: string) =>
    invoke<SymbolEntry[]>("symbols_file_outline", {
      workspace_path: workspacePath,
      file_path: filePath,
    }),
  symbolsRepoMap: (workspacePath: string, maxTokens?: number) =>
    invoke<string>("symbols_repo_map", {
      workspace_path: workspacePath,
      max_tokens: maxTokens ?? null,
    }),
  symbolsClearCache: (workspacePath: string) =>
    invoke<void>("symbols_clear_cache", {
      workspace_path: workspacePath,
    }),
  symbolsUnwatchWorkspace: (workspacePath: string) =>
    invoke<void>("symbols_unwatch_workspace", {
      workspace_path: workspacePath,
    }),
};
