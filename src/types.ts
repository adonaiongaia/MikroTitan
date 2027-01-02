export type ViewId =
  | "chat"
  | "models"
  | "library"
  | "compiler"
  | "benchmark"
  | "knowledge"
  | "mcp"
  | "schedules"
  | "settings";

export type EngineStatus = "disconnected" | "indexing" | "loading_model" | "ready";
export type EngineKind = "janas" | "llama" | "remote";

export interface EngineSnapshot {
  status: EngineStatus;
  detail: string;
  pid: number | null;
  model: string | null;
  port: number;
  started_at_ms: number | null;
}

export interface EngineLog {
  stream: "stdout" | "stderr" | string;
  line: string;
  timestamp_ms: number;
}

export interface ActiveEngineInfo {
  kind: EngineKind;
  pid: number;
  host: string;
  port: number;
  model: string;
  context_window: number;
  /** The projector the running child was started with, if any. */
  mmproj_path?: string | null;
  version: string | null;
  adapter: string;
  warning: string | null;
  started_at_ms: number;
  /** True when the running build advertises Janas calibration routes. */
  calibration_supported?: boolean;
  /** Normalized base URL for an active Remote Link (nil for local engines). */
  base_url?: string | null;
}

/** One saved Remote Link endpoint. The API key stays in the Rust backend. */
export interface RemoteProfile {
  id: string;
  name: string;
  base_url: string;
  api_key: string | null;
  default_model: string | null;
  context_window_override: number | null;
  tls_insecure_skip_verify: boolean;
  custom_headers: Record<string, string> | null;
}

export interface RemoteModelInfo {
  id: string;
  context_length?: number | null;
}

export interface RemoteTestResult {
  base_url: string;
  models: RemoteModelInfo[];
  selected_model: string | null;
  context_window: number | null;
  health_status: number | null;
  props_status: number | null;
  message: string;
  /** Round-trip wall time measured by the frontend wrapper, in ms. */
  latency_ms?: number;
}

/** State returned by Janas's `/janas/calibration` routes. */
export interface JanasCalibrationState {
  /** 0 never calibrated, 1 partly, 2 done. */
  tuned: number;
  running: boolean;
  /** Progress of the running calibration, from 0 to 1. */
  fraction: number;
  seconds: number;
  /** The pass being measured: replies, drafts, prompts or short turns. */
  kind: string | null;
  devices: string;
  threads: number;
  /** True while calibration waits for the expert cache to load. */
  loading: boolean;
  /** True when this model may take tens of minutes to calibrate. */
  long: boolean;
  /** Whether the machine matches the tuning profile. */
  hardware: "same" | "changed" | "unknown" | string;
  /** What changed since tuning, one change per line. */
  changes: string;
  /** Extra cost of running without the GPU, as fractions; -1 is unmeasured. */
  eco_cost: {
    prompt: number;
    reply: number;
  };
  /** The last calibration failure, empty when there is none. */
  error: string;
}

export interface EngineTelemetry {
  engine: EngineKind;
  pid: number | null;
  tokens_per_second: number;
  prompt_tokens_total: number;
  completion_tokens_total: number;
  kv_cache_usage: number;
  read_bytes_per_sec: number;
  read_ops_per_sec: number;
  rss_bytes: number;
  /** Replies the engine has finished (`janas:replies_total`). */
  replies_total: number;
  /** Bytes in the expert cache's slots. */
  expert_cache_bytes: number;
  /** Share of expert lookups found in memory, 0 to 1. */
  expert_cache_hit_ratio: number;
  /** Experts the background preload has loaded and the number it means to. */
  expert_preload_done: number;
  expert_preload_total: number;
  /** Bytes of the card's own memory holding experts. */
  gpu_tier_bytes: number;
  sampled_at_ms: number;
}

/** Which llama.cpp release automatic setup installs. */
export type LlamaUpdateChannel = "baseline" | "latest";

/** A GPU launch rung the supervisor can fall back to after a crash. */
export type EngineFallbackStep = "host-kv" | "cpu";

export type AdapterWarningKind = "adapter" | "fallback" | "auto-rollback";

export interface AdapterWarningEvent {
  engine: EngineKind;
  message: string;
  version: string | null;
  adapter: string;
  /** Why the warning was raised. Absent on older backends. */
  kind?: AdapterWarningKind;
  /** Set when this warning describes a fallback rung. */
  step?: EngineFallbackStep | null;
  /** The newly installed version that failed its first real launch. */
  failed_version?: string | null;
  /** The version an automatic rollback restored. */
  restored_version?: string | null;
}

/** Result of checking the public GitHub release list for this app. */
export interface AppUpdateInfo {
  current_version: string;
  latest_version: string;
  available: boolean;
  tag: string;
  release_url: string;
  asset_name: string | null;
  published_at: string | null;
  notes: string;
  /** True only for an AppImage run with a verified https download. */
  can_install: boolean;
  message: string;
}

export interface AppUpdateProgress {
  phase: string;
  downloaded: number;
  total: number | null;
  percent: number | null;
  message: string;
}

export interface AppUpdateInstallResult {
  action: "installed" | "reverted" | "restored";
  installed_path: string;
  backup_path: string | null;
  cleanup_warning: string | null;
  message: string;
}

/** Event emitted when the tray menu asks the webview to flush and quit. */
export interface AppQuitRequestedEvent {
  source: "tray";
}

export interface AppUpdateBackup {
  file_name: string;
  kind: "backup" | "park";
  version: string;
  bytes: number;
  modified_ms: number | null;
  can_revert: boolean;
  can_restore: boolean;
}

export interface AppUpdateRemovedBackup {
  file_name: string;
  bytes: number;
}

export interface AppUpdateCleanupResult {
  removed: AppUpdateRemovedBackup[];
  kept: string[];
  freed_bytes: number;
}

export interface AppUpdateCleanupPreview {
  kept: string[];
  other_backup_count: number;
  parked_count: number;
  invalid_count: number;
}

export interface DesktopLauncherStatus {
  managed_path: string | null;
  stale_count: number;
  repaired_count: number;
  message: string;
}

export interface BinaryProgress {
  engine: EngineKind;
  phase: string;
  downloaded: number;
  total: number | null;
  percent: number | null;
  message: string;
}

export interface BinaryInstallResult {
  engine: EngineKind;
  installed_path: string;
  backup_path: string | null;
  version: string | null;
  message: string;
  rolled_back: boolean;
}

export interface ManagedBinaryProbe {
  engine: EngineKind;
  installed: boolean;
  path: string;
  version: string | null;
  build: number | null;
  message: string;
}

export type SetupStatus = "idle" | "running" | "ready" | "degraded" | "failed";
export type SetupComponentStatus =
  | "pending"
  | "present"
  | "installed"
  | "skipped"
  | "failed";

export interface SetupGpu {
  vendor: string;
  backend: string;
  name: string;
  cuda_version: string | null;
  integrated: boolean;
}

export interface SetupPlatform {
  os: string;
  arch: string;
  cpu_avx2: boolean;
  apple_silicon: boolean;
  gpus: SetupGpu[];
  preferred_backend: string;
}

export interface SetupRelease {
  repo: string;
  requested_tag: string;
  tag: string;
  asset: string;
  download_url: string;
  fallback: boolean;
}

export interface SetupBinary {
  name: string;
  status: SetupComponentStatus;
  path: string | null;
  version: string | null;
  source: string | null;
  message: string;
}

export interface SetupReport {
  status: SetupStatus;
  message: string;
  started_at_ms: number | null;
  finished_at_ms: number | null;
  platform: SetupPlatform | null;
  cache_dir: string | null;
  llama_release: SetupRelease | null;
  janas_release: SetupRelease | null;
  binaries: SetupBinary[];
  warnings: string[];
  /** Channel used for this run: the tested baseline or upstream latest. */
  llama_update_channel: LlamaUpdateChannel;
  /** True when a remote compat.json was fetched and applied. */
  compat_applied: boolean;
  /** Tag the manifest recommends instead of the built-in baseline. */
  compat_recommended_tag: string | null;
  /** Tags compat.json marks as broken. */
  blocked_llama_tags: string[];
  /** Broken tags resolution actually skipped this run. */
  skipped_llama_tags: string[];
  /** The tag the baseline channel asked for. */
  llama_baseline_tag: string;
  /** Highest llama.cpp build whose Vulkan KV offload is trusted. */
  vulkan_kv_offload_limit: number | null;
}

export type AgentSandboxMode = "off" | "workspace" | "strict";

export interface SandboxStatus {
  available: boolean;
  backend: string;
  version: string | null;
  reason: string;
}

export type GpuDoctorStatus = "ok" | "warn" | "fail" | "info";

export interface GpuDoctorCheck {
  id: string;
  label: string;
  status: GpuDoctorStatus;
  detail: string;
  fix: string | null;
}

export interface GpuDoctorReport {
  generated_at_ms: number;
  overall: GpuDoctorStatus;
  summary: string;
  hardware: HardwareProfile;
  gpus: SetupGpu[];
  preferred_backend: string;
  installed_asset: string | null;
  installed_backend: string;
  active_engine: ActiveEngineInfo | null;
  checks: GpuDoctorCheck[];
}

export interface ImportableModel {
  id: string;
  source: string;
  name: string;
  source_path: string;
  size_bytes: number;
  files: number;
  split: boolean;
  has_projector: boolean;
  already_imported: boolean;
}

export interface ImportScan {
  candidates: ImportableModel[];
  warnings: string[];
  sources: string[];
}

export interface ImportProgress {
  id: string;
  name: string;
  phase: "importing" | "done" | string;
  file: string;
  current_bytes: number;
  total_bytes: number;
  percent: number | null;
  message: string;
}

export interface ImportedModel {
  id: string;
  name: string;
  path: string;
  size_bytes: number;
  source: string;
  method: "hardlink" | "copy" | string;
}

export interface ImportFailure {
  id: string;
  name: string;
  message: string;
}

export interface ImportResult {
  imported: ImportedModel[];
  skipped: string[];
  failed: ImportFailure[];
}

/**
 * Sampling values a model profile adds on top of the global sampling. A key
 * that is absent means the global value stays in use.
 */
export interface SamplingOverrides {
  temperature?: number;
  topP?: number;
  topK?: number;
  minP?: number;
  repeatPenalty?: number;
  /** `null` means Unlimited, which is an override too. */
  maxTokens?: number | null;
}

/**
 * One model's remembered settings. A null field means the profile has no
 * opinion and the launch keeps the global value.
 */
export interface ModelProfile {
  /** Canonical file path when the model exists on disk. */
  model_path: string;
  /** Milliseconds since the Unix epoch. */
  updated_at: number;
  preferred_engine: EngineKind | null;
  /** llama.cpp --n-gpu-layers: "auto" or a layer count. */
  n_gpu_layers: string | null;
  /** llama.cpp --ctx-size. Janas keeps janas_ctx. */
  ctx_size: number | null;
  /** Concurrent batching slots (--parallel); null keeps the global value. */
  parallel_slots: number | null;
  flash_attn: string | null;
  cache_type_k: string | null;
  cache_type_v: string | null;
  direct_cpu_moe: boolean | null;
  max_cpu_moe_threads: number | null;
  extra_llama_args: string | null;
  janas_ctx: number | null;
  janas_attn: string | null;
  janas_kv: string | null;
  /** Informational: Janas streams experts from disk by design. */
  janas_ssd_streaming: boolean | null;
  /** Janas --cache in GiB; null keeps the global value. 0 lets the engine choose. */
  janas_cache_gib: number | null;
  janas_extra_args: string | null;
  /** Sampling overrides; null keeps the current slider value. */
  temperature: number | null;
  top_p: number | null;
  top_k: number | null;
  repeat_penalty: number | null;
  min_p: number | null;
  /** 0 is an explicit Unlimited reply; null keeps the global max reply. */
  max_tokens: number | null;
  /** Some("") clears a bound companion. */
  mmproj_path: string | null;
  draft_model_path: string | null;
  lora_adapters: LoraAttachment[] | null;
}

/** The saved profile a new preset was forked from. */
export interface ModelPresetSource {
  /** The selected preset name, or null when Default was selected. */
  name: string | null;
  /** The source profile before edits, or null when Default had no base. */
  profile: ModelProfile | null;
}

/** The named presets for one model and the selected one. */
export interface ModelPresetState {
  names: string[];
  active: string | null;
}

/** A preset command's answer: the saved settings, the values now in effect,
 * and the fresh preset list, so the panel updates in one round trip. */
export interface ModelPresetResult {
  settings: AppSettings;
  profile: ModelProfile | null;
  names: string[];
  active: string | null;
}

export interface AppSettings {
  engine_path: string;
  converter_path: string;
  host: string;
  port: number;
  models_dir: string;
  model_path: string;
  extra_args: string;
  api_key: string;
  /** Optional Hugging Face token for gated or private repositories. */
  hf_token: string;
  /** --ctx: token window the server allocates. */
  ctx_size: number;
  /** Concurrent chat slots (--parallel) for local engines, 1..=8. */
  parallel_slots: number;
  /** --cache: GiB reserved for streamed experts; 0 is automatic. */
  cache_gib: number;
  /** --mtp / --no-mtp: "auto" | "off" | "file". */
  mtp_mode: "auto" | "off" | "file" | string;
  mtp_path: string;
  draft_path: string;
  prompt_on: string;
  reply_on: string;
  drafts_on: string;
  think: "auto" | "on" | "off" | string;
  npu_int8: boolean;
  engine_mode: string;
  /** JANAS_ATTN: auto, exact (float) or fast (16-bit query). */
  janas_attention: "auto" | "exact" | "fast" | string;
  /** JANAS_KV: auto, 8, 16, k8v4, fp16 or bf16. */
  janas_kv_cache: "auto" | "8" | "16" | "k8v4" | "fp16" | "bf16" | string;
  llama_model_path: string;
  llama_mmproj_path: string;
  /** llama.cpp only: GGUF LoRA adapters applied to the main model. */
  llama_loras: LoraAttachment[];
  /** llama.cpp: --spec-type draft-mtp / none, or auto to keep the build's default. */
  llama_mtp_mode: "auto" | "off" | "mtp" | string;
  /** llama.cpp: optional MTP head GGUF, used as the speculative draft model. */
  llama_mtp_path: string;
  /** llama.cpp: --spec-draft-model, a smaller same-family GGUF. */
  llama_draft_path: string;
  /** llama.cpp: --spec-draft-n-max (legacy --draft-max), tokens per step. */
  llama_draft_max: number;
  /** llama.cpp: --spec-draft-n-min (legacy --draft-min), shortest draft run. */
  llama_draft_min: number;
  /** llama.cpp: --spec-draft-p-min, the minimum draft probability kept. */
  llama_draft_p_min: number;
  /** llama.cpp: where the draft runs: auto, cpu (--spec-draft-device none) or gpu. */
  llama_drafts_on: "auto" | "cpu" | "gpu" | string;
  llama_port: number;
  llama_gpu_layers: number;
  llama_ctx_size: number;
  llama_flash_attn: "auto" | "on" | "off" | string;
  llama_kv_cache_k: string;
  llama_kv_cache_v: string;
  /** llama.cpp only: execute MoE cache misses on host CPU experts. */
  llama_direct_cpu_moe: boolean;
  /** llama.cpp only: max CPU threads for direct MoE compute; 0 = default. */
  llama_cpu_threads: number;
  llama_extra_args: string;
  /** Which llama.cpp release automatic setup installs. */
  llama_update_channel: LlamaUpdateChannel;
  /** Optional OS-level isolation for the agent's shell tool. */
  agent_sandbox_mode: AgentSandboxMode;
  /** Agent: max new files created with write_file per run; 0 disables. */
  max_new_files_per_run: number;
  /** Agent: max write_file + edit_file mutations per run; 0 disables. */
  max_mutations_per_run: number;
  /** Agent: abort after one run_command creates more net new files; 0 disables. */
  shell_new_file_spike_limit: number;
  /** Agent: require read_file before editing or overwriting an existing file. */
  strict_read_before_edit: boolean;
  /** Agent: warn when an edit leaves a tree-sitter syntax error. */
  post_edit_syntax_check: boolean;
  /** Janas: --cache-dir (or JANAS_CACHE_DIR); empty keeps its own default. */
  janas_cache_dir: string;
  top_k: number;
  /** Saved main + projector + draft bundles. */
  model_bundles: ModelBundle[];
  /** The bundle the user last activated. */
  active_bundle_id: string;
  /** Per-model settings profiles, keyed by canonical model file path. */
  model_profiles: Record<string, ModelProfile>;
  /** Baseline for new models and "Reset to Defaults"; null uses built-ins. */
  default_profile: ModelProfile | null;
  /** Curated whisper.cpp model id used for local voice input. */
  whisper_model: string;
  /** whisper-cli -l value: "auto" or a language code such as "en". */
  whisper_language: string;
  /** Show the microphone button in the chat composer. */
  voice_input_enabled: boolean;
  /** "toggle" (click to start/stop) or "hold" (push-to-talk). */
  voice_activation: "toggle" | "hold" | string;
  /** Send a finished transcript immediately instead of inserting it. */
  voice_auto_send: boolean;
  /** Drop annotations such as [BLANK_AUDIO] or (music). */
  voice_strip_non_speech: boolean;
  /** Run the local OpenAI-compatible gateway. */
  gateway_enabled: boolean;
  /** Allow other computers on the local network to reach the gateway. */
  gateway_expose_lan: boolean;
  /** Gateway port; defaults to 11435. */
  gateway_port: number;
  /** Let a request's `model` switch the loaded engine and model. */
  gateway_auto_switch_models: boolean;
  /** Add Memory Bank facts to external gateway requests. */
  gateway_inject_memory: boolean;
  /** Document Vault collections injected into external gateway requests. */
  gateway_default_rag_collections: string[];
  /** Saved Remote Link endpoints. */
  remote_profiles: RemoteProfile[];
  /** Selected Remote Link profile id. */
  active_remote_profile_id: string | null;
  /** Reconnect the selected Remote Link on app startup. */
  auto_connect_remote_on_startup: boolean;
}

/** State of the local OpenAI-compatible gateway. */
export interface GatewayStatus {
  running: boolean;
  /** Origin of the server, for example http://127.0.0.1:11435. */
  url: string;
  /** OpenAI base URL external clients paste into their configuration. */
  api_base: string;
  port: number;
  /** True when the server accepts connections from other machines. */
  exposed_on_lan: boolean;
  /** False when the LAN IP lookup failed and the URL is a placeholder. */
  lan_address_known: boolean;
  active_engine: EngineKind | null;
  active_model: string | null;
  request_count: number;
  last_error: string | null;
  /** Non-fatal warning about the last request's context enrichment. */
  last_context_warning: string | null;
  started_at_ms: number | null;
}

export interface WhisperModelStatus {
  id: string;
  file_name: string;
  label: string;
  size_bytes: number;
  ram_mb: number;
  multilingual: boolean;
  note: string;
  installed: boolean;
  path: string;
}

export interface WhisperStatus {
  installed: boolean;
  binary_path: string;
  library_path: string;
  version: string | null;
  models_dir: string;
  models: WhisperModelStatus[];
  selected_model: string;
  active_model: string | null;
  language: string;
  voice_enabled: boolean;
  message: string;
}

export interface WhisperInstallResult {
  installed_path: string;
  version: string | null;
  release_tag: string;
  asset_name: string;
  message: string;
}

export interface WhisperModelDownload {
  model_id: string;
  path: string;
  size_bytes: number;
  sha256: string;
  message: string;
}

export interface WhisperProgress {
  phase: string;
  model: string | null;
  downloaded: number;
  total: number | null;
  percent: number | null;
  message: string;
}

export interface TranscriptionResult {
  text: string;
  /** Wall-clock time spent decoding and running whisper-cli. */
  duration_ms: number;
  model_used: string;
  /** Approximate duration of the normalised audio, when known. */
  audio_ms: number;
}

export interface BinaryProbe {
  ok: boolean;
  resolved_path: string | null;
  version: string | null;
  message: string;
}

export interface LocalModel {
  name: string;
  path: string;
  size_bytes: number;
}

export interface GgufModelInfo {
  path: string;
  architecture: string | null;
  layer_count: number | null;
  sliding_window: boolean;
  hybrid_attention: boolean;
  /** `<architecture>.expert_count`, when the model is MoE. */
  expert_count: number | null;
  /** `<architecture>.expert_used_count`: the experts chosen per token. */
  expert_used_count: number | null;
  /** The header declares experts or the tensor table has expert weights. */
  moe: boolean;
}

export interface ChatUsage {
  prompt_tokens?: number;
  completion_tokens?: number;
  total_tokens?: number;
  janas?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface Citation {
  title: string;
  url: string;
  snippet?: string;
}

/**
 * A chunk returned by the local document vault. `citation` is the bare tag
 * ("D1"); replies reference it as `[D1]`, the same shape the web pipeline uses
 * for `[S1]`.
 */
export interface RagChunk {
  chunk_id: string;
  collection_id: string;
  collection_name: string;
  /** Absolute path on this machine. */
  file_path: string;
  relative_path: string;
  start_line: number;
  end_line: number;
  content: string;
  heading: string;
  token_estimate: number;
  score: number;
  lexical_score: number;
  semantic_score: number;
  /** Bare tag (`D1`); prompts and pills add the surrounding brackets. */
  citation: string;
}

export interface RagQueryResult {
  chunks: RagChunk[];
  tokens_used: number;
  budget_tokens: number;
  candidates: number;
  elapsed_ms: number;
  collections: string[];
  note: string | null;
}

/** Emitted for the turn currently streaming, keyed by the assistant message id. */
export interface RagSourcesEvent {
  chat_id: string;
  request_id: string;
  chunks: RagChunk[];
  tokens_used: number;
  collections: string[];
}

export interface KnowledgeCollection {
  id: string;
  name: string;
  description: string;
  source_paths: string[];
  file_count: number;
  chunk_count: number;
  token_count: number;
  byte_count: number;
  created_at: number;
  updated_at: number;
}

export interface IndexedKnowledgeFile {
  path: string;
  relative_path: string;
  bytes: number;
  modified_ms: number;
  sha256: string;
  chunks: number;
  tokens: number;
  indexed_at: number;
  /** Present for a readable file that produced no text, such as a scanned PDF. */
  skipped_reason?: string | null;
}

export interface KnowledgeCollectionDetail {
  collection: KnowledgeCollection;
  files: IndexedKnowledgeFile[];
}

export interface RagIndexProgress {
  collection_id: string;
  phase: "scanning" | "indexing" | "writing" | "done" | "cancelled" | "error" | string;
  files_total: number;
  files_done: number;
  chunks_done: number;
  current_file: string;
  percent: number;
  message: string;
}

export interface RagIndexSummary {
  collection: KnowledgeCollection;
  files_indexed: number;
  files_unchanged: number;
  files_removed: number;
  chunks: number;
  tokens: number;
  cancelled: boolean;
  warnings: string[];
}

export interface MemoryFact {
  id: string;
  text: string;
  created_at: number;
  source: string;
}

/**
 * Where a pinned/evicted context item came from. The id carries the same
 * prefix (`file:`, `rag:`, `message:`, …) so a session can be normalized
 * without a lookup table.
 */
export type ContextItemKind =
  | "file"
  | "rag"
  | "web"
  | "memory"
  | "message"
  | "mcp";

/**
 * One context item the user explicitly pinned. Pinned items are never dropped
 * or truncated by the context budget, and are preserved intact by agent
 * auto-compaction.
 */
export interface PinnedContextItem {
  /** Stable id: `file:src/main.rs`, `rag:<chunk>`, `message:<id>`, `memory:<id>`. */
  id: string;
  kind: ContextItemKind;
  label: string;
  /** Conservative token estimate captured when the item was pinned. */
  tokens: number;
  added_at: number;
}

export interface ChatImageMeta {
  width?: number;
  height?: number;
  original_width?: number;
  original_height?: number;
  bytes?: number;
  original_bytes?: number;
  mime?: string;
  /** Present when the image is a rendered PDF page. */
  source?: { kind: "pdf"; file_name: string; page: number } | null;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  reasoning: string;
  created_at: number;
  citations?: Citation[];
  images?: Array<ChatImageMeta & {
    name: string;
    /** Present on freshly attached images; absent after a reload. */
    data_url?: string;
    /** Session-relative reference to an image stored on disk. */
    asset?: string;
    tokens: number;
  }>;
  /** Structured agent trace. Absent on legacy chats and normal replies. */
  agentTrace?: AgentTrace | null;
  /** Document chunks retrieved for this reply, so `[D1]` pills survive reload. */
  rag_sources?: RagChunk[];
  /** Parent in the conversation tree. Null/undefined marks a root message. */
  parent_id?: string | null;
  /** The child that was active when this message was last on the main path. */
  active_child_id?: string | null;
}

export interface ChatDraftImage extends ChatImageMeta {
  name: string;
  data_url?: string;
  asset?: string;
  tokens: number;
}

export interface PdfInfo {
  page_count: number;
  title: string | null;
  renderer_available: boolean;
}

export interface PdfPageImage {
  page: number;
  data_url: string;
  width: number;
  height: number;
  bytes: number;
  dpi: number;
}

export interface StagedPdf {
  path: string;
  name: string;
}

export interface LocalAttachment {
  name: string;
  data_url: string;
}

export interface ChatDraft {
  text: string;
  images: ChatDraftImage[];
  updated_at: number;
}

export interface ChatSession {
  id: string;
  schema_version?: number;
  title: string;
  created_at: number;
  updated_at: number;
  /** Pinned chats stay at the top of the rail. */
  pinned?: boolean;
  messages: ChatMessage[];
  /** Inactive branches preserved by an edit or regenerate. */
  archived_messages?: ChatMessage[];
  /** Composer text and pending images, persisted per chat. */
  draft?: ChatDraft;
  /** Project bundle attached to this chat, not the whole window. */
  project?: ProjectIngest;
  /** Per-chat agent sandbox override; falls back to the global preference. */
  workspace_root?: string;
  /** MCP servers this chat may use; undefined means all enabled, [] none. */
  mcp_server_ids?: string[];
  /** Server names captured with the scope, used to remap re-created servers. */
  mcp_server_names?: Record<string, string>;
  /** Per-chat instructions; undefined falls back to the saved default. */
  system_prompt?: string;
  /** Knowledge collections this chat may query; undefined or [] means none. */
  attached_collection_ids?: string[];
  /** Per-chat retrieval tuning. */
  rag_top_k?: number;
  rag_max_tokens?: number;
  /** Context items the user pinned for this chat. */
  pinned_context?: PinnedContextItem[];
  /**
   * Context items dropped from the prompt but kept in the transcript. Message
   * entries use `message:<id>`; files, RAG chunks and memories use their own
   * prefixed ids.
   */
  evicted_context_ids?: string[];
}

export interface ChatOutboundMessage {
  role: "user" | "assistant";
  content: string;
  /** The user pinned this turn; budget trimming must not drop it. */
  pinned?: boolean;
}

export interface ChatRequestPayload {
  chat_id: string;
  request_id: string;
  messages: ChatOutboundMessage[];
  system_prompt: string | null;
  temperature: number;
  top_p: number;
  top_k: number;
  min_p: number | null;
  repeat_penalty: number | null;
  structured: boolean;
  thinking: boolean | null;
  images: string[];
  max_tokens: number | null;
  /** Pinned project/memory context, appended to the system prompt. */
  pinned_context?: string | null;
  mcp_servers: McpServerInput[];
  rag_collections: string[];
  rag_top_k: number;
  rag_max_tokens: number;
  /** Chunk ids the user evicted; retrieval drops them before the prompt. */
  rag_excluded_chunks?: string[];
  /** MCP server names whose tool schemas must survive a tight budget. */
  pinned_mcp_servers?: string[];
}

export interface ChatDelta {
  chat_id: string;
  request_id: string;
  delta: string;
  reasoning: string;
}

export interface ChatDone {
  chat_id: string;
  request_id: string;
  finish_reason: string;
  usage: ChatUsage | null;
  elapsed_ms: number;
  first_token_ms: number | null;
  cancelled: boolean;
}

export interface ChatErrorEvent {
  chat_id: string;
  request_id: string;
  message: string;
}

export interface ChatNotice {
  chat_id: string;
  request_id: string;
  message: string;
  /** "error" renders in the banner; "info" is a non-failing progress line. */
  level?: "error" | "info" | string;
}

/** Per-chat streaming state, keyed by chat id in the chat controller. */
export interface ChatStreamState {
  chatId: string;
  requestId: string | null;
  mode: "chat" | "agent";
  isStreaming: boolean;
  error: string | null;
  ragNotice: string | null;
  usage: ChatUsage | null;
  elapsedMs: number | null;
  firstTokenMs: number | null;
  finishReason: string | null;
  liveBytes: number;
  startedAtMs: number | null;
  toolApproval: ChatToolApproval | null;
  /** Latest received text delta for the current turn. */
  buffer: string;
  reasoningBuffer: string;
}

/** A paused MCP tool call that needs the user's decision before it runs. */
export interface ChatToolApproval {
  chat_id: string;
  request_id: string;
  call_id: string;
  server: string;
  tool: string;
  arguments: string;
  risk: string;
  reason: string;
}

export interface HfFile {
  path: string;
  size: number;
}

export interface HfQuant {
  quant: string;
  files: HfFile[];
  size_bytes: number;
  /** `gguf` for convertible weights, `jns` for a pre-converted Janas build. */
  format?: "gguf" | "jns" | string;
}

export interface HfMtpFile {
  path: string;
  size: number;
  quant: string;
  /** `gguf` or `jns`; only the selected main build's format is offered. */
  format?: string;
  recommended: boolean;
}

export interface HfMmprojFile {
  path: string;
  size: number;
  quant: string;
  /** `gguf` (llama.cpp mmproj) or `jns` (Janas .vision.jns). */
  format?: string;
  recommended: boolean;
}

export interface HfDraftHint {
  repo_id: string;
  size_label: string;
  reason: string;
}

/** A LoRA adapter build in a repository. It never runs on its own. */
export interface HfLoraFile {
  path: string;
  size: number;
  quant: string;
  recommended: boolean;
}

/** `base` weights only, `lora` adapters only, or both in one repository. */
export type HfRepoKind = "base" | "lora" | "mixed";

/** A repository split into main builds, projectors, MTP heads and adapters. */
export interface HfRepoBundles {
  repo: string;
  repo_kind: HfRepoKind;
  quants: HfQuant[];
  available_mmproj: HfMmprojFile[];
  recommended_mmproj: string | null;
  available_mtp: HfMtpFile[];
  recommended_mtp: string | null;
  /** LoRA adapter GGUFs, kept out of the base quantization list. */
  available_loras: HfLoraFile[];
  /** The base model named by `cardData.base_model` or a `base_model:*` tag. */
  base_model_hint: string | null;
  /** Local Library models that look compatible with the hint. */
  matching_local_bases: string[];
  draft_hint: HfDraftHint | null;
}

export interface HfModel {
  id: string;
  author: string;
  name: string;
  downloads: number;
  likes: number;
  pipeline_tag: string | null;
  tags: string[];
  parameters: number | null;
  last_modified: string | null;
  quants: HfQuant[];
  repo_kind: HfRepoKind;
  /** `cardData.base_model` or a `base_model:*` tag. */
  base_model_hint: string | null;
  /** `cardData.license`, or the `license:*` tag. */
  license: string | null;
  /** `cardData.language`, or the `language:*` tags. */
  languages: string[];
  /** `cardData.datasets`. */
  datasets: string[];
}

/** The readable part of a repository's model card, fetched on demand. */
export interface HfModelCard {
  repo: string;
  readme: string;
  /** The README was larger than the cap and is cut. */
  truncated: boolean;
}

export type HfFilterMode = "all" | "base" | "lora";

export interface SearchRequest {
  query: string;
  gguf_only: boolean;
  limit: number;
  /** `all`, `base` or `lora`. */
  filter_mode: HfFilterMode;
}

export interface DownloadFile {
  path: string;
  size: number;
}

export interface DownloadRequest {
  repo: string;
  files: DownloadFile[];
  /** Build a .jns copy with the Janas converter when the download finishes. */
  auto_compile?: boolean;
}

export interface DownloadStarted {
  id: string;
}

export type DownloadStatus =
  | "preparing"
  | "downloading"
  | "paused"
  | "complete"
  | "cancelled"
  | "error";

export interface DownloadProgress {
  id: string;
  repo: string;
  file: string;
  downloaded: number;
  total: number;
  percent: number | null;
  files_done: number;
  files_total: number;
  status: DownloadStatus;
  message: string;
  saved_path: string | null;
  /** A local base model that can use a downloaded LoRA adapter. */
  matching_base: string | null;
  /** A downloaded `.gguf` or native `.jns` detached MTP head. */
  mtp_head: string | null;
  /** The main `.gguf` or `.jns` that the head belongs to. */
  mtp_main: string | null;
  /** A downloaded Janas `.vision.jns` projector. */
  vision_projector?: string | null;
  /** The `.jns` main model that projector belongs to. */
  vision_main?: string | null;
}

export interface ConvertRequest {
  input: string;
  output: string;
  overwrite: boolean;
  /** `gguf2jns --panels` for ternary weights; null lets the file decide. */
  panels?: boolean | null;
  /** false passes `--no-mtp` and writes no MTP sidecar. */
  extract_mtp?: boolean | null;
  /** Remove the source .gguf after the .jns and MTP block verify. */
  delete_source?: boolean;
  /** Accept the pre-flight warnings and convert anyway. */
  acknowledge_warnings?: boolean;
}

export interface ConversionStarted {
  run_id: string;
  command: string;
  converter_path: string;
  output_path: string;
}

export interface ConverterLog {
  run_id: string;
  stream: "stdout" | "stderr" | "system" | string;
  line: string;
  timestamp_ms: number;
}

export interface ConverterProgress {
  run_id: string;
  percent: number | null;
}

export interface ConversionFinished {
  run_id: string;
  success: boolean;
  code: number | null;
  elapsed_ms: number;
  output_path: string;
  output_size: number;
  /** `<model>-mtp.jns`, when the converter wrote one. */
  mtp_path: string | null;
  mtp_size: number;
  deleted_source: boolean;
  warnings: string[];
  message: string;
  /** `model` for a main conversion, `head` for a detached MTP head. */
  kind: "model" | "head";
}

/** A detached MTP head to write beside a main model. */
export interface HeadConvertRequest {
  head: string;
  model: string;
  output: string;
  overwrite: boolean;
}

/** A downloaded head and its main GGUF; the backend converts the model first
 * when it has no `.jns` yet, then writes the sidecar. */
export interface HeadAfterDownloadRequest {
  head: string;
  main: string;
}

/** One valid detached head found beside a `.jns` model. */
export interface JnsMtpHead {
  path: string;
  file_name: string;
  size_bytes: number;
  kind: "block" | "gemma_assistant" | "jns";
}

/** The heads, sidecar name and current sidecar state for one `.jns` model. */
export interface JnsMtpInspection {
  main: string;
  sidecar: string;
  sidecar_exists: boolean;
  heads: JnsMtpHead[];
}

/** The sidecar written by copying a native `.jns` head. */
/** The result of removing one model's MTP sidecar and saved MTP settings. */
export interface MtpUnpairResult {
  sidecar_path: string;
  removed_sidecar: boolean;
  settings_cleared: boolean;
  warnings: string[];
}

/** What the conversion does with a bundled multi-token prediction block. */
export interface MtpPlan {
  expected: boolean;
  path: string | null;
  reason: string;
}

export interface PreflightReport {
  architecture: string | null;
  architecture_supported: boolean;
  quantization: string | null;
  engine_reads_quantization: boolean;
  mtp: MtpPlan;
  panels: boolean;
  config_shards: number;
  needed_bytes: number;
  free_bytes: number | null;
  warnings: string[];
  errors: string[];
  can_convert: boolean;
  needs_acknowledgement: boolean;
}

/** One `janas-get` catalog entry routed to a Hugging Face repository. */
export interface CatalogEntry {
  id: string;
  name: string;
  architecture: string;
  /** `jns` for a pre-converted build, `gguf` for weights that need gguf2jns. */
  format: "jns" | "gguf" | string;
  /** The repository this id downloads from. */
  repo: string;
  quant: string;
  mtp: "in file" | "sidecar" | "separate repo" | "none" | "unknown" | string;
  ram_gb: number;
  notes: string;
}

export interface CatalogView {
  entries: CatalogEntry[];
  cli_installed: boolean;
  /** Extra ids the installed `janas-get` knows. */
  cli_count: number;
  cli_error: string | null;
}

export interface CatalogListing {
  repo: string;
  quants: HfQuant[];
}

/** Everything the Engine Settings panel sends with a chat request, persisted
 * locally. Server-launch options live in AppSettings instead. */
export interface EnginePreferences {
  temperature: number;
  topP: number;
  /** llama.cpp / Janas top-k cut-off, sent with every request. */
  topK: number;
  minP: number;
  repeatPenalty: number;
  maxTokens: number | null;
  thinking: boolean;
  structuredOutput: boolean;
  /** How many previous turns are re-sent as context. */
  contextPrefetch: number;
  eviction: "lru" | "lfu";
  internet: boolean;
  /** Client-side downscale/compression preset for attached vision images. */
  imageCompression:
    | "balanced"
    | "token-saver"
    | "high-detail"
    | "original";
}

export interface WebPageResult {
  title: string;
  url: string;
  snippet: string;
  text: string;
  bytes: number;
}

export interface WebSearchResponse {
  query: string;
  provider: string;
  results: WebPageResult[];
  elapsed_ms: number;
  bytes: number;
  message: string;
}

export interface DeviceMetrics {
  present: boolean;
  name: string;
  utilization: number | null;
  memory_used: number | null;
  memory_total: number | null;
}

export interface Telemetry {
  pid: number | null;
  process_rss_bytes: number;
  process_cpu_percent: number;
  read_bytes_per_sec: number;
  read_ops_per_sec: number;
  model_bytes: number;
  model_name: string;
  resident_ratio: number;
  cores: number;
  mem_total_bytes: number;
  mem_available_bytes: number;
  gpu: DeviceMetrics;
  npu: DeviceMetrics;
  sampled_at_ms: number;
}

export interface StorageBenchmark {
  path: string;
  file_bytes: number;
  sequential_mb_s: number;
  random_read_iops: number;
  random_read_mb_s: number;
  average_latency_us: number;
  elapsed_ms: number;
  advice: string;
}

export interface ProjectIngest {
  root: string;
  name: string;
  files: number;
  bytes: number;
  tokens: number;
  tree: string;
  bundle: string;
  truncated: boolean;
}

export type GpuBackend = "cuda" | "rocm" | "vulkan" | "metal" | "none";

/** The machine the fit estimator measured, cached by the backend. */
export interface HardwareProfile {
  os: string;
  arch: string;
  cpu: string;
  cpu_avx2: boolean;
  ram_total_bytes: number;
  /** 0 when the platform does not expose free memory. */
  ram_available_bytes: number;
  gpu_backend: GpuBackend;
  gpu_name: string | null;
  vram_total_bytes: number;
  /** 0 when the driver publishes no used-bytes counter. */
  vram_free_bytes: number;
  /** Sequential MB/s from the last `benchmark_storage` run, if any. */
  storage_mb_s: number | null;
  detected_at_ms: number;
}

export type FitTier =
  | "fits_vram"
  | "ram_gpu_split"
  | "requires_ssd_streaming"
  | "tight_or_slow";

export interface ModelFitEstimate {
  tier: FitTier;
  /** Short badge text, e.g. "Fits VRAM". */
  label: string;
  /** The RAM/VRAM arithmetic behind the badge. */
  reason: string;
  file_size_bytes: number;
  kv_cache_bytes: number;
  runtime_overhead_bytes: number;
  total_needed_bytes: number;
  /** Layer count the estimate used, when the header was readable. */
  block_count: number | null;
  recommended_gpu_layers: number;
  recommended_ctx_size: number;
  uses_ssd_streaming: boolean;
}

export interface AutoTuneResult {
  settings: AppSettings;
  notice: string;
  /** True when the model needs janas-server instead of llama.cpp. */
  requires_engine_switch: boolean;
}

export interface LibraryModel {
  name: string;
  path: string;
  format: string;
  size_bytes: number;
  quant: string;
  architecture: string;
  parameters: string;
  publisher: string;
  repo: string | null;
  downloaded_at: string | null;
  thinking: boolean;
  tools: boolean;
  capabilities_source: string;
  duplicate: boolean;
  same_repo_count: number;
  /** VRAM/RAM verdict for this file on this machine. */
  fit: ModelFitEstimate;
  /** A LoRA adapter GGUF: badged, and never launchable as a base model. */
  lora: boolean;
  /** A vision projector (`--mmproj`), never a chat model. */
  mmproj: boolean;
  /** MoE GGUF from the header (or expert tensors): Auto-Tune enables Direct CPU MoE when it does not fit VRAM. */
  moe: boolean;
  /** `<architecture>.expert_count`: routed experts, when declared. */
  expert_count: number | null;
  /** `<architecture>.expert_used_count`: active experts per token. */
  expert_used_count: number | null;
  /** A `<model>-mtp.jns` companion. The Library hides it from the list. */
  mtp_sidecar: boolean;
  /** A downloaded detached MTP head (.gguf or .jns). Hidden from the list. */
  mtp_head: boolean;
  /** The saved engine settings still name this model's MTP sidecar. */
  mtp_configured: boolean;
  /** The sidecar beside this `.jns` main, when one exists. */
  mtp_sidecar_path: string | null;
}

export type ModelRole =
  | "main_llm"
  | "vision_main"
  | "mmproj"
  | "draft_candidate"
  | "lora_adapter";

/**
 * One GGUF LoRA adapter attached to a llama.cpp base model. The scale is the
 * `--lora-scaled` value: 0.0 to 2.0, default 1.0.
 */
export interface LoraAttachment {
  path: string;
  scale: number;
}

/** `AppliedLive` keeps the session; `RestartRequired` needs a new launch. */
export type LoraApplyResult = "AppliedLive" | "RestartRequired";

/** Header-only facts about one GGUF file. No tensor data is read. */
export interface GgufCompanionInfo {
  path: string;
  file_name: string;
  role: ModelRole;
  architecture: string | null;
  name: string | null;
  tokenizer_model: string | null;
  vocab_size: number | null;
  context_length: number | null;
  /** A projector's output width; must match the main model's hidden size. */
  projection_dim: number | null;
  /** Mixture-of-Experts from the header or expert tensors. */
  moe: boolean;
  /** `<architecture>.expert_count`: routed experts, when declared. */
  expert_count: number | null;
  /** `<architecture>.expert_used_count`: active experts per token. */
  expert_used_count: number | null;
  parameter_estimate: number | null;
  byte_size: number;
  quant: string;
  tensor_count: number;
  vision_tensor_count: number;
  vision_markers: string[];
  vision_family: string | null;
  /** `<architecture>.nextn_predict_layers`: built-in MTP heads, 0 when absent. */
  nextn_layers: number;
  /** A detached `mtp-*.gguf` beside this file that the launch pairs automatically. */
  mtp_head: string | null;
  /** `general.type`: `model` for weights, `adapter` for a LoRA. */
  general_type: string | null;
  /** `adapter.lora.alpha`, when the adapter declares one. */
  adapter_alpha: number | null;
}

export interface CompanionCandidate {
  path: string;
  file_name: string;
  architecture: string | null;
  vocab_size: number | null;
  quant: string;
  parameter_estimate: number | null;
  size_bytes: number;
  score: number;
  compatible: boolean;
  reasons: string[];
}

export interface VisionPairing {
  bound_path: string | null;
  recommended: CompanionCandidate | null;
  candidates: CompanionCandidate[];
  missing: boolean;
  message: string;
}

export interface DraftPairing {
  bound_path: string | null;
  recommended: CompanionCandidate | null;
  candidates: CompanionCandidate[];
  paired: boolean;
  message: string;
  combined_bytes: number;
}

export interface MtpPairing {
  bound_path: string | null;
  recommended: CompanionCandidate | null;
  candidates: CompanionCandidate[];
  message: string;
}

export interface LoraPairing {
  /** Adapters bound in settings for this main model, with their scale. */
  bound: LoraAttachment[];
  candidates: CompanionCandidate[];
  message: string;
  combined_bytes: number;
}

export interface CompanionCleanupItem {
  path: string;
  label: string;
  kind: "sidecar" | "head" | "projector" | string;
  size_bytes: number | null;
  exists: boolean;
  paired: boolean;
}

export interface CompanionPairing {
  /** `llama` for GGUF, `janas` for JNS. */
  engine?: "llama" | "janas" | string;
  main: GgufCompanionInfo;
  vision: VisionPairing;
  draft: DraftPairing;
  mtp: MtpPairing;
  lora: LoraPairing;
  combined_size_bytes: number;
  estimated_runtime_bytes: number;
  estimated_ram_bytes: number;
  estimated_vram_bytes: number;
  repo: string | null;
  active_bundle_id: string | null;
  cleanup?: CompanionCleanupItem[];
}

export interface LibraryCompanions {
  models: GgufCompanionInfo[];
  pairings: CompanionPairing[];
  warnings: string[];
}

export interface ModelBundle {
  id: string;
  name: string;
  main_model_path: string;
  mmproj_path: string;
  draft_model_path: string;
  /** A detached mtp-*.gguf; shares the speculative slot with the draft. */
  mtp_path: string;
  /** GGUF LoRA adapters applied to the main model, with their scales. */
  loras: LoraAttachment[];
  draft_max_tokens: number;
  draft_min_tokens: number;
  draft_p_min: number;
  created_at_ms: number;
  updated_at_ms: number;
}

export interface BundleCheck {
  ok: boolean;
  errors: string[];
  warnings: string[];
  main: GgufCompanionInfo | null;
  mmproj: GgufCompanionInfo | null;
  draft: GgufCompanionInfo | null;
  mtp: GgufCompanionInfo | null;
  loras: GgufCompanionInfo[];
  combined_size_bytes: number;
  estimated_runtime_bytes: number;
}

export interface ModelVerification {
  path: string;
  size_bytes: number;
  sha256: string;
  expected: string | null;
  ok: boolean;
  message: string;
}

export interface LibraryDisk {
  models_dir: string;
  total_bytes: number;
  free_bytes: number | null;
}

export interface ChatBackupInfo {
  id: string;
  title: string;
  updated_at: number;
  bytes: number;
}

export interface ChatStoreStats {
  sessions: number;
  session_bytes: number;
  asset_bytes: number;
  backups: number;
  backup_bytes: number;
}

export interface ChatImportSummary {
  imported: number;
  failed: number;
  errors: string[];
}

/** Backend-advertised sampling controls. Missing keys are treated as false. */
export type BackendCapabilities = Record<string, boolean>;

export interface McpServerConfig {
  id: string;
  name: string;
  command: string;
  args: string[];
  enabled: boolean;
  /** One KEY=VALUE per line. */
  env: string;
  cwd: string;
  /** Chat runs this server's tools without an approval card. Default false. */
  autoApprove?: boolean;
  /** Tools the last successful probe exposed. Absent until the server is probed. */
  toolCount?: number;
  /** Estimated tokens for this server's tool schemas, from the last probe. */
  toolSchemaTokens?: number;
}

export interface McpServerInput {
  name: string;
  command: string;
  args: string[];
  env: string;
  cwd: string;
  auto_approve: boolean;
  /** Explicit tool allow-list; absent exposes all tools. */
  allowed_tools?: string[] | null;
}

export interface McpTool {
  name: string;
  description: string;
}

export interface McpProbe {
  ok: boolean;
  server_name: string;
  server_version: string;
  tools: McpTool[];
  /** Estimated tokens these tool schemas add to every request. */
  tool_schema_tokens: number;
  log: string[];
  message: string;
  elapsed_ms: number;
}

export interface McpActivityEvent {
  server: string;
  tool: string;
  level: "info" | "error" | string;
  message: string;
}

// ---------------------------------------------------------------------------
// Scheduled Agent Wakeup Timers
// ---------------------------------------------------------------------------

export type ScheduleType = "interval" | "daily" | "once";
export type ScheduleLastStatus = "success" | "error" | "skipped" | null;

export interface ScheduleEngineConfig {
  engine: EngineKind;
  /** Main model path; empty uses the current settings model for the engine. */
  modelPath: string;
  /** Remote Link profile id when engine is "remote". */
  remoteProfileId?: string | null;
  /** Remote model id override; empty uses the profile default. */
  remoteModelId?: string | null;
  /** llama.cpp companions; include the settings value to override per task. */
  mmprojPath?: string | null;
  draftPath?: string | null;
  mtpPath?: string | null;
  draftMax?: number | null;
  contextSize?: number | null;
  temperature: number;
  topP: number;
  topK: number;
  minP?: number | null;
  repeatPenalty?: number | null;
  maxTokens?: number | null;
  thinking?: boolean | null;
  systemPrompt?: string;
  /** Unattended tool policy; mutating MCP tools are always skipped. */
  approvalPolicy?: AgentApprovalPolicy;
}

export interface ScheduleMcpScope {
  serverId: string;
  serverName: string;
  command: string;
  args: string[];
  env: string;
  cwd: string;
  /** Explicit tool allow-list. Empty exposes no tools from this server. */
  allowedTools: string[];
}

export interface ScheduledTask {
  id: string;
  name: string;
  enabled: boolean;
  scheduleType: ScheduleType;
  intervalMinutes: number;
  /** HH:MM in local time. */
  dailyTime: string;
  /** 0 = Sunday … 6 = Saturday. Empty means every day. */
  daysOfWeek: number[];
  /** Epoch milliseconds for a one-time schedule. */
  onceAt: number | null;
  runIfMissed: boolean;
  startingPrompt: string;
  engineConfig: ScheduleEngineConfig;
  workspaceId: string;
  mcpToolScopes: ScheduleMcpScope[];
  unloadAfterRun: boolean;
  maxAgentSteps: number;
  executionTimeoutSeconds: number;
  /** Optional cap override; null uses the tighter scheduled default (5). */
  maxNewFilesPerRun?: number | null;
  /** Optional shell spike limit override; null uses 10 for scheduled runs. */
  shellNewFileSpikeLimit?: number | null;
  lastRunAt: number | null;
  lastStatus: ScheduleLastStatus;
  lastError?: string | null;
  lastSessionId?: string | null;
  nextRunAt?: number | null;
  createdAt?: number;
  updatedAt?: number;
}

export interface ScheduleRunEvent {
  task_id: string;
  name: string;
  status: string;
  session_id: string | null;
  message: string;
  at: number;
}

// ---------------------------------------------------------------------------
// Agent mode
// ---------------------------------------------------------------------------

export type AgentApprovalPolicy = "destructive" | "all" | "auto";
export type AgentRisk =
  | "read_only"
  | "mutating"
  | "destructive"
  | "irreversible";
export type AgentRunStatus =
  | "running"
  | "completed"
  | "verification_failed"
  | "max_iterations"
  | "budget_exceeded"
  | "no_progress"
  | "aborted"
  | "error";

export type AgentStepStatus =
  | "running"
  | "awaiting_approval"
  | "succeeded"
  | "failed"
  | "rejected"
  | "blocked";

/**
 * Badge data for a delegating tool call: which sub-agent ran, how many inner
 * turns it used, and how it ended. Optional so traces saved before sub-agents
 * existed still load.
 */
export interface AgentSubAgentTrace {
  name?: string;
  iterations?: number;
  status?: "completed" | "iteration_limit" | "error" | "aborted" | string;
}

export interface AgentStep {
  id: string;
  iteration: number;
  thought: string;
  tool: string;
  arguments: string;
  risk: AgentRisk;
  status: AgentStepStatus;
  output: string | null;
  duration_ms: number | null;
  truncated: boolean;
  created_at: number;
  /** Present when this step delegated to a sub-agent. */
  subagent?: AgentSubAgentTrace | null;
}

export interface AgentCompaction {
  id: string;
  dropped_messages: number;
  estimated_tokens: number;
  context_window: number;
  summary: string;
  /** True when this compaction pinned a working-state block. */
  pinned?: boolean;
  /** Workspace-relative files listed in the pinned block. */
  pinned_files?: string[];
  /** Characters in the pinned block. */
  pinned_chars?: number;
  /** Full bounded compaction memory, kept for a manual handoff. */
  memory?: string;
  /** The compaction also refreshed `.MikroTitan/handoff.md`. */
  handoff_written?: boolean;
  created_at: number;
}

export interface AgentDiffPreview {
  path: string;
  diff: string;
  added: number;
  removed: number;
  truncated: boolean;
  error?: string | null;
}

export interface AgentPendingApproval {
  step_id: string;
  tool: string;
  arguments: string;
  risk: AgentRisk;
  reason: string;
  /** write_file/edit_file, which can be allowed for the rest of the run. */
  file_edit?: boolean;
  /** True when this shell command can be remembered for the workspace. */
  can_always_allow?: boolean;
  preview?: AgentDiffPreview | null;
  /** Canonical root pinned for this run. */
  workspace_root?: string;
}

export interface AgentChangedFile {
  /** Workspace-relative path. */
  path: string;
  kind: "created" | "modified" | "deleted" | string;
  restored: boolean;
}

export interface AgentTrace {
  run_id: string;
  status: AgentRunStatus;
  iterations: number;
  max_iterations: number;
  plan: string[];
  steps: AgentStep[];
  compactions: AgentCompaction[];
  pending: AgentPendingApproval | null;
  live_text: string;
  live_reasoning: string;
  notice: string | null;
  error: string | null;
  /** Why a budget or no-progress guardrail ended the run. */
  stop_reason: string | null;
  /** True while this app session still has the run's pre-images. */
  undo_available: boolean;
  /** True once this run's file changes have been reverted. */
  undone: boolean;
  undo_error: string | null;
  undo_summary: string | null;
  /** Per-file undo state and attempt history, newest attempt last. */
  undo_files: AgentUndoFile[];
  /** File summary for runs without a workspace checkpoint. */
  changes: AgentChangedFile[];
  /** Canonical workspace root pinned when this run started. */
  workspace_root: string;
  /** The stop or compaction refreshed `.MikroTitan/handoff.md`. */
  handoff_written?: boolean;
  started_at: number;
  finished_at: number | null;
}

/** Bounded resume checkpoint at `<workspace>/.MikroTitan/handoff.md`. */
export interface AgentHandoffInfo {
  content: string;
  /** ISO-8601 timestamp from the file's modification time. */
  updated_at: string;
  byte_size: number;
}

export interface AgentHandoffStepInput {
  tool: string;
  status: AgentStepStatus;
  output?: string | null;
}

/** The bounded slice of a finished trace the handoff writer accepts. */
export interface AgentHandoffTraceInput {
  status: AgentRunStatus;
  stop_reason: string | null;
  plan: string[];
  steps: AgentHandoffStepInput[];
  /** Every changed workspace-relative path, already deduplicated. */
  files: string[];
}

export interface AgentHandoffWriteRequest {
  chat_id: string;
  workspace_path: string;
  goal: string;
  /** Latest compaction memory, reused as settled decisions. */
  memory: string;
  trace: AgentHandoffTraceInput;
}

/** Persisted per machine, next to the sampling preferences. */
export interface AgentPreferences {
  enabled: boolean;
  /** Hard stop for the agent loop. `0` means unlimited (∞). */
  maxIterations: number;
  /** Wall-clock guard for a run, in minutes. `0` disables it. */
  runtimeBudgetMinutes: number;
  /** Estimated cumulative token guard. `0` disables it. */
  tokenBudget: number;
  approvalPolicy: AgentApprovalPolicy;
  workspaceRoot: string;
  planningStep: boolean;
  autoCompact: boolean;
  compactionThreshold: number;
  /** Runs after file edits before the agent may finish; empty disables it. */
  verifyCommand: string;
}

export interface AgentRunRequest {
  run_id: string;
  conversation_id: string;
  goal: string;
  history: ChatOutboundMessage[];
  system_prompt: string | null;
  temperature: number;
  top_p: number;
  top_k: number;
  min_p: number;
  repeat_penalty: number;
  thinking: boolean | null;
  max_tokens: number | null;
  max_iterations: number;
  runtime_budget_secs: number;
  token_budget: number;
  approval_policy: AgentApprovalPolicy;
  workspace_root: string;
  planning_step: boolean;
  auto_compact: boolean;
  compaction_threshold: number;
  web_search: boolean;
  verify_command: string;
  mcp_servers: McpServerInput[];
  rag_collections: string[];
  rag_top_k: number;
  rag_max_tokens: number;
  max_new_files_per_run?: number;
  max_mutations_per_run?: number;
  shell_new_file_spike_limit?: number;
  strict_read_before_edit?: boolean;
  post_edit_syntax_check?: boolean;
}

export interface AgentApprovalReply {
  run_id: string;
  step_id: string;
  decision: "approve" | "reject" | "abort";
  feedback: string;
  /** Only meaningful with "approve"; never applies to shell or MCP tools. */
  allow_file_edits?: boolean;
  /** Remember this shell command for the current workspace. */
  always_allow?: boolean;
}

export interface AgentPlanEvent {
  run_id: string;
  conversation_id: string;
  plan: string[];
}

export interface AgentThoughtEvent {
  run_id: string;
  conversation_id: string;
  iteration: number;
  delta: string;
  reasoning: string;
}

export interface AgentToolStartEvent {
  run_id: string;
  conversation_id: string;
  step_id: string;
  iteration: number;
  tool: string;
  arguments: string;
  risk: AgentRisk;
  requires_approval: boolean;
}

export interface AgentApprovalEvent {
  run_id: string;
  conversation_id: string;
  step_id: string;
  tool: string;
  arguments: string;
  risk: AgentRisk;
  reason: string;
  file_edit: boolean;
  can_always_allow?: boolean;
  preview?: AgentDiffPreview | null;
  workspace_root?: string | null;
}

/** A saved system prompt that can be applied to a chat. */
export interface Persona {
  id: string;
  name: string;
  prompt: string;
}

export type AgentUndoState =
  | "pending"
  | "restored"
  | "skipped"
  | "failed"
  | "kept";

export interface AgentUndoAttempt {
  action: "restore" | "keep";
  state: AgentUndoState;
  reason: string | null;
  at: number;
}

export interface AgentUndoFile {
  path: string;
  /** `created`, `modified` or `deleted`, for the run-change summary. */
  kind: "created" | "modified" | "deleted" | string;
  state: AgentUndoState;
  reason: string | null;
  attempts: number;
  history: AgentUndoAttempt[];
}

export interface AgentUndoResult {
  restored: number;
  deleted: number;
  files: AgentUndoFile[];
  pending: number;
  complete: boolean;
  incomplete: boolean;
}

export interface AgentToolResultEvent {
  run_id: string;
  conversation_id: string;
  step_id: string;
  tool: string;
  ok: boolean;
  output: string;
  duration_ms: number;
  truncated: boolean;
  blocked: boolean;
  rejected: boolean;
  /** Present when the tool delegated to a sub-agent. */
  subagent?: AgentSubAgentTrace | null;
}

export interface AgentCompactEvent {
  run_id: string;
  conversation_id: string;
  dropped_messages: number;
  estimated_tokens: number;
  context_window: number;
  summary: string;
  pinned?: boolean;
  pinned_files?: string[];
  pinned_chars?: number;
  /** Full compaction memory; `summary` stays clipped for display. */
  memory?: string;
  handoff_written?: boolean;
}

export interface AgentDoneEvent {
  run_id: string;
  conversation_id: string;
  status: AgentRunStatus;
  iterations: number;
  elapsed_ms: number;
  /** Present when a guardrail stopped the run. */
  stop_reason?: string | null;
  final_content: string;
  changed_files: number;
  /** Present for runs without a workspace checkpoint. */
  changes: AgentChangedFile[];
  workspace_root?: string | null;
  /** Chunks returned by `search_knowledge_base` during the run. */
  rag_sources?: RagChunk[];
  /** The stop also refreshed `.MikroTitan/handoff.md`. */
  handoff_written?: boolean;
}

export interface AgentErrorEvent {
  run_id: string;
  conversation_id: string;
  message: string;
}

export interface AgentNoticeEvent {
  run_id: string;
  conversation_id: string;
  message: string;
}

export interface GitFileChange {
  /** Repository-relative path with forward slashes. */
  path: string;
  /** Porcelain status code: M, A, D, R, C, T or U. */
  status: string;
  /** The previous path of a rename or copy. */
  original_path: string | null;
}

export interface GitCommitSummary {
  hash: string;
  subject: string;
  author: string;
  /** Git's own relative wording, e.g. "2 hours ago". */
  relative_date: string;
}

export interface GitStatusReport {
  git_available: boolean;
  is_repo: boolean;
  branch: string | null;
  ahead: number;
  behind: number;
  staged: GitFileChange[];
  unstaged: GitFileChange[];
  untracked: string[];
  last_commit: GitCommitSummary | null;
  /** The pinned workspace is below the repository root, so a commit covers
   * files outside it. */
  is_subfolder: boolean;
}

export interface GitReviewDiff {
  staged: string;
  unstaged: string;
  untracked: string;
  /** Untracked files the backend could not read. */
  skipped: number;
}

export interface GitBranchList {
  /** HEAD is on a commit, not a branch. */
  detached: boolean;
  branches: string[];
}

// ---------------------------------------------------------------------------
// Tree-sitter symbol index
// ---------------------------------------------------------------------------

export type SymbolKind =
  | "function"
  | "method"
  | "struct"
  | "class"
  | "enum"
  | "trait"
  | "interface"
  | "type_alias"
  | "constant"
  | "module";

export interface SymbolEntry {
  name: string;
  qualified_name: string;
  kind: SymbolKind;
  /** Workspace-relative path with forward slashes. */
  file_path: string;
  /** 1-based first line of the definition. */
  start_line: number;
  /** 1-based last line of the definition. */
  end_line: number;
  /** Single-line declaration header, never the body. */
  signature: string;
  doc_comment: string | null;
}

export interface SymbolIndexStats {
  workspace_root: string;
  files_total: number;
  files_indexed: number;
  files_unchanged: number;
  files_removed: number;
  symbol_count: number;
  elapsed_ms: number;
  from_cache: boolean;
}

export interface SymbolIndexProgress {
  workspace_root: string;
  indexed_files: number;
  total_files: number;
  symbol_count: number;
  phase: "scanning" | "indexing" | "writing" | "done" | string;
}
