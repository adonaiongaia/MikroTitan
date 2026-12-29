use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{OnceLock, RwLock},
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};
use tauri::State;

use crate::{
    engines::{remote, EngineKind},
    error::{AppError, AppResult},
};

/// `llama_gpu_layers` value that asks the launch adapter to fit the offload to
/// this machine instead of pinning a layer count. It is the default because an
/// explicit `--n-gpu-layers` value also switches off llama.cpp's own `--fit`
/// pass, which is what leaves a capable GPU idle on a fresh install.
pub const AUTO_GPU_LAYERS: i32 = -1;
/// Schema revision for one-time settings rewrites. A file written before the
/// field existed deserializes to 0, which is what `migrate` acts on.
pub const SETTINGS_REVISION: u32 = 2;
/// Hard upper bound on concurrent chat slots per engine launch.
pub const MAX_PARALLEL_SLOTS: u32 = 8;

// ---------------------------------------------------------------------------
// Per-model settings profiles
// ---------------------------------------------------------------------------

/// One model's remembered settings. Every field is optional: `None` means the
/// profile has no opinion, so the launch keeps the global value. That is also
/// what lets a profile written by an older build grow new fields without a
/// rewrite.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelProfile {
    /// Canonical file path when the model exists on disk; the profile key is
    /// built from it. A moved model is matched by file name as a fallback.
    pub model_path: String,
    /// Milliseconds since the Unix epoch, for the "last updated" tooltip.
    pub updated_at: u64,
    /// The engine this model was last used with.
    pub preferred_engine: Option<EngineKind>,
    /// llama.cpp `--n-gpu-layers`: "auto" or a layer count.
    pub n_gpu_layers: Option<String>,
    /// llama.cpp `--ctx-size`. Janas keeps its own `janas_ctx` below.
    pub ctx_size: Option<u32>,
    /// llama.cpp `--flash-attn`: auto, on or off.
    pub flash_attn: Option<String>,
    /// llama.cpp `--cache-type-k`.
    pub cache_type_k: Option<String>,
    /// llama.cpp `--cache-type-v`.
    pub cache_type_v: Option<String>,
    /// llama.cpp only: MoE cache misses run on host experts.
    pub direct_cpu_moe: Option<bool>,
    /// llama.cpp only: CPU threads for direct MoE compute; 0 keeps the default.
    pub max_cpu_moe_threads: Option<u32>,
    /// Concurrent chat slots passed to the engine as `--parallel N`.
    /// `None` keeps the global value.
    pub parallel_slots: Option<u32>,
    /// llama.cpp only: additional llama-server flags.
    pub extra_llama_args: Option<String>,
    /// Janas `--ctx`.
    pub janas_ctx: Option<u32>,
    /// `JANAS_ATTN`: auto, exact or fast.
    pub janas_attn: Option<String>,
    /// `JANAS_KV`: auto, 8, 16, k8v4, fp16 or bf16.
    pub janas_kv: Option<String>,
    /// Informational: Janas streams experts from disk by design. The flag is
    /// kept so the UI can show the model's last streaming choice, and it never
    /// rewrites `cache_gib`.
    pub janas_ssd_streaming: Option<bool>,
    /// Janas `--cache`: GiB reserved for streamed experts. `None` keeps the
    /// global value; 0 lets the engine choose from free memory.
    pub janas_cache_gib: Option<f32>,
    /// Janas only: additional janas-server arguments.
    pub janas_extra_args: Option<String>,
    /// Sampling overrides. The chat panel owns these values; the backend stores
    /// them so they follow the model.
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub repeat_penalty: Option<f32>,
    pub min_p: Option<f32>,
    /// `None` keeps the global max reply. `Some(0)` is an explicit Unlimited
    /// reply and must keep its own meaning, so it is not clamped away.
    pub max_tokens: Option<u32>,
    /// A vision projector bound to this model. `Some("")` clears the binding.
    pub mmproj_path: Option<String>,
    /// A speculative draft model bound to this model.
    pub draft_model_path: Option<String>,
    /// GGUF LoRA adapters bound to this model, with their scales.
    pub lora_adapters: Option<Vec<crate::companions::LoraAttachment>>,
}

/// One named variation of a model's settings, for example "fast" or "long
/// context". It stores the same fields as a profile, so selecting it applies
/// engine values and sampling in one step.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelPreset {
    pub name: String,
    pub profile: ModelProfile,
}

/// One saved Remote Link endpoint. The API key lives in `settings.json`
/// (owner-only permissions) and is never logged or placed in an error message.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RemoteProfile {
    pub id: String,
    pub name: String,
    pub base_url: String,
    pub api_key: Option<String>,
    pub default_model: Option<String>,
    pub context_window_override: Option<u32>,
    /// Accept a self-signed certificate on a LAN endpoint. Off by default.
    pub tls_insecure_skip_verify: bool,
    pub custom_headers: Option<HashMap<String, String>>,
}

impl std::fmt::Debug for RemoteProfile {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RemoteProfile")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("base_url", &self.base_url)
            .field(
                "api_key",
                &self
                    .api_key
                    .as_ref()
                    .map(|value| if value.is_empty() { "" } else { "<redacted>" }),
            )
            .field("default_model", &self.default_model)
            .field("context_window_override", &self.context_window_override)
            .field("tls_insecure_skip_verify", &self.tls_insecure_skip_verify)
            .field(
                "custom_headers",
                &self.custom_headers.as_ref().map(|headers| {
                    let mut names: Vec<&String> = headers.keys().collect();
                    names.sort();
                    names
                }),
            )
            .finish()
    }
}

impl RemoteProfile {
    pub fn normalize(&mut self) {
        self.id = self.id.trim().to_string();
        self.name = self.name.trim().to_string();
        self.base_url = self.base_url.trim().to_string();
        self.api_key = self
            .api_key
            .take()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
        self.default_model = self
            .default_model
            .take()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
        self.context_window_override = self
            .context_window_override
            .map(|value| value.clamp(512, 1_048_576));
        if let Some(headers) = self.custom_headers.take() {
            let mut clean = HashMap::new();
            for (name, value) in headers {
                let name = name.trim().to_string();
                if name.is_empty() {
                    continue;
                }
                clean.insert(name, value.trim().to_string());
            }
            self.custom_headers = (!clean.is_empty()).then_some(clean);
        }
    }
}

/// Normalise an `--n-gpu-layers` profile value. "auto" and -1 both mean "fit
/// the offload to this machine at launch".
pub fn normalize_profile_gpu_layers(value: &str) -> String {
    let lower = value.trim().to_ascii_lowercase();
    if lower.is_empty() || lower == "auto" || lower == "-1" {
        return "auto".into();
    }
    match lower.parse::<i32>() {
        Ok(number) => number.clamp(AUTO_GPU_LAYERS, 999).to_string(),
        Err(_) => "auto".into(),
    }
}

/// True when the path names a llama.cpp model. Everything else is treated as a
/// Janas `.jns` file, which is the only other loadable model type.
pub fn model_is_gguf(path: &str) -> bool {
    Path::new(path.trim())
        .extension()
        .map(|extension| extension.eq_ignore_ascii_case("gguf"))
        .unwrap_or(false)
}

/// The canonical lookup key for a model file. A path that cannot be
/// canonicalized (a moved file) keeps its expanded form so the entry survives.
pub fn profile_key(model_path: &str) -> Option<String> {
    let trimmed = model_path.trim();
    if trimmed.is_empty() {
        return None;
    }
    let path = expand_home(trimmed);
    Some(
        path.canonicalize()
            .unwrap_or(path)
            .to_string_lossy()
            .to_string(),
    )
}

fn path_matches(value: &str, target: &Path) -> bool {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return false;
    }
    let path = expand_home(trimmed);
    if path == target {
        return true;
    }
    path.canonicalize().ok().as_deref() == Some(target)
}

impl ModelProfile {
    pub fn is_gguf(&self) -> bool {
        model_is_gguf(&self.model_path)
    }

    /// Snapshot the engine values that fit this model's engine. Janas values
    /// never land in a GGUF profile and llama.cpp values never land in a `.jns`
    /// profile, so a switch can never leak a flag into the other engine.
    pub fn from_settings(settings: &AppSettings, model_path: &str) -> Self {
        let key = profile_key(model_path).unwrap_or_else(|| model_path.trim().to_string());
        let gguf = model_is_gguf(&key);
        Self {
            model_path: key,
            updated_at: crate::util::now_ms(),
            preferred_engine: Some(if gguf {
                EngineKind::Llama
            } else {
                EngineKind::Janas
            }),
            n_gpu_layers: gguf.then(|| settings.llama_gpu_layers.to_string()),
            ctx_size: gguf.then_some(settings.llama_ctx_size),
            flash_attn: gguf.then(|| settings.llama_flash_attn.clone()),
            cache_type_k: gguf.then(|| settings.llama_kv_cache_k.clone()),
            cache_type_v: gguf.then(|| settings.llama_kv_cache_v.clone()),
            direct_cpu_moe: gguf.then_some(settings.llama_direct_cpu_moe),
            max_cpu_moe_threads: gguf.then_some(settings.llama_cpu_threads),
            parallel_slots: Some(settings.parallel_slots),
            extra_llama_args: gguf.then(|| settings.llama_extra_args.clone()),
            janas_ctx: (!gguf).then_some(settings.ctx_size),
            janas_attn: (!gguf).then(|| settings.janas_attention.clone()),
            janas_kv: (!gguf).then(|| settings.janas_kv_cache.clone()),
            janas_ssd_streaming: (!gguf).then_some(settings.cache_gib > 0.0),
            janas_cache_gib: (!gguf).then_some(settings.cache_gib),
            janas_extra_args: (!gguf).then(|| settings.extra_args.clone()),
            temperature: None,
            top_p: None,
            top_k: None,
            repeat_penalty: None,
            min_p: None,
            max_tokens: None,
            mmproj_path: gguf.then(|| settings.llama_mmproj_path.clone()),
            draft_model_path: gguf.then(|| settings.llama_draft_path.clone()),
            lora_adapters: gguf.then(|| settings.llama_loras.clone()),
        }
    }

    /// Clamp every value so an edited settings.json can never build an invalid
    /// launch argument.
    pub fn normalize(&mut self) {
        self.model_path = self.model_path.trim().to_string();
        if let Some(value) = self.n_gpu_layers.as_deref() {
            self.n_gpu_layers = Some(normalize_profile_gpu_layers(value));
        }
        if let Some(value) = self.flash_attn.as_deref() {
            self.flash_attn = Some(normalize_flash_attn(value));
        }
        if let Some(value) = self.cache_type_k.as_deref() {
            self.cache_type_k = Some(normalize_kv_cache(value));
        }
        if let Some(value) = self.cache_type_v.as_deref() {
            self.cache_type_v = Some(normalize_kv_cache(value));
        }
        if let Some(value) = self.janas_attn.as_deref() {
            self.janas_attn = Some(normalize_janas_attention(value));
        }
        if let Some(value) = self.janas_kv.as_deref() {
            self.janas_kv = Some(normalize_janas_kv_cache(value));
        }
        if let Some(value) = self.janas_cache_gib {
            self.janas_cache_gib = value.is_finite().then(|| value.max(0.0));
        }
        self.ctx_size = self.ctx_size.map(|value| value.clamp(512, 1_048_576));
        self.janas_ctx = self.janas_ctx.map(|value| value.clamp(512, 1_048_576));
        self.max_cpu_moe_threads = self.max_cpu_moe_threads.map(|value| value.min(256));
        self.parallel_slots = self
            .parallel_slots
            .map(|value| value.clamp(1, MAX_PARALLEL_SLOTS));
        self.extra_llama_args = self
            .extra_llama_args
            .as_deref()
            .map(|value| value.trim().to_string());
        self.janas_extra_args = self
            .janas_extra_args
            .as_deref()
            .map(|value| value.trim().to_string());
        if let Some(value) = self.mmproj_path.as_deref() {
            self.mmproj_path = Some(value.trim().to_string());
        }
        if let Some(value) = self.draft_model_path.as_deref() {
            self.draft_model_path = Some(value.trim().to_string());
        }
        if let Some(loras) = self.lora_adapters.take() {
            let kept = normalize_llama_loras(&loras);
            self.lora_adapters = Some(kept);
        }
        if let Some(value) = self.temperature {
            self.temperature = value.is_finite().then(|| value.clamp(0.0, 4.0));
        }
        if let Some(value) = self.top_p {
            self.top_p = value.is_finite().then(|| value.clamp(0.0, 1.0));
        }
        if let Some(value) = self.min_p {
            self.min_p = value.is_finite().then(|| value.clamp(0.0, 1.0));
        }
        if let Some(value) = self.repeat_penalty {
            self.repeat_penalty = value.is_finite().then(|| value.clamp(0.0, 4.0));
        }
        self.top_k = self.top_k.map(|value| value.clamp(1, 100));
        // 0 is the unlimited sentinel; only the upper bound is enforced.
        self.max_tokens = self.max_tokens.map(|value| value.min(1_048_576));
    }

    /// A fresh baseline from one model's values. Sampling and companions belong
    /// to the model or the chat panel, so they never enter the global baseline.
    fn baseline_from(snapshot: &ModelProfile) -> ModelProfile {
        let mut baseline = snapshot.clone();
        baseline.model_path.clear();
        baseline.updated_at = crate::util::now_ms();
        baseline.clear_sampling();
        baseline.mmproj_path = None;
        baseline.draft_model_path = None;
        baseline.lora_adapters = None;
        baseline
    }

    /// Copy one engine's values from `other` into this profile. Companions and
    /// sampling never move: they belong to one model or to the chat panel.
    pub fn absorb_engine(&mut self, other: &ModelProfile) {
        self.parallel_slots = other.parallel_slots;
        if other.is_gguf() {
            self.n_gpu_layers = other.n_gpu_layers.clone();
            self.ctx_size = other.ctx_size;
            self.flash_attn = other.flash_attn.clone();
            self.cache_type_k = other.cache_type_k.clone();
            self.cache_type_v = other.cache_type_v.clone();
            self.direct_cpu_moe = other.direct_cpu_moe;
            self.max_cpu_moe_threads = other.max_cpu_moe_threads;
            self.extra_llama_args = other.extra_llama_args.clone();
        } else {
            self.janas_ctx = other.janas_ctx;
            self.janas_attn = other.janas_attn.clone();
            self.janas_kv = other.janas_kv.clone();
            self.janas_ssd_streaming = other.janas_ssd_streaming;
            self.janas_cache_gib = other.janas_cache_gib;
            self.janas_extra_args = other.janas_extra_args.clone();
        }
    }

    /// Fill the fields this profile has no opinion on from `other`, for the
    /// same engine. An untuned model, or a profile written before a field
    /// existed, must get the global value, never the last model's value.
    pub fn absorb_missing_engine(&mut self, other: &ModelProfile) {
        if self.parallel_slots.is_none() {
            self.parallel_slots = other.parallel_slots;
        }
        if other.is_gguf() {
            if self.n_gpu_layers.is_none() {
                self.n_gpu_layers = other.n_gpu_layers.clone();
            }
            if self.ctx_size.is_none() {
                self.ctx_size = other.ctx_size;
            }
            if self.flash_attn.is_none() {
                self.flash_attn = other.flash_attn.clone();
            }
            if self.cache_type_k.is_none() {
                self.cache_type_k = other.cache_type_k.clone();
            }
            if self.cache_type_v.is_none() {
                self.cache_type_v = other.cache_type_v.clone();
            }
            if self.direct_cpu_moe.is_none() {
                self.direct_cpu_moe = other.direct_cpu_moe;
            }
            if self.max_cpu_moe_threads.is_none() {
                self.max_cpu_moe_threads = other.max_cpu_moe_threads;
            }
            if self.extra_llama_args.is_none() {
                self.extra_llama_args = other.extra_llama_args.clone();
            }
        } else {
            if self.janas_ctx.is_none() {
                self.janas_ctx = other.janas_ctx;
            }
            if self.janas_attn.is_none() {
                self.janas_attn = other.janas_attn.clone();
            }
            if self.janas_kv.is_none() {
                self.janas_kv = other.janas_kv.clone();
            }
            if self.janas_ssd_streaming.is_none() {
                self.janas_ssd_streaming = other.janas_ssd_streaming;
            }
            if self.janas_cache_gib.is_none() {
                self.janas_cache_gib = other.janas_cache_gib;
            }
            if self.janas_extra_args.is_none() {
                self.janas_extra_args = other.janas_extra_args.clone();
            }
        }
    }

    /// Drop the sampling values. The global baseline must not carry them: the
    /// chat panel owns global sampling and never reads them from settings.json.
    pub fn clear_sampling(&mut self) {
        self.temperature = None;
        self.top_p = None;
        self.top_k = None;
        self.repeat_penalty = None;
        self.min_p = None;
        self.max_tokens = None;
    }

    /// Drop companion files that no longer exist. A stale projector or draft in
    /// a launch line is what makes llama-server exit at load, so the profile
    /// forgets the path and the caller warns the user instead.
    pub fn prune_missing_companions(&mut self) -> Vec<String> {
        let mut warnings = Vec::new();
        for (label, slot) in [
            ("vision projector", &mut self.mmproj_path),
            ("draft model", &mut self.draft_model_path),
        ] {
            if let Some(path) = slot.clone() {
                if !path.trim().is_empty() && !expand_home(&path).is_file() {
                    warnings.push(format!(
                        "The {label} saved for this model is missing ({}). The profile no longer points at it.",
                        path
                    ));
                    *slot = Some(String::new());
                }
            }
        }
        if let Some(loras) = self.lora_adapters.take() {
            let total = loras.len();
            let kept: Vec<crate::companions::LoraAttachment> = loras
                .into_iter()
                .filter(|lora| expand_home(&lora.path).is_file())
                .collect();
            if kept.len() != total {
                warnings.push(
                    "A LoRA adapter saved for this model is missing. The profile no longer points at it."
                        .into(),
                );
            }
            self.lora_adapters = Some(kept);
        }
        warnings
    }

    /// Apply this profile to the active settings. Only the fields that belong
    /// to the model's own engine are read, which keeps a `.gguf` profile from
    /// passing llama.cpp flags to janas-server (and the reverse).
    pub fn apply_to(&mut self, settings: &mut AppSettings) -> Vec<String> {
        let warnings = self.prune_missing_companions();
        if let Some(value) = self.parallel_slots {
            settings.parallel_slots = value.clamp(1, MAX_PARALLEL_SLOTS);
        }
        if self.is_gguf() {
            if let Some(value) = self.n_gpu_layers.as_deref() {
                settings.llama_gpu_layers = match value.trim().to_ascii_lowercase().as_str() {
                    "" | "auto" | "-1" => AUTO_GPU_LAYERS,
                    other => other
                        .parse::<i32>()
                        .map(|number| number.clamp(AUTO_GPU_LAYERS, 999))
                        .unwrap_or(AUTO_GPU_LAYERS),
                };
            }
            if let Some(value) = self.ctx_size {
                settings.llama_ctx_size = value.clamp(512, 1_048_576);
            }
            if let Some(value) = self.flash_attn.as_deref() {
                settings.llama_flash_attn = normalize_flash_attn(value);
            }
            if let Some(value) = self.cache_type_k.as_deref() {
                settings.llama_kv_cache_k = normalize_kv_cache(value);
            }
            if let Some(value) = self.cache_type_v.as_deref() {
                settings.llama_kv_cache_v = normalize_kv_cache(value);
            }
            if let Some(value) = self.direct_cpu_moe {
                settings.llama_direct_cpu_moe = value;
            }
            if let Some(value) = self.max_cpu_moe_threads {
                settings.llama_cpu_threads = value.min(256);
            }
            if let Some(value) = self.extra_llama_args.as_deref() {
                settings.llama_extra_args = value.trim().to_string();
            }
            if let Some(value) = self.mmproj_path.as_deref() {
                settings.llama_mmproj_path = value.trim().to_string();
            }
            // A plain draft and an MTP head share llama.cpp's one speculative
            // slot. The profile does not model the MTP head, so a bound head
            // always wins and is never cleared here.
            if let Some(value) = self.draft_model_path.as_deref() {
                if settings.llama_mtp_path.trim().is_empty() {
                    settings.llama_draft_path = value.trim().to_string();
                }
            }
            if let Some(loras) = self.lora_adapters.as_deref() {
                settings.llama_loras = normalize_llama_loras(loras);
            }
        } else {
            if let Some(value) = self.janas_ctx {
                settings.ctx_size = value.clamp(512, 1_048_576);
            }
            if let Some(value) = self.janas_attn.as_deref() {
                settings.janas_attention = normalize_janas_attention(value);
            }
            if let Some(value) = self.janas_kv.as_deref() {
                settings.janas_kv_cache = normalize_janas_kv_cache(value);
            }
            if let Some(value) = self.janas_cache_gib {
                if value.is_finite() && value >= 0.0 {
                    settings.cache_gib = value;
                }
            }
            if let Some(value) = self.janas_extra_args.as_deref() {
                settings.extra_args = value.trim().to_string();
            }
            // `janas_ssd_streaming` stays informative: Janas reads experts from
            // disk on every model. Only `janas_cache_gib` changes the budget.
        }
        warnings
    }
}

fn default_max_new_files_per_run() -> u32 {
    25
}

fn default_max_mutations_per_run() -> u32 {
    60
}

fn default_shell_new_file_spike_limit() -> u32 {
    30
}

fn default_strict_read_before_edit() -> bool {
    true
}

fn default_post_edit_syntax_check() -> bool {
    true
}

/// Everything the studio needs to find and launch the Janas tools. Stored as
/// JSON in the platform config directory and editable from the Settings view.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppSettings {
    /// A full path, or a name looked up on PATH (e.g. "janas-server").
    pub engine_path: String,
    /// "janas-convert" for the studio's converter contract, or "gguf2jns" which
    /// upstream Janas ships. The launcher adapts the arguments automatically.
    pub converter_path: String,
    pub host: String,
    pub port: u16,
    /// Where downloaded and converted models are kept.
    pub models_dir: String,
    /// The .jns file handed to janas-server on launch.
    pub model_path: String,
    /// Additional janas-server arguments, parsed with shell-word rules.
    pub extra_args: String,
    /// Optional Local API key for the local server. The launcher passes it
    /// through the engine's environment variable, never its command line.
    pub api_key: String,
    /// Optional Hugging Face access token for gated or private repositories.
    /// It is only sent to huggingface.co, never logged, and stored locally.
    pub hf_token: String,
    /// `--ctx`: context window in tokens.
    pub ctx_size: u32,
    /// Concurrent chat slots passed to local engines as `--parallel N`.
    /// 1 keeps one request at a time; capped at 8.
    pub parallel_slots: u32,
    /// `--cache`: GiB reserved for streamed experts. 0 means automatic.
    pub cache_gib: f32,
    /// `--mtp` / `--no-mtp`: "auto", "off" or "file".
    pub mtp_mode: String,
    /// Optional MTP block file when `mtp_mode` is "file".
    pub mtp_path: String,
    /// `--draft`: a small model of the same family used for speculation.
    pub draft_path: String,
    /// `--prompt-on`: auto, cpu, gpu, npu, npu+gpu, or a comma-separated list.
    pub prompt_on: String,
    /// `--reply-on`: where reply tokens are computed.
    pub reply_on: String,
    /// `--drafts-on`: where speculative passes are checked.
    pub drafts_on: String,
    /// `--think`: auto, on or off.
    pub think: String,
    /// `--npu-int8`: eight-bit activations for NPU prompt reading.
    pub npu_int8: bool,
    /// `--mode`: auto, eco or max.
    pub engine_mode: String,
    /// `JANAS_ATTN`: auto, exact (float) or fast (16-bit query).
    pub janas_attention: String,
    /// `JANAS_KV`: auto, 8, 16, k8v4, fp16 or bf16.
    pub janas_kv_cache: String,
    /// A full path to a .gguf model for llama-server.
    pub llama_model_path: String,
    /// Optional `--mmproj` GGUF. llama.cpp needs this vision projector to
    /// accept image content parts in chat requests.
    pub llama_mmproj_path: String,
    /// llama.cpp only: `--spec-type draft-mtp` uses the multi-token-prediction
    /// heads that ship with the selected model. "auto" names `draft-simple`
    /// when a plain draft model is set (llama.cpp's own default is `none`) and
    /// passes no type otherwise, "off" passes `--spec-type none`.
    pub llama_mtp_mode: String,
    /// llama.cpp only: MTP heads that live in a separate GGUF. It is handed to
    /// llama.cpp as the speculative draft model alongside `draft-mtp`.
    pub llama_mtp_path: String,
    /// llama.cpp only: `--spec-draft-model`, a smaller same-family GGUF used
    /// for speculative decoding.
    pub llama_draft_path: String,
    /// llama.cpp only: GGUF LoRA adapters applied to the main model, each with
    /// its own scale. janas-server never reads this setting.
    #[serde(default)]
    pub llama_loras: Vec<crate::companions::LoraAttachment>,
    /// `--spec-draft-n-max`: how many tokens the draft model proposes per step.
    /// Older builds that still accept `--draft-max` get that spelling instead.
    pub llama_draft_max: u32,
    /// `--spec-draft-n-min`: the shortest draft run accepted for a speculative
    /// step (legacy `--draft-min` on builds that still accept it).
    pub llama_draft_min: u32,
    /// `--spec-draft-p-min`: the minimum draft probability llama.cpp keeps
    /// (legacy `--draft-p-min` alias on older builds).
    pub llama_draft_p_min: f32,
    /// llama.cpp only: where the draft model runs. "auto", "cpu"
    /// (`--spec-draft-device none`) or "gpu" (`--spec-draft-ngl all`).
    pub llama_drafts_on: String,
    /// llama-server's loopback port. Kept separate from Janas's port so the
    /// two engines can be switched without editing the other configuration.
    pub llama_port: u16,
    /// `--n-gpu-layers`: -1 (Auto) fits the offload to this machine at launch,
    /// 0 keeps everything on the CPU, and a positive value pins that many
    /// layers. Positive values are capped to the selected GGUF's block count
    /// when its metadata can be read.
    pub llama_gpu_layers: i32,
    /// `--ctx-size` for llama-server.
    pub llama_ctx_size: u32,
    /// `--flash-attn`: auto, on or off.
    pub llama_flash_attn: String,
    /// `--cache-type-k`: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0 or q5_1.
    pub llama_kv_cache_k: String,
    /// `--cache-type-v`: the same set, with f16 as the safe default.
    pub llama_kv_cache_v: String,
    /// llama.cpp only: run MoE cache misses on host experts through the
    /// llama_moe_cache pipeline instead of uploading every miss to the GPU.
    /// janas-server never reads this setting.
    pub llama_direct_cpu_moe: bool,
    /// llama.cpp only: maximum CPU threads for direct MoE compute. Zero keeps
    /// llama.cpp's own default. janas-server never reads this setting.
    pub llama_cpu_threads: u32,
    /// Additional llama-server flags, parsed with shell-word rules.
    pub llama_extra_args: String,
    /// Which llama.cpp release automatic setup installs. "baseline" pins the
    /// tested `KNOWN_GOOD_LLAMA_TAG` (or a `compat.json` recommendation),
    /// "latest" tracks upstream releases.
    pub llama_update_channel: String,
    /// Optional OS-level sandbox for the built-in agent shell: "off",
    /// "workspace" or "strict". The path-based file tools are always scoped to
    /// the workspace; this setting isolates the shell subprocess as well.
    pub agent_sandbox_mode: String,
    /// Agent loop: maximum new files `write_file` may create per run. `0`
    /// disables the cap.
    #[serde(default = "default_max_new_files_per_run")]
    pub max_new_files_per_run: u32,
    /// Agent loop: maximum total `write_file` + `edit_file` calls per run.
    /// `0` disables the cap.
    #[serde(default = "default_max_mutations_per_run")]
    pub max_mutations_per_run: u32,
    /// Agent loop: abort a run when one `run_command` call creates more net
    /// new files than this. `0` disables the watchdog.
    #[serde(default = "default_shell_new_file_spike_limit")]
    pub shell_new_file_spike_limit: u32,
    /// Agent loop: require `read_file` before editing or overwriting an
    /// existing file.
    #[serde(default = "default_strict_read_before_edit")]
    pub strict_read_before_edit: bool,
    /// Agent loop: warn after a write or edit when tree-sitter still reports a
    /// syntax error in the file.
    #[serde(default = "default_post_edit_syntax_check")]
    pub post_edit_syntax_check: bool,
    /// Not persisted: the GPU rung the supervisor selected for this launch.
    /// "auto" is the requested full-GPU launch, "host-kv" retries with
    /// `-nkvo`, "cpu" retries with `--device none`.
    #[serde(skip)]
    pub llama_launch_step: String,
    /// Janas: `--cache-dir` (or JANAS_CACHE_DIR) for what the engine learns
    /// about this machine and its models, the NPU graphs and the GPU's
    /// self-check. Empty keeps Janas's own `~/.cache/janas`. The old key is
    /// read so an existing settings.json keeps its chosen directory.
    #[serde(alias = "ssd_cache_dir")]
    pub janas_cache_dir: String,
    /// Server-side default Top-K, mirrored from the sampling panel.
    pub top_k: u32,
    /// Saved (main, projector, draft) bundles. The library can activate one
    /// in a click and the engine loads every component it names.
    pub model_bundles: Vec<crate::companions::ModelBundle>,
    /// The bundle the user last activated.
    pub active_bundle_id: String,
    /// Per-model settings, keyed by canonical model file path.
    #[serde(default)]
    pub model_profiles: HashMap<String, ModelProfile>,
    /// The baseline a new model starts from and "Reset to Defaults" restores.
    /// `None` means the app's built-in defaults.
    #[serde(default)]
    pub default_profile: Option<ModelProfile>,
    /// Named variations for each model, keyed by canonical model path.
    #[serde(default)]
    pub model_presets: HashMap<String, Vec<ModelPreset>>,
    /// The preset each model selected last. A missing entry uses the model's
    /// base profile, or the global baseline when it has none.
    #[serde(default)]
    pub active_presets: HashMap<String, String>,
    /// Curated whisper.cpp model id used for voice input ("base.en", ...).
    pub whisper_model: String,
    /// whisper-cli `-l` value: "auto" or a language code such as "en".
    pub whisper_language: String,
    /// Show the microphone in the chat composer.
    pub voice_input_enabled: bool,
    /// "toggle" (click to start/stop) or "hold" (push-to-talk).
    pub voice_activation: String,
    /// Send a finished transcript immediately instead of inserting it.
    pub voice_auto_send: bool,
    /// Drop Whisper annotations such as [BLANK_AUDIO] or (music).
    pub voice_strip_non_speech: bool,
    /// Run the local OpenAI-compatible gateway for external clients.
    pub gateway_enabled: bool,
    /// Allow other computers on the local network to reach the gateway. The
    /// gateway refuses network mode unless `api_key` is set.
    pub gateway_expose_lan: bool,
    /// The gateway's port. Kept separate from both engine ports so a client
    /// configuration never follows the engine across a switch.
    pub gateway_port: u16,
    /// Let an incoming `model` name switch the engine and model.
    pub gateway_auto_switch_models: bool,
    /// Add Memory Bank facts to external gateway requests.
    pub gateway_inject_memory: bool,
    /// Document Vault collections injected into external gateway requests.
    pub gateway_default_rag_collections: Vec<String>,
    /// Saved Remote Link endpoints. The key is protected by the settings
    /// file's owner-only mode.
    #[serde(default)]
    pub remote_profiles: Vec<RemoteProfile>,
    /// The Remote Link profile used by the Remote engine.
    #[serde(default)]
    pub active_remote_profile_id: Option<String>,
    /// Connect the active Remote Link when the app starts.
    #[serde(default)]
    pub auto_connect_remote_on_startup: bool,
    /// Runtime-only Remote Link details for the active chat turn. Never
    /// serialized to settings.json or the webview.
    #[serde(skip)]
    pub remote_endpoint: Option<remote::RemoteRuntime>,
    /// Per-launch environment overrides. This is deliberately not serialized:
    /// the benchmark runner puts `JANAS_ATTN=float` and similar target flags on
    /// a cloned AppSettings so a measurement never rewrites saved settings.
    #[serde(skip)]
    pub launch_env: Vec<(String, String)>,
    /// Settings schema revision. Older files deserialize to 0 and are migrated
    /// once on load; see [`AppSettings::migrate`]. The field-level default is
    /// deliberate: the container-level `#[serde(default)]` fills a missing
    /// field from `AppSettings::default()`, which is already the new revision.
    #[serde(default)]
    pub settings_revision: u32,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            engine_path: "janas-server".into(),
            converter_path: "janas-convert".into(),
            host: "127.0.0.1".into(),
            port: 8080,
            models_dir: String::new(),
            model_path: String::new(),
            extra_args: String::new(),
            api_key: String::new(),
            hf_token: String::new(),
            ctx_size: 16_384,
            parallel_slots: 1,
            cache_gib: 0.0,
            mtp_mode: "auto".into(),
            mtp_path: String::new(),
            draft_path: String::new(),
            prompt_on: "auto".into(),
            reply_on: "auto".into(),
            drafts_on: "auto".into(),
            think: "auto".into(),
            npu_int8: false,
            engine_mode: "auto".into(),
            janas_attention: "auto".into(),
            janas_kv_cache: "auto".into(),
            llama_model_path: String::new(),
            llama_mmproj_path: String::new(),
            llama_mtp_mode: "auto".into(),
            llama_mtp_path: String::new(),
            llama_draft_path: String::new(),
            llama_loras: Vec::new(),
            llama_draft_max: 8,
            llama_draft_min: 0,
            llama_draft_p_min: 0.75,
            llama_drafts_on: "auto".into(),
            llama_port: 8081,
            llama_gpu_layers: AUTO_GPU_LAYERS,
            llama_ctx_size: 16_384,
            llama_flash_attn: "auto".into(),
            llama_kv_cache_k: "f16".into(),
            llama_kv_cache_v: "f16".into(),
            llama_direct_cpu_moe: false,
            llama_cpu_threads: 0,
            llama_extra_args: String::new(),
            llama_update_channel: "baseline".into(),
            agent_sandbox_mode: "off".into(),
            max_new_files_per_run: default_max_new_files_per_run(),
            max_mutations_per_run: default_max_mutations_per_run(),
            shell_new_file_spike_limit: default_shell_new_file_spike_limit(),
            strict_read_before_edit: default_strict_read_before_edit(),
            post_edit_syntax_check: default_post_edit_syntax_check(),
            llama_launch_step: "auto".into(),
            janas_cache_dir: String::new(),
            top_k: 40,
            model_bundles: Vec::new(),
            active_bundle_id: String::new(),
            model_profiles: HashMap::new(),
            default_profile: None,
            model_presets: HashMap::new(),
            active_presets: HashMap::new(),
            whisper_model: "base.en".into(),
            whisper_language: "auto".into(),
            voice_input_enabled: false,
            voice_activation: "toggle".into(),
            voice_auto_send: false,
            voice_strip_non_speech: true,
            gateway_enabled: false,
            gateway_expose_lan: false,
            gateway_port: DEFAULT_GATEWAY_PORT,
            gateway_auto_switch_models: true,
            gateway_inject_memory: false,
            gateway_default_rag_collections: Vec::new(),
            remote_profiles: Vec::new(),
            active_remote_profile_id: None,
            auto_connect_remote_on_startup: false,
            remote_endpoint: None,
            launch_env: Vec::new(),
            settings_revision: SETTINGS_REVISION,
        }
    }
}

/// True when binding to `host` accepts connections from this machine only.
pub fn is_loopback_host(host: &str) -> bool {
    let host = host.trim();
    let host = host
        .strip_prefix('[')
        .and_then(|value| value.strip_suffix(']'))
        .unwrap_or(host);
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .map(|address| address.is_loopback())
            .unwrap_or(false)
}

/// Remove launcher-owned flags from extra engine arguments. A user-supplied
/// `--host`, `--port`, `--api-key` or `--api-key-file` must not bypass the
/// Local API key rule, add another key, or move the server away from the
/// supervised port.
pub fn strip_managed_engine_args(args: &mut Vec<String>) -> bool {
    const MANAGED: [&str; 4] = ["--host", "--port", "--api-key", "--api-key-file"];
    let mut kept = Vec::with_capacity(args.len());
    let mut removed = false;
    let mut index = 0usize;
    while index < args.len() {
        let word = args[index].as_str();
        let managed = MANAGED.iter().any(|flag| {
            word == *flag || word.strip_prefix(flag).is_some_and(|rest| rest.starts_with('='))
        });
        if !managed {
            kept.push(args[index].clone());
            index += 1;
            continue;
        }
        removed = true;
        index += if word.contains('=') { 1 } else { 2 };
    }
    *args = kept;
    removed
}

/// Bind and connect addresses for one engine launch. `warning` explains why a
/// requested LAN address was reduced to loopback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineHosts {
    pub bind: String,
    pub connect: String,
    pub warning: Option<String>,
}

/// Host the app connects to for URL construction. Wildcard binds map to
/// loopback, and IPv6 literals gain the brackets a URL needs.
fn engine_connect_host(host: &str) -> String {
    let host = host.trim();
    let bare = host
        .strip_prefix('[')
        .and_then(|value| value.strip_suffix(']'))
        .unwrap_or(host);
    match bare {
        "" | "0.0.0.0" | "::" => "127.0.0.1".into(),
        other if other.parse::<std::net::Ipv6Addr>().is_ok() => format!("[{other}]"),
        other => other.to_string(),
    }
}

impl AppSettings {
    pub fn connect_host(&self) -> String {
        engine_connect_host(&self.host)
    }

    pub fn base_url(&self) -> String {
        format!("http://{}:{}", self.connect_host(), self.port)
    }

    /// The Local API key in a form the launcher can pass to an engine: trimmed,
    /// and empty when it contains a comma (llama.cpp splits `--api-key` on
    /// commas, so such a value cannot protect the engine as one key).
    pub fn usable_engine_api_key(&self) -> &str {
        let key = self.api_key.trim();
        if key.contains(',') {
            ""
        } else {
            key
        }
    }

    /// Return the bind and connect hosts for an engine launch.
    ///
    /// A LAN bind address is kept only when `key_supported` is true (the build
    /// can read the key from its environment) and a usable Local API key is
    /// saved. Otherwise the engine binds to loopback, so a LAN host setting
    /// cannot expose an engine without a password. The connect host follows
    /// the bind host so the app can still reach the engine.
    pub fn engine_hosts(&self, key_supported: bool) -> EngineHosts {
        let requested = match self.host.trim() {
            "" => "127.0.0.1",
            host => host,
        };
        let api_key = self.api_key.trim();
        let usable_key = self.usable_engine_api_key();
        if is_loopback_host(requested) || (key_supported && !usable_key.is_empty()) {
            return EngineHosts {
                bind: requested.to_string(),
                connect: self.connect_host(),
                warning: None,
            };
        }
        let warning = if api_key.is_empty() {
            format!(
                "The server address {requested} needs a Local API key, so the engine binds to 127.0.0.1 instead of the LAN. Add a Local API key in Settings to use {requested}."
            )
        } else if usable_key.is_empty() {
            format!(
                "The Local API key contains a comma, so the launcher cannot pass it as one key; the engine binds to 127.0.0.1 instead of {requested}. Remove the comma from the Local API key to use {requested}."
            )
        } else {
            format!(
                "This engine build does not advertise an environment variable for `--api-key`, so the Local API key cannot protect {requested} without appearing in the process list; the engine binds to 127.0.0.1 instead. Update the engine to expose it on the LAN."
            )
        };
        EngineHosts {
            bind: "127.0.0.1".into(),
            connect: "127.0.0.1".into(),
            warning: Some(warning),
        }
    }

    pub fn model_display_name(&self) -> Option<String> {
        Path::new(self.model_path.trim())
            .file_stem()
            .map(|stem| stem.to_string_lossy().to_string())
            .filter(|stem| !stem.is_empty())
    }

    /// The `model` value sent in completion payloads: the raw remote model id
    /// for Remote Link turns, or the local model stem otherwise.
    pub fn chat_model_name(&self) -> Option<String> {
        if self.remote_endpoint.is_some() {
            let model = self.model_path.trim();
            (!model.is_empty()).then(|| model.to_string())
        } else {
            self.model_display_name()
        }
    }

    pub fn remote_profile(&self, id: &str) -> Option<&RemoteProfile> {
        let id = id.trim();
        if id.is_empty() {
            return None;
        }
        self.remote_profiles
            .iter()
            .find(|profile| profile.id == id)
    }

    pub fn active_remote_profile(&self) -> Option<&RemoteProfile> {
        self.active_remote_profile_id
            .as_deref()
            .and_then(|id| self.remote_profile(id))
    }

    pub fn llama_model_display_name(&self) -> Option<String> {
        Path::new(self.llama_model_path.trim())
            .file_stem()
            .map(|stem| stem.to_string_lossy().to_string())
            .filter(|stem| !stem.is_empty())
    }

    /// Keep deserialized files from older builds in a range the adapters can
    /// safely turn into command-line arguments.
    pub fn normalize(&mut self) {
        self.port = self.port.clamp(1, 65_535);
        self.llama_port = self.llama_port.clamp(1, 65_535);
        self.llama_gpu_layers = self.llama_gpu_layers.clamp(AUTO_GPU_LAYERS, 999);
        self.llama_ctx_size = self.llama_ctx_size.clamp(512, 1_048_576);
        self.parallel_slots = self.parallel_slots.clamp(1, MAX_PARALLEL_SLOTS);
        self.janas_attention = normalize_janas_attention(&self.janas_attention);
        self.janas_kv_cache = normalize_janas_kv_cache(&self.janas_kv_cache);
        self.mtp_mode = normalize_janas_mtp_mode(&self.mtp_mode);
        self.llama_mtp_mode = normalize_llama_mtp_mode(&self.llama_mtp_mode);
        self.llama_drafts_on = normalize_draft_placement(&self.llama_drafts_on);
        self.mtp_path = self.mtp_path.trim().to_string();
        self.draft_path = self.draft_path.trim().to_string();
        self.llama_mtp_path = self.llama_mtp_path.trim().to_string();
        self.llama_draft_path = self.llama_draft_path.trim().to_string();
        self.llama_loras = normalize_llama_loras(&self.llama_loras);
        self.llama_draft_max = self.llama_draft_max.clamp(1, 64);
        self.llama_draft_min = self.llama_draft_min.min(self.llama_draft_max);
        if !self.llama_draft_p_min.is_finite() {
            self.llama_draft_p_min = 0.75;
        }
        self.llama_draft_p_min = self.llama_draft_p_min.clamp(0.0, 1.0);
        self.active_bundle_id = self.active_bundle_id.trim().to_string();
        self.llama_flash_attn = normalize_flash_attn(&self.llama_flash_attn);
        self.llama_kv_cache_k = normalize_kv_cache(&self.llama_kv_cache_k);
        self.llama_kv_cache_v = normalize_kv_cache(&self.llama_kv_cache_v);
        self.llama_cpu_threads = self.llama_cpu_threads.min(256);
        self.llama_model_path = self.llama_model_path.trim().to_string();
        self.llama_mmproj_path = self.llama_mmproj_path.trim().to_string();
        for bundle in &mut self.model_bundles {
            bundle.main_model_path = bundle.main_model_path.trim().to_string();
            bundle.mmproj_path = bundle.mmproj_path.trim().to_string();
            bundle.draft_model_path = bundle.draft_model_path.trim().to_string();
            bundle.mtp_path = bundle.mtp_path.trim().to_string();
            bundle.draft_max_tokens = bundle.draft_max_tokens.clamp(1, 64);
            bundle.draft_min_tokens = bundle.draft_min_tokens.min(bundle.draft_max_tokens);
            if !bundle.draft_p_min.is_finite() {
                bundle.draft_p_min = 0.75;
            }
            bundle.draft_p_min = bundle.draft_p_min.clamp(0.0, 1.0);
        }
        // A deleted model must not leave a dangling active bundle pointer.
        if !self.active_bundle_id.is_empty()
            && !self
                .model_bundles
                .iter()
                .any(|bundle| bundle.id == self.active_bundle_id)
        {
            self.active_bundle_id.clear();
        }
        // Remote Link profiles: trim values, drop duplicate/blank ids, and keep
        // the active pointer meaningful.
        let mut remote_ids = std::collections::HashSet::new();
        let mut remote_profiles = Vec::new();
        for mut profile in self.remote_profiles.drain(..) {
            profile.normalize();
            if profile.id.is_empty() || !remote_ids.insert(profile.id.clone()) {
                continue;
            }
            remote_profiles.push(profile);
        }
        self.remote_profiles = remote_profiles;
        self.active_remote_profile_id = self
            .active_remote_profile_id
            .take()
            .map(|id| id.trim().to_string())
            .filter(|id| self.remote_profiles.iter().any(|profile| &profile.id == id));
        self.remote_endpoint = None;
        self.model_profiles.retain(|_, profile| {
            profile.normalize();
            !profile.model_path.is_empty()
        });
        if let Some(profile) = &mut self.default_profile {
            profile.normalize();
            // Also strips sampling values saved by an older build.
            profile.clear_sampling();
        }
        // Preset names are short labels. A blank or overlong name is dropped,
        // and a duplicate keeps the values saved last.
        let mut presets: HashMap<String, Vec<ModelPreset>> = HashMap::new();
        for (key, list) in self.model_presets.drain() {
            let mut kept: Vec<ModelPreset> = Vec::new();
            for mut preset in list {
                preset.name = preset.name.trim().to_string();
                if preset.name.is_empty() || preset.name.chars().count() > 40 {
                    continue;
                }
                preset.profile.normalize();
                preset.profile.model_path = key.clone();
                match kept
                    .iter_mut()
                    .find(|known| known.name.eq_ignore_ascii_case(&preset.name))
                {
                    Some(known) => *known = preset,
                    None => kept.push(preset),
                }
            }
            if kept.is_empty() {
                continue;
            }
            kept.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
            presets.insert(key, kept);
        }
        self.model_presets = presets;
        let known = &self.model_presets;
        self.active_presets.retain(|key, name| {
            known
                .get(key)
                .map(|list| list.iter().any(|preset| &preset.name == name))
                .unwrap_or(false)
        });
        self.llama_extra_args = self.llama_extra_args.trim().to_string();
        self.llama_update_channel = normalize_llama_update_channel(&self.llama_update_channel);
        self.agent_sandbox_mode = crate::sandbox::SandboxMode::parse(&self.agent_sandbox_mode)
            .as_str()
            .to_string();
        self.max_new_files_per_run = self.max_new_files_per_run.min(500);
        self.max_mutations_per_run = self.max_mutations_per_run.min(500);
        self.shell_new_file_spike_limit = self.shell_new_file_spike_limit.min(500);
        self.llama_launch_step = normalize_llama_launch_step(&self.llama_launch_step);
        self.janas_cache_dir = self.janas_cache_dir.trim().to_string();
        self.hf_token = self.hf_token.trim().to_string();
        // Tokens never contain whitespace. Strip line breaks and spaces from a
        // pasted value so the HTTP header builder cannot reject it.
        self.hf_token
            .retain(|character| !character.is_whitespace() && !character.is_control());
        self.top_k = self.top_k.clamp(1, 100);
        self.whisper_model = self.whisper_model.trim().to_ascii_lowercase();
        if self.whisper_model.is_empty() {
            self.whisper_model = "base.en".into();
        }
        self.whisper_language = self.whisper_language.trim().to_ascii_lowercase();
        if self.whisper_language.is_empty() {
            self.whisper_language = "auto".into();
        }
        self.voice_activation = match self.voice_activation.trim().to_ascii_lowercase().as_str() {
            "hold" => "hold".into(),
            _ => "toggle".into(),
        };
        if self.gateway_port == 0 {
            self.gateway_port = DEFAULT_GATEWAY_PORT;
        }
        self.gateway_port = self.gateway_port.clamp(1, 65_535);
        let mut collections: Vec<String> = Vec::new();
        for id in self.gateway_default_rag_collections.drain(..) {
            let id = id.trim();
            if !id.is_empty() && !collections.iter().any(|existing| existing == id) {
                collections.push(id.to_string());
            }
            if collections.len() >= 64 {
                break;
            }
        }
        self.gateway_default_rag_collections = collections;
    }

    /// One-time rewrites for files written by an older build. Revision 1 moved
    /// the untouched `--n-gpu-layers 0` default to Auto: every launch used to
    /// send an explicit zero, which disables llama.cpp's own memory fitting and
    /// pins a GPU host to the CPU. A deliberate 0 saved by a newer build is
    /// kept, because those files already carry the current revision.
    /// Revision 2 drops base profiles that an older build created as an
    /// identical copy of a named preset while saving that preset.
    pub fn migrate(&mut self) {
        if self.settings_revision >= SETTINGS_REVISION {
            return;
        }
        if self.settings_revision < 1 && self.llama_gpu_layers == 0 {
            self.llama_gpu_layers = AUTO_GPU_LAYERS;
        }
        if self.settings_revision < 2 {
            self.drop_duplicate_base_profiles();
        }
        self.settings_revision = SETTINGS_REVISION;
    }

    fn drop_duplicate_base_profiles(&mut self) {
        let mut duplicates = Vec::new();
        for (key, presets) in &self.model_presets {
            let Some(base) = self.model_profiles.get(key) else {
                continue;
            };
            let base_shape = Self::profile_engine_shape(base);
            if presets
                .iter()
                .any(|preset| Self::profile_engine_shape(&preset.profile) == base_shape)
            {
                duplicates.push(key.clone());
            }
        }
        for key in duplicates {
            self.model_profiles.remove(&key);
        }
    }

    fn profile_engine_shape(profile: &ModelProfile) -> ModelProfile {
        let mut shape = profile.clone();
        shape.model_path.clear();
        shape.updated_at = 0;
        shape.clear_sampling();
        shape.mmproj_path = None;
        shape.draft_model_path = None;
        shape.lora_adapters = None;
        shape
    }

    /// Align the offload setting with the layers the selected model actually
    /// contains. This is deliberately best-effort: an unreadable model must
    /// never prevent unrelated settings from saving.
    pub fn clamp_gpu_layers_to_model(&mut self) {
        if self.llama_gpu_layers <= 0 {
            return;
        }
        if let Some(layers) = crate::gguf::layer_count(&self.llama_model_path) {
            self.llama_gpu_layers = self
                .llama_gpu_layers
                .min(layers.min(i32::MAX as u32) as i32);
        }
    }

    /// Find the saved profile for a model. A canonical path match wins. A model
    /// that was moved or renamed falls back to its file name, but only when the
    /// profile's own file is gone, so two models with the same file name in
    /// different folders never share one profile.
    pub fn find_model_profile(&self, model_path: &str) -> Option<ModelProfile> {
        let key = profile_key(model_path)?;
        if let Some(profile) = self.model_profiles.get(&key) {
            return Some(profile.clone());
        }
        let target = expand_home(model_path.trim());
        let file_name = target.file_name()?;
        self.model_profiles
            .values()
            .find(|profile| {
                let stored = expand_home(&profile.model_path);
                stored.file_name() == Some(file_name) && !stored.is_file()
            })
            .cloned()
    }

    /// The values to apply for a model: its selected preset, else its base
    /// profile. `None` means the model has no profile at all.
    pub fn effective_model_profile(&self, model_path: &str) -> Option<ModelProfile> {
        let key = profile_key(model_path)?;
        if let Some(name) = self.active_presets.get(&key) {
            if let Some(preset) = self
                .model_presets
                .get(&key)
                .and_then(|list| list.iter().find(|preset| &preset.name == name))
            {
                return Some(preset.profile.clone());
            }
        }
        self.find_model_profile(model_path)
    }

    /// True when this model has any saved profile: a base profile or a named
    /// preset. Selecting Default with only named presets must not capture the
    /// global baseline again.
    pub fn has_any_model_profile(&self, model_path: &str) -> bool {
        if self.find_model_profile(model_path).is_some() {
            return true;
        }
        profile_key(model_path)
            .map(|key| {
                self.model_profiles.contains_key(&key) || self.model_presets.contains_key(&key)
            })
            .unwrap_or(false)
    }

    /// The saved preset names for one model, sorted, and the selected name.
    pub fn model_preset_list(&self, model_path: &str) -> (Vec<String>, Option<String>) {
        let Some(key) = profile_key(model_path) else {
            return (Vec::new(), None);
        };
        let names: Vec<String> = self
            .model_presets
            .get(&key)
            .map(|list| list.iter().map(|preset| preset.name.clone()).collect())
            .unwrap_or_default();
        let active = self
            .active_presets
            .get(&key)
            .filter(|name| names.contains(name))
            .cloned();
        (names, active)
    }

    /// The preset this model selected last, when it still exists.
    pub fn active_preset(&self, model_path: &str) -> Option<String> {
        self.model_preset_list(model_path).1
    }

    /// Validate a profile's model path and store it in canonical form.
    fn canonical_profile(&self, profile: ModelProfile) -> AppResult<(String, ModelProfile)> {
        let mut profile = profile;
        profile.normalize();
        if profile.model_path.trim().is_empty() {
            return Err(AppError::message("Choose a model before saving its profile."));
        }
        let path = expand_home(&profile.model_path);
        if !path.is_file() {
            return Err(AppError::message(format!(
                "That model no longer exists: {}",
                path.display()
            )));
        }
        let key = path.canonicalize().unwrap_or(path).to_string_lossy().to_string();
        profile.model_path = key.clone();
        Ok((key, profile))
    }

    /// Store one profile under its canonical model path. An entry for the same
    /// file under another spelling is replaced, so one model has one profile.
    pub fn upsert_model_profile(&mut self, profile: ModelProfile) -> AppResult<ModelProfile> {
        let (key, profile) = self.canonical_profile(profile)?;
        // Keep the entry being replaced and drop any other spelling of the
        // same file, so one model never holds two profiles.
        self.model_profiles.retain(|existing_key, existing| {
            existing_key == &key || !path_matches(&existing.model_path, Path::new(&key))
        });
        self.model_profiles.insert(key, profile.clone());
        Ok(profile)
    }

    /// Store edited values where they belong: the selected preset when this
    /// model has one, otherwise its base profile.
    pub fn save_profile_value(&mut self, profile: ModelProfile) -> AppResult<ModelProfile> {
        let preset = profile_key(&profile.model_path)
            .and_then(|key| self.active_presets.get(&key).cloned());
        if let Some(name) = preset {
            let (key, canonical) = self.canonical_profile(profile)?;
            let mut landed = false;
            if let Some(list) = self.model_presets.get_mut(&key) {
                if let Some(existing) = list.iter_mut().find(|preset| preset.name == name) {
                    existing.profile = canonical.clone();
                    landed = true;
                }
            }
            if landed {
                return Ok(canonical);
            }
            // The preset vanished between the lookup and the write: keep the
            // edit in the base profile instead of dropping it.
            return self.upsert_model_profile(canonical);
        }
        self.upsert_model_profile(profile)
    }

    /// Save the edited values under a preset name and select it. The base
    /// profile keeps its earlier values, so "Default" still restores them.
    pub fn save_named_preset(
        &mut self,
        model_path: &str,
        name: &str,
        profile: ModelProfile,
    ) -> AppResult<()> {
        let name = name.trim();
        if name.is_empty() {
            return Err(AppError::message("Name the profile first."));
        }
        if name.chars().count() > 40 {
            return Err(AppError::message(
                "Use 40 characters or fewer for the profile name.",
            ));
        }
        let requested = profile_key(model_path)
            .ok_or_else(|| AppError::message("Choose a model before saving a profile."))?;
        let (key, profile) = self.canonical_profile(profile)?;
        if !path_matches(&requested, Path::new(&key)) {
            return Err(AppError::message("That profile belongs to another model."));
        }
        let list = self.model_presets.entry(key.clone()).or_default();
        match list
            .iter_mut()
            .find(|preset| preset.name.eq_ignore_ascii_case(name))
        {
            Some(existing) => {
                existing.name = name.to_string();
                existing.profile = profile;
            }
            None => list.push(ModelPreset {
                name: name.to_string(),
                profile,
            }),
        }
        list.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
        self.active_presets.insert(key, name.to_string());
        Ok(())
    }

    /// Save a named preset, remembering the pre-edit values as the global
    /// baseline when this is the model's first profile of any kind.
    pub fn save_first_preset(
        &mut self,
        model_path: &str,
        name: &str,
        profile: ModelProfile,
    ) -> AppResult<()> {
        if !self.has_any_model_profile(model_path) {
            self.capture_global_baseline(model_path);
        }
        self.save_named_preset(model_path, name, profile)
    }

    /// Put the source profile back to its saved values after a new preset was
    /// forked from edits that had already auto-saved into it. Saving under the
    /// selected preset's own name updates that preset, so it needs no restore.
    fn restore_preset_source(
        &mut self,
        model_path: &str,
        target_name: &str,
        source: &ModelPresetSource,
    ) -> AppResult<()> {
        if source
            .name
            .as_deref()
            .map(|name| name.trim().eq_ignore_ascii_case(target_name.trim()))
            .unwrap_or(false)
        {
            return Ok(());
        }
        let Some(key) = profile_key(model_path) else {
            return Ok(());
        };
        let Some(name) = source
            .name
            .as_deref()
            .map(str::trim)
            .filter(|name| !name.is_empty())
        else {
            // Default was the source. Put its saved base back, or drop the
            // auto-saved base so Default returns to the global baseline.
            match source.profile.clone() {
                Some(mut saved) => {
                    saved.normalize();
                    saved.model_path = key;
                    self.upsert_model_profile(saved)?;
                }
                None => {
                    self.model_profiles.retain(|existing_key, existing| {
                        existing_key != &key
                            && !path_matches(&existing.model_path, Path::new(&key))
                    });
                }
            }
            return Ok(());
        };
        let Some(mut saved) = source.profile.clone() else {
            return Ok(());
        };
        saved.normalize();
        saved.model_path = key.clone();
        if let Some(list) = self.model_presets.get_mut(&key) {
            if let Some(existing) = list.iter_mut().find(|preset| preset.name == name) {
                existing.profile = saved;
            }
        }
        Ok(())
    }

    /// Save a named preset and, when it is a new name, restore the profile the
    /// user started from so editing a draft never overwrites a saved profile.
    pub fn save_preset_from_source(
        &mut self,
        model_path: &str,
        name: &str,
        profile: ModelProfile,
        source: Option<&ModelPresetSource>,
    ) -> AppResult<()> {
        self.save_first_preset(model_path, name, profile)?;
        if let Some(source) = source {
            self.restore_preset_source(model_path, name, source)?;
        }
        Ok(())
    }

    /// Select a named preset (`None` = the base profile) and put its values on
    /// the active settings.
    pub fn select_model_preset(
        &mut self,
        model_path: &str,
        name: Option<&str>,
    ) -> AppResult<()> {
        let key = profile_key(model_path)
            .ok_or_else(|| AppError::message("Choose a model before selecting a profile."))?;
        match name.map(str::trim).filter(|name| !name.is_empty()) {
            Some(name) => {
                let exists = self
                    .model_presets
                    .get(&key)
                    .map(|list| list.iter().any(|preset| preset.name == name))
                    .unwrap_or(false);
                if !exists {
                    return Err(AppError::message("That profile no longer exists."));
                }
                self.active_presets.insert(key, name.to_string());
            }
            None => {
                self.active_presets.remove(&key);
            }
        }
        self.apply_profile_or_baseline(model_path);
        Ok(())
    }

    /// Delete one preset. The model falls back to its base profile or the
    /// global baseline.
    pub fn delete_named_preset(&mut self, model_path: &str, name: &str) -> AppResult<()> {
        let key = profile_key(model_path)
            .ok_or_else(|| AppError::message("Choose a model before deleting a profile."))?;
        let empty = match self.model_presets.get_mut(&key) {
            Some(list) => {
                list.retain(|preset| preset.name != name);
                list.is_empty()
            }
            None => false,
        };
        if empty {
            self.model_presets.remove(&key);
        }
        if self.active_presets.get(&key).map(String::as_str) == Some(name) {
            self.active_presets.remove(&key);
        }
        self.apply_profile_or_baseline(model_path);
        Ok(())
    }

    /// Delete one model's profiles: the base entry and every named preset.
    /// Returns true when something was removed.
    pub fn remove_model_profile(&mut self, model_path: &str) -> bool {
        let mut removed = false;
        let mut keys: Vec<String> = Vec::new();
        if let Some(found) = self.find_model_profile(model_path) {
            let found_key = profile_key(&found.model_path)
                .unwrap_or_else(|| found.model_path.clone());
            let before = self.model_profiles.len();
            self.model_profiles
                .retain(|key, profile| key != &found_key && profile.model_path != found.model_path);
            removed = self.model_profiles.len() != before;
            keys.push(found_key);
        }
        if let Some(key) = profile_key(model_path) {
            if !keys.contains(&key) {
                keys.push(key);
            }
        }
        for key in &keys {
            removed |= self.model_presets.remove(key).is_some();
            if self.active_presets.remove(key).is_some() {
                removed = true;
            }
        }
        removed
    }

    /// Apply a model's profile to the active values, when one exists. Returns
    /// the non-blocking warnings the caller should show the user.
    pub fn apply_model_profile(&mut self, model_path: &str) -> Vec<String> {
        let Some(mut profile) = self.effective_model_profile(model_path) else {
            return Vec::new();
        };
        // A field the profile has no opinion on uses the global baseline (or
        // the built-in default), never the value the previous model left. The
        // filled copy is applied but not saved, so the profile keeps its
        // missing fields and still follows a later baseline change.
        let inherited = self.baseline_profile(model_path);
        let mut applied = profile.clone();
        applied.absorb_missing_engine(&inherited);
        let warnings = applied.apply_to(self);
        // Persist the companion pruning, not the inherited values.
        profile.mmproj_path = applied.mmproj_path;
        profile.draft_model_path = applied.draft_model_path;
        profile.lora_adapters = applied.lora_adapters;
        // Write the pruned profile back where it came from so a missing
        // companion is not retried on every launch.
        let key = profile_key(&profile.model_path).unwrap_or_else(|| profile.model_path.clone());
        if key.trim().is_empty() {
            return warnings;
        }
        profile.model_path = key.clone();
        if let Some(name) = self.active_preset(model_path) {
            if let Some(existing) = self
                .model_presets
                .get_mut(&key)
                .and_then(|list| list.iter_mut().find(|preset| preset.name == name))
            {
                existing.profile = profile;
                return warnings;
            }
        }
        self.model_profiles.insert(key, profile);
        warnings
    }

    /// Remember the active engine values as the global baseline before a
    /// model's first profile takes them over. The values are what every
    /// untuned model of that engine used until now, so they must survive the
    /// profile edit.
    pub fn capture_global_baseline(&mut self, model_path: &str) {
        let target = ModelProfile::from_settings(self, model_path);
        self.capture_global_baseline_from(&target);
    }

    /// Same as [`capture_global_baseline`], with a snapshot taken earlier. A
    /// caller that already changed the active values (Auto-Tune) passes the
    /// snapshot from before the change.
    pub fn capture_global_baseline_from(&mut self, snapshot: &ModelProfile) {
        self.store_baseline_engine(snapshot);
        // The other engine's values are global too, but only when its active
        // model has no profile. A profiled model's values belong to it and must
        // never leak across engines.
        let (other_active, other_path) = if snapshot.is_gguf() {
            (self.model_path.trim(), "/__global_baseline__.jns")
        } else {
            (self.llama_model_path.trim(), "/__global_baseline__.gguf")
        };
        if !other_active.is_empty() && self.find_model_profile(other_active).is_some() {
            return;
        }
        let other = ModelProfile::from_settings(self, other_path);
        self.fill_baseline_engine(&other);
    }

    /// Give a baseline written by an older build its missing engine half. The
    /// active model of that engine has no profile, so its values are the global
    /// values the user had before profiles existed.
    pub fn fill_missing_baseline_engines(&mut self) {
        let mut halves = Vec::new();
        for path in [self.llama_model_path.clone(), self.model_path.clone()] {
            let path = path.trim().to_string();
            if path.is_empty() || self.find_model_profile(&path).is_some() {
                continue;
            }
            halves.push(ModelProfile::from_settings(self, &path));
        }
        for half in halves {
            self.fill_baseline_engine(&half);
        }
    }

    /// Write one engine half into the baseline, replacing it.
    fn store_baseline_engine(&mut self, snapshot: &ModelProfile) {
        match self.default_profile.as_mut() {
            Some(baseline) => baseline.absorb_engine(snapshot),
            None => self.default_profile = Some(ModelProfile::baseline_from(snapshot)),
        }
    }

    /// Fill the fields the baseline has no opinion on: a missing engine half,
    /// or a field added after the baseline was written.
    fn fill_baseline_engine(&mut self, snapshot: &ModelProfile) {
        match self.default_profile.as_mut() {
            Some(baseline) => baseline.absorb_missing_engine(snapshot),
            None => self.default_profile = Some(ModelProfile::baseline_from(snapshot)),
        }
    }

    /// The global baseline for a model's engine, with the built-in defaults for
    /// any value the baseline never saved.
    fn baseline_profile(&self, model_path: &str) -> ModelProfile {
        let mut baseline = self.default_profile.clone().unwrap_or_default();
        baseline.absorb_missing_engine(&ModelProfile::from_settings(
            &AppSettings::default(),
            model_path,
        ));
        baseline.model_path = model_path.trim().to_string();
        baseline
    }

    /// Apply the model's own profile, or the global baseline when it has none.
    /// The baseline is what "Save as Global Default" promotes, so a model that
    /// has never been tuned starts from the tuned baseline.
    pub fn apply_profile_or_baseline(&mut self, model_path: &str) -> Vec<String> {
        if self.effective_model_profile(model_path).is_some() {
            return self.apply_model_profile(model_path);
        }
        // An untuned model gets the global values of its own engine. When the
        // baseline has no half for that engine, the built-in defaults are the
        // only known global values, so they apply instead of leaving the last
        // model's values in place.
        let mut baseline = self.baseline_profile(model_path);
        baseline.apply_to(self)
    }

    /// Copy the active companion paths into an existing profile. Pairing from
    /// the Library drawer or rescaling a live LoRA must reach the saved
    /// profile, or the next selection would put the old pairing back.
    pub fn sync_profile_companions(&mut self, model_path: &str) {
        let Some(mut profile) = self.find_model_profile(model_path) else {
            return;
        };
        profile.updated_at = crate::util::now_ms();
        if model_path.trim().to_ascii_lowercase().ends_with(".jns") {
            // Janas keeps its companions beside the model and in the bundle;
            // llama.cpp-only fields never belong to a `.jns` profile.
            profile.mmproj_path = None;
            profile.draft_model_path = None;
            profile.lora_adapters = None;
        } else {
            profile.mmproj_path = Some(self.llama_mmproj_path.clone());
            profile.draft_model_path = Some(self.llama_draft_path.clone());
            profile.lora_adapters = Some(self.llama_loras.clone());
        }
        let key = profile_key(&profile.model_path).unwrap_or_else(|| profile.model_path.clone());
        if key.trim().is_empty() {
            return;
        }
        profile.model_path = key.clone();
        self.model_profiles.insert(key, profile);
    }

    /// Promote one model's settings to the baseline that new models and
    /// "Reset to Defaults" use.
    pub fn promote_global_profile(&mut self, model_path: &str) -> AppResult<ModelProfile> {
        let mut profile = match self.effective_model_profile(model_path) {
            Some(profile) => profile,
            None => {
                let path = expand_home(model_path.trim());
                if !path.is_file() {
                    return Err(AppError::message(format!(
                        "That model does not exist: {}",
                        path.display()
                    )));
                }
                ModelProfile::from_settings(self, &path.to_string_lossy())
            }
        };
        // The baseline holds what the model actually ran with, including the
        // values inherited from the previous baseline or the built-in default.
        let inherited = self.baseline_profile(model_path);
        profile.absorb_missing_engine(&inherited);
        profile.model_path.clear();
        profile.updated_at = crate::util::now_ms();
        // Companions belong to one model, never to the baseline: a promoted
        // projector would be applied to a model from another family.
        profile.mmproj_path = None;
        profile.draft_model_path = None;
        profile.lora_adapters = None;
        // Sampling belongs to the chat panel's own global store. A copy here
        // would never be applied, so it must not be written.
        profile.clear_sampling();
        self.default_profile = Some(profile.clone());
        Ok(profile)
    }
}

/// The default loopback port for the external OpenAI-compatible gateway. It is
/// intentionally not 8080/8081, so it never collides with either engine.
pub const DEFAULT_GATEWAY_PORT: u16 = 11_435;

pub const KV_CACHE_TYPES: [&str; 9] = [
    "f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1",
];

pub fn normalize_flash_attn(value: &str) -> String {
    match value.trim().to_ascii_lowercase().as_str() {
        "on" => "on".into(),
        "off" => "off".into(),
        _ => "auto".into(),
    }
}

/// Janas keeps its own three-way `--mtp` switch: auto, `--no-mtp`, or an
/// explicit MTP block file.
pub fn normalize_janas_mtp_mode(value: &str) -> String {
    match value.trim().to_ascii_lowercase().as_str() {
        "off" | "none" | "no" => "off".into(),
        "file" => "file".into(),
        _ => "auto".into(),
    }
}

/// llama.cpp enables MTP through `--spec-type draft-mtp`. A stored Janas-style
/// "file" value still means "use MTP" here, because llama.cpp takes the MTP
/// heads as its speculative draft model.
pub fn normalize_llama_mtp_mode(value: &str) -> String {
    match value.trim().to_ascii_lowercase().as_str() {
        "off" | "none" | "no" => "off".into(),
        "mtp" | "file" | "on" | "draft-mtp" => "mtp".into(),
        _ => "auto".into(),
    }
}

/// Which upstream release the automatic setup installs. Anything unrecognized
/// (including a settings file written before this field existed) stays on the
/// tested baseline instead of silently jumping to a daily build.
pub fn normalize_llama_update_channel(value: &str) -> String {
    match value.trim().to_ascii_lowercase().as_str() {
        "latest" | "upstream" | "nightly" => "latest".into(),
        _ => "baseline".into(),
    }
}

/// The GPU fallback rung is chosen by the supervisor, never by the user, so
/// anything unfamiliar falls back to the requested full-GPU launch.
pub fn normalize_llama_launch_step(value: &str) -> String {
    match value.trim().to_ascii_lowercase().as_str() {
        "host-kv" => "host-kv".into(),
        "cpu" => "cpu".into(),
        _ => "auto".into(),
    }
}

/// llama.cpp only moves a whole draft model, so its placement is a narrower
/// choice than Janas's `--drafts-on` device list.
pub fn normalize_draft_placement(value: &str) -> String {
    match value.trim().to_ascii_lowercase().as_str() {
        "cpu" => "cpu".into(),
        "gpu" => "gpu".into(),
        _ => "auto".into(),
    }
}

/// Trim, de-duplicate and clamp LoRA attachments. Empty paths disappear and a
/// non-finite scale becomes the 1.0 default, so an edited settings.json cannot
/// make the launch adapter emit `--lora-scaled path NaN`.
pub fn normalize_llama_loras(
    loras: &[crate::companions::LoraAttachment],
) -> Vec<crate::companions::LoraAttachment> {
    use std::collections::HashSet;
    let mut seen: HashSet<String> = HashSet::new();
    let mut out = Vec::new();
    for attachment in loras {
        let path = attachment.path.trim();
        if path.is_empty() {
            continue;
        }
        let canonical = expand_home(path).to_string_lossy().to_string();
        if !seen.insert(canonical) {
            continue;
        }
        let mut scale = attachment.scale;
        if !scale.is_finite() {
            scale = 1.0;
        }
        out.push(crate::companions::LoraAttachment {
            path: path.to_string(),
            scale: scale.clamp(0.0, 2.0),
        });
    }
    out
}

pub fn normalize_kv_cache(value: &str) -> String {
    let lower = value.trim().to_ascii_lowercase();
    if KV_CACHE_TYPES.contains(&lower.as_str()) {
        lower
    } else {
        "f16".into()
    }
}

pub fn normalize_janas_attention(value: &str) -> String {
    match value.trim().to_ascii_lowercase().as_str() {
        "exact" | "float" => "exact".into(),
        "fast" | "int16" => "fast".into(),
        _ => "auto".into(),
    }
}

pub fn normalize_janas_kv_cache(value: &str) -> String {
    match value.trim().to_ascii_lowercase().as_str() {
        "8" | "8-bit" | "8bit" => "8".into(),
        "16" | "16-bit" | "16bit" => "16".into(),
        "k8v4" => "k8v4".into(),
        "fp16" | "f16" => "fp16".into(),
        "bf16" => "bf16".into(),
        _ => "auto".into(),
    }
}

/// The bundle identifier the app shipped with before the MikroTitan rename.
/// Tauri derives the default config, data and cache folders from it.
pub const LEGACY_IDENTIFIER: &str = "dev.janas.studio";

/// The folder the previous identifier used beside `current`.
pub fn legacy_sibling(current: &Path) -> Option<PathBuf> {
    current
        .parent()
        .map(|parent| parent.join(LEGACY_IDENTIFIER))
}

/// Move the contents of the pre-rename profile into the renamed folder.
///
/// Entries the new profile already contains always win, so a second launch can
/// never overwrite a live profile. The old folder is removed only when every
/// entry moved, which keeps the migration non-destructive.
pub fn migrate_legacy_dir(current: &Path) -> bool {
    let Some(legacy) = legacy_sibling(current) else {
        return false;
    };
    if legacy == current || !legacy.is_dir() || fs::create_dir_all(current).is_err() {
        return false;
    }
    let Ok(entries) = fs::read_dir(&legacy) else {
        return false;
    };
    let mut moved = false;
    for entry in entries.flatten() {
        let target = current.join(entry.file_name());
        if target.exists() {
            // The webview may have already created an empty folder here.
            let reclaimable = target.is_dir()
                && fs::read_dir(&target)
                    .map(|mut entries| entries.next().is_none())
                    .unwrap_or(false)
                && fs::remove_dir(&target).is_ok();
            if !reclaimable {
                continue;
            }
        }
        if fs::rename(entry.path(), &target).is_ok() {
            moved = true;
        }
    }
    let _ = fs::remove_dir(&legacy);
    moved
}

fn remap_path(value: &mut String, from: &Path, to: &Path) {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return;
    }
    let source = Path::new(trimmed);
    let Ok(rest) = source.strip_prefix(from) else {
        return;
    };
    // A path that still exists was intentionally left in the old profile (the
    // new one already had that entry), so keep pointing at the real files.
    if source.exists() {
        return;
    }
    *value = to.join(rest).to_string_lossy().into_owned();
}

impl AppSettings {
    /// Rewrite the absolute paths that pointed into the pre-rename data
    /// folder. Paths the user chose elsewhere are left untouched.
    pub fn remap_data_paths(&mut self, legacy_data_dir: &Path, data_dir: &Path) {
        if legacy_data_dir == data_dir {
            return;
        }
        for value in [
            &mut self.models_dir,
            &mut self.model_path,
            &mut self.llama_model_path,
            &mut self.llama_mmproj_path,
            &mut self.llama_mtp_path,
            &mut self.llama_draft_path,
            &mut self.mtp_path,
            &mut self.draft_path,
            &mut self.janas_cache_dir,
        ] {
            remap_path(value, legacy_data_dir, data_dir);
        }
        for lora in &mut self.llama_loras {
            remap_path(&mut lora.path, legacy_data_dir, data_dir);
        }
        for bundle in &mut self.model_bundles {
            for value in [
                &mut bundle.main_model_path,
                &mut bundle.mmproj_path,
                &mut bundle.draft_model_path,
                &mut bundle.mtp_path,
            ] {
                remap_path(value, legacy_data_dir, data_dir);
            }
            for lora in &mut bundle.loras {
                remap_path(&mut lora.path, legacy_data_dir, data_dir);
            }
        }
        // Profile keys are canonical paths, so the key and the paths inside the
        // profile both move with the models folder.
        let profiles = std::mem::take(&mut self.model_profiles);
        let mut remapped = HashMap::with_capacity(profiles.len());
        for (mut key, mut profile) in profiles {
            remap_path(&mut key, legacy_data_dir, data_dir);
            remap_path(&mut profile.model_path, legacy_data_dir, data_dir);
            if let Some(value) = &mut profile.mmproj_path {
                remap_path(value, legacy_data_dir, data_dir);
            }
            if let Some(value) = &mut profile.draft_model_path {
                remap_path(value, legacy_data_dir, data_dir);
            }
            if let Some(loras) = &mut profile.lora_adapters {
                for lora in loras {
                    remap_path(&mut lora.path, legacy_data_dir, data_dir);
                }
            }
            remapped.insert(key, profile);
        }
        self.model_profiles = remapped;
        if let Some(profile) = &mut self.default_profile {
            remap_path(&mut profile.model_path, legacy_data_dir, data_dir);
            if let Some(value) = &mut profile.mmproj_path {
                remap_path(value, legacy_data_dir, data_dir);
            }
            if let Some(value) = &mut profile.draft_model_path {
                remap_path(value, legacy_data_dir, data_dir);
            }
            if let Some(loras) = &mut profile.lora_adapters {
                for lora in loras {
                    remap_path(&mut lora.path, legacy_data_dir, data_dir);
                }
            }
        }
    }
}

pub struct SettingsStore {
    path: PathBuf,
    settings: RwLock<AppSettings>,
}

impl SettingsStore {
    /// `legacy_data_dir` is the folder the previous bundle identifier used.
    /// Paths that profile saved are rewritten to `data_dir`.
    pub fn load(
        config_dir: PathBuf,
        data_dir: PathBuf,
        legacy_data_dir: Option<PathBuf>,
    ) -> AppResult<Self> {
        fs::create_dir_all(&config_dir)?;
        let default_models = data_dir.join("models");
        fs::create_dir_all(&default_models)?;

        let path = config_dir.join("settings.json");
        let mut defaults = AppSettings::default();
        defaults.models_dir = default_models.to_string_lossy().to_string();

        let mut settings = if path.exists() {
            match fs::read_to_string(&path)
                .ok()
                .and_then(|raw| serde_json::from_str::<AppSettings>(&raw).ok())
            {
                Some(stored) => stored,
                None => defaults,
            }
        } else {
            defaults
        };

        if let Some(legacy) = legacy_data_dir.as_deref() {
            settings.remap_data_paths(legacy, &data_dir);
        }

        if settings.models_dir.trim().is_empty() {
            settings.models_dir = default_models.to_string_lossy().to_string();
        }
        settings.migrate();
        settings.normalize();
        settings.clamp_gpu_layers_to_model();
        if settings.host.trim().is_empty() {
            settings.host = "127.0.0.1".into();
        }
        let _ = fs::create_dir_all(&settings.models_dir);

        // A first run is friendlier when an already-converted model is picked
        // up automatically instead of asking the user to type a path.
        if settings.model_path.trim().is_empty() {
            if let Some(first) = scan_models(&settings.models_dir, None, 3).into_iter().next() {
                settings.model_path = first.path;
            }
        }
        // A baseline from an older build may cover one engine only.
        settings.fill_missing_baseline_engines();

        let store = Self {
            path,
            settings: RwLock::new(settings),
        };
        let initial = store.get();
        let _ = store.persist(&initial);
        Ok(store)
    }

    pub fn get(&self) -> AppSettings {
        self.settings
            .read()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }

    pub fn save(&self, next: AppSettings) -> AppResult<AppSettings> {
        let mut clean = next;
        clean.normalize();
        // A payload from the webview (or a reset built from the frontend
        // defaults) may omit the revision. Stamping it here keeps a deliberate
        // CPU-only choice from being migrated again on the next launch.
        clean.settings_revision = SETTINGS_REVISION;
        clean.clamp_gpu_layers_to_model();
        clean.host = if clean.host.trim().is_empty() {
            "127.0.0.1".into()
        } else {
            clean.host.trim().to_string()
        };
        if clean.models_dir.trim().is_empty() {
            return Err(AppError::message("The models folder cannot be empty."));
        }
        fs::create_dir_all(clean.models_dir.trim())?;
        clean.models_dir = clean.models_dir.trim().to_string();

        {
            let mut guard = self
                .settings
                .write()
                .map_err(|_| AppError::message("Settings are locked by another operation."))?;
            self.persist(&clean)?;
            *guard = clean.clone();
        }
        Ok(clean)
    }

    fn persist(&self, settings: &AppSettings) -> AppResult<()> {
        let json = serde_json::to_string_pretty(settings)
            .map_err(|err| AppError::message(format!("Could not encode settings: {err}")))?;
        let tmp = self.path.with_extension("json.tmp");
        // The local API key and Hugging Face token live here, so the temporary
        // file is created owner-only before it is renamed into place.
        crate::util::write_private_temp(&tmp, json.as_bytes()).map_err(|err| {
            AppError::message(format!("Could not write the settings file: {err}"))
        })?;
        if fs::rename(&tmp, &self.path).is_err() {
            // Windows cannot rename over an existing file; write the existing
            // path directly and clean up the temporary file.
            let result = fs::write(&self.path, &json);
            let _ = fs::remove_file(&tmp);
            result.map_err(|err| {
                AppError::message(format!("Could not replace the settings file: {err}"))
            })?;
        }
        restrict_owner_only(&self.path);
        Ok(())
    }
}

/// Keep the settings file and its temporary copy readable only by the owner
/// where POSIX modes are available.
fn restrict_owner_only(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

pub fn expand_home(input: &str) -> PathBuf {
    let trimmed = input.trim();
    if let Some(rest) = trimmed.strip_prefix("~/") {
        let home = std::env::var("HOME")
            .or_else(|_| std::env::var("USERPROFILE"))
            .unwrap_or_default();
        return Path::new(&home).join(rest);
    }
    PathBuf::from(trimmed)
}

/// The app's managed `bin` directory, set once at startup. Tools downloaded
/// from the current Janas release are found here, so bare names work without
/// the user having to link them or add the folder to PATH.
static MANAGED_DIR: OnceLock<PathBuf> = OnceLock::new();

pub fn set_managed_dir(path: PathBuf) {
    let _ = MANAGED_DIR.set(path);
}

fn managed_binary(name: &str) -> Option<PathBuf> {
    let dir = MANAGED_DIR.get()?;
    let candidate = dir.join(name);
    candidate.is_file().then_some(candidate)
}

/// Resolve a binary specified either as a path or as a bare name on PATH.
pub fn resolve_binary(input: &str) -> Option<PathBuf> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return None;
    }
    let candidate = expand_home(trimmed);
    if candidate.components().count() > 1 || candidate.is_absolute() {
        return candidate.is_file().then_some(candidate);
    }

    let path_var = std::env::var_os("PATH")?;
    let mut names = vec![trimmed.to_string()];
    if cfg!(windows) && !trimmed.to_ascii_lowercase().ends_with(".exe") {
        names.push(format!("{trimmed}.exe"));
    }
    for dir in std::env::split_paths(&path_var) {
        for name in &names {
            let full = dir.join(name);
            if full.is_file() {
                return Some(full);
            }
        }
    }
    for name in &names {
        if let Some(full) = managed_binary(name) {
            return Some(full);
        }
    }
    None
}

#[derive(Debug, Clone, Serialize)]
pub struct BinaryProbe {
    pub ok: bool,
    pub resolved_path: Option<String>,
    pub version: Option<String>,
    pub message: String,
}

/// Run `<binary> --version` with a short deadline, then report what was found.
/// A non-zero exit is not fatal: many local tools only implement `--help`.
pub fn probe_binary(input: &str) -> BinaryProbe {
    let Some(path) = resolve_binary(input) else {
        return BinaryProbe {
            ok: false,
            resolved_path: None,
            version: None,
            message: "Not found on PATH or at this location.".into(),
        };
    };

    let mut command = Command::new(&path);
    command
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000);
    }

    let resolved = path.to_string_lossy().to_string();
    let Ok(mut child) = command.spawn() else {
        return BinaryProbe {
            ok: true,
            resolved_path: Some(resolved.clone()),
            version: None,
            message: "Binary found, but it could not be executed.".into(),
        };
    };

    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(50));
            }
            Ok(None) => {
                let _ = child.kill();
                break;
            }
            Err(_) => break,
        }
    }

    let output = child.wait_with_output().ok();
    let version = output
        .as_ref()
        .and_then(|out| {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            let text = if stdout.trim().is_empty() {
                stderr.to_string()
            } else {
                stdout.to_string()
            };
            text.lines()
                .map(str::trim)
                .find(|line| !line.is_empty())
                .map(|line| line.chars().take(120).collect::<String>())
        });

    BinaryProbe {
        ok: true,
        resolved_path: Some(resolved),
        version,
        message: "Binary found and executable.".into(),
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct LocalModel {
    pub name: String,
    pub path: String,
    pub size_bytes: u64,
}

/// Find `.jns` files under the models folder (and an explicitly selected file).
pub fn scan_models(dir: &str, extra_file: Option<&str>, max_depth: usize) -> Vec<LocalModel> {
    fn walk(dir: &Path, depth: usize, max_depth: usize, out: &mut Vec<LocalModel>) {
        if depth > max_depth || out.len() >= 200 {
            return;
        }
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, depth + 1, max_depth, out);
                continue;
            }
            if path
                .extension()
                .map(|ext| ext.eq_ignore_ascii_case("jns"))
                .unwrap_or(false)
            {
                let size_bytes = entry.metadata().map(|meta| meta.len()).unwrap_or(0);
                let name = path
                    .file_name()
                    .map(|name| name.to_string_lossy().to_string())
                    .unwrap_or_else(|| "model.jns".into());
                out.push(LocalModel {
                    name,
                    path: path.to_string_lossy().to_string(),
                    size_bytes,
                });
            }
        }
    }

    let mut found = Vec::new();
    if !dir.trim().is_empty() {
        walk(&expand_home(dir), 0, max_depth, &mut found);
    }
    if let Some(extra) = extra_file.filter(|value| !value.trim().is_empty()) {
        let path = expand_home(extra);
        let extra_name = path
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
            .unwrap_or_else(|| "model.jns".into());
        if path.is_file()
            && path
                .extension()
                .map(|ext| ext.eq_ignore_ascii_case("jns"))
                .unwrap_or(false)
            && !found.iter().any(|model| Path::new(&model.path) == path)
        {
            let size_bytes = fs::metadata(&path).map(|meta| meta.len()).unwrap_or(0);
            found.push(LocalModel {
                name: extra_name,
                path: path.to_string_lossy().to_string(),
                size_bytes,
            });
        }
    }

    let siblings: Vec<crate::mtp_head::JnsSibling> = found
        .iter()
        .map(|model| crate::mtp_head::JnsSibling {
            name: model.name.clone(),
            size_bytes: model.size_bytes,
        })
        .collect();
    found.retain(|model| {
        !crate::jns::is_vision_jns_name(&model.name)
            && !crate::mtp_head::is_detached_jns_head(&model.name, model.size_bytes, &siblings)
    });
    found.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    found
}

// ---------------------------------------------------------------------------
// Activation and cleanup helpers
// ---------------------------------------------------------------------------

/// Activate a local model and apply its profile. This is the one selection
/// path every caller shares: Library `Use`, the composer picker, Auto-Tune
/// follow-ups and the Local API Gateway's auto-switch.
pub fn activate_model(settings: &mut AppSettings, path: &str) -> AppResult<Vec<String>> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Err(AppError::message("Choose a model to load."));
    }
    let resolved = expand_home(trimmed);
    if !resolved.is_file() {
        return Err(AppError::message(format!(
            "That model does not exist: {}",
            resolved.display()
        )));
    }
    let text = resolved.to_string_lossy().to_string();
    if model_is_gguf(&text) {
        // llama.cpp owns the bundle rule and the profile companion override.
        return crate::companions::select_llama_model(settings, &text);
    }
    crate::companions::select_janas_model(settings, &text)
}

/// Write the values Auto-Tune just computed into the model's profile, creating
/// the profile when the model has none yet.
pub fn record_tuned_profile(settings: &mut AppSettings, model_path: &str) {
    let snapshot = ModelProfile::from_settings(settings, model_path);
    let mut profile = settings
        .effective_model_profile(model_path)
        .unwrap_or_else(|| snapshot.clone());
    profile.model_path = snapshot.model_path.clone();
    profile.updated_at = snapshot.updated_at;
    profile.preferred_engine = snapshot.preferred_engine;
    profile.parallel_slots = snapshot.parallel_slots;
    // Engine values are what Auto-Tune changed. A sampling override or
    // companion the profile already carries stays as it is.
    if snapshot.is_gguf() {
        profile.n_gpu_layers = snapshot.n_gpu_layers;
        profile.ctx_size = snapshot.ctx_size;
        profile.flash_attn = snapshot.flash_attn;
        profile.cache_type_k = snapshot.cache_type_k;
        profile.cache_type_v = snapshot.cache_type_v;
        profile.direct_cpu_moe = snapshot.direct_cpu_moe;
        profile.max_cpu_moe_threads = snapshot.max_cpu_moe_threads;
        profile.extra_llama_args = snapshot.extra_llama_args;
        if profile.mmproj_path.is_none() {
            profile.mmproj_path = snapshot.mmproj_path;
        }
        if profile.draft_model_path.is_none() {
            profile.draft_model_path = snapshot.draft_model_path;
        }
        if profile.lora_adapters.is_none() {
            profile.lora_adapters = snapshot.lora_adapters;
        }
    } else {
        profile.janas_ctx = snapshot.janas_ctx;
        profile.janas_attn = snapshot.janas_attn;
        profile.janas_kv = snapshot.janas_kv;
        profile.janas_extra_args = snapshot.janas_extra_args;
        profile.janas_ssd_streaming = snapshot.janas_ssd_streaming;
        profile.janas_cache_gib = snapshot.janas_cache_gib;
    }
    // Keep a selected preset selected: the tuned values belong to it.
    let _ = settings.save_profile_value(profile);
}

/// Remove every profile reference to a file that is about to be deleted. The
/// profile of the deleted model disappears; other profiles lose a companion
/// that pointed at it. Returns true when anything changed.
pub fn forget_model_profile_paths(settings: &mut AppSettings, target: &Path) -> bool {
    let before = settings.model_profiles.len();
    settings
        .model_profiles
        .retain(|_, profile| !path_matches(&profile.model_path, target));
    let mut changed = settings.model_profiles.len() != before;
    // Presets belong to the deleted model too.
    for key in settings.model_presets.keys().cloned().collect::<Vec<_>>() {
        if path_matches(&key, target) {
            settings.model_presets.remove(&key);
            settings.active_presets.remove(&key);
            changed = true;
        }
    }
    for key in settings.model_presets.keys().cloned().collect::<Vec<_>>() {
        let empty = {
            let list = settings.model_presets.get_mut(&key).expect("known key");
            let before = list.len();
            list.retain(|preset| !path_matches(&preset.profile.model_path, target));
            if list.len() != before {
                changed = true;
            }
            list.is_empty()
        };
        if empty {
            settings.model_presets.remove(&key);
            settings.active_presets.remove(&key);
        }
    }

    let mut prune = |profile: &mut ModelProfile| {
        for slot in [&mut profile.mmproj_path, &mut profile.draft_model_path] {
            if let Some(value) = slot.clone() {
                if path_matches(&value, target) {
                    *slot = Some(String::new());
                    changed = true;
                }
            }
        }
        if let Some(loras) = &mut profile.lora_adapters {
            let count = loras.len();
            loras.retain(|lora| !path_matches(&lora.path, target));
            changed |= loras.len() != count;
        }
    };
    for profile in settings.model_profiles.values_mut() {
        prune(profile);
    }
    if let Some(profile) = &mut settings.default_profile {
        prune(profile);
    }
    changed
}

/// Send profile warnings to the UI. `chat://notice` matches the chat's notice
/// event; `model://profile-notice` reaches the app shell, which is mounted even
/// when the Library started the selection.
pub fn emit_profile_notices(app: &tauri::AppHandle, warnings: &[String]) {
    use tauri::Emitter;
    for warning in warnings.iter().filter(|warning| !warning.trim().is_empty()) {
        let _ = app.emit(
            "chat://notice",
            serde_json::json!({
                "chat_id": "",
                "request_id": "",
                "message": warning,
                "level": "warning",
            }),
        );
        let _ = app.emit(
            "model://profile-notice",
            serde_json::json!({ "message": warning, "level": "warning" }),
        );
    }
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

/// The preset names for one model and the selected one, for the profile bar.
#[derive(Serialize)]
pub struct ModelPresetState {
    pub names: Vec<String>,
    pub active: Option<String>,
}

/// The profile the user started editing from before saving a new preset. The
/// panel sends it so a draft does not overwrite the profile it came from.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ModelPresetSource {
    pub name: Option<String>,
    pub profile: Option<ModelProfile>,
}

/// A preset command's answer: the saved settings, the values now in effect,
/// and the fresh preset list, so the panel updates in one round trip.
#[derive(Serialize)]
pub struct ModelPresetResult {
    pub settings: AppSettings,
    pub profile: Option<ModelProfile>,
    pub names: Vec<String>,
    pub active: Option<String>,
}

fn preset_result(settings: AppSettings, model_path: &str) -> ModelPresetResult {
    let (names, active) = settings.model_preset_list(model_path);
    let profile = settings.effective_model_profile(model_path);
    ModelPresetResult {
        settings,
        profile,
        names,
        active,
    }
}

#[tauri::command(rename_all = "snake_case")]
pub fn get_model_profile(
    store: State<'_, std::sync::Arc<SettingsStore>>,
    model_path: String,
) -> Option<ModelProfile> {
    store.get().effective_model_profile(&model_path)
}

#[tauri::command]
pub fn save_model_profile(
    store: State<'_, std::sync::Arc<SettingsStore>>,
    profile: ModelProfile,
) -> AppResult<()> {
    let mut settings = store.get();
    // The first profile for a model takes over values that were global until
    // now. Remember the values from before the edit, so an untuned model can
    // still get them back. The panel saves the profile before it writes the
    // edited settings for this reason.
    if !settings.has_any_model_profile(&profile.model_path) {
        settings.capture_global_baseline(&profile.model_path);
    }
    settings.save_profile_value(profile)?;
    store.save(settings).map(|_| ())
}

#[tauri::command(rename_all = "snake_case")]
pub fn list_model_presets(
    store: State<'_, std::sync::Arc<SettingsStore>>,
    model_path: String,
) -> ModelPresetState {
    let (names, active) = store.get().model_preset_list(&model_path);
    ModelPresetState { names, active }
}

/// Save the current values as a named preset and select it.
#[tauri::command(rename_all = "snake_case")]
pub fn save_model_preset(
    store: State<'_, std::sync::Arc<SettingsStore>>,
    model_path: String,
    name: String,
    profile: ModelProfile,
    source: Option<ModelPresetSource>,
) -> AppResult<ModelPresetResult> {
    let mut settings = store.get();
    settings.save_preset_from_source(&model_path, &name, profile, source.as_ref())?;
    // Put the preset's values on the active settings right away.
    settings.apply_profile_or_baseline(&model_path);
    let saved = store.save(settings)?;
    Ok(preset_result(saved, &model_path))
}

/// Switch to one preset without editing it.
#[tauri::command(rename_all = "snake_case")]
pub fn activate_model_preset(
    store: State<'_, std::sync::Arc<SettingsStore>>,
    model_path: String,
    name: Option<String>,
) -> AppResult<ModelPresetResult> {
    let mut settings = store.get();
    settings.select_model_preset(&model_path, name.as_deref())?;
    let saved = store.save(settings)?;
    Ok(preset_result(saved, &model_path))
}

#[tauri::command(rename_all = "snake_case")]
pub fn delete_model_preset(
    store: State<'_, std::sync::Arc<SettingsStore>>,
    model_path: String,
    name: String,
) -> AppResult<ModelPresetResult> {
    let mut settings = store.get();
    settings.delete_named_preset(&model_path, &name)?;
    let saved = store.save(settings)?;
    Ok(preset_result(saved, &model_path))
}

/// Delete a model's profile and put the global baseline back on the active
/// settings. A model that has no profile is reset too, so the button always
/// has an effect; with no saved baseline the built-in engine defaults apply.
/// Returns true when a profile entry was removed.
pub fn reset_profile(settings: &mut AppSettings, model_path: &str) -> bool {
    let removed = settings.remove_model_profile(model_path);
    let target = model_path.trim().to_string();
    if target.is_empty() {
        return removed;
    }
    // A missing engine half, or a field added after the baseline was written,
    // gets the built-in value, so Reset always has something to restore. The
    // baseline belongs to the model's engine, exactly like a profile.
    let mut baseline = settings.baseline_profile(&target);
    let _ = baseline.apply_to(settings);
    removed
}

#[tauri::command(rename_all = "snake_case")]
pub fn reset_model_profile(
    store: State<'_, std::sync::Arc<SettingsStore>>,
    model_path: String,
) -> AppResult<AppSettings> {
    let mut settings = store.get();
    reset_profile(&mut settings, &model_path);
    store.save(settings)
}

#[tauri::command]
pub fn list_model_profiles(
    store: State<'_, std::sync::Arc<SettingsStore>>,
) -> HashMap<String, ModelProfile> {
    let settings = store.get();
    let mut all = settings.model_profiles.clone();
    // A model whose only profile is a named preset must still show its badge.
    for (key, list) in &settings.model_presets {
        if !all.contains_key(key) {
            if let Some(preset) = list.first() {
                all.insert(key.clone(), preset.profile.clone());
            }
        }
    }
    all
}

/// Activate a `.gguf` or `.jns` model for the UI. The Library's Use action
/// calls this, so a profile is applied for both engines and never only for
/// llama.cpp.
#[tauri::command]
pub fn activate_local_model(
    app: tauri::AppHandle,
    store: State<'_, std::sync::Arc<SettingsStore>>,
    path: String,
) -> AppResult<AppSettings> {
    let mut settings = store.get();
    let warnings = activate_model(&mut settings, &path)?;
    let saved = store.save(settings)?;
    emit_profile_notices(&app, &warnings);
    Ok(saved)
}

/// Promote the active model's settings to the baseline for new models.
#[tauri::command(rename_all = "snake_case")]
pub fn save_global_default_profile(
    store: State<'_, std::sync::Arc<SettingsStore>>,
    model_path: String,
) -> AppResult<AppSettings> {
    let mut settings = store.get();
    settings.promote_global_profile(&model_path)?;
    store.save(settings)
}

// ---------------------------------------------------------------------------
// Remote Link profiles
// ---------------------------------------------------------------------------

#[tauri::command]
pub fn remote_list_profiles(
    store: State<'_, std::sync::Arc<SettingsStore>>,
) -> Vec<RemoteProfile> {
    store.get().remote_profiles
}

#[tauri::command]
pub fn remote_save_profile(
    store: State<'_, std::sync::Arc<SettingsStore>>,
    mut profile: RemoteProfile,
) -> AppResult<RemoteProfile> {
    profile.normalize();
    profile.base_url = remote::normalize_base_url(&profile.base_url)?;
    // Validate custom header names and values before saving so a bad header
    // fails in the editor instead of at connect time.
    remote::runtime_from_profile(&profile)?;
    if profile.name.is_empty() {
        profile.name = reqwest::Url::parse(&profile.base_url)
            .ok()
            .and_then(|url| url.host_str().map(str::to_string))
            .unwrap_or_else(|| "Remote endpoint".into());
    }
    if profile.name.chars().count() > 80 {
        profile.name = profile.name.chars().take(80).collect();
    }
    let mut settings = store.get();
    if profile.id.is_empty() {
        profile.id = uuid::Uuid::new_v4().simple().to_string();
    }
    match settings
        .remote_profiles
        .iter_mut()
        .find(|existing| existing.id == profile.id)
    {
        Some(existing) => *existing = profile.clone(),
        None => settings.remote_profiles.push(profile.clone()),
    }
    let active_still_exists = settings
        .active_remote_profile_id
        .as_deref()
        .and_then(|id| settings.remote_profile(id))
        .is_some();
    if !active_still_exists {
        settings.active_remote_profile_id = Some(profile.id.clone());
    }
    store.save(settings)?;
    Ok(profile)
}

#[tauri::command(rename_all = "snake_case")]
pub fn remote_delete_profile(
    store: State<'_, std::sync::Arc<SettingsStore>>,
    profile_id: String,
) -> AppResult<Vec<RemoteProfile>> {
    let mut settings = store.get();
    settings
        .remote_profiles
        .retain(|profile| profile.id != profile_id.trim());
    if settings.active_remote_profile_id.as_deref() == Some(profile_id.trim()) {
        settings.active_remote_profile_id = settings
            .remote_profiles
            .first()
            .map(|profile| profile.id.clone());
    }
    let saved = store.save(settings)?;
    Ok(saved.remote_profiles)
}

/// Test a profile without saving it. Every HTTP call runs in Rust; the webview
/// keeps its strict CSP.
#[tauri::command]
pub async fn remote_test_connection(
    mut profile: RemoteProfile,
) -> AppResult<remote::RemoteTestResult> {
    profile.normalize();
    profile.base_url = remote::normalize_base_url(&profile.base_url)?;
    remote::runtime_from_profile(&profile)?;
    remote::test_profile(&profile).await
}

#[tauri::command(rename_all = "snake_case")]
pub async fn remote_list_models(
    store: State<'_, std::sync::Arc<SettingsStore>>,
    profile_id: String,
) -> AppResult<Vec<remote::RemoteModelInfo>> {
    let profile = store
        .get()
        .remote_profile(&profile_id)
        .cloned()
        .ok_or_else(|| AppError::message("That Remote Link profile no longer exists."))?;
    remote::list_profile_models(&profile).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_old_settings_file_moves_the_untouched_zero_to_auto_offload() {
        let root = std::env::temp_dir().join(format!(
            "janas-settings-migrate-{}-{}",
            std::process::id(),
            crate::util::now_ms()
        ));
        let config = root.join("config");
        fs::create_dir_all(&config).expect("create settings folder");
        let mut old = serde_json::to_value(AppSettings::default()).expect("encode defaults");
        let object = old.as_object_mut().expect("settings object");
        object.insert("llama_gpu_layers".into(), serde_json::json!(0));
        object.insert(
            "models_dir".into(),
            serde_json::json!(root.join("models").to_string_lossy()),
        );
        object.remove("settings_revision");
        fs::write(
            config.join("settings.json"),
            serde_json::to_string_pretty(&old).expect("encode old settings"),
        )
        .expect("write old settings");

        let store = SettingsStore::load(config, root.join("data"), None).expect("load settings");
        assert_eq!(store.get().llama_gpu_layers, AUTO_GPU_LAYERS);
        assert_eq!(store.get().settings_revision, SETTINGS_REVISION);

        // A deliberate CPU-only choice saved by this build survives.
        let mut current = AppSettings::default();
        current.llama_gpu_layers = 0;
        current.migrate();
        assert_eq!(current.llama_gpu_layers, 0);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn old_settings_get_guardrail_defaults_and_clamp_to_500() {
        let old: AppSettings = serde_json::from_value(serde_json::json!({})).expect("old settings");
        assert_eq!(old.max_new_files_per_run, 25);
        assert_eq!(old.max_mutations_per_run, 60);
        assert_eq!(old.shell_new_file_spike_limit, 30);
        assert!(old.strict_read_before_edit);
        assert!(old.post_edit_syntax_check);

        let mut custom: AppSettings = serde_json::from_value(serde_json::json!({
            "max_new_files_per_run": 999,
            "max_mutations_per_run": 501,
            "shell_new_file_spike_limit": 600
        }))
        .expect("custom guardrails");
        custom.normalize();
        assert_eq!(custom.max_new_files_per_run, 500);
        assert_eq!(custom.max_mutations_per_run, 500);
        assert_eq!(custom.shell_new_file_spike_limit, 500);

        let mut disabled = AppSettings::default();
        disabled.max_new_files_per_run = 0;
        disabled.max_mutations_per_run = 0;
        disabled.shell_new_file_spike_limit = 0;
        disabled.normalize();
        assert_eq!(disabled.max_new_files_per_run, 0);
        assert_eq!(disabled.max_mutations_per_run, 0);
        assert_eq!(disabled.shell_new_file_spike_limit, 0);
    }

    #[test]
    fn janas_kv_modes_and_aliases_are_normalized() {
        for (raw, expected) in [
            ("auto", "auto"),
            ("8", "8"),
            ("8-bit", "8"),
            ("16", "16"),
            ("16-bit", "16"),
            ("k8v4", "k8v4"),
            ("K8V4", "k8v4"),
            ("fp16", "fp16"),
            ("f16", "fp16"),
            ("bf16", "bf16"),
            ("nonsense", "auto"),
        ] {
            assert_eq!(normalize_janas_kv_cache(raw), expected, "{raw}");
        }
        let mut settings = AppSettings::default();
        settings.janas_kv_cache = "K8V4".into();
        settings.normalize();
        assert_eq!(settings.janas_kv_cache, "k8v4");
    }

    #[test]
    fn engine_hosts_never_bind_the_lan_without_a_key() {
        let mut settings = AppSettings::default();
        settings.host = "0.0.0.0".into();
        let hosts = settings.engine_hosts(true);
        assert_eq!(hosts.bind, "127.0.0.1");
        assert_eq!(hosts.connect, "127.0.0.1");
        assert!(hosts
            .warning
            .expect("warning")
            .contains("Local API key"));

        settings.host = "192.168.1.20".into();
        settings.api_key = "local-secret".into();
        let hosts = settings.engine_hosts(true);
        assert_eq!(hosts.bind, "192.168.1.20");
        assert_eq!(hosts.connect, "192.168.1.20");
        assert!(hosts.warning.is_none());

        // IPv6 hosts stay usable in URLs; bare literals gain brackets.
        settings.host = "fe80::1".into();
        let hosts = settings.engine_hosts(true);
        assert_eq!(hosts.bind, "fe80::1");
        assert_eq!(hosts.connect, "[fe80::1]");
        assert!(hosts.warning.is_none());

        // A wildcard bind with a key stays reachable on loopback.
        settings.host = "0.0.0.0".into();
        let hosts = settings.engine_hosts(true);
        assert_eq!(hosts.bind, "0.0.0.0");
        assert_eq!(hosts.connect, "127.0.0.1");

        // llama.cpp splits --api-key on commas, so such a key is unusable.
        settings.api_key = "one,two".into();
        assert_eq!(settings.usable_engine_api_key(), "");
        let hosts = settings.engine_hosts(true);
        assert_eq!(hosts.bind, "127.0.0.1");
        assert_eq!(hosts.connect, "127.0.0.1");
        assert!(hosts.warning.expect("warning").contains("comma"));

        // A build that cannot enforce the key cannot bind the LAN either.
        settings.api_key = "local-secret".into();
        assert_eq!(settings.usable_engine_api_key(), "local-secret");
        let hosts = settings.engine_hosts(false);
        assert_eq!(hosts.bind, "127.0.0.1");
        assert!(hosts.warning.expect("warning").contains("--api-key"));

        // Loopback hosts work without a key, including a build without --api-key.
        settings.host = "localhost".into();
        settings.api_key.clear();
        let hosts = settings.engine_hosts(false);
        assert_eq!(hosts.bind, "localhost");
        assert_eq!(hosts.connect, "localhost");
        assert!(hosts.warning.is_none());

        // IPv6 loopback works with and without brackets in the setting.
        settings.host = "::1".into();
        let hosts = settings.engine_hosts(false);
        assert_eq!(hosts.bind, "::1");
        assert_eq!(hosts.connect, "[::1]");
        assert!(hosts.warning.is_none());
        settings.host = "[::1]".into();
        let hosts = settings.engine_hosts(false);
        assert_eq!(hosts.bind, "[::1]");
        assert_eq!(hosts.connect, "[::1]");
        assert_eq!(settings.base_url(), "http://[::1]:8080");
    }

    #[test]
    fn extra_engine_arguments_cannot_override_host_port_or_key() {
        let mut args: Vec<String> = [
            "--threads",
            "4",
            "--host",
            "0.0.0.0",
            "--host=0.0.0.0",
            "--port=9999",
            "--api-key",
            "injected",
            "--api-key=also-injected",
            "--api-key-file",
            "file.keys",
            "--api-key-file=other.keys",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        assert!(strip_managed_engine_args(&mut args));
        assert_eq!(
            args.iter().map(String::as_str).collect::<Vec<_>>(),
            ["--threads", "4"]
        );

        let mut clean: Vec<String> = ["--threads", "4"]
            .into_iter()
            .map(str::to_string)
            .collect();
        assert!(!strip_managed_engine_args(&mut clean));
        assert_eq!(
            clean.iter().map(String::as_str).collect::<Vec<_>>(),
            ["--threads", "4"]
        );
    }

    fn profile_root(tag: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "janas-profile-{tag}-{}-{}",
            std::process::id(),
            crate::util::now_ms()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create profile test root");
        root
    }

    #[test]
    fn a_profile_round_trips_through_json_and_fills_missing_fields() {
        let profile = ModelProfile {
            model_path: "/models/qwen.gguf".into(),
            updated_at: 42,
            preferred_engine: Some(EngineKind::Llama),
            n_gpu_layers: Some("auto".into()),
            ctx_size: Some(8_192),
            temperature: Some(0.4),
            ..ModelProfile::default()
        };
        let json = serde_json::to_string(&profile).expect("encode profile");
        let decoded: ModelProfile = serde_json::from_str(&json).expect("decode profile");
        assert_eq!(decoded, profile);

        // A profile written before newer fields existed still loads.
        let partial: ModelProfile =
            serde_json::from_str("{\"model_path\":\"/models/old.gguf\"}").expect("decode old profile");
        assert_eq!(partial.model_path, "/models/old.gguf");
        assert_eq!(partial.ctx_size, None);
        assert_eq!(partial.lora_adapters, None);
    }

    #[test]
    fn an_unlimited_max_reply_survives_normalisation() {
        let mut unlimited = ModelProfile {
            model_path: "/models/x.gguf".into(),
            max_tokens: Some(0),
            ..ModelProfile::default()
        };
        unlimited.normalize();
        assert_eq!(unlimited.max_tokens, Some(0), "0 means Unlimited");

        // No opinion stays absent, so the global max reply keeps applying.
        let mut unset = ModelProfile::default();
        unset.normalize();
        assert_eq!(unset.max_tokens, None);

        let mut bounded = ModelProfile {
            max_tokens: Some(9_999_999),
            ..ModelProfile::default()
        };
        bounded.normalize();
        assert_eq!(bounded.max_tokens, Some(1_048_576));
    }

    #[test]
    fn a_profile_applies_only_its_own_engine_values() {
        let root = profile_root("engine");
        let gguf = root.join("a.gguf");
        let jns = root.join("b.jns");
        fs::write(&gguf, b"gguf").expect("write gguf");
        fs::write(&jns, b"jns").expect("write jns");
        let gguf_text = gguf.to_string_lossy().to_string();
        let jns_text = jns.to_string_lossy().to_string();

        let mut settings = AppSettings::default();
        for path in [&gguf_text, &jns_text] {
            settings.model_profiles.insert(
                profile_key(path).expect("profile key"),
                ModelProfile {
                    model_path: path.clone(),
                    updated_at: 1,
                    ctx_size: Some(4_096),
                    janas_ctx: Some(2_048),
                    flash_attn: Some("on".into()),
                    janas_attn: Some("exact".into()),
                    ..ModelProfile::default()
                },
            );
        }
        settings.llama_ctx_size = 16_384;
        settings.ctx_size = 16_384;
        settings.llama_flash_attn = "auto".into();
        settings.janas_attention = "auto".into();

        assert!(settings.apply_model_profile(&gguf_text).is_empty());
        assert_eq!(settings.llama_ctx_size, 4_096);
        assert_eq!(settings.llama_flash_attn, "on");
        assert_eq!(settings.ctx_size, 16_384, "a GGUF profile must not move Janas");
        assert_eq!(settings.janas_attention, "auto");

        assert!(settings.apply_model_profile(&jns_text).is_empty());
        assert_eq!(settings.ctx_size, 2_048);
        assert_eq!(settings.janas_attention, "exact");
        assert_eq!(
            settings.llama_ctx_size, 4_096,
            "a .jns profile must not touch llama.cpp"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_missing_companion_is_pruned_with_a_warning() {
        let root = profile_root("missing");
        let main = root.join("main.gguf");
        let missing = root.join("gone-mmproj.gguf");
        fs::write(&main, b"gguf").expect("write main");
        let main_text = main.to_string_lossy().to_string();

        let mut settings = AppSettings::default();
        settings.llama_mmproj_path = "stale".into();
        settings.model_profiles.insert(
            profile_key(&main_text).expect("profile key"),
            ModelProfile {
                model_path: main_text.clone(),
                mmproj_path: Some(missing.to_string_lossy().to_string()),
                ..ModelProfile::default()
            },
        );

        let warnings = settings.apply_model_profile(&main_text);
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("vision projector"), "{}", warnings[0]);
        assert!(settings.llama_mmproj_path.is_empty());
        let stored = settings
            .find_model_profile(&main_text)
            .expect("profile stays");
        assert_eq!(stored.mmproj_path, Some(String::new()));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn deleting_a_model_removes_its_profile_and_its_companion_references() {
        let root = profile_root("delete");
        let main = root.join("main.gguf");
        let projector = root.join("mmproj.gguf");
        fs::write(&main, b"main").expect("write main");
        fs::write(&projector, b"mmproj").expect("write projector");
        let main_text = main.to_string_lossy().to_string();
        let projector_text = projector.to_string_lossy().to_string();

        let mut settings = AppSettings::default();
        settings.model_profiles.insert(
            profile_key(&main_text).expect("main key"),
            ModelProfile {
                model_path: main_text.clone(),
                mmproj_path: Some(projector_text.clone()),
                ..ModelProfile::default()
            },
        );
        settings.model_profiles.insert(
            profile_key(&projector_text).expect("projector key"),
            ModelProfile {
                model_path: projector_text.clone(),
                ..ModelProfile::default()
            },
        );

        let target = projector.canonicalize().expect("canonical projector");
        assert!(forget_model_profile_paths(&mut settings, &target));
        assert!(!settings.model_profiles.values().any(|profile| profile.model_path == projector_text));
        let main_profile = settings
            .find_model_profile(&main_text)
            .expect("the main profile stays");
        assert_eq!(main_profile.mmproj_path, Some(String::new()));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_moved_model_still_finds_its_profile_by_file_name() {
        let root = profile_root("moved");
        let original = root.join("sub").join("model.gguf");
        fs::create_dir_all(original.parent().expect("parent")).expect("create sub");
        fs::write(&original, b"gguf").expect("write original");
        let original_text = original.to_string_lossy().to_string();
        let mut settings = AppSettings::default();
        settings.model_profiles.insert(
            profile_key(&original_text).expect("key"),
            ModelProfile {
                model_path: original_text,
                ctx_size: Some(4_096),
                ..ModelProfile::default()
            },
        );

        let moved = root.join("model.gguf");
        fs::rename(&original, &moved).expect("move model");
        let found = settings
            .find_model_profile(&moved.to_string_lossy())
            .expect("fallback by file name");
        assert_eq!(found.ctx_size, Some(4_096));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn resetting_a_profile_restores_the_global_baseline() {
        let root = profile_root("reset");
        let main = root.join("main.gguf");
        fs::write(&main, b"gguf").expect("write main");
        let main_text = main.to_string_lossy().to_string();

        let mut settings = AppSettings::default();
        settings.llama_ctx_size = 2_048;
        settings.default_profile = Some(ModelProfile {
            ctx_size: Some(8_192),
            flash_attn: Some("on".into()),
            ..ModelProfile::default()
        });
        settings.model_profiles.insert(
            profile_key(&main_text).expect("key"),
            ModelProfile {
                model_path: main_text.clone(),
                ctx_size: Some(1_024),
                ..ModelProfile::default()
            },
        );

        assert!(reset_profile(&mut settings, &main_text));
        assert!(settings.find_model_profile(&main_text).is_none());
        assert_eq!(settings.llama_ctx_size, 8_192);
        assert_eq!(settings.llama_flash_attn, "on");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_first_profile_keeps_the_previous_global_values_for_untuned_models() {
        let root = profile_root("capture");
        let tuned = root.join("tuned.gguf");
        let other = root.join("other.gguf");
        fs::write(&tuned, b"gguf").expect("write tuned");
        fs::write(&other, b"gguf").expect("write other");
        let tuned_text = tuned.to_string_lossy().to_string();
        let other_text = other.to_string_lossy().to_string();

        let mut settings = AppSettings::default();
        settings.llama_ctx_size = 4_096;
        settings.llama_flash_attn = "on".into();

        // The panel saves the profile before it writes the edited settings.
        settings.capture_global_baseline(&tuned_text);
        settings
            .upsert_model_profile(ModelProfile {
                model_path: tuned_text.clone(),
                ctx_size: Some(32_768),
                ..ModelProfile::default()
            })
            .expect("profile");
        settings.llama_ctx_size = 32_768;

        // An untuned model gets the values from before the first profile.
        settings.apply_profile_or_baseline(&other_text);
        assert_eq!(settings.llama_ctx_size, 4_096);
        assert_eq!(settings.llama_flash_attn, "on");

        // The tuned model gets its own value back.
        settings.apply_profile_or_baseline(&tuned_text);
        assert_eq!(settings.llama_ctx_size, 32_768);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn named_presets_apply_their_own_engine_and_sampling_values() {
        let root = profile_root("presets");
        let main = root.join("presets.gguf");
        fs::write(&main, b"gguf").expect("write main");
        let main_text = main.to_string_lossy().to_string();

        let mut settings = AppSettings::default();
        settings
            .upsert_model_profile(ModelProfile {
                model_path: main_text.clone(),
                ctx_size: Some(4_096),
                ..ModelProfile::default()
            })
            .expect("base profile");
        settings
            .save_named_preset(
                &main_text,
                "fast",
                ModelProfile {
                    model_path: main_text.clone(),
                    ctx_size: Some(2_048),
                    temperature: Some(0.2),
                    ..ModelProfile::default()
                },
            )
            .expect("fast preset");
        settings
            .save_named_preset(
                &main_text,
                "long context",
                ModelProfile {
                    model_path: main_text.clone(),
                    ctx_size: Some(32_768),
                    temperature: Some(0.9),
                    ..ModelProfile::default()
                },
            )
            .expect("long preset");

        let (names, active) = settings.model_preset_list(&main_text);
        assert_eq!(names, vec!["fast".to_string(), "long context".to_string()]);
        assert_eq!(active.as_deref(), Some("long context"));

        settings
            .select_model_preset(&main_text, Some("fast"))
            .expect("select fast");
        assert_eq!(settings.llama_ctx_size, 2_048);
        assert_eq!(
            settings
                .effective_model_profile(&main_text)
                .expect("fast values")
                .temperature,
            Some(0.2)
        );

        settings
            .select_model_preset(&main_text, Some("long context"))
            .expect("select long");
        assert_eq!(settings.llama_ctx_size, 32_768);
        assert_eq!(
            settings
                .effective_model_profile(&main_text)
                .expect("long values")
                .temperature,
            Some(0.9)
        );

        // Default means the model's base profile.
        settings.select_model_preset(&main_text, None).expect("base");
        assert_eq!(settings.llama_ctx_size, 4_096);
        assert_eq!(
            settings
                .effective_model_profile(&main_text)
                .expect("base values")
                .temperature,
            None
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn the_first_preset_keeps_the_previous_global_values_for_untuned_models() {
        let root = profile_root("first-preset");
        let main = root.join("first.gguf");
        let other = root.join("other.gguf");
        fs::write(&main, b"gguf").expect("write main");
        fs::write(&other, b"gguf").expect("write other");
        let main_text = main.to_string_lossy().to_string();
        let other_text = other.to_string_lossy().to_string();

        let mut settings = AppSettings::default();
        settings.llama_ctx_size = 4_096;
        settings.llama_flash_attn = "on".into();

        // The model's first profile of any kind is a named preset.
        settings
            .save_first_preset(
                &main_text,
                "fast",
                ModelProfile {
                    model_path: main_text.clone(),
                    ctx_size: Some(2_048),
                    ..ModelProfile::default()
                },
            )
            .expect("preset");
        settings.apply_profile_or_baseline(&main_text);
        assert_eq!(settings.llama_ctx_size, 2_048);

        // Another model still gets the values from before the preset.
        settings.apply_profile_or_baseline(&other_text);
        assert_eq!(settings.llama_ctx_size, 4_096);
        assert_eq!(settings.llama_flash_attn, "on");
        assert_eq!(
            settings
                .default_profile
                .clone()
                .expect("baseline")
                .ctx_size,
            Some(4_096)
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn an_edit_while_a_preset_is_active_updates_only_that_preset() {
        let root = profile_root("preset-edit");
        let main = root.join("edit.gguf");
        fs::write(&main, b"gguf").expect("write main");
        let main_text = main.to_string_lossy().to_string();

        let mut settings = AppSettings::default();
        settings
            .upsert_model_profile(ModelProfile {
                model_path: main_text.clone(),
                ctx_size: Some(4_096),
                ..ModelProfile::default()
            })
            .expect("base profile");
        for (name, ctx) in [("fast", 2_048), ("long context", 32_768)] {
            settings
                .save_named_preset(
                    &main_text,
                    name,
                    ModelProfile {
                        model_path: main_text.clone(),
                        ctx_size: Some(ctx),
                        ..ModelProfile::default()
                    },
                )
                .expect("preset");
        }
        settings
            .select_model_preset(&main_text, Some("fast"))
            .expect("select fast");

        settings
            .save_profile_value(ModelProfile {
                model_path: main_text.clone(),
                ctx_size: Some(1_024),
                ..ModelProfile::default()
            })
            .expect("save edit");

        settings
            .select_model_preset(&main_text, Some("long context"))
            .expect("long");
        assert_eq!(settings.llama_ctx_size, 32_768);
        settings
            .select_model_preset(&main_text, Some("fast"))
            .expect("fast");
        assert_eq!(settings.llama_ctx_size, 1_024);
        settings.select_model_preset(&main_text, None).expect("base");
        assert_eq!(settings.llama_ctx_size, 4_096);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn resetting_a_model_removes_its_named_presets() {
        let root = profile_root("preset-reset");
        let main = root.join("reset.gguf");
        fs::write(&main, b"gguf").expect("write main");
        let main_text = main.to_string_lossy().to_string();

        let mut settings = AppSettings::default();
        settings
            .save_named_preset(
                &main_text,
                "fast",
                ModelProfile {
                    model_path: main_text.clone(),
                    ctx_size: Some(2_048),
                    ..ModelProfile::default()
                },
            )
            .expect("preset");
        assert!(reset_profile(&mut settings, &main_text));
        let (names, active) = settings.model_preset_list(&main_text);
        assert!(names.is_empty());
        assert_eq!(active, None);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn reset_fills_an_engine_half_the_baseline_never_saved() {
        let mut settings = AppSettings::default();
        settings.llama_ctx_size = 32_768;
        settings.default_profile = Some(ModelProfile {
            janas_ctx: Some(8_192),
            ..ModelProfile::default()
        });

        reset_profile(&mut settings, "/models/reset.gguf");

        assert_eq!(
            settings.llama_ctx_size, 16_384,
            "Reset must restore the context even when the baseline has no llama half"
        );
    }

    #[test]
    fn the_expert_cache_follows_the_model_profile() {
        let root = profile_root("expert-cache");
        let big = root.join("big.jns");
        let small = root.join("small.jns");
        fs::write(&big, b"jns").expect("write big");
        fs::write(&small, b"jns").expect("write small");
        let big_text = big.to_string_lossy().to_string();
        let small_text = small.to_string_lossy().to_string();

        let mut settings = AppSettings::default();
        settings.cache_gib = 0.0;
        settings
            .upsert_model_profile(ModelProfile {
                model_path: big_text.clone(),
                janas_ctx: Some(16_384),
                janas_cache_gib: Some(12.0),
                ..ModelProfile::default()
            })
            .expect("big profile");
        settings.default_profile = Some(ModelProfile {
            janas_ctx: Some(16_384),
            janas_cache_gib: Some(2.0),
            ..ModelProfile::default()
        });

        settings.apply_profile_or_baseline(&big_text);
        assert_eq!(settings.cache_gib, 12.0);

        // The small model has no profile: it gets the global cache, not 12.
        settings.apply_profile_or_baseline(&small_text);
        assert_eq!(settings.cache_gib, 2.0);

        // Reset the big model: the baseline cache comes back.
        assert!(reset_profile(&mut settings, &big_text));
        assert_eq!(settings.cache_gib, 2.0);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_profile_without_a_cache_uses_the_baseline_not_the_last_model() {
        let mut settings = AppSettings::default();
        settings.cache_gib = 12.0;
        settings.default_profile = Some(ModelProfile {
            janas_ctx: Some(8_192),
            janas_cache_gib: Some(0.0),
            ..ModelProfile::default()
        });
        let key = profile_key("/models/small.jns").expect("key");
        settings.model_profiles.insert(
            key,
            ModelProfile {
                model_path: "/models/small.jns".into(),
                janas_ctx: Some(4_096),
                ..ModelProfile::default()
            },
        );

        let warnings = settings.apply_model_profile("/models/small.jns");

        assert!(warnings.is_empty());
        assert_eq!(settings.ctx_size, 4_096);
        assert_eq!(
            settings.cache_gib, 0.0,
            "a missing cache follows the baseline, not the last model"
        );
    }

    #[test]
    fn an_untuned_model_of_either_engine_gets_the_global_values() {
        let root = profile_root("cross-engine");
        let janas = root.join("tuned.jns");
        let gguf = root.join("untuned.gguf");
        let other_janas = root.join("untuned.jns");
        fs::write(&janas, b"jns").expect("write janas");
        fs::write(&gguf, b"gguf").expect("write gguf");
        fs::write(&other_janas, b"jns").expect("write other janas");
        let janas_text = janas.to_string_lossy().to_string();
        let gguf_text = gguf.to_string_lossy().to_string();
        let other_text = other_janas.to_string_lossy().to_string();

        let mut settings = AppSettings::default();
        settings.llama_ctx_size = 4_096;
        settings.llama_flash_attn = "on".into();
        settings.ctx_size = 8_192;

        // The Janas model gets its first profile. The values from before that
        // edit become the global baseline for both engines.
        settings.capture_global_baseline(&janas_text);
        settings
            .upsert_model_profile(ModelProfile {
                model_path: janas_text.clone(),
                janas_ctx: Some(32_768),
                ..ModelProfile::default()
            })
            .expect("profile");
        settings.ctx_size = 32_768;

        // The edited Janas values must not reach a model of the other engine.
        settings.apply_profile_or_baseline(&janas_text);
        assert_eq!(settings.ctx_size, 32_768);
        settings.llama_ctx_size = 9_999;
        settings.llama_flash_attn = "off".into();

        // The untuned GGUF model gets the global llama.cpp values.
        settings.apply_profile_or_baseline(&gguf_text);
        assert_eq!(settings.llama_ctx_size, 4_096);
        assert_eq!(settings.llama_flash_attn, "on");

        // The profiled Janas model keeps its own value.
        settings.apply_profile_or_baseline(&janas_text);
        assert_eq!(settings.ctx_size, 32_768);

        // An untuned Janas model gets the global Janas values.
        settings.apply_profile_or_baseline(&other_text);
        assert_eq!(settings.ctx_size, 8_192);

        let baseline = settings.default_profile.clone().expect("baseline");
        assert_eq!(baseline.ctx_size, Some(4_096));
        assert_eq!(baseline.janas_ctx, Some(8_192));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_profiled_model_of_the_other_engine_does_not_leak_into_the_baseline() {
        let root = profile_root("no-leak");
        let profiled = root.join("profiled.gguf");
        let fresh = root.join("fresh.gguf");
        let janas = root.join("tuned.jns");
        fs::write(&profiled, b"gguf").expect("write profiled");
        fs::write(&fresh, b"gguf").expect("write fresh");
        fs::write(&janas, b"jns").expect("write janas");
        let profiled_text = profiled.to_string_lossy().to_string();
        let fresh_text = fresh.to_string_lossy().to_string();
        let janas_text = janas.to_string_lossy().to_string();

        let mut settings = AppSettings::default();
        settings.llama_model_path = profiled_text.clone();
        settings.llama_ctx_size = 99_999;
        settings.llama_flash_attn = "off".into();
        settings.ctx_size = 8_192;
        settings.model_profiles.insert(
            profile_key(&profiled_text).expect("key"),
            ModelProfile {
                model_path: profiled_text.clone(),
                ctx_size: Some(99_999),
                flash_attn: Some("off".into()),
                ..ModelProfile::default()
            },
        );

        // The Janas model gets its first profile while the active GGUF model
        // has a profile. Its values must not enter the global baseline.
        settings.capture_global_baseline(&janas_text);
        let baseline = settings.default_profile.clone().expect("baseline");
        assert_eq!(baseline.janas_ctx, Some(8_192));
        assert_eq!(
            baseline.ctx_size, None,
            "a profiled model's values must not leak across engines"
        );

        // An untuned GGUF model gets the built-in global values, not the
        // profiled model's values.
        settings.apply_profile_or_baseline(&fresh_text);
        assert_eq!(settings.llama_ctx_size, 16_384);
        assert_eq!(settings.llama_flash_attn, "auto");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn an_older_baseline_gains_the_missing_engine_from_an_untuned_model() {
        let mut settings = AppSettings::default();
        settings.llama_model_path = "/models/active.gguf".into();
        settings.llama_ctx_size = 4_096;
        settings.llama_flash_attn = "on".into();
        settings.default_profile = Some(ModelProfile {
            janas_ctx: Some(8_192),
            ..ModelProfile::default()
        });

        settings.fill_missing_baseline_engines();

        let baseline = settings.default_profile.expect("baseline");
        assert_eq!(baseline.janas_ctx, Some(8_192), "the saved half stays");
        assert_eq!(baseline.ctx_size, Some(4_096));
        assert_eq!(baseline.flash_attn.as_deref(), Some("on"));
    }

    #[test]
    fn reset_without_a_profile_restores_the_baseline() {
        let mut settings = AppSettings::default();
        settings.llama_ctx_size = 2_048;
        settings.llama_flash_attn = "off".into();
        settings.default_profile = Some(ModelProfile {
            ctx_size: Some(8_192),
            flash_attn: Some("on".into()),
            ..ModelProfile::default()
        });

        assert!(!reset_profile(&mut settings, "/models/never-saved.gguf"));
        assert_eq!(settings.llama_ctx_size, 8_192);
        assert_eq!(settings.llama_flash_attn, "on");
    }

    #[test]
    fn a_fresh_model_starts_from_the_promoted_global_baseline() {
        let root = profile_root("baseline");
        let main = root.join("fresh.gguf");
        let projector = root.join("mmproj.gguf");
        fs::write(&main, b"gguf").expect("write main");
        fs::write(&projector, b"mmproj").expect("write projector");
        let main_text = main.to_string_lossy().to_string();

        let mut settings = AppSettings::default();
        settings.llama_ctx_size = 16_384;
        settings.model_profiles.insert(
            profile_key(&main_text).expect("key"),
            ModelProfile {
                model_path: main_text.clone(),
                ctx_size: Some(12_288),
                flash_attn: Some("on".into()),
                temperature: Some(0.4),
                max_tokens: Some(0),
                mmproj_path: Some(projector.to_string_lossy().to_string()),
                ..ModelProfile::default()
            },
        );
        settings
            .promote_global_profile(&main_text)
            .expect("promote baseline");
        let baseline = settings.default_profile.clone().expect("baseline saved");
        assert_eq!(baseline.ctx_size, Some(12_288));
        assert_eq!(baseline.mmproj_path, None, "companions stay per model");
        assert_eq!(
            baseline.temperature, None,
            "the chat panel owns global sampling"
        );
        assert_eq!(baseline.max_tokens, None);

        // A model that has never been tuned now starts from the baseline.
        let fresh = root.join("other.gguf");
        fs::write(&fresh, b"gguf").expect("write fresh");
        let fresh_text = fresh.to_string_lossy().to_string();
        assert!(settings.apply_profile_or_baseline(&fresh_text).is_empty());
        assert_eq!(settings.llama_ctx_size, 12_288);
        assert_eq!(settings.llama_flash_attn, "on");
        assert!(settings.llama_mmproj_path.is_empty());
        assert!(
            settings.find_model_profile(&fresh_text).is_none(),
            "selecting a model does not create a profile by itself"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_saved_baseline_drops_its_sampling_values() {
        let mut settings = AppSettings::default();
        settings.default_profile = Some(ModelProfile {
            ctx_size: Some(8_192),
            temperature: Some(0.9),
            top_p: Some(0.5),
            top_k: Some(10),
            min_p: Some(0.1),
            repeat_penalty: Some(1.2),
            max_tokens: Some(0),
            ..ModelProfile::default()
        });

        settings.normalize();

        let baseline = settings.default_profile.expect("baseline stays");
        assert_eq!(baseline.ctx_size, Some(8_192), "engine values stay");
        assert_eq!(baseline.temperature, None);
        assert_eq!(baseline.top_p, None);
        assert_eq!(baseline.top_k, None);
        assert_eq!(baseline.min_p, None);
        assert_eq!(baseline.repeat_penalty, None);
        assert_eq!(baseline.max_tokens, None);
    }

    #[test]
    fn a_profile_survives_a_settings_store_round_trip() {
        let root = profile_root("store");
        let config = root.join("config");
        let data = root.join("data");
        let models = data.join("models");
        fs::create_dir_all(&models).expect("create models");
        let model = models.join("m.gguf");
        fs::write(&model, b"gguf").expect("write model");
        let model_text = model.to_string_lossy().to_string();

        let store = SettingsStore::load(config.clone(), data.clone(), None).expect("load store");
        let mut settings = store.get();
        settings.models_dir = models.to_string_lossy().to_string();
        settings
            .upsert_model_profile(ModelProfile {
                model_path: model_text.clone(),
                ctx_size: Some(4_096),
                temperature: Some(0.3),
                max_tokens: Some(0),
                ..ModelProfile::default()
            })
            .expect("upsert profile");
        settings
            .save_named_preset(
                &model_text,
                "fast",
                ModelProfile {
                    model_path: model_text.clone(),
                    ctx_size: Some(2_048),
                    ..ModelProfile::default()
                },
            )
            .expect("save preset");
        store.save(settings).expect("save settings");

        let reloaded = SettingsStore::load(config, data, None).expect("reload store");
        let (names, active) = reloaded.get().model_preset_list(&model_text);
        assert_eq!(names, vec!["fast".to_string()]);
        assert_eq!(active.as_deref(), Some("fast"));
        assert_eq!(
            reloaded
                .get()
                .effective_model_profile(&model_text)
                .expect("preset survives a restart")
                .ctx_size,
            Some(2_048)
        );
        let found = reloaded
            .get()
            .find_model_profile(&model_text)
            .expect("profile survives a restart");
        assert_eq!(found.ctx_size, Some(4_096));
        assert_eq!(found.temperature, Some(0.3));
        assert_eq!(
            found.max_tokens,
            Some(0),
            "an Unlimited reply survives a restart"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn hugging_face_token_is_trimmed_and_single_line() {
        let mut settings = AppSettings::default();
        settings.hf_token = " hf_abc\n def\t ".into();
        settings.normalize();
        assert_eq!(settings.hf_token, "hf_abcdef");
    }

    #[test]
    fn sandbox_mode_normalizes_to_a_known_value() {
        let mut settings = AppSettings::default();
        settings.agent_sandbox_mode = " STRICT ".into();
        settings.normalize();
        assert_eq!(settings.agent_sandbox_mode, "strict");

        settings.agent_sandbox_mode = "unknown".into();
        settings.normalize();
        assert_eq!(settings.agent_sandbox_mode, "off");
    }

    #[cfg(unix)]
    #[test]
    fn settings_file_is_owner_only() {
        use std::os::unix::fs::PermissionsExt;

        let root = std::env::temp_dir().join(format!(
            "janas-settings-perms-{}-{}",
            std::process::id(),
            crate::util::now_ms()
        ));
        let config = root.join("config");
        let store = SettingsStore::load(config.clone(), root.join("data"), None)
            .expect("settings store should load");
        store.save(store.get()).expect("settings should save");

        let path = config.join("settings.json");
        let mode = fs::metadata(&path)
            .expect("settings file")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "settings may contain secrets");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn scan_models_skips_mtp_heads_and_sidecars() {
        let root = std::env::temp_dir().join(format!(
            "janas-settings-mtp-scan-{}-{}",
            std::process::id(),
            crate::util::now_ms()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create models folder");
        fs::write(root.join("qwen4.jns"), vec![0u8; 400]).expect("write main");
        fs::write(root.join("qwen4-mtp.jns"), b"sidecar").expect("write sidecar");
        fs::write(root.join("qwen4-mtp-q4k.jns"), b"head").expect("write head");

        let found = scan_models(root.to_string_lossy().as_ref(), None, 3);
        let names: Vec<&str> = found.iter().map(|model| model.name.as_str()).collect();
        assert_eq!(names, vec!["qwen4.jns"]);

        let extra = scan_models(
            root.to_string_lossy().as_ref(),
            Some(root.join("qwen4-mtp.jns").to_string_lossy().as_ref()),
            3,
        );
        assert_eq!(extra.len(), 1);
        assert_eq!(extra[0].name, "qwen4.jns");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn scan_models_keeps_a_main_whose_name_carries_native_mtp() {
        let root = std::env::temp_dir().join(format!(
            "janas-settings-native-mtp-{}-{}",
            std::process::id(),
            crate::util::now_ms()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create models folder");
        let main = "Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q4_K_M.jns";
        fs::write(root.join(main), b"main").expect("write main");
        fs::write(root.join(format!("{}-mtp.jns", main.trim_end_matches(".jns"))), b"sidecar")
            .expect("write sidecar");

        let found = scan_models(root.to_string_lossy().as_ref(), None, 3);
        let names: Vec<&str> = found.iter().map(|model| model.name.as_str()).collect();
        assert_eq!(names, vec![main]);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn failed_save_keeps_the_previous_settings() {
        let root = std::env::temp_dir().join(format!(
            "janas-settings-failure-{}-{}",
            std::process::id(),
            crate::util::now_ms()
        ));
        fs::create_dir_all(&root).expect("create settings test root");
        let settings_path = root.join("settings.json");
        fs::create_dir(&settings_path).expect("make settings path a directory");
        let store = SettingsStore {
            path: settings_path,
            settings: RwLock::new(AppSettings::default()),
        };
        let next = AppSettings {
            models_dir: root.join("models").to_string_lossy().to_string(),
            ..AppSettings::default()
        };

        assert!(store.save(next).is_err(), "a failed write must be reported");
        assert!(
            store.get().models_dir.is_empty(),
            "in-memory settings must not change when persistence fails"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn promoting_a_profile_keeps_the_values_it_inherited() {
        let root = profile_root("promote-inherit");
        let model = root.join("model.jns");
        fs::write(&model, b"jns").expect("write model");
        let path = model.to_string_lossy().to_string();

        let mut settings = AppSettings::default();
        settings.default_profile = Some(ModelProfile {
            janas_ctx: Some(8_192),
            janas_cache_gib: Some(6.0),
            ..ModelProfile::default()
        });
        settings
            .upsert_model_profile(ModelProfile {
                model_path: path.clone(),
                // The profile never chose a cache: it inherited the baseline.
                janas_cache_gib: None,
                ..ModelProfile::default()
            })
            .expect("profile");

        settings.promote_global_profile(&path).expect("promote");
        let promoted = settings.default_profile.expect("baseline");
        assert_eq!(promoted.janas_cache_gib, Some(6.0));
        assert_eq!(promoted.janas_ctx, Some(8_192));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn saving_a_new_preset_keeps_the_source_preset_intact() {
        let root = profile_root("preset-fork");
        let main = root.join("fork.gguf");
        fs::write(&main, b"gguf").expect("write model");
        let path = main.to_string_lossy().to_string();

        let mut settings = AppSettings::default();
        settings.default_profile = Some(ModelProfile {
            ctx_size: Some(4_096),
            ..ModelProfile::default()
        });
        let fast_original = ModelProfile {
            model_path: path.clone(),
            ctx_size: Some(2_048),
            temperature: Some(0.2),
            ..ModelProfile::default()
        };
        settings
            .save_named_preset(&path, "fast", fast_original.clone())
            .expect("fast");

        // Editing while fast is selected auto-saves into fast.
        settings
            .save_profile_value(ModelProfile {
                model_path: path.clone(),
                ctx_size: Some(1_024),
                temperature: Some(0.5),
                ..ModelProfile::default()
            })
            .expect("auto-save");
        assert_eq!(
            settings
                .effective_model_profile(&path)
                .expect("fast edited")
                .ctx_size,
            Some(1_024)
        );

        // Saving the draft under a new name restores fast and leaves both
        // presets independent.
        settings
            .save_preset_from_source(
                &path,
                "long context",
                ModelProfile {
                    model_path: path.clone(),
                    ctx_size: Some(16_384),
                    temperature: Some(0.9),
                    ..ModelProfile::default()
                },
                Some(&ModelPresetSource {
                    name: Some("fast".into()),
                    profile: Some(fast_original),
                }),
            )
            .expect("fork");

        let fast = settings
            .model_presets
            .get(&profile_key(&path).expect("key"))
            .and_then(|list| list.iter().find(|preset| preset.name == "fast"))
            .expect("fast stays")
            .profile
            .clone();
        assert_eq!(fast.ctx_size, Some(2_048));
        assert_eq!(fast.temperature, Some(0.2));

        settings.select_model_preset(&path, Some("fast")).expect("fast");
        assert_eq!(settings.llama_ctx_size, 2_048);
        settings
            .select_model_preset(&path, Some("long context"))
            .expect("long");
        assert_eq!(settings.llama_ctx_size, 16_384);
        settings.select_model_preset(&path, None).expect("default");
        assert_eq!(settings.llama_ctx_size, 4_096);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn forking_from_default_drops_an_autosaved_base_but_keeps_the_baseline() {
        let root = profile_root("preset-fork-default");
        let main = root.join("default.gguf");
        fs::write(&main, b"gguf").expect("write model");
        let path = main.to_string_lossy().to_string();

        let mut settings = AppSettings::default();
        settings.default_profile = Some(ModelProfile {
            ctx_size: Some(4_096),
            ..ModelProfile::default()
        });
        // Editing Default auto-saved a base profile from the draft values.
        settings
            .upsert_model_profile(ModelProfile {
                model_path: path.clone(),
                ctx_size: Some(8_192),
                ..ModelProfile::default()
            })
            .expect("auto-saved base");

        settings
            .save_preset_from_source(
                &path,
                "long context",
                ModelProfile {
                    model_path: path.clone(),
                    ctx_size: Some(8_192),
                    ..ModelProfile::default()
                },
                Some(&ModelPresetSource {
                    name: None,
                    profile: None,
                }),
            )
            .expect("fork from default");

        assert!(
            settings.find_model_profile(&path).is_none(),
            "Default must return to the global baseline, not the draft base"
        );
        assert_eq!(
            settings.default_profile.as_ref().and_then(|p| p.ctx_size),
            Some(4_096),
            "saving another preset must not recapture the baseline"
        );
        settings.select_model_preset(&path, None).expect("default");
        assert_eq!(settings.llama_ctx_size, 4_096);
        settings
            .select_model_preset(&path, Some("long context"))
            .expect("long");
        assert_eq!(settings.llama_ctx_size, 8_192);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn forking_from_default_restores_a_saved_base_profile() {
        let root = profile_root("preset-fork-base");
        let main = root.join("base.gguf");
        fs::write(&main, b"gguf").expect("write model");
        let path = main.to_string_lossy().to_string();

        let mut settings = AppSettings::default();
        let base_original = ModelProfile {
            model_path: path.clone(),
            ctx_size: Some(6_144),
            ..ModelProfile::default()
        };
        settings
            .upsert_model_profile(base_original.clone())
            .expect("base");
        // Editing Default updates the base profile until the new preset is
        // saved under its own name.
        settings
            .save_profile_value(ModelProfile {
                model_path: path.clone(),
                ctx_size: Some(12_288),
                ..ModelProfile::default()
            })
            .expect("auto-save");
        settings
            .save_preset_from_source(
                &path,
                "large",
                ModelProfile {
                    model_path: path.clone(),
                    ctx_size: Some(12_288),
                    ..ModelProfile::default()
                },
                Some(&ModelPresetSource {
                    name: None,
                    profile: Some(base_original),
                }),
            )
            .expect("fork from default");

        assert_eq!(
            settings
                .find_model_profile(&path)
                .expect("base restored")
                .ctx_size,
            Some(6_144)
        );
        settings.select_model_preset(&path, None).expect("default");
        assert_eq!(settings.llama_ctx_size, 6_144);
        settings
            .select_model_preset(&path, Some("large"))
            .expect("large");
        assert_eq!(settings.llama_ctx_size, 12_288);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn saving_under_the_selected_preset_name_keeps_the_edits() {
        let root = profile_root("preset-update");
        let main = root.join("update.gguf");
        fs::write(&main, b"gguf").expect("write model");
        let path = main.to_string_lossy().to_string();

        let mut settings = AppSettings::default();
        let original = ModelProfile {
            model_path: path.clone(),
            ctx_size: Some(2_048),
            ..ModelProfile::default()
        };
        settings
            .save_named_preset(&path, "fast", original.clone())
            .expect("fast");
        settings
            .save_profile_value(ModelProfile {
                model_path: path.clone(),
                ctx_size: Some(1_024),
                ..ModelProfile::default()
            })
            .expect("edit");
        settings
            .save_preset_from_source(
                &path,
                "fast",
                ModelProfile {
                    model_path: path.clone(),
                    ctx_size: Some(1_024),
                    temperature: Some(0.4),
                    ..ModelProfile::default()
                },
                Some(&ModelPresetSource {
                    name: Some("fast".into()),
                    profile: Some(original),
                }),
            )
            .expect("update");

        let updated = settings
            .effective_model_profile(&path)
            .expect("updated fast");
        assert_eq!(updated.ctx_size, Some(1_024));
        assert_eq!(updated.temperature, Some(0.4));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn migration_drops_a_duplicate_base_profile_but_keeps_a_distinct_one() {
        let root = profile_root("duplicate-base-migration");
        let duplicate = root.join("duplicate.jns");
        let distinct = root.join("distinct.jns");
        fs::write(&duplicate, b"jns").expect("write duplicate model");
        fs::write(&distinct, b"jns").expect("write distinct model");
        let duplicate_path = duplicate.to_string_lossy().to_string();
        let distinct_path = distinct.to_string_lossy().to_string();

        let mut settings = AppSettings::default();
        settings.settings_revision = 1;
        settings.default_profile = Some(ModelProfile {
            janas_ctx: Some(16_384),
            janas_cache_gib: Some(0.0),
            ..ModelProfile::default()
        });
        settings.model_profiles.insert(
            profile_key(&duplicate_path).expect("duplicate key"),
            ModelProfile {
                model_path: duplicate_path.clone(),
                janas_ctx: Some(16_384),
                janas_cache_gib: Some(12.0),
                ..ModelProfile::default()
            },
        );
        settings.model_profiles.insert(
            profile_key(&distinct_path).expect("distinct key"),
            ModelProfile {
                model_path: distinct_path.clone(),
                janas_ctx: Some(4_096),
                janas_cache_gib: Some(12.0),
                ..ModelProfile::default()
            },
        );
        settings.model_presets.insert(
            profile_key(&duplicate_path).expect("preset key"),
            vec![ModelPreset {
                name: "big cache".into(),
                profile: ModelProfile {
                    model_path: duplicate_path.clone(),
                    janas_ctx: Some(16_384),
                    janas_cache_gib: Some(12.0),
                    temperature: Some(0.7),
                    ..ModelProfile::default()
                },
            }],
        );
        settings.model_presets.insert(
            profile_key(&distinct_path).expect("distinct preset key"),
            vec![ModelPreset {
                name: "small ctx".into(),
                profile: ModelProfile {
                    model_path: distinct_path.clone(),
                    janas_ctx: Some(4_096),
                    ..ModelProfile::default()
                },
            }],
        );
        settings
            .active_presets
            .insert(profile_key(&duplicate_path).expect("active key"), "big cache".into());

        settings.migrate();

        assert!(
            settings.find_model_profile(&duplicate_path).is_none(),
            "the duplicated base profile is removed so Default reaches the baseline"
        );
        assert!(
            settings.find_model_profile(&distinct_path).is_some(),
            "a base profile that differs from its presets is kept"
        );
        settings
            .select_model_preset(&duplicate_path, None)
            .expect("default");
        assert_eq!(settings.cache_gib, 0.0);
        settings
            .select_model_preset(&duplicate_path, Some("big cache"))
            .expect("preset");
        assert_eq!(settings.cache_gib, 12.0);
        let _ = fs::remove_dir_all(&root);
    }
}
