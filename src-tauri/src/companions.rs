//! Smart model companions: GGUF metadata inspection, vision-projector and
//! speculative-draft pairing, and saved model bundles.
//!
//! Everything here reads only the GGUF header, the key/value metadata block and
//! the tensor directory. Tensor payloads are never loaded, so inspecting a 60 GB
//! file costs the same as inspecting a 200 MB one: a few hundred kilobytes of
//! header reads.
//!
//! Two pairing rules are deliberate and non-negotiable:
//!
//! * A speculative draft model must share the main model's `general.architecture`
//!   **and** its exact vocabulary size. llama-server aborts on a mismatch.
//! * A vision projector is only auto-selected when it belongs to the same vision
//!   family, or sits beside the main model and no family can be read. Guessing
//!   across families is what makes llama-server exit at load time.
//! * A GGUF LoRA adapter is never a base model. It may only be attached to a
//!   model whose `general.architecture` matches, because llama.cpp refuses an
//!   adapter trained for a different graph.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::{self, File},
    io::{BufReader, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
    time::UNIX_EPOCH,
};

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Manager, State};

use crate::{
    error::{AppError, AppResult},
    settings::{expand_home, AppSettings, SettingsStore},
    util::now_ms,
};

// ---------------------------------------------------------------------------
// GGUF format constants
// ---------------------------------------------------------------------------

const TYPE_UINT8: u32 = 0;
const TYPE_INT8: u32 = 1;
const TYPE_UINT16: u32 = 2;
const TYPE_INT16: u32 = 3;
const TYPE_UINT32: u32 = 4;
const TYPE_INT32: u32 = 5;
const TYPE_FLOAT32: u32 = 6;
const TYPE_BOOL: u32 = 7;
const TYPE_STRING: u32 = 8;
const TYPE_ARRAY: u32 = 9;
const TYPE_UINT64: u32 = 10;
const TYPE_INT64: u32 = 11;
const TYPE_FLOAT64: u32 = 12;

const MAX_METADATA_ENTRIES: u64 = 1_000_000;
const MAX_KEY_BYTES: u64 = 16 * 1024;
const MAX_STRING_BYTES: u64 = 64 * 1024 * 1024;
const MAX_ARRAY_ENTRIES: u64 = 16_000_000;
const MAX_ARRAY_DEPTH: u8 = 8;
const MAX_TENSOR_COUNT: u64 = 200_000;
const MAX_TENSOR_NAME_BYTES: u64 = 4 * 1024;
const MAX_TENSOR_DIMS: u32 = 8;

const DRAFT_PARAMETER_LIMIT: u64 = 3_000_000_000;
const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// What a `.gguf` file is, as far as the studio can prove from its header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelRole {
    /// A standard text LLM.
    MainLlm,
    /// A multimodal LLM that expects a separate projector before it accepts images.
    VisionMain,
    /// A CLIP/SigLIP vision projector (`--mmproj`).
    Mmproj,
    /// A small same-family model that can draft tokens for a larger main model.
    DraftCandidate,
    /// A GGUF LoRA adapter. It changes a base model's weights and is never
    /// runnable on its own.
    LoraAdapter,
}

impl ModelRole {
    pub fn is_main(self) -> bool {
        matches!(self, ModelRole::MainLlm | ModelRole::VisionMain)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct GgufCompanionInfo {
    pub path: String,
    pub file_name: String,
    pub role: ModelRole,
    /// `general.architecture`, e.g. `qwen2`, `llama`, `gemma3`, `clip`.
    pub architecture: Option<String>,
    /// `general.name`, when the converter wrote one.
    pub name: Option<String>,
    /// `tokenizer.ggml.model`, e.g. `gpt2`, `llama`, `spm`.
    pub tokenizer_model: Option<String>,
    /// Exact vocabulary size: the token array count, else the embedding rows.
    pub vocab_size: Option<u32>,
    pub context_length: Option<u64>,
    /// `<architecture>.embedding_length`: the width of the hidden states. A
    /// cross-architecture drafter reads them, so the widths must agree.
    pub hidden_size: Option<u32>,
    /// `clip.vision.projection_dim`: the width a projector projects into. It
    /// must equal the text model's hidden size; llama.cpp exits with an
    /// `n_embd` mismatch otherwise, even within one vision family.
    pub projection_dim: Option<u32>,
    /// True when the header declares experts or the tensor table carries
    /// expert weights: Auto-Tune enables Direct CPU MoE for this model when
    /// it does not fit in VRAM.
    pub moe: bool,
    /// `<architecture>.expert_count`: routed experts, when declared.
    pub expert_count: Option<u32>,
    /// `<architecture>.expert_used_count`: active experts per token.
    pub expert_used_count: Option<u32>,
    /// Sum of every tensor's element count, read from the tensor directory.
    pub parameter_estimate: Option<u64>,
    pub byte_size: u64,
    pub quant: String,
    pub tensor_count: u32,
    /// How many tensors look like a vision tower (`mm.*`, `v.*`, `vision.*`).
    pub vision_tensor_count: u32,
    /// Metadata keys that identify a multimodal file.
    pub vision_markers: Vec<String>,
    /// Normalised family used for pairing (`qwen2.5-vl`, `gemma-3`, `llava`, …).
    pub vision_family: Option<String>,
    /// `<architecture>.nextn_predict_layers`, the MTP / NextN head count.
    /// llama.cpp creates the `draft-mtp` context only when this is non-zero,
    /// otherwise it exits with "model doesn't contain MTP layers".
    pub nextn_layers: u32,
    /// A detached MTP head (`mtp-*.gguf`) sitting beside this file, when one
    /// exists. The launch adapter pairs it automatically.
    pub mtp_head: Option<String>,
    /// `general.type`, e.g. `model` or `adapter`.
    pub general_type: Option<String>,
    /// `adapter.lora.alpha`, when the adapter declares one.
    pub adapter_alpha: Option<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompanionCandidate {
    pub path: String,
    pub file_name: String,
    pub architecture: Option<String>,
    pub vocab_size: Option<u32>,
    pub quant: String,
    pub parameter_estimate: Option<u64>,
    pub size_bytes: u64,
    pub score: i32,
    pub compatible: bool,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct VisionPairing {
    /// A projector that is currently bound in settings and still valid.
    pub bound_path: Option<String>,
    pub recommended: Option<CompanionCandidate>,
    /// Every local projector, best first. `compatible` says whether it may be
    /// paired with this main model without a family mismatch.
    pub candidates: Vec<CompanionCandidate>,
    /// True when the main model needs a projector but none is bound.
    pub missing: bool,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct MtpPairing {
    pub bound_path: Option<String>,
    pub recommended: Option<CompanionCandidate>,
    pub candidates: Vec<CompanionCandidate>,
    pub message: String,
}

/// One LoRA adapter bound to a base model, with the scale llama.cpp applies.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LoraAttachment {
    pub path: String,
    #[serde(default = "default_lora_scale")]
    pub scale: f32,
}

impl Default for LoraAttachment {
    fn default() -> Self {
        Self {
            path: String::new(),
            scale: default_lora_scale(),
        }
    }
}

pub fn default_lora_scale() -> f32 {
    1.0
}

/// The LoRA adapters a main model may use, and every local adapter with a
/// verdict. Adapters for another architecture are listed but marked
/// incompatible, so the reason is visible before llama-server is started.
#[derive(Debug, Clone, Serialize, Default)]
pub struct LoraPairing {
    /// Adapters bound in settings for this main model, with their scale.
    pub bound: Vec<LoraAttachment>,
    pub candidates: Vec<CompanionCandidate>,
    pub message: String,
    /// Combined bytes of the bound adapters.
    pub combined_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct DraftPairing {
    pub bound_path: Option<String>,
    pub recommended: Option<CompanionCandidate>,
    /// Every local draft-sized model, with an exact vocab/architecture check.
    pub candidates: Vec<CompanionCandidate>,
    /// True when a draft is bound.
    pub paired: bool,
    pub message: String,
    /// Bytes of the main model plus the best compatible draft.
    pub combined_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompanionCleanupItem {
    pub path: String,
    pub label: String,
    /// `sidecar`, `head` or `projector`.
    pub kind: String,
    pub size_bytes: Option<u64>,
    pub exists: bool,
    pub paired: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompanionPairing {
    /// `llama` for `.gguf`, `janas` for `.jns`.
    pub engine: String,
    pub main: GgufCompanionInfo,
    pub vision: VisionPairing,
    pub draft: DraftPairing,
    pub mtp: MtpPairing,
    pub lora: LoraPairing,
    /// Main + recommended projector + recommended draft + bound LoRAs.
    pub combined_size_bytes: u64,
    /// The same stack with llama.cpp's runtime and KV-cache headroom.
    pub estimated_runtime_bytes: u64,
    /// Resident system-RAM estimate for the full stack.
    pub estimated_ram_bytes: u64,
    /// VRAM estimate when every part is offloaded to the GPU.
    pub estimated_vram_bytes: u64,
    /// The download repository, when the library manifest knows it.
    pub repo: Option<String>,
    pub active_bundle_id: Option<String>,
    /// Companion sidecars and detached heads the drawer can unpair or delete.
    pub cleanup: Vec<CompanionCleanupItem>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct LibraryCompanions {
    /// Every inspected GGUF, including projectors and draft models.
    pub models: Vec<GgufCompanionInfo>,
    /// Pairing verdicts for the main models only.
    pub pairings: Vec<CompanionPairing>,
    pub warnings: Vec<String>,
}

/// A `(main, mmproj, draft, MTP head, draft_max)` tuple persisted in settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelBundle {
    pub id: String,
    pub name: String,
    pub main_model_path: String,
    pub mmproj_path: String,
    pub draft_model_path: String,
    /// A detached `mtp-*.gguf` head. It shares llama.cpp's single speculative
    /// slot with `draft_model_path`, so only one may be set.
    pub mtp_path: String,
    /// GGUF LoRA adapters applied to the main model, with their scales.
    #[serde(default)]
    pub loras: Vec<LoraAttachment>,
    pub draft_max_tokens: u32,
    pub draft_min_tokens: u32,
    pub draft_p_min: f32,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
}

impl Default for ModelBundle {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: String::new(),
            main_model_path: String::new(),
            mmproj_path: String::new(),
            draft_model_path: String::new(),
            mtp_path: String::new(),
            loras: Vec::new(),
            draft_max_tokens: 8,
            draft_min_tokens: 0,
            draft_p_min: 0.75,
            created_at_ms: 0,
            updated_at_ms: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct BundleCheck {
    pub ok: bool,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    pub main: Option<GgufCompanionInfo>,
    pub mmproj: Option<GgufCompanionInfo>,
    pub draft: Option<GgufCompanionInfo>,
    pub mtp: Option<GgufCompanionInfo>,
    pub loras: Vec<GgufCompanionInfo>,
    pub combined_size_bytes: u64,
    pub estimated_runtime_bytes: u64,
}

// ---------------------------------------------------------------------------
// GGUF reader
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct ParsedHeader {
    architecture: Option<String>,
    name: Option<String>,
    tokenizer_model: Option<String>,
    vocab_size: Option<u32>,
    context_length: Option<u64>,
    hidden_size: Option<u32>,
    projection_dim: Option<u32>,
    expert_count: Option<u32>,
    expert_used_count: Option<u32>,
    moe_tensors: bool,
    vision_markers: Vec<String>,
    /// `<architecture>.nextn_predict_layers`. llama.cpp gates the MTP context
    /// on this value alone, so it is the exact evidence a model can run
    /// `--spec-type draft-mtp` without a detached head file.
    nextn_layers: u32,
    /// Hugging Face pipeline tags (`general.tags`) that say the model takes
    /// images. A model whose vision tower ships in a separate mmproj carries
    /// no vision tensors of its own, so this is the only evidence it has.
    modality_tags: Vec<String>,
    clip_architecture: bool,
    /// `general.type`: `model` for weights, `adapter` for a LoRA.
    general_type: Option<String>,
    /// `adapter.type`: typically `lora`.
    adapter_type: Option<String>,
    /// `adapter.lora.alpha`, the LoRA scaling constant.
    adapter_alpha: Option<f32>,
    tensor_count: u32,
    vision_tensor_count: u32,
    parameter_estimate: u64,
    type_counts: BTreeMap<u32, u64>,
    token_embd_dims: Option<Vec<u64>>,
}

impl ParsedHeader {
    /// Same rule as `gguf::Metadata::is_moe`: at least two declared experts,
    /// or expert weights in the tensor table as fallback proof.
    fn is_moe(&self) -> bool {
        self.expert_count.map(|count| count >= 2).unwrap_or(false) || self.moe_tensors
    }
}

fn read_gguf<R: Read + Seek>(reader: &mut R) -> Result<ParsedHeader, String> {
    let mut magic = [0u8; 4];
    read_exact(reader, &mut magic)?;
    if &magic != b"GGUF" {
        return Err("this is not a GGUF file (missing GGUF header)".into());
    }

    let version = read_u32(reader)?;
    if !(2..=3).contains(&version) {
        return Err(format!(
            "unsupported GGUF version {version}; this build reads version 2 and 3 files"
        ));
    }
    let tensor_count = read_u64(reader)?;
    let metadata_count = read_u64(reader)?;
    if tensor_count > MAX_TENSOR_COUNT {
        return Err(format!(
            "tensor directory declares an unreasonable {tensor_count} tensors"
        ));
    }
    if metadata_count > MAX_METADATA_ENTRIES {
        return Err(format!(
            "metadata declares an unreasonable {metadata_count} entries"
        ));
    }

    let mut parsed = ParsedHeader::default();

    for _ in 0..metadata_count {
        let key_bytes = read_sized(reader, MAX_KEY_BYTES, "metadata key")?;
        let key = String::from_utf8_lossy(&key_bytes).to_string();
        let lower = key.to_ascii_lowercase();
        let value_type = read_u32(reader)?;

        if parsed.vision_markers.len() < 16
            && (lower.starts_with("clip.")
                || lower.contains("mmproj")
                || lower.contains("vision")
                || lower.contains("multimodal"))
        {
            parsed.vision_markers.push(key.clone());
        }

        if lower == "general.architecture" {
            parsed.architecture = read_string_value(reader, value_type, MAX_KEY_BYTES)?;
            if parsed
                .architecture
                .as_deref()
                .map(|arch| arch.eq_ignore_ascii_case("clip"))
                .unwrap_or(false)
            {
                parsed.clip_architecture = true;
            }
            continue;
        }

        if lower == "general.name" {
            parsed.name = read_string_value(reader, value_type, MAX_KEY_BYTES)?;
            continue;
        }

        if lower == "general.type" {
            parsed.general_type = read_string_value(reader, value_type, MAX_KEY_BYTES)?;
            continue;
        }

        if lower == "adapter.type" {
            parsed.adapter_type = read_string_value(reader, value_type, MAX_KEY_BYTES)?;
            continue;
        }

        // `adapter.lora.alpha` is the GGUF LoRA scaling constant. Reading it
        // gives a second, metadata-only way to recognise an adapter when
        // `general.type` is absent.
        if lower == "adapter.lora.alpha" {
            parsed.adapter_alpha = read_float_value(reader, value_type)?;
            continue;
        }

        if lower == "tokenizer.ggml.model" {
            parsed.tokenizer_model = read_string_value(reader, value_type, MAX_KEY_BYTES)?;
            continue;
        }

        // `general.tags` is the Hugging Face pipeline tag list, e.g.
        // `["unsloth", "image-text-to-text"]`. A model whose projector is a
        // separate mmproj file has no vision tensors to find and often no
        // `-VL` in its name, so this is the only signal that its GGUF accepts
        // images.
        if lower == "general.tags" {
            if value_type == TYPE_ARRAY {
                let inner_type = read_u32(reader)?;
                let count = read_u64(reader)?;
                if count > MAX_ARRAY_ENTRIES {
                    return Err(format!(
                        "general.tags declares an unreasonable {count} entries"
                    ));
                }
                if inner_type == TYPE_STRING {
                    for _ in 0..count {
                        if parsed.modality_tags.len() >= 32 {
                            skip_value(reader, inner_type, 1)?;
                            continue;
                        }
                        if let Some(tag) = read_bounded_string(reader, MAX_KEY_BYTES)? {
                            parsed.modality_tags.push(tag);
                        }
                    }
                } else {
                    skip_array_items(reader, inner_type, count, 1)?;
                }
            } else {
                skip_value(reader, value_type, 0)?;
            }
            continue;
        }

        // `<architecture>.nextn_predict_layers`: llama.cpp refuses to create
        // an MTP context when this is zero or absent.
        if lower.ends_with(".nextn_predict_layers") {
            if let Some(value) = read_unsigned_value(reader, value_type)? {
                if value > 0 && value <= u32::MAX as u64 {
                    parsed.nextn_layers = value as u32;
                }
            }
            continue;
        }

        // `<architecture>.context_length` and `general.context_length`.
        if lower.ends_with(".context_length") {
            if let Some(value) = read_unsigned_value(reader, value_type)? {
                if value > 0 {
                    parsed.context_length = Some(value);
                }
            }
            continue;
        }

        // `<architecture>.embedding_length` is the hidden size. Only the
        // top-level key counts; `clip.vision.embedding_length` is the tower's.
        if let Some(prefix) = lower.strip_suffix(".embedding_length") {
            if !prefix.contains('.') {
                if let Some(value) = read_unsigned_value(reader, value_type)? {
                    if value > 0 && value <= u32::MAX as u64 {
                        parsed.hidden_size = Some(value as u32);
                    }
                }
                continue;
            }
        }

        // A projector's output width. llama.cpp refuses the pair when this
        // differs from the text model's hidden size.
        if lower.ends_with(".projection_dim") {
            if let Some(value) = read_unsigned_value(reader, value_type)? {
                if value > 0 && value <= u32::MAX as u64 {
                    parsed.projection_dim = Some(value as u32);
                }
            }
            continue;
        }

        // MoE metadata: llama.cpp reads `<architecture>.expert_count` and
        // `<architecture>.expert_used_count`. Older converters wrote
        // `n_expert` / `num_experts` spellings, so accept those too.
        if lower == "expert_count"
            || lower.ends_with(".expert_count")
            || lower.ends_with(".n_expert")
            || lower.ends_with(".num_experts")
        {
            if let Some(value) = read_unsigned_value(reader, value_type)? {
                if value > 0 && value <= u32::MAX as u64 {
                    parsed.expert_count = Some(value as u32);
                }
            }
            continue;
        }

        if lower == "expert_used_count"
            || lower.ends_with(".expert_used_count")
            || lower.ends_with(".n_expert_used")
            || lower.ends_with(".num_experts_per_tok")
        {
            if let Some(value) = read_unsigned_value(reader, value_type)? {
                if value > 0 && value <= u32::MAX as u64 {
                    parsed.expert_used_count = Some(value as u32);
                }
            }
            continue;
        }

        // The token array can hold hundreds of thousands of strings. Record its
        // count, then skip the elements without allocating them.
        if lower == "tokenizer.ggml.tokens" {
            if value_type == TYPE_ARRAY {
                let inner_type = read_u32(reader)?;
                let count = read_u64(reader)?;
                if count > MAX_ARRAY_ENTRIES {
                    return Err(format!(
                        "tokenizer.ggml.tokens declares an unreasonable {count} entries"
                    ));
                }
                if parsed.vocab_size.is_none() && count > 0 && count <= u32::MAX as u64 {
                    parsed.vocab_size = Some(count as u32);
                }
                skip_array_items(reader, inner_type, count, 1)?;
            } else {
                skip_value(reader, value_type, 0)?;
            }
            continue;
        }

        skip_value(reader, value_type, 0)?;
    }

    // Read the tensor directory: name, dimensions, ggml type and offset. This
    // gives an exact parameter count and real evidence of a vision tower
    // without touching a single weight.
    for _ in 0..tensor_count {
        let name_bytes = read_sized(reader, MAX_TENSOR_NAME_BYTES, "tensor name")?;
        let name = String::from_utf8_lossy(&name_bytes).to_string();
        let lower_name = name.to_ascii_lowercase();

        let dims_count = read_u32(reader)?;
        if dims_count > MAX_TENSOR_DIMS {
            return Err(format!(
                "tensor {name} declares an unreasonable {dims_count} dimensions"
            ));
        }
        let mut dims = Vec::with_capacity(dims_count as usize);
        let mut elements: u64 = 1;
        for _ in 0..dims_count {
            let dim = read_u64(reader)?;
            dims.push(dim);
            elements = elements.saturating_mul(dim.max(1));
        }
        let ggml_type = read_u32(reader)?;
        let _offset = read_u64(reader)?;

        parsed.tensor_count = parsed.tensor_count.saturating_add(1);
        parsed.parameter_estimate = parsed.parameter_estimate.saturating_add(elements);
        *parsed.type_counts.entry(ggml_type).or_insert(0) += elements;

        if parsed.token_embd_dims.is_none()
            && (lower_name.contains("token_embd")
                || lower_name.contains("tok_embeddings")
                || lower_name.contains("word_embeddings"))
            && dims.len() >= 2
        {
            parsed.token_embd_dims = Some(dims.clone());
        }

        if parsed.vision_tensor_count < 64_000 && is_vision_tensor(&lower_name) {
            parsed.vision_tensor_count += 1;
            if parsed.vision_markers.len() < 16 {
                parsed.vision_markers.push(name);
            }
        }

        if lower_name.contains("_exps")
            || lower_name.contains(".exps.")
            || lower_name.contains("ffn_gate_inp")
        {
            parsed.moe_tensors = true;
        }
    }

    // The tensor directory is authoritative for the vocabulary when the
    // tokenizer array was absent (some projectors and pruned files).
    if parsed.vocab_size.is_none() {
        if let Some(dims) = parsed.token_embd_dims.as_ref() {
            if let Some(vocab) = dims.get(1).copied().filter(|value| *value > 0) {
                if vocab <= u32::MAX as u64 {
                    parsed.vocab_size = Some(vocab as u32);
                }
            }
        }
    }

    Ok(parsed)
}

fn is_vision_tensor(name: &str) -> bool {
    name.starts_with("mm.")
        || name.starts_with("v.")
        || name.starts_with("vision")
        || name.starts_with("v_blk")
        || name.starts_with("v_")
        || name.contains("mmproj")
}

/// Read one GGUF string (length prefix + bytes) when the type is already known.
fn read_bounded_string<R: Read + Seek>(
    reader: &mut R,
    max: u64,
) -> Result<Option<String>, String> {
    let length = read_u64(reader)?;
    if length > max {
        skip_bytes(reader, length)?;
        return Ok(None);
    }
    let length = usize::try_from(length).map_err(|_| "metadata string is too large".to_string())?;
    let mut bytes = vec![0u8; length];
    read_exact(reader, &mut bytes)?;
    Ok(Some(String::from_utf8_lossy(&bytes).trim().to_string()))
}

fn read_string_value<R: Read + Seek>(
    reader: &mut R,
    value_type: u32,
    max: u64,
) -> Result<Option<String>, String> {
    if value_type != TYPE_STRING {
        skip_value(reader, value_type, 0)?;
        return Ok(None);
    }
    read_bounded_string(reader, max)
}

/// Whether a Hugging Face pipeline tag says the model accepts images.
fn is_image_modality_tag(tag: &str) -> bool {
    matches!(
        tag.trim().to_ascii_lowercase().as_str(),
        "image-text-to-text" | "image-to-text" | "image-text" | "vision" | "multimodal"
    )
}

/// Read a numeric metadata value as `f32`. Integers are accepted because
/// converters have written `adapter.lora.alpha` both ways.
fn read_float_value<R: Read + Seek>(
    reader: &mut R,
    value_type: u32,
) -> Result<Option<f32>, String> {
    match value_type {
        TYPE_FLOAT32 => Ok(Some(f32::from_bits(read_u32(reader)?))),
        TYPE_FLOAT64 => Ok(Some(f64::from_bits(read_u64(reader)?) as f32)),
        TYPE_UINT8 | TYPE_INT8 | TYPE_UINT16 | TYPE_INT16 | TYPE_UINT32 | TYPE_INT32
        | TYPE_UINT64 | TYPE_INT64 => Ok(read_unsigned_value(reader, value_type)?
            .map(|value| value as f32)),
        other => {
            skip_value(reader, other, 0)?;
            Ok(None)
        }
    }
}

fn read_unsigned_value<R: Read + Seek>(
    reader: &mut R,
    value_type: u32,
) -> Result<Option<u64>, String> {
    match value_type {
        TYPE_UINT8 => Ok(Some(read_u8(reader)? as u64)),
        TYPE_INT8 => {
            let value = read_u8(reader)? as i8;
            Ok((value >= 0).then_some(value as u64))
        }
        TYPE_UINT16 => Ok(Some(read_u16(reader)? as u64)),
        TYPE_INT16 => {
            let value = read_u16(reader)? as i16;
            Ok((value >= 0).then_some(value as u64))
        }
        TYPE_UINT32 => Ok(Some(read_u32(reader)? as u64)),
        TYPE_INT32 => {
            let value = read_u32(reader)? as i32;
            Ok((value >= 0).then_some(value as u64))
        }
        TYPE_UINT64 => Ok(Some(read_u64(reader)?)),
        TYPE_INT64 => {
            let value = read_u64(reader)? as i64;
            Ok((value >= 0).then_some(value as u64))
        }
        TYPE_FLOAT32 => {
            let _ = read_u32(reader)?;
            Ok(None)
        }
        TYPE_FLOAT64 => {
            let _ = read_u64(reader)?;
            Ok(None)
        }
        TYPE_BOOL => {
            let _ = read_u8(reader)?;
            Ok(None)
        }
        other => {
            skip_value(reader, other, 0)?;
            Ok(None)
        }
    }
}

fn fixed_value_size(value_type: u32) -> Option<u64> {
    match value_type {
        TYPE_UINT8 | TYPE_INT8 | TYPE_BOOL => Some(1),
        TYPE_UINT16 | TYPE_INT16 => Some(2),
        TYPE_UINT32 | TYPE_INT32 | TYPE_FLOAT32 => Some(4),
        TYPE_UINT64 | TYPE_INT64 | TYPE_FLOAT64 => Some(8),
        _ => None,
    }
}

fn skip_value<R: Read + Seek>(reader: &mut R, value_type: u32, depth: u8) -> Result<(), String> {
    if depth > MAX_ARRAY_DEPTH {
        return Err("metadata arrays are nested too deeply".into());
    }
    if let Some(size) = fixed_value_size(value_type) {
        return skip_bytes(reader, size);
    }

    match value_type {
        TYPE_STRING => {
            let length = read_u64(reader)?;
            if length > MAX_STRING_BYTES {
                return Err(format!(
                    "metadata string declares an unreasonable {length} bytes"
                ));
            }
            skip_bytes(reader, length)
        }
        TYPE_ARRAY => {
            let inner_type = read_u32(reader)?;
            let count = read_u64(reader)?;
            if count > MAX_ARRAY_ENTRIES {
                return Err(format!(
                    "metadata array declares an unreasonable {count} entries"
                ));
            }
            skip_array_items(reader, inner_type, count, depth + 1)
        }
        other => Err(format!("unsupported GGUF metadata type {other}")),
    }
}

/// Skip `count` values of `inner_type` when the array header was already read.
fn skip_array_items<R: Read + Seek>(
    reader: &mut R,
    inner_type: u32,
    count: u64,
    depth: u8,
) -> Result<(), String> {
    if depth > MAX_ARRAY_DEPTH {
        return Err("metadata arrays are nested too deeply".into());
    }
    if let Some(size) = fixed_value_size(inner_type) {
        let bytes = size
            .checked_mul(count)
            .ok_or_else(|| "metadata array size overflowed".to_string())?;
        return skip_bytes(reader, bytes);
    }
    for _ in 0..count {
        skip_value(reader, inner_type, depth)?;
    }
    Ok(())
}

/// Read or seek past a run of bytes. Short skips stay in the BufReader buffer;
/// long runs seek, so a huge tokenizer or metadata blob never has to be read.
fn skip_bytes<R: Read + Seek>(reader: &mut R, length: u64) -> Result<(), String> {
    if length == 0 {
        return Ok(());
    }
    if length > 64 * 1024 {
        let offset = i64::try_from(length).map_err(|_| "metadata offset is too large".to_string())?;
        return reader
            .seek(SeekFrom::Current(offset))
            .map(|_| ())
            .map_err(|err| format!("could not skip GGUF metadata: {err}"));
    }
    let mut remaining = length;
    let mut scratch = [0u8; 8192];
    while remaining > 0 {
        let take = remaining.min(scratch.len() as u64) as usize;
        read_exact(reader, &mut scratch[..take])?;
        remaining -= take as u64;
    }
    Ok(())
}

fn read_sized<R: Read>(reader: &mut R, max: u64, label: &str) -> Result<Vec<u8>, String> {
    let length = read_u64(reader)?;
    if length > max {
        return Err(format!("{label} declares an unreasonable {length} bytes"));
    }
    let length = usize::try_from(length).map_err(|_| format!("{label} is too large"))?;
    let mut bytes = vec![0u8; length];
    read_exact(reader, &mut bytes)?;
    Ok(bytes)
}

fn read_exact<R: Read>(reader: &mut R, buffer: &mut [u8]) -> Result<(), String> {
    reader
        .read_exact(buffer)
        .map_err(|err| format!("unexpected end of GGUF metadata: {err}"))
}

fn read_u8<R: Read>(reader: &mut R) -> Result<u8, String> {
    let mut bytes = [0u8; 1];
    read_exact(reader, &mut bytes)?;
    Ok(bytes[0])
}

fn read_u16<R: Read>(reader: &mut R) -> Result<u16, String> {
    let mut bytes = [0u8; 2];
    read_exact(reader, &mut bytes)?;
    Ok(u16::from_le_bytes(bytes))
}

fn read_u32<R: Read>(reader: &mut R) -> Result<u32, String> {
    let mut bytes = [0u8; 4];
    read_exact(reader, &mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64<R: Read>(reader: &mut R) -> Result<u64, String> {
    let mut bytes = [0u8; 8];
    read_exact(reader, &mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

// ---------------------------------------------------------------------------
// Classification
// ---------------------------------------------------------------------------

fn ggml_type_name(value: u32) -> Option<&'static str> {
    Some(match value {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        25 => "I16",
        26 => "I32",
        27 => "I64",
        28 => "F64",
        29 => "IQ1_M",
        30 => "BF16",
        35 => "TQ1_0",
        36 => "TQ2_0",
        39 => "MXFP4",
        _ => return None,
    })
}

const QUANT_NAMES: &[&str] = &[
    "UD-Q6_K_XL",
    "UD-Q5_K_XL",
    "UD-Q4_K_XL",
    "UD-Q3_K_XL",
    "Q4_K_M",
    "Q4_K_S",
    "Q5_K_M",
    "Q5_K_S",
    "Q6_K",
    "Q8_0",
    "Q4_1",
    "Q4_0",
    "Q5_1",
    "Q3_K_M",
    "Q3_K_S",
    "Q3_K_L",
    "Q2_K",
    "IQ4_XS",
    "IQ4_NL",
    "IQ3_S",
    "MXFP4",
    "BF16",
    "F16",
];

fn quant_from_name(file_name: &str) -> Option<String> {
    let upper = file_name.to_ascii_uppercase();
    QUANT_NAMES
        .iter()
        .find(|token| upper.contains(**token))
        .map(|token| token.to_string())
}

/// Normalise a filename or model name to a comparable vision family.
fn detect_vision_family(text: &str) -> Option<String> {
    let lower = text.to_ascii_lowercase().replace('_', "-");
    let compact = lower.replace(' ', "-");
    let has = |needle: &str| compact.contains(needle);

    if has("qwen3-vl") {
        return Some("qwen3-vl".into());
    }
    if has("qwen2.5-vl") || has("qwen2-5-vl") {
        return Some("qwen2.5-vl".into());
    }
    if has("qwen2-vl") {
        return Some("qwen2-vl".into());
    }
    if has("qwen-vl") || has("qwen2.5vl") {
        return Some("qwen-vl".into());
    }
    if has("minicpm-v") || has("minicpmv") {
        return Some("minicpm-v".into());
    }
    if has("gemma-3") || has("gemma3") {
        return Some("gemma-3".into());
    }
    if has("mistral-small-3") || has("mistral-small3") {
        return Some("mistral-small-3".into());
    }
    if has("pixtral") {
        return Some("pixtral".into());
    }
    if has("llava") {
        return Some("llava".into());
    }
    if has("internvl") {
        return Some("internvl".into());
    }
    if has("moondream") {
        return Some("moondream".into());
    }
    if has("phi-4-multimodal") || has("phi4-multimodal") || has("phi-4-mm") {
        return Some("phi-4-multimodal".into());
    }
    if has("smolvlm") {
        return Some("smolvlm".into());
    }
    if has("idefics") {
        return Some("idefics".into());
    }
    if has("glm-4v") || has("glm4v") {
        return Some("glm-4v".into());
    }
    if has("granite-vision") || has("granite3.2-vision") {
        return Some("granite-vision".into());
    }
    if has("ovis") {
        return Some("ovis".into());
    }
    None
}

/// A filename that asks for a projector, with the Gemma-3 text-only sizes
/// excluded (1B and 270M have no vision tower).
fn filename_expects_vision(file_name: &str, parameters: Option<u64>) -> Option<String> {
    let family = detect_vision_family(file_name)?;
    if family == "gemma-3" {
        let text_only = parameters.map(|value| value < 2_500_000_000).unwrap_or(false);
        if text_only {
            return None;
        }
    }
    Some(family)
}

/// True when the header describes a LoRA adapter instead of weights.
///
/// `general.type = "adapter"` and `adapter.type = "lora"` are authoritative.
/// Older converters drop both keys; `adapter.lora.alpha` or a `*.lora*.gguf`
/// name then stands in, but only for a file with no vocabulary and no
/// projector markers, so a base model or an mmproj is never misclassified.
fn is_lora_adapter_file(
    file_name: &str,
    general_type: Option<&str>,
    adapter_type: Option<&str>,
    adapter_alpha: Option<f32>,
    vocab_size: Option<u32>,
    clip_architecture: bool,
    vision_tensor_count: u32,
) -> bool {
    let lower = file_name.to_ascii_lowercase();
    if lower.contains("mmproj") || clip_architecture {
        return false;
    }
    let general_says_adapter = general_type
        .map(|value| value.trim().eq_ignore_ascii_case("adapter"))
        .unwrap_or(false);
    if general_says_adapter {
        return true;
    }
    if adapter_type
        .map(|value| value.trim().eq_ignore_ascii_case("lora"))
        .unwrap_or(false)
    {
        return true;
    }
    if adapter_alpha.is_some() {
        return true;
    }
    let general_absent = general_type
        .map(|value| {
            let value = value.trim();
            value.is_empty() || value.eq_ignore_ascii_case("unknown")
        })
        .unwrap_or(true);
    let name_says_lora = lower.contains(".lora")
        || lower.contains("-lora")
        || lower.contains("_lora")
        || lower.contains("lora-")
        || lower.contains("lora_");
    // A real adapter has no tokenizer and no vision tensors. The name alone
    // must never turn a runnable model into an adapter.
    general_absent && name_says_lora && vocab_size.is_none() && vision_tensor_count == 0
}

fn classify(
    lora_adapter: bool,
    file_name: &str,
    architecture: Option<&str>,
    name: Option<&str>,
    vocab_size: Option<u32>,
    vision_tensor_count: u32,
    vision_markers: &[String],
    modality_tags: &[String],
    clip_architecture: bool,
    parameters: Option<u64>,
) -> (ModelRole, Option<String>) {
    if lora_adapter {
        return (ModelRole::LoraAdapter, None);
    }
    let lower = file_name.to_ascii_lowercase();
    let haystack = format!(
        "{} {}",
        file_name,
        name.unwrap_or_default()
    );

    let family = detect_vision_family(&haystack);
    let is_mmproj_name = lower.contains("mmproj");
    let clip_arch = clip_architecture
        || architecture
            .map(|arch| arch.eq_ignore_ascii_case("clip"))
            .unwrap_or(false);
    let looks_like_projector = is_mmproj_name
        || clip_arch
        || (vocab_size.is_none()
            && vision_tensor_count > 0
            && vision_markers.iter().any(|marker| {
                let marker = marker.to_ascii_lowercase();
                marker.contains("clip") || marker.contains("vision")
            }));

    if looks_like_projector {
        return (ModelRole::Mmproj, family);
    }

    let metadata_says_vision = !vision_markers.is_empty() && vision_tensor_count > 0;
    let name_says_vision = filename_expects_vision(&haystack, parameters).is_some();
    // A model whose vision tower ships as a separate mmproj has no vision
    // tensors of its own and often no `-VL` in its name; the tag is the only
    // thing that says it accepts images.
    let tags_say_vision = modality_tags.iter().any(|tag| is_image_modality_tag(tag));
    if metadata_says_vision || name_says_vision || tags_say_vision {
        let family = family.or_else(|| filename_expects_vision(&haystack, parameters));
        return (ModelRole::VisionMain, family);
    }

    if let Some(parameters) = parameters {
        if parameters > 0 && parameters <= DRAFT_PARAMETER_LIMIT && vocab_size.is_some() {
            return (ModelRole::DraftCandidate, None);
        }
    }

    (ModelRole::MainLlm, None)
}

fn role_label(role: ModelRole) -> &'static str {
    match role {
        ModelRole::MainLlm => "main model",
        ModelRole::VisionMain => "vision model",
        ModelRole::Mmproj => "vision projector",
        ModelRole::DraftCandidate => "draft model",
        ModelRole::LoraAdapter => "LoRA adapter",
    }
}

// ---------------------------------------------------------------------------
// Inspection
// ---------------------------------------------------------------------------

struct CachedInfo {
    len: u64,
    modified_ms: u128,
    info: GgufCompanionInfo,
}

static INFO_CACHE: OnceLock<Mutex<HashMap<PathBuf, CachedInfo>>> = OnceLock::new();

fn cache() -> &'static Mutex<HashMap<PathBuf, CachedInfo>> {
    INFO_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn modified_ms(path: &Path) -> u128 {
    fs::metadata(path)
        .and_then(|meta| meta.modified())
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|duration| duration.as_millis())
        .unwrap_or(0)
}

/// True when an mmproj GGUF sits next to this file and plausibly belongs to
/// it. Repositories that ship the vision tower separately (Qwen3.5, Gemma 3,
/// most `-VL` conversions) put the projector in the same folder, often with no
/// `general.tags` on the weights to say so. Without this the main model looks
/// text-only and every projector pairing is rejected as "a main model".
fn sibling_projector_for(path: &Path, file_name: &str) -> bool {
    let Some(dir) = path.parent() else {
        return false;
    };
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    let mut projectors = Vec::new();
    let mut mains = 0usize;
    for entry in entries.flatten() {
        let sibling = entry.path();
        if !sibling.is_file() {
            continue;
        }
        let Some(name) = sibling
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
        else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        if !lower.ends_with(".gguf") {
            continue;
        }
        if lower.contains("mmproj") {
            projectors.push(name);
        } else {
            mains += 1;
        }
    }
    if projectors.is_empty() {
        return false;
    }
    // One weights file beside its projector is a self-contained repo layout,
    // even when the projector is called `mmproj-F16.gguf`. In a folder holding
    // many models, require shared naming so a stray projector does not turn
    // every model there into a vision model.
    mains <= 1 || projectors.iter().any(|projector| token_overlap(file_name, projector) >= 2)
}

fn inspect_path(path: &Path, use_cache: bool) -> AppResult<GgufCompanionInfo> {
    let metadata = fs::metadata(path).map_err(|err| {
        AppError::message(format!(
            "Could not read {}: {err}",
            path.display()
        ))
    })?;
    if !metadata.is_file() {
        return Err(AppError::message(format!(
            "{} is not a file.",
            path.display()
        )));
    }
    let key = path.to_path_buf();
    let stamp = (metadata.len(), modified_ms(path));
    if use_cache {
        if let Ok(guard) = cache().lock() {
            if let Some(cached) = guard.get(&key) {
                if cached.len == stamp.0 && cached.modified_ms == stamp.1 {
                    let mut info = cached.info.clone();
                    // The cache key covers the weights file only. A head that
                    // was downloaded beside it afterwards must still appear,
                    // so this one directory lookup stays outside the cache.
                    info.mtp_head = sibling_mtp_head(&path.to_string_lossy());
                    return Ok(info);
                }
            }
        }
    }

    let file = File::open(path).map_err(|err| {
        AppError::message(format!(
            "Could not open {} to read its GGUF header: {err}",
            path.display()
        ))
    })?;
    let parsed = read_gguf(&mut BufReader::with_capacity(256 * 1024, file)).map_err(|err| {
        AppError::message(format!(
            "Could not read GGUF metadata from {}: {err}",
            path.display()
        ))
    })?;

    let file_name = path
        .file_name()
        .map(|value| value.to_string_lossy().to_string())
        .unwrap_or_else(|| "model.gguf".into());
    let parameter_estimate = (parsed.tensor_count > 0).then_some(parsed.parameter_estimate);
    let quant = parsed
        .type_counts
        .iter()
        .max_by_key(|(_, elements)| **elements)
        .and_then(|(value, _)| ggml_type_name(*value))
        .map(str::to_string)
        .or_else(|| quant_from_name(&file_name))
        .unwrap_or_else(|| "GGUF".into());

    let lora_adapter = is_lora_adapter_file(
        &file_name,
        parsed.general_type.as_deref(),
        parsed.adapter_type.as_deref(),
        parsed.adapter_alpha,
        parsed.vocab_size,
        parsed.clip_architecture,
        parsed.vision_tensor_count,
    );
    let (mut role, vision_family) = classify(
        lora_adapter,
        &file_name,
        parsed.architecture.as_deref(),
        parsed.name.as_deref(),
        parsed.vocab_size,
        parsed.vision_tensor_count,
        &parsed.vision_markers,
        &parsed.modality_tags,
        parsed.clip_architecture,
        parameter_estimate,
    );
    // An undecorated weights file with a projector beside it is a vision model
    // whose tower was split out, which the GGUF metadata does not always say.
    if role == ModelRole::MainLlm && sibling_projector_for(path, &file_name) {
        role = ModelRole::VisionMain;
    }

    let moe = parsed.is_moe()
        && role != ModelRole::LoraAdapter
        && role != ModelRole::Mmproj;
    let info = GgufCompanionInfo {
        path: path.to_string_lossy().to_string(),
        file_name,
        role,
        architecture: parsed.architecture,
        name: parsed.name,
        tokenizer_model: parsed.tokenizer_model,
        vocab_size: parsed.vocab_size,
        context_length: parsed.context_length,
        hidden_size: parsed.hidden_size,
        projection_dim: parsed.projection_dim,
        moe,
        expert_count: parsed.expert_count,
        expert_used_count: parsed.expert_used_count,
        parameter_estimate,
        byte_size: metadata.len(),
        quant,
        tensor_count: parsed.tensor_count,
        vision_tensor_count: parsed.vision_tensor_count,
        vision_markers: parsed.vision_markers,
        vision_family,
        nextn_layers: parsed.nextn_layers,
        mtp_head: sibling_mtp_head(&path.to_string_lossy()),
        general_type: parsed.general_type,
        adapter_alpha: parsed.adapter_alpha,
    };

    if use_cache {
        if let Ok(mut guard) = cache().lock() {
            if guard.len() > 512 {
                guard.clear();
            }
            guard.insert(
                key,
                CachedInfo {
                    len: stamp.0,
                    modified_ms: stamp.1,
                    info: info.clone(),
                },
            );
        }
    }
    Ok(info)
}

pub fn inspect_gguf_metadata(path: &str) -> AppResult<GgufCompanionInfo> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Err(AppError::message("Choose a .gguf file to inspect."));
    }
    let expanded = expand_home(trimmed);
    if !expanded.is_file() {
        return Err(AppError::message(format!(
            "Could not inspect GGUF metadata because {} does not exist.",
            expanded.display()
        )));
    }
    inspect_path(&expanded, true)
}

/// True when the GGUF carries built-in MTP / NextN heads.
///
/// This mirrors llama.cpp's own gate: with `nextn_predict_layers` absent or
/// zero it logs "context type MTP requested but model doesn't contain MTP
/// layers" and exits before the server binds its port.
pub fn has_native_mtp(path: &str) -> bool {
    inspect_gguf_metadata(path)
        .map(|info| info.nextn_layers > 0)
        .unwrap_or(false)
}

/// Find the detached MTP head that ships beside the main weights.
///
/// Repositories that publish the head separately (Qwen4 MTP GGUFs, for
/// example) name it `mtp-*.gguf` and put it in the same folder as the target.
/// A head from an unrelated model in a shared folder is only bound when the
/// folder holds a single candidate or the names share enough tokens.
pub fn sibling_mtp_head(main: &str) -> Option<String> {
    let path = expand_home(main.trim());
    let dir = path.parent()?;
    let file_name = path.file_name()?.to_string_lossy().to_string();
    let lower_main = file_name.to_ascii_lowercase();
    let mut candidates = 0usize;
    let mut best: Option<(usize, String)> = None;
    for entry in fs::read_dir(dir).ok()?.flatten() {
        let candidate = entry.path();
        if !candidate.is_file() {
            continue;
        }
        let Some(name) = candidate
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
        else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        if !lower.ends_with(".gguf") || lower == lower_main {
            continue;
        }
        let looks_like_head = lower.starts_with("mtp")
            || lower.contains("-mtp")
            || lower.contains("_mtp")
            || lower.contains(".mtp");
        if !looks_like_head {
            continue;
        }
        candidates += 1;
        let score = token_overlap(&file_name, &name);
        if best
            .as_ref()
            .map(|(best_score, _)| score > *best_score)
            .unwrap_or(true)
        {
            best = Some((score, candidate.to_string_lossy().to_string()));
        }
    }
    match best {
        Some((score, head)) if candidates == 1 || score >= 2 => Some(head),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Library scanning and pairing
// ---------------------------------------------------------------------------

fn scan_gguf_files(dir: &Path) -> Vec<PathBuf> {
    fn walk(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
        if depth > 4 || out.len() >= 600 {
            return;
        }
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, depth + 1, out);
                continue;
            }
            if path
                .extension()
                .map(|extension| extension.eq_ignore_ascii_case("gguf"))
                .unwrap_or(false)
            {
                out.push(path);
            }
        }
    }

    let mut files = Vec::new();
    walk(dir, 0, &mut files);
    files.sort_by(|a, b| a.to_string_lossy().cmp(&b.to_string_lossy()));
    files
}

/// Add one configured companion to the scan set. The projector and draft
/// paths are free-form in Settings and need not live under the models folder,
/// so a file the engine will really load has to be inspectable here or the
/// pairing would report it as missing forever.
fn push_configured_companions(paths: &mut Vec<PathBuf>, settings: &AppSettings) {
    let mut known: HashSet<PathBuf> = paths
        .iter()
        .map(|path| path.canonicalize().unwrap_or_else(|_| path.clone()))
        .collect();
    for raw in [
        &settings.llama_mmproj_path,
        &settings.llama_draft_path,
        &settings.llama_mtp_path,
    ]
    .into_iter()
    .chain(settings.llama_loras.iter().map(|lora| &lora.path))
    {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let path = expand_home(trimmed);
        if !path.is_file() {
            continue;
        }
        let canonical = path.canonicalize().unwrap_or_else(|_| path.clone());
        if known.insert(canonical) {
            paths.push(path);
        }
    }
}

fn same_path(left: &str, right: &str) -> bool {
    if left.trim().is_empty() || right.trim().is_empty() {
        return false;
    }
    let left = expand_home(left);
    let right = expand_home(right);
    if left == right {
        return true;
    }
    match (left.canonicalize(), right.canonicalize()) {
        (Ok(left), Ok(right)) => left == right,
        _ => false,
    }
}

fn same_directory(main: &GgufCompanionInfo, candidate: &GgufCompanionInfo) -> bool {
    Path::new(&main.path).parent() == Path::new(&candidate.path).parent()
}

fn family_tokens(text: &str) -> Vec<String> {
    text.to_ascii_lowercase()
        .split(|character: char| !character.is_ascii_alphanumeric() && character != '.')
        .filter(|token| token.len() >= 3)
        .filter(|token| {
            !matches!(
                *token,
                "gguf"
                    | "model"
                    | "mmproj"
                    | "instruct"
                    | "chat"
                    | "base"
                    | "bf16"
                    | "f16"
                    | "imatrix"
                    | "part"
            )
        })
        .map(str::to_string)
        .collect()
}

fn token_overlap(left: &str, right: &str) -> usize {
    let left = family_tokens(left);
    let right = family_tokens(right);
    left.iter().filter(|token| right.contains(token)).count()
}

fn candidate_from_info(
    info: &GgufCompanionInfo,
    score: i32,
    compatible: bool,
    reasons: Vec<String>,
) -> CompanionCandidate {
    CompanionCandidate {
        path: info.path.clone(),
        file_name: info.file_name.clone(),
        architecture: info.architecture.clone(),
        vocab_size: info.vocab_size,
        quant: info.quant.clone(),
        parameter_estimate: info.parameter_estimate,
        size_bytes: info.byte_size,
        score,
        compatible,
        reasons,
    }
}

/// llama.cpp loads a projector only when its projection width equals the text
/// model's hidden size (`n_embd`). Names cannot show this: two sizes of one
/// family (Qwen3.5-4B and Qwen3.5-9B) share a family but project to 2560 and
/// 4096. Files without either header yield no verdict.
fn projector_mismatch(
    main: &GgufCompanionInfo,
    projector: &GgufCompanionInfo,
) -> Option<String> {
    match (main.hidden_size, projector.projection_dim) {
        (Some(main_width), Some(projector_width)) if main_width != projector_width => {
            Some(format!(
                "projector width {projector_width} does not match the model's hidden size {main_width}"
            ))
        }
        _ => None,
    }
}

fn score_mmproj(main: &GgufCompanionInfo, candidate: &GgufCompanionInfo) -> (i32, bool, Vec<String>) {
    let mut score = 0i32;
    let mut reasons = Vec::new();
    let mut compatible = false;
    let mismatch = projector_mismatch(main, candidate);

    if same_directory(main, candidate) {
        score += 30;
        reasons.push("same folder".into());
    }

    match (&main.vision_family, &candidate.vision_family) {
        (Some(left), Some(right)) if left == right => {
            score += 70;
            compatible = mismatch.is_none();
            reasons.push(format!("same vision family ({left})"));
        }
        (Some(left), Some(right)) => {
            reasons.push(format!("different vision family ({left} vs {right})"));
        }
        _ => {}
    }

    if let Some(reason) = mismatch.as_ref() {
        reasons.push(reason.clone());
    }

    let overlap = token_overlap(
        &format!("{} {}", main.file_name, main.name.as_deref().unwrap_or_default()),
        &format!(
            "{} {}",
            candidate.file_name,
            candidate.name.as_deref().unwrap_or_default()
        ),
    );
    if overlap > 0 {
        score += (overlap.min(4) * 8) as i32;
        reasons.push(format!("{overlap} shared name token(s)"));
    }

    if !compatible
        && mismatch.is_none()
        && same_directory(main, candidate)
        && (main.vision_family.is_none() || candidate.vision_family.is_none())
    {
        compatible = true;
        reasons.push("same folder and no conflicting family".into());
    }

    match candidate.quant.to_ascii_lowercase().as_str() {
        "f16" => {
            score += 18;
            reasons.push("f16 projector (recommended)".into());
        }
        "bf16" => {
            score += 17;
            reasons.push("bf16 projector (recommended)".into());
        }
        "q8_0" => {
            score += 12;
            reasons.push("q8_0 projector".into());
        }
        "f32" => {
            score += 10;
            reasons.push("f32 projector (largest)".into());
        }
        _ => {}
    }
    if candidate.file_name.to_ascii_lowercase().starts_with("mmproj") {
        score += 6;
    }

    (score, compatible, reasons)
}

/// The `--spec-type` a drafter architecture needs. A `dflash`-style drafter is
/// trained against a target model's hidden states and does not share that
/// model's architecture, so comparing architectures rejects a valid pair.
/// llama.cpp names the matching mode in its `--spec-type` list.
pub fn draft_spec_type(draft: &GgufCompanionInfo) -> Option<&'static str> {
    match draft.architecture.as_deref()?.to_ascii_lowercase().as_str() {
        "dflash" => Some("draft-dflash"),
        "dflash2" => Some("draft-dflash2"),
        "eagle3" => Some("draft-eagle3"),
        "dspark" => Some("draft-dspark"),
        "lilicorr" => Some("draft-lilicorr"),
        _ => None,
    }
}

fn draft_compatibility(
    main: &GgufCompanionInfo,
    candidate: &GgufCompanionInfo,
) -> Result<Vec<String>, String> {
    if candidate.role != ModelRole::DraftCandidate {
        return Err(format!("{} is a {}", candidate.file_name, role_label(candidate.role)));
    }
    let (Some(main_arch), Some(candidate_arch)) =
        (main.architecture.as_deref(), candidate.architecture.as_deref())
    else {
        return Err("architecture is missing from one of the files".into());
    };
    if !main_arch.eq_ignore_ascii_case(candidate_arch) {
        if let Some(kind) = draft_spec_type(candidate) {
            // Cross-architecture drafters only need the target's vocabulary;
            // llama.cpp runs them through their own speculative mode.
            let (Some(main_vocab), Some(candidate_vocab)) =
                (main.vocab_size, candidate.vocab_size)
            else {
                return Err("vocabulary size is missing from one of the files".into());
            };
            if main_vocab != candidate_vocab {
                return Err(format!(
                    "vocabulary size differs ({main_vocab} vs {candidate_vocab}); llama-server aborts on a draft vocab mismatch"
                ));
            }
            if let (Some(main_hidden), Some(candidate_hidden)) =
                (main.hidden_size, candidate.hidden_size)
            {
                if main_hidden != candidate_hidden {
                    return Err(format!(
                        "target hidden size differs ({main_hidden} vs {candidate_hidden}); this drafter was trained for a different model"
                    ));
                }
            }
            let mut reasons = vec![
                format!("{candidate_arch} drafter ({kind})"),
                format!("same vocabulary ({main_vocab} tokens)"),
            ];
            if let Some(parameters) = candidate.parameter_estimate {
                reasons.push(format!("{} parameters", format_parameters(parameters)));
            }
            return Ok(reasons);
        }
        return Err(format!(
            "architecture differs ({main_arch} vs {candidate_arch})"
        ));
    }
    let (Some(main_vocab), Some(candidate_vocab)) = (main.vocab_size, candidate.vocab_size) else {
        return Err("vocabulary size is missing from one of the files".into());
    };
    if main_vocab != candidate_vocab {
        return Err(format!(
            "vocabulary size differs ({main_vocab} vs {candidate_vocab}); llama-server aborts on a draft vocab mismatch"
        ));
    }
    if let (Some(main_params), Some(candidate_params)) =
        (main.parameter_estimate, candidate.parameter_estimate)
    {
        if candidate_params >= main_params {
            return Err("the draft model is not smaller than the main model".into());
        }
    }
    let mut reasons = vec![
        format!("same architecture ({main_arch})"),
        format!("same vocabulary ({main_vocab} tokens)"),
    ];
    if let Some(parameters) = candidate.parameter_estimate {
        reasons.push(format!("{} parameters", format_parameters(parameters)));
    }
    Ok(reasons)
}

fn format_parameters(parameters: u64) -> String {
    if parameters >= 1_000_000_000 {
        format!("{:.1}B", parameters as f64 / 1_000_000_000.0)
    } else if parameters >= 1_000_000 {
        format!("{:.0}M", parameters as f64 / 1_000_000.0)
    } else {
        parameters.to_string()
    }
}

/// Normalise an architecture the same way the vision families are compared:
/// case-insensitive, punctuation-insensitive, and with the known aliases
/// (`qwen2vl` and `qwen2-vl`) collapsed to one name.
fn normalize_architecture(architecture: &str) -> String {
    let lower = architecture.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return String::new();
    }
    detect_vision_family(&lower).unwrap_or_else(|| {
        lower
            .chars()
            .filter(|character| character.is_ascii_alphanumeric())
            .collect()
    })
}

/// A LoRA adapter is compatible only when it declares the same architecture
/// as the base model. llama.cpp refuses an adapter trained on another graph.
pub fn lora_compatibility(
    main: &GgufCompanionInfo,
    candidate: &GgufCompanionInfo,
) -> Result<Vec<String>, String> {
    if candidate.role != ModelRole::LoraAdapter {
        return Err(format!(
            "{} is a {}",
            candidate.file_name,
            role_label(candidate.role)
        ));
    }
    let (Some(main_arch), Some(lora_arch)) =
        (main.architecture.as_deref(), candidate.architecture.as_deref())
    else {
        return Err("architecture is missing from one of the files".into());
    };
    if normalize_architecture(main_arch) != normalize_architecture(lora_arch) {
        return Err(format!(
            "Architecture mismatch: {lora_arch} vs {main_arch}"
        ));
    }
    let mut reasons = vec![format!("same architecture ({main_arch})")];
    if let Some(alpha) = candidate.adapter_alpha {
        reasons.push(format!("LoRA alpha {alpha}"));
    }
    if let Some(parameters) = candidate.parameter_estimate {
        reasons.push(format!("{} parameters", format_parameters(parameters)));
    }
    Ok(reasons)
}

/// Find a local base model that can use this LoRA adapter.
///
/// Used after a download so the tray can offer one click that opens the Pair
/// drawer. Only a runnable `.gguf` with the same normalized architecture
/// qualifies; a `.jns` model cannot load a GGUF adapter.
pub fn find_compatible_local_base(lora_path: &str, models_dir: &str) -> Option<String> {
    let lora = inspect_gguf_metadata(lora_path).ok()?;
    if lora.role != ModelRole::LoraAdapter {
        return None;
    }
    let root = expand_home(models_dir.trim());
    if !root.is_dir() {
        return None;
    }
    let mut best: Option<(i32, String)> = None;
    for path in scan_gguf_files(&root) {
        let path_text = path.to_string_lossy().to_string();
        if same_path(&path_text, lora_path) {
            continue;
        }
        let Ok(info) = inspect_path(&path, true) else {
            continue;
        };
        if !info.role.is_main() || lora_compatibility(&info, &lora).is_err() {
            continue;
        }
        let score = token_overlap(&info.file_name, &lora.file_name).min(4) as i32 * 10
            + if same_directory(&info, &lora) { 10 } else { 0 };
        if best
            .as_ref()
            .map(|(best_score, _)| score > *best_score)
            .unwrap_or(true)
        {
            best = Some((score, path_text));
        }
    }
    best.map(|(_, path)| path)
}

/// Launch-time guard for an attached LoRA. A file whose header cannot be read
/// yields no verdict, so a partially written test file is never blocked.
pub fn lora_pair_problem(main_path: &str, lora_path: &str) -> Option<String> {
    let main = inspect_gguf_metadata(main_path).ok()?;
    let lora = inspect_gguf_metadata(lora_path).ok()?;
    lora_compatibility(&main, &lora).err()
}

/// Clamp one attachment to a scale llama.cpp accepts and drop empty paths.
fn normalize_lora_attachment(mut attachment: LoraAttachment) -> Option<LoraAttachment> {
    attachment.path = attachment.path.trim().to_string();
    if attachment.path.is_empty() {
        return None;
    }
    if !attachment.scale.is_finite() {
        attachment.scale = default_lora_scale();
    }
    attachment.scale = attachment.scale.clamp(0.0, 2.0);
    Some(attachment)
}

/// Normalise a LoRA list: trim, drop blanks, clamp scales and collapse
/// duplicate paths so one adapter is never loaded twice.
fn normalize_loras(loras: &[LoraAttachment]) -> Vec<LoraAttachment> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out = Vec::new();
    for attachment in loras {
        let Some(attachment) = normalize_lora_attachment(attachment.clone()) else {
            continue;
        };
        let key = expand_home(&attachment.path)
            .to_string_lossy()
            .to_string();
        if !seen.insert(key) {
            continue;
        }
        out.push(attachment);
    }
    out
}

fn estimate_runtime_bytes(bytes: u64) -> u64 {
    let weights = bytes as f64;
    (weights * 1.15 + 1.5 * GIB).round() as u64
}

/// A detached MTP head is named `mtp-*.gguf` by the publishers; a full model
/// that merely carries native MTP layers is not a head and never appears here.
fn looks_like_mtp_head(info: &GgufCompanionInfo) -> bool {
    let name = info.file_name.to_ascii_lowercase();
    name.starts_with("mtp")
        || name.contains("-mtp")
        || name.contains("_mtp")
        || name.contains(".mtp")
}

fn pair_with_infos(
    main: &GgufCompanionInfo,
    infos: &[GgufCompanionInfo],
    bound_mmproj: &str,
    bound_draft: &str,
    bound_mtp: &str,
    bound_loras: &[LoraAttachment],
    repo: Option<String>,
    active_bundle_id: Option<String>,
) -> CompanionPairing {
    let mut vision = VisionPairing::default();
    let mut draft = DraftPairing::default();
    let mut mtp = MtpPairing::default();
    let mut lora = LoraPairing::default();
    let mut vision_bound_error: Option<String> = None;
    let mut draft_bound_error: Option<String> = None;

    if main.role == ModelRole::VisionMain {
        let bound_mmproj = bound_mmproj.trim();
        if !bound_mmproj.is_empty() {
            if let Some(bound) = infos.iter().find(|info| {
                same_path(&info.path, bound_mmproj) && info.role == ModelRole::Mmproj
            }) {
                let family_mismatch = matches!(
                    (&main.vision_family, &bound.vision_family),
                    (Some(left), Some(right)) if left != right
                );
                if let Some(reason) = projector_mismatch(main, bound) {
                    vision_bound_error = Some(format!(
                        "The bound projector {} cannot be used: {reason}. Pair a matching mmproj.",
                        bound.file_name
                    ));
                } else if family_mismatch {
                    vision_bound_error = Some(format!(
                        "The bound projector {} is for {}, not {}. Pair a matching mmproj.",
                        bound.file_name,
                        bound.vision_family.as_deref().unwrap_or("another family"),
                        main.vision_family.as_deref().unwrap_or("this model")
                    ));
                } else {
                    vision.bound_path = Some(bound.path.clone());
                }
            } else {
                // Configured but unreadable: the engine would fail on it, so
                // say that instead of presenting the model as unpaired.
                vision_bound_error = Some(format!(
                    "The bound projector {} could not be read. Re-pair it or clear the path in Settings → llama.cpp.",
                    Path::new(&expand_home(bound_mmproj))
                        .file_name()
                        .map(|name| name.to_string_lossy().to_string())
                        .unwrap_or_else(|| bound_mmproj.to_string())
                ));
            }
        }

        let mut vision_candidates: Vec<(i32, bool, Vec<String>, &GgufCompanionInfo)> = infos
            .iter()
            .filter(|info| info.role == ModelRole::Mmproj && info.path != main.path)
            .map(|info| {
                let (score, compatible, reasons) = score_mmproj(main, info);
                (score, compatible, reasons, info)
            })
            .collect();
        vision_candidates.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then(b.0.cmp(&a.0))
                .then(a.3.byte_size.cmp(&b.3.byte_size))
                .then(a.3.file_name.cmp(&b.3.file_name))
        });
        vision.candidates = vision_candidates
            .into_iter()
            .map(|(score, compatible, reasons, info)| {
                candidate_from_info(info, score, compatible, reasons)
            })
            .collect();
        vision.recommended = vision
            .candidates
            .iter()
            .find(|candidate| candidate.compatible)
            .cloned();
        vision.missing = vision.bound_path.is_none();
        vision.message = if let Some(error) = vision_bound_error.as_ref() {
            error.clone()
        } else if let Some(bound) = vision.bound_path.as_ref() {
            format!(
                "Vision ready: {} is bound as the projector.",
                Path::new(bound)
                    .file_name()
                    .map(|name| name.to_string_lossy().to_string())
                    .unwrap_or_else(|| "a projector".into())
            )
        } else if let Some(recommended) = vision.recommended.as_ref() {
            format!(
                "Missing projector: {} looks compatible. Pair it before attaching images.",
                recommended.file_name
            )
        } else if main.vision_family.is_some() {
            format!(
                "Missing projector for {}: no matching mmproj GGUF is in the library.",
                main.vision_family.as_deref().unwrap_or("this vision model")
            )
        } else {
            "Missing projector: no mmproj GGUF is in the library.".into()
        };
    } else {
        vision.message = "This is a text-only model; no projector is needed.".into();
    }

    if main.role.is_main() {
        let bound_draft = bound_draft.trim();
        if !bound_draft.is_empty() {
            if let Some(bound) = infos.iter().find(|info| {
                same_path(&info.path, bound_draft) && info.role == ModelRole::DraftCandidate
            }) {
                match draft_compatibility(main, bound) {
                    Ok(_) => {
                        draft.bound_path = Some(bound.path.clone());
                        draft.paired = true;
                    }
                    Err(reason) => {
                        draft_bound_error = Some(format!(
                            "The bound draft {} cannot be used: {reason}.",
                            bound.file_name
                        ));
                    }
                }
            } else {
                draft_bound_error = Some(format!(
                    "The bound draft model {} could not be read. Re-pair it or clear the path in Settings → llama.cpp.",
                    Path::new(&expand_home(bound_draft))
                        .file_name()
                        .map(|name| name.to_string_lossy().to_string())
                        .unwrap_or_else(|| bound_draft.to_string())
                ));
            }
        }

        let mut draft_candidates: Vec<(i32, bool, Vec<String>, &GgufCompanionInfo)> = infos
            .iter()
            .filter(|info| info.role == ModelRole::DraftCandidate && info.path != main.path)
            .map(|info| {
                match draft_compatibility(main, info) {
                    Ok(reasons) => {
                        let family_bonus = token_overlap(
                            &format!(
                                "{} {}",
                                main.file_name,
                                main.name.as_deref().unwrap_or_default()
                            ),
                            &format!(
                                "{} {}",
                                info.file_name,
                                info.name.as_deref().unwrap_or_default()
                            ),
                        )
                        .min(4) as i32
                            * 10;
                        let size_bonus = info
                            .parameter_estimate
                            .map(|parameters| {
                                ((parameters.min(DRAFT_PARAMETER_LIMIT) as f64
                                    / DRAFT_PARAMETER_LIMIT as f64)
                                    * 20.0) as i32
                            })
                            .unwrap_or(0);
                        let mut reasons = reasons;
                        if family_bonus > 0 {
                            reasons.push("shared family naming".into());
                        }
                        if same_directory(main, info) {
                            reasons.push("same folder".into());
                        }
                        (
                            family_bonus
                                + size_bonus
                                + if same_directory(main, info) { 10 } else { 0 },
                            true,
                            reasons,
                            info,
                        )
                    }
                    Err(reason) => (0, false, vec![reason], info),
                }
            })
            .collect();
        draft_candidates.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then(b.0.cmp(&a.0))
                .then(a.3.byte_size.cmp(&b.3.byte_size))
                .then(a.3.file_name.cmp(&b.3.file_name))
        });
        draft.candidates = draft_candidates
            .into_iter()
            .map(|(score, compatible, reasons, info)| {
                candidate_from_info(info, score, compatible, reasons)
            })
            .collect();
        draft.recommended = draft
            .candidates
            .iter()
            .find(|candidate| candidate.compatible)
            .cloned();
        let best_draft_bytes = draft
            .recommended
            .as_ref()
            .map(|candidate| candidate.size_bytes)
            .unwrap_or(0);
        draft.combined_bytes = main.byte_size.saturating_add(best_draft_bytes);
        draft.message = if let Some(error) = draft_bound_error.as_ref() {
            error.clone()
        } else if let Some(bound) = draft.bound_path.as_ref() {
            format!(
                "Speculative decoding ready: {} drafts for this model.",
                Path::new(bound)
                    .file_name()
                    .map(|name| name.to_string_lossy().to_string())
                    .unwrap_or_else(|| "a draft model".into())
            )
        } else if let Some(recommended) = draft.recommended.as_ref() {
            format!(
                "A compatible draft model is available: {}.",
                recommended.file_name
            )
        } else if main.vocab_size.is_none() {
            "No draft pairing: this file does not declare a vocabulary size, so a safe match cannot be proven.".into()
        } else if main.architecture.is_none() {
            "No draft pairing: this file does not declare an architecture, so a safe match cannot be proven.".into()
        } else {
            "No compatible draft model in the library. A same-family draft needs the exact architecture and vocabulary; a dflash/eagle drafter needs the vocabulary.".into()
        };
    } else {
        draft.message = "Projectors do not take a draft model.".into();
    }

    if main.role.is_main() {
        let bound_mtp = bound_mtp.trim();
        let mut mtp_bound_error: Option<String> = None;
        if !bound_mtp.is_empty() {
            if let Some(bound) = infos.iter().find(|info| {
                same_path(&info.path, bound_mtp) && looks_like_mtp_head(info)
            }) {
                mtp.bound_path = Some(bound.path.clone());
            } else {
                mtp_bound_error = Some(format!(
                    "The bound MTP head {} could not be read. Re-pair it or clear the path in Settings → llama.cpp.",
                    Path::new(&expand_home(bound_mtp))
                        .file_name()
                        .map(|name| name.to_string_lossy().to_string())
                        .unwrap_or_else(|| bound_mtp.to_string())
                ));
            }
        }

        let mut candidates: Vec<(i32, bool, Vec<String>, &GgufCompanionInfo)> = infos
            .iter()
            .filter(|info| info.path != main.path && looks_like_mtp_head(info))
            .map(|info| {
                let same_arch = info.architecture.as_deref() == main.architecture.as_deref();
                let same_dir = same_directory(main, info);
                let name_score = token_overlap(&main.file_name, &info.file_name).min(4) as i32;
                let compatible = info.nextn_layers > 0 && (same_arch || name_score > 0);
                let mut reasons = Vec::new();
                if info.nextn_layers > 0 {
                    reasons.push(format!("{} NextN layer(s)", info.nextn_layers));
                } else {
                    reasons.push("does not declare MTP layers".into());
                }
                if same_arch {
                    reasons.push("same architecture".into());
                }
                if same_dir {
                    reasons.push("same folder".into());
                }
                (
                    name_score * 10 + if same_dir { 10 } else { 0 },
                    compatible,
                    reasons,
                    info,
                )
            })
            .collect();
        candidates.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then(b.0.cmp(&a.0))
                .then(a.3.byte_size.cmp(&b.3.byte_size))
                .then(a.3.file_name.cmp(&b.3.file_name))
        });
        mtp.candidates = candidates
            .into_iter()
            .map(|(score, compatible, reasons, info)| {
                candidate_from_info(info, score, compatible, reasons)
            })
            .collect();
        mtp.recommended = mtp
            .candidates
            .iter()
            .find(|candidate| candidate.compatible)
            .cloned();
        mtp.message = if let Some(error) = mtp_bound_error {
            error
        } else if let Some(bound) = mtp.bound_path.as_ref() {
            format!(
                "MTP ready: {} supplies the speculative head.",
                Path::new(bound)
                    .file_name()
                    .map(|name| name.to_string_lossy().to_string())
                    .unwrap_or_else(|| "a head file".into())
            )
        } else if main.nextn_layers > 0 {
            "This model carries its own MTP layers; a detached head is optional.".into()
        } else if let Some(recommended) = mtp.recommended.as_ref() {
            format!(
                "No MTP head bound: {} is available. Pair it to enable draft-mtp.",
                recommended.file_name
            )
        } else {
            "No MTP head in the library. Download the model's mtp-*.gguf from Models, then pair it here.".into()
        };
    } else {
        mtp.message = "Projectors do not take an MTP head.".into();
    }

    if main.role.is_main() {
        let mut bound_error: Option<String> = None;
        for attachment in bound_loras {
            let Some(attachment) = normalize_lora_attachment(attachment.clone()) else {
                continue;
            };
            let Some(info) = infos
                .iter()
                .find(|info| same_path(&info.path, &attachment.path) && info.role == ModelRole::LoraAdapter)
            else {
                bound_error = Some(format!(
                    "The attached LoRA {} could not be read. Re-attach it or remove it from the bundle.",
                    Path::new(&expand_home(&attachment.path))
                        .file_name()
                        .map(|name| name.to_string_lossy().to_string())
                        .unwrap_or_else(|| attachment.path.clone())
                ));
                continue;
            };
            match lora_compatibility(main, info) {
                Ok(_) => lora
                    .bound
                    .push(LoraAttachment {
                        path: info.path.clone(),
                        scale: attachment.scale,
                    }),
                Err(reason) => {
                    bound_error = Some(format!(
                        "The attached LoRA {} cannot be used: {reason}.",
                        info.file_name
                    ));
                }
            }
        }

        let mut lora_candidates: Vec<(i32, bool, Vec<String>, &GgufCompanionInfo)> = infos
            .iter()
            .filter(|info| info.role == ModelRole::LoraAdapter && info.path != main.path)
            .map(|info| match lora_compatibility(main, info) {
                Ok(reasons) => {
                    let overlap = token_overlap(&main.file_name, &info.file_name).min(4) as i32;
                    (overlap * 10, true, reasons, info)
                }
                Err(reason) => (0, false, vec![reason], info),
            })
            .collect();
        lora_candidates.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then(b.0.cmp(&a.0))
                .then(a.3.file_name.cmp(&b.3.file_name))
        });
        lora.candidates = lora_candidates
            .into_iter()
            .map(|(score, compatible, reasons, info)| {
                candidate_from_info(info, score, compatible, reasons)
            })
            .collect();
        lora.combined_bytes = lora
            .bound
            .iter()
            .filter_map(|attachment| {
                infos
                    .iter()
                    .find(|info| same_path(&info.path, &attachment.path))
                    .map(|info| info.byte_size)
            })
            .sum();
        let compatible_count = lora.candidates.iter().filter(|c| c.compatible).count();
        lora.message = if let Some(error) = bound_error {
            error
        } else if !lora.bound.is_empty() {
            format!(
                "{} LoRA adapter(s) attached: {}.",
                lora.bound.len(),
                lora.bound
                    .iter()
                    .map(|attachment| format!(
                        "{} ×{:.2}",
                        Path::new(&attachment.path)
                            .file_name()
                            .map(|name| name.to_string_lossy().to_string())
                            .unwrap_or_else(|| "adapter".into()),
                        attachment.scale
                    ))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        } else if compatible_count > 0 {
            format!(
                "{compatible_count} compatible LoRA adapter(s) available. Attach one to change the model's behaviour."
            )
        } else if lora.candidates.is_empty() {
            "No LoRA adapters in the library. Download a .lora.gguf to apply one.".into()
        } else {
            "No LoRA adapter matches this model's architecture.".into()
        };
    } else {
        lora.message = "LoRA adapters attach to a base model, not this file.".into();
    }

    let recommended_mmproj_bytes = vision
        .recommended
        .as_ref()
        .map(|candidate| candidate.size_bytes)
        .unwrap_or(0);
    let combined_size_bytes = main
        .byte_size
        .saturating_add(recommended_mmproj_bytes)
        .saturating_add(draft.recommended.as_ref().map(|c| c.size_bytes).unwrap_or(0))
        .saturating_add(mtp.recommended.as_ref().map(|c| c.size_bytes).unwrap_or(0))
        .saturating_add(lora.combined_bytes);

    let estimated_ram_bytes = estimate_runtime_bytes(combined_size_bytes);
    CompanionPairing {
        engine: "llama".into(),
        main: main.clone(),
        vision,
        draft,
        mtp,
        lora,
        combined_size_bytes,
        estimated_runtime_bytes: estimated_ram_bytes,
        estimated_ram_bytes,
        estimated_vram_bytes: (combined_size_bytes as f64 * 1.05).round() as u64,
        repo,
        active_bundle_id,
        cleanup: Vec::new(),
    }
}

fn repo_for_path(root: &Path, path: &str) -> Option<String> {
    let target = expand_home(path);
    let manifest = crate::system::read_download_manifest(root);
    manifest.iter().find_map(|record| {
        record
            .files
            .iter()
            .any(|file| {
                let relative = file.replace('/', std::path::MAIN_SEPARATOR_STR);
                let nested = root.join(&relative);
                // Downloads live in `<models>/<publisher>/<repo>/`, while the
                // manifest stores the repo-relative path. Compare by suffix as
                // well as by the root-level path older records used.
                same_path(path, &nested.to_string_lossy()) || target.ends_with(&relative)
            })
            .then(|| record.repo.clone())
    })
}

fn collect_infos(paths: &[PathBuf]) -> (Vec<GgufCompanionInfo>, Vec<String>) {
    let mut infos = Vec::new();
    let mut warnings = Vec::new();
    for path in paths {
        match inspect_path(path, true) {
            Ok(info) => infos.push(info),
            Err(err) => warnings.push(err.to_string()),
        }
    }
    (infos, warnings)
}

/// Launch-time guard: report a definite architecture or vocabulary mismatch
/// between a main model and a draft. Files that cannot be inspected yield no
/// verdict, so a synthetic or partially written test file is never blocked.
pub fn draft_pair_problem(main_path: &str, draft_path: &str) -> Option<String> {
    let main = inspect_gguf_metadata(main_path).ok()?;
    let draft = inspect_gguf_metadata(draft_path).ok()?;
    let (Some(main_arch), Some(draft_arch)) =
        (main.architecture.as_deref(), draft.architecture.as_deref())
    else {
        return None;
    };
    if !main_arch.eq_ignore_ascii_case(draft_arch) {
        if draft_spec_type(&draft).is_none() {
            return Some(format!(
                "architecture differs ({main_arch} vs {draft_arch})"
            ));
        }
        if let (Some(main_hidden), Some(draft_hidden)) = (main.hidden_size, draft.hidden_size) {
            if main_hidden != draft_hidden {
                return Some(format!(
                    "target hidden size differs ({main_hidden} vs {draft_hidden})"
                ));
            }
        }
    }
    if let (Some(main_vocab), Some(draft_vocab)) = (main.vocab_size, draft.vocab_size) {
        if main_vocab != draft_vocab {
            return Some(format!(
                "vocabulary size differs ({main_vocab} vs {draft_vocab}); llama-server aborts on a draft vocab mismatch"
            ));
        }
    }
    None
}

/// Launch-time guard for a manually configured projector. Only a definite,
/// known cross-family pairing is rejected; unknown families are left to
/// llama.cpp, which reports its own error.
pub fn vision_pair_problem(main_path: &str, mmproj_path: &str) -> Option<String> {
    let main = inspect_gguf_metadata(main_path).ok()?;
    let projector = inspect_gguf_metadata(mmproj_path).ok()?;
    if projector.role != ModelRole::Mmproj {
        return Some(format!(
            "{} is a {}, not a vision projector",
            projector.file_name,
            role_label(projector.role)
        ));
    }
    if let Some(reason) = projector_mismatch(&main, &projector) {
        return Some(reason);
    }
    match (main.vision_family.as_deref(), projector.vision_family.as_deref()) {
        (Some(main_family), Some(projector_family)) if main_family != projector_family => {
            Some(format!(
                "the projector is for {projector_family}, but the model is {main_family}"
            ))
        }
        _ => None,
    }
}

pub fn find_compatible_companions(
    main_path: &str,
    library: &[String],
    bound_mmproj: &str,
    bound_draft: &str,
    bound_mtp: &str,
    bound_loras: &[LoraAttachment],
) -> AppResult<CompanionPairing> {
    let main_expanded = expand_home(main_path.trim());
    let main = inspect_path(&main_expanded, true)?;
    let mut infos = Vec::new();
    for path in library {
        let expanded = expand_home(path);
        if expanded == main_expanded {
            continue;
        }
        if let Ok(info) = inspect_path(&expanded, true) {
            infos.push(info);
        }
    }
    infos.push(main.clone());

    Ok(pair_with_infos(
        &main,
        &infos,
        bound_mmproj,
        bound_draft,
        bound_mtp,
        bound_loras,
        repo_for_path(
            main_expanded
                .parent()
                .unwrap_or_else(|| Path::new(".")),
            &main.path,
        ),
        None,
    ))
}

fn is_jns_path(path: &Path) -> bool {
    path.extension()
        .map(|ext| ext.eq_ignore_ascii_case("jns"))
        .unwrap_or(false)
}

/// Inspect a `.jns` file with the bounded header/metadata reader and present
/// it with the same shape the companion UI already uses for GGUF files.
pub fn inspect_jns_companion(path: &Path) -> AppResult<GgufCompanionInfo> {
    let info = crate::jns::read_info(path)?;
    let quant = quant_from_name(&info.file_name).unwrap_or_else(|| "JNS".into());
    let (role, vision_family) = if info.is_vision_projector() {
        (ModelRole::Mmproj, info.vision_family.clone())
    } else if info.is_vision_main() {
        (ModelRole::VisionMain, info.vision_family.clone())
    } else {
        (ModelRole::MainLlm, None)
    };
    let mtp_sidecar = crate::conversion_plan::sidecar_path(path);
    Ok(GgufCompanionInfo {
        path: info.path,
        file_name: info.file_name,
        role,
        architecture: info.architecture,
        name: info.name,
        tokenizer_model: None,
        vocab_size: None,
        context_length: None,
        hidden_size: (info.d_model > 0).then_some(info.d_model),
        projection_dim: info.projection_dim,
        moe: false,
        expert_count: None,
        expert_used_count: None,
        parameter_estimate: None,
        byte_size: info.byte_size,
        quant,
        tensor_count: 0,
        vision_tensor_count: 0,
        vision_markers: Vec::new(),
        vision_family,
        nextn_layers: info.nextn_layers,
        mtp_head: mtp_sidecar
            .is_file()
            .then(|| mtp_sidecar.to_string_lossy().to_string()),
        general_type: None,
        adapter_alpha: None,
    })
}

fn janas_projector_problem(
    main: &GgufCompanionInfo,
    projector: &GgufCompanionInfo,
) -> Option<String> {
    if projector.role != ModelRole::Mmproj {
        return Some(format!(
            "{} is not a Janas vision projector (.vision.jns).",
            projector.file_name
        ));
    }
    match (&main.vision_family, &projector.vision_family) {
        (Some(main_family), Some(projector_family)) if main_family != projector_family => {
            return Some(format!(
                "the projector is for {projector_family}, but the model is {main_family}"
            ));
        }
        (_, None) => {
            return Some(format!(
                "{} does not declare a supported Janas vision architecture (qwen3vl_vision or gemma4_vision).",
                projector.file_name
            ));
        }
        _ => {}
    }
    match (main.hidden_size, projector.projection_dim) {
        (Some(model_width), Some(projector_width)) if model_width != projector_width => Some(format!(
            "projector width {projector_width} does not match the model's hidden size {model_width}"
        )),
        (Some(_), None) => Some(format!(
            "{} does not declare vision.projection_dim, so Janas cannot prove the width.",
            projector.file_name
        )),
        _ => None,
    }
}

fn score_janas_mmproj(
    main: &GgufCompanionInfo,
    candidate: &GgufCompanionInfo,
) -> (i32, bool, Vec<String>) {
    let mut score = 0i32;
    let mut reasons = Vec::new();
    let problem = janas_projector_problem(main, candidate);
    let compatible = problem.is_none();
    if same_directory(main, candidate) {
        score += 30;
        reasons.push("same folder".into());
    }
    if compatible {
        score += 80;
        if let Some(family) = candidate.vision_family.as_deref() {
            reasons.push(format!("same vision family ({family})"));
        }
        if let (Some(model_width), Some(projector_width)) =
            (main.hidden_size, candidate.projection_dim)
        {
            reasons.push(format!("projection width {projector_width} matches model width {model_width}"));
        }
    } else if let Some(reason) = problem {
        reasons.push(reason);
    }
    let overlap = token_overlap(&main.file_name, &candidate.file_name).min(4) as i32;
    if overlap > 0 {
        score += overlap * 8;
        reasons.push(format!("{} shared name token(s)", overlap));
    }
    (score, compatible, reasons)
}

fn cleanup_item(
    path: &Path,
    kind: &str,
    paired: bool,
    label: Option<String>,
) -> Option<CompanionCleanupItem> {
    if !path.exists() && !paired {
        return None;
    }
    let size = fs::metadata(path).ok().filter(|meta| meta.is_file()).map(|meta| meta.len());
    Some(CompanionCleanupItem {
        path: path.to_string_lossy().to_string(),
        label: label.unwrap_or_else(|| {
            path.file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_else(|| path.to_string_lossy().to_string())
        }),
        kind: kind.into(),
        size_bytes: size,
        exists: path.exists(),
        paired,
    })
}

/// Build the companion view for one `.jns` main model using only local JNS
/// headers and metadata. `main_override` lets inspect_model_companions force
/// a path outside the models folder into the candidate set.
fn janas_pairing_for(
    _settings: &AppSettings,
    root: &Path,
    main: &GgufCompanionInfo,
    main_path: &Path,
    jns_paths: &[PathBuf],
    saved_bundle: Option<&ModelBundle>,
) -> CompanionPairing {
    let mut projector_infos: Vec<GgufCompanionInfo> = Vec::new();
    for path in jns_paths {
        if path == main_path {
            continue;
        }
        if !crate::jns::is_vision_jns_name(
            &path
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_default(),
        ) {
            continue;
        }
        if let Ok(info) = inspect_jns_companion(path) {
            if info.role == ModelRole::Mmproj {
                projector_infos.push(info);
            }
        }
    }
    // The paired sidecar or a discovered projector may live beside a model
    // outside the scanned root; inspect it directly too.
    let discovered = crate::jns::vision_sidecar_discovery(main_path);
    for raw in [
        discovered.clone(),
        saved_bundle
            .map(|bundle| bundle.mmproj_path.clone())
            .filter(|value| !value.trim().is_empty()),
    ]
    .into_iter()
    .flatten()
    {
        let path = expand_home(&raw);
        if !projector_infos.iter().any(|info| same_path(&info.path, &path.to_string_lossy())) {
            if let Ok(info) = inspect_jns_companion(&path) {
                projector_infos.push(info);
            }
        }
    }

    let mut vision = VisionPairing::default();
    if main.role == ModelRole::VisionMain {
        let bound_candidate = discovered.as_ref().and_then(|path| {
            projector_infos
                .iter()
                .find(|info| same_path(&info.path, path))
                .cloned()
        });
        if let Some(bound) = bound_candidate {
            if let Some(problem) = janas_projector_problem(main, &bound) {
                vision.message = format!(
                    "The paired projector {} cannot be used: {problem}. Pair a matching .vision.jns.",
                    bound.file_name
                );
            } else {
                vision.bound_path = Some(bound.path.clone());
            }
        }
        let mut candidates: Vec<(i32, bool, Vec<String>, &GgufCompanionInfo)> = projector_infos
            .iter()
            .map(|info| {
                let (score, compatible, reasons) = score_janas_mmproj(main, info);
                (score, compatible, reasons, info)
            })
            .collect();
        candidates.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then(b.0.cmp(&a.0))
                .then(a.3.byte_size.cmp(&b.3.byte_size))
                .then(a.3.file_name.cmp(&b.3.file_name))
        });
        vision.candidates = candidates
            .into_iter()
            .map(|(score, compatible, reasons, info)| {
                candidate_from_info(info, score, compatible, reasons)
            })
            .collect();
        vision.recommended = vision
            .candidates
            .iter()
            .find(|candidate| candidate.compatible)
            .cloned();
        if vision.bound_path.is_none() {
            vision.missing = true;
            if vision.message.is_empty() {
                vision.message = vision
                    .recommended
                    .as_ref()
                    .map(|candidate| {
                        format!(
                            "Missing projector: {} looks compatible. Pair it to enable images in Janas.",
                            candidate.file_name
                        )
                    })
                    .unwrap_or_else(|| {
                        format!(
                            "Missing projector for {}: no matching .vision.jns is in the library.",
                            main.vision_family.as_deref().unwrap_or("this vision model")
                        )
                    });
            }
        } else {
            vision.message = format!(
                "Vision ready: {} is bound as the Janas projector.",
                Path::new(vision.bound_path.as_deref().unwrap_or_default())
                    .file_name()
                    .map(|name| name.to_string_lossy().to_string())
                    .unwrap_or_else(|| "a projector".into())
            );
        }
    } else {
        vision.message = "This is a text-only model; no projector is needed.".into();
    }

    let mut mtp = MtpPairing::default();
    let sidecar = crate::conversion_plan::sidecar_path(main_path);
    let repo = repo_for_path(root, &main.path);
    let inspection = crate::mtp_head::inspect_jns_mtp_snapshot(
        root,
        &main.path,
        repo.as_deref(),
    )
    .ok();
    let paired_mtp = if sidecar.is_file() {
        Some(sidecar.to_string_lossy().to_string())
    } else {
        saved_bundle
            .map(|bundle| bundle.mtp_path.clone())
            .filter(|value| !value.trim().is_empty())
            .map(|value| expand_home(&value))
            .filter(|path| path.is_file())
            .map(|path| path.to_string_lossy().to_string())
    };
    mtp.bound_path = paired_mtp.clone();
    if let Some(heads) = inspection.as_ref() {
        for head in &heads.heads {
            if head.kind == "jns" {
                mtp.candidates.push(CompanionCandidate {
                    path: head.path.clone(),
                    file_name: head.file_name.clone(),
                    architecture: main.architecture.clone(),
                    vocab_size: None,
                    quant: "JNS".into(),
                    parameter_estimate: None,
                    size_bytes: head.size_bytes,
                    score: 50,
                    compatible: true,
                    reasons: vec!["native .jns MTP head".into()],
                });
            }
        }
    }
    mtp.recommended = mtp.candidates.first().cloned();
    mtp.message = if let Some(bound) = mtp.bound_path.as_ref() {
        format!(
            "MTP ready: {} supplies the speculative head.",
            Path::new(bound)
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_else(|| "a head file".into())
        )
    } else if main.nextn_layers > 0 {
        "This Janas model carries its own MTP layers; a detached head is optional.".into()
    } else if let Some(recommended) = mtp.recommended.as_ref() {
        format!(
            "MTP head available: {}. Pair it to let Janas auto-discover -mtp.jns beside the model.",
            recommended.file_name
        )
    } else {
        "No native .jns MTP head in the library. Download or convert one, then pair it here.".into()
    };

    let mut cleanup_items = Vec::new();
    if let Some(item) = cleanup_item(
        &sidecar,
        "sidecar",
        paired_mtp.as_deref().map(|path| same_path(path, &sidecar.to_string_lossy())).unwrap_or(false),
        None,
    ) {
        cleanup_items.push(item);
    }
    if let Some(heads) = inspection.as_ref() {
        for head in &heads.heads {
            let path = PathBuf::from(&head.path);
            let is_paired = mtp
                .bound_path
                .as_deref()
                .map(|bound| same_path(bound, &head.path))
                .unwrap_or(false);
            cleanup_items.push(CompanionCleanupItem {
                path: head.path.clone(),
                label: head.file_name.clone(),
                kind: if is_paired && head.kind == "jns" {
                    "sidecar".into()
                } else {
                    "head".into()
                },
                size_bytes: Some(head.size_bytes),
                exists: path.is_file(),
                paired: is_paired,
            });
        }
    }
    let projector_sidecar = crate::jns::vision_sidecar_path(main_path);
    if let Some(item) = cleanup_item(
        &projector_sidecar,
        "projector",
        vision
            .bound_path
            .as_deref()
            .map(|bound| same_path(bound, &projector_sidecar.to_string_lossy()))
            .unwrap_or(false),
        None,
    ) {
        cleanup_items.push(item);
    }
    // A shared `<prefix>.vision.jns` can serve several models, so cleanup
    // only lists the exact sidecar and a discovered projector that is actually
    // bound to this model. An unrelated projector in the same folder is never
    // offered for deletion from this model's drawer.
    if let Some(discovered_path) = discovered.as_deref().map(PathBuf::from) {
        let is_sidecar = same_path(
            &discovered_path.to_string_lossy(),
            &projector_sidecar.to_string_lossy(),
        );
        let is_bound = vision
            .bound_path
            .as_deref()
            .map(|bound| same_path(bound, &discovered_path.to_string_lossy()))
            .unwrap_or(false);
        if !is_sidecar && is_bound {
            cleanup_items.push(CompanionCleanupItem {
                path: discovered_path.to_string_lossy().to_string(),
                label: discovered_path
                    .file_name()
                    .map(|name| name.to_string_lossy().to_string())
                    .unwrap_or_else(|| discovered_path.to_string_lossy().to_string()),
                kind: "projector".into(),
                size_bytes: fs::metadata(&discovered_path).ok().map(|meta| meta.len()),
                exists: discovered_path.is_file(),
                paired: true,
            });
        }
    }
    cleanup_items.sort_by(|a, b| a.path.cmp(&b.path));
    cleanup_items.dedup_by(|a, b| a.path == b.path && a.kind == b.kind);

    let recommended_mmproj_bytes = vision
        .recommended
        .as_ref()
        .map(|candidate| candidate.size_bytes)
        .unwrap_or(0);
    let combined_size_bytes = main
        .byte_size
        .saturating_add(recommended_mmproj_bytes)
        .saturating_add(mtp.recommended.as_ref().map(|c| c.size_bytes).unwrap_or(0));
    let estimated_ram_bytes = estimate_runtime_bytes(combined_size_bytes);
    CompanionPairing {
        engine: "janas".into(),
        main: main.clone(),
        vision,
        draft: DraftPairing {
            paired: false,
            message: "Draft models are llama.cpp only for Janas.".into(),
            ..DraftPairing::default()
        },
        mtp,
        lora: LoraPairing {
            message: "LoRA adapters are llama.cpp only for Janas.".into(),
            ..LoraPairing::default()
        },
        combined_size_bytes,
        estimated_runtime_bytes: estimated_ram_bytes,
        estimated_ram_bytes,
        estimated_vram_bytes: (combined_size_bytes as f64 * 1.05).round() as u64,
        repo,
        active_bundle_id: saved_bundle
            .map(|bundle| bundle.id.clone())
            .filter(|id| !id.is_empty()),
        cleanup: cleanup_items,
    }
}

fn scan_jns_files(root: &Path) -> Vec<PathBuf> {
    fn walk(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
        if depth > 4 || out.len() >= 600 {
            return;
        }
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, depth + 1, out);
                continue;
            }
            if is_jns_path(&path) {
                out.push(path);
            }
        }
    }
    let mut files = Vec::new();
    walk(root, 0, &mut files);
    files.sort_by(|a, b| a.to_string_lossy().cmp(&b.to_string_lossy()));
    files
}

fn janas_mains_from_paths(paths: &[PathBuf]) -> Vec<(PathBuf, GgufCompanionInfo)> {
    let siblings: Vec<crate::mtp_head::JnsSibling> = paths
        .iter()
        .filter_map(|path| crate::mtp_head::jns_sibling_info(path))
        .collect();
    let mut out = Vec::new();
    for path in paths {
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
            .unwrap_or_default();
        if crate::jns::is_vision_jns_name(&name) {
            continue;
        }
        if crate::mtp_head::is_mtp_jns_name(&name) {
            let size = fs::metadata(path).map(|meta| meta.len()).unwrap_or(0);
            if crate::mtp_head::is_detached_jns_head(&name, size, &siblings) {
                continue;
            }
        }
        let Ok(info) = inspect_jns_companion(path) else {
            continue;
        };
        if info.role.is_main() {
            out.push((path.clone(), info));
        }
    }
    out
}

pub(crate) fn inspect_janas_companions_snapshot(
    store: &SettingsStore,
    path: &str,
) -> AppResult<CompanionPairing> {
    let settings = store.get();
    let root = expand_home(&settings.models_dir);
    let main_path = expand_home(path.trim());
    if !main_path.is_file() {
        return Err(AppError::message(format!(
            "{} does not exist. Choose a local JNS model first.",
            main_path.display()
        )));
    }
    if !is_jns_path(&main_path) {
        return Err(AppError::message("Choose a .jns model first."));
    }
    let main_info = inspect_jns_companion(&main_path)?;
    if !main_info.role.is_main() {
        return Err(AppError::message(format!(
            "{} is not a runnable Janas main model.",
            main_info.file_name
        )));
    }
    let mut paths = scan_jns_files(&root);
    let parent = main_path.parent().unwrap_or_else(|| Path::new("."));
    if let Ok(entries) = fs::read_dir(parent) {
        for entry in entries.flatten() {
            let candidate = entry.path();
            if candidate.is_file() && is_jns_path(&candidate) {
                paths.push(candidate);
            }
        }
    }
    if let Some(bundle) = settings
        .model_bundles
        .iter()
        .find(|bundle| same_path(&bundle.main_model_path, &main_info.path))
    {
        for raw in [&bundle.mmproj_path, &bundle.mtp_path] {
            let candidate = expand_home(raw.trim());
            if candidate.is_file() && is_jns_path(&candidate) {
                paths.push(candidate);
            }
        }
    }
    paths.sort();
    paths.dedup();
    let saved_bundle = settings
        .model_bundles
        .iter()
        .find(|bundle| same_path(&bundle.main_model_path, &main_info.path));
    Ok(janas_pairing_for(
        &settings,
        &root,
        &main_info,
        &main_path,
        &paths,
        saved_bundle,
    ))
}

fn normalize_bundle(mut bundle: ModelBundle) -> ModelBundle {
    bundle.main_model_path = bundle.main_model_path.trim().to_string();
    bundle.mmproj_path = bundle.mmproj_path.trim().to_string();
    bundle.draft_model_path = bundle.draft_model_path.trim().to_string();
    bundle.mtp_path = bundle.mtp_path.trim().to_string();
    bundle.loras = normalize_loras(&bundle.loras);
    bundle.draft_max_tokens = bundle.draft_max_tokens.clamp(1, 64);
    bundle.draft_min_tokens = bundle.draft_min_tokens.min(bundle.draft_max_tokens);
    if !bundle.draft_p_min.is_finite() {
        bundle.draft_p_min = 0.75;
    }
    bundle.draft_p_min = bundle.draft_p_min.clamp(0.0, 1.0);
    if bundle.name.trim().is_empty() {
        bundle.name = Path::new(&bundle.main_model_path)
            .file_stem()
            .map(|stem| stem.to_string_lossy().to_string())
            .filter(|stem| !stem.is_empty())
            .unwrap_or_else(|| "Model bundle".into());
    }
    bundle
}

// ---------------------------------------------------------------------------
// Bundle validation
// ---------------------------------------------------------------------------

fn validate_janas_bundle(bundle: &ModelBundle) -> BundleCheck {
    let mut check = BundleCheck::default();
    let main_path = expand_home(&bundle.main_model_path);
    if !is_jns_path(&main_path) {
        check.errors.push("Choose a .jns main model for a Janas bundle.".into());
        return check;
    }
    let main = match inspect_jns_companion(&main_path) {
        Ok(info) => info,
        Err(err) => {
            check.errors.push(err.to_string());
            return check;
        }
    };
    if !main.role.is_main() {
        check.errors.push(format!(
            "{} is a projector or companion, not a runnable Janas model.",
            main.file_name
        ));
        return check;
    }
    check.combined_size_bytes = main.byte_size;
    check.main = Some(main.clone());

    if !bundle.mmproj_path.is_empty() {
        let projector_path = expand_home(&bundle.mmproj_path);
        if !is_jns_path(&projector_path) {
            check.errors.push(format!(
                "{} is not a Janas .vision.jns projector.",
                projector_path.display()
            ));
        } else {
            match inspect_jns_companion(&projector_path) {
                Ok(projector) => {
                    if main.role != ModelRole::VisionMain {
                        check.errors.push(format!(
                            "{} is a text-only Janas model, so it cannot use a vision projector.",
                            main.file_name
                        ));
                    }
                    if let Some(reason) = janas_projector_problem(&main, &projector) {
                        check.errors.push(format!(
                            "The projector cannot be paired: {reason}. janas-server cannot load this vision encoder."
                        ));
                    }
                    let target = crate::jns::vision_sidecar_path(&main_path);
                    if !same_path(&projector_path.to_string_lossy(), &target.to_string_lossy())
                        && target.exists()
                    {
                        check.errors.push(format!(
                            "{} already exists. Unpair the current projector first, then pair the replacement.",
                            target.display()
                        ));
                    }
                    check.combined_size_bytes = check
                        .combined_size_bytes
                        .saturating_add(projector.byte_size);
                    check.mmproj = Some(projector);
                }
                Err(err) => check.errors.push(err.to_string()),
            }
        }
    } else if main.role == ModelRole::VisionMain {
        check
            .warnings
            .push("This vision model has no .vision.jns projector bound. Images will be rejected until one is paired.".into());
    }

    if !bundle.draft_model_path.is_empty() {
        check
            .errors
            .push("Draft models are llama.cpp only; remove the draft from this Janas bundle.".into());
    }
    if !bundle.loras.is_empty() {
        check
            .errors
            .push("LoRA adapters are llama.cpp only; remove them from this Janas bundle.".into());
    }
    if !bundle.mtp_path.is_empty() {
        let mtp_path = expand_home(&bundle.mtp_path);
        if !is_jns_path(&mtp_path) {
            check.errors.push(
                "A .gguf MTP head must be converted to .jns in the Compiler before it can be paired with Janas.".into(),
            );
        } else {
            match crate::mtp_head::validate_jns_head_pair(&main_path, &mtp_path) {
                Ok(()) => {
                    let target = crate::conversion_plan::sidecar_path(&main_path);
                    if !same_path(&mtp_path.to_string_lossy(), &target.to_string_lossy())
                        && target.exists()
                    {
                        check.errors.push(format!(
                            "{} already exists. Unpair the current MTP head first, then pair the replacement.",
                            target.display()
                        ));
                    }
                    let size = fs::metadata(&mtp_path).map(|meta| meta.len()).unwrap_or(0);
                    check.combined_size_bytes = check.combined_size_bytes.saturating_add(size);
                    check.mtp = Some(GgufCompanionInfo {
                        path: mtp_path.to_string_lossy().to_string(),
                        file_name: mtp_path
                            .file_name()
                            .map(|name| name.to_string_lossy().to_string())
                            .unwrap_or_default(),
                        role: ModelRole::MainLlm,
                        architecture: main.architecture.clone(),
                        name: None,
                        tokenizer_model: None,
                        vocab_size: None,
                        context_length: None,
                        hidden_size: None,
                        projection_dim: None,
                        moe: false,
                        expert_count: None,
                        expert_used_count: None,
                        parameter_estimate: None,
                        byte_size: size,
                        quant: "JNS".into(),
                        tensor_count: 0,
                        vision_tensor_count: 0,
                        vision_markers: Vec::new(),
                        vision_family: None,
                        nextn_layers: 1,
                        mtp_head: None,
                        general_type: None,
                        adapter_alpha: None,
                    });
                }
                Err(err) => check.errors.push(err.to_string()),
            }
        }
    }
    check.estimated_runtime_bytes = estimate_runtime_bytes(check.combined_size_bytes);
    check.ok = check.errors.is_empty();
    check
}

pub fn validate_bundle(bundle: &ModelBundle) -> BundleCheck {
    let bundle = normalize_bundle(bundle.clone());
    let mut check = BundleCheck::default();
    if bundle.main_model_path.is_empty() {
        check.errors.push("Choose a main model for the bundle.".into());
        return check;
    }
    if is_jns_path(Path::new(&expand_home(&bundle.main_model_path))) {
        return validate_janas_bundle(&bundle);
    }

    let main = match inspect_gguf_metadata(&bundle.main_model_path) {
        Ok(info) => info,
        Err(err) => {
            check.errors.push(err.to_string());
            return check;
        }
    };
    if main.role == ModelRole::Mmproj {
        check.errors.push(format!(
            "{} is a vision projector, not a chat model.",
            main.file_name
        ));
    }
    if main.role == ModelRole::DraftCandidate {
        check.warnings.push(format!(
            "{} is a small model; pairing a draft for it is unusual.",
            main.file_name
        ));
    }
    if main.role == ModelRole::LoraAdapter {
        check.errors.push(format!(
            "{} is a LoRA adapter, not a chat model. Attach it to a base model.",
            main.file_name
        ));
    }
    check.combined_size_bytes = main.byte_size;
    check.main = Some(main.clone());

    if !bundle.mmproj_path.is_empty() {
        if main.role != ModelRole::VisionMain {
            check.errors.push(format!(
                "{} is a {}, so it cannot use a vision projector.",
                main.file_name,
                role_label(main.role)
            ));
        }
        match inspect_gguf_metadata(&bundle.mmproj_path) {
            Ok(mmproj) => {
                if mmproj.role != ModelRole::Mmproj {
                    check.errors.push(format!(
                        "{} is a {}, not a vision projector.",
                        mmproj.file_name,
                        role_label(mmproj.role)
                    ));
                }
                if let Some(reason) = projector_mismatch(&main, &mmproj) {
                    check.errors.push(format!(
                        "The projector cannot be paired: {reason}. llama-server exits at load with an n_embd mismatch."
                    ));
                }
                if let (Some(main_family), Some(mmproj_family)) =
                    (main.vision_family.as_deref(), mmproj.vision_family.as_deref())
                {
                    if main_family != mmproj_family {
                        check.errors.push(format!(
                            "The projector is for {mmproj_family}, but the main model is {main_family}. llama-server cannot mix projector families."
                        ));
                    }
                }
                check.combined_size_bytes = check.combined_size_bytes.saturating_add(mmproj.byte_size);
                check.mmproj = Some(mmproj);
            }
            Err(err) => check.errors.push(err.to_string()),
        }
    } else if main.role == ModelRole::VisionMain {
        check.warnings.push(
            "This vision model has no projector bound. Images will be rejected until an mmproj is paired.".into(),
        );
    }

    if !bundle.draft_model_path.is_empty() {
        match inspect_gguf_metadata(&bundle.draft_model_path) {
            Ok(draft) => {
                match draft_compatibility(&main, &draft) {
                    Ok(_) => {}
                    Err(reason) => check.errors.push(format!(
                        "The draft model cannot be paired: {reason}."
                    )),
                }
                check.combined_size_bytes = check.combined_size_bytes.saturating_add(draft.byte_size);
                check.draft = Some(draft);
            }
            Err(err) => check.errors.push(err.to_string()),
        }
    }

    for attachment in &bundle.loras {
        match inspect_gguf_metadata(&attachment.path) {
            Ok(lora) => {
                match lora_compatibility(&main, &lora) {
                    Ok(_) => {}
                    Err(reason) => check.errors.push(format!(
                        "The LoRA adapter {} cannot be attached: {reason}.",
                        lora.file_name
                    )),
                }
                check.combined_size_bytes = check.combined_size_bytes.saturating_add(lora.byte_size);
                check.loras.push(lora);
            }
            Err(err) => check.errors.push(err.to_string()),
        }
    }

    if !bundle.mtp_path.is_empty() {
        if !bundle.draft_model_path.is_empty() {
            check.errors.push(
                "Choose either an MTP head or a draft model, not both: llama.cpp has one speculative draft slot.".into(),
            );
        }
        match inspect_gguf_metadata(&bundle.mtp_path) {
            Ok(mtp) => {
                if mtp.role == ModelRole::Mmproj {
                    check.errors.push(format!(
                        "{} is a vision projector, not an MTP head.",
                        mtp.file_name
                    ));
                }
                if mtp.nextn_layers == 0 {
                    check.errors.push(format!(
                        "{} does not declare MTP / NextN layers, so llama.cpp cannot use it as an MTP head.",
                        mtp.file_name
                    ));
                }
                check.combined_size_bytes = check.combined_size_bytes.saturating_add(mtp.byte_size);
                check.mtp = Some(mtp);
            }
            Err(err) => check.errors.push(err.to_string()),
        }
    }

    if bundle.draft_max_tokens == 0 {
        check.warnings.push("Draft max tokens is 0; llama.cpp will use its own default.".into());
    }
    check.estimated_runtime_bytes = estimate_runtime_bytes(check.combined_size_bytes);
    check.ok = check.errors.is_empty();
    check
}

// ---------------------------------------------------------------------------
// Tauri commands
// ---------------------------------------------------------------------------

#[tauri::command]
pub fn inspect_gguf_companion(path: String) -> AppResult<GgufCompanionInfo> {
    inspect_gguf_metadata(&path)
}

/// Inspecting a model reads the header of every GGUF in the library, so the
/// pairing scan runs on the blocking pool instead of the IPC thread.
#[tauri::command]
pub async fn inspect_model_companions(
    store: State<'_, std::sync::Arc<SettingsStore>>,
    path: String,
) -> AppResult<CompanionPairing> {
    let store = store.inner().clone();
    tauri::async_runtime::spawn_blocking(move || inspect_model_companions_snapshot(&store, &path))
        .await
        .map_err(|err| AppError::message(format!("The model inspection stopped: {err}")))?
}

fn inspect_model_companions_snapshot(
    store: &SettingsStore,
    path: &str,
) -> AppResult<CompanionPairing> {
    if is_jns_path(Path::new(&expand_home(path.trim()))) {
        return inspect_janas_companions_snapshot(store, path);
    }
    let settings = store.get();
    let root = expand_home(&settings.models_dir);
    let expanded = expand_home(path.trim());
    if !expanded.is_file() {
        return Err(AppError::message(format!(
            "{} does not exist. Choose a local GGUF model first.",
            expanded.display()
        )));
    }
    let mut paths = scan_gguf_files(&root);
    if !paths.contains(&expanded) {
        paths.push(expanded.clone());
    }
    push_configured_companions(&mut paths, &settings);
    let library: Vec<String> = paths
        .iter()
        .map(|path| path.to_string_lossy().to_string())
        .collect();
    let mut pairing = find_compatible_companions(
        &expanded.to_string_lossy(),
        &library,
        &settings.llama_mmproj_path,
        &settings.llama_draft_path,
        &settings.llama_mtp_path,
        &settings.llama_loras,
    )?;
    pairing.repo = repo_for_path(&root, &pairing.main.path);
    pairing.active_bundle_id = settings
        .model_bundles
        .iter()
        .find(|bundle| same_path(&bundle.main_model_path, &pairing.main.path))
        .map(|bundle| bundle.id.clone());
    Ok(pairing)
}

#[tauri::command]
pub async fn library_companions(app: AppHandle) -> LibraryCompanions {
    let store = app.state::<std::sync::Arc<SettingsStore>>().inner().clone();
    tauri::async_runtime::spawn_blocking(move || library_companions_snapshot(&store))
        .await
        .unwrap_or_else(|_| LibraryCompanions {
            models: Vec::new(),
            pairings: Vec::new(),
            warnings: Vec::new(),
        })
}

fn library_companions_snapshot(store: &SettingsStore) -> LibraryCompanions {
    let settings = store.get();
    let root = expand_home(&settings.models_dir);
    let mut paths = scan_gguf_files(&root);
    push_configured_companions(&mut paths, &settings);
    let (mut infos, mut warnings) = collect_infos(&paths);
    let mut pairings: Vec<CompanionPairing> = infos
        .iter()
        .filter(|info| info.role.is_main())
        .map(|main| {
            let active_bundle = settings
                .model_bundles
                .iter()
                .find(|bundle| same_path(&bundle.main_model_path, &main.path));
            pair_with_infos(
                main,
                &infos,
                &settings.llama_mmproj_path,
                &settings.llama_draft_path,
                &settings.llama_mtp_path,
                &settings.llama_loras,
                repo_for_path(&root, &main.path),
                active_bundle.map(|bundle| bundle.id.clone()),
            )
        })
        .collect();

    // Janas companions share the exact same pairing shape. Projectors are
    // exposed as synthetic Mmproj infos for the drawer; detached heads and
    // sidecars stay out of the runnable list.
    let jns_paths = scan_jns_files(&root);
    for path in &jns_paths {
        if crate::jns::is_vision_jns_name(
            &path
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_default(),
        ) {
            if let Ok(info) = inspect_jns_companion(path) {
                if info.role == ModelRole::Mmproj {
                    infos.push(info);
                }
            }
        }
    }
    for (path, main) in janas_mains_from_paths(&jns_paths) {
        let saved_bundle = settings
            .model_bundles
            .iter()
            .find(|bundle| same_path(&bundle.main_model_path, &main.path));
        let pairing = janas_pairing_for(
            &settings,
            &root,
            &main,
            &path,
            &jns_paths,
            saved_bundle,
        );
        pairings.push(pairing);
        infos.push(main);
    }
    LibraryCompanions {
        models: infos,
        pairings,
        warnings: {
            warnings.retain(|warning| !warning.contains("GGUF"));
            warnings
        },
    }
}

#[tauri::command]
pub fn validate_model_bundle(bundle: ModelBundle) -> BundleCheck {
    validate_bundle(&bundle)
}

fn atomic_copy_sidecar(source: &Path, target: &Path) -> AppResult<()> {
    let parent = target.parent().ok_or_else(|| {
        AppError::message(format!(
            "Could not find the folder for {}",
            target.display()
        ))
    })?;
    fs::create_dir_all(parent)?;
    let name = target
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| "model.vision.jns".into());
    let part = parent.join(format!(".{name}.{}.pair.part", std::process::id()));
    let _ = fs::remove_file(&part);
    fs::copy(source, &part).map_err(|err| {
        AppError::message(format!(
            "Could not copy {} beside the model: {err}",
            source.display()
        ))
    })?;
    if let Err(err) = fs::rename(&part, target) {
        let _ = fs::remove_file(&part);
        return Err(AppError::message(format!(
            "Could not finish the companion sidecar {}: {err}",
            target.display()
        )));
    }
    Ok(())
}

/// Copy chosen `.vision.jns` / `.jns` MTP candidates to the exact sidecar
/// names Janas auto-discovers. Existing sidecars are never overwritten; the
/// user must unpair first. Sources and collisions are validated before any
/// copy, and newly created sidecars are rolled back if a later copy or the
/// final bundle validation fails.
fn prepare_janas_bundle_sidecars(bundle: &mut ModelBundle) -> AppResult<()> {
    let main = expand_home(&bundle.main_model_path);
    if !main.is_file() || !is_jns_path(&main) {
        return Err(AppError::message(format!(
            "The bundle's .jns main model does not exist: {}",
            main.display()
        )));
    }
    let check = validate_bundle(bundle);
    if !check.ok {
        return Err(AppError::message(check.errors.join(" ")));
    }

    let original = bundle.clone();
    let mut created: Vec<PathBuf> = Vec::new();
    let result: AppResult<()> = (|| {
        if !bundle.mmproj_path.trim().is_empty() {
            let source = expand_home(&bundle.mmproj_path);
            let target = crate::jns::vision_sidecar_path(&main);
            if !same_path(&source.to_string_lossy(), &target.to_string_lossy()) {
                if target.exists() {
                    return Err(AppError::message(format!(
                        "{} already exists. Unpair the current projector first, then pair the replacement.",
                        target.display()
                    )));
                }
                atomic_copy_sidecar(&source, &target)?;
                created.push(target.clone());
            }
            bundle.mmproj_path = target.to_string_lossy().to_string();
        }
        if !bundle.mtp_path.trim().is_empty() {
            let source = expand_home(&bundle.mtp_path);
            let target = crate::conversion_plan::sidecar_path(&main);
            if !same_path(&source.to_string_lossy(), &target.to_string_lossy()) {
                if target.exists() {
                    return Err(AppError::message(format!(
                        "{} already exists. Unpair the current MTP head first, then pair the replacement.",
                        target.display()
                    )));
                }
                atomic_copy_sidecar(&source, &target)?;
                created.push(target.clone());
            }
            bundle.mtp_path = target.to_string_lossy().to_string();
        }
        let final_check = validate_bundle(bundle);
        if !final_check.ok {
            return Err(AppError::message(final_check.errors.join(" ")));
        }
        Ok(())
    })();
    if result.is_err() {
        for path in created.iter().rev() {
            let _ = fs::remove_file(path);
        }
        *bundle = original;
    }
    result
}

fn apply_bundle(settings: &mut AppSettings, bundle: &ModelBundle) -> AppResult<()> {
    if bundle.main_model_path.trim().is_empty() {
        return Err(AppError::message("The bundle has no main model."));
    }
    let main = expand_home(&bundle.main_model_path);
    if !main.is_file() {
        return Err(AppError::message(format!(
            "The bundle's main model does not exist: {}",
            main.display()
        )));
    }
    if is_jns_path(&main) {
        let main_text = main.to_string_lossy().to_string();
        if !bundle.mmproj_path.trim().is_empty() {
            let projector = expand_home(&bundle.mmproj_path);
            if !projector.is_file() {
                return Err(AppError::message(format!(
                    "The bundle's Janas projector does not exist: {}",
                    projector.display()
                )));
            }
        }
        let mtp = if bundle.mtp_path.trim().is_empty() {
            String::new()
        } else {
            let path = expand_home(&bundle.mtp_path);
            if !path.is_file() {
                return Err(AppError::message(format!(
                    "The bundle's MTP head does not exist: {}",
                    path.display()
                )));
            }
            path.to_string_lossy().to_string()
        };
        settings.model_path = main_text;
        settings.mtp_path = mtp.clone();
        settings.mtp_mode = if mtp.is_empty() {
            "auto".into()
        } else {
            "file".into()
        };
        settings.draft_path.clear();
        return Ok(());
    }
    settings.llama_model_path = main.to_string_lossy().to_string();
    settings.llama_mmproj_path = if bundle.mmproj_path.trim().is_empty() {
        String::new()
    } else {
        let path = expand_home(&bundle.mmproj_path);
        if !path.is_file() {
            return Err(AppError::message(format!(
                "The bundle's projector does not exist: {}",
                path.display()
            )));
        }
        path.to_string_lossy().to_string()
    };
    settings.llama_draft_path = if bundle.draft_model_path.trim().is_empty() {
        String::new()
    } else {
        let path = expand_home(&bundle.draft_model_path);
        if !path.is_file() {
            return Err(AppError::message(format!(
                "The bundle's draft model does not exist: {}",
                path.display()
            )));
        }
        path.to_string_lossy().to_string()
    };
    settings.llama_mtp_path = if bundle.mtp_path.trim().is_empty() {
        String::new()
    } else {
        let path = expand_home(&bundle.mtp_path);
        if !path.is_file() {
            return Err(AppError::message(format!(
                "The bundle's MTP head does not exist: {}",
                path.display()
            )));
        }
        path.to_string_lossy().to_string()
    };
    let mut loras = Vec::new();
    for attachment in normalize_loras(&bundle.loras) {
        let path = expand_home(&attachment.path);
        if !path.is_file() {
            return Err(AppError::message(format!(
                "The bundle's LoRA adapter does not exist: {}",
                path.display()
            )));
        }
        loras.push(LoraAttachment {
            path: path.to_string_lossy().to_string(),
            scale: attachment.scale,
        });
    }
    settings.llama_loras = loras;
    // A plain draft model is not an MTP head; a head file is not a draft.
    // They share llama.cpp's single speculative slot.
    if !settings.llama_mtp_path.is_empty() {
        settings.llama_draft_path.clear();
        settings.llama_mtp_mode = "mtp".into();
    } else if !settings.llama_draft_path.is_empty() {
        settings.llama_mtp_mode = "auto".into();
    }
    // No head and no draft: leave the mode alone. A model with native MTP
    // layers can still be launched in MTP mode; the launch guard falls back
    // safely when it has none.
    settings.llama_draft_max = bundle.draft_max_tokens.clamp(1, 64);
    settings.llama_draft_min = bundle.draft_min_tokens.min(settings.llama_draft_max);
    settings.llama_draft_p_min = if bundle.draft_p_min.is_finite() {
        bundle.draft_p_min.clamp(0.0, 1.0)
    } else {
        0.75
    };
    Ok(())
}

/// Persist runtime adapter scales in settings and in the saved bundle of the
/// base model they belong to. The running child already uses these scales; the
/// saved values make the next launch start from the same place.
pub fn persist_live_lora_scales(
    store: &SettingsStore,
    main_model_path: &str,
    loras: &[LoraAttachment],
) -> AppResult<AppSettings> {
    let mut settings = store.get();
    settings.llama_loras = loras.to_vec();
    for bundle in &mut settings.model_bundles {
        if same_path(&bundle.main_model_path, main_model_path) {
            bundle.loras = loras.to_vec();
            bundle.updated_at_ms = now_ms();
        }
    }
    settings.sync_profile_companions(main_model_path);
    store.save(settings)
}

#[tauri::command]
pub fn save_model_bundle(
    store: State<'_, std::sync::Arc<SettingsStore>>,
    bundle: ModelBundle,
) -> AppResult<AppSettings> {
    let mut bundle = normalize_bundle(bundle);
    if is_jns_path(Path::new(&expand_home(&bundle.main_model_path))) {
        prepare_janas_bundle_sidecars(&mut bundle)?;
    }
    let check = validate_bundle(&bundle);
    if !check.ok {
        return Err(AppError::message(check.errors.join(" ")));
    }
    let mut settings = store.get();
    if bundle.id.trim().is_empty() {
        bundle.id = uuid::Uuid::new_v4().to_string();
        bundle.created_at_ms = now_ms();
    }
    bundle.updated_at_ms = now_ms();
    if let Some(existing) = settings
        .model_bundles
        .iter_mut()
        .find(|existing| existing.id == bundle.id)
    {
        if bundle.created_at_ms == 0 {
            bundle.created_at_ms = existing.created_at_ms;
        }
        *existing = bundle.clone();
    } else {
        settings.model_bundles.push(bundle.clone());
    }
    settings.active_bundle_id = bundle.id.clone();
    apply_bundle(&mut settings, &bundle)?;
    settings.sync_profile_companions(&bundle.main_model_path);
    store.save(settings)
}

#[tauri::command]
pub fn delete_model_bundle(
    store: State<'_, std::sync::Arc<SettingsStore>>,
    id: String,
) -> AppResult<AppSettings> {
    let mut settings = store.get();
    settings.model_bundles.retain(|bundle| bundle.id != id);
    if settings.active_bundle_id == id {
        settings.active_bundle_id.clear();
    }
    store.save(settings)
}

#[tauri::command]
pub fn apply_model_bundle(
    store: State<'_, std::sync::Arc<SettingsStore>>,
    id: String,
) -> AppResult<AppSettings> {
    let mut settings = store.get();
    let bundle = settings
        .model_bundles
        .iter()
        .find(|bundle| bundle.id == id)
        .cloned()
        .ok_or_else(|| AppError::message("That model bundle no longer exists."))?;
    let check = validate_bundle(&bundle);
    if !check.ok {
        return Err(AppError::message(check.errors.join(" ")));
    }
    apply_bundle(&mut settings, &bundle)?;
    settings.active_bundle_id = bundle.id.clone();
    settings.sync_profile_companions(&bundle.main_model_path);
    store.save(settings)
}

/// Point llama.cpp at `path`.
///
/// Every caller that activates a GGUF goes through here: a saved bundle is
/// re-applied in one step, and a model without one drops the previous model's
/// projector, draft and MTP head. Without that, llama.cpp either loads another
/// model's vision projector or exits on a draft it cannot pair. A model with a
/// settings profile then applies that profile on top, so the projector, draft
/// and LoRAs the model remembers win over whatever the bundle held.
///
/// Returns the non-blocking warnings the caller should show (for example a
/// companion file that was deleted from disk).
/// Point Janas at `path`. A saved bundle restores this model's projector and
/// MTP head; otherwise the previous model's MTP and draft paths are cleared so
/// the new model cannot launch with another model's sidecar. The MTP mode goes
/// back to auto so an earlier "MTP off" choice cannot hide this model's own
/// discovered sidecar.
pub fn select_janas_model(settings: &mut AppSettings, path: &str) -> AppResult<Vec<String>> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Err(AppError::message("Choose a .jns model to load."));
    }
    let main = expand_home(trimmed);
    if !main.is_file() {
        return Err(AppError::message(format!(
            "The Janas model does not exist: {}",
            main.display()
        )));
    }
    if !is_jns_path(&main) {
        return Err(AppError::message("Choose a .jns model for Janas."));
    }
    let main_text = main.to_string_lossy().to_string();
    if let Some(bundle) = settings
        .model_bundles
        .iter()
        .find(|bundle| same_path(&bundle.main_model_path, &main_text))
        .cloned()
    {
        // A saved bundle may come from an older build or a hand-edited
        // settings file. Validate it before applying so a stale or foreign
        // projector/MTP path cannot survive model selection.
        if validate_bundle(&bundle).ok {
            let before = settings.clone();
            if apply_bundle(settings, &bundle).is_ok() {
                settings.active_bundle_id = bundle.id;
                let warnings = settings.apply_profile_or_baseline(&main_text);
                return Ok(warnings);
            }
            *settings = before;
        }
    }
    settings.model_path = main_text.clone();
    settings.mtp_path.clear();
    settings.mtp_mode = "auto".into();
    settings.draft_path.clear();
    settings.active_bundle_id.clear();
    Ok(settings.apply_profile_or_baseline(&main_text))
}

pub fn select_llama_model(settings: &mut AppSettings, path: &str) -> AppResult<Vec<String>> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Err(AppError::message("Choose a .gguf model to load."));
    }
    let main = expand_home(trimmed);
    if !main.is_file() {
        return Err(AppError::message(format!(
            "The llama.cpp model does not exist: {}",
            main.display()
        )));
    }
    let main_text = main.to_string_lossy().to_string();
    let same_model = same_path(&settings.llama_model_path, &main_text);

    if let Some(bundle) = settings
        .model_bundles
        .iter()
        .find(|bundle| same_path(&bundle.main_model_path, &main_text))
        .cloned()
    {
        let before = settings.clone();
        if apply_bundle(settings, &bundle).is_ok() {
            settings.active_bundle_id = bundle.id;
            let warnings = settings.apply_profile_or_baseline(&main_text);
            return Ok(warnings);
        }
        // A saved bundle can outlive a projector or draft file the user
        // deleted. Loading the main model still beats refusing the primary
        // action, and the broken paths must not survive the attempt either:
        // the Library then shows the missing companion and the pairing drawer
        // can repair it.
        *settings = before;
        settings.llama_model_path = main_text.clone();
        clear_llama_companions(settings);
        let warnings = settings.apply_profile_or_baseline(&main_text);
        return Ok(warnings);
    }

    settings.llama_model_path = main_text.clone();
    if !same_model {
        clear_llama_companions(settings);
    }
    Ok(settings.apply_profile_or_baseline(&main_text))
}

/// Drop companion paths that belong to another main model.
fn clear_llama_companions(settings: &mut AppSettings) {
    settings.llama_mmproj_path.clear();
    settings.llama_draft_path.clear();
    settings.llama_mtp_path.clear();
    settings.llama_loras.clear();
    settings.llama_mtp_mode = "auto".into();
    settings.active_bundle_id.clear();
}

/// Activate a GGUF for llama.cpp from the UI (Library, composer model picker).
/// The model's profile, when one exists, is applied before the supervisor
/// launches the engine.
#[tauri::command]
pub fn choose_llama_model(
    app: tauri::AppHandle,
    store: State<'_, std::sync::Arc<SettingsStore>>,
    path: String,
) -> AppResult<AppSettings> {
    let mut settings = store.get();
    let warnings = select_llama_model(&mut settings, &path)?;
    let saved = store.save(settings)?;
    crate::settings::emit_profile_notices(&app, &warnings);
    Ok(saved)
}

/// One-click pairing used by the composer guardrail and the library drawer.
#[tauri::command(rename_all = "snake_case")]
pub fn pair_model_companions(
    store: State<'_, std::sync::Arc<SettingsStore>>,
    main_path: String,
    mmproj_path: Option<String>,
    draft_path: Option<String>,
    draft_max_tokens: Option<u32>,
    mtp_path: Option<String>,
    loras: Option<Vec<LoraAttachment>>,
) -> AppResult<AppSettings> {
    let mut settings = store.get();
    let main = expand_home(main_path.trim());
    if !main.is_file() {
        return Err(AppError::message(format!(
            "The main model does not exist: {}",
            main.display()
        )));
    }
    let main_text = main.to_string_lossy().to_string();
    let existing = settings
        .model_bundles
        .iter()
        .find(|bundle| same_path(&bundle.main_model_path, &main_text))
        .cloned();
    let bundle = ModelBundle {
        id: existing
            .as_ref()
            .map(|bundle| bundle.id.clone())
            .filter(|id| !id.is_empty())
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string()),
        name: existing
            .as_ref()
            .map(|bundle| bundle.name.clone())
            .filter(|name| !name.trim().is_empty())
            .unwrap_or_default(),
        main_model_path: main.to_string_lossy().to_string(),
        mmproj_path: mmproj_path.unwrap_or_default(),
        draft_model_path: draft_path.unwrap_or_default(),
        mtp_path: mtp_path.unwrap_or_default(),
        loras: loras.unwrap_or_else(|| {
            existing
                .as_ref()
                .map(|bundle| bundle.loras.clone())
                .unwrap_or_default()
        }),
        draft_max_tokens: draft_max_tokens.unwrap_or(settings.llama_draft_max).clamp(1, 64),
        draft_min_tokens: settings.llama_draft_min,
        draft_p_min: settings.llama_draft_p_min,
        created_at_ms: existing
            .as_ref()
            .map(|bundle| bundle.created_at_ms)
            .unwrap_or_else(now_ms),
        updated_at_ms: now_ms(),
    };
    let mut bundle = normalize_bundle(bundle);
    if is_jns_path(Path::new(&expand_home(&bundle.main_model_path))) {
        prepare_janas_bundle_sidecars(&mut bundle)?;
    }
    let check = validate_bundle(&bundle);
    if !check.ok {
        return Err(AppError::message(check.errors.join(" ")));
    }
    if let Some(existing) = settings
        .model_bundles
        .iter_mut()
        .find(|existing| existing.id == bundle.id)
    {
        *existing = bundle.clone();
    } else {
        settings.model_bundles.push(bundle.clone());
    }
    settings.active_bundle_id = bundle.id.clone();
    apply_bundle(&mut settings, &bundle)?;
    settings.sync_profile_companions(&bundle.main_model_path);
    store.save(settings)
}

/// Unpair a Janas vision projector or MTP head without touching another
/// model's saved companions. `kind` is `projector` or `mtp`.
#[tauri::command(rename_all = "snake_case")]
pub fn unpair_jns_companion(
    store: State<'_, std::sync::Arc<SettingsStore>>,
    main_path: String,
    kind: String,
) -> AppResult<crate::mtp_head::MtpUnpairResult> {
    unpair_jns_companion_snapshot(store.inner().as_ref(), &main_path, &kind)
}

pub(crate) fn unpair_jns_companion_snapshot(
    store: &SettingsStore,
    main_path: &str,
    kind: &str,
) -> AppResult<crate::mtp_head::MtpUnpairResult> {
    let normalized = kind.trim().to_ascii_lowercase();
    if normalized == "mtp" {
        return crate::mtp_head::unpair_jns_mtp_snapshot(store, &main_path);
    }
    if normalized != "projector" && normalized != "projection" {
        return Err(AppError::message("Unknown companion kind. Use projector or mtp."));
    }
    let main = expand_home(main_path.trim());
    if !main.is_file() || !is_jns_path(&main) {
        return Err(AppError::message(format!(
            "The main .jns model does not exist: {}",
            main.display()
        )));
    }
    let sidecar = crate::jns::vision_sidecar_path(&main);
    let discovered = crate::jns::vision_sidecar_discovery(&main)
        .map(PathBuf::from)
        .unwrap_or_else(|| sidecar.clone());
    let mut settings = store.get();
    let mut settings_cleared = false;
    let main_text = main.to_string_lossy().to_string();
    for bundle in &mut settings.model_bundles {
        if same_path(&bundle.main_model_path, &main_text)
            && !bundle.mmproj_path.trim().is_empty()
        {
            bundle.mmproj_path.clear();
            settings_cleared = true;
        }
    }
    if settings_cleared {
        store.save(settings)?;
    }
    let mut warnings = Vec::new();
    let mut removed_sidecar = false;
    if sidecar.is_file() {
        if let Err(err) = fs::remove_file(&sidecar) {
            warnings.push(format!(
                "The projector was unpaired in settings, but the sidecar was not removed: {err}"
            ));
        } else {
            removed_sidecar = true;
        }
    } else if discovered != sidecar && discovered.is_file() {
        warnings.push(format!(
            "The shared projector {} may also serve other models, so it was not deleted.",
            discovered.display()
        ));
    }
    Ok(crate::mtp_head::MtpUnpairResult {
        sidecar_path: sidecar.to_string_lossy().to_string(),
        removed_sidecar,
        settings_cleared,
        warnings,
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn janas_projector_checks_family_and_projection_width() {
        let root = std::env::temp_dir().join(format!(
            "janas-vision-check-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).unwrap();
        let main_path = root.join("qwen3.5-4b.jns");
        let good_path = root.join("qwen3.5-4b-q8.vision.jns");
        let narrow_path = root.join("qwen3.5-4b-narrow.vision.jns");
        let gemma_path = root.join("gemma4.vision.jns");
        let unknown_path = root.join("clip.vision.jns");
        crate::jns::write_test_jns(&main_path, "qwen35", 1024, 24, None).unwrap();
        crate::jns::write_test_jns(&good_path, "qwen3vl_vision", 1024, 24, Some(1024))
            .unwrap();
        crate::jns::write_test_jns(&narrow_path, "qwen3vl_vision", 1024, 24, Some(512))
            .unwrap();
        crate::jns::write_test_jns(&gemma_path, "gemma4_vision", 1024, 24, Some(1024))
            .unwrap();
        crate::jns::write_test_jns(&unknown_path, "clip", 1024, 24, Some(1024)).unwrap();

        let main = inspect_jns_companion(&main_path).expect("inspect main");
        assert_eq!(main.role, ModelRole::VisionMain);
        let good = inspect_jns_companion(&good_path).expect("inspect good projector");
        assert_eq!(good.role, ModelRole::Mmproj);
        assert!(janas_projector_problem(&main, &good).is_none());

        let narrow = inspect_jns_companion(&narrow_path).expect("inspect narrow projector");
        let problem = janas_projector_problem(&main, &narrow).expect("width mismatch");
        assert!(problem.contains("width 512"), "{problem}");

        let gemma = inspect_jns_companion(&gemma_path).expect("inspect gemma projector");
        let problem = janas_projector_problem(&main, &gemma).expect("family mismatch");
        assert!(problem.contains("gemma-4"), "{problem}");

        let unknown = inspect_jns_companion(&unknown_path).expect("inspect unknown projector");
        let problem = janas_projector_problem(&main, &unknown).expect("unknown family");
        assert!(problem.contains("supported Janas vision"), "{problem}");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn janas_projector_sidecar_copies_atomically_and_unpairs_only_its_model() {
        let root = std::env::temp_dir().join(format!(
            "janas-vision-pair-{}",
            uuid::Uuid::new_v4()
        ));
        let models = root.join("models");
        fs::create_dir_all(&models).unwrap();
        let first = models.join("qwen3.5-a.jns");
        let second = models.join("qwen3.5-b.jns");
        let source = models.join("qwen3.5-a-q8.vision.jns");
        let other = models.join("qwen3.5-b.vision.jns");
        crate::jns::write_test_jns(&first, "qwen35", 1024, 24, None).unwrap();
        crate::jns::write_test_jns(&second, "qwen35", 1024, 24, None).unwrap();
        crate::jns::write_test_jns(&source, "qwen3vl_vision", 1024, 24, Some(1024))
            .unwrap();
        crate::jns::write_test_jns(&other, "qwen3vl_vision", 1024, 24, Some(1024))
            .unwrap();

        let mut bundle = ModelBundle {
            main_model_path: first.to_string_lossy().to_string(),
            mmproj_path: source.to_string_lossy().to_string(),
            ..ModelBundle::default()
        };
        prepare_janas_bundle_sidecars(&mut bundle).expect("copy the projector");
        let target = crate::jns::vision_sidecar_path(&first);
        assert_eq!(bundle.mmproj_path, target.to_string_lossy());
        assert_eq!(fs::read(&target).unwrap(), fs::read(&source).unwrap());
        assert!(!root.join("models").read_dir().unwrap().any(|entry| {
            entry
                .ok()
                .map(|entry| entry.file_name().to_string_lossy().ends_with(".part"))
                .unwrap_or(false)
        }));

        let mut replacement = bundle.clone();
        replacement.mmproj_path = other.to_string_lossy().to_string();
        let error = prepare_janas_bundle_sidecars(&mut replacement)
            .expect_err("refuse to overwrite an existing sidecar")
            .to_string();
        assert!(error.contains("already exists"), "{error}");
        assert_eq!(fs::read(&target).unwrap(), fs::read(&source).unwrap());

        let config = root.join("config");
        let data = root.join("data");
        let store = SettingsStore::load(config, data, None).expect("load settings");
        let mut settings = store.get();
        settings.models_dir = models.to_string_lossy().to_string();
        settings.model_path = first.to_string_lossy().to_string();
        settings.model_bundles = vec![
            ModelBundle {
                id: "first".into(),
                main_model_path: first.to_string_lossy().to_string(),
                mmproj_path: target.to_string_lossy().to_string(),
                ..ModelBundle::default()
            },
            ModelBundle {
                id: "second".into(),
                main_model_path: second.to_string_lossy().to_string(),
                mmproj_path: other.to_string_lossy().to_string(),
                ..ModelBundle::default()
            },
        ];
        store.save(settings).expect("save bundles");

        let result = unpair_jns_companion_snapshot(
            &store,
            &first.to_string_lossy(),
            "projector",
        )
        .expect("unpair the projector");
        assert!(result.removed_sidecar);
        assert!(result.settings_cleared);
        assert!(!target.exists());
        assert!(other.exists(), "the other model keeps its projector");
        assert!(source.exists(), "the source file outside the sidecar stays");
        let saved = store.get();
        let first_bundle = saved
            .model_bundles
            .iter()
            .find(|entry| entry.id == "first")
            .unwrap();
        assert!(first_bundle.mmproj_path.is_empty());
        let second_bundle = saved
            .model_bundles
            .iter()
            .find(|entry| entry.id == "second")
            .unwrap();
        assert_eq!(second_bundle.mmproj_path, other.to_string_lossy());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn janas_cleanup_lists_only_the_models_own_projector_and_mtp() {
        let root = std::env::temp_dir().join(format!(
            "janas-cleanup-scope-{}",
            uuid::Uuid::new_v4()
        ));
        let models = root.join("models");
        fs::create_dir_all(&models).unwrap();
        let qwen = models.join("qwen3.5-a.jns");
        let qwen_sidecar = models.join("qwen3.5-a.vision.jns");
        let gemma = models.join("gemma-4-e2b.jns");
        let gemma_projector = models.join("gemma-4-e2b.vision.jns");
        let unrelated = models.join("other.vision.jns");
        crate::jns::write_test_jns(&qwen, "qwen35", 1024, 24, None).unwrap();
        let mut qwen_projector = crate::jns::TestJns::new("qwen3vl_vision", 1024, 0);
        qwen_projector.projection_dim = Some(1024);
        qwen_projector.write(&qwen_sidecar).unwrap();
        crate::jns::write_test_jns(&gemma, "gemma4", 2048, 24, None).unwrap();
        let mut gemma_projector_spec = crate::jns::TestJns::new("gemma4_vision", 1024, 0);
        gemma_projector_spec.projection_dim = Some(2048);
        gemma_projector_spec.write(&gemma_projector).unwrap();
        write_projector(&unrelated);

        let main = inspect_jns_companion(&qwen).expect("inspect qwen main");
        let paths = vec![
            qwen.clone(),
            qwen_sidecar.clone(),
            gemma.clone(),
            gemma_projector.clone(),
            unrelated.clone(),
        ];
        let pairing = janas_pairing_for(
            &AppSettings::default(),
            &models,
            &main,
            &qwen,
            &paths,
            None,
        );
        assert_eq!(
            pairing.vision.bound_path.as_deref(),
            Some(qwen_sidecar.to_string_lossy().as_ref())
        );
        assert!(pairing
            .cleanup
            .iter()
            .any(|item| same_path(&item.path, &qwen_sidecar.to_string_lossy())));
        assert!(pairing.cleanup.iter().all(|item| {
            !same_path(&item.path, &gemma_projector.to_string_lossy())
                && !same_path(&item.path, &unrelated.to_string_lossy())
        }));
        assert!(pairing
            .vision
            .candidates
            .iter()
            .any(|candidate| candidate.file_name == "gemma-4-e2b.vision.jns"));

        // Without an exact sidecar, another model's projector in the same
        // folder must not appear as this model's cleanup item.
        fs::remove_file(&qwen_sidecar).unwrap();
        let paths = vec![qwen.clone(), gemma.clone(), gemma_projector, unrelated];
        let pairing = janas_pairing_for(
            &AppSettings::default(),
            &models,
            &main,
            &qwen,
            &paths,
            None,
        );
        assert!(pairing.cleanup.is_empty(), "{:?}", pairing.cleanup);
        let _ = fs::remove_dir_all(&root);
    }

    fn write_projector(path: &Path) {
        let mut spec = crate::jns::TestJns::new("qwen3vl_vision", 1024, 0);
        spec.projection_dim = Some(1024);
        spec.write(path).unwrap();
    }

    #[test]
    fn janas_bundle_refuses_collisions_and_prepares_transactionally() {
        let root = std::env::temp_dir().join(format!(
            "janas-bundle-txn-{}",
            uuid::Uuid::new_v4()
        ));
        let models = root.join("models");
        fs::create_dir_all(&models).unwrap();
        let main = models.join("qwen3.5-a.jns");
        let target_projector = crate::jns::vision_sidecar_path(&main);
        let target_mtp = crate::conversion_plan::sidecar_path(&main);
        let alternate_projector = models.join("qwen3.5-a-alt.vision.jns");
        let alternate_mtp = models.join("qwen3.5-a-mtp-q4k.jns");
        let bad_mtp = models.join("qwen3.5-a-mtp-q8.jns");

        let mut main_spec = crate::jns::TestJns::new("qwen35", 1024, 24);
        main_spec.pad_bytes = 64 * 1024;
        main_spec.write(&main).unwrap();
        write_projector(&target_projector);
        write_projector(&alternate_projector);
        crate::jns::TestJns::new("qwen35", 1024, 1)
            .write(&target_mtp)
            .unwrap();
        crate::jns::TestJns::new("qwen35", 1024, 1)
            .write(&alternate_mtp)
            .unwrap();
        crate::jns::TestJns::new("other", 1024, 1)
            .write(&bad_mtp)
            .unwrap();

        let projector_collision = ModelBundle {
            main_model_path: main.to_string_lossy().to_string(),
            mmproj_path: alternate_projector.to_string_lossy().to_string(),
            ..ModelBundle::default()
        };
        let check = validate_bundle(&projector_collision);
        assert!(!check.ok);
        assert!(check.errors.iter().any(|error| error.contains("already exists")), "{:?}", check.errors);
        let mut attempted = projector_collision.clone();
        let error = prepare_janas_bundle_sidecars(&mut attempted)
            .expect_err("refuse to overwrite the projector")
            .to_string();
        assert!(error.contains("already exists"), "{error}");
        assert_eq!(attempted.mmproj_path, alternate_projector.to_string_lossy());

        let mtp_collision = ModelBundle {
            main_model_path: main.to_string_lossy().to_string(),
            mtp_path: alternate_mtp.to_string_lossy().to_string(),
            ..ModelBundle::default()
        };
        let check = validate_bundle(&mtp_collision);
        assert!(!check.ok);
        assert!(check.errors.iter().any(|error| error.contains("already exists")), "{:?}", check.errors);
        let mut attempted = mtp_collision.clone();
        let error = prepare_janas_bundle_sidecars(&mut attempted)
            .expect_err("refuse to overwrite the MTP sidecar")
            .to_string();
        assert!(error.contains("already exists"), "{error}");

        // Remove the existing sidecars so only the bad head blocks the bundle;
        // a failed transaction must not leave the projector copy behind.
        fs::remove_file(&target_projector).unwrap();
        fs::remove_file(&target_mtp).unwrap();
        let mut failing = ModelBundle {
            main_model_path: main.to_string_lossy().to_string(),
            mmproj_path: alternate_projector.to_string_lossy().to_string(),
            mtp_path: bad_mtp.to_string_lossy().to_string(),
            ..ModelBundle::default()
        };
        let error = prepare_janas_bundle_sidecars(&mut failing)
            .expect_err("refuse the mismatched MTP head")
            .to_string();
        assert!(error.contains("architecture"), "{error}");
        assert!(!target_projector.exists(), "no projector copy on failure");
        assert_eq!(failing.mmproj_path, alternate_projector.to_string_lossy());
        assert_eq!(failing.mtp_path, bad_mtp.to_string_lossy());

        let mut valid = ModelBundle {
            main_model_path: main.to_string_lossy().to_string(),
            mmproj_path: alternate_projector.to_string_lossy().to_string(),
            mtp_path: alternate_mtp.to_string_lossy().to_string(),
            ..ModelBundle::default()
        };
        prepare_janas_bundle_sidecars(&mut valid).expect("copy both sidecars");
        assert_eq!(valid.mmproj_path, target_projector.to_string_lossy());
        assert_eq!(valid.mtp_path, target_mtp.to_string_lossy());
        assert_eq!(fs::read(&target_projector).unwrap(), fs::read(&alternate_projector).unwrap());
        assert_eq!(fs::read(&target_mtp).unwrap(), fs::read(&alternate_mtp).unwrap());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn selecting_a_janas_model_clears_stale_mtp_and_restores_its_bundle() {
        let root = std::env::temp_dir().join(format!(
            "janas-select-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).unwrap();
        let first = root.join("first.jns");
        let second = root.join("second.jns");
        let sidecar = root.join("second-mtp.jns");
        crate::jns::write_test_jns(&first, "qwen35", 1024, 24, None).unwrap();
        let mut second_spec = crate::jns::TestJns::new("qwen35", 1024, 24);
        second_spec.pad_bytes = 64 * 1024;
        second_spec.write(&second).unwrap();
        crate::jns::TestJns::new("qwen35", 1024, 1)
            .write(&sidecar)
            .unwrap();

        let mut settings = AppSettings::default();
        settings.model_path = first.to_string_lossy().to_string();
        settings.mtp_mode = "off".into();
        settings.mtp_path = "/models/first-mtp.jns".into();
        settings.draft_path = "/models/first-draft.jns".into();
        select_janas_model(&mut settings, &second.to_string_lossy()).expect("select second");
        assert_eq!(settings.model_path, second.to_string_lossy());
        assert!(settings.mtp_path.is_empty(), "stale MTP path is dropped");
        assert_eq!(settings.mtp_mode, "auto", "an old off choice does not block a new model");
        assert!(settings.draft_path.is_empty(), "Janas has no draft model");

        settings.model_bundles.push(ModelBundle {
            id: "second".into(),
            main_model_path: second.to_string_lossy().to_string(),
            mtp_path: sidecar.to_string_lossy().to_string(),
            ..ModelBundle::default()
        });
        settings.mtp_mode = "off".into();
        select_janas_model(&mut settings, &second.to_string_lossy()).expect("restore bundle");
        assert_eq!(settings.mtp_mode, "file");
        assert_eq!(settings.mtp_path, sidecar.to_string_lossy());
        assert_eq!(settings.active_bundle_id, "second");

        // A manually edited bundle that names another model's sidecar must
        // not pass validation on model selection.
        let other = root.join("other.jns");
        let other_sidecar = root.join("other-mtp.jns");
        let mut other_spec = crate::jns::TestJns::new("qwen35", 1024, 24);
        other_spec.pad_bytes = 64 * 1024;
        other_spec.write(&other).unwrap();
        crate::jns::TestJns::new("qwen35", 1024, 1)
            .write(&other_sidecar)
            .unwrap();
        settings
            .model_bundles
            .iter_mut()
            .find(|bundle| bundle.id == "second")
            .unwrap()
            .mtp_path = other_sidecar.to_string_lossy().to_string();
        select_janas_model(&mut settings, &second.to_string_lossy()).expect("reject stale bundle");
        assert!(settings.mtp_path.is_empty(), "foreign MTP path is not applied");
        assert_eq!(settings.mtp_mode, "auto");
        let _ = fs::remove_dir_all(&root);
    }

    fn header(tensor_count: u64, metadata_count: u64) -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(tensor_count.to_le_bytes());
        bytes.extend(metadata_count.to_le_bytes());
        bytes
    }

    fn push_key(bytes: &mut Vec<u8>, key: &str) {
        bytes.extend((key.len() as u64).to_le_bytes());
        bytes.extend(key.as_bytes());
    }

    fn push_string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend((value.len() as u64).to_le_bytes());
        bytes.extend(value.as_bytes());
    }

    fn push_kv_string(bytes: &mut Vec<u8>, key: &str, value: &str) {
        push_key(bytes, key);
        bytes.extend(TYPE_STRING.to_le_bytes());
        push_string(bytes, value);
    }

    fn push_kv_u32(bytes: &mut Vec<u8>, key: &str, value: u32) {
        push_key(bytes, key);
        bytes.extend(TYPE_UINT32.to_le_bytes());
        bytes.extend(value.to_le_bytes());
    }

    fn push_kv_string_array(bytes: &mut Vec<u8>, key: &str, values: &[&str]) {
        push_key(bytes, key);
        bytes.extend(TYPE_ARRAY.to_le_bytes());
        bytes.extend(TYPE_STRING.to_le_bytes());
        bytes.extend((values.len() as u64).to_le_bytes());
        for value in values {
            push_string(bytes, value);
        }
    }

    fn push_tokens(bytes: &mut Vec<u8>, key: &str, tokens: &[&str]) {
        push_kv_string_array(bytes, key, tokens);
    }

    fn push_tensor(bytes: &mut Vec<u8>, name: &str, dims: &[u64], ggml_type: u32) {
        push_key(bytes, name);
        bytes.extend((dims.len() as u32).to_le_bytes());
        for dim in dims {
            bytes.extend(dim.to_le_bytes());
        }
        bytes.extend(ggml_type.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
    }

    fn parse(bytes: Vec<u8>) -> ParsedHeader {
        read_gguf(&mut Cursor::new(bytes)).expect("valid synthetic GGUF")
    }

    fn info(
        path: &str,
        role: ModelRole,
        architecture: Option<&str>,
        vocab: Option<u32>,
        params: u64,
        size: u64,
        family: Option<&str>,
    ) -> GgufCompanionInfo {
        GgufCompanionInfo {
            path: path.into(),
            file_name: Path::new(path)
                .file_name()
                .unwrap()
                .to_string_lossy()
                .to_string(),
            role,
            architecture: architecture.map(str::to_string),
            name: None,
            tokenizer_model: Some("gpt2".into()),
            vocab_size: vocab,
            context_length: Some(32_768),
            hidden_size: None,
            projection_dim: None,
            moe: false,
            expert_count: None,
            expert_used_count: None,
            parameter_estimate: Some(params),
            byte_size: size,
            quant: "Q4_K_M".into(),
            tensor_count: 10,
            vision_tensor_count: 0,
            vision_markers: Vec::new(),
            vision_family: family.map(str::to_string),
            nextn_layers: 0,
            mtp_head: None,
            general_type: None,
            adapter_alpha: None,
        }
    }

    #[test]
    fn reads_vocab_context_and_parameters_without_touching_weights() {
        let mut bytes = header(3, 6);
        push_kv_string(&mut bytes, "general.architecture", "qwen2");
        push_kv_string(&mut bytes, "general.name", "Qwen2.5 7B Instruct");
        push_kv_string(&mut bytes, "tokenizer.ggml.model", "gpt2");
        push_kv_u32(&mut bytes, "qwen2.context_length", 32_768);
        push_tokens(&mut bytes, "tokenizer.ggml.tokens", &["a", "b", "c", "d"]);
        push_kv_u32(&mut bytes, "qwen2.block_count", 28);
        push_tensor(&mut bytes, "token_embd.weight", &[8, 4], 12);
        push_tensor(&mut bytes, "blk.0.attn_q.weight", &[8, 8], 12);
        push_tensor(&mut bytes, "output.weight", &[8, 4], 12);
        // Tensor payloads are intentionally absent: the parser must not read them.

        let parsed = parse(bytes);
        assert_eq!(parsed.architecture.as_deref(), Some("qwen2"));
        assert_eq!(parsed.vocab_size, Some(4));
        assert_eq!(parsed.context_length, Some(32_768));
        assert_eq!(parsed.tensor_count, 3);
        assert_eq!(parsed.parameter_estimate, 32 + 64 + 32);
        assert!(!parsed.clip_architecture);
    }

    #[test]
    fn reads_moe_experts_from_metadata_and_expert_tensors() {
        let mut bytes = header(2, 4);
        push_kv_string(&mut bytes, "general.architecture", "qwen3moe");
        push_kv_u32(&mut bytes, "qwen3moe.expert_count", 128);
        push_kv_u32(&mut bytes, "qwen3moe.expert_used_count", 8);
        push_kv_u32(&mut bytes, "qwen3moe.block_count", 48);
        push_tensor(&mut bytes, "blk.0.ffn_gate_inp.weight", &[8, 8], 12);
        push_tensor(&mut bytes, "blk.0.ffn_down_exps.weight", &[8, 8], 12);

        let parsed = parse(bytes);
        assert!(parsed.is_moe());
        assert_eq!(parsed.expert_count, Some(128));
        assert_eq!(parsed.expert_used_count, Some(8));

        // Expert tensors alone mark an MoE whose converter omitted the counts.
        let mut tensor_only = header(1, 1);
        push_kv_string(&mut tensor_only, "general.architecture", "lfm2moe");
        push_tensor(&mut tensor_only, "blk.2.ffn_gate_exps.weight", &[8, 8], 12);
        let parsed = parse(tensor_only);
        assert!(parsed.is_moe());
        assert_eq!(parsed.expert_count, None);
        assert_eq!(parsed.expert_used_count, None);
    }

    #[test]
    fn skips_large_metadata_arrays_and_finds_later_keys() {
        let mut bytes = header(1, 3);
        push_tokens(
            &mut bytes,
            "tokenizer.ggml.tokens",
            &["alpha", "beta", "gamma", "delta", "epsilon"],
        );
        push_kv_string(&mut bytes, "llama.rope.scaling.type", "linear");
        push_kv_u32(&mut bytes, "llama.context_length", 8_192);
        push_tensor(&mut bytes, "token_embd.weight", &[16, 5], 1);

        let parsed = parse(bytes);
        assert_eq!(parsed.vocab_size, Some(5));
        assert_eq!(parsed.context_length, Some(8_192));
    }

    #[test]
    fn classifies_a_clip_projector_from_metadata_and_tensors() {
        let mut bytes = header(3, 4);
        push_kv_string(&mut bytes, "general.architecture", "clip");
        push_kv_string(&mut bytes, "general.name", "Qwen2.5-VL mmproj");
        push_kv_string(&mut bytes, "clip.projector_type", "qwen2vl_merger");
        push_kv_u32(&mut bytes, "clip.vision.image_size", 448);
        push_tensor(&mut bytes, "mm.0.weight", &[8, 8], 1);
        push_tensor(&mut bytes, "v.blk.0.attn_q.weight", &[8, 8], 1);
        push_tensor(&mut bytes, "v.position_embd.weight", &[8, 8], 1);

        let parsed = parse(bytes);
        assert!(parsed.clip_architecture);
        assert_eq!(parsed.vocab_size, None);
        assert_eq!(parsed.vision_tensor_count, 3);
        let (role, family) = classify(
            false,
            "mmproj-model-f16.gguf",
            parsed.architecture.as_deref(),
            parsed.name.as_deref(),
            parsed.vocab_size,
            parsed.vision_tensor_count,
            &parsed.vision_markers,
            &parsed.modality_tags,
            parsed.clip_architecture,
            Some(parsed.parameter_estimate),
        );
        assert_eq!(role, ModelRole::Mmproj);
        assert_eq!(family.as_deref(), Some("qwen2.5-vl"));
    }

    #[test]
    fn classifies_vision_main_and_plain_main() {
        let vision = classify(
            false,
            "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
            Some("qwen2vl"),
            Some("Qwen2.5-VL-7B-Instruct"),
            Some(152_064),
            0,
            &[],
            &[],
            false,
            Some(7_600_000_000),
        );
        assert_eq!(vision.0, ModelRole::VisionMain);
        assert_eq!(vision.1.as_deref(), Some("qwen2.5-vl"));

        let plain = classify(
            false,
            "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
            Some("qwen2"),
            Some("Qwen2.5 7B Instruct"),
            Some(152_064),
            0,
            &[],
            &[],
            false,
            Some(7_600_000_000),
        );
        assert_eq!(plain.0, ModelRole::MainLlm);
        assert!(plain.1.is_none());
    }

    #[test]
    fn image_pipeline_tag_makes_a_model_vision_without_vision_tensors() {
        // Qwen3.5-4B ships its vision tower as a separate mmproj, so its own
        // GGUF has no vision tensors and no `-VL` in the name. Only the Hugging
        // Face pipeline tag says it accepts images.
        let mut bytes = header(1, 4);
        push_kv_string(&mut bytes, "general.architecture", "qwen35");
        push_kv_string(&mut bytes, "general.name", "Qwen3.5-4B");
        push_kv_string_array(
            &mut bytes,
            "general.tags",
            &["unsloth", "image-text-to-text"],
        );
        push_kv_string(&mut bytes, "tokenizer.ggml.model", "gpt2");
        push_tensor(&mut bytes, "token_embd.weight", &[248_320, 2560], 1);

        let parsed = parse(bytes);
        assert_eq!(parsed.vision_tensor_count, 0);
        assert_eq!(parsed.modality_tags.len(), 2);
        let (role, family) = classify(
            false,
            "Qwen3.5-4B-Q4_K_M.gguf",
            parsed.architecture.as_deref(),
            parsed.name.as_deref(),
            parsed.vocab_size,
            parsed.vision_tensor_count,
            &parsed.vision_markers,
            &parsed.modality_tags,
            parsed.clip_architecture,
            Some(parsed.parameter_estimate),
        );
        assert_eq!(role, ModelRole::VisionMain);
        assert!(family.is_none());

        // A text-only tag stays a plain main model even at the same size.
        let mut text = header(1, 4);
        push_kv_string(&mut text, "general.architecture", "qwen35");
        push_kv_string(&mut text, "general.name", "Qwen3.5-Text-4B");
        push_kv_string_array(&mut text, "general.tags", &["text-generation"]);
        push_kv_string(&mut text, "tokenizer.ggml.model", "gpt2");
        push_tensor(&mut text, "token_embd.weight", &[248_320, 32_768], 1);

        let parsed = parse(text);
        let (role, family) = classify(
            false,
            "Qwen3.5-Text-4B-Q4_K_M.gguf",
            parsed.architecture.as_deref(),
            parsed.name.as_deref(),
            parsed.vocab_size,
            parsed.vision_tensor_count,
            &parsed.vision_markers,
            &parsed.modality_tags,
            parsed.clip_architecture,
            Some(parsed.parameter_estimate),
        );
        assert_eq!(role, ModelRole::MainLlm);
        assert!(family.is_none());
    }

    #[test]
    fn gemma_3_1b_is_text_but_4b_needs_a_projector() {
        let small = classify(
            false,
            "gemma-3-1b-it-Q4_K_M.gguf",
            Some("gemma3"),
            Some("gemma-3-1b-it"),
            Some(262_144),
            0,
            &[],
            &[],
            false,
            Some(1_000_000_000),
        );
        assert_eq!(small.0, ModelRole::DraftCandidate);

        let large = classify(
            false,
            "gemma-3-4b-it-Q4_K_M.gguf",
            Some("gemma3"),
            Some("gemma-3-4b-it"),
            Some(262_144),
            0,
            &[],
            &[],
            false,
            Some(4_300_000_000),
        );
        assert_eq!(large.0, ModelRole::VisionMain);
        assert_eq!(large.1.as_deref(), Some("gemma-3"));
    }

    #[test]
    fn rejects_non_gguf_and_huge_headers() {
        assert!(read_gguf(&mut Cursor::new(b"not a gguf".to_vec())).is_err());
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend((MAX_METADATA_ENTRIES + 1).to_le_bytes());
        let error = read_gguf(&mut Cursor::new(bytes)).unwrap_err();
        assert!(error.contains("unreasonable"), "{error}");
    }

    #[test]
    fn draft_pairing_requires_exact_architecture_and_vocabulary() {
        let main = info(
            "/models/qwen/main.gguf",
            ModelRole::MainLlm,
            Some("qwen2"),
            Some(151_936),
            7_000_000_000,
            4_000,
            None,
        );
        let good = info(
            "/models/qwen/draft.gguf",
            ModelRole::DraftCandidate,
            Some("qwen2"),
            Some(151_936),
            500_000_000,
            300,
            None,
        );
        let wrong_vocab = info(
            "/models/qwen/draft2.gguf",
            ModelRole::DraftCandidate,
            Some("qwen2"),
            Some(151_936 - 1),
            500_000_000,
            300,
            None,
        );
        let wrong_arch = info(
            "/models/qwen/draft3.gguf",
            ModelRole::DraftCandidate,
            Some("llama"),
            Some(151_936),
            500_000_000,
            300,
            None,
        );

        assert!(draft_compatibility(&main, &good).is_ok());
        let vocab_error = draft_compatibility(&main, &wrong_vocab).unwrap_err();
        assert!(vocab_error.contains("vocabulary size differs"), "{vocab_error}");
        let arch_error = draft_compatibility(&main, &wrong_arch).unwrap_err();
        assert!(arch_error.contains("architecture differs"), "{arch_error}");
    }

    #[test]
    fn a_dflash_drafter_pairs_across_architectures_with_the_same_vocab() {
        let mut main = info(
            "/models/qwen/Qwen3.5-9B-Q4_K_M.gguf",
            ModelRole::MainLlm,
            Some("qwen35"),
            Some(248_320),
            9_000_000_000,
            5_600,
            None,
        );
        main.hidden_size = Some(4_096);
        let mut drafter = info(
            "/models/qwen/Qwen3.5-9B-drafter-Q4_K_M.gguf",
            ModelRole::DraftCandidate,
            Some("dflash"),
            Some(248_320),
            1_600_000_000,
            900,
            None,
        );
        drafter.hidden_size = Some(4_096);
        let reasons = draft_compatibility(&main, &drafter).expect("dflash drafter pairs");
        assert!(
            reasons.iter().any(|reason| reason.contains("draft-dflash")),
            "{reasons:?}"
        );
        assert_eq!(draft_spec_type(&drafter), Some("draft-dflash"));

        // The vocabulary is still the hard requirement for a cross-arch pair.
        let wrong_vocab = info(
            "/models/qwen/Qwen3.5-drafter-other-vocab.gguf",
            ModelRole::DraftCandidate,
            Some("dflash"),
            Some(151_936),
            1_600_000_000,
            900,
            None,
        );
        let vocab_error = draft_compatibility(&main, &wrong_vocab).unwrap_err();
        assert!(vocab_error.contains("vocabulary size differs"), "{vocab_error}");

        // A drafter trained for a narrower target cannot read this model's
        // hidden states, even with a shared vocabulary.
        let mut narrow_target = info(
            "/models/qwen/Qwen3.5-4B-drafter.gguf",
            ModelRole::DraftCandidate,
            Some("dflash"),
            Some(248_320),
            1_600_000_000,
            900,
            None,
        );
        narrow_target.hidden_size = Some(2_560);
        let hidden_error = draft_compatibility(&main, &narrow_target).unwrap_err();
        assert!(hidden_error.contains("target hidden size differs"), "{hidden_error}");

        // A same-size file from an unrelated architecture is not a drafter.
        let other = info(
            "/models/qwen/unrelated-small.gguf",
            ModelRole::DraftCandidate,
            Some("llama"),
            Some(248_320),
            1_600_000_000,
            900,
            None,
        );
        let arch_error = draft_compatibility(&main, &other).unwrap_err();
        assert!(arch_error.contains("architecture differs"), "{arch_error}");
    }

    #[test]
    fn a_projector_beside_the_weights_makes_a_main_a_vision_model() {
        let dir = std::env::temp_dir().join(format!(
            "janas-sibling-mmproj-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create test directory");
        let main = dir.join("model.gguf");
        std::fs::write(&main, b"GGUF-test").expect("write main");
        std::fs::write(dir.join("mmproj-F16.gguf"), b"GGUF-mmproj").expect("write projector");
        assert!(sibling_projector_for(&main, "model.gguf"));

        // A crowded folder needs shared naming before the projector counts.
        std::fs::write(dir.join("other-model.gguf"), b"GGUF-test").expect("write other");
        std::fs::write(dir.join("third-model.gguf"), b"GGUF-test").expect("write third");
        assert!(!sibling_projector_for(&main, "model.gguf"));

        let named = dir.join("Qwen3.5-9B-Uncensored-Q4_K_M.gguf");
        std::fs::write(&named, b"GGUF-test").expect("write named main");
        std::fs::write(
            dir.join("mmproj-Qwen3.5-9B-Uncensored-BF16.gguf"),
            b"GGUF-mmproj",
        )
        .expect("write named projector");
        assert!(sibling_projector_for(
            &named,
            "Qwen3.5-9B-Uncensored-Q4_K_M.gguf"
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn vision_pairing_prefers_same_family_and_flags_missing() {
        let main = info(
            "/models/qwen/main.gguf",
            ModelRole::VisionMain,
            Some("qwen2vl"),
            Some(151_936),
            7_000_000_000,
            4_000,
            Some("qwen2.5-vl"),
        );
        let matching = info(
            "/models/qwen/mmproj-model-f16.gguf",
            ModelRole::Mmproj,
            Some("clip"),
            None,
            600_000_000,
            900,
            Some("qwen2.5-vl"),
        );
        let mismatched = info(
            "/models/other/mmproj-llava-f16.gguf",
            ModelRole::Mmproj,
            Some("clip"),
            None,
            600_000_000,
            900,
            Some("llava"),
        );
        let infos = vec![main.clone(), matching.clone(), mismatched.clone()];

        let pairing = pair_with_infos(&main, &infos, "", "", "", &[], None, None);
        assert!(pairing.vision.missing);
        assert_eq!(
            pairing
                .vision
                .recommended
                .as_ref()
                .map(|candidate| candidate.path.as_str()),
            Some(matching.path.as_str())
        );
        assert!(pairing.vision.candidates[0].compatible);
        assert!(!pairing
            .vision
            .candidates
            .iter()
            .find(|candidate| candidate.path == mismatched.path)
            .unwrap()
            .compatible);

        let bound = pair_with_infos(&main, &infos, &matching.path, "", "", &[], None, None);
        assert!(!bound.vision.missing);
        assert_eq!(bound.vision.bound_path.as_deref(), Some(matching.path.as_str()));
    }

    #[test]
    fn bundle_validation_blocks_a_vocab_mismatch() {
        let root = std::env::temp_dir().join(format!(
            "janas-bundle-test-{}-{}",
            std::process::id(),
            now_ms()
        ));
        fs::create_dir_all(&root).expect("create test root");

        let main_path = root.join("main.gguf");
        let draft_path = root.join("draft.gguf");
        let mmproj_path = root.join("mmproj-model-f16.gguf");

        let mut main = header(1, 6);
        push_kv_string(&mut main, "general.architecture", "qwen2");
        push_kv_string(&mut main, "general.name", "Qwen2.5-VL-7B-Instruct");
        push_kv_string(&mut main, "tokenizer.ggml.model", "gpt2");
        push_kv_u32(&mut main, "qwen2.context_length", 32_768);
        push_tokens(&mut main, "tokenizer.ggml.tokens", &["a", "b"]);
        push_kv_string(&mut main, "qwen2.vision.projector", "qwen2vl");
        push_tensor(&mut main, "token_embd.weight", &[8, 2], 12);
        fs::write(&main_path, main).unwrap();

        let mut draft = header(1, 2);
        push_kv_string(&mut draft, "general.architecture", "qwen2");
        push_tokens(&mut draft, "tokenizer.ggml.tokens", &["a", "b", "c"]);
        push_tensor(&mut draft, "token_embd.weight", &[8, 3], 12);
        fs::write(&draft_path, draft).unwrap();

        let mut mmproj = header(1, 2);
        push_kv_string(&mut mmproj, "general.architecture", "clip");
        push_kv_string(&mut mmproj, "general.name", "Qwen2.5-VL mmproj");
        push_tensor(&mut mmproj, "mm.0.weight", &[4, 4], 1);
        fs::write(&mmproj_path, mmproj).unwrap();

        let bundle = ModelBundle {
            main_model_path: main_path.to_string_lossy().to_string(),
            mmproj_path: mmproj_path.to_string_lossy().to_string(),
            draft_model_path: draft_path.to_string_lossy().to_string(),
            draft_max_tokens: 8,
            ..ModelBundle::default()
        };
        let check = validate_bundle(&bundle);
        assert!(!check.ok);
        assert!(
            check
                .errors
                .iter()
                .any(|error| error.contains("vocabulary size differs")),
            "{:?}",
            check.errors
        );

        let clean = ModelBundle {
            draft_model_path: String::new(),
            mmproj_path: String::new(),
            ..bundle
        };
        let check = validate_bundle(&clean);
        assert!(check.ok, "{:?}", check.errors);
        assert!(check.warnings.iter().any(|warning| warning.contains("projector")));
        assert!(check.combined_size_bytes > 0);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_bundle_accepts_a_nextn_mtp_head_and_rejects_plain_files() {
        let root = std::env::temp_dir().join(format!(
            "janas-mtp-bundle-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).expect("create test root");
        let main_path = root.join("main.gguf");
        let head_path = root.join("mtp-main-q8_0.gguf");
        let plain_path = root.join("mtp-plain-q8_0.gguf");

        let mut main = header(1, 2);
        push_kv_string(&mut main, "general.architecture", "qwen2");
        push_tokens(&mut main, "tokenizer.ggml.tokens", &["a", "b"]);
        push_tensor(&mut main, "token_embd.weight", &[8, 2], 12);
        fs::write(&main_path, main).expect("write main model");

        let mut head = header(0, 2);
        push_kv_string(&mut head, "general.architecture", "qwen2");
        push_kv_u32(&mut head, "qwen2.nextn_predict_layers", 1);
        fs::write(&head_path, head).expect("write MTP head");

        let mut plain = header(0, 1);
        push_kv_string(&mut plain, "general.architecture", "qwen2");
        fs::write(&plain_path, plain).expect("write plain file");

        let bundle = ModelBundle {
            main_model_path: main_path.to_string_lossy().to_string(),
            mtp_path: head_path.to_string_lossy().to_string(),
            ..ModelBundle::default()
        };
        let check = validate_bundle(&bundle);
        assert!(check.ok, "{:?}", check.errors);
        assert!(check.mtp.is_some());

        let plain_bundle = ModelBundle {
            mtp_path: plain_path.to_string_lossy().to_string(),
            ..bundle
        };
        let check = validate_bundle(&plain_bundle);
        assert!(!check.ok);
        assert!(
            check
                .errors
                .iter()
                .any(|error| error.contains("does not declare MTP")),
            "{:?}",
            check.errors
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn finds_the_repo_for_a_model_downloaded_into_a_publisher_folder() {
        let root = std::env::temp_dir().join(format!(
            "janas-repo-lookup-{}",
            uuid::Uuid::new_v4()
        ));
        let folder = root.join("Chungulus").join("Qwen4-MTP-GGUF");
        fs::create_dir_all(&folder).expect("create model folder");
        let model = folder.join("Qwen4-Target-Q4_K_M.gguf");
        fs::write(&model, b"GGUF").expect("write model file");
        crate::system::record_download(
            &root,
            crate::system::DownloadRecord {
                repo: "Chungulus/Qwen4-MTP-GGUF".into(),
                quant: "Q4_K_M".into(),
                files: vec!["Qwen4-Target-Q4_K_M.gguf".into()],
                saved_at: "0".into(),
                size_bytes: 4,
                checksums: Default::default(),
            },
        );

        assert_eq!(
            repo_for_path(&root, &model.to_string_lossy()),
            Some("Chungulus/Qwen4-MTP-GGUF".into())
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn pairs_a_detached_mtp_head_only_when_it_declares_nextn_layers() {
        let main = info(
            "/models/Qwen4-35B-A3B-Target-Q4_K_M.gguf",
            ModelRole::MainLlm,
            Some("qwen4"),
            Some(248_320),
            35_000_000_000,
            21_000_000_000,
            None,
        );
        let mut head = info(
            "/models/mtp-Qwen4-35B-A3B-Q8_0.gguf",
            ModelRole::MainLlm,
            Some("qwen4"),
            None,
            1_000_000,
            147_881_984,
            None,
        );
        head.nextn_layers = 1;
        let plain = info(
            "/models/mtp-Qwen4-plain.gguf",
            ModelRole::MainLlm,
            Some("qwen4"),
            None,
            1_000_000,
            10_000_000,
            None,
        );

        let pairing = pair_with_infos(
            &main,
            &[main.clone(), head.clone(), plain.clone()],
            "",
            "",
            "",
            &[],
            None,
            None,
        );
        assert_eq!(
            pairing
                .mtp
                .recommended
                .as_ref()
                .map(|candidate| candidate.path.as_str()),
            Some(head.path.as_str())
        );
        assert!(pairing.mtp.candidates.iter().any(|candidate| {
            candidate.path == plain.path && !candidate.compatible
        }));

        let bound = pair_with_infos(
            &main,
            &[main.clone(), head.clone()],
            "",
            "",
            &head.path,
            &[],
            None,
            None,
        );
        assert_eq!(bound.mtp.bound_path.as_deref(), Some(head.path.as_str()));
        assert!(bound.mtp.message.contains("MTP ready"));
    }

    #[test]
    fn selecting_a_model_without_a_bundle_drops_the_previous_companions() {
        let dir = std::env::temp_dir().join(format!(
            "janas-select-model-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&dir).expect("create test directory");
        let first = dir.join("first.gguf");
        let second = dir.join("second.gguf");
        fs::write(&first, b"GGUF-first").expect("write first model");
        fs::write(&second, b"GGUF-second").expect("write second model");

        let mut settings = AppSettings::default();
        settings.llama_mmproj_path = "/models/mmproj.gguf".into();
        settings.llama_draft_path = "/models/draft.gguf".into();
        settings.llama_mtp_path = "/models/head.gguf".into();
        settings.llama_mtp_mode = "mtp".into();
        settings.active_bundle_id = "old-bundle".into();
        select_llama_model(&mut settings, &first.to_string_lossy()).expect("select first");

        // A different model starts clean: nothing here belongs to it yet.
        assert_eq!(settings.llama_model_path, first.to_string_lossy());
        assert!(settings.llama_mmproj_path.is_empty());
        assert!(settings.llama_draft_path.is_empty());

        // Re-selecting the loaded model keeps what the user set for it by hand.
        settings.llama_mmproj_path = "/models/mmproj.gguf".into();
        select_llama_model(&mut settings, &first.to_string_lossy()).expect("reselect first");
        assert_eq!(settings.llama_mmproj_path, "/models/mmproj.gguf");

        settings.llama_draft_path = "/models/draft.gguf".into();
        settings.llama_mtp_path = "/models/head.gguf".into();
        settings.llama_mtp_mode = "mtp".into();
        settings.active_bundle_id = "old-bundle".into();
        select_llama_model(&mut settings, &second.to_string_lossy()).expect("select second");
        assert_eq!(settings.llama_model_path, second.to_string_lossy());
        assert!(settings.llama_mmproj_path.is_empty());
        assert!(settings.llama_draft_path.is_empty());
        assert!(settings.llama_mtp_path.is_empty());
        assert_eq!(settings.llama_mtp_mode, "auto");
        assert!(settings.active_bundle_id.is_empty());

        assert!(select_llama_model(&mut settings, "/nope/missing.gguf").is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_bundle_with_a_deleted_projector_still_loads_the_model_bare() {
        let dir = std::env::temp_dir().join(format!(
            "janas-select-broken-bundle-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&dir).expect("create test directory");
        let main = dir.join("main.gguf");
        let gone = dir.join("gone-mmproj.gguf");
        fs::write(&main, b"GGUF-main").expect("write main model");
        let main_text = main.to_string_lossy().to_string();

        let mut settings = AppSettings::default();
        settings.llama_model_path = main_text.clone();
        settings.llama_mmproj_path = gone.to_string_lossy().to_string();
        settings.active_bundle_id = "b1".into();
        settings.model_bundles.push(ModelBundle {
            id: "b1".into(),
            name: "test".into(),
            main_model_path: main_text.clone(),
            mmproj_path: gone.to_string_lossy().to_string(),
            ..ModelBundle::default()
        });

        // Re-selecting the model that is already loaded must still load it:
        // the bundle's projector is gone, so it is dropped instead of kept.
        select_llama_model(&mut settings, &main_text).expect("select");
        assert_eq!(settings.llama_model_path, main_text);
        assert!(settings.llama_mmproj_path.is_empty());
        assert!(settings.active_bundle_id.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    fn fake_info(path: &str, role: ModelRole) -> GgufCompanionInfo {
        GgufCompanionInfo {
            path: path.into(),
            file_name: Path::new(path)
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_default(),
            role,
            architecture: None,
            name: None,
            tokenizer_model: None,
            vocab_size: None,
            context_length: None,
            hidden_size: None,
            projection_dim: None,
            moe: false,
            expert_count: None,
            expert_used_count: None,
            parameter_estimate: None,
            byte_size: 0,
            quant: String::new(),
            tensor_count: 0,
            vision_tensor_count: 0,
            vision_markers: Vec::new(),
            vision_family: None,
            nextn_layers: 0,
            mtp_head: None,
            general_type: None,
            adapter_alpha: None,
        }
    }

    #[test]
    fn a_bound_projector_outside_the_scan_binds_once_it_is_inspected() {
        let mut main = fake_info(
            "/models/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
            ModelRole::VisionMain,
        );
        main.vision_family = Some("qwen2.5-vl".into());
        let projector_path = "/elsewhere/mmproj-model-f16.gguf";

        // The path is set but never inspected, so the pairing must say why it
        // is unusable instead of pretending the model has no projector.
        let pairing = pair_with_infos(&main, &[], projector_path, "", "", &[], None, None);
        assert!(pairing.vision.bound_path.is_none());
        assert!(pairing.vision.missing);
        assert!(
            pairing.vision.message.contains("could not be read"),
            "{}",
            pairing.vision.message
        );

        // Once the companion scan includes the configured file, the same
        // settings bind it.
        let projector = fake_info(projector_path, ModelRole::Mmproj);
        let pairing = pair_with_infos(&main, &[projector], projector_path, "", "", &[], None, None);
        assert_eq!(pairing.vision.bound_path.as_deref(), Some(projector_path));
        assert!(!pairing.vision.missing);
        assert!(pairing.vision.message.starts_with("Vision ready"));
    }

    #[test]
    fn a_projector_must_match_the_text_model_hidden_size() {
        let mut main = fake_info("/models/Qwen3.5-4B-Q4_K_M.gguf", ModelRole::VisionMain);
        main.hidden_size = Some(2_560);
        main.vision_family = Some("qwen3.5-vl".into());

        let mut matching = fake_info("/models/mmproj-F16.gguf", ModelRole::Mmproj);
        matching.projection_dim = Some(2_560);
        matching.vision_family = Some("qwen3.5-vl".into());
        assert!(projector_mismatch(&main, &matching).is_none());
        let (_, compatible, _) = score_mmproj(&main, &matching);
        assert!(compatible);

        // llama.cpp exits at load with "mismatch between text model
        // (n_embd = 2560) and mmproj (n_embd = 4096)". The family is the same,
        // so only the widths can catch it.
        let mut wrong = fake_info(
            "/models/Qwen3.5-9B/mmproj-Qwen3.5-9B-BF16.gguf",
            ModelRole::Mmproj,
        );
        wrong.projection_dim = Some(4_096);
        wrong.vision_family = Some("qwen3.5-vl".into());
        assert!(projector_mismatch(&main, &wrong).is_some());
        let (_, compatible, reasons) = score_mmproj(&main, &wrong);
        assert!(
            !compatible,
            "a same-family 9B projector must not pair with a 4B model"
        );
        assert!(reasons.iter().any(|reason| reason.contains("hidden size")));
    }

    #[test]
    fn reads_a_projectors_projection_width() {
        let mut bytes = header(0, 4);
        push_kv_string(&mut bytes, "general.architecture", "clip");
        push_kv_string(&mut bytes, "general.name", "Qwen3.5-4B");
        push_kv_u32(&mut bytes, "clip.vision.projection_dim", 2_560);
        push_kv_string(&mut bytes, "tokenizer.ggml.model", "gpt2");

        let parsed = parse(bytes);
        assert_eq!(parsed.projection_dim, Some(2_560));
        assert_eq!(parsed.hidden_size, None);
    }


    #[test]
    fn configured_companions_outside_the_models_folder_join_the_scan() {
        let root = std::env::temp_dir().join(format!(
            "janas-companion-scan-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).expect("create test directory");
        let projector = root.join("mmproj-model-f16.gguf");
        fs::write(&projector, b"GGUF-mmproj").expect("write projector");

        let mut settings = AppSettings::default();
        settings.llama_mmproj_path = projector.to_string_lossy().to_string();
        // A stale path that no longer exists is skipped instead of inspected.
        settings.llama_draft_path = "~/missing-draft-model.gguf".into();

        let mut paths = Vec::new();
        push_configured_companions(&mut paths, &settings);
        assert_eq!(paths, vec![projector.clone()]);

        // The same configured file must not be inspected twice.
        push_configured_companions(&mut paths, &settings);
        assert_eq!(paths.len(), 1);

        let _ = fs::remove_dir_all(&root);
    }

    fn header_version(version: u32, tensor_count: u64, metadata_count: u64) -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(version.to_le_bytes());
        bytes.extend(tensor_count.to_le_bytes());
        bytes.extend(metadata_count.to_le_bytes());
        bytes
    }

    fn push_kv_f32(bytes: &mut Vec<u8>, key: &str, value: f32) {
        push_key(bytes, key);
        bytes.extend(TYPE_FLOAT32.to_le_bytes());
        bytes.extend(value.to_bits().to_le_bytes());
    }

    /// A runnable base GGUF. The tensor dimensions push the parameter
    /// estimate above the draft limit, so the role is a main model.
    fn write_base_gguf(path: &Path, architecture: &str) {
        let mut bytes = header(1, 3);
        push_kv_string(&mut bytes, "general.type", "model");
        push_kv_string(&mut bytes, "general.architecture", architecture);
        push_tokens(&mut bytes, "tokenizer.ggml.tokens", &["a", "b"]);
        push_tensor(&mut bytes, "token_embd.weight", &[2_000_000_000, 2], 12);
        fs::write(path, bytes).expect("write base gguf");
    }

    fn write_lora_gguf(path: &Path, architecture: &str) {
        let mut bytes = header(0, 3);
        push_kv_string(&mut bytes, "general.type", "adapter");
        push_kv_string(&mut bytes, "adapter.type", "lora");
        push_kv_string(&mut bytes, "general.architecture", architecture);
        fs::write(path, bytes).expect("write lora gguf");
    }

    fn lora_info(path: &str, architecture: &str) -> GgufCompanionInfo {
        let mut info = fake_info(path, ModelRole::LoraAdapter);
        info.architecture = Some(architecture.into());
        info.general_type = Some("adapter".into());
        info.adapter_alpha = Some(16.0);
        info.parameter_estimate = Some(4_000_000);
        info.byte_size = 32 * 1024 * 1024;
        info
    }

    #[test]
    fn a_lora_adapter_header_is_a_lora_not_a_base_model_or_projector() {
        for version in [2u32, 3] {
            let mut bytes = header_version(version, 0, 5);
            push_kv_string(&mut bytes, "general.type", "adapter");
            push_kv_string(&mut bytes, "adapter.type", "lora");
            push_kv_string(&mut bytes, "general.architecture", "llama");
            push_kv_string(&mut bytes, "general.name", "my-style-lora");
            push_kv_f32(&mut bytes, "adapter.lora.alpha", 16.0);

            let parsed = parse(bytes);
            assert_eq!(parsed.general_type.as_deref(), Some("adapter"));
            assert_eq!(parsed.adapter_type.as_deref(), Some("lora"));
            assert_eq!(parsed.adapter_alpha, Some(16.0));
            assert_eq!(parsed.architecture.as_deref(), Some("llama"));

            let lora = is_lora_adapter_file(
                "my-style.lora.gguf",
                parsed.general_type.as_deref(),
                parsed.adapter_type.as_deref(),
                parsed.adapter_alpha,
                parsed.vocab_size,
                parsed.clip_architecture,
                parsed.vision_tensor_count,
            );
            assert!(lora, "version {version} must classify as a LoRA");
            let (role, _) = classify(
                lora,
                "my-style.lora.gguf",
                parsed.architecture.as_deref(),
                parsed.name.as_deref(),
                parsed.vocab_size,
                parsed.vision_tensor_count,
                &parsed.vision_markers,
                &parsed.modality_tags,
                parsed.clip_architecture,
                Some(4_000_000),
            );
            assert_eq!(role, ModelRole::LoraAdapter);
        }

        // A name or an alpha key alone is enough when `general.type` is absent.
        let mut bytes = header(0, 2);
        push_kv_string(&mut bytes, "general.architecture", "llama");
        push_kv_f32(&mut bytes, "adapter.lora.alpha", 32.0);
        let parsed = parse(bytes);
        assert!(is_lora_adapter_file(
            "style-weights.gguf",
            parsed.general_type.as_deref(),
            parsed.adapter_type.as_deref(),
            parsed.adapter_alpha,
            parsed.vocab_size,
            parsed.clip_architecture,
            parsed.vision_tensor_count,
        ));

        // A base model with a tokenizer stays a base model even when its name
        // mentions LoRA, and a projector never becomes an adapter.
        let mut base = header(1, 3);
        push_kv_string(&mut base, "general.type", "model");
        push_kv_string(&mut base, "general.architecture", "llama");
        push_tokens(&mut base, "tokenizer.ggml.tokens", &["a", "b"]);
        push_tensor(&mut base, "token_embd.weight", &[8, 2], 12);
        let parsed = parse(base);
        assert!(!is_lora_adapter_file(
            "llama-3-lora-merge-Q4_K_M.gguf",
            parsed.general_type.as_deref(),
            parsed.adapter_type.as_deref(),
            parsed.adapter_alpha,
            parsed.vocab_size,
            parsed.clip_architecture,
            parsed.vision_tensor_count,
        ));
        assert!(!is_lora_adapter_file(
            "mmproj-lora.gguf",
            None,
            Some("lora"),
            None,
            None,
            false,
            0,
        ));
    }

    #[test]
    fn a_lora_must_match_the_base_model_architecture() {
        let main = info(
            "/models/llama-3-8b-Q4_K_M.gguf",
            ModelRole::MainLlm,
            Some("llama"),
            Some(128_256),
            8_000_000_000,
            4_900_000_000,
            None,
        );
        let good = lora_info("/models/llama-3-style.lora.gguf", "llama");
        let bad = lora_info("/models/qwen2-style.lora.gguf", "qwen2");

        let reasons = lora_compatibility(&main, &good).expect("same architecture");
        assert!(reasons.iter().any(|reason| reason.contains("llama")), "{reasons:?}");
        let error = lora_compatibility(&main, &bad).unwrap_err();
        assert!(
            error.contains("Architecture mismatch: qwen2 vs llama"),
            "{error}"
        );

        // The pairing lists both, compatible first, and only the matching one
        // can be attached.
        let pairing = pair_with_infos(
            &main,
            &[main.clone(), good.clone(), bad.clone()],
            "",
            "",
            "",
            &[LoraAttachment {
                path: good.path.clone(),
                scale: 0.8,
            }],
            None,
            None,
        );
        assert_eq!(pairing.lora.bound.len(), 1);
        assert_eq!(pairing.lora.bound[0].scale, 0.8);
        assert!(pairing.lora.combined_bytes >= good.byte_size);
        assert!(pairing.lora.candidates[0].compatible);
        assert!(pairing
            .lora
            .candidates
            .iter()
            .any(|candidate| candidate.path == bad.path && !candidate.compatible));

        // The same rule holds at bundle-validation time, before a launch.
        let root = std::env::temp_dir().join(format!(
            "janas-lora-bundle-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).expect("create test root");
        let main_path = root.join("base.gguf");
        let good_path = root.join("base-style.lora.gguf");
        let bad_path = root.join("qwen-style.lora.gguf");

        let mut base = header(1, 3);
        push_kv_string(&mut base, "general.type", "model");
        push_kv_string(&mut base, "general.architecture", "llama");
        push_tokens(&mut base, "tokenizer.ggml.tokens", &["a", "b"]);
        push_tensor(&mut base, "token_embd.weight", &[8, 2], 12);
        fs::write(&main_path, base).expect("write base model");

        let mut good_lora = header(0, 3);
        push_kv_string(&mut good_lora, "general.type", "adapter");
        push_kv_string(&mut good_lora, "adapter.type", "lora");
        push_kv_string(&mut good_lora, "general.architecture", "llama");
        fs::write(&good_path, good_lora).expect("write llama lora");

        let mut bad_lora = header(0, 3);
        push_kv_string(&mut bad_lora, "general.type", "adapter");
        push_kv_string(&mut bad_lora, "adapter.type", "lora");
        push_kv_string(&mut bad_lora, "general.architecture", "qwen2");
        fs::write(&bad_path, bad_lora).expect("write qwen lora");

        let bundle = ModelBundle {
            main_model_path: main_path.to_string_lossy().to_string(),
            loras: vec![LoraAttachment {
                path: bad_path.to_string_lossy().to_string(),
                scale: 1.0,
            }],
            ..ModelBundle::default()
        };
        let check = validate_bundle(&bundle);
        assert!(!check.ok);
        assert!(
            check
                .errors
                .iter()
                .any(|error| error.contains("Architecture mismatch: qwen2 vs llama")),
            "{:?}",
            check.errors
        );

        let clean = ModelBundle {
            loras: vec![LoraAttachment {
                path: good_path.to_string_lossy().to_string(),
                scale: 0.5,
            }],
            ..bundle
        };
        let check = validate_bundle(&clean);
        assert!(check.ok, "{:?}", check.errors);
        assert_eq!(check.loras.len(), 1);
        assert!(check.combined_size_bytes > fs::metadata(&main_path).unwrap().len());

        // A base model that is itself a LoRA adapter cannot be launched.
        let lora_as_main = ModelBundle {
            main_model_path: good_path.to_string_lossy().to_string(),
            ..ModelBundle::default()
        };
        let check = validate_bundle(&lora_as_main);
        assert!(!check.ok);
        assert!(check
            .errors
            .iter()
            .any(|error| error.contains("is a LoRA adapter")));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn selecting_a_model_without_a_bundle_drops_the_previous_loras() {
        let dir = std::env::temp_dir().join(format!(
            "janas-select-lora-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&dir).expect("create test directory");
        let first = dir.join("first.gguf");
        let second = dir.join("second.gguf");
        fs::write(&first, b"GGUF-first").expect("write first model");
        fs::write(&second, b"GGUF-second").expect("write second model");

        let mut settings = AppSettings::default();
        settings.llama_loras = vec![LoraAttachment {
            path: "/models/old-style.lora.gguf".into(),
            scale: 0.9,
        }];
        select_llama_model(&mut settings, &first.to_string_lossy()).expect("select first");
        assert!(
            settings.llama_loras.is_empty(),
            "a model switch must drop the previous model's adapters"
        );

        // Re-selecting the loaded model keeps what the user attached to it.
        settings.llama_loras = vec![LoraAttachment {
            path: "/models/first-style.lora.gguf".into(),
            scale: 1.2,
        }];
        select_llama_model(&mut settings, &first.to_string_lossy()).expect("reselect first");
        assert_eq!(settings.llama_loras.len(), 1);

        select_llama_model(&mut settings, &second.to_string_lossy()).expect("select second");
        assert!(settings.llama_loras.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn finds_a_compatible_local_base_and_rejects_others() {
        let root = std::env::temp_dir().join(format!(
            "janas-lora-base-{}",
            uuid::Uuid::new_v4()
        ));
        let models = root.join("models");
        let adapters = root.join("adapters");
        fs::create_dir_all(&models).expect("create models directory");
        fs::create_dir_all(&adapters).expect("create adapter directory");

        let llama_base = models.join("Llama-3.1-8B-Instruct-Q4_K_M.gguf");
        let qwen_base = models.join("Qwen2.5-7B-Instruct-Q4_K_M.gguf");
        write_base_gguf(&llama_base, "llama");
        write_base_gguf(&qwen_base, "qwen2");

        let llama_lora = adapters.join("style.lora.gguf");
        write_lora_gguf(&llama_lora, "llama");
        assert_eq!(
            find_compatible_local_base(
                &llama_lora.to_string_lossy(),
                &models.to_string_lossy(),
            )
            .as_deref(),
            Some(llama_base.to_string_lossy().as_ref())
        );

        // Two runnable bases in one folder: the name picks the matching one.
        let qwen_lora = adapters.join("Qwen2.5-7B-Instruct-style.lora.gguf");
        write_lora_gguf(&qwen_lora, "qwen2");
        assert_eq!(
            find_compatible_local_base(
                &qwen_lora.to_string_lossy(),
                &models.to_string_lossy(),
            )
            .as_deref(),
            Some(qwen_base.to_string_lossy().as_ref())
        );
        // Same name tokens and size, different architecture: no match.
        let qwen2_only = root.join("qwen2-only");
        fs::create_dir_all(&qwen2_only).expect("create second models directory");
        write_base_gguf(&qwen2_only.join("Qwen2.5-7B-Instruct-Q4_K_M.gguf"), "qwen2");
        let mismatch = root.join("Qwen2.5-7B-Instruct-chat.lora.gguf");
        write_lora_gguf(&mismatch, "llama");
        assert!(find_compatible_local_base(
            &mismatch.to_string_lossy(),
            &qwen2_only.to_string_lossy()
        )
        .is_none());

        // A models folder that does not exist yields no match instead of an
        // error or a panic.
        let missing = root.join("missing-models-folder");
        assert!(find_compatible_local_base(
            &llama_lora.to_string_lossy(),
            &missing.to_string_lossy()
        )
        .is_none());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn live_scale_persistence_updates_settings_and_only_the_matching_bundle() {
        let root = std::env::temp_dir().join(format!(
            "janas-live-lora-persist-{}",
            uuid::Uuid::new_v4()
        ));
        let config = root.join("config");
        let models = root.join("models");
        fs::create_dir_all(&models).expect("create models directory");
        fs::create_dir_all(root.join("data")).expect("create data directory");
        let active_model = models.join("Llama-3.1-8B-Instruct-Q4_K_M.gguf");
        let other_model = models.join("Qwen2.5-7B-Instruct-Q4_K_M.gguf");
        fs::write(&active_model, b"base").expect("write active model placeholder");
        fs::write(&other_model, b"other").expect("write other model placeholder");

        let store = SettingsStore::load(config.clone(), root.join("data"), None)
            .expect("load settings");
        let seeded = LoraAttachment {
            path: "/models/style.gguf".into(),
            scale: 1.0,
        };
        let mut seed = AppSettings::default();
        seed.models_dir = models.to_string_lossy().to_string();
        seed.llama_loras = vec![seeded.clone()];
        let bundle = |id: &str, main: &Path| ModelBundle {
            id: id.into(),
            name: id.into(),
            main_model_path: main.to_string_lossy().to_string(),
            loras: vec![seeded.clone()],
            updated_at_ms: 1,
            ..ModelBundle::default()
        };
        seed.model_bundles = vec![
            bundle("active", &active_model),
            bundle("other", &other_model),
        ];
        store.save(seed).expect("save seed settings");

        let tuned = vec![
            LoraAttachment {
                path: "/models/style.gguf".into(),
                scale: 0.75,
            },
            LoraAttachment {
                path: "/models/voice.gguf".into(),
                scale: 0.0,
            },
        ];
        persist_live_lora_scales(
            &store,
            &active_model.to_string_lossy(),
            &tuned,
        )
        .expect("persist live scales");

        let saved = store.get();
        assert_eq!(saved.llama_loras, tuned);
        let active = saved
            .model_bundles
            .iter()
            .find(|entry| entry.id == "active")
            .expect("active bundle");
        assert_eq!(active.loras, tuned);
        assert!(
            active.updated_at_ms > 1,
            "the matching bundle should carry a new timestamp"
        );
        let other = saved
            .model_bundles
            .iter()
            .find(|entry| entry.id == "other")
            .expect("other bundle");
        assert_eq!(other.loras, vec![seeded]);
        assert_eq!(other.updated_at_ms, 1);

        // A second load proves the tuned scales reached settings.json and did
        // not live only in the in-memory copy.
        let reloaded = SettingsStore::load(config, root.join("data"), None)
            .expect("reload settings");
        let disk = reloaded.get();
        assert_eq!(disk.llama_loras, tuned);
        let disk_active = disk
            .model_bundles
            .iter()
            .find(|entry| entry.id == "active")
            .expect("active bundle on disk");
        assert_eq!(disk_active.loras, tuned);

        let _ = fs::remove_dir_all(&root);
    }
}
