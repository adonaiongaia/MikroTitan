//! Small, read-only GGUF metadata reader.
//!
//! The UI needs the model's real transformer block count so GPU offload can be
//! capped at the number of layers the file actually contains. GGUF stores that
//! in metadata (`<architecture>.block_count`), before the tensor data, so this
//! reader never loads model weights.

use std::{
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    path::PathBuf,
};

use serde::Serialize;

use crate::{
    error::{AppError, AppResult},
    settings::expand_home,
};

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
const MAX_TENSOR_INFOS: u64 = 1_000_000;
const MAX_TENSOR_DIMS: u32 = 8;
const MAX_KEY_BYTES: u64 = 16 * 1024;
const MAX_ARCHITECTURE_BYTES: u64 = 16 * 1024;
const MAX_NAME_BYTES: u64 = 16 * 1024;
const MAX_CHAT_TEMPLATE_BYTES: u64 = 4 * 1024 * 1024;
const MAX_STRING_BYTES: u64 = 64 * 1024 * 1024;
const MAX_ARRAY_ENTRIES: u64 = 16_000_000;
const MAX_ARRAY_DEPTH: u8 = 8;

/// Metadata the offload control needs from one GGUF file.
#[derive(Debug, Clone, Serialize)]
pub struct GgufModelInfo {
    pub path: String,
    pub architecture: Option<String>,
    /// The transformer block count (`block_count`) declared by the model.
    pub layer_count: Option<u32>,
    /// The model declares a sliding-window attention size, which is how some
    /// hybrid architectures describe their local-attention layers.
    pub sliding_window: bool,
    /// The model mixes recurrent and full-attention layers (for example
    /// Qwen3.8), so its KV cache must stay on the host for the Vulkan build.
    pub hybrid_attention: bool,
    /// `<architecture>.expert_count`: the number of routed experts.
    pub expert_count: Option<u32>,
    /// `<architecture>.expert_used_count`: the experts chosen per token.
    pub expert_used_count: Option<u32>,
    /// True when the header declares experts or the tensor table carries
    /// expert weights, so the file is a Mixture-of-Experts model.
    pub moe: bool,
}

#[derive(Debug, Clone, Default)]
pub struct GgufFeatures {
    pub name: Option<String>,
    pub chat_template: Option<String>,
    /// `<architecture>.block_count`, carried along so the fit estimator does
    /// not have to open the file again.
    pub layer_count: Option<u32>,
    /// Header-declared experts and expert weights: the MoE badge source.
    pub moe: bool,
    pub expert_count: Option<u32>,
    pub expert_used_count: Option<u32>,
}

#[derive(Debug, Default)]
struct Metadata {
    architecture: Option<String>,
    layer_count: Option<u32>,
    name: Option<String>,
    chat_template: Option<String>,
    nextn_predict_layers: Option<u32>,
    block_indices: Vec<u32>,
    nextn_tensors: bool,
    quant_types: Vec<String>,
    lora: bool,
    sliding_window: bool,
    hybrid_attention: bool,
    short_conv: bool,
    expert_count: Option<u32>,
    expert_used_count: Option<u32>,
    moe_tensors: bool,
}

impl Metadata {
    /// A model is MoE when it declares at least two routed experts or its
    /// tensor table carries expert weights. Some converters omit the expert
    /// count, so the tensor markers are the fallback proof.
    fn is_moe(&self) -> bool {
        self.expert_count.map(|count| count >= 2).unwrap_or(false) || self.moe_tensors
    }
}

/// Read only the metadata header of a GGUF model.
pub fn inspect(path: &str) -> AppResult<GgufModelInfo> {
    let (expanded, metadata) = inspect_metadata(path)?;
    let moe = metadata.is_moe();
    Ok(GgufModelInfo {
        path: expanded.to_string_lossy().to_string(),
        architecture: metadata.architecture,
        layer_count: metadata.layer_count,
        sliding_window: metadata.sliding_window,
        hybrid_attention: metadata.hybrid_attention,
        expert_count: metadata.expert_count,
        expert_used_count: metadata.expert_used_count,
        moe,
    })
}

/// Open the file and decode its metadata header. The launch guard needs the
/// short-convolution flag, which is not part of the public model info.
fn inspect_metadata(path: &str) -> AppResult<(PathBuf, Metadata)> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Err(AppError::message(
            "Choose a .gguf model before reading its layer count.",
        ));
    }

    let expanded = expand_home(trimmed);
    if !expanded.is_file() {
        return Err(AppError::message(format!(
            "Could not read GGUF metadata because {} does not exist.",
            expanded.display()
        )));
    }

    let file = File::open(&expanded).map_err(|err| {
        AppError::message(format!(
            "Could not open {} to read its layer count: {err}",
            expanded.display()
        ))
    })?;
    let metadata = read_metadata(&mut BufReader::new(file)).map_err(|err| {
        AppError::message(format!(
            "Could not read GGUF metadata from {}: {err}",
            expanded.display()
        ))
    })?;
    Ok((expanded, metadata))
}

/// Best-effort helper used when settings are loaded or saved. A malformed or
/// missing model must not stop the rest of the settings from being persisted.
pub fn layer_count(path: &str) -> Option<u32> {
    inspect(path).ok().and_then(|info| info.layer_count)
}

/// Why a model's KV cache cannot be scheduled in a Vulkan buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VulkanKvRisk {
    /// Every attention layer has a plain, uniform KV cache.
    None,
    /// `<architecture>.attention.sliding_window` bounds the cache.
    SlidingWindow,
    /// Recurrent blocks or a full-attention interval sit between the attention
    /// layers (Qwen3.8). A host KV cache can still be worth trying.
    Hybrid,
    /// Short convolutions sit between the attention layers (LFM2). A host KV
    /// cache does not help: `-nkvo` and partial offload stop the same way.
    ConvHybrid,
}

/// Classify the model's KV cache for the Vulkan launch guard.
pub fn vulkan_kv_cache_risk(path: &str) -> VulkanKvRisk {
    match inspect_metadata(path) {
        Ok((_, metadata)) if metadata.short_conv => VulkanKvRisk::ConvHybrid,
        Ok((_, metadata)) if metadata.sliding_window => VulkanKvRisk::SlidingWindow,
        Ok((_, metadata)) if metadata.hybrid_attention => VulkanKvRisk::Hybrid,
        _ => VulkanKvRisk::None,
    }
}

/// Read the small pieces of GGUF metadata the model-library badges need. A
/// malformed file must not prevent the rest of the library from loading.
pub fn features(path: &str) -> Option<GgufFeatures> {
    let expanded = expand_home(path.trim());
    let file = File::open(expanded).ok()?;
    let metadata = read_metadata(&mut BufReader::new(file)).ok()?;
    let moe = metadata.is_moe();
    Some(GgufFeatures {
        name: metadata.name,
        chat_template: metadata.chat_template,
        layer_count: metadata.layer_count,
        moe,
        expert_count: metadata.expert_count,
        expert_used_count: metadata.expert_used_count,
    })
}

/// The conversion pre-flight facts: architecture, MTP block, weight types and
/// whether the file is an adapter. Unlike [`features`], a malformed file is an
/// error, because the converter must not start on a guess.
pub fn facts(path: &str) -> AppResult<crate::conversion_plan::GgufFacts> {
    let (_, metadata) = inspect_metadata(path)?;
    Ok(crate::conversion_plan::GgufFacts {
        architecture: metadata.architecture,
        nextn_predict_layers: metadata.nextn_predict_layers,
        block_count: metadata.layer_count,
        block_indices: metadata.block_indices,
        nextn_tensors: metadata.nextn_tensors,
        quant_types: metadata.quant_types,
        lora: metadata.lora,
    })
}

/// GGML tensor type ids. Unknown ids keep their number instead of a wrong
/// label, so a new format shows up as `TYPE(40)` rather than as a lie.
fn tensor_type_name(value: u32) -> String {
    let name = match value {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        29 => "IQ1_M",
        30 => "BF16",
        34 => "TQ1_0",
        35 => "TQ2_0",
        39 => "MXFP4",
        other => return format!("TYPE({other})"),
    };
    name.to_string()
}

/// Read the tensor table that follows the metadata. It is the only place the
/// weight types and the adapter role are visible. A file whose tensor table
/// cannot be read keeps its metadata instead of failing whole.
fn read_tensor_infos<R: Read + Seek>(
    reader: &mut R,
    count: u64,
    metadata: &mut Metadata,
) -> Result<(), String> {
    if count > MAX_TENSOR_INFOS {
        return Err(format!(
            "the tensor table declares an unreasonable {count} entries"
        ));
    }
    for _ in 0..count {
        let name = read_sized(reader, MAX_KEY_BYTES, "tensor name")?;
        let name = String::from_utf8_lossy(&name).to_ascii_lowercase();
        if name.contains(".nextn.") {
            metadata.nextn_tensors = true;
        }
        if let Some(index) = tensor_block_index(&name) {
            if !metadata.block_indices.contains(&index) {
                metadata.block_indices.push(index);
            }
        }
        if name.contains("lora_a")
            || name.contains("lora_b")
            || name.contains("lora.")
            || name.contains(".lora")
        {
            metadata.lora = true;
        }
        // Routed expert tensors (`ffn_gate_exps`, `ffn_down_exps`) and the
        // router gate (`ffn_gate_inp`) exist only in MoE graphs.
        if name.contains("_exps")
            || name.contains(".exps.")
            || name.contains("ffn_gate_inp")
        {
            metadata.moe_tensors = true;
        }
        let dims = read_u32(reader)?;
        if dims > MAX_TENSOR_DIMS {
            return Err(format!("a tensor declares {dims} dimensions"));
        }
        for _ in 0..dims {
            let _ = read_u64(reader)?;
        }
        let kind = read_u32(reader)?;
        // Each tensor entry ends with its byte offset into the data section.
        // Skip it, or the next tensor name starts at the wrong byte.
        let _ = read_u64(reader)?;
        if kind != 0 {
            let label = tensor_type_name(kind);
            if !metadata.quant_types.iter().any(|known| known == &label) {
                metadata.quant_types.push(label);
            }
        }
    }
    Ok(())
}

/// `blk.47.nextn.eh_proj.weight` gives `47`.
fn tensor_block_index(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("blk.")?;
    let (index, _) = rest.split_once('.')?;
    index.parse().ok()
}

fn read_metadata<R: Read + Seek>(reader: &mut R) -> Result<Metadata, String> {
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
    if metadata_count > MAX_METADATA_ENTRIES {
        return Err(format!(
            "metadata declares an unreasonable {metadata_count} entries"
        ));
    }

    let mut metadata = Metadata::default();
    for _ in 0..metadata_count {
        let key_bytes = read_sized(reader, MAX_KEY_BYTES, "metadata key")?;
        let key = String::from_utf8_lossy(&key_bytes);
        let value_type = read_u32(reader)?;

        if key == "general.architecture" {
            if value_type == TYPE_STRING {
                let raw = read_sized(reader, MAX_ARCHITECTURE_BYTES, "general.architecture value")?;
                let architecture = String::from_utf8_lossy(&raw).trim().to_string();
                if !architecture.is_empty() {
                    metadata.architecture = Some(architecture);
                }
            } else {
                skip_value(reader, value_type, 0)?;
            }
            continue;
        }

        if key == "general.name" {
            if value_type == TYPE_STRING {
                metadata.name = read_metadata_string(reader, MAX_NAME_BYTES)?;
            } else {
                skip_value(reader, value_type, 0)?;
            }
            continue;
        }

        if key == "tokenizer.chat_template" {
            if value_type == TYPE_STRING {
                metadata.chat_template = read_metadata_string(reader, MAX_CHAT_TEMPLATE_BYTES)?;
            } else {
                skip_value(reader, value_type, 0)?;
            }
            continue;
        }

        if key == "sliding_window" || key.ends_with(".attention.sliding_window") {
            match value_type {
                TYPE_BOOL => {
                    if read_u8(reader)? != 0 {
                        metadata.sliding_window = true;
                    }
                }
                other => {
                    if read_unsigned_value(reader, other)?.unwrap_or(0) > 0 {
                        metadata.sliding_window = true;
                    }
                }
            }
            continue;
        }

        // LFM2 and its MoE variant keep a KV cache only for their attention
        // blocks and turn the other blocks into short convolutions. The
        // Vulkan scheduler refuses that mixed layout the same way it refuses
        // a sliding window.
        if key.contains("shortconv.") {
            if read_unsigned_value(reader, value_type)?.unwrap_or(0) > 0 {
                metadata.short_conv = true;
            }
            continue;
        }

        if key == "full_attention_interval" || key.ends_with(".full_attention_interval") {
            if read_unsigned_value(reader, value_type)?.unwrap_or(0) > 0 {
                metadata.hybrid_attention = true;
            }
            continue;
        }

        if key == "attention.recurrent_layers" || key.ends_with(".attention.recurrent_layers") {
            metadata.hybrid_attention |= read_recurrent_layers(reader, value_type)?;
            continue;
        }

        if key == "nextn_predict_layers" || key.ends_with(".nextn_predict_layers") {
            if let Some(value) = read_unsigned_value(reader, value_type)? {
                if value > 0 && value <= u32::MAX as u64 {
                    metadata.nextn_predict_layers = Some(value as u32);
                }
            }
            continue;
        }

        if key == "block_count" || key.ends_with(".block_count") {
            if let Some(value) = read_unsigned_value(reader, value_type)? {
                if value > 0 && value <= u32::MAX as u64 {
                    metadata.layer_count = Some(value as u32);
                }
            }
            continue;
        }

        // MoE metadata: llama.cpp reads `<architecture>.expert_count` and
        // `<architecture>.expert_used_count`. A few older converters wrote
        // `n_expert` / `num_experts` spellings, so accept those too.
        if key == "expert_count"
            || key.ends_with(".expert_count")
            || key.ends_with(".n_expert")
            || key.ends_with(".num_experts")
        {
            if let Some(value) = read_unsigned_value(reader, value_type)? {
                if value > 0 && value <= u32::MAX as u64 {
                    metadata.expert_count = Some(value as u32);
                }
            }
            continue;
        }

        if key == "expert_used_count"
            || key.ends_with(".expert_used_count")
            || key.ends_with(".n_expert_used")
            || key.ends_with(".num_experts_per_tok")
        {
            if let Some(value) = read_unsigned_value(reader, value_type)? {
                if value > 0 && value <= u32::MAX as u64 {
                    metadata.expert_used_count = Some(value as u32);
                }
            }
            continue;
        }

        skip_value(reader, value_type, 0)?;
    }

    // The tensor table follows the metadata. Reading it is best effort: a
    // truncated or unusual table must not hide the layer count.
    let _ = read_tensor_infos(reader, tensor_count, &mut metadata);

    Ok(metadata)
}

fn read_metadata_string<R: Read + Seek>(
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
    Ok(Some(String::from_utf8_lossy(&bytes).to_string()))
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
            if let Some(size) = fixed_value_size(inner_type) {
                let bytes = size
                    .checked_mul(count)
                    .ok_or_else(|| "metadata array size overflowed".to_string())?;
                return skip_bytes(reader, bytes);
            }
            for _ in 0..count {
                skip_value(reader, inner_type, depth + 1)?;
            }
            Ok(())
        }
        other => Err(format!("unsupported GGUF metadata type {other}")),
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

/// Read a `recurrent_layers` array. A non-empty bool array with at least one
/// true entry marks the model as hybrid; index arrays are treated the same way
/// because their presence means some layers use recurrent attention.
fn read_recurrent_layers<R: Read + Seek>(reader: &mut R, value_type: u32) -> Result<bool, String> {
    if value_type != TYPE_ARRAY {
        skip_value(reader, value_type, 0)?;
        return Ok(false);
    }

    let inner_type = read_u32(reader)?;
    let count = read_u64(reader)?;
    if count > MAX_ARRAY_ENTRIES {
        return Err(format!(
            "recurrent layer array declares an unreasonable {count} entries"
        ));
    }

    if inner_type == TYPE_BOOL || inner_type == TYPE_UINT8 {
        let mut any = false;
        for _ in 0..count {
            if read_u8(reader)? != 0 {
                any = true;
            }
        }
        return Ok(any);
    }

    for _ in 0..count {
        skip_value(reader, inner_type, 1)?;
    }
    Ok(count > 0)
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

fn skip_bytes<R: Seek>(reader: &mut R, length: u64) -> Result<(), String> {
    if length == 0 {
        return Ok(());
    }
    let offset = i64::try_from(length).map_err(|_| "metadata offset is too large".to_string())?;
    reader
        .seek(SeekFrom::Current(offset))
        .map_err(|err| format!("could not skip GGUF metadata: {err}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn header(metadata_count: u64) -> Vec<u8> {
        header_with_tensors(metadata_count, 0)
    }

    fn header_with_tensors(metadata_count: u64, tensor_count: u64) -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(tensor_count.to_le_bytes());
        bytes.extend(metadata_count.to_le_bytes());
        bytes
    }

    fn push_tensor(bytes: &mut Vec<u8>, name: &str, dims: &[u64], kind: u32) {
        push_key(bytes, name);
        bytes.extend((dims.len() as u32).to_le_bytes());
        for dim in dims {
            bytes.extend(dim.to_le_bytes());
        }
        bytes.extend(kind.to_le_bytes());
        // The data offset that follows every tensor entry.
        bytes.extend(0u64.to_le_bytes());
    }

    fn push_key(bytes: &mut Vec<u8>, key: &str) {
        bytes.extend((key.len() as u64).to_le_bytes());
        bytes.extend(key.as_bytes());
    }

    fn push_string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend((value.len() as u64).to_le_bytes());
        bytes.extend(value.as_bytes());
    }

    #[test]
    fn reads_block_count_and_architecture() {
        let mut bytes = header(2);
        push_key(&mut bytes, "general.architecture");
        bytes.extend(TYPE_STRING.to_le_bytes());
        push_string(&mut bytes, "qwen2");
        push_key(&mut bytes, "qwen2.block_count");
        bytes.extend(TYPE_UINT32.to_le_bytes());
        bytes.extend(28u32.to_le_bytes());

        let metadata = read_metadata(&mut Cursor::new(bytes)).unwrap();
        assert_eq!(metadata.architecture.as_deref(), Some("qwen2"));
        assert_eq!(metadata.layer_count, Some(28));
    }

    #[test]
    fn skips_arrays_before_block_count() {
        let mut bytes = header(2);
        push_key(&mut bytes, "tokenizer.ggml.tokens");
        bytes.extend(TYPE_ARRAY.to_le_bytes());
        bytes.extend(TYPE_STRING.to_le_bytes());
        bytes.extend(2u64.to_le_bytes());
        push_string(&mut bytes, "hello");
        push_string(&mut bytes, "world");
        push_key(&mut bytes, "llama.block_count");
        bytes.extend(TYPE_UINT64.to_le_bytes());
        bytes.extend(80u64.to_le_bytes());

        let metadata = read_metadata(&mut Cursor::new(bytes)).unwrap();
        assert_eq!(metadata.layer_count, Some(80));
    }

    #[test]
    fn keeps_reading_after_block_count_for_chat_template() {
        let mut bytes = header(3);
        push_key(&mut bytes, "general.architecture");
        bytes.extend(TYPE_STRING.to_le_bytes());
        push_string(&mut bytes, "qwen3");
        push_key(&mut bytes, "qwen3.block_count");
        bytes.extend(TYPE_UINT32.to_le_bytes());
        bytes.extend(28u32.to_le_bytes());
        push_key(&mut bytes, "tokenizer.chat_template");
        bytes.extend(TYPE_STRING.to_le_bytes());
        push_string(
            &mut bytes,
            "{%- if tools %}<tool_call>{% endif %}{%- if enable_thinking %}think{% endif %}",
        );

        let metadata = read_metadata(&mut Cursor::new(bytes)).unwrap();
        assert_eq!(metadata.layer_count, Some(28));
        let template = metadata.chat_template.expect("chat template");
        assert!(template.contains("enable_thinking"));
    }

    #[test]
    fn detects_sliding_window_attention() {
        let mut bytes = header(2);
        push_key(&mut bytes, "qwen3.block_count");
        bytes.extend(TYPE_UINT32.to_le_bytes());
        bytes.extend(28u32.to_le_bytes());
        push_key(&mut bytes, "qwen3.attention.sliding_window");
        bytes.extend(TYPE_UINT32.to_le_bytes());
        bytes.extend(512u32.to_le_bytes());

        let metadata = read_metadata(&mut Cursor::new(bytes)).unwrap();
        assert!(metadata.sliding_window);
    }

    #[test]
    fn full_attention_models_do_not_declare_sliding_window() {
        let mut bytes = header(1);
        push_key(&mut bytes, "llama.block_count");
        bytes.extend(TYPE_UINT32.to_le_bytes());
        bytes.extend(32u32.to_le_bytes());

        let metadata = read_metadata(&mut Cursor::new(bytes)).unwrap();
        assert!(!metadata.sliding_window);
        assert!(!metadata.hybrid_attention);
        assert!(!metadata.short_conv);
    }

    #[test]
    fn detects_hybrid_attention_from_recurrent_layers() {
        let mut bytes = header(2);
        push_key(&mut bytes, "qwen35.block_count");
        bytes.extend(TYPE_UINT32.to_le_bytes());
        bytes.extend(32u32.to_le_bytes());
        push_key(&mut bytes, "qwen35.attention.recurrent_layers");
        bytes.extend(TYPE_ARRAY.to_le_bytes());
        bytes.extend(TYPE_BOOL.to_le_bytes());
        bytes.extend(4u64.to_le_bytes());
        bytes.extend([1u8, 1, 1, 0]);

        let metadata = read_metadata(&mut Cursor::new(bytes)).unwrap();
        assert!(metadata.hybrid_attention);
        assert!(!metadata.sliding_window);
    }

    #[test]
    fn detects_hybrid_attention_from_short_convolution_layers() {
        let mut bytes = header(2);
        push_key(&mut bytes, "lfm2moe.block_count");
        bytes.extend(TYPE_UINT32.to_le_bytes());
        bytes.extend(40u32.to_le_bytes());
        push_key(&mut bytes, "lfm2moe.shortconv.l_cache");
        bytes.extend(TYPE_UINT32.to_le_bytes());
        bytes.extend(3u32.to_le_bytes());

        let metadata = read_metadata(&mut Cursor::new(bytes)).unwrap();
        assert!(metadata.short_conv);
        assert!(!metadata.hybrid_attention);
        assert!(!metadata.sliding_window);
    }

    #[test]
    fn detects_hybrid_attention_from_full_attention_interval() {
        let mut bytes = header(2);
        push_key(&mut bytes, "qwen35.block_count");
        bytes.extend(TYPE_UINT32.to_le_bytes());
        bytes.extend(32u32.to_le_bytes());
        push_key(&mut bytes, "qwen35.full_attention_interval");
        bytes.extend(TYPE_UINT32.to_le_bytes());
        bytes.extend(4u32.to_le_bytes());

        let metadata = read_metadata(&mut Cursor::new(bytes)).unwrap();
        assert!(metadata.hybrid_attention);
    }

    #[test]
    fn reads_moe_expert_counts() {
        let mut bytes = header(3);
        push_key(&mut bytes, "general.architecture");
        bytes.extend(TYPE_STRING.to_le_bytes());
        push_string(&mut bytes, "qwen3moe");
        push_key(&mut bytes, "qwen3moe.expert_count");
        bytes.extend(TYPE_UINT32.to_le_bytes());
        bytes.extend(128u32.to_le_bytes());
        push_key(&mut bytes, "qwen3moe.expert_used_count");
        bytes.extend(TYPE_UINT32.to_le_bytes());
        bytes.extend(8u32.to_le_bytes());

        let metadata = read_metadata(&mut Cursor::new(bytes)).unwrap();
        assert_eq!(metadata.architecture.as_deref(), Some("qwen3moe"));
        assert_eq!(metadata.expert_count, Some(128));
        assert_eq!(metadata.expert_used_count, Some(8));
        assert!(metadata.is_moe());
    }

    #[test]
    fn accepts_alternate_moe_count_spellings() {
        let mut bytes = header(2);
        push_key(&mut bytes, "deepseek2.n_expert");
        bytes.extend(TYPE_UINT32.to_le_bytes());
        bytes.extend(64u32.to_le_bytes());
        push_key(&mut bytes, "deepseek2.n_expert_used");
        bytes.extend(TYPE_UINT32.to_le_bytes());
        bytes.extend(6u32.to_le_bytes());

        let metadata = read_metadata(&mut Cursor::new(bytes)).unwrap();
        assert_eq!(metadata.expert_count, Some(64));
        assert_eq!(metadata.expert_used_count, Some(6));
        assert!(metadata.is_moe());
    }

    #[test]
    fn detects_moe_from_expert_tensors_without_counts() {
        let mut bytes = header_with_tensors(1, 3);
        push_key(&mut bytes, "qwen3moe.block_count");
        bytes.extend(TYPE_UINT32.to_le_bytes());
        bytes.extend(48u32.to_le_bytes());
        push_tensor(&mut bytes, "blk.0.ffn_gate_exps.weight", &[8, 8], 12);
        push_tensor(&mut bytes, "blk.0.ffn_down_exps.weight", &[8, 8], 12);
        push_tensor(&mut bytes, "blk.0.ffn_gate_inp.weight", &[8, 8], 12);

        let metadata = read_metadata(&mut Cursor::new(bytes)).unwrap();
        assert_eq!(metadata.expert_count, None);
        assert_eq!(metadata.layer_count, Some(48));
        assert!(metadata.is_moe());
    }

    #[test]
    fn dense_models_are_not_moe() {
        let mut bytes = header_with_tensors(2, 2);
        push_key(&mut bytes, "llama.block_count");
        bytes.extend(TYPE_UINT32.to_le_bytes());
        bytes.extend(32u32.to_le_bytes());
        push_key(&mut bytes, "llama.expert_count");
        bytes.extend(TYPE_UINT32.to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        push_tensor(&mut bytes, "blk.0.ffn_gate.weight", &[8, 8], 12);
        push_tensor(&mut bytes, "blk.0.ffn_down.weight", &[8, 8], 12);

        let metadata = read_metadata(&mut Cursor::new(bytes)).unwrap();
        assert_eq!(metadata.expert_count, None);
        assert!(!metadata.is_moe());
    }

    #[test]
    fn rejects_non_gguf_files() {
        let error = read_metadata(&mut Cursor::new(b"not a gguf file".to_vec())).unwrap_err();
        assert!(error.contains("not a GGUF"));
    }

    #[test]
    fn reads_nextn_predict_layers_and_tensor_types() {
        let mut bytes = header_with_tensors(2, 3);
        push_key(&mut bytes, "general.architecture");
        bytes.extend(TYPE_STRING.to_le_bytes());
        push_string(&mut bytes, "qwen4exp");
        push_key(&mut bytes, "qwen4exp.nextn_predict_layers");
        bytes.extend(TYPE_UINT32.to_le_bytes());
        bytes.extend(1u32.to_le_bytes());
        push_tensor(&mut bytes, "blk.0.attn_q.weight", &[512, 512], 12);
        push_tensor(&mut bytes, "blk.0.ffn_down.weight", &[512, 512], 14);
        push_tensor(&mut bytes, "blk.1.attn_q.weight", &[512, 512], 12);

        let metadata = read_metadata(&mut Cursor::new(bytes)).unwrap();
        assert_eq!(metadata.architecture.as_deref(), Some("qwen4exp"));
        assert_eq!(metadata.nextn_predict_layers, Some(1));
        assert_eq!(metadata.quant_types, vec!["Q4_K", "Q6_K"]);
        assert!(!metadata.lora);
    }

    #[test]
    fn records_tensor_block_indices_and_nextn_tensors() {
        let mut bytes = header_with_tensors(1, 3);
        push_key(&mut bytes, "qwen4exp.block_count");
        bytes.extend(TYPE_UINT32.to_le_bytes());
        bytes.extend(48u32.to_le_bytes());
        push_tensor(&mut bytes, "blk.0.attn_q.weight", &[8, 8], 12);
        push_tensor(&mut bytes, "blk.47.attn_q.weight", &[8, 8], 12);
        push_tensor(&mut bytes, "blk.47.nextn.eh_proj.weight", &[8, 16], 12);

        let metadata = read_metadata(&mut Cursor::new(bytes)).unwrap();
        assert_eq!(metadata.layer_count, Some(48));
        assert_eq!(metadata.block_indices, vec![0, 47]);
        assert!(metadata.nextn_tensors);
    }

    #[test]
    fn names_unknown_tensor_types_instead_of_guessing() {
        let mut bytes = header_with_tensors(0, 1);
        push_tensor(&mut bytes, "blk.0.attn_q.weight", &[8, 8], 250);

        let metadata = read_metadata(&mut Cursor::new(bytes)).unwrap();
        assert_eq!(metadata.quant_types, vec!["TYPE(250)"]);
    }

    #[test]
    fn detects_lora_adapters_from_tensor_names() {
        let mut bytes = header_with_tensors(0, 2);
        push_tensor(&mut bytes, "blk.0.attn_q.lora_a.weight", &[8, 8], 8);
        push_tensor(&mut bytes, "blk.0.attn_q.lora_b.weight", &[8, 8], 8);

        let metadata = read_metadata(&mut Cursor::new(bytes)).unwrap();
        assert!(metadata.lora);
        assert_eq!(metadata.quant_types, vec!["Q8_0"]);
    }

    #[test]
    fn a_broken_tensor_table_keeps_the_metadata() {
        let mut bytes = header_with_tensors(1, 4);
        push_key(&mut bytes, "llama.block_count");
        bytes.extend(TYPE_UINT32.to_le_bytes());
        bytes.extend(32u32.to_le_bytes());
        // No tensor entries follow, although the header announces four.

        let metadata = read_metadata(&mut Cursor::new(bytes)).unwrap();
        assert_eq!(metadata.layer_count, Some(32));
        assert!(metadata.quant_types.is_empty());
    }
}
