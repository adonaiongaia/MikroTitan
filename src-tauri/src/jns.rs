//! Bounds-checked reader for the Janas `.jns` header and metadata block.
//!
//! Only the fixed header and the GGUF-style metadata section are read. The
//! tensor tables and weights are never touched, so inspecting a large model is
//! as cheap as reading a few kilobytes.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    path::Path,
};

use serde::{Deserialize, Serialize};

use crate::error::{AppError, AppResult};

const MAGIC: &[u8; 8] = b"JANASLLM";
const HEADER_BYTES: usize = 192;
const HEADER_REGION_BYTES: u64 = 4096;
const MAX_METADATA_BYTES: u64 = 64 * 1024 * 1024;
const MAX_COUNT: u64 = 1_000_000;
const MAX_STRING_BYTES: u64 = 16 * 1024 * 1024;
const FNV_INIT: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

const HYPERPARAM_SUFFIXES: [&str; 6] = [
    ".block_count",
    ".embedding_length",
    ".feed_forward_length",
    ".expert_feed_forward_length",
    ".attention.head_count",
    ".attention.head_count_kv",
];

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

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct JnsInfo {
    pub path: String,
    pub file_name: String,
    pub architecture: Option<String>,
    pub name: Option<String>,
    pub d_model: u32,
    pub n_layer: u32,
    pub n_expert: u32,
    pub n_expert_used: u32,
    pub projection_dim: Option<u32>,
    pub nextn_layers: u32,
    pub token_count: Option<u64>,
    pub hyperparams: BTreeMap<String, u32>,
    pub byte_size: u64,
    pub vision_family: Option<String>,
    pub tags: Vec<String>,
}

impl JnsInfo {
    pub fn is_vision_projector(&self) -> bool {
        is_vision_jns_name(&self.file_name)
            || is_projector_architecture(self.architecture.as_deref())
    }

    pub fn is_vision_main(&self) -> bool {
        let arch = self.architecture.as_deref().unwrap_or_default();
        if vision_family_for_main_arch(arch).is_none() {
            return false;
        }
        let tags_vision = self.tags.iter().any(|tag| {
            let lower = tag.to_ascii_lowercase();
            lower.contains("image-text") || lower.contains("vision")
        });
        let name = self.name.as_deref().unwrap_or_default().to_ascii_lowercase();
        let name_vision = name.contains("vision")
            || name.contains("-vl")
            || name.contains("_vl")
            || self.file_name.to_ascii_lowercase().contains("vision");
        // Qwen3.5 and Gemma 4 are the multimodal families Janas supports; a
        // repository that split the tower out still gets the missing-projector
        // prompt even when the weights carry no vision tag.
        tags_vision || name_vision || vision_family_always_multimodal(arch)
    }
}

pub fn is_projector_architecture(architecture: Option<&str>) -> bool {
    let arch = architecture.unwrap_or_default().trim().to_ascii_lowercase();
    arch == "qwen3vl_vision" || arch == "gemma4_vision"
}

/// Janas matches the exact lower-case suffix `.vision.jns` while discovering a
/// projector beside its main model.
pub fn is_vision_jns_name(name: &str) -> bool {
    name.ends_with(".vision.jns")
}

pub fn vision_family_for_projector(architecture: Option<&str>) -> Option<String> {
    match architecture
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "qwen3vl_vision" => Some("qwen3.5-vl".into()),
        "gemma4_vision" => Some("gemma-4".into()),
        _ => None,
    }
}

pub fn vision_family_for_main_arch(architecture: &str) -> Option<String> {
    let arch = architecture.trim().to_ascii_lowercase();
    if arch.starts_with("qwen35") || arch.starts_with("qwen3vl") {
        Some("qwen3.5-vl".into())
    } else if arch.starts_with("gemma4") {
        Some("gemma-4".into())
    } else {
        None
    }
}

fn vision_family_always_multimodal(arch: &str) -> bool {
    let arch = arch.trim().to_ascii_lowercase();
    arch.starts_with("qwen35") || arch.starts_with("gemma4")
}

pub fn read_info(path: &Path) -> AppResult<JnsInfo> {
    let metadata = std::fs::metadata(path).map_err(|err| {
        AppError::message(format!("Could not read {}: {err}", path.display()))
    })?;
    if !metadata.is_file() {
        return Err(AppError::message(format!(
            "{} is not a file.",
            path.display()
        )));
    }
    if metadata.len() < HEADER_REGION_BYTES {
        return Err(AppError::message(format!(
            "{} is shorter than the JNS header.",
            path.display()
        )));
    }
    let file = File::open(path).map_err(|err| {
        AppError::message(format!(
            "Could not open {} to read its JNS header: {err}",
            path.display()
        ))
    })?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut header = [0u8; HEADER_BYTES];
    reader.read_exact(&mut header).map_err(|err| {
        AppError::message(format!(
            "Could not read the JNS header from {}: {err}",
            path.display()
        ))
    })?;
    if &header[0..8] != MAGIC {
        return Err(AppError::message(format!(
            "{} does not start with the JANASLLM header.",
            path.display()
        )));
    }
    let version = u32_at(&header, 8);
    if version != 2 && version != 3 {
        return Err(AppError::message(format!(
            "{} uses unsupported JNS version {version}.",
            path.display()
        )));
    }
    let header_bytes = u32_at(&header, 12) as u64;
    if header_bytes != HEADER_REGION_BYTES {
        return Err(AppError::message(format!(
            "{} has an invalid JNS header size.",
            path.display()
        )));
    }
    let file_bytes = u64_at(&header, 16);
    if file_bytes != metadata.len() {
        return Err(AppError::message(format!(
            "{} has a JNS file size mismatch.",
            path.display()
        )));
    }
    if u64_at(&header, 184) != header_checksum(&header) {
        return Err(AppError::message(format!(
            "{} has a JNS header checksum mismatch.",
            path.display()
        )));
    }
    let architecture_raw = c_string(&header[24..56]);
    let n_layer = u32_at(&header, 56);
    let n_expert = u32_at(&header, 60);
    let n_expert_used = u32_at(&header, 64);
    let d_model = u32_at(&header, 68);
    let metadata_offset = u64_at(&header, 112);
    let metadata_bytes = u64_at(&header, 120);
    if metadata_bytes < 8
        || metadata_bytes > MAX_METADATA_BYTES
        || metadata_offset < header_bytes
        || metadata_offset
            .checked_add(metadata_bytes)
            .map(|end| end > metadata.len())
            .unwrap_or(true)
    {
        return Err(AppError::message(format!(
            "{} has a JNS metadata block outside the file.",
            path.display()
        )));
    }
    let mut metadata_region = vec![0u8; metadata_bytes as usize];
    reader.seek(SeekFrom::Start(metadata_offset)).map_err(|err| {
        AppError::message(format!(
            "Could not seek to JNS metadata in {}: {err}",
            path.display()
        ))
    })?;
    reader.read_exact(&mut metadata_region).map_err(|err| {
        AppError::message(format!(
            "Could not read JNS metadata from {}: {err}",
            path.display()
        ))
    })?;
    if u64_at(&header, 168) != crc32(&metadata_region) as u64 {
        return Err(AppError::message(format!(
            "{} has a JNS metadata checksum mismatch.",
            path.display()
        )));
    }
    let parsed = parse_metadata(&metadata_region).ok_or_else(|| {
        AppError::message(format!("{} has malformed JNS metadata.", path.display()))
    })?;
    let architecture = if architecture_raw.is_empty() {
        parsed.architecture
    } else {
        Some(architecture_raw)
    };
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| "model.jns".into());
    let vision_family = if is_projector_architecture(architecture.as_deref())
        || is_vision_jns_name(&file_name)
    {
        vision_family_for_projector(architecture.as_deref())
    } else {
        architecture
            .as_deref()
            .and_then(vision_family_for_main_arch)
    };

    Ok(JnsInfo {
        path: path.to_string_lossy().to_string(),
        file_name,
        architecture,
        name: parsed.name,
        d_model,
        n_layer,
        n_expert,
        n_expert_used,
        projection_dim: parsed.projection_dim,
        nextn_layers: parsed.nextn_layers,
        token_count: parsed.token_count,
        hyperparams: parsed.hyperparams,
        byte_size: metadata.len(),
        vision_family,
        tags: parsed.tags,
    })
}

#[derive(Default)]
struct ParsedMetadata {
    architecture: Option<String>,
    name: Option<String>,
    projection_dim: Option<u32>,
    nextn_layers: u32,
    token_count: Option<u64>,
    hyperparams: BTreeMap<String, u32>,
    tags: Vec<String>,
}

fn is_hyperparam_key(lower_key: &str) -> bool {
    HYPERPARAM_SUFFIXES.iter().any(|suffix| {
        lower_key.len() > suffix.len() && lower_key.ends_with(suffix)
    })
}

fn parse_metadata(bytes: &[u8]) -> Option<ParsedMetadata> {
    if bytes.is_empty() {
        return Some(ParsedMetadata::default());
    }
    let mut cursor = Cursor::new(bytes);
    let count = cursor.read_u64().ok()?;
    if count > MAX_COUNT || count > bytes.len() as u64 / 13 {
        return None;
    }
    let mut out = ParsedMetadata::default();
    for _ in 0..count {
        let key = cursor.read_string().ok()?;
        let value_type = cursor.read_u32().ok()?;
        let lower_key = key.to_ascii_lowercase();
        let is_projection = lower_key == "vision.projection_dim"
            || lower_key.ends_with(".projection_dim");
        let is_nextn = lower_key.ends_with(".nextn_predict_layers");
        let is_hyperparam = is_hyperparam_key(&lower_key);
        if value_type == TYPE_STRING {
            let value = cursor.read_string().ok()?;
            if key == "general.architecture" {
                out.architecture = Some(value);
            } else if key == "general.name" {
                out.name = Some(value);
            }
            continue;
        }
        if value_type == TYPE_ARRAY {
            let item_type = cursor.read_u32().ok()?;
            let len = cursor.read_u64().ok()?;
            if len > MAX_COUNT {
                return None;
            }
            if item_type == TYPE_STRING {
                if key == "general.tags" {
                    for _ in 0..len {
                        out.tags.push(cursor.read_string().ok()?);
                    }
                } else {
                    if key == "tokenizer.ggml.tokens" {
                        out.token_count = Some(len);
                    }
                    for _ in 0..len {
                        let string_len = cursor.read_u64().ok()?;
                        if string_len > MAX_STRING_BYTES
                            || string_len > cursor.remaining() as u64
                        {
                            return None;
                        }
                        cursor.pos += string_len as usize;
                    }
                }
            } else {
                for _ in 0..len {
                    skip_value(&mut cursor, item_type, 1).ok()?;
                }
            }
            continue;
        }
        let value = match value_type {
            TYPE_UINT8 | TYPE_INT8 | TYPE_BOOL => cursor.read_u8().ok()? as u64,
            TYPE_UINT16 | TYPE_INT16 => cursor.read_u16().ok()? as u64,
            TYPE_UINT32 | TYPE_INT32 | TYPE_FLOAT32 => cursor.read_u32().ok()? as u64,
            TYPE_UINT64 | TYPE_INT64 | TYPE_FLOAT64 => cursor.read_u64().ok()?,
            _ => return None,
        };
        let integer = matches!(
            value_type,
            TYPE_UINT8
                | TYPE_INT8
                | TYPE_BOOL
                | TYPE_UINT16
                | TYPE_INT16
                | TYPE_UINT32
                | TYPE_INT32
                | TYPE_UINT64
                | TYPE_INT64
        );
        if is_projection && integer && value <= u32::MAX as u64 {
            out.projection_dim = Some(value as u32);
        }
        if is_nextn && integer && value <= u32::MAX as u64 {
            out.nextn_layers = value as u32;
        }
        if is_hyperparam && integer && value <= u32::MAX as u64 {
            out.hyperparams.insert(key, value as u32);
        }
    }
    Some(out)
}

fn skip_value(cursor: &mut Cursor<'_>, value_type: u32, depth: usize) -> Result<(), ()> {
    if depth > 8 {
        return Err(());
    }
    match value_type {
        TYPE_UINT8 | TYPE_INT8 | TYPE_BOOL => {
            cursor.read_u8().map_err(|_| ())?;
        }
        TYPE_UINT16 | TYPE_INT16 => {
            cursor.read_u16().map_err(|_| ())?;
        }
        TYPE_UINT32 | TYPE_INT32 | TYPE_FLOAT32 => {
            cursor.read_u32().map_err(|_| ())?;
        }
        TYPE_UINT64 | TYPE_INT64 | TYPE_FLOAT64 => {
            cursor.read_u64().map_err(|_| ())?;
        }
        TYPE_STRING => {
            let len = cursor.read_u64().map_err(|_| ())?;
            if len > MAX_STRING_BYTES || len > cursor.remaining() as u64 {
                return Err(());
            }
            cursor.pos += len as usize;
        }
        TYPE_ARRAY => {
            let item_type = cursor.read_u32().map_err(|_| ())?;
            let len = cursor.read_u64().map_err(|_| ())?;
            if len > MAX_COUNT {
                return Err(());
            }
            for _ in 0..len {
                skip_value(cursor, item_type, depth + 1)?;
            }
        }
        _ => return Err(()),
    }
    Ok(())
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], ()> {
        let end = self.pos.checked_add(len).ok_or(())?;
        if end > self.bytes.len() {
            return Err(());
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, ()> {
        Ok(self.take(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, ()> {
        let bytes = self.take(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, ()> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, ()> {
        let bytes = self.take(8)?;
        Ok(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    fn read_string(&mut self) -> Result<String, ()> {
        let len = self.read_u64()?;
        if len > MAX_STRING_BYTES || len > self.remaining() as u64 {
            return Err(());
        }
        let bytes = self.take(len as usize)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| ())
    }
}

fn fnv1a(bytes: &[u8], mut hash: u64) -> u64 {
    for &byte in bytes {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

fn header_checksum(header: &[u8; HEADER_BYTES]) -> u64 {
    let mut zeroed = *header;
    zeroed[184..192].fill(0);
    fnv1a(&zeroed, FNV_INIT)
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &byte in bytes {
        crc ^= byte as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                0xedb8_8320 ^ (crc >> 1)
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn u64_at(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ])
}

fn c_string(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|byte| *byte == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).trim().to_string()
}

/// `<model>.vision.jns` beside a `.jns` main. Janas discovers it by the
/// longest matching filename prefix; an exact sidecar always wins.
pub fn vision_sidecar_path(main: &std::path::Path) -> std::path::PathBuf {
    main.with_extension("vision.jns")
}

/// Mirror Janas's auto-discovery: in the main model's folder, a
/// `<prefix>.vision.jns` matches when `<prefix>` is an exact-case prefix of
/// the main file name; the longest prefix wins.
pub fn vision_sidecar_discovery(main: &std::path::Path) -> Option<String> {
    if !main.is_file() {
        return None;
    }
    let dir = main.parent()?;
    let main_name = main.file_name()?.to_string_lossy().to_string();
    let entries = std::fs::read_dir(dir).ok()?;
    let mut best: Option<(usize, String)> = None;
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().map(|name| name.to_string_lossy().to_string()) else {
            continue;
        };
        let Some(prefix) = name.strip_suffix(".vision.jns") else {
            continue;
        };
        if prefix.is_empty() || !main_name.starts_with(prefix) {
            continue;
        }
        if best
            .as_ref()
            .map(|(len, _)| prefix.len() > *len)
            .unwrap_or(true)
        {
            best = Some((prefix.len(), path.to_string_lossy().to_string()));
        }
    }
    best.map(|(_, path)| path)
}

#[cfg(test)]
#[derive(Clone)]
pub(crate) struct TestJns {
    pub architecture: String,
    pub d_model: u32,
    pub n_layer: u32,
    pub n_expert: u32,
    pub n_expert_used: u32,
    pub projection_dim: Option<u32>,
    pub token_count: Option<u64>,
    pub hyperparams: Vec<(String, u32)>,
    pub pad_bytes: u64,
    pub raw_metadata: Option<Vec<u8>>,
}

#[cfg(test)]
impl TestJns {
    pub(crate) fn new(architecture: &str, d_model: u32, n_layer: u32) -> Self {
        let experts = if n_layer == 0 { 0 } else { 1 };
        Self {
            architecture: architecture.into(),
            d_model,
            n_layer,
            n_expert: experts,
            n_expert_used: experts,
            projection_dim: None,
            token_count: None,
            hyperparams: Vec::new(),
            pad_bytes: 0,
            raw_metadata: None,
        }
    }

    pub(crate) fn write(&self, path: &Path) -> std::io::Result<()> {
        use std::io::Write;
        let metadata = match &self.raw_metadata {
            Some(raw) => raw.clone(),
            None => build_test_metadata(self),
        };
        let mut header = vec![0u8; HEADER_REGION_BYTES as usize];
        header[0..8].copy_from_slice(MAGIC);
        header[8..12].copy_from_slice(&3u32.to_le_bytes());
        header[12..16].copy_from_slice(&(HEADER_REGION_BYTES as u32).to_le_bytes());
        let arch_bytes = self.architecture.as_bytes();
        let arch_len = arch_bytes.len().min(31);
        header[24..24 + arch_len].copy_from_slice(&arch_bytes[..arch_len]);
        header[56..60].copy_from_slice(&self.n_layer.to_le_bytes());
        header[60..64].copy_from_slice(&self.n_expert.to_le_bytes());
        header[64..68].copy_from_slice(&self.n_expert_used.to_le_bytes());
        header[68..72].copy_from_slice(&self.d_model.to_le_bytes());
        let total = HEADER_REGION_BYTES + metadata.len() as u64 + self.pad_bytes;
        header[16..24].copy_from_slice(&total.to_le_bytes());
        header[112..120].copy_from_slice(&HEADER_REGION_BYTES.to_le_bytes());
        header[120..128].copy_from_slice(&(metadata.len() as u64).to_le_bytes());
        header[168..176].copy_from_slice(&(crc32(&metadata) as u64).to_le_bytes());
        let mut header_array = [0u8; HEADER_BYTES];
        header_array.copy_from_slice(&header[..HEADER_BYTES]);
        let checksum = header_checksum(&header_array);
        header[184..192].copy_from_slice(&checksum.to_le_bytes());
        let mut file = File::create(path)?;
        file.write_all(&header)?;
        file.write_all(&metadata)?;
        if self.pad_bytes > 0 {
            let padding = vec![0u8; self.pad_bytes as usize];
            file.write_all(&padding)?;
        }
        Ok(())
    }
}

#[cfg(test)]
fn build_test_metadata(spec: &TestJns) -> Vec<u8> {
    let mut metadata = Vec::new();
    let count = 2
        + usize::from(spec.projection_dim.is_some())
        + usize::from(spec.token_count.is_some())
        + spec.hyperparams.len();
    metadata.extend((count as u64).to_le_bytes());
    let push_key = |bytes: &mut Vec<u8>, key: &str| {
        bytes.extend((key.len() as u64).to_le_bytes());
        bytes.extend(key.as_bytes());
    };
    let push_string = |bytes: &mut Vec<u8>, value: &str| {
        bytes.extend((value.len() as u64).to_le_bytes());
        bytes.extend(value.as_bytes());
    };
    let push_string_kv = |bytes: &mut Vec<u8>, key: &str, value: &str| {
        push_key(bytes, key);
        bytes.extend(TYPE_STRING.to_le_bytes());
        push_string(bytes, value);
    };
    push_string_kv(
        &mut metadata,
        "general.architecture",
        &spec.architecture,
    );
    push_string_kv(&mut metadata, "general.name", "Test Janas model");
    if let Some(dim) = spec.projection_dim {
        push_key(&mut metadata, "vision.projection_dim");
        metadata.extend(TYPE_UINT32.to_le_bytes());
        metadata.extend(dim.to_le_bytes());
    }
    if let Some(tokens) = spec.token_count {
        push_key(&mut metadata, "tokenizer.ggml.tokens");
        metadata.extend(TYPE_ARRAY.to_le_bytes());
        metadata.extend(TYPE_STRING.to_le_bytes());
        metadata.extend(tokens.to_le_bytes());
        for _ in 0..tokens {
            metadata.extend(0u64.to_le_bytes());
        }
    }
    for (key, value) in &spec.hyperparams {
        push_key(&mut metadata, key);
        metadata.extend(TYPE_UINT32.to_le_bytes());
        metadata.extend(value.to_le_bytes());
    }
    metadata
}

#[cfg(test)]
pub(crate) fn write_test_jns(
    path: &Path,
    architecture: &str,
    d_model: u32,
    n_layer: u32,
    projection_dim: Option<u32>,
) -> std::io::Result<()> {
    let mut spec = TestJns::new(architecture, d_model, n_layer);
    spec.projection_dim = projection_dim;
    spec.write(path)
}

#[cfg(test)]
pub(crate) fn write_raw_test_jns(
    path: &Path,
    architecture: &str,
    d_model: u32,
    n_layer: u32,
    metadata: &[u8],
) -> std::io::Result<()> {
    let mut spec = TestJns::new(architecture, d_model, n_layer);
    spec.raw_metadata = Some(metadata.to_vec());
    spec.write(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(label: &str) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!(
            "mikrotitan-jns-{label}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    #[test]
    fn reads_header_and_metadata_and_classifies_projector() {
        let root = temp_dir("reader");
        let main = root.join("qwen3.5-0.8b.jns");
        write_test_jns(&main, "qwen35", 1024, 24, None).unwrap();
        let info = read_info(&main).unwrap();
        assert_eq!(info.architecture.as_deref(), Some("qwen35"));
        assert_eq!(info.d_model, 1024);
        assert_eq!(info.n_layer, 24);
        assert_eq!(info.n_expert, 1);
        assert_eq!(info.n_expert_used, 1);
        assert_eq!(info.vision_family.as_deref(), Some("qwen3.5-vl"));
        assert!(info.is_vision_main());
        assert!(!info.is_vision_projector());

        let projector = root.join("qwen3.5-0.8b.vision.jns");
        write_test_jns(&projector, "qwen3vl_vision", 1024, 0, Some(1024)).unwrap();
        let info = read_info(&projector).unwrap();
        assert_eq!(info.projection_dim, Some(1024));
        assert_eq!(info.vision_family.as_deref(), Some("qwen3.5-vl"));
        assert!(info.is_vision_projector());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn rejects_bad_magic_and_truncated_metadata() {
        let root = temp_dir("bounds");
        let bad = root.join("bad.jns");
        std::fs::write(&bad, b"not a jns file").unwrap();
        assert!(read_info(&bad).is_err());

        let good = root.join("main.jns");
        write_test_jns(&good, "llama", 512, 8, None).unwrap();
        let mut bytes = std::fs::read(&good).unwrap();
        bytes.truncate(bytes.len() - 2);
        std::fs::write(&good, bytes).unwrap();
        assert!(read_info(&good).is_err());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn rejects_malformed_metadata_instead_of_treating_it_as_empty() {
        let root = temp_dir("metadata");
        let malformed = root.join("malformed.jns");
        write_raw_test_jns(&malformed, "qwen35", 1024, 24, &vec![0xff; 32]).unwrap();
        let error = read_info(&malformed).unwrap_err().to_string();
        assert!(error.contains("malformed JNS metadata"), "{error}");

        let empty = root.join("empty.jns");
        write_raw_test_jns(&empty, "qwen35", 1024, 24, &[]).unwrap();
        assert!(read_info(&empty).is_err());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn reads_live_metadata_fields_and_rejects_a_bad_header_checksum() {
        let root = temp_dir("fields");
        let main = root.join("model.jns");
        let mut spec = TestJns::new("qwen35", 1024, 24);
        spec.token_count = Some(12);
        spec.hyperparams = vec![("qwen35.block_count".into(), 24)];
        spec.write(&main).unwrap();
        let info = read_info(&main).unwrap();
        assert_eq!(info.token_count, Some(12));
        assert_eq!(info.hyperparams.get("qwen35.block_count"), Some(&24));

        let mut bytes = std::fs::read(&main).unwrap();
        bytes[100] ^= 0x01;
        std::fs::write(&main, bytes).unwrap();
        let error = read_info(&main).unwrap_err().to_string();
        assert!(error.contains("checksum"), "{error}");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn discovers_the_longest_prefix_and_keeps_file_name_case() {
        let root = temp_dir("discovery");
        let main = root.join("Qwen3.5-4B-Q4_K_M.jns");
        let short = root.join("Qwen.vision.jns");
        let exact = root.join("Qwen3.5-4B-Q4_K_M.vision.jns");
        let wrong_case = root.join("qwen3.5-4B-Q4_K_M.vision.jns");
        write_test_jns(&main, "qwen35", 1024, 24, None).unwrap();
        write_test_jns(&short, "qwen3vl_vision", 1024, 0, Some(1024)).unwrap();
        write_test_jns(&exact, "qwen3vl_vision", 1024, 0, Some(1024)).unwrap();
        write_test_jns(&wrong_case, "qwen3vl_vision", 1024, 0, Some(1024)).unwrap();
        assert_eq!(
            vision_sidecar_discovery(&main),
            Some(exact.to_string_lossy().to_string())
        );
        assert_eq!(
            vision_sidecar_path(&main),
            root.join("Qwen3.5-4B-Q4_K_M.vision.jns")
        );

        // An exact-case prefix still matches; a longer wrong-case prefix does
        // not, matching Janas's strncmp/strcmp discovery.
        std::fs::remove_file(&exact).unwrap();
        assert_eq!(
            vision_sidecar_discovery(&main),
            Some(short.to_string_lossy().to_string())
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn projector_families_match_only_supported_vision_architectures() {
        assert_eq!(
            vision_family_for_projector(Some("qwen3vl_vision")).as_deref(),
            Some("qwen3.5-vl")
        );
        assert_eq!(
            vision_family_for_projector(Some("gemma4_vision")).as_deref(),
            Some("gemma-4")
        );
        assert!(vision_family_for_projector(Some("clip")).is_none());
    }
}
