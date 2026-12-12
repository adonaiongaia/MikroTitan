//! Pure pre-flight checks for a GGUF to JNS conversion.
//!
//! The decisions live here so they can be tested without a converter binary,
//! a model file or a running app. [`evaluate`] takes plain facts and returns
//! the report the Converter view shows; [`crate::converter`] fills those facts
//! from the real file and disk.

use std::path::{Path, PathBuf};

use serde::Serialize;

/// Architectures `src/llm/arch.c` accepts in Janas-LLM.
pub const SUPPORTED_ARCHITECTURES: &[&str] = &[
    "qwen3",
    "llama",
    "qwen3moe",
    "qwen3next",
    "qwen35moe",
    "qwen35",
    "qwen4exp",
    "nemotron_h_moe",
    "deepseek4",
    "inkling2_loop",
    "gemma4",
];

/// Architectures whose GGUF keeps the MTP block inside the model file
/// (`nextn_in_file` in `arch.c`). No `-mtp.jns` sidecar appears for these.
pub const MTP_IN_FILE_ARCHITECTURES: &[&str] = &["qwen35moe", "qwen35"];

/// Weight types Janas-LLM reads at runtime. Beside the four standard K-quants
/// it decodes MXFP4, the ternary PTQ1_0 panels and the IQ1/IQ2 low-bit types
/// that Nemotron and Qwen4 GSQ use. A file outside this list still converts,
/// but the engine may refuse it, so the plan warns before the run.
pub const ENGINE_QUANTS: &[&str] = &[
    "Q4_K", "Q5_K", "Q6_K", "Q8_0", "Q2_0", "MXFP4", "PTQ1_0", "PTQ1_P", "TQ1_0", "TQ2_0", "IQ1_S",
    "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS",
];

/// Extra room kept free while the `.jns` and its MTP sidecar are written.
pub const DISK_MARGIN_BYTES: u64 = 256 * 1024 * 1024;

/// The GGUF facts the plan needs. Produced by [`crate::gguf::facts`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GgufFacts {
    pub architecture: Option<String>,
    /// `<architecture>.nextn_predict_layers`: the official key `gguf2jns`
    /// reads before it splits the block out.
    pub nextn_predict_layers: Option<u32>,
    /// `<architecture>.block_count`: the transformer blocks plus any MTP block.
    pub block_count: Option<u32>,
    /// The distinct `blk.N` indices in the tensor table. A detached head names
    /// one block; a full model names every block from zero.
    pub block_indices: Vec<u32>,
    /// At least one tensor name carries `.nextn.`, the MTP block's own weights.
    pub nextn_tensors: bool,
    pub quant_types: Vec<String>,
    pub lora: bool,
}

/// One expected shard of a split GGUF.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardStatus {
    pub path: String,
    pub present: bool,
}

/// The MTP block the conversion should leave beside the model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MtpPlan {
    /// A `<model>-mtp.jns` sidecar is expected.
    pub expected: bool,
    pub path: Option<String>,
    pub reason: String,
}

/// The whole pre-flight verdict for one conversion.
#[derive(Debug, Clone, Serialize)]
pub struct PreflightReport {
    pub architecture: Option<String>,
    pub architecture_supported: bool,
    pub quantization: Option<String>,
    pub engine_reads_quantization: bool,
    pub mtp: MtpPlan,
    pub panels: bool,
    pub config_shards: usize,
    pub needed_bytes: u64,
    pub free_bytes: Option<u64>,
    pub warnings: Vec<String>,
    pub errors: Vec<String>,
    pub can_convert: bool,
    /// The user must tick "convert anyway" before this run starts.
    pub needs_acknowledgement: bool,
}

/// What the caller knows before the plan is built.
#[derive(Debug, Clone)]
pub struct PreflightInput {
    pub input: String,
    pub output: String,
    pub facts: GgufFacts,
    /// A quant label taken from the file name, used when the tensor types are
    /// unknown (for example a new type id this build does not name yet).
    pub name_quant: Option<String>,
    pub input_bytes: u64,
    pub free_bytes: Option<u64>,
    /// `Some(true)` forces panels, `Some(false)` disables them, `None` decides
    /// from the file: ternary `PTQ1_0`/`TQ*` weights get panels.
    pub panels: Option<bool>,
    /// `false` turns MTP extraction off (`--no-mtp`).
    pub extract_mtp: bool,
}

/// `model-00001-of-00004.gguf` gives `(1, 4)`.
pub fn parse_shard_name(name: &str) -> Option<(u32, u32)> {
    let lower = name.to_ascii_lowercase();
    let marker = "-of-";
    let at = lower.rfind(marker)?;
    let right = &lower[at + marker.len()..];
    let total_text = right.strip_suffix(".gguf").unwrap_or(right);
    let total: u32 = total_text.parse().ok()?;
    let left = &lower[..at];
    let start = left.rfind('-')?;
    let index: u32 = left[start + 1..].parse().ok()?;
    if total == 0 || index == 0 || index > total {
        return None;
    }
    Some((index, total))
}

/// The zero-padded name of shard `index`, built from the first shard's name.
fn shard_name(first: &str, index: u32) -> Option<String> {
    let lower = first.to_ascii_lowercase();
    let marker = "-of-";
    let at = lower.rfind(marker)?;
    let left = &first[..at];
    let start = left.rfind('-')?;
    let width = left[start + 1..].len();
    let right = &first[at..];
    Some(format!(
        "{}-{:0width$}{}",
        &first[..start],
        index,
        right,
        width = width
    ))
}

/// Every shard the first shard's name implies, with its presence on disk.
pub fn shard_status(first: &Path) -> Vec<ShardStatus> {
    let Some(name) = first
        .file_name()
        .map(|value| value.to_string_lossy().to_string())
    else {
        return Vec::new();
    };
    // A single file has no siblings to check. The caller already opened it to
    // read its header, so its presence is not this function's question.
    let Some((_, total)) = parse_shard_name(&name) else {
        return vec![ShardStatus {
            path: first.to_string_lossy().to_string(),
            present: true,
        }];
    };
    let mut shards = Vec::new();
    for index in 1..=total {
        let Some(candidate) = shard_name(&name, index) else {
            continue;
        };
        let path = first.with_file_name(candidate);
        shards.push(ShardStatus {
            present: path.is_file(),
            path: path.to_string_lossy().to_string(),
        });
    }
    shards
}

/// A publisher's head name: `mtp-gemma-4-e4b.gguf` or `model-mtp.gguf`.
/// This is only a hint for download lists and main-model filters; the
/// conversion gate reads the GGUF header instead.
pub fn is_mtp_head_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let name = lower.rsplit('/').next().unwrap_or(&lower);
    name.starts_with("mtp-")
        || name.starts_with("mtp_")
        || name.contains("-mtp.")
        || name.contains("_mtp.")
}

/// Vision projectors, MTP heads, importance matrices and adapters are not the
/// chat model, so they are never handed to `gguf2jns` as the main file.
pub fn is_sidecar_name(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    let name = lower.rsplit('/').next().unwrap_or(&lower);
    name.starts_with("mmproj")
        || is_mtp_head_name(name)
        || name.contains("lora")
        || name.contains("adapter")
        || lower.contains("imatrix")
        || lower.contains("vision")
}

/// The main model's first shard from the files a download produced. The order
/// the caller passes is kept, so a job that queued one quantization still
/// picks that quantization's first file.
pub fn first_shard(paths: &[PathBuf]) -> Option<PathBuf> {
    let mains: Vec<PathBuf> = paths
        .iter()
        .filter(|path| {
            path.extension()
                .map(|ext| ext.eq_ignore_ascii_case("gguf"))
                .unwrap_or(false)
        })
        .filter(|path| {
            let name = path
                .file_name()
                .map(|value| value.to_string_lossy().to_string())
                .unwrap_or_default();
            !is_sidecar_name(&name)
        })
        .cloned()
        .collect();
    mains
        .iter()
        .find(|path| {
            path.file_name()
                .and_then(|name| parse_shard_name(&name.to_string_lossy()))
                .map(|(index, _)| index == 1)
                .unwrap_or(false)
        })
        .cloned()
        .or_else(|| mains.first().cloned())
}

/// The first shard of a split model, even when the caller points at shard 3.
/// Only the first part carries the metadata `gguf2jns` reads.
pub fn canonical_first(path: &Path) -> Option<PathBuf> {
    let name = path.file_name()?.to_string_lossy().to_string();
    if parse_shard_name(&name).is_some() {
        let first = shard_name(&name, 1)?;
        return Some(path.with_file_name(first));
    }
    (!is_sidecar_name(&name)).then(|| path.to_path_buf())
}

/// `models/foo.jns` gives `models/foo-mtp.jns`, which is where `gguf2jns`
/// writes a bundled MTP block.
pub fn sidecar_path(output: &Path) -> PathBuf {
    let stem = output
        .file_stem()
        .map(|value| value.to_string_lossy().to_string())
        .unwrap_or_else(|| "model".into());
    output.with_file_name(format!("{stem}-mtp.jns"))
}

pub fn architecture_supported(architecture: &str) -> bool {
    let arch = architecture.trim().to_ascii_lowercase();
    SUPPORTED_ARCHITECTURES.iter().any(|known| *known == arch)
}

pub fn mtp_plan(
    architecture: Option<&str>,
    nextn: Option<u32>,
    output: &Path,
    wanted: bool,
) -> MtpPlan {
    let sidecar = sidecar_path(output).to_string_lossy().to_string();
    if !wanted {
        return MtpPlan {
            expected: false,
            path: None,
            reason: "MTP extraction is off; the converter runs with --no-mtp and writes no block."
                .into(),
        };
    }
    if nextn.unwrap_or(0) == 0 {
        return MtpPlan {
            expected: false,
            path: None,
            reason: "This GGUF declares no MTP block (nextn_predict_layers is absent).".into(),
        };
    }
    let arch = architecture.unwrap_or_default().trim().to_ascii_lowercase();
    if MTP_IN_FILE_ARCHITECTURES.iter().any(|known| *known == arch) {
        return MtpPlan {
            expected: false,
            path: None,
            reason: "This architecture keeps its MTP block inside the model: it is converted into the .jns itself, with no sidecar."
                .into(),
        };
    }
    MtpPlan {
        expected: true,
        path: Some(sidecar.clone()),
        reason: format!(
            "gguf2jns splits the bundled MTP block out and writes {sidecar}; the engine finds it beside the model."
        ),
    }
}

/// True when the file carries ternary `PTQ1_0` panels or a `PTQ1_0` name.
/// `gguf2jns --panels` moves the same bits into eight-row panels.
pub fn plan_panels(quant_types: &[String], file_name: &str, requested: Option<bool>) -> bool {
    if let Some(value) = requested {
        return value;
    }
    let named = file_name.to_ascii_lowercase();
    quant_types
        .iter()
        .any(|value| value.eq_ignore_ascii_case("PTQ1_0"))
        || named.contains("ptq1_0")
        || named.contains("ternary")
        || named.contains("bonsai")
}

/// The label the UI shows for a file. Tensor types give the dominant family;
/// the file name can name the exact build (for example `Q4_K_M`).
pub fn quant_label(types: &[String], name: Option<&str>) -> Option<String> {
    let mut counts: Vec<(String, usize)> = Vec::new();
    for value in types {
        if value == "F32" || value == "F16" || value == "BF16" {
            continue;
        }
        match counts.iter_mut().find(|(label, _)| label == value) {
            Some((_, count)) => *count += 1,
            None => counts.push((value.clone(), 1)),
        }
    }
    counts.sort_by(|a, b| b.1.cmp(&a.1));
    counts
        .first()
        .map(|(label, _)| label.clone())
        .or_else(|| name.map(str::to_string))
}

/// Largest weight family is one the engine cannot read.
pub fn engine_reads(quant: Option<&str>) -> bool {
    let Some(quant) = quant else {
        return true;
    };
    let upper = quant.to_ascii_uppercase();
    ENGINE_QUANTS.iter().any(|known| upper.starts_with(known))
}

pub fn needed_bytes(input_bytes: u64, mtp_expected: bool) -> u64 {
    // The converter streams the weights, so the `.jns` is about the input's
    // size. A bundled MTP block is roughly a tenth of the file.
    let mtp = if mtp_expected { input_bytes / 8 } else { 0 };
    input_bytes
        .saturating_add(mtp)
        .saturating_add(DISK_MARGIN_BYTES)
}

/// The complete verdict. Pure: no file system, no process.
pub fn evaluate(input: PreflightInput) -> PreflightReport {
    let mut warnings = Vec::new();
    let mut errors = Vec::new();

    let paths: Vec<PathBuf> = vec![PathBuf::from(&input.input)];
    let first = first_shard(&paths);
    let shards = first.as_deref().map(shard_status).unwrap_or_default();
    let missing: Vec<&str> = shards
        .iter()
        .filter(|shard| !shard.present)
        .map(|shard| shard.path.as_str())
        .collect();

    if first.is_none() {
        errors.push(
            "No main .gguf file was found in this selection. Choose the model file, not a projector, adapter or MTP head."
                .into(),
        );
    }
    if !missing.is_empty() {
        errors.push(format!(
            "This GGUF is split into {} parts but {} are missing: {}. Download every shard into the same folder.",
            shards.len(),
            missing.len(),
            missing.join(", ")
        ));
    }

    let architecture = input
        .facts
        .architecture
        .as_ref()
        .map(|value| value.trim().to_ascii_lowercase());
    let architecture_supported = architecture
        .as_deref()
        .map(architecture_supported)
        .unwrap_or(false);

    if input.facts.lora {
        errors.push(
            "This file holds a LoRA adapter, not a base model. Pair it in Library instead of converting it."
                .into(),
        );
    }
    match architecture.as_deref() {
        Some(_) if architecture_supported => {}
        Some(arch) => warnings.push(format!(
            "Janas-LLM does not list the \"{arch}\" architecture. The .jns file will be written, but janas-server will refuse to load it. Convert anyway only to inspect the output."
        )),
        None => warnings.push(
            "The GGUF header names no general.architecture. The converter may refuse it.".into(),
        ),
    }

    let quantization = quant_label(&input.facts.quant_types, input.name_quant.as_deref());
    let engine_reads_quantization = engine_reads(quantization.as_deref());
    if let Some(quant) = quantization.as_deref() {
        if !engine_reads_quantization {
            warnings.push(format!(
                "The weights are {quant}. gguf2jns converts them, but Janas-LLM may refuse the result: it reads Q4_K, Q5_K, Q6_K, Q8_0, MXFP4, the ternary PTQ1_0 panels and the IQ1/IQ2 low-bit types."
            ));
        }
    }

    let file_name = first
        .as_deref()
        .and_then(|path| path.file_name())
        .map(|value| value.to_string_lossy().to_string())
        .unwrap_or_default();
    let panels = plan_panels(&input.facts.quant_types, &file_name, input.panels);
    let mtp = mtp_plan(
        architecture.as_deref(),
        input.facts.nextn_predict_layers,
        Path::new(&input.output),
        input.extract_mtp,
    );

    let needed = needed_bytes(input.input_bytes, mtp.expected);
    if let Some(free) = input.free_bytes {
        if free < needed {
            errors.push(format!(
                "Not enough free space in the models folder: the conversion needs about {} MiB and {} MiB are free.",
                needed / (1024 * 1024),
                free / (1024 * 1024)
            ));
        }
    }

    let can_convert = errors.is_empty();
    PreflightReport {
        architecture,
        architecture_supported,
        quantization,
        engine_reads_quantization,
        mtp,
        panels,
        config_shards: shards.len(),
        needed_bytes: needed,
        free_bytes: input.free_bytes,
        needs_acknowledgement: !warnings.is_empty(),
        warnings,
        errors,
        can_convert,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sidecar_name_matches_the_engine() {
        assert_eq!(
            sidecar_path(std::path::Path::new("/models/gemma-4-e4b.jns")),
            std::path::PathBuf::from("/models/gemma-4-e4b-mtp.jns")
        );
        assert_eq!(
            sidecar_path(std::path::Path::new("/models/qwen3.8-flash-next.jns")),
            std::path::PathBuf::from("/models/qwen3.8-flash-next-mtp.jns")
        );
    }

    fn facts(arch: &str, nextn: Option<u32>, types: &[&str]) -> GgufFacts {
        GgufFacts {
            architecture: Some(arch.into()),
            nextn_predict_layers: nextn,
            quant_types: types.iter().map(|value| value.to_string()).collect(),
            lora: false,
            ..GgufFacts::default()
        }
    }

    fn input(facts: GgufFacts, name: &str) -> PreflightInput {
        PreflightInput {
            input: format!("/models/{name}"),
            output: "/models/model.jns".into(),
            facts,
            name_quant: None,
            input_bytes: 8 * 1024 * 1024 * 1024,
            free_bytes: Some(64 * 1024 * 1024 * 1024),
            panels: None,
            extract_mtp: true,
        }
    }

    #[test]
    fn every_engine_architecture_is_accepted() {
        for arch in SUPPORTED_ARCHITECTURES {
            assert!(architecture_supported(arch), "{arch}");
            let report = evaluate(input(facts(arch, None, &["Q4_K"]), "model.gguf"));
            assert!(report.can_convert, "{arch}: {:?}", report.errors);
            assert!(report.architecture_supported, "{arch}");
        }
        assert!(!architecture_supported("clip"));
        assert!(!architecture_supported("qwen9"));
    }

    #[test]
    fn unknown_architecture_warns_but_still_plans_a_conversion() {
        let report = evaluate(input(facts("mysterymoe", None, &["Q4_K"]), "m.gguf"));
        assert!(report.can_convert);
        assert!(report.needs_acknowledgement);
        assert!(report.warnings[0].contains("mysterymoe"));
    }

    #[test]
    fn ternary_weights_turn_panels_on() {
        let report = evaluate(input(
            facts("qwen35", None, &["PTQ1_0"]),
            "Ternary-Bonsai-2-27B-PTQ1_0.gguf",
        ));
        assert!(report.panels);
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
        // Plain Q4_K stays flat.
        let flat = evaluate(input(facts("qwen3", None, &["Q4_K", "Q6_K"]), "m.gguf"));
        assert!(!flat.panels);
        // An explicit choice wins.
        let mut forced = input(facts("qwen3", None, &["Q4_K"]), "m.gguf");
        forced.panels = Some(true);
        assert!(evaluate(forced).panels);
    }

    #[test]
    fn publisher_head_names_stay_a_download_hint() {
        assert!(is_mtp_head_name("mtp-gemma-4-E4B-it.gguf"));
        assert!(is_mtp_head_name("Qwen3.8-27B-mtp.gguf"));
        assert!(!is_mtp_head_name("gemma-4-E4B-it-Q4_K_M.gguf"));
        assert!(!is_mtp_head_name("mmproj-F16.gguf"));
    }

    #[test]
    fn parse_shard_names_and_siblings() {
        assert_eq!(parse_shard_name("m-00001-of-00004.gguf"), Some((1, 4)));
        assert_eq!(parse_shard_name("m-00012-of-00012.gguf"), Some((12, 12)));
        assert_eq!(parse_shard_name("m-Q4_K_M.gguf"), None);
        assert_eq!(parse_shard_name("m-00000-of-00004.gguf"), None);

        let first = Path::new("/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf");
        let names: Vec<String> = shard_status(first)
            .into_iter()
            .map(|shard| {
                Path::new(&shard.path)
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .to_string()
            })
            .collect();
        assert_eq!(
            names,
            vec![
                "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf".to_string(),
                "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf".to_string(),
                "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf".to_string(),
            ]
        );
    }

    #[test]
    fn first_shard_skips_sidecars_and_prefers_part_one() {
        let paths = vec![
            PathBuf::from("/m/mtp-Qwen4-35B-A3B-Q8_0.gguf"),
            PathBuf::from("/m/mmproj-Qwen4-F16.gguf"),
            PathBuf::from("/m/Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf"),
            PathBuf::from("/m/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"),
        ];
        assert_eq!(
            first_shard(&paths),
            Some(PathBuf::from("/m/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"))
        );
        // No shard marker: the first real model wins.
        assert_eq!(
            first_shard(&[
                PathBuf::from("/m/mtp-head.gguf"),
                PathBuf::from("/m/qwen4-Q4_K_M.gguf")
            ]),
            Some(PathBuf::from("/m/qwen4-Q4_K_M.gguf"))
        );
        assert!(first_shard(&[PathBuf::from("/m/adapter-lora-f16.gguf")]).is_none());
    }

    #[test]
    fn a_later_shard_resolves_to_the_first_one() {
        assert_eq!(
            canonical_first(Path::new("/m/m-00003-of-00004.gguf")),
            Some(PathBuf::from("/m/m-00001-of-00004.gguf"))
        );
        assert_eq!(
            canonical_first(Path::new("/m/m-Q4_K_M.gguf")),
            Some(PathBuf::from("/m/m-Q4_K_M.gguf"))
        );
        assert!(canonical_first(Path::new("/m/mmproj-F16.gguf")).is_none());
    }

    #[test]
    fn mtp_sidecar_is_explained_for_each_architecture() {
        let output = Path::new("/models/qwen4.jns");
        let sidecar = mtp_plan(Some("qwen4exp"), Some(1), output, true);
        assert!(sidecar.expected);
        assert_eq!(sidecar.path.as_deref(), Some("/models/qwen4-mtp.jns"));

        // Qwen3.5 and 3.6 keep the block inside the model file.
        let in_file = mtp_plan(Some("qwen35moe"), Some(1), output, true);
        assert!(!in_file.expected);
        assert!(in_file.reason.contains("inside the model"));

        let none = mtp_plan(Some("qwen3"), None, output, true);
        assert!(!none.expected);

        let off = mtp_plan(Some("qwen4exp"), Some(1), output, false);
        assert!(!off.expected);
        assert!(off.reason.contains("--no-mtp"));
    }

    #[test]
    fn missing_shards_and_low_disk_block_the_run() {
        let mut request = input(facts("qwen4exp", Some(1), &["Q4_K"]), "m.gguf");
        request.free_bytes = Some(1024);
        let report = evaluate(request);
        assert!(!report.can_convert);
        assert!(report
            .errors
            .iter()
            .any(|error| error.contains("free space")));

        let mut lora = input(facts("llama", None, &["Q4_K"]), "adapter-lora-f16.gguf");
        lora.facts.lora = true;
        let report = evaluate(lora);
        assert!(!report.can_convert);
        assert!(report.errors.iter().any(|error| error.contains("LoRA")));
    }

    #[test]
    fn quantization_labels_and_engine_verdicts() {
        assert_eq!(
            quant_label(&["Q6_K".into(), "Q4_K".into(), "Q4_K".into()], None),
            Some("Q4_K".into())
        );
        assert_eq!(
            quant_label(&["Q4_K".into(), "Q6_K".into()], Some("Q4_K_M")),
            Some("Q4_K".into())
        );
        assert!(engine_reads(Some("Q4_K")));
        assert!(engine_reads(Some("Q8_0")));
        assert!(engine_reads(Some("IQ1_M")));
        assert!(engine_reads(Some("PTQ1_0")));
        assert!(!engine_reads(Some("Q4_0")));

        // IQ2 is read by the engine (Nemotron), so it must not warn.
        let report = evaluate(input(facts("nemotron_h_moe", None, &["IQ2_XS"]), "m.gguf"));
        assert!(report.can_convert);
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
        // Q4_0 converts but the engine does not read it.
        let report = evaluate(input(facts("qwen3", None, &["Q4_0"]), "m.gguf"));
        assert!(report
            .warnings
            .iter()
            .any(|warning| warning.contains("Q4_0")));
    }

    #[test]
    fn disk_need_covers_output_and_mtp() {
        assert_eq!(needed_bytes(1_000, false), 1_000 + DISK_MARGIN_BYTES);
        assert_eq!(needed_bytes(1_000, true), 1_125 + DISK_MARGIN_BYTES);
    }
}
