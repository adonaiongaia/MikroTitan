//! Converting a detached MTP head into the `<model>-mtp.jns` file the engine
//! looks for beside a model.
//!
//! Upstream uses two tools, chosen by the head itself:
//! - Gemma 4's assistant is a small model of its own with the
//!   `gemma4-assistant` architecture. `gguf2jns` converts it, as it converts
//!   the main model.
//! - Every other head holds the block alone: `nextn_predict_layers` is at
//!   least one and the tensor table names one block, the MTP block at the end.
//!   `hf2jns_mtp <main.jns> <head.gguf> <out.jns>` copies it in its own weight
//!   types.
//!
//! The file name is not the gate. A published `mtp-*.gguf` and a renamed copy
//! convert the same way, and a full model is refused even when its name looks
//! like a head.
//!
//! The main `.jns` is required in both cases: it names the sidecar and, for a
//! block head, gives `hf2jns_mtp` the model's shape.

use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

use serde::{Deserialize, Serialize};
use tauri::State;

use crate::conversion_plan::{architecture_supported, GgufFacts};
use crate::error::{AppError, AppResult};
use crate::gguf;
use crate::settings::{self, AppSettings, SettingsStore};

#[derive(Debug, Clone, Deserialize)]
pub struct HeadConvertRequest {
    pub head: String,
    pub model: String,
    #[serde(default)]
    pub output: String,
    #[serde(default)]
    pub overwrite: bool,
}

/// A downloaded head and the main GGUF it belongs to. The tray sends both, so
/// no file dialog is needed.
#[derive(Debug, Clone, Deserialize)]
pub struct HeadAfterDownloadRequest {
    pub head: String,
    pub main: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadKind {
    /// One block with `nextn` weights; `hf2jns_mtp` copies it.
    BlockHead,
    /// Gemma 4's separate assistant model; `gguf2jns` converts it.
    GemmaAssistant,
}

#[derive(Debug, Clone)]
pub struct HeadPlan {
    pub binary: PathBuf,
    pub args: Vec<String>,
    pub head: PathBuf,
    pub output: PathBuf,
}

#[derive(Debug, Clone, Serialize)]
pub struct JnsMtpHead {
    pub path: String,
    pub file_name: String,
    pub size_bytes: u64,
    /// `block`, `gemma_assistant` or `jns` for a native Janas MTP head.
    pub kind: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct JnsMtpInspection {
    pub main: String,
    pub sidecar: String,
    pub sidecar_exists: bool,
    /// Valid detached heads in the model folder or its repository, sorted by
    /// name.
    pub heads: Vec<JnsMtpHead>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MtpUnpairResult {
    pub sidecar_path: String,
    pub removed_sidecar: bool,
    /// The saved MTP path or mode changed.
    pub settings_cleared: bool,
    pub warnings: Vec<String>,
}

/// A name hint for a `.jns` head or sidecar. The final decision is
/// [`is_detached_jns_head`]: a valid main can be named
/// `...-MTP-Q4_K_M.jns`, so only a related, much smaller file is a head.
///
/// A middle `-MTP-` is not enough by itself: a full model can be named
/// `...-Native-MTP-Preserved-Q4_K_M.jns`. A middle marker only counts when the
/// next token is a head word or a quantization label, as in
/// `qwen4-mtp-q4k.jns`.
pub fn is_mtp_jns_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let name = lower.rsplit('/').next().unwrap_or(&lower);
    let Some(stem) = name.strip_suffix(".jns") else {
        return false;
    };
    mtp_stem_is_head(stem)
}

/// The same name hint for a `.gguf` head. The Hub tree has no model headers,
/// so this is only a hint; [`is_detached_gguf_head`] adds the size check.
pub fn is_mtp_gguf_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let name = lower.rsplit('/').next().unwrap_or(&lower);
    let Some(stem) = name.strip_suffix(".gguf") else {
        return false;
    };
    mtp_stem_is_head(stem)
}

fn mtp_stem_is_head(stem: &str) -> bool {
    if stem.starts_with("mtp-") || stem.starts_with("mtp_") {
        return true;
    }
    if stem.ends_with("-mtp") || stem.ends_with("_mtp") {
        return true;
    }
    for marker in ["-mtp", "_mtp"] {
        let mut from = 0;
        while let Some(offset) = stem[from..].find(marker) {
            let at = from + offset;
            let after = &stem[at + marker.len()..];
            let Some(separator) = after.chars().next() else {
                return true;
            };
            if matches!(separator, '-' | '_' | '.') {
                let token = after[separator.len_utf8()..]
                    .split(|character| matches!(character, '-' | '_' | '.'))
                    .next()
                    .unwrap_or("");
                if head_token(token) {
                    return true;
                }
            }
            from = at + marker.len();
        }
    }
    false
}

/// One `.jns` file that can be the main for a detached head.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct JnsSibling {
    pub name: String,
    pub size_bytes: u64,
}

/// Read one `.jns` file's name and size for the head decision.
pub(crate) fn jns_sibling_info(path: &Path) -> Option<JnsSibling> {
    if !path
        .extension()
        .map(|ext| ext.eq_ignore_ascii_case("jns"))
        .unwrap_or(false)
    {
        return None;
    }
    Some(JnsSibling {
        name: path.file_name()?.to_string_lossy().to_string(),
        size_bytes: fs::metadata(path).ok()?.len(),
    })
}

/// True only when this `.jns` is a detached head beside a related main.
///
/// The name is a hint, not the verdict. A head is much smaller than its main
/// (less than one quarter of the bytes), and its name shares the main's stem
/// before the MTP marker. A valid main named `...-MTP-Q4_K_M.jns` therefore
/// stays visible when it is alone or has a related sibling of similar size.
/// The exact `<model>-mtp.jns` sidecar is always a head.
pub(crate) fn is_detached_jns_head(
    name: &str,
    size_bytes: u64,
    siblings: &[JnsSibling],
) -> bool {
    let lower = name.to_ascii_lowercase();
    let file_name = lower.rsplit('/').next().unwrap_or(&lower);
    let Some(stem) = file_name.strip_suffix(".jns") else {
        return false;
    };
    if stem.ends_with("-mtp") || stem.ends_with("_mtp") {
        return true;
    }
    if !is_mtp_jns_name(file_name) || size_bytes == 0 {
        return false;
    }
    let Some(base) = stem_before_mtp(stem) else {
        return false;
    };
    let base = base.trim_end_matches(|character| character == '-' || character == '_');
    if base.len() < 3 {
        return false;
    }
    siblings.iter().any(|sibling| {
        let sibling_name = sibling.name.to_ascii_lowercase();
        if sibling_name.eq_ignore_ascii_case(file_name)
            || sibling_name.ends_with("-mtp.jns")
            || sibling_name.ends_with("_mtp.jns")
        {
            return false;
        }
        let Some(sibling_stem) = sibling_name.strip_suffix(".jns") else {
            return false;
        };
        related_stems(base, sibling_stem)
            && sibling.size_bytes >= size_bytes.saturating_mul(4)
    })
}

/// True only when a `.gguf` is a head beside a related, much larger main.
/// A `mtp-` prefix or a `-mtp` suffix is always a head, like the `.jns`
/// sidecar rule. A middle `-MTP-` marker needs a related main at least four
/// times larger, so a valid `...-MTP-Q4_K_M.gguf` main stays visible.
pub fn is_detached_gguf_head(
    name: &str,
    size_bytes: u64,
    siblings: &[JnsSibling],
) -> bool {
    let lower = name.to_ascii_lowercase();
    let file_name = lower.rsplit('/').next().unwrap_or(&lower);
    let Some(stem) = file_name.strip_suffix(".gguf") else {
        return false;
    };
    if stem.starts_with("mtp-") || stem.starts_with("mtp_") {
        return true;
    }
    if stem.ends_with("-mtp") || stem.ends_with("_mtp") {
        return true;
    }
    if !mtp_stem_is_head(stem) || size_bytes == 0 {
        return false;
    }
    let Some(base) = stem_before_mtp(stem) else {
        return false;
    };
    let base = base.trim_end_matches(|character| character == '-' || character == '_');
    if base.len() < 3 {
        return false;
    }
    siblings.iter().any(|sibling| {
        let sibling_name = sibling.name.to_ascii_lowercase();
        if sibling_name.eq_ignore_ascii_case(file_name)
            || sibling_name.ends_with("-mtp.gguf")
            || sibling_name.ends_with("_mtp.gguf")
        {
            return false;
        }
        let Some(sibling_stem) = sibling_name.strip_suffix(".gguf") else {
            return false;
        };
        related_stems(base, sibling_stem)
            && sibling.size_bytes >= size_bytes.saturating_mul(4)
    })
}

/// The part of a head stem before its MTP marker. `qwen4-mtp-q4k` gives
/// `qwen4`; `mtp-gemma` gives `gemma`.
fn stem_before_mtp(stem: &str) -> Option<&str> {
    if let Some(rest) = stem
        .strip_prefix("mtp-")
        .or_else(|| stem.strip_prefix("mtp_"))
    {
        return Some(rest);
    }
    let mut first = None;
    for marker in ["-mtp", "_mtp"] {
        if let Some(at) = stem.find(marker) {
            first = Some(first.map_or(at, |known: usize| known.min(at)));
        }
    }
    first.map(|at| &stem[..at])
}

/// True when a head file name belongs to this main. A Gemma assistant has
/// `-assistant` in place of an MTP marker.
pub(crate) fn head_relates_to_main(head_name: &str, main_name: &str, kind: HeadKind) -> bool {
    let head = head_name.to_ascii_lowercase();
    let main = main_name.to_ascii_lowercase();
    let Some(head_stem) = head
        .strip_suffix(".jns")
        .or_else(|| head.strip_suffix(".gguf"))
    else {
        return false;
    };
    let Some(main_stem) = main.strip_suffix(".jns") else {
        return false;
    };
    let base = match kind {
        HeadKind::GemmaAssistant => {
            let at = head_stem
                .find("-assistant")
                .or_else(|| head_stem.find("_assistant"));
            at.map(|at| &head_stem[..at]).unwrap_or(head_stem)
        }
        HeadKind::BlockHead => match stem_before_mtp(head_stem) {
            Some(base) => base.trim_end_matches(|character| character == '-' || character == '_'),
            None => return false,
        },
    };
    base.len() >= 3 && related_stems(base, main_stem)
}

/// The main and the head share the text before the MTP marker.
fn related_stems(base: &str, sibling_stem: &str) -> bool {
    let same_root = |left: &str, right: &str| {
        right
            .strip_prefix(left)
            .map(|rest| rest.starts_with('-') || rest.starts_with('_'))
            .unwrap_or(false)
    };
    sibling_stem == base
        || same_root(base, sibling_stem)
        || same_root(sibling_stem, base)
}

/// The token after `mtp-` in a head name. `q4k`, `f16`, `head` and `draft`
/// name a head; `Preserved` in a main model's name does not.
fn head_token(token: &str) -> bool {
    if token.is_empty() {
        return true;
    }
    if matches!(
        token,
        "head"
            | "heads"
            | "draft"
            | "nextn"
            | "assistant"
            | "block"
            | "only"
            | "ud"
            | "lamq"
            | "gsq"
    ) {
        return true;
    }
    if token.chars().all(|character| character.is_ascii_digit()) {
        return true;
    }
    let digit_after = |prefix: &str| {
        token
            .strip_prefix(prefix)
            .and_then(|rest| rest.chars().next())
            .map(|character| character.is_ascii_digit())
            .unwrap_or(false)
    };
    [
        "q", "iq", "f", "bf", "fp", "mxfp", "nvfp", "ptq", "tq", "lamq", "gsq",
    ]
    .iter()
    .any(|prefix| digit_after(prefix))
}

/// Compare a saved setting with a path, even after the target was deleted.
pub(crate) fn setting_matches_path(value: &str, target: &Path) -> bool {
    let value = value.trim();
    if value.is_empty() {
        return false;
    }
    let expanded = settings::expand_home(value);
    match (expanded.canonicalize(), target.canonicalize()) {
        (Ok(left), Ok(right)) => left == right,
        _ => expanded == target,
    }
}

/// The head kind from the GGUF header alone.
///
/// A block head names one `blk.N` and carries `nextn` tensors, and that block
/// is the one at `block_count - nextn_predict_layers`. A full model names every
/// block from zero, so it is refused. Gemma 4's assistant is its own
/// architecture; a plain `gemma4` file is the main model.
pub fn classify(facts: &GgufFacts) -> AppResult<HeadKind> {
    if facts.lora {
        return Err(AppError::message(
            "This file holds a LoRA adapter, not an MTP head.",
        ));
    }
    let architecture = facts
        .architecture
        .as_deref()
        .map(|value| value.trim().to_ascii_lowercase())
        .unwrap_or_default();
    let normalized = architecture.replace('_', "-");
    if matches!(
        normalized.as_str(),
        "gemma4-assistant" | "gemma4assistant" | "gemma-4-assistant"
    ) {
        return Ok(HeadKind::GemmaAssistant);
    }

    let nextn = facts.nextn_predict_layers.unwrap_or(0);
    if nextn == 0 {
        if normalized.starts_with("gemma4") || normalized.starts_with("gemma-4") {
            return Err(AppError::message(
                "This GGUF is the full Gemma 4 model, not its assistant. Choose the gemma4-assistant file.",
            ));
        }
        return Err(AppError::message(
            "This GGUF declares no MTP block (nextn_predict_layers) and is not a Gemma 4 assistant, so it is not a detached head.",
        ));
    }

    if facts.block_indices.len() > 1 {
        return Err(AppError::message(format!(
            "This GGUF names {} decoder blocks. A detached head holds one block; this looks like a full model. Convert it as the main model, or choose the model's head file.",
            facts.block_indices.len()
        )));
    }
    let Some(block) = facts.block_indices.first().copied() else {
        return Err(AppError::message(
            "The GGUF header has no tensor block table to confirm a single MTP block. This file may be a full model or incomplete.",
        ));
    };
    if !facts.nextn_tensors {
        return Err(AppError::message(format!(
            "Block {block} carries no nextn tensors, so this file is not an MTP head.",
        )));
    }
    if let Some(count) = facts.block_count {
        let expected = count.saturating_sub(nextn);
        if block != expected {
            return Err(AppError::message(format!(
                "The header puts the tensors in block {block} of {count}, but the MTP block is block {expected}. This file is not the model's head.",
            )));
        }
    }
    Ok(HeadKind::BlockHead)
}

/// True when the file's own GGUF header describes a detached MTP head.
pub fn is_head_file(path: &Path) -> bool {
    path.is_file()
        && gguf::facts(&path.to_string_lossy())
            .map(|facts| classify(&facts).is_ok())
            .unwrap_or(false)
}

pub fn plan(settings: &AppSettings, request: &HeadConvertRequest) -> AppResult<HeadPlan> {
    let head = settings::expand_home(request.head.trim());
    let model = settings::expand_home(request.model.trim());
    let output = if request.output.trim().is_empty() {
        crate::conversion_plan::sidecar_path(&model)
    } else {
        settings::expand_home(request.output.trim())
    };

    if request.head.trim().is_empty() {
        return Err(AppError::message(
            "Choose the detached MTP head (.gguf) first.",
        ));
    }
    if !head.is_file() {
        return Err(AppError::message(format!(
            "The MTP head is not a file: {}",
            head.display()
        )));
    }
    if !head
        .extension()
        .map(|ext| ext.eq_ignore_ascii_case("gguf"))
        .unwrap_or(false)
    {
        return Err(AppError::message("The MTP head must be a .gguf file."));
    }
    if request.model.trim().is_empty() {
        return Err(AppError::message("Choose the main model (.jns) first."));
    }
    if !model.is_file() {
        return Err(AppError::message(format!(
            "The main model is not a file: {}",
            model.display()
        )));
    }
    if !model
        .extension()
        .map(|ext| ext.eq_ignore_ascii_case("jns"))
        .unwrap_or(false)
    {
        return Err(AppError::message("The main model must be a .jns file."));
    }
    if !output
        .extension()
        .map(|ext| ext.eq_ignore_ascii_case("jns"))
        .unwrap_or(false)
    {
        return Err(AppError::message("The output must be a .jns file."));
    }
    if output == model {
        return Err(AppError::message(
            "The output must be a new file, not the main model.",
        ));
    }
    if output.exists() && !request.overwrite {
        return Err(AppError::message(format!(
            "{} already exists. Enable overwrite or choose another name.",
            output.display()
        )));
    }

    let facts = gguf::facts(&head.to_string_lossy())?;
    let kind = classify(&facts)?;
    let architecture = facts
        .architecture
        .as_deref()
        .map(str::trim)
        .unwrap_or_default()
        .to_ascii_lowercase();

    match kind {
        HeadKind::BlockHead => {
            if !architecture_supported(&architecture) {
                return Err(AppError::message(format!(
                    "Janas-LLM does not list the \"{architecture}\" architecture, so this block would not load."
                )));
            }
            let binary = settings::resolve_binary("hf2jns_mtp").ok_or_else(|| {
                AppError::message(
                    "hf2jns_mtp was not found. Install the Janas tools from Setup, or put hf2jns_mtp on PATH.",
                )
            })?;
            Ok(HeadPlan {
                binary,
                args: vec![
                    model.to_string_lossy().to_string(),
                    head.to_string_lossy().to_string(),
                    output.to_string_lossy().to_string(),
                ],
                head,
                output,
            })
        }
        HeadKind::GemmaAssistant => {
            let (binary, args) = crate::converter::converter_command(settings, &head, &output)?;
            Ok(HeadPlan {
                binary,
                args,
                head,
                output,
            })
        }
    }
}

/// Find the valid detached MTP heads that sit beside a `.jns` model. The
/// header decides what a head is, so a renamed file still counts.
#[tauri::command]
pub async fn inspect_jns_mtp(
    store: State<'_, Arc<SettingsStore>>,
    path: String,
    repo: Option<String>,
) -> AppResult<JnsMtpInspection> {
    let settings = store.get();
    let models_root = settings::expand_home(&settings.models_dir);
    tauri::async_runtime::spawn_blocking(move || {
        inspect_jns_mtp_snapshot(&models_root, &path, repo.as_deref())
    })
    .await
    .map_err(|err| AppError::message(format!("The MTP head scan stopped: {err}")))?
}

pub(crate) fn inspect_jns_mtp_snapshot(
    models_root: &Path,
    path: &str,
    repo: Option<&str>,
) -> AppResult<JnsMtpInspection> {
    if path.trim().is_empty() {
        return Err(AppError::message("Choose a .jns model first."));
    }
    let main = settings::expand_home(path.trim());
    if !main.is_file() {
        return Err(AppError::message(format!(
            "The .jns model does not exist: {}",
            main.display()
        )));
    }
    if !main
        .extension()
        .map(|ext| ext.eq_ignore_ascii_case("jns"))
        .unwrap_or(false)
    {
        return Err(AppError::message("Choose a .jns model first."));
    }
    let main_name = main
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_default();

    let fallback = main
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .map(|parent| parent.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    let repo_root = repo
        .map(str::trim)
        .filter(|repo| !repo.is_empty())
        .filter(|repo| {
            !repo
                .split('/')
                .any(|part| part.is_empty() || part == "." || part == "..")
        })
        .map(|repo| models_root.join(repo))
        .filter(|root| root.is_dir());
    let sidecar = crate::conversion_plan::sidecar_path(&main);
    let mut candidates = Vec::new();
    collect_files(&fallback, 0, &mut candidates);
    if let Some(repo_root) = repo_root {
        collect_files(&repo_root, 0, &mut candidates);
    }
    candidates.sort();
    candidates.dedup();
    let jns_siblings: Vec<JnsSibling> = candidates
        .iter()
        .filter_map(|candidate| jns_sibling_info(candidate))
        .collect();
    let mut heads = Vec::new();
    for candidate in candidates {
        if !candidate.is_file() {
            continue;
        }
        let file_name = candidate
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
            .unwrap_or_default();
        let size_bytes = fs::metadata(&candidate).map(|meta| meta.len()).unwrap_or(0);
        let is_jns = candidate
            .extension()
            .map(|ext| ext.eq_ignore_ascii_case("jns"))
            .unwrap_or(false);
        if is_jns {
            if candidate == main || candidate == sidecar {
                continue;
            }
            let Some(info) = jns_sibling_info(&candidate) else {
                continue;
            };
            if !is_detached_jns_head(&info.name, info.size_bytes, &jns_siblings) {
                continue;
            }
            // A head for another model in the same folder or repository is
            // not this model's head. Only the selected main's own, matching
            // head is offered for pairing and cleanup.
            if !head_relates_to_main(&info.name, &main_name, HeadKind::BlockHead)
                || validate_jns_head_pair(&main, &candidate).is_err()
            {
                continue;
            }
            heads.push(JnsMtpHead {
                path: candidate.to_string_lossy().to_string(),
                file_name,
                size_bytes,
                kind: "jns".into(),
            });
            if heads.len() >= 100 {
                break;
            }
            continue;
        }
        let Ok(facts) = gguf::facts(&candidate.to_string_lossy()) else {
            continue;
        };
        let Ok(kind) = classify(&facts) else {
            continue;
        };
        if !head_relates_to_main(&file_name, &main_name, kind) {
            continue;
        }
        heads.push(JnsMtpHead {
            path: candidate.to_string_lossy().to_string(),
            file_name,
            size_bytes,
            kind: match kind {
                HeadKind::BlockHead => "block",
                HeadKind::GemmaAssistant => "gemma_assistant",
            }
            .to_string(),
        });
        if heads.len() >= 100 {
            break;
        }
    }
    heads.sort_by(|a, b| a.file_name.to_lowercase().cmp(&b.file_name.to_lowercase()));
    Ok(JnsMtpInspection {
        main: main.to_string_lossy().to_string(),
        sidecar: sidecar.to_string_lossy().to_string(),
        sidecar_exists: sidecar.is_file(),
        heads,
    })
}

fn collect_files(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 4 || out.len() >= 600 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_files(&path, depth + 1, out);
            continue;
        }
        let is_model = path
            .extension()
            .map(|ext| ext.eq_ignore_ascii_case("gguf") || ext.eq_ignore_ascii_case("jns"))
            .unwrap_or(false);
        if is_model {
            out.push(path);
        }
    }
}

/// Validate that a native `.jns` file is a detached MTP head for `main`.
/// Shared by the unified bundle validator, inspection and download scan so
/// all three reject a full model, a projector, or a head made for another
/// model's shape. The header and metadata checks mirror Janas's `fits()`.
pub(crate) fn validate_jns_head_pair(main: &Path, head: &Path) -> AppResult<()> {
    if !main.is_file() {
        return Err(AppError::message(format!(
            "The main .jns model does not exist: {}",
            main.display()
        )));
    }
    if !main
        .extension()
        .map(|ext| ext.eq_ignore_ascii_case("jns"))
        .unwrap_or(false)
    {
        return Err(AppError::message("Choose a .jns main model first."));
    }
    if !head.is_file() {
        return Err(AppError::message(format!(
            "The .jns MTP head does not exist: {}",
            head.display()
        )));
    }
    if !head
        .extension()
        .map(|ext| ext.eq_ignore_ascii_case("jns"))
        .unwrap_or(false)
    {
        return Err(AppError::message("The MTP head must be a native .jns file."));
    }
    if main == head {
        return Err(AppError::message(
            "The main model and the MTP head must be different files.",
        ));
    }
    let main_name = main
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_default();
    let main_size = fs::metadata(main).map(|meta| meta.len()).unwrap_or(0);
    let head_name = head
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_default();
    let head_size = fs::metadata(head).map(|meta| meta.len()).unwrap_or(0);
    let selected_main = JnsSibling {
        name: main_name.clone(),
        size_bytes: main_size,
    };
    if !is_detached_jns_head(&head_name, head_size, &[selected_main])
        || !head_relates_to_main(&head_name, &main_name, HeadKind::BlockHead)
    {
        return Err(AppError::message(
            "Choose the detached MTP head (.jns): a smaller file that belongs to this model.",
        ));
    }
    let main_info = crate::jns::read_info(main)?;
    let head_info = crate::jns::read_info(head)?;
    if head_info.is_vision_projector() {
        return Err(AppError::message(
            "The chosen .jns file is a vision projector, not an MTP head.",
        ));
    }
    if head_info.n_layer != 1 {
        return Err(AppError::message(format!(
            "The .jns MTP head must hold one MTP block, but {} has {} layers.",
            head_name, head_info.n_layer
        )));
    }
    let main_arch = main_info.architecture.as_deref().unwrap_or_default().trim();
    let head_arch = head_info.architecture.as_deref().unwrap_or_default().trim();
    if main_arch.is_empty() || head_arch.is_empty() || main_arch != head_arch {
        return Err(AppError::message(format!(
            "The .jns MTP head is for architecture {}, but the model is {}.",
            if head_arch.is_empty() { "unknown" } else { head_arch },
            if main_arch.is_empty() { "unknown" } else { main_arch }
        )));
    }
    if head_info.d_model != main_info.d_model {
        return Err(AppError::message(format!(
            "The .jns MTP head is {} wide, but the model is {}.",
            head_info.d_model, main_info.d_model
        )));
    }
    if head_info.n_expert != main_info.n_expert
        || head_info.n_expert_used != main_info.n_expert_used
    {
        return Err(AppError::message(format!(
            "The .jns MTP head has {} experts ({} used a token), but the model has {} ({} used).",
            head_info.n_expert,
            head_info.n_expert_used,
            main_info.n_expert,
            main_info.n_expert_used
        )));
    }
    if let (Some(main_tokens), Some(head_tokens)) =
        (main_info.token_count, head_info.token_count)
    {
        if main_tokens != 0 && head_tokens != 0 && main_tokens != head_tokens {
            return Err(AppError::message(format!(
                "The .jns MTP head was made for a vocabulary of {head_tokens}, but the model has {main_tokens}."
            )));
        }
    }
    for (key, main_value) in &main_info.hyperparams {
        if let Some(head_value) = head_info.hyperparams.get(key) {
            if head_value != main_value {
                let label = key.rsplit_once('.').map(|(_, suffix)| suffix).unwrap_or(key);
                return Err(AppError::message(format!(
                    "The .jns MTP head was made for a model with {label} {head_value}, but this model has {main_value}."
                )));
            }
        }
    }
    Ok(())
}

/// Remove a model's MTP sidecar and the saved MTP settings that point at it.
/// The engine must be restarted afterwards; a running process can still hold
/// the old file open. Called through the unified unpair command.
pub(crate) fn unpair_jns_mtp_snapshot(
    store: &SettingsStore,
    main_path: &str,
) -> AppResult<MtpUnpairResult> {
    let main = settings::expand_home(main_path.trim());
    if !main.is_file() {
        return Err(AppError::message(format!(
            "The main .jns model does not exist: {}",
            main.display()
        )));
    }
    if !main
        .extension()
        .map(|ext| ext.eq_ignore_ascii_case("jns"))
        .unwrap_or(false)
    {
        return Err(AppError::message("Choose the main .jns model first."));
    }

    let sidecar = crate::conversion_plan::sidecar_path(&main);
    let mut settings = store.get();
    let mut settings_cleared = false;
    // The global Janas mode belongs to the configured sidecar. Unpairing a
    // different model must only clear that model's bundle entry.
    let configured_sidecar = setting_matches_path(&settings.mtp_path, &sidecar);
    if configured_sidecar {
        settings.mtp_path.clear();
        settings_cleared = true;
    }
    if setting_matches_path(&settings.llama_mtp_path, &sidecar) {
        settings.llama_mtp_path.clear();
        settings.llama_mtp_mode = "off".into();
        settings_cleared = true;
    }
    for bundle in &mut settings.model_bundles {
        if setting_matches_path(&bundle.mtp_path, &sidecar) {
            bundle.mtp_path.clear();
            settings_cleared = true;
        }
    }
    if configured_sidecar {
        // Auto lets the next selected model find its own sidecar; only this
        // model's explicit path is removed.
        settings.mtp_mode = "auto".into();
        settings_cleared = true;
    }
    if settings_cleared {
        store.save(settings)?;
    }

    let mut warnings = Vec::new();
    let mut removed_sidecar = false;
    if sidecar.exists() {
        if sidecar.is_file() {
            if let Err(err) = fs::remove_file(&sidecar) {
                warnings.push(format!(
                    "MTP is off, but the sidecar was not removed: {err}"
                ));
            } else {
                removed_sidecar = true;
            }
        } else {
            warnings.push(format!(
                "The MTP sidecar is not a regular file: {}",
                sidecar.display()
            ));
        }
    }

    Ok(MtpUnpairResult {
        sidecar_path: sidecar.to_string_lossy().to_string(),
        removed_sidecar,
        settings_cleared,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts(
        architecture: &str,
        nextn: Option<u32>,
        block_count: Option<u32>,
        blocks: &[u32],
        nextn_tensors: bool,
    ) -> GgufFacts {
        GgufFacts {
            architecture: Some(architecture.into()),
            nextn_predict_layers: nextn,
            block_count,
            block_indices: blocks.to_vec(),
            nextn_tensors,
            ..GgufFacts::default()
        }
    }

    const TYPE_UINT32: u32 = 4;
    const TYPE_STRING: u32 = 8;

    fn push_key(bytes: &mut Vec<u8>, key: &str) {
        bytes.extend((key.len() as u64).to_le_bytes());
        bytes.extend(key.as_bytes());
    }

    fn push_string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend((value.len() as u64).to_le_bytes());
        bytes.extend(value.as_bytes());
    }

    fn push_string_kv(bytes: &mut Vec<u8>, key: &str, value: &str) {
        push_key(bytes, key);
        bytes.extend(TYPE_STRING.to_le_bytes());
        push_string(bytes, value);
    }

    fn push_u32_kv(bytes: &mut Vec<u8>, key: &str, value: u32) {
        push_key(bytes, key);
        bytes.extend(TYPE_UINT32.to_le_bytes());
        bytes.extend(value.to_le_bytes());
    }

    fn push_tensor(bytes: &mut Vec<u8>, name: &str, dims: &[u64], kind: u32) {
        push_key(bytes, name);
        bytes.extend((dims.len() as u32).to_le_bytes());
        for dim in dims {
            bytes.extend(dim.to_le_bytes());
        }
        bytes.extend(kind.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
    }

    fn write_block_head(path: &Path, architecture: &str, block: u32, block_count: u32) {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(3u64.to_le_bytes());
        push_string_kv(&mut bytes, "general.architecture", architecture);
        push_u32_kv(
            &mut bytes,
            &format!("{architecture}.nextn_predict_layers"),
            1,
        );
        push_u32_kv(
            &mut bytes,
            &format!("{architecture}.block_count"),
            block_count,
        );
        push_tensor(
            &mut bytes,
            &format!("blk.{block}.nextn.eh_proj.weight"),
            &[1],
            0,
        );
        fs::write(path, bytes).expect("write a block head");
    }

    fn write_gemma_assistant(path: &Path) {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        push_string_kv(&mut bytes, "general.architecture", "gemma4-assistant");
        fs::write(path, bytes).expect("write a Gemma assistant");
    }

    fn write_plain_gguf(path: &Path) {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        fs::write(path, bytes).expect("write a plain GGUF");
    }

    #[test]
    fn a_renamed_block_head_is_accepted_by_its_header() {
        let head = facts("qwen4exp", Some(1), Some(48), &[47], true);
        assert_eq!(classify(&head).unwrap(), HeadKind::BlockHead);
        // A sidecar that renumbers its only block to zero also passes.
        let renumbered = facts("qwen4exp", Some(1), Some(1), &[0], true);
        assert_eq!(classify(&renumbered).unwrap(), HeadKind::BlockHead);
    }

    #[test]
    fn a_full_model_is_refused_even_with_the_mtp_block_inside() {
        let blocks: Vec<u32> = (0..48).collect();
        let full = facts("qwen4exp", Some(1), Some(48), &blocks, true);
        let error = classify(&full).unwrap_err().to_string();
        assert!(error.contains("full model"), "{error}");
    }

    #[test]
    fn a_single_block_that_is_not_the_mtp_block_is_refused() {
        let wrong = facts("qwen4exp", Some(1), Some(48), &[3], true);
        let error = classify(&wrong).unwrap_err().to_string();
        assert!(error.contains("MTP block is block 47"), "{error}");

        let no_nextn = facts("qwen4exp", Some(1), Some(48), &[47], false);
        let error = classify(&no_nextn).unwrap_err().to_string();
        assert!(error.contains("no nextn tensors"), "{error}");
    }

    #[test]
    fn gemma_assistant_architecture_is_accepted() {
        let assistant = facts("gemma4-assistant", Some(4), Some(4), &[0, 1, 2, 3], false);
        assert_eq!(classify(&assistant).unwrap(), HeadKind::GemmaAssistant);
        let alternate = facts("gemma4_assistant", Some(4), Some(4), &[0, 1, 2, 3], false);
        assert_eq!(classify(&alternate).unwrap(), HeadKind::GemmaAssistant);
    }

    #[test]
    fn a_full_gemma_model_is_refused() {
        let blocks: Vec<u32> = (0..42).collect();
        let full = facts("gemma4", None, Some(42), &blocks, false);
        let error = classify(&full).unwrap_err().to_string();
        assert!(error.contains("full Gemma 4 model"), "{error}");

        let no_metadata = facts("gemma4", None, None, &[], false);
        let error = classify(&no_metadata).unwrap_err().to_string();
        assert!(error.contains("full Gemma 4 model"), "{error}");
    }

    #[test]
    fn adapters_and_unknown_files_are_refused() {
        let mut lora = facts("qwen4exp", Some(1), Some(48), &[47], true);
        lora.lora = true;
        assert!(classify(&lora).unwrap_err().to_string().contains("LoRA"));

        let unknown = facts("mysterymoe", None, None, &[], false);
        assert!(classify(&unknown).is_err());
    }

    #[test]
    fn scans_only_valid_detached_heads_beside_a_jns_model() {
        let root = std::env::temp_dir().join(format!(
            "mikrotitan-mtp-scan-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let repo = root.join("org/repo");
        let model_dir = repo.join("q4");
        let heads_dir = repo.join("heads");
        fs::create_dir_all(&model_dir).expect("create the model folder");
        fs::create_dir_all(&heads_dir).expect("create the heads folder");
        let main = model_dir.join("qwen4.jns");
        let mut main_spec = crate::jns::TestJns::new("qwen4exp", 1024, 2);
        main_spec.pad_bytes = 64 * 1024;
        main_spec.write(&main).expect("write the main model");
        write_block_head(&heads_dir.join("qwen4-mtp-z.gguf"), "qwen4exp", 40, 41);
        write_gemma_assistant(&repo.join("qwen4-assistant.gguf"));
        write_block_head(&repo.join("full.gguf"), "qwen4exp", 0, 41);
        write_plain_gguf(&repo.join("other.gguf"));
        let native_head = heads_dir.join("qwen4-mtp-q4k.jns");
        crate::jns::TestJns::new("qwen4exp", 1024, 1)
            .write(&native_head)
            .expect("write a native head");
        fs::write(
            model_dir.join(
                "Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q4_K_M.jns",
            ),
            b"native main",
        )
        .expect("write a main model whose name carries MTP");

        let inspection = inspect_jns_mtp_snapshot(
            &root,
            main.to_string_lossy().as_ref(),
            Some("org/repo"),
        )
        .expect("inspect the model repository");
        assert_eq!(inspection.heads.len(), 3);
        let names: Vec<&str> = inspection
            .heads
            .iter()
            .map(|head| head.file_name.as_str())
            .collect();
        assert_eq!(
            names,
            vec![
                "qwen4-assistant.gguf",
                "qwen4-mtp-q4k.jns",
                "qwen4-mtp-z.gguf"
            ]
        );
        assert_eq!(inspection.heads[0].kind, "gemma_assistant");
        assert_eq!(inspection.heads[1].kind, "jns");
        assert_eq!(inspection.heads[2].kind, "block");
        assert_eq!(
            inspection.sidecar,
            model_dir
                .join("qwen4-mtp.jns")
                .to_string_lossy()
                .to_string()
        );
        assert!(!inspection.sidecar_exists);

        fs::write(model_dir.join("qwen4-mtp.jns"), b"sidecar")
            .expect("write the sidecar");
        let inspection = inspect_jns_mtp_snapshot(
            &root,
            main.to_string_lossy().as_ref(),
            Some("org/repo"),
        )
        .expect("inspect the paired model");
        assert!(inspection.sidecar_exists);
        assert_eq!(inspection.heads.len(), 3);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn inspection_returns_only_heads_for_the_selected_main() {
        let root = std::env::temp_dir().join(format!(
            "mikrotitan-mtp-scope-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let repo = root.join("org/repo");
        fs::create_dir_all(&repo).expect("create the two-model repository");
        let first = repo.join("qwen4.jns");
        let second = repo.join("qwen8.jns");
        for (path, arch) in [(&first, "qwen4exp"), (&second, "qwen8exp")] {
            let mut spec = crate::jns::TestJns::new(arch, 1024, 2);
            spec.pad_bytes = 64 * 1024;
            spec.write(path).expect("write a main model");
        }
        crate::jns::TestJns::new("qwen4exp", 1024, 1)
            .write(&repo.join("qwen4-mtp-q4k.jns"))
            .expect("write the first native head");
        crate::jns::TestJns::new("qwen8exp", 1024, 1)
            .write(&repo.join("qwen8-mtp-q4k.jns"))
            .expect("write the second native head");
        write_block_head(&repo.join("qwen4-mtp-q4k.gguf"), "qwen4exp", 47, 48);
        write_block_head(&repo.join("qwen8-mtp-q4k.gguf"), "qwen8exp", 47, 48);

        let four = inspect_jns_mtp_snapshot(
            &root,
            first.to_string_lossy().as_ref(),
            Some("org/repo"),
        )
        .expect("inspect the first model");
        let four_names: Vec<&str> = four
            .heads
            .iter()
            .map(|head| head.file_name.as_str())
            .collect();
        assert_eq!(
            four_names,
            vec!["qwen4-mtp-q4k.gguf", "qwen4-mtp-q4k.jns"]
        );

        let eight = inspect_jns_mtp_snapshot(
            &root,
            second.to_string_lossy().as_ref(),
            Some("org/repo"),
        )
        .expect("inspect the second model");
        let eight_names: Vec<&str> = eight
            .heads
            .iter()
            .map(|head| head.file_name.as_str())
            .collect();
        assert_eq!(
            eight_names,
            vec!["qwen8-mtp-q4k.gguf", "qwen8-mtp-q4k.jns"]
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn validates_a_native_jns_head_against_the_main_header_and_metadata() {
        let dir = std::env::temp_dir().join(format!(
            "mikrotitan-mtp-validate-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create the pair folder");
        let main = dir.join("qwen4.jns");
        let head = dir.join("qwen4-mtp-q4k.jns");
        let hyperparams = vec![
            ("qwen4exp.block_count".to_string(), 2),
            ("qwen4exp.embedding_length".to_string(), 1024),
        ];
        let mut main_spec = crate::jns::TestJns::new("qwen4exp", 1024, 2);
        main_spec.pad_bytes = 64 * 1024;
        main_spec.token_count = Some(100);
        main_spec.hyperparams = hyperparams.clone();
        main_spec.write(&main).expect("write the main model");
        let mut head_spec = crate::jns::TestJns::new("qwen4exp", 1024, 1);
        head_spec.token_count = Some(100);
        head_spec.hyperparams = hyperparams;
        head_spec.write(&head).expect("write the native head");
        validate_jns_head_pair(&main, &head).expect("the matching head is accepted");

        let mistakes: [(&str, fn(&mut crate::jns::TestJns)); 6] = [
            ("architecture", |spec: &mut crate::jns::TestJns| {
                spec.architecture = "other".into();
            }),
            ("wide", |spec: &mut crate::jns::TestJns| {
                spec.d_model = 512;
            }),
            ("one MTP block", |spec: &mut crate::jns::TestJns| {
                spec.n_layer = 2;
            }),
            ("experts", |spec: &mut crate::jns::TestJns| {
                spec.n_expert = 2;
            }),
            ("vocabulary", |spec: &mut crate::jns::TestJns| {
                spec.token_count = Some(101);
            }),
            ("block_count", |spec: &mut crate::jns::TestJns| {
                spec.hyperparams = vec![("qwen4exp.block_count".into(), 3)];
            }),
        ];
        for (expected, change) in mistakes {
            let mut spec = crate::jns::TestJns::new("qwen4exp", 1024, 1);
            spec.token_count = Some(100);
            spec.hyperparams = vec![
                ("qwen4exp.block_count".into(), 2),
                ("qwen4exp.embedding_length".into(), 1024),
            ];
            change(&mut spec);
            spec.write(&head).expect("write the mismatched head");
            let error = validate_jns_head_pair(&main, &head)
                .expect_err("a mismatched head is refused")
                .to_string();
            assert!(error.contains(expected), "{expected}: {error}");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pairing_refuses_a_lookalike_full_model_named_mtp() {
        let dir = std::env::temp_dir().join(format!(
            "mikrotitan-mtp-pair-name-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create the pair folder");
        let main = dir.join("Qwen3.6-35B-A3B-Q4_K_M.jns");
        let lookalike = dir.join("Qwen3.6-35B-A3B-MTP-Q4_K_M.jns");
        crate::jns::TestJns::new("qwen36exp", 1024, 2)
            .write(&main)
            .expect("write the main model");
        crate::jns::TestJns::new("qwen36exp", 1024, 2)
            .write(&lookalike)
            .expect("write the lookalike main");
        assert!(is_mtp_jns_name("Qwen3.6-35B-A3B-MTP-Q4_K_M.jns"));

        let error = validate_jns_head_pair(&main, &lookalike)
            .expect_err("a full-size lookalike is refused")
            .to_string();
        assert!(error.contains("detached MTP head"), "{error}");
        assert!(!dir
            .join("Qwen3.6-35B-A3B-Q4_K_M-mtp.jns")
            .exists());
        let _ = fs::remove_dir_all(&dir);
    }

    fn sibling(name: &str, size_bytes: u64) -> JnsSibling {
        JnsSibling {
            name: name.into(),
            size_bytes,
        }
    }

    #[test]
    fn a_main_with_mtp_and_a_quant_stays_a_main() {
        let main = sibling("Qwen3.6-35B-A3B-MTP-Q4_K_M.jns", 1000);
        let plain = sibling("Qwen3.6-35B-A3B-Q4_K_M.jns", 1000);
        let larger = sibling("Qwen3.6-35B-A3B-Q8_0.jns", 1100);
        let siblings = [main.clone(), plain, larger];
        assert!(!is_detached_jns_head(
            &main.name,
            main.size_bytes,
            &siblings
        ));
        assert!(!is_detached_jns_head(
            &main.name,
            main.size_bytes,
            &[main.clone()]
        ));
    }

    #[test]
    fn a_real_head_is_much_smaller_than_its_related_main() {
        let main = sibling("qwen4.jns", 1000);
        let head = sibling("qwen4-mtp-q4k.jns", 10);
        assert!(is_detached_jns_head(
            &head.name,
            head.size_bytes,
            &[main.clone(), head.clone()]
        ));
        // A much larger unrelated file must not turn a lone model into a head.
        let unrelated = sibling("gemma-4.jns", 10_000);
        assert!(!is_detached_jns_head(
            &head.name,
            head.size_bytes,
            &[unrelated, head.clone()]
        ));
    }

    #[test]
    fn recognizes_downloaded_jns_heads_and_sidecars() {
        assert!(is_mtp_jns_name("qwen4-mtp.jns"));
        assert!(is_mtp_jns_name("qwen4-mtp-q4k.jns"));
        assert!(is_mtp_jns_name("qwen4_mtp_q4k.jns"));
        assert!(is_mtp_jns_name("mtp-qwen4.jns"));
        assert!(!is_mtp_jns_name("qwen4.jns"));
        // A full model can keep native MTP in its name and in its file.
        assert!(!is_mtp_jns_name(
            "Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q4_K_M.jns"
        ));
        assert!(!is_mtp_jns_name(
            "qwen4-Native-MTP-Preserved.jns"
        ));
        // This is a hint; the related-main check decides it is a main.
        assert!(is_mtp_jns_name("Qwen3.6-35B-A3B-MTP-Q4_K_M.jns"));
    }

    #[test]
    fn unpairing_removes_the_sidecar_and_turns_mtp_off() {
        let root = std::env::temp_dir().join(format!(
            "mikrotitan-mtp-unpair-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let store = SettingsStore::load(root.join("config"), root.join("data"), None)
            .expect("load settings");
        let models = root.join("models");
        fs::create_dir_all(&models).expect("create models folder");
        let main = models.join("qwen4.jns");
        let sidecar = models.join("qwen4-mtp.jns");
        fs::write(&main, b"main").expect("write main");
        fs::write(&sidecar, b"sidecar").expect("write sidecar");

        let mut settings = store.get();
        settings.mtp_mode = "file".into();
        settings.mtp_path = sidecar.to_string_lossy().to_string();
        let mut bundle = crate::companions::ModelBundle::default();
        bundle.id = "bundle".into();
        bundle.main_model_path = main.to_string_lossy().to_string();
        bundle.mtp_path = sidecar.to_string_lossy().to_string();
        settings.model_bundles = vec![bundle];
        store.save(settings).expect("save settings");

        let result = unpair_jns_mtp_snapshot(&store, main.to_string_lossy().as_ref())
            .expect("unpair the model");
        assert!(result.removed_sidecar);
        assert!(result.settings_cleared);
        assert!(!sidecar.exists());
        assert_eq!(result.sidecar_path, sidecar.to_string_lossy());
        let saved = store.get();
        assert_eq!(saved.mtp_mode, "auto");
        assert!(saved.mtp_path.is_empty());
        assert!(saved.model_bundles[0].mtp_path.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn unpairing_one_model_keeps_another_models_configured_sidecar() {
        let root = std::env::temp_dir().join(format!(
            "mikrotitan-mtp-unpair-scope-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let store = SettingsStore::load(root.join("config"), root.join("data"), None)
            .expect("load settings");
        let models = root.join("models");
        fs::create_dir_all(&models).expect("create models folder");
        let first = models.join("qwen4.jns");
        let second = models.join("qwen8.jns");
        let first_sidecar = models.join("qwen4-mtp.jns");
        let second_sidecar = models.join("qwen8-mtp.jns");
        fs::write(&first, b"first main").expect("write the first main");
        fs::write(&second, b"second main").expect("write the second main");
        fs::write(&first_sidecar, b"first sidecar").expect("write the first sidecar");
        fs::write(&second_sidecar, b"second sidecar").expect("write the second sidecar");

        let mut settings = store.get();
        settings.mtp_mode = "file".into();
        settings.mtp_path = second_sidecar.to_string_lossy().to_string();
        store.save(settings).expect("save settings");

        let result = unpair_jns_mtp_snapshot(&store, first.to_string_lossy().as_ref())
            .expect("unpair the first model");
        assert!(result.removed_sidecar);
        assert!(!result.settings_cleared);
        assert!(!first_sidecar.exists());
        assert!(second_sidecar.exists());
        let saved = store.get();
        assert_eq!(saved.mtp_mode, "file");
        assert_eq!(saved.mtp_path, second_sidecar.to_string_lossy());
        let _ = fs::remove_dir_all(&root);
    }
}
