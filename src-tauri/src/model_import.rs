//! Import models that already live in LM Studio or Ollama.
//!
//! The studio only scans its own models folder. This module discovers GGUF
//! files in the two most common local-model stores, groups split shards, maps
//! Ollama's content-addressed blob layers to readable filenames, and links or
//! copies the selected files into the configured models folder.
//!
//! Importing never overwrites a file. A hardlink is used when the source and
//! destination are on the same filesystem so a 40 GB model does not need a
//! second copy; otherwise the file is copied atomically through a `.part` file.

use std::{
    collections::{HashMap, HashSet},
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, State};

use crate::{
    error::{AppError, AppResult},
    settings::{expand_home, SettingsStore},
};

pub const MODEL_IMPORT_PROGRESS_EVENT: &str = "model-import://progress";
const MAX_CANDIDATES: usize = 200;
const MAX_SELECTED: usize = 50;
const COPY_BUFFER_BYTES: usize = 4 * 1024 * 1024;
const PROGRESS_STEP_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportableModel {
    pub id: String,
    pub source: String,
    pub name: String,
    /// The main file (or Ollama manifest) the candidate came from.
    pub source_path: String,
    pub size_bytes: u64,
    pub files: usize,
    pub split: bool,
    pub has_projector: bool,
    pub already_imported: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportScan {
    pub candidates: Vec<ImportableModel>,
    pub warnings: Vec<String>,
    pub sources: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportedModel {
    pub id: String,
    pub name: String,
    pub path: String,
    pub size_bytes: u64,
    pub source: String,
    /// "hardlink" or "copy".
    pub method: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportFailure {
    pub id: String,
    pub name: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportResult {
    pub imported: Vec<ImportedModel>,
    pub skipped: Vec<String>,
    pub failed: Vec<ImportFailure>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImportProgress {
    pub id: String,
    pub name: String,
    pub phase: String,
    pub file: String,
    pub current_bytes: u64,
    pub total_bytes: u64,
    pub percent: Option<f64>,
    pub message: String,
}

#[derive(Debug, Clone)]
struct ImportFile {
    source: PathBuf,
    destination: String,
    size: u64,
}

#[derive(Debug, Clone)]
struct Candidate {
    id: String,
    source: String,
    name: String,
    source_path: String,
    files: Vec<ImportFile>,
    size_bytes: u64,
    split: bool,
    has_projector: bool,
}

#[derive(Debug, Deserialize)]
struct OllamaManifest {
    #[serde(default)]
    layers: Vec<OllamaLayer>,
}

#[derive(Debug, Deserialize)]
struct OllamaLayer {
    #[serde(rename = "mediaType")]
    media_type: String,
    digest: String,
    #[serde(default)]
    size: u64,
}

#[tauri::command]
pub async fn scan_importable_models(
    store: State<'_, Arc<SettingsStore>>,
) -> Result<ImportScan, String> {
    let store = store.inner().clone();
    tauri::async_runtime::spawn_blocking(move || scan(&store))
        .await
        .map_err(|error| format!("The model import scan failed: {error}"))
}

#[tauri::command]
pub async fn import_local_models(
    app: AppHandle,
    store: State<'_, Arc<SettingsStore>>,
    ids: Vec<String>,
) -> AppResult<ImportResult> {
    let store = store.inner().clone();
    tauri::async_runtime::spawn_blocking(move || import_selected(&app, &store, &ids))
        .await
        .map_err(|error| AppError::message(format!("The model import task failed: {error}")))?
}

fn scan(store: &SettingsStore) -> ImportScan {
    let settings = store.get();
    let destination = expand_home(&settings.models_dir);
    let mut warnings = Vec::new();
    let mut found = Vec::new();
    let mut sources = Vec::new();

    let Some(home) = home_dir() else {
        return ImportScan {
            candidates: Vec::new(),
            warnings: vec!["Could not find the home folder to look for LM Studio and Ollama.".into()],
            sources,
        };
    };

    let mut roots = Vec::new();
    for root in [
        home.join(".lmstudio/models"),
        home.join(".cache/lm-studio/models"),
        home.join(".local/share/lm-studio/models"),
    ] {
        if root.is_dir() && !roots.contains(&root) {
            roots.push(root);
        }
    }
    for root in roots {
        if !sources.iter().any(|source| source == "LM Studio") {
            sources.push("LM Studio".into());
        }
        scan_lmstudio_root(&root, &destination, &mut found, &mut warnings);
    }

    let ollama = home.join(".ollama/models");
    if ollama.is_dir() {
        sources.push("Ollama".into());
        scan_ollama_root(&ollama, &destination, &mut found, &mut warnings);
    }

    let mut seen = HashSet::new();
    let mut models = Vec::new();
    for candidate in found {
        if seen.insert(candidate.id.clone()) {
            models.push(candidate);
        }
        if models.len() >= MAX_CANDIDATES {
            warnings.push(format!(
                "Only the first {MAX_CANDIDATES} importable models are shown."
            ));
            break;
        }
    }
    models.sort_by(|left, right| {
        left.source
            .cmp(&right.source)
            .then_with(|| left.name.to_lowercase().cmp(&right.name.to_lowercase()))
    });

    let models = models
        .into_iter()
        .map(|candidate| {
            let already_imported = candidate
                .files
                .first()
                .map(|file| destination.join(&file.destination).is_file())
                .unwrap_or(false);
            ImportableModel {
                id: candidate.id,
                source: candidate.source,
                name: candidate.name,
                source_path: candidate.source_path,
                size_bytes: candidate.size_bytes,
                files: candidate.files.len(),
                split: candidate.split,
                has_projector: candidate.has_projector,
                already_imported,
            }
        })
        .collect();

    ImportScan {
        candidates: models,
        warnings,
        sources,
    }
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}

fn scan_lmstudio_root(
    root: &Path,
    _destination: &Path,
    candidates: &mut Vec<Candidate>,
    warnings: &mut Vec<String>,
) {
    let mut gguf_files = Vec::new();
    walk_files(root, 0, 6, &mut gguf_files);
    if gguf_files.is_empty() {
        return;
    }

    let mut projectors: HashMap<PathBuf, Vec<PathBuf>> = HashMap::new();
    let mut models = Vec::new();
    for path in gguf_files {
        if is_projector(&path) {
            if let Some(parent) = path.parent() {
                projectors.entry(parent.to_path_buf()).or_default().push(path);
            }
        } else {
            models.push(path);
        }
    }

    let mut split_groups: HashMap<(PathBuf, String, u32), Vec<(u32, PathBuf)>> = HashMap::new();
    let mut singles = Vec::new();
    for path in models {
        if let Some((prefix, index, total)) = split_info(&path) {
            let parent = path.parent().unwrap_or(root).to_path_buf();
            split_groups
                .entry((parent, prefix, total))
                .or_default()
                .push((index, path));
        } else {
            singles.push(path);
        }
    }

    for path in singles {
        let Some(name) = path.file_stem().map(|stem| stem.to_string_lossy().to_string()) else {
            continue;
        };
        let base = sanitize_name(&name);
        let mut files = vec![ImportFile {
            destination: format!("{base}.gguf"),
            size: path.metadata().map(|meta| meta.len()).unwrap_or(0),
            source: path.clone(),
        }];
        if let Some(projector) = projector_for(&path, &projectors) {
            files.push(ImportFile {
                destination: format!("{base}-mmproj.gguf"),
                size: projector.metadata().map(|meta| meta.len()).unwrap_or(0),
                source: projector,
            });
        }
        candidates.push(make_candidate("lmstudio", &name, &path, files, false));
    }

    for ((_, prefix, total), mut shards) in split_groups {
        shards.sort_by_key(|(index, _)| *index);
        if shards.len() as u32 != total || shards.first().map(|(index, _)| *index) != Some(1) {
            warnings.push(format!(
                "Skipped split GGUF {prefix}: expected shards 1 through {total}, found {}.",
                shards.len()
            ));
            continue;
        }
        let base = sanitize_name(&prefix);
        let mut files = shards
            .iter()
            .map(|(index, path)| ImportFile {
                destination: format!(
                    "{base}-{index:05}-of-{total:05}.gguf"
                ),
                size: path.metadata().map(|meta| meta.len()).unwrap_or(0),
                source: path.clone(),
            })
            .collect::<Vec<_>>();
        let main = shards[0].1.clone();
        if let Some(projector) = projector_for(&main, &projectors) {
            files.push(ImportFile {
                destination: format!("{base}-mmproj.gguf"),
                size: projector.metadata().map(|meta| meta.len()).unwrap_or(0),
                source: projector,
            });
        }
        candidates.push(make_candidate("lmstudio", &prefix, &main, files, true));
    }
}

fn scan_ollama_root(
    root: &Path,
    _destination: &Path,
    candidates: &mut Vec<Candidate>,
    warnings: &mut Vec<String>,
) {
    let manifests = root.join("manifests");
    if !manifests.is_dir() {
        return;
    }
    let mut manifest_files = Vec::new();
    walk_manifest_files(&manifests, 0, 8, &mut manifest_files);
    for path in manifest_files {
        let raw = match fs::read_to_string(&path) {
            Ok(raw) => raw,
            Err(error) => {
                warnings.push(format!("Could not read Ollama manifest {}: {error}", path.display()));
                continue;
            }
        };
        let manifest: OllamaManifest = match serde_json::from_str(&raw) {
            Ok(manifest) => manifest,
            Err(error) => {
                warnings.push(format!(
                    "Skipped unreadable Ollama manifest {}: {error}",
                    path.display()
                ));
                continue;
            }
        };
        let model_layers: Vec<&OllamaLayer> = manifest
            .layers
            .iter()
            .filter(|layer| layer.media_type.to_ascii_lowercase().contains("image.model"))
            .collect();
        if model_layers.is_empty() {
            continue;
        }
        let mut files = Vec::new();
        let mut total = 0u64;
        let mut valid = true;
        for (index, layer) in model_layers.iter().enumerate() {
            let Some(blob) = blob_path(root, &layer.digest) else {
                warnings.push(format!(
                    "Ollama manifest {} references a missing or invalid blob {}.",
                    path.display(),
                    layer.digest
                ));
                valid = false;
                break;
            };
            if !is_gguf(&blob) {
                warnings.push(format!(
                    "Skipped Ollama model {}: its model layer is not a GGUF file.",
                    path.display()
                ));
                valid = false;
                break;
            }
            let size = layer
                .size
                .max(blob.metadata().map(|meta| meta.len()).unwrap_or(0));
            total = total.saturating_add(size);
            files.push(ImportFile {
                destination: if model_layers.len() == 1 {
                    String::new() // filled after the readable base name is known
                } else {
                    format!(
                        "__MODEL__-{:05}-of-{:05}.gguf",
                        index + 1,
                        model_layers.len()
                    )
                },
                size,
                source: blob,
            });
        }
        if !valid {
            continue;
        }

        let projector = manifest
            .layers
            .iter()
            .filter(|layer| layer.media_type.to_ascii_lowercase().contains("projector"))
            .find_map(|layer| blob_path(root, &layer.digest))
            .filter(|blob| is_gguf(blob));

        let (display, base) = ollama_name(&path, &manifests);
        for file in &mut files {
            if file.destination.is_empty() {
                file.destination = format!("{base}.gguf");
            } else {
                file.destination = file.destination.replace("__MODEL__", &base);
            }
        }
        let has_projector = projector.is_some();
        if let Some(projector) = projector {
            let size = projector.metadata().map(|meta| meta.len()).unwrap_or(0);
            total = total.saturating_add(size);
            files.push(ImportFile {
                destination: format!("{base}-mmproj.gguf"),
                size,
                source: projector,
            });
        }

        candidates.push(Candidate {
            id: format!("ollama:{display}"),
            source: "Ollama".into(),
            name: display,
            source_path: path.to_string_lossy().to_string(),
            files,
            size_bytes: total,
            split: model_layers.len() > 1,
            has_projector,
        });
    }
}

fn make_candidate(
    source: &str,
    name: &str,
    main: &Path,
    files: Vec<ImportFile>,
    split: bool,
) -> Candidate {
    Candidate {
        id: format!(
            "{source}:{}",
            main.to_string_lossy().to_string()
        ),
        source: if source == "lmstudio" {
            "LM Studio".into()
        } else {
            source.to_string()
        },
        name: name.to_string(),
        source_path: main.to_string_lossy().to_string(),
        size_bytes: files.iter().map(|file| file.size).sum(),
        has_projector: files
            .iter()
            .any(|file| file.destination.contains("mmproj")),
        files,
        split,
    }
}

fn projector_for(path: &Path, projectors: &HashMap<PathBuf, Vec<PathBuf>>) -> Option<PathBuf> {
    let parent = path.parent()?;
    projectors.get(parent)?.first().cloned()
}

fn is_projector(path: &Path) -> bool {
    path.file_name()
        .map(|name| {
            let name = name.to_string_lossy().to_ascii_lowercase();
            name.contains("mmproj") || name.contains("projector")
        })
        .unwrap_or(false)
}

fn split_info(path: &Path) -> Option<(String, u32, u32)> {
    let stem = path.file_stem()?.to_string_lossy();
    let lower = stem.to_ascii_lowercase();
    let (left, total) = lower.rsplit_once("-of-")?;
    let total = total.trim_start_matches('0').parse::<u32>().ok()?;
    let split_at = left.rfind('-')?;
    let index = left[split_at + 1..].trim_start_matches('0').parse::<u32>().ok()?;
    if index == 0 || total == 0 || index > total {
        return None;
    }
    Some((stem[..split_at].to_string(), index, total))
}

fn ollama_name(path: &Path, manifests: &Path) -> (String, String) {
    let relative = path.strip_prefix(manifests).unwrap_or(path);
    let mut parts = relative
        .components()
        .filter_map(|part| part.as_os_str().to_str().map(str::to_string))
        .collect::<Vec<_>>();
    if parts.first().map(|part| part.contains('.')).unwrap_or(false) {
        parts.remove(0);
    }
    if parts.first().map(|part| part == "library").unwrap_or(false) {
        parts.remove(0);
    }
    let tag = parts.pop().unwrap_or_else(|| "latest".into());
    let model = parts.pop().unwrap_or_else(|| "model".into());
    let display = if tag.eq_ignore_ascii_case("latest") {
        model.clone()
    } else {
        format!("{model}:{tag}")
    };
    let base = sanitize_name(&format!("{model}-{tag}"));
    (display, base)
}

fn blob_path(root: &Path, digest: &str) -> Option<PathBuf> {
    let hex = digest.trim().strip_prefix("sha256:")?;
    if hex.len() != 64 || !hex.chars().all(|character| character.is_ascii_hexdigit()) {
        return None;
    }
    let path = root.join("blobs").join(format!("sha256-{hex}"));
    path.is_file().then_some(path)
}

fn is_gguf(path: &Path) -> bool {
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(_) => return false,
    };
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic).is_ok() && &magic == b"GGUF"
}

fn sanitize_name(raw: &str) -> String {
    let raw = raw
        .strip_suffix(".gguf")
        .or_else(|| raw.strip_suffix(".GGUF"))
        .unwrap_or(raw);
    let mut output = String::new();
    for character in raw.chars() {
        if character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.') {
            output.push(character);
        } else if character.is_whitespace()
            || matches!(character, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|')
        {
            output.push('-');
        }
    }
    while output.contains("--") {
        output = output.replace("--", "-");
    }
    let output = output
        .trim_matches(|character| character == '-' || character == '.')
        .chars()
        .take(100)
        .collect::<String>();
    let output = if output.is_empty() {
        "model".into()
    } else {
        output
    };
    if is_reserved_name(&output) {
        format!("model-{output}")
    } else {
        output
    }
}

fn is_reserved_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    matches!(
        upper.as_str(),
        "CON" | "PRN" | "AUX" | "NUL"
    ) || (upper.len() == 4
        && (upper.starts_with("COM") || upper.starts_with("LPT"))
        && upper.as_bytes()[3].is_ascii_digit())
}

fn walk_files(root: &Path, depth: usize, max_depth: usize, out: &mut Vec<PathBuf>) {
    if depth > max_depth || out.len() >= MAX_CANDIDATES * 4 {
        return;
    }
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(metadata) = fs::symlink_metadata(&path) else {
            continue;
        };
        if metadata.file_type().is_symlink() {
            continue;
        }
        if metadata.is_dir() {
            walk_files(&path, depth + 1, max_depth, out);
        } else if path
            .extension()
            .map(|extension| extension.eq_ignore_ascii_case("gguf"))
            .unwrap_or(false)
        {
            out.push(path);
        }
    }
}

fn walk_manifest_files(root: &Path, depth: usize, max_depth: usize, out: &mut Vec<PathBuf>) {
    if depth > max_depth || out.len() >= MAX_CANDIDATES * 4 {
        return;
    }
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(metadata) = fs::symlink_metadata(&path) else {
            continue;
        };
        if metadata.file_type().is_symlink() {
            continue;
        }
        if metadata.is_dir() {
            walk_manifest_files(&path, depth + 1, max_depth, out);
        } else {
            out.push(path);
        }
    }
}

fn import_selected(app: &AppHandle, store: &SettingsStore, ids: &[String]) -> AppResult<ImportResult> {
    let settings = store.get();
    if settings.models_dir.trim().is_empty() {
        return Err(AppError::message(
            "Set a models folder in Settings before importing models.",
        ));
    }
    if ids.len() > MAX_SELECTED {
        return Err(AppError::message(format!(
            "Select at most {MAX_SELECTED} models at once."
        )));
    }
    let destination_root = expand_home(&settings.models_dir);
    fs::create_dir_all(&destination_root)?;
    let destination_root = destination_root.canonicalize().map_err(|error| {
        AppError::message(format!("Could not open the models folder: {error}"))
    })?;

    let candidates: HashMap<String, Candidate> = candidates_by_id(store);
    let mut imported = Vec::new();
    let mut skipped = Vec::new();
    let mut failed = Vec::new();
    let mut seen = HashSet::new();

    for id in ids {
        if !seen.insert(id.clone()) {
            continue;
        }
        let Some(candidate) = candidates.get(id) else {
            failed.push(ImportFailure {
                id: id.clone(),
                name: id.clone(),
                message: "This model was not found by the import scan. Rescan and try again.".into(),
            });
            continue;
        };
        let Some(main_file) = candidate.files.first() else {
            failed.push(ImportFailure {
                id: id.clone(),
                name: candidate.name.clone(),
                message: "The candidate has no importable files.".into(),
            });
            continue;
        };
        if destination_root.join(&main_file.destination).is_file() {
            skipped.push(candidate.name.clone());
            continue;
        }

        let total_bytes = candidate.size_bytes;
        let mut current_bytes = 0u64;
        let mut created = Vec::new();
        let mut method = "hardlink".to_string();
        let mut failure = None;
        for file in &candidate.files {
            let destination = destination_root.join(&file.destination);
            if destination.exists() {
                failure = Some(format!(
                    "{} already exists in the models folder.",
                    file.destination
                ));
                break;
            }
            emit_progress(
                app,
                &candidate.id,
                &candidate.name,
                "importing",
                &file.destination,
                current_bytes,
                total_bytes,
                &format!("Importing {}", file.destination),
            );
            match link_or_copy(
                app,
                &candidate.id,
                &candidate.name,
                file,
                &destination,
                current_bytes,
                total_bytes,
            ) {
                Ok(used_copy) => {
                    if used_copy {
                        method = "copy".into();
                    }
                    created.push(destination);
                    current_bytes = current_bytes.saturating_add(file.size);
                }
                Err(error) => {
                    failure = Some(error);
                    break;
                }
            }
        }

        if let Some(error) = failure {
            for path in created {
                let _ = fs::remove_file(path);
            }
            failed.push(ImportFailure {
                id: candidate.id.clone(),
                name: candidate.name.clone(),
                message: error,
            });
            continue;
        }

        emit_progress(
            app,
            &candidate.id,
            &candidate.name,
            "done",
            &main_file.destination,
            total_bytes,
            total_bytes,
            &format!("Imported {}", candidate.name),
        );
        imported.push(ImportedModel {
            id: candidate.id.clone(),
            name: candidate.name.clone(),
            path: destination_root
                .join(&main_file.destination)
                .to_string_lossy()
                .to_string(),
            size_bytes: total_bytes,
            source: candidate.source.clone(),
            method,
        });
    }

    Ok(ImportResult {
        imported,
        skipped,
        failed,
    })
}

fn candidates_by_id(store: &SettingsStore) -> HashMap<String, Candidate> {
    let settings = store.get();
    let destination = expand_home(&settings.models_dir);
    let mut warnings = Vec::new();
    let mut candidates = Vec::new();
    let Some(home) = home_dir() else {
        return HashMap::new();
    };
    for root in [
        home.join(".lmstudio/models"),
        home.join(".cache/lm-studio/models"),
        home.join(".local/share/lm-studio/models"),
    ] {
        if root.is_dir() {
            scan_lmstudio_root(&root, &destination, &mut candidates, &mut warnings);
        }
    }
    let ollama = home.join(".ollama/models");
    if ollama.is_dir() {
        scan_ollama_root(&ollama, &destination, &mut candidates, &mut warnings);
    }
    candidates
        .into_iter()
        .map(|candidate| (candidate.id.clone(), candidate))
        .collect()
}

fn link_or_copy(
    app: &AppHandle,
    id: &str,
    name: &str,
    file: &ImportFile,
    destination: &Path,
    current_bytes: u64,
    total_bytes: u64,
) -> Result<bool, String> {
    let used_copy = transfer_file(&file.source, destination, |copied| {
        emit_progress(
            app,
            id,
            name,
            "importing",
            &file.destination,
            current_bytes.saturating_add(copied),
            total_bytes,
            &format!("Copying {}", file.destination),
        );
    })?;
    emit_progress(
        app,
        id,
        name,
        "importing",
        &file.destination,
        current_bytes.saturating_add(file.size),
        total_bytes,
        &format!(
            "{} {}",
            if used_copy { "Copied" } else { "Linked" },
            file.destination
        ),
    );
    Ok(used_copy)
}

/// Move one file into place without ever replacing an existing destination.
/// Same-filesystem imports are hardlinks (no second copy); otherwise the data
/// is streamed into a `.part` sibling and published with an atomic hardlink,
/// falling back to rename only on filesystems that do not support links.
fn transfer_file<F: FnMut(u64)>(
    source: &Path,
    destination: &Path,
    mut on_copied: F,
) -> Result<bool, String> {
    let metadata = fs::symlink_metadata(source)
        .map_err(|error| format!("Could not read {}: {error}", source.display()))?;
    if metadata.file_type().is_symlink() {
        return Err(format!("Refusing to import a symlink: {}.", source.display()));
    }
    if !metadata.is_file() {
        return Err(format!("{} is not a file.", source.display()));
    }
    if destination.exists() {
        return Err(format!("{} already exists.", destination.display()));
    }
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("Could not create {}: {error}", parent.display()))?;
    }
    if fs::hard_link(source, destination).is_ok() {
        return Ok(false);
    }
    if destination.exists() {
        return Err(format!("{} already exists.", destination.display()));
    }

    let file_name = destination
        .file_name()
        .map(|value| value.to_string_lossy().to_string())
        .unwrap_or_else(|| "model.gguf".into());
    let temporary = destination.with_file_name(format!(
        ".{file_name}.part-{}-{}",
        std::process::id(),
        crate::util::now_ms()
    ));
    let result = (|| -> Result<(), String> {
        let mut input = File::open(source)
            .map_err(|error| format!("Could not open {}: {error}", source.display()))?;
        let mut output = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
            .map_err(|error| format!("Could not create {}: {error}", temporary.display()))?;
        let mut buffer = vec![0u8; COPY_BUFFER_BYTES];
        let mut copied = 0u64;
        loop {
            let read = input
                .read(&mut buffer)
                .map_err(|error| format!("Could not read {}: {error}", source.display()))?;
            if read == 0 {
                break;
            }
            output
                .write_all(&buffer[..read])
                .map_err(|error| format!("Could not write {}: {error}", temporary.display()))?;
            copied = copied.saturating_add(read as u64);
            if copied % PROGRESS_STEP_BYTES < read as u64 {
                on_copied(copied);
            }
        }
        output
            .sync_all()
            .map_err(|error| format!("Could not flush {}: {error}", temporary.display()))?;
        drop(output);
        // Publishing with a hardlink is a no-clobber operation: it fails if
        // another process created the destination in the meantime.
        if fs::hard_link(&temporary, destination).is_err() {
            if destination.exists() {
                return Err(format!("{} already exists.", destination.display()));
            }
            // Filesystems without hardlinks (some removable media) still get a
            // best-effort atomic rename after the no-clobber check above.
            fs::rename(&temporary, destination)
                .map_err(|error| format!("Could not finish {}: {error}", destination.display()))?;
            return Ok(());
        }
        let _ = fs::remove_file(&temporary);
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result.map(|_| true)
}

fn emit_progress(
    app: &AppHandle,
    id: &str,
    name: &str,
    phase: &str,
    file: &str,
    current_bytes: u64,
    total_bytes: u64,
    message: &str,
) {
    let percent = (total_bytes > 0)
        .then(|| (current_bytes.min(total_bytes) as f64 / total_bytes as f64) * 100.0);
    let _ = app.emit(
        MODEL_IMPORT_PROGRESS_EVENT,
        ImportProgress {
            id: id.to_string(),
            name: name.to_string(),
            phase: phase.to_string(),
            file: file.to_string(),
            current_bytes,
            total_bytes,
            percent,
            message: message.to_string(),
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(label: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "mikrotitan-import-{label}-{}-{}",
            std::process::id(),
            crate::util::now_ms()
        ));
        fs::create_dir_all(&root).expect("temp root");
        root
    }

    #[test]
    fn sanitizes_names_without_leaving_the_models_folder() {
        assert_eq!(sanitize_name("Qwen/Qwen2.5 7B:Q4"), "Qwen-Qwen2.5-7B-Q4");
        assert_eq!(sanitize_name(".."), "model");
        assert_eq!(sanitize_name("CON"), "model-CON");
    }

    #[test]
    fn recognises_split_suffixes() {
        assert_eq!(
            split_info(Path::new("model-00001-of-00003.gguf")),
            Some(("model".into(), 1, 3))
        );
        assert_eq!(split_info(Path::new("model.gguf")), None);
    }

    #[test]
    fn scans_lmstudio_ggufs_and_their_projector() {
        let root = temp_root("lmstudio");
        let nested = root.join("Qwen2.5-7B");
        fs::create_dir_all(&nested).expect("nested");
        fs::write(nested.join("Qwen2.5-7B-Q4_K_M.gguf"), b"GGUF").expect("model");
        fs::write(nested.join("mmproj-Qwen2.5-f16.gguf"), b"GGUF").expect("projector");
        let destination = root.join("imported");
        fs::create_dir_all(&destination).expect("destination");
        let mut candidates = Vec::new();
        let mut warnings = Vec::new();
        scan_lmstudio_root(&root, &destination, &mut candidates, &mut warnings);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].name, "Qwen2.5-7B-Q4_K_M");
        assert_eq!(candidates[0].files.len(), 2);
        assert!(candidates[0]
            .files
            .iter()
            .any(|file| file.destination.ends_with("-mmproj.gguf")));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn groups_split_lmstudio_shards_and_keeps_the_projector() {
        let root = temp_root("lmstudio-split");
        fs::write(root.join("Qwen-00001-of-00002.gguf"), b"GGUF1").expect("shard 1");
        fs::write(root.join("Qwen-00002-of-00002.gguf"), b"GGUF2").expect("shard 2");
        fs::write(root.join("mmproj-Qwen-f16.gguf"), b"GGUF3").expect("projector");
        let destination = root.join("imported");
        fs::create_dir_all(&destination).expect("destination");
        let mut candidates = Vec::new();
        let mut warnings = Vec::new();
        scan_lmstudio_root(&root, &destination, &mut candidates, &mut warnings);
        assert_eq!(candidates.len(), 1);
        assert!(candidates[0].split);
        assert_eq!(candidates[0].files.len(), 3);
        let destinations = candidates[0]
            .files
            .iter()
            .map(|file| file.destination.as_str())
            .collect::<Vec<_>>();
        assert!(destinations.contains(&"Qwen-00001-of-00002.gguf"));
        assert!(destinations.contains(&"Qwen-00002-of-00002.gguf"));
        assert!(destinations.contains(&"Qwen-mmproj.gguf"));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn reads_ollama_manifest_layers_and_names_the_blob() {
        let root = temp_root("ollama");
        let manifest_dir = root.join("manifests/registry.ollama.ai/library/qwen2.5");
        fs::create_dir_all(&manifest_dir).expect("manifest dir");
        let blob_dir = root.join("blobs");
        fs::create_dir_all(&blob_dir).expect("blob dir");
        let digest = "a".repeat(64);
        fs::write(blob_dir.join(format!("sha256-{digest}")), b"GGUFmodel").expect("blob");
        fs::write(
            manifest_dir.join("7b"),
            serde_json::json!({
                "layers": [{
                    "mediaType": "application/vnd.ollama.image.model",
                    "digest": format!("sha256:{digest}"),
                    "size": 9
                }]
            })
            .to_string(),
        )
        .expect("manifest");
        let destination = root.join("imported");
        fs::create_dir_all(&destination).expect("destination");
        let mut candidates = Vec::new();
        let mut warnings = Vec::new();
        scan_ollama_root(&root, &destination, &mut candidates, &mut warnings);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].name, "qwen2.5:7b");
        assert_eq!(candidates[0].files[0].destination, "qwen2.5-7b.gguf");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn transfer_refuses_to_replace_an_existing_destination() {
        let root = temp_root("copy");
        let source = root.join("source.gguf");
        let destination = root.join("destination.gguf");
        fs::write(&source, b"GGUFpayload").expect("source");
        fs::write(&destination, b"existing").expect("destination");
        let result = transfer_file(&source, &destination, |_| {});
        assert!(result.is_err());
        assert_eq!(fs::read(&destination).expect("destination"), b"existing");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn transfer_links_a_new_file_without_copying_its_payload() {
        let root = temp_root("link");
        let source = root.join("source.gguf");
        let destination = root.join("destination.gguf");
        fs::write(&source, b"GGUFpayload").expect("source");
        let copied = transfer_file(&source, &destination, |_| {}).expect("transfer");
        assert!(!copied);
        assert_eq!(fs::read(&destination).expect("destination"), b"GGUFpayload");
        let _ = fs::remove_dir_all(root);
    }
}
