//! Local, zero-network codebase symbol indexing with tree-sitter.
//!
//! The index is a flat per-file list of definitions (functions, methods,
//! structs, classes, enums, traits, interfaces, type aliases, constants and
//! modules) with 1-based line spans, a single-line declaration signature and a
//! short doc comment. It lives in memory keyed by canonical workspace root and
//! is persisted as gzip JSON under `<app_local_data_dir>/symbol-cache/`.
//!
//! Persistence uses a unique temporary name followed by a rename, like the
//! knowledge vault and chat store, so a crash or full disk never leaves a
//! half-written cache. Re-indexing reuses the SHA-256 of each unchanged file
//! and skips parsing it, and `reindex_single_file` refreshes one path after an
//! agent edit without walking the tree.
//!
//! Path handling reuses `agent::prepare_workspace`/`agent::sandbox_path` and
//! the studio's ignore list (`system::IGNORED_DIRS`). Symlinks are never
//! followed while walking, and an explicit single-file refresh rejects any
//! symlink that resolves outside the pinned workspace.
//!
//! Each indexed workspace can also have a debounced native filesystem watcher.
//! It refreshes only the source files named by change events, reusing their
//! SHA-256 so unchanged content is never parsed; a directory-level change runs
//! the normal incremental pass.

use std::{
    collections::{HashMap, HashSet},
    ffi::OsString,
    fs,
    io::{Read, Write},
    path::{Component, Path, PathBuf},
    sync::{
        mpsc::{self, Receiver, RecvTimeoutError},
        Arc, Mutex, Weak,
    },
    thread,
    time::{Duration, UNIX_EPOCH},
};

use flate2::{read::GzDecoder, write::GzEncoder, Compression};
use notify::Watcher as _;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tree_sitter::{Language, Node, Parser, Query, QueryCursor, StreamingIterator};

use crate::{
    error::{AppError, AppResult},
    util::now_ms,
};

pub const SCHEMA_VERSION: u32 = 1;
/// Conservative characters-per-token ratio shared with the vault and the
/// composer's context estimate.
pub const CHARS_PER_TOKEN: usize = 3;
pub const MAX_SOURCE_FILE_BYTES: u64 = 2 * 1024 * 1024;
pub const MAX_INDEXED_FILES: usize = 20_000;
pub const DEFAULT_SEARCH_LIMIT: usize = 50;
pub const MAX_SEARCH_LIMIT: usize = 200;
pub const DEFAULT_REPO_MAP_TOKENS: usize = 800;
pub const MAX_REPO_MAP_TOKENS: usize = 4_000;

pub const PROGRESS_EVENT: &str = "symbols://index-progress";

// ---------------------------------------------------------------------------
// Data model
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SymbolKind {
    Function,
    Method,
    Struct,
    Class,
    Enum,
    Trait,
    Interface,
    TypeAlias,
    Constant,
    Module,
}

impl SymbolKind {
    pub fn as_str(self) -> &'static str {
        match self {
            SymbolKind::Function => "function",
            SymbolKind::Method => "method",
            SymbolKind::Struct => "struct",
            SymbolKind::Class => "class",
            SymbolKind::Enum => "enum",
            SymbolKind::Trait => "trait",
            SymbolKind::Interface => "interface",
            SymbolKind::TypeAlias => "type_alias",
            SymbolKind::Constant => "constant",
            SymbolKind::Module => "module",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        let normalized = raw
            .trim()
            .to_ascii_lowercase()
            .replace(['-', ' '], "_");
        match normalized.as_str() {
            "function" | "func" | "fn" => Some(SymbolKind::Function),
            "method" => Some(SymbolKind::Method),
            "struct" => Some(SymbolKind::Struct),
            "class" => Some(SymbolKind::Class),
            "enum" => Some(SymbolKind::Enum),
            "trait" => Some(SymbolKind::Trait),
            "interface" => Some(SymbolKind::Interface),
            "type_alias" | "typealias" | "type" => Some(SymbolKind::TypeAlias),
            "constant" | "const" | "static" | "variable" => Some(SymbolKind::Constant),
            "module" | "mod" | "namespace" => Some(SymbolKind::Module),
            _ => None,
        }
    }

    pub fn all_names() -> &'static str {
        "function, method, struct, class, enum, trait, interface, type_alias, constant, module"
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SymbolEntry {
    pub name: String,
    pub qualified_name: String,
    pub kind: SymbolKind,
    /// Workspace-relative path with forward slashes.
    pub file_path: String,
    /// 1-based first line of the definition.
    pub start_line: usize,
    /// 1-based last line of the definition.
    pub end_line: usize,
    /// Single-line normalized declaration header (never the body).
    pub signature: String,
    /// First one or two lines of the preceding doc comment, when present.
    pub doc_comment: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceSymbolIndex {
    pub workspace_root: PathBuf,
    /// Relative path -> (modified time in ms, SHA-256 hex).
    pub file_hashes: HashMap<PathBuf, (u64, String)>,
    /// Forward-slash relative path -> ordered definitions.
    pub symbols_by_file: HashMap<String, Vec<SymbolEntry>>,
    pub last_indexed_ms: u64,
}

impl WorkspaceSymbolIndex {
    fn new(workspace_root: PathBuf) -> Self {
        Self {
            workspace_root,
            file_hashes: HashMap::new(),
            symbols_by_file: HashMap::new(),
            last_indexed_ms: 0,
        }
    }

    pub fn symbol_count(&self) -> usize {
        self.symbols_by_file.values().map(Vec::len).sum()
    }

    pub fn search_symbols(
        &self,
        query: &str,
        kind_filter: Option<SymbolKind>,
        limit: usize,
    ) -> Vec<SymbolEntry> {
        let limit = limit.clamp(1, MAX_SEARCH_LIMIT);
        let needle = query.trim();
        let mut scored: Vec<(u8, usize, &SymbolEntry)> = Vec::new();
        for entry in self.symbols_by_file.values().flatten() {
            if kind_filter.is_some_and(|kind| kind != entry.kind) {
                continue;
            }
            let Some(rank) = match_rank(needle, entry) else {
                continue;
            };
            scored.push((rank, entry.name.chars().count(), entry));
        }
        scored.sort_by(|left, right| {
            left.0
                .cmp(&right.0)
                .then_with(|| left.1.cmp(&right.1))
                .then_with(|| left.2.file_path.cmp(&right.2.file_path))
                .then_with(|| left.2.start_line.cmp(&right.2.start_line))
                .then_with(|| left.2.name.cmp(&right.2.name))
        });
        scored
            .into_iter()
            .take(limit)
            .map(|(_, _, entry)| entry.clone())
            .collect()
    }

    pub fn get_file_outline(&self, rel_path: &str) -> Vec<SymbolEntry> {
        let key = normalize_relative(rel_path).unwrap_or_else(|| rel_path.trim().to_string());
        let mut entries = self
            .symbols_by_file
            .get(&key)
            .cloned()
            .unwrap_or_default();
        entries.sort_by(|left, right| {
            left.start_line
                .cmp(&right.start_line)
                .then_with(|| left.end_line.cmp(&right.end_line))
                .then_with(|| left.name.cmp(&right.name))
        });
        entries
    }

    pub fn get_repo_map(&self, max_tokens: usize) -> String {
        let max_tokens = max_tokens.min(MAX_REPO_MAP_TOKENS);
        let budget_chars = max_tokens.saturating_mul(CHARS_PER_TOKEN);

        // Rank files by exported symbol count, then total symbol count, then
        // path so the map is deterministic across runs.
        let mut files: Vec<(&String, &Vec<SymbolEntry>)> =
            self.symbols_by_file.iter().filter(|(_, list)| !list.is_empty()).collect();
        files.sort_by(|(left_path, left_symbols), (right_path, right_symbols)| {
            let left_exported = left_symbols.iter().filter(|symbol| is_exported(symbol)).count();
            let right_exported = right_symbols.iter().filter(|symbol| is_exported(symbol)).count();
            right_exported
                .cmp(&left_exported)
                .then_with(|| right_symbols.len().cmp(&left_symbols.len()))
                .then_with(|| left_path.cmp(right_path))
        });

        let mut output = String::new();
        let mut used_chars = 0usize;
        'files: for (path, symbols) in files {
            let header = if output.is_empty() {
                path.to_string()
            } else {
                format!("\n{path}")
            };
            let header_chars = header.chars().count();
            if used_chars + header_chars > budget_chars {
                break;
            }
            // Prefer public/exported definitions; fall back to all definitions
            // for files that export none.
            let mut key: Vec<&SymbolEntry> = symbols
                .iter()
                .filter(|symbol| is_exported(symbol))
                .collect();
            if key.is_empty() {
                key = symbols.iter().collect();
            }
            key.sort_by(|left, right| {
                kind_priority(left.kind)
                    .cmp(&kind_priority(right.kind))
                    .then_with(|| left.start_line.cmp(&right.start_line))
                    .then_with(|| left.name.cmp(&right.name))
            });
            key.truncate(12);

            // Only write the file header when at least one entry fits.
            let mut file_lines = String::new();
            let mut file_symbols = 0usize;
            for symbol in key {
                let line = format!(
                    "\n  {} {} L{}-{}",
                    symbol.kind.as_str(),
                    symbol.qualified_name,
                    symbol.start_line,
                    symbol.end_line
                );
                let line_chars = line.chars().count();
                if used_chars + header_chars + file_lines.chars().count() + line_chars
                    > budget_chars
                {
                    break;
                }
                file_lines.push_str(&line);
                file_symbols += 1;
            }
            if file_symbols == 0 {
                // No symbol fits; stop adding further files too.
                break 'files;
            }
            output.push_str(&header);
            output.push_str(&file_lines);
            used_chars += header_chars + file_lines.chars().count();
        }
        output
    }
}

fn kind_priority(kind: SymbolKind) -> u8 {
    match kind {
        SymbolKind::Struct | SymbolKind::Class | SymbolKind::Interface | SymbolKind::Trait => 0,
        SymbolKind::Enum | SymbolKind::TypeAlias => 1,
        SymbolKind::Module => 2,
        SymbolKind::Function => 3,
        SymbolKind::Method => 4,
        SymbolKind::Constant => 5,
    }
}

fn is_exported(symbol: &SymbolEntry) -> bool {
    let signature = symbol.signature.trim_start();
    let name = symbol.name.as_str();
    let path = symbol.file_path.to_ascii_lowercase();
    if path.ends_with(".rs") {
        return signature.starts_with("pub ") || signature.starts_with("pub(");
    }
    if path.ends_with(".ts")
        || path.ends_with(".tsx")
        || path.ends_with(".js")
        || path.ends_with(".jsx")
    {
        return signature.starts_with("export ");
    }
    if path.ends_with(".py") {
        return !name.starts_with('_');
    }
    if path.ends_with(".go") {
        return name.chars().next().is_some_and(char::is_uppercase);
    }
    if [".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh"]
        .iter()
        .any(|suffix| path.ends_with(suffix))
    {
        return !signature.starts_with("static ");
    }
    true
}

#[derive(Debug, Clone, Serialize)]
pub struct SymbolIndexStats {
    pub workspace_root: String,
    pub files_total: usize,
    /// Files parsed during this index pass (new, modified, or forced).
    pub files_indexed: usize,
    /// Files whose SHA-256 matched the cached entry, so parsing was skipped.
    pub files_unchanged: usize,
    /// Cached files that disappeared from disk.
    pub files_removed: usize,
    pub symbol_count: usize,
    pub elapsed_ms: u64,
    /// True when the index was served from the on-disk cache.
    pub from_cache: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymbolIndexProgress {
    pub workspace_root: String,
    pub indexed_files: usize,
    pub total_files: usize,
    pub symbol_count: usize,
    /// scanning | indexing | writing | done
    pub phase: String,
}

// ---------------------------------------------------------------------------
// Persistent cache
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedIndex {
    schema_version: u32,
    index: WorkspaceSymbolIndex,
}

fn cache_file_name(workspace_root: &Path) -> String {
    format!(
        "{}.json.gz",
        sha256_hex(workspace_root.to_string_lossy().as_bytes())
    )
}

type ProgressSink = Arc<dyn Fn(SymbolIndexProgress) + Send + Sync>;

struct WatcherHandle {
    _watcher: notify::RecommendedWatcher,
    _worker: thread::JoinHandle<()>,
}

pub struct SymbolIndexStore {
    cache_dir: PathBuf,
    indexes: Mutex<HashMap<PathBuf, WorkspaceSymbolIndex>>,
    /// Per-workspace serialization for index passes so a slow full walk
    /// cannot overwrite a newer single-file refresh (or vice versa).
    locks: Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>,
    /// Optional event sink for background refreshes (wired to Tauri in main).
    progress_sink: Option<ProgressSink>,
    /// One native filesystem watcher per canonical workspace root.
    watchers: Mutex<HashMap<PathBuf, WatcherHandle>>,
}

impl SymbolIndexStore {
    pub fn new(cache_dir: PathBuf) -> Self {
        Self {
            cache_dir,
            indexes: Mutex::new(HashMap::new()),
            locks: Mutex::new(HashMap::new()),
            progress_sink: None,
            watchers: Mutex::new(HashMap::new()),
        }
    }

    /// Attach the event sink used by background watcher refreshes.
    pub fn with_progress_sink<F>(mut self, sink: F) -> Self
    where
        F: Fn(SymbolIndexProgress) + Send + Sync + 'static,
    {
        self.progress_sink = Some(Arc::new(sink));
        self
    }

    fn workspace_lock(&self, root: &Path) -> Arc<Mutex<()>> {
        if let Ok(mut locks) = self.locks.lock() {
            if let Some(lock) = locks.get(root) {
                return Arc::clone(lock);
            }
            let lock = Arc::new(Mutex::new(()));
            locks.insert(root.to_path_buf(), Arc::clone(&lock));
            return lock;
        }
        Arc::new(Mutex::new(()))
    }

    pub fn cache_path(&self, workspace_root: &Path) -> PathBuf {
        self.cache_dir.join(cache_file_name(workspace_root))
    }

    fn locked_index(&self, root: &Path) -> Option<WorkspaceSymbolIndex> {
        self.indexes
            .lock()
            .ok()
            .and_then(|map| map.get(root).cloned())
    }

    fn store_index(&self, root: PathBuf, index: WorkspaceSymbolIndex) {
        if let Ok(mut map) = self.indexes.lock() {
            map.insert(root, index);
        }
    }

    fn load_cache(&self, root: &Path) -> Option<WorkspaceSymbolIndex> {
        let bytes = fs::read(self.cache_path(root)).ok()?;
        let mut decoder = GzDecoder::new(bytes.as_slice());
        let mut json = String::new();
        decoder.read_to_string(&mut json).ok()?;
        let cached: CachedIndex = serde_json::from_str(&json).ok()?;
        if cached.schema_version != SCHEMA_VERSION || cached.index.workspace_root != root {
            return None;
        }
        Some(cached.index)
    }

    fn persist_cache(&self, root: &Path, index: &WorkspaceSymbolIndex) -> AppResult<()> {
        fs::create_dir_all(&self.cache_dir).map_err(|error| {
            AppError::message(format!(
                "Could not create the symbol cache folder {}: {error}",
                self.cache_dir.display()
            ))
        })?;
        let cached = CachedIndex {
            schema_version: SCHEMA_VERSION,
            index: index.clone(),
        };
        let json = serde_json::to_vec(&cached)
            .map_err(|error| AppError::message(format!("Could not encode the symbol cache: {error}")))?;
        let gz = gzip_bytes(&json)?;
        let target = self.cache_path(root);
        let temp = self.cache_dir.join(format!(
            ".{}.{}.{}.tmp",
            cache_file_name(root),
            std::process::id(),
            now_ms()
        ));
        fs::write(&temp, &gz).map_err(|error| {
            AppError::message(format!(
                "Could not write the symbol cache {}: {error}",
                temp.display()
            ))
        })?;
        if fs::rename(&temp, &target).is_err() {
            if let Err(error) = fs::write(&target, &gz) {
                let _ = fs::remove_file(&temp);
                return Err(AppError::message(format!(
                    "Could not replace the symbol cache {}: {error}",
                    target.display()
                )));
            }
            let _ = fs::remove_file(&temp);
        }
        Ok(())
    }

    fn resolve_root(&self, raw_workspace: &str) -> AppResult<PathBuf> {
        crate::agent::prepare_workspace(raw_workspace)
            .map_err(AppError::message)?
            .ok_or_else(|| AppError::message("Choose a workspace folder to index symbols."))
    }

    /// Load the in-memory index or the on-disk cache; never walks the tree.
    fn index_if_cached(&self, root: &Path) -> Option<WorkspaceSymbolIndex> {
        if let Some(index) = self.locked_index(root) {
            return Some(index);
        }
        let index = self.load_cache(root)?;
        self.store_index(root.to_path_buf(), index.clone());
        Some(index)
    }

    /// Load an index for read-only queries, indexing on demand when no cache
    /// exists yet.
    fn ensure_index(&self, raw_workspace: &str) -> AppResult<WorkspaceSymbolIndex> {
        let root = self.resolve_root(raw_workspace)?;
        let lock = self.workspace_lock(&root);
        let _guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(index) = self.index_if_cached(&root) {
            return Ok(index);
        }
        self.index_resolved(&root, false, None)?;
        self.locked_index(&root)
            .ok_or_else(|| AppError::message("The symbol index did not stay in memory."))
    }

    pub fn is_indexed(&self, workspace_path: &str) -> bool {
        let Ok(root) = self.resolve_root(workspace_path) else {
            return false;
        };
        self.locked_index(&root).is_some() || self.cache_path(&root).is_file()
    }

    /// Index a workspace. With `force` false, the cached index is reused and
    /// unchanged files (same SHA-256) are not parsed.
    pub fn index_workspace(
        &self,
        workspace_path: &str,
        force: bool,
        progress: Option<&dyn Fn(SymbolIndexProgress)>,
    ) -> AppResult<SymbolIndexStats> {
        let root = self.resolve_root(workspace_path)?;
        let lock = self.workspace_lock(&root);
        let _guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.index_resolved(&root, force, progress)
    }

    fn index_resolved(
        &self,
        root: &Path,
        force: bool,
        progress: Option<&dyn Fn(SymbolIndexProgress)>,
    ) -> AppResult<SymbolIndexStats> {
        let started = std::time::Instant::now();
        let memory = self.locked_index(root);
        let mut from_cache = false;
        let previous = if force {
            None
        } else if let Some(index) = memory {
            Some(index)
        } else if let Some(index) = self.load_cache(root) {
            from_cache = true;
            Some(index)
        } else {
            None
        };
        let mut index = previous
            .clone()
            .unwrap_or_else(|| WorkspaceSymbolIndex::new(root.to_path_buf()));
        index.workspace_root = root.to_path_buf();

        let files = walk_source_files(root);
        let total_files = files.len();
        emit_progress(root, progress, 0, total_files, 0, "scanning");

        let walked: HashSet<String> = files
            .iter()
            .filter_map(|(relative, _)| normalize_relative(relative))
            .collect();
        let previous_files: HashSet<String> = index
            .symbols_by_file
            .keys()
            .cloned()
            .chain(
                index
                    .file_hashes
                    .keys()
                    .filter_map(|path| normalize_relative(&path.to_string_lossy())),
            )
            .collect();
        let mut files_removed = 0usize;
        for stale in previous_files.difference(&walked) {
            let existed = index.symbols_by_file.remove(stale).is_some()
                || index
                    .file_hashes
                    .keys()
                    .any(|path| normalize_relative(&path.to_string_lossy()).as_deref() == Some(stale));
            if existed {
                files_removed += 1;
            }
        }
        index.file_hashes.retain(|path, _| {
            normalize_relative(&path.to_string_lossy())
                .is_some_and(|key| walked.contains(&key))
        });

        let mut files_indexed = 0usize;
        let mut files_unchanged = 0usize;
        let mut processed = 0usize;
        let mut symbol_count = 0usize;

        // Keep files sorted for deterministic parsing order.
        let mut files = files;
        files.sort_by(|left, right| left.0.cmp(&right.0));
        for (relative_raw, path) in files {
            let Some(relative) = normalize_relative(&relative_raw) else {
                continue;
            };
            let Some(kind) = language_for_path(&path) else {
                continue;
            };
            let metadata = match fs::metadata(&path) {
                Ok(metadata) if metadata.is_file() => metadata,
                _ => continue,
            };
            if metadata.len() > MAX_SOURCE_FILE_BYTES {
                continue;
            }
            let modified_ms = metadata
                .modified()
                .ok()
                .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
                .map(|duration| duration.as_millis() as u64)
                .unwrap_or(0);
            let bytes = match fs::read(&path) {
                Ok(bytes) => bytes,
                Err(_) => continue,
            };
            let sha256 = sha256_hex(&bytes);
            let relative_path = PathBuf::from(&relative);
            let is_unchanged = !force
                && index
                    .file_hashes
                    .get(&relative_path)
                    .is_some_and(|(_, cached_hash)| cached_hash == &sha256);
            if is_unchanged {
                files_unchanged += 1;
                if let Some(entry) = index.file_hashes.get_mut(&relative_path) {
                    entry.0 = modified_ms;
                }
                symbol_count += index
                    .symbols_by_file
                    .get(&relative)
                    .map(Vec::len)
                    .unwrap_or(0);
            } else {
                let source = String::from_utf8_lossy(&bytes);
                let parsed = extract_symbols(kind, &source, &relative);
                symbol_count += parsed.len();
                if parsed.is_empty() {
                    index.symbols_by_file.remove(&relative);
                } else {
                    index.symbols_by_file.insert(relative.clone(), parsed);
                }
                index.file_hashes.insert(relative_path, (modified_ms, sha256));
                files_indexed += 1;
            }
            processed += 1;
            if processed == 1 || processed == total_files || processed % 25 == 0 {
                emit_progress(root, progress, processed, total_files, symbol_count, "indexing");
            }
        }

        let symbol_count = index.symbol_count();
        index.last_indexed_ms = now_ms();
        emit_progress(root, progress, total_files, total_files, symbol_count, "writing");
        self.persist_cache(root, &index)?;
        self.store_index(root.to_path_buf(), index);
        emit_progress(root, progress, total_files, total_files, symbol_count, "done");

        Ok(SymbolIndexStats {
            workspace_root: root.to_string_lossy().to_string(),
            files_total: total_files,
            files_indexed,
            files_unchanged,
            files_removed,
            symbol_count,
            elapsed_ms: started.elapsed().as_millis() as u64,
            from_cache,
        })
    }

    /// Refresh one workspace-relative file after an agent edit. Deleting the
    /// file removes its symbols; a symlink that resolves outside the workspace
    /// is rejected.
    pub fn reindex_single_file(
        &self,
        workspace_path: &str,
        relative_path: &str,
    ) -> AppResult<usize> {
        let root = self.resolve_root(workspace_path)?;
        let lock = self.workspace_lock(&root);
        let _guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let clean = normalize_relative(relative_path)
            .ok_or_else(|| AppError::message("A workspace-relative file path is required."))?;
        let mut index = self
            .index_if_cached(&root)
            .unwrap_or_else(|| WorkspaceSymbolIndex::new(root.clone()));
        let changed = refresh_relative_in_index(&root, &mut index, &clean)?;
        let count = index.symbols_by_file.get(&clean).map(Vec::len).unwrap_or(0);
        if changed {
            index.last_indexed_ms = now_ms();
            self.persist_cache(&root, &index)?;
            self.store_index(root, index);
        }
        Ok(count)
    }

    /// Watch a canonical workspace for external source changes. The watcher
    /// debounces bursts, refreshes only the changed files by SHA-256, and drops
    /// itself when the store or this workspace entry is removed. Only the
    /// active workspace keeps a watcher: switching folders drops the old one.
    pub fn watch_workspace(self: &Arc<Self>, workspace_path: &str) -> AppResult<()> {
        let root = self.resolve_root(workspace_path)?;
        let mut watchers = self
            .watchers
            .lock()
            .map_err(|_| AppError::message("The symbol watcher registry is unavailable."))?;
        if watchers.contains_key(&root) {
            return Ok(());
        }
        let handle = self.spawn_watcher(&root)?;
        watchers.insert(root.clone(), handle);
        watchers.retain(|watched, _| watched == &root);
        Ok(())
    }

    /// Stop the watcher for one workspace, if it is active. Works even after
    /// the folder was deleted: the fallback resolves the nearest existing
    /// ancestor and reattaches the missing tail to match the canonical root.
    pub fn unwatch_workspace(&self, workspace_path: &str) -> AppResult<()> {
        if let Ok(root) = self.resolve_root(workspace_path) {
            self.stop_watching(&root);
        }
        if let Some(absolute) = lexical_absolute_path(workspace_path) {
            self.stop_watching(&absolute);
            self.stop_watching(&canonical_path_ignoring_missing_tail(&absolute));
        }
        Ok(())
    }

    fn spawn_watcher(self: &Arc<Self>, root: &Path) -> AppResult<WatcherHandle> {
        let (tx, rx) = mpsc::channel::<Vec<PathBuf>>();
        let callback_root = root.to_path_buf();
        let mut watcher =
            notify::recommended_watcher(move |result: Result<notify::Event, notify::Error>| {
                let Ok(event) = result else {
                    return;
                };
                let relevant: Vec<PathBuf> = event
                    .paths
                    .into_iter()
                    .filter(|path| !ignored_workspace_path(&callback_root, path))
                    .filter(|path| is_watch_relevant_path(&callback_root, path))
                    .collect();
                if !relevant.is_empty() {
                    let _ = tx.send(relevant);
                }
            })
            .map_err(|error| {
                AppError::message(format!(
                    "Could not create the workspace symbol watcher: {error}"
                ))
            })?;
        watcher
            .watch(root, notify::RecursiveMode::Recursive)
            .map_err(|error| {
                AppError::message(format!(
                    "Could not watch {} for symbol changes: {error}",
                    root.display()
                ))
            })?;
        let weak = Arc::downgrade(self);
        let worker_root = root.to_path_buf();
        let worker = thread::Builder::new()
            .name("mikrotitan-symbol-watch".into())
            .spawn(move || watch_debounce_loop(weak, worker_root, rx))
            .map_err(|error| {
                AppError::message(format!(
                    "Could not start the symbol watch worker: {error}"
                ))
            })?;
        Ok(WatcherHandle {
            _watcher: watcher,
            _worker: worker,
        })
    }

    fn stop_watching(&self, root: &Path) {
        if let Ok(mut watchers) = self.watchers.lock() {
            watchers.remove(root);
        }
    }

    fn refresh_watched_paths(&self, root: &Path, paths: &[PathBuf]) {
        if !self
            .watchers
            .lock()
            .map(|watchers| watchers.contains_key(root))
            .unwrap_or(false)
        {
            return;
        }
        let lock = self.workspace_lock(root);
        let _guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut full_pass = false;
        let mut changed_files: Vec<String> = Vec::new();
        for path in paths {
            if path == root {
                full_pass = true;
                break;
            }
            if fs::metadata(path).map(|meta| meta.is_dir()).unwrap_or(false) {
                full_pass = true;
                break;
            }
            if language_for_path(path).is_none() {
                continue;
            }
            let Ok(relative) = path.strip_prefix(root) else {
                continue;
            };
            let relative = relative.to_string_lossy().replace('\\', "/");
            let Some(clean) = normalize_relative(&relative) else {
                continue;
            };
            if is_ignored_relative_path(&clean) {
                continue;
            }
            if !changed_files.contains(&clean) {
                changed_files.push(clean);
            }
        }
        let sink = self.progress_sink.clone();
        if full_pass {
            if let Some(sink) = sink.as_ref() {
                let progress = |event: SymbolIndexProgress| sink(event);
                let _ = self.index_resolved(root, false, Some(&progress));
            } else {
                let _ = self.index_resolved(root, false, None);
            }
            return;
        }
        if changed_files.is_empty() {
            return;
        }
        let Some(mut index) = self.index_if_cached(root) else {
            return;
        };
        let mut modified = false;
        let mut processed = 0usize;
        for clean in &changed_files {
            let key_path = PathBuf::from(clean);
            let joined = root.join(clean);
            let is_symlink = fs::symlink_metadata(&joined)
                .map(|meta| meta.file_type().is_symlink())
                .unwrap_or(false);
            let changed = if is_symlink {
                let removed = index.symbols_by_file.remove(clean).is_some();
                let had_hash = index.file_hashes.remove(&key_path).is_some();
                removed || had_hash
            } else {
                refresh_relative_in_index(root, &mut index, clean).unwrap_or(false)
            };
            modified |= changed;
            processed += 1;
        }
        if modified {
            index.last_indexed_ms = now_ms();
            let symbol_count = index.symbol_count();
            if let Err(error) = self.persist_cache(root, &index) {
                eprintln!("Could not persist the symbol cache after a workspace change: {error}");
            }
            self.store_index(root.to_path_buf(), index);
            if let Some(sink) = sink.as_ref() {
                sink(SymbolIndexProgress {
                    workspace_root: root.to_string_lossy().to_string(),
                    indexed_files: processed,
                    total_files: processed,
                    symbol_count,
                    phase: "done".to_string(),
                });
            }
        }
    }

    pub fn search_symbols(
        &self,
        workspace_path: &str,
        query: &str,
        kind: Option<&str>,
        limit: Option<usize>,
    ) -> AppResult<Vec<SymbolEntry>> {
        let kind_filter = match kind.map(str::trim).filter(|value| !value.is_empty()) {
            Some(raw) => Some(SymbolKind::parse(raw).ok_or_else(|| {
                AppError::message(format!(
                    "Unknown symbol kind \"{raw}\". Use one of: {}.",
                    SymbolKind::all_names()
                ))
            })?),
            None => None,
        };
        let index = self.ensure_index(workspace_path)?;
        Ok(index.search_symbols(
            query,
            kind_filter,
            limit.unwrap_or(DEFAULT_SEARCH_LIMIT),
        ))
    }

    pub fn get_file_outline(
        &self,
        workspace_path: &str,
        file_path: &str,
    ) -> AppResult<Vec<SymbolEntry>> {
        let clean = normalize_relative(file_path)
            .ok_or_else(|| AppError::message("A workspace-relative file path is required."))?;
        let index = self.ensure_index(workspace_path)?;
        Ok(index.get_file_outline(&clean))
    }

    pub fn get_repo_map(&self, workspace_path: &str, max_tokens: Option<usize>) -> AppResult<String> {
        let index = self.ensure_index(workspace_path)?;
        Ok(index.get_repo_map(max_tokens.unwrap_or(DEFAULT_REPO_MAP_TOKENS)))
    }

    pub fn repo_map_for_root(&self, root: &Path, max_tokens: Option<usize>) -> AppResult<String> {
        let lock = self.workspace_lock(root);
        let _guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let index = self
            .index_if_cached(root)
            .ok_or_else(|| AppError::message("The workspace is not indexed yet."))?;
        Ok(index.get_repo_map(max_tokens.unwrap_or(DEFAULT_REPO_MAP_TOKENS)))
    }

    pub fn clear_cache(&self, workspace_path: &str) -> AppResult<()> {
        let root = self.resolve_root(workspace_path)?;
        let lock = self.workspace_lock(&root);
        let _guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.stop_watching(&root);
        if let Ok(mut map) = self.indexes.lock() {
            map.remove(&root);
        }
        let path = self.cache_path(&root);
        match fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(AppError::message(format!(
                "Could not clear the symbol cache {}: {error}",
                path.display()
            ))),
        }
    }
}

fn gzip_bytes(json: &[u8]) -> AppResult<Vec<u8>> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(json)
        .map_err(|error| AppError::message(format!("Could not compress the symbol cache: {error}")))?;
    encoder
        .finish()
        .map_err(|error| AppError::message(format!("Could not compress the symbol cache: {error}")))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

fn emit_progress(
    root: &Path,
    progress: Option<&dyn Fn(SymbolIndexProgress)>,
    indexed_files: usize,
    total_files: usize,
    symbol_count: usize,
    phase: &str,
) {
    if let Some(callback) = progress {
        callback(SymbolIndexProgress {
            workspace_root: root.to_string_lossy().to_string(),
            indexed_files,
            total_files,
            symbol_count,
            phase: phase.to_string(),
        });
    }
}

fn lexical_absolute_path(raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let expanded = crate::settings::expand_home(trimmed);
    let raw_path = Path::new(&expanded);
    let absolute = if raw_path.is_absolute() {
        raw_path.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(raw_path)
    };
    let mut normalized = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    Some(normalized)
}

fn canonical_path_ignoring_missing_tail(absolute: &Path) -> PathBuf {
    let mut ancestor = absolute;
    let mut tail: Vec<OsString> = Vec::new();
    loop {
        if let Ok(canonical) = fs::canonicalize(ancestor) {
            let mut result = canonical;
            for piece in tail.iter().rev() {
                result.push(piece);
            }
            return result;
        }
        let Some(name) = ancestor.file_name() else {
            return absolute.to_path_buf();
        };
        tail.push(name.to_os_string());
        let Some(parent) = ancestor.parent() else {
            return absolute.to_path_buf();
        };
        ancestor = parent;
    }
}

fn is_ignored_relative_path(relative: &str) -> bool {
    let mut parts: Vec<&str> = relative
        .split('/')
        .filter(|part| !part.is_empty())
        .collect();
    let Some(name) = parts.pop() else {
        return true;
    };
    if parts.iter().any(|part| {
        part.starts_with('.')
            || crate::system::IGNORED_DIRS
                .iter()
                .any(|ignored| ignored.eq_ignore_ascii_case(part))
    }) {
        return true;
    }
    name.starts_with('.') || is_secret_file(Path::new(name))
}

fn refresh_relative_in_index(
    root: &Path,
    index: &mut WorkspaceSymbolIndex,
    clean: &str,
) -> AppResult<bool> {
    let key_path = PathBuf::from(clean);
    if !is_ignored_relative_path(clean) {
        // sandbox_path canonicalizes the closest existing ancestor and rejects
        // anything that resolves outside the pinned root, including symlinks.
        let resolved = crate::agent::sandbox_path(root, clean)
            .map_err(|error| AppError::message(format!("Symbol refresh rejected: {error}")))?;
        let supported = language_for_path(&resolved);
        let metadata = fs::metadata(&resolved).ok().filter(|meta| meta.is_file());
        let read_ok = metadata
            .as_ref()
            .is_some_and(|meta| meta.len() <= MAX_SOURCE_FILE_BYTES);
        if supported.is_some() && metadata.is_some() && read_ok && !is_secret_file(&resolved) {
            let kind = supported.expect("checked above");
            let meta = metadata.expect("checked above");
            let modified_ms = meta
                .modified()
                .ok()
                .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
                .map(|duration| duration.as_millis() as u64)
                .unwrap_or(0);
            let bytes = fs::read(&resolved).map_err(|error| {
                AppError::message(format!(
                    "Could not read {} for symbol indexing: {error}",
                    resolved.display()
                ))
            })?;
            let sha256 = sha256_hex(&bytes);
            if index
                .file_hashes
                .get(&key_path)
                .is_some_and(|(_, cached)| cached == &sha256)
            {
                if let Some(entry) = index.file_hashes.get_mut(&key_path) {
                    entry.0 = modified_ms;
                }
                return Ok(false);
            }
            let source = String::from_utf8_lossy(&bytes);
            let parsed = extract_symbols(kind, &source, clean);
            if parsed.is_empty() {
                index.symbols_by_file.remove(clean);
            } else {
                index.symbols_by_file.insert(clean.to_string(), parsed);
            }
            index.file_hashes.insert(key_path, (modified_ms, sha256));
            return Ok(true);
        }
    }
    let removed = index.symbols_by_file.remove(clean).is_some();
    let had_hash = index.file_hashes.remove(&key_path).is_some();
    Ok(removed || had_hash)
}

fn watch_debounce_loop(
    weak: Weak<SymbolIndexStore>,
    root: PathBuf,
    rx: Receiver<Vec<PathBuf>>,
) {
    const DEBOUNCE: Duration = Duration::from_millis(250);
    loop {
        let mut pending: Vec<PathBuf> = match rx.recv() {
            Ok(paths) => paths,
            Err(_) => break,
        };
        let mut stopped = false;
        loop {
            match rx.recv_timeout(DEBOUNCE) {
                Ok(more) => pending.extend(more),
                Err(RecvTimeoutError::Timeout) => break,
                Err(RecvTimeoutError::Disconnected) => {
                    stopped = true;
                    break;
                }
            }
        }
        if stopped {
            break;
        }
        let Some(store) = weak.upgrade() else {
            break;
        };
        store.refresh_watched_paths(&root, &pending);
    }
}

fn ignored_workspace_path(root: &Path, path: &Path) -> bool {
    let Ok(relative) = path.strip_prefix(root) else {
        return true;
    };
    let parts: Vec<String> = relative
        .components()
        .filter_map(|component| match component {
            Component::Normal(value) => Some(value.to_string_lossy().to_string()),
            _ => None,
        })
        .collect();
    if parts.is_empty() {
        return false;
    }
    let metadata = fs::metadata(path).ok();
    let is_dir = metadata.as_ref().is_some_and(|meta| meta.is_dir())
        || (metadata.is_none() && language_for_path(path).is_none());
    let dir_parts = if is_dir {
        parts.len()
    } else {
        parts.len().saturating_sub(1)
    };
    for part in &parts[..dir_parts] {
        if part.starts_with('.')
            || crate::system::IGNORED_DIRS
                .iter()
                .any(|ignored| ignored.eq_ignore_ascii_case(part))
        {
            return true;
        }
    }
    if !is_dir {
        let name = parts.last().map(String::as_str).unwrap_or("");
        if name.starts_with('.') || is_secret_file(Path::new(name)) {
            return true;
        }
    }
    false
}

fn is_watch_relevant_path(root: &Path, path: &Path) -> bool {
    if path == root {
        return true;
    }
    let is_symlink = fs::symlink_metadata(path)
        .map(|meta| meta.file_type().is_symlink())
        .unwrap_or(false);
    if is_symlink {
        // Allow a source-extension symlink event so a replaced regular file
        // drops stale symbols, but never follow the link.
        return language_for_path(path).is_some();
    }
    if language_for_path(path).is_some() {
        return true;
    }
    fs::metadata(path)
        .map(|meta| meta.is_dir())
        .unwrap_or(false)
}

fn normalize_relative(raw: &str) -> Option<String> {
    let trimmed = raw.trim().replace('\\', "/");
    if trimmed.is_empty() || trimmed.starts_with('/') {
        return None;
    }
    let path = Path::new(&trimmed);
    if path.is_absolute() {
        return None;
    }
    let mut parts: Vec<String> = Vec::new();
    for component in path.components() {
        match component {
            Component::Normal(value) => {
                let text = value.to_string_lossy().to_string();
                if text.is_empty() {
                    continue;
                }
                parts.push(text);
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("/"))
    }
}

// ---------------------------------------------------------------------------
// Walking and language selection
// ---------------------------------------------------------------------------

fn language_for_path(path: &Path) -> Option<Lang> {
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .map(|value| value.to_ascii_lowercase())?;
    match extension.as_str() {
        "rs" => Some(Lang::Rust),
        "ts" => Some(Lang::TypeScript),
        "tsx" => Some(Lang::Tsx),
        "js" | "jsx" | "mjs" | "cjs" => Some(Lang::JavaScript),
        "py" => Some(Lang::Python),
        "go" => Some(Lang::Go),
        "c" | "h" => Some(Lang::C),
        "cpp" | "cc" | "cxx" | "hpp" | "hh" | "hxx" => Some(Lang::Cpp),
        _ => None,
    }
}

/// Parse `content` with the bundled tree-sitter grammar for `path` and return
/// the first `ERROR` or `MISSING` node as `"line X, col Y"` (1-based).
/// Unsupported extensions and valid content return `None`.
pub fn check_syntax_errors(path: &Path, content: &str) -> Option<String> {
    fn first_issue(node: Node<'_>) -> Option<(usize, usize)> {
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if let Some(found) = first_issue(child) {
                return Some(found);
            }
        }
        if node.is_error() || node.is_missing() {
            let start = node.start_position();
            let end = node.end_position();
            // A broad, multi-line ERROR usually starts at line 1; its end points
            // at the malformed tail, which is more actionable.
            let position = if node.is_error() && start.row != end.row {
                end
            } else {
                start
            };
            return Some((position.row + 1, position.column + 1));
        }
        None
    }

    let language = language_for_path(path)?.language();
    let mut parser = Parser::new();
    parser.set_language(&language).ok()?;
    let tree = parser.parse(content, None)?;
    if !tree.root_node().has_error() {
        return None;
    }
    let (line, column) = first_issue(tree.root_node())?;
    Some(format!("line {line}, col {column}"))
}

fn is_secret_file(path: &Path) -> bool {
    let Some(name) = path
        .file_name()
        .map(|value| value.to_string_lossy().to_ascii_lowercase())
    else {
        return true;
    };
    if name.starts_with(".env")
        && !matches!(
            name.as_str(),
            ".env.example" | ".env.sample" | ".env.template"
        )
    {
        return true;
    }
    matches!(
        name.as_str(),
        ".npmrc"
            | ".netrc"
            | "id_rsa"
            | "id_ed25519"
            | "id_ecdsa"
            | "credentials.json"
            | ".git-credentials"
    )
}

fn walk_source_files(root: &Path) -> Vec<(String, PathBuf)> {
    let mut out: Vec<(String, PathBuf)> = Vec::new();
    let mut stack: Vec<(PathBuf, usize)> = vec![(root.to_path_buf(), 0)];
    while let Some((directory, depth)) = stack.pop() {
        if out.len() >= MAX_INDEXED_FILES || depth > 24 {
            break;
        }
        let Ok(reader) = fs::read_dir(&directory) else {
            continue;
        };
        let mut entries: Vec<_> = reader.flatten().collect();
        entries.sort_by_key(|entry| entry.file_name());
        for entry in entries {
            if out.len() >= MAX_INDEXED_FILES {
                break;
            }
            let name = entry.file_name().to_string_lossy().to_string();
            let path = entry.path();
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            if file_type.is_symlink() {
                continue;
            }
            if file_type.is_dir() {
                if name.starts_with('.') {
                    continue;
                }
                if crate::system::IGNORED_DIRS
                    .iter()
                    .any(|ignored| ignored.eq_ignore_ascii_case(&name))
                {
                    continue;
                }
                stack.push((path, depth + 1));
                continue;
            }
            if !file_type.is_file() {
                continue;
            }
            if name.starts_with('.') || is_secret_file(&path) || language_for_path(&path).is_none() {
                continue;
            }
            let Ok(metadata) = entry.metadata() else {
                continue;
            };
            if metadata.len() > MAX_SOURCE_FILE_BYTES {
                continue;
            }
            // Defense in depth: only index files whose canonical path stays
            // inside the workspace root.
            match fs::canonicalize(&path) {
                Ok(canonical) if canonical.starts_with(root) => {}
                _ => continue,
            }
            let Ok(relative) = path.strip_prefix(root) else {
                continue;
            };
            let relative = relative.to_string_lossy().replace('\\', "/");
            if normalize_relative(&relative).is_some() {
                out.push((relative, path));
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Tree-sitter extraction
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lang {
    Rust,
    TypeScript,
    Tsx,
    JavaScript,
    Python,
    Go,
    C,
    Cpp,
}

impl Lang {
    fn language(self) -> Language {
        match self {
            Lang::Rust => tree_sitter_rust::LANGUAGE.into(),
            Lang::TypeScript => tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into(),
            Lang::Tsx => tree_sitter_typescript::LANGUAGE_TSX.into(),
            Lang::JavaScript => tree_sitter_javascript::LANGUAGE.into(),
            Lang::Python => tree_sitter_python::LANGUAGE.into(),
            Lang::Go => tree_sitter_go::LANGUAGE.into(),
            Lang::C => tree_sitter_c::LANGUAGE.into(),
            Lang::Cpp => tree_sitter_cpp::LANGUAGE.into(),
        }
    }

    fn query_source(self) -> &'static str {
        match self {
            Lang::Rust => RUST_QUERY,
            Lang::TypeScript | Lang::Tsx => TYPESCRIPT_QUERY,
            Lang::JavaScript => JAVASCRIPT_QUERY,
            Lang::Python => PYTHON_QUERY,
            Lang::Go => GO_QUERY,
            Lang::C => C_QUERY,
            Lang::Cpp => CPP_QUERY,
        }
    }
}

const RUST_QUERY: &str = r#"
(function_item name: (identifier) @name) @definition
(function_signature_item name: (identifier) @name) @definition
(struct_item name: (type_identifier) @name) @definition
(enum_item name: (type_identifier) @name) @definition
(trait_item name: (type_identifier) @name) @definition
(type_item name: (type_identifier) @name) @definition
(const_item name: (identifier) @name) @definition
(static_item name: (identifier) @name) @definition
(mod_item name: (identifier) @name) @definition
"#;

const TYPESCRIPT_QUERY: &str = r#"
(function_declaration name: (identifier) @name) @definition
(generator_function_declaration name: (identifier) @name) @definition
(function_expression name: (identifier) @name) @definition
(class_declaration name: (type_identifier) @name) @definition
(abstract_class_declaration name: (type_identifier) @name) @definition
(interface_declaration name: (type_identifier) @name) @definition
(type_alias_declaration name: (type_identifier) @name) @definition
(enum_declaration name: (identifier) @name) @definition
(method_definition name: (property_identifier) @name) @definition
(method_signature name: (property_identifier) @name) @definition
(abstract_method_signature name: (property_identifier) @name) @definition
(public_field_definition name: (property_identifier) @name value: (arrow_function)) @definition
(variable_declarator name: (identifier) @name value: (arrow_function)) @definition
(variable_declarator name: (identifier) @name value: (function_expression)) @definition
(internal_module name: (identifier) @name) @definition
(module name: (identifier) @name) @definition
"#;

const JAVASCRIPT_QUERY: &str = r#"
(function_declaration name: (identifier) @name) @definition
(generator_function_declaration name: (identifier) @name) @definition
(function_expression name: (identifier) @name) @definition
(class_declaration name: (identifier) @name) @definition
(method_definition name: (property_identifier) @name) @definition
(variable_declarator name: (identifier) @name value: (arrow_function)) @definition
(variable_declarator name: (identifier) @name value: (function_expression)) @definition
"#;

const PYTHON_QUERY: &str = r#"
(function_definition name: (identifier) @name) @definition
(class_definition name: (identifier) @name) @definition
"#;

const GO_QUERY: &str = r#"
(function_declaration name: (identifier) @name) @definition
(method_declaration name: (field_identifier) @name) @definition
(type_declaration (type_spec name: (type_identifier) @name) @definition)
(const_spec name: (identifier) @name) @definition
"#;

const C_QUERY: &str = r#"
(function_definition declarator: (function_declarator declarator: (identifier) @name)) @definition
(function_definition declarator: (pointer_declarator declarator: (function_declarator declarator: (identifier) @name))) @definition
(struct_specifier name: (type_identifier) @name body: (field_declaration_list)) @definition
(enum_specifier name: (type_identifier) @name body: (enumerator_list)) @definition
(type_definition declarator: (type_identifier) @name) @definition
(preproc_def name: (identifier) @name) @definition
"#;

const CPP_QUERY: &str = r#"
(function_definition declarator: (function_declarator declarator: (identifier) @name)) @definition
(function_definition declarator: (function_declarator declarator: (field_identifier) @name)) @definition
(function_definition declarator: (function_declarator declarator: (qualified_identifier name: (identifier) @name))) @definition
(function_definition declarator: (function_declarator declarator: (qualified_identifier name: (field_identifier) @name))) @definition
(function_definition declarator: (pointer_declarator declarator: (function_declarator declarator: (identifier) @name))) @definition
(class_specifier name: (type_identifier) @name body: (field_declaration_list)) @definition
(struct_specifier name: (type_identifier) @name body: (field_declaration_list)) @definition
(enum_specifier name: (type_identifier) @name body: (enumerator_list)) @definition
(type_definition declarator: (type_identifier) @name) @definition
(namespace_definition name: (namespace_identifier) @name) @definition
(preproc_def name: (identifier) @name) @definition
"#;

fn extract_symbols(lang: Lang, source: &str, relative_path: &str) -> Vec<SymbolEntry> {
    let language = lang.language();
    let Ok(query) = Query::new(&language, lang.query_source()) else {
        return Vec::new();
    };
    let mut parser = Parser::new();
    if parser.set_language(&language).is_err() {
        return Vec::new();
    }
    let Some(tree) = parser.parse(source, None) else {
        return Vec::new();
    };
    let lines: Vec<&str> = source.lines().collect();
    let capture_names = query.capture_names();
    let mut cursor = QueryCursor::new();
    let mut matches = cursor.matches(&query, tree.root_node(), source.as_bytes());
    let mut entries: Vec<SymbolEntry> = Vec::new();
    let mut seen: HashSet<(usize, usize, String)> = HashSet::new();

    while let Some(query_match) = matches.next() {
        let mut definition: Option<Node<'_>> = None;
        let mut name_node: Option<Node<'_>> = None;
        for capture in query_match.captures {
            let name = capture_names.get(capture.index as usize).copied().unwrap_or("");
            if name == "definition" {
                definition = Some(capture.node);
            } else if name == "name" {
                name_node = Some(capture.node);
            }
        }
        let (Some(definition), Some(name_node)) = (definition, name_node) else {
            continue;
        };
        // Prefer the innermost definition node when a query matches both an
        // outer declaration and its body (for example a named function
        // expression inside a variable declarator).
        let name = name_node
            .utf8_text(source.as_bytes())
            .unwrap_or("")
            .trim()
            .trim_start_matches("r#")
            .to_string();
        if name.is_empty() {
            continue;
        }
        let key = (definition.start_byte(), definition.end_byte(), name.clone());
        if !seen.insert(key) {
            continue;
        }
        let kind = classify_definition(lang, definition);
        let qualified_name = qualified_name(lang, definition, &name, source);
        let start_line = definition.start_position().row + 1;
        let end_line = definition.end_position().row + 1;
        let signature = extract_signature(definition, source);
        let doc_comment = extract_doc_comment(lang, definition, source, &lines);
        entries.push(SymbolEntry {
            name,
            qualified_name,
            kind,
            file_path: relative_path.to_string(),
            start_line,
            end_line,
            signature,
            doc_comment,
        });
    }
    // Some grammars report both a named function expression and its variable
    // declarator under the same name; keep the outer declaration only.
    entries.sort_by(|left, right| {
        left.start_line
            .cmp(&right.start_line)
            .then_with(|| left.end_line.cmp(&right.end_line))
            .then_with(|| left.name.cmp(&right.name))
    });
    let mut deduped: Vec<SymbolEntry> = Vec::new();
    for entry in entries {
        if let Some(last) = deduped.last() {
            if last.name == entry.name
                && last.kind == entry.kind
                && last.start_line == entry.start_line
                && last.qualified_name == entry.qualified_name
            {
                continue;
            }
        }
        deduped.push(entry);
    }
    deduped
}

fn classify_definition(lang: Lang, node: Node<'_>) -> SymbolKind {
    let kind = node.kind();
    match lang {
        Lang::Rust => match kind {
            "function_item" | "function_signature_item" => {
                if has_ancestor(node, &["impl_item", "trait_item"]) {
                    SymbolKind::Method
                } else {
                    SymbolKind::Function
                }
            }
            "struct_item" => SymbolKind::Struct,
            "enum_item" => SymbolKind::Enum,
            "trait_item" => SymbolKind::Trait,
            "type_item" => SymbolKind::TypeAlias,
            "const_item" | "static_item" => SymbolKind::Constant,
            "mod_item" => SymbolKind::Module,
            _ => SymbolKind::Function,
        },
        Lang::TypeScript | Lang::Tsx | Lang::JavaScript => match kind {
            "class_declaration" | "abstract_class_declaration" => SymbolKind::Class,
            "interface_declaration" => SymbolKind::Interface,
            "type_alias_declaration" => SymbolKind::TypeAlias,
            "enum_declaration" => SymbolKind::Enum,
            "method_definition" | "method_signature" | "abstract_method_signature" => {
                SymbolKind::Method
            }
            "public_field_definition" => SymbolKind::Method,
            "internal_module" | "module" => SymbolKind::Module,
            "variable_declarator" => {
                let value = node.child_by_field_name("value");
                match value.map(|value| value.kind()) {
                    Some("arrow_function") | Some("function_expression") => {
                        if has_ancestor(node, &["class_body"]) {
                            SymbolKind::Method
                        } else {
                            SymbolKind::Function
                        }
                    }
                    _ => SymbolKind::Constant,
                }
            }
            "function_declaration" | "generator_function_declaration" | "function_expression" => {
                SymbolKind::Function
            }
            _ => SymbolKind::Function,
        },
        Lang::Python => match kind {
            "class_definition" => SymbolKind::Class,
            "function_definition" => {
                if has_ancestor(node, &["class_definition"]) {
                    SymbolKind::Method
                } else {
                    SymbolKind::Function
                }
            }
            _ => SymbolKind::Function,
        },
        Lang::Go => match kind {
            "function_declaration" => SymbolKind::Function,
            "method_declaration" => SymbolKind::Method,
            "type_spec" => match node
                .child_by_field_name("type")
                .map(|child| child.kind())
            {
                Some("struct_type") => SymbolKind::Struct,
                Some("interface_type") => SymbolKind::Interface,
                _ => SymbolKind::TypeAlias,
            },
            "const_spec" => SymbolKind::Constant,
            _ => SymbolKind::Function,
        },
        Lang::C => match kind {
            "function_definition" => SymbolKind::Function,
            "struct_specifier" => SymbolKind::Struct,
            "enum_specifier" => SymbolKind::Enum,
            "type_definition" => SymbolKind::TypeAlias,
            "preproc_def" => SymbolKind::Constant,
            _ => SymbolKind::Function,
        },
        Lang::Cpp => match kind {
            "function_definition" => {
                if has_ancestor(node, &["class_specifier", "struct_specifier"]) {
                    SymbolKind::Method
                } else if let Some(declarator) = node.child_by_field_name("declarator") {
                    if declarator_has_scope(declarator) {
                        SymbolKind::Method
                    } else {
                        SymbolKind::Function
                    }
                } else {
                    SymbolKind::Function
                }
            }
            "class_specifier" => SymbolKind::Class,
            "struct_specifier" => SymbolKind::Struct,
            "enum_specifier" => SymbolKind::Enum,
            "type_definition" => SymbolKind::TypeAlias,
            "namespace_definition" => SymbolKind::Module,
            "preproc_def" => SymbolKind::Constant,
            _ => SymbolKind::Function,
        },
    }
}

fn declarator_has_scope(node: Node<'_>) -> bool {
    if matches!(node.kind(), "field_identifier" | "qualified_identifier") {
        return true;
    }
    let mut cursor = node.walk();
    let found = node
        .children(&mut cursor)
        .any(|child| declarator_has_scope(child));
    found
}

fn has_ancestor(node: Node<'_>, kinds: &[&str]) -> bool {
    let mut current = node.parent();
    while let Some(parent) = current {
        if kinds.contains(&parent.kind()) {
            return true;
        }
        current = parent.parent();
    }
    false
}

fn node_text<'a>(node: Node<'_>, source: &'a str) -> &'a str {
    node.utf8_text(source.as_bytes()).unwrap_or("")
}

fn clean_scope_name(raw: &str) -> String {
    let raw = raw.trim();
    // Drop generics, pointer markers and module paths: `*pkg.Server[T]` ->
    // `Server`.
    let without_generics = raw
        .split(['<', '['])
        .next()
        .unwrap_or(raw)
        .trim();
    let segment = without_generics
        .rsplit([':', '.', ' '])
        .next()
        .unwrap_or(without_generics)
        .trim()
        .trim_start_matches('*')
        .trim_start_matches('&');
    segment.trim().to_string()
}

fn scope_name_for(lang: Lang, node: Node<'_>, source: &str) -> Option<String> {
    let kind = node.kind();
    match lang {
        Lang::Rust => match kind {
            "impl_item" => node
                .child_by_field_name("type")
                .map(|child| clean_scope_name(node_text(child, source)))
                .filter(|name| !name.is_empty()),
            "trait_item" | "mod_item" => node
                .child_by_field_name("name")
                .map(|child| clean_scope_name(node_text(child, source)))
                .filter(|name| !name.is_empty()),
            _ => None,
        },
        Lang::TypeScript | Lang::Tsx => match kind {
            "class_declaration" | "abstract_class_declaration" | "interface_declaration"
            | "internal_module" | "module" => node
                .child_by_field_name("name")
                .map(|child| clean_scope_name(node_text(child, source)))
                .filter(|name| !name.is_empty()),
            _ => None,
        },
        Lang::JavaScript => match kind {
            "class_declaration" => node
                .child_by_field_name("name")
                .map(|child| clean_scope_name(node_text(child, source)))
                .filter(|name| !name.is_empty()),
            _ => None,
        },
        Lang::Python => match kind {
            "class_definition" => node
                .child_by_field_name("name")
                .map(|child| clean_scope_name(node_text(child, source)))
                .filter(|name| !name.is_empty()),
            _ => None,
        },
        Lang::Go => None,
        Lang::C => None,
        Lang::Cpp => match kind {
            "class_specifier" | "struct_specifier" | "namespace_definition" => node
                .child_by_field_name("name")
                .map(|child| clean_scope_name(node_text(child, source)))
                .filter(|name| !name.is_empty()),
            _ => None,
        },
    }
}

fn go_receiver_name(node: Node<'_>, source: &str) -> Option<String> {
    let receiver = node.child_by_field_name("receiver")?;
    let raw = node_text(receiver, source);
    let inner = raw.trim().trim_start_matches('(').trim_end_matches(')').trim();
    // `(s *Server)` -> `*Server`, `(s Server[T])` -> `Server[T]`.
    let type_part = inner.split_whitespace().last().unwrap_or(inner);
    let cleaned = clean_scope_name(type_part);
    (!cleaned.is_empty()).then_some(cleaned)
}

fn cpp_declarator_scope(node: Node<'_>, source: &str) -> Option<String> {
    if node.kind() == "qualified_identifier" {
        if let Some(scope) = node.child_by_field_name("scope") {
            let name = clean_scope_name(node_text(scope, source));
            if !name.is_empty() {
                return Some(name);
            }
        }
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if let Some(found) = cpp_declarator_scope(child, source) {
            return Some(found);
        }
    }
    None
}

fn qualified_name(lang: Lang, node: Node<'_>, name: &str, source: &str) -> String {
    if lang == Lang::Go && node.kind() == "method_declaration" {
        if let Some(receiver) = go_receiver_name(node, source) {
            return format!("{receiver}.{name}");
        }
        return name.to_string();
    }
    if lang == Lang::Cpp && node.kind() == "function_definition" {
        if let Some(declarator) = node.child_by_field_name("declarator") {
            if let Some(scope) = cpp_declarator_scope(declarator, source) {
                return format!("{scope}::{name}");
            }
        }
    }
    let mut scopes: Vec<String> = Vec::new();
    let mut current = node.parent();
    while let Some(parent) = current {
        if let Some(scope) = scope_name_for(lang, parent, source) {
            if !scopes.contains(&scope) {
                scopes.push(scope);
            }
        }
        current = parent.parent();
    }
    if scopes.is_empty() {
        return name.to_string();
    }
    scopes.reverse();
    let separator = match lang {
        Lang::Rust | Lang::Cpp => "::",
        _ => ".",
    };
    format!("{}{separator}{name}", scopes.join(separator))
}

fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn trim_signature_tail(mut text: String) -> String {
    loop {
        let trimmed = text.trim_end();
        if let Some(stripped) = trimmed.strip_suffix("=>") {
            text = stripped.trim_end().to_string();
        } else if let Some(stripped) = trimmed.strip_suffix('=') {
            text = stripped.trim_end().to_string();
        } else if let Some(stripped) = trimmed.strip_suffix('{') {
            text = stripped.trim_end().to_string();
        } else if let Some(stripped) = trimmed.strip_suffix(':') {
            text = stripped.trim_end().to_string();
        } else if let Some(stripped) = trimmed.strip_suffix(',') {
            text = stripped.trim_end().to_string();
        } else {
            text = trimmed.to_string();
            break;
        }
    }
    text
}

fn header_start_node<'tree>(node: Node<'tree>) -> Node<'tree> {
    let mut start = node;
    if matches!(start.kind(), "variable_declarator" | "public_field_definition") {
        let mut current = start;
        while let Some(parent) = current.parent() {
            match parent.kind() {
                "lexical_declaration" | "variable_declaration" => {
                    start = parent;
                    current = parent;
                }
                _ => break,
            }
        }
    }
    // Keep `export` in the signature of an exported declaration.
    while let Some(parent) = start.parent() {
        if parent.kind() == "export_statement" {
            start = parent;
        } else {
            break;
        }
    }
    start
}

fn body_start_byte(node: Node<'_>) -> Option<usize> {
    match node.kind() {
        "variable_declarator" | "public_field_definition" => node
            .child_by_field_name("value")
            .and_then(|value| value.child_by_field_name("body").map(|body| body.start_byte())),
        _ => node.child_by_field_name("body").map(|body| body.start_byte()),
    }
}

fn extract_signature(node: Node<'_>, source: &str) -> String {
    let start_node = header_start_node(node);
    let start = start_node.start_byte();
    let raw_end = body_start_byte(node).unwrap_or(node.end_byte());
    let end = raw_end.max(start).min(source.len());
    let raw = source.get(start..end).unwrap_or("");
    // A declaration without a tree-sitter `body` field (for example a Go
    // struct type or a TypeScript object type alias) can still carry an inline
    // body. Cut it at the first opening brace so signatures stay headers.
    let header = if body_start_byte(node).is_some() {
        raw
    } else {
        raw.split('{').next().unwrap_or(raw)
    };
    let mut trimmed = trim_signature_tail(collapse_whitespace(header));
    if node.kind() == "type_spec" && !trimmed.starts_with("type ") {
        trimmed = format!("type {trimmed}");
    }
    let mut chars = trimmed.chars();
    let clipped: String = chars.by_ref().take(240).collect();
    if chars.next().is_some() {
        format!("{clipped}…")
    } else {
        clipped
    }
}

fn clean_comment_line(raw: &str) -> Option<String> {
    let mut text = raw.trim();
    loop {
        let before = text;
        for prefix in ["///", "//!", "//", "/**", "/*", "*", "#"] {
            if let Some(rest) = text.strip_prefix(prefix) {
                text = rest.trim_start();
                break;
            }
        }
        if text == before {
            break;
        }
    }
    if let Some(rest) = text.strip_suffix("*/") {
        text = rest.trim_end();
    }
    let cleaned = text.trim();
    if cleaned.is_empty() || matches!(cleaned, "/**" | "/*" | "*/") {
        None
    } else {
        Some(cleaned.to_string())
    }
}

fn extract_doc_comment(
    lang: Lang,
    node: Node<'_>,
    source: &str,
    lines: &[&str],
) -> Option<String> {
    let start_row = node.start_position().row;
    let mut collected: Vec<String> = Vec::new();
    let mut index = start_row;
    let mut steps = 0usize;
    while index > 0 && steps < 16 {
        steps += 1;
        let line = lines.get(index - 1).copied().unwrap_or("").trim();
        if line.is_empty() {
            break;
        }
        if line.starts_with("#[") || line.starts_with("#![") || line.starts_with('@') {
            index -= 1;
            continue;
        }
        let is_comment = line.starts_with("//")
            || line.starts_with("/*")
            || line.starts_with('*')
            || (matches!(lang, Lang::Python) && line.starts_with('#'))
            || line.ends_with("*/");
        if !is_comment {
            break;
        }
        if let Some(cleaned) = clean_comment_line(line) {
            collected.push(cleaned);
        }
        index -= 1;
    }
    collected.reverse();
    if !collected.is_empty() {
        let text = collected.into_iter().take(2).collect::<Vec<_>>().join(" ");
        let clipped: String = text.chars().take(240).collect();
        if !clipped.trim().is_empty() {
            return Some(clipped);
        }
    }
    // Python docstrings live inside the body rather than above the `def`.
    if lang == Lang::Python {
        let body = node.child_by_field_name("body")?;
        let mut cursor = body.walk();
        let first = body.named_children(&mut cursor).next()?;
        if first.kind() == "expression_statement" {
            let mut inner_cursor = first.walk();
            let string_node = first
                .named_children(&mut inner_cursor)
                .find(|child| child.kind() == "string")?;
            let raw = node_text(string_node, source);
            let cleaned = raw
                .trim()
                .trim_start_matches(['r', 'b', 'f', 'R', 'B', 'F'])
                .trim_start_matches("\"\"\"")
                .trim_end_matches("\"\"\"")
                .trim_start_matches("'''")
                .trim_end_matches("'''")
                .trim_matches('"')
                .trim_matches('\'');
            let snippet = cleaned
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
                .take(2)
                .collect::<Vec<_>>()
                .join(" ");
            if !snippet.is_empty() {
                return Some(snippet.chars().take(240).collect());
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Search ranking
// ---------------------------------------------------------------------------

fn match_rank(query: &str, entry: &SymbolEntry) -> Option<u8> {
    if query.is_empty() {
        return Some(4);
    }
    let needle = query.to_ascii_lowercase();
    let name = entry.name.to_ascii_lowercase();
    let qualified = entry.qualified_name.to_ascii_lowercase();
    if name == needle || qualified == needle {
        return Some(0);
    }
    if name.starts_with(&needle) || qualified.starts_with(&needle) {
        return Some(1);
    }
    let tokens: Vec<&str> = needle.split_whitespace().filter(|token| !token.is_empty()).collect();
    if tokens.len() > 1 {
        let all_substring = tokens
            .iter()
            .all(|token| name.contains(token) || qualified.contains(token));
        if all_substring {
            return Some(2);
        }
        let all_fuzzy = tokens
            .iter()
            .all(|token| is_subsequence(token, &name) || is_subsequence(token, &qualified));
        if all_fuzzy {
            return Some(3);
        }
        return None;
    }
    if name.contains(&needle) || qualified.contains(&needle) {
        return Some(2);
    }
    if is_subsequence(&needle, &name) || is_subsequence(&needle, &qualified) {
        return Some(3);
    }
    None
}

fn is_subsequence(needle: &str, haystack: &str) -> bool {
    let mut chars = haystack.chars();
    needle
        .chars()
        .filter(|character| !character.is_whitespace())
        .all(|wanted| chars.any(|candidate| candidate == wanted))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(_name: &str, files: &[(&str, &str)]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("temp dir");
        for (relative, content) in files {
            let path = dir.path().join(relative);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).expect("create parent");
            }
            fs::write(path, content).expect("write fixture");
        }
        dir
    }

    fn store() -> (tempfile::TempDir, SymbolIndexStore) {
        let cache = tempfile::tempdir().expect("cache dir");
        let store = SymbolIndexStore::new(cache.path().to_path_buf());
        (cache, store)
    }

    #[test]
    fn extracts_rust_definitions_spans_signatures_and_docs() {
        let source = r#"/// Engine lifecycle coordinator.
/// Owns one active child process.
pub struct EngineSupervisor {
    state: u8,
}

pub enum EngineKind {
    Janas,
    Llama,
}

pub trait Supervisor {
    fn stop(&self);
}

pub type EngineResult = Result<(), String>;

pub const MAX_ENGINES: usize = 2;

pub mod engines {
    pub fn helper() {}
}

impl EngineSupervisor {
    /// Switch the active engine.
    pub async fn switch_engine(&self, engine: EngineKind) -> Result<(), String> {
        let _ = engine;
        Ok(())
    }
}
"#;
        let entries = extract_symbols(Lang::Rust, source, "src/engines/mod.rs");
        let names: Vec<(&str, SymbolKind)> = entries
            .iter()
            .map(|entry| (entry.name.as_str(), entry.kind))
            .collect();
        assert!(names.contains(&("EngineSupervisor", SymbolKind::Struct)));
        assert!(names.contains(&("EngineKind", SymbolKind::Enum)));
        assert!(names.contains(&("Supervisor", SymbolKind::Trait)));
        assert!(names.contains(&("EngineResult", SymbolKind::TypeAlias)));
        assert!(names.contains(&("MAX_ENGINES", SymbolKind::Constant)));
        assert!(names.contains(&("engines", SymbolKind::Module)));
        assert!(names.contains(&("helper", SymbolKind::Function)));

        let switch = entries
            .iter()
            .find(|entry| entry.name == "switch_engine")
            .expect("method extracted");
        assert_eq!(switch.kind, SymbolKind::Method);
        assert_eq!(switch.qualified_name, "EngineSupervisor::switch_engine");
        assert_eq!(switch.file_path, "src/engines/mod.rs");
        assert_eq!(switch.start_line, 26);
        assert_eq!(switch.end_line, 29);
        assert!(switch.signature.starts_with("pub async fn switch_engine"));
        assert!(!switch.signature.contains('{'), "{}", switch.signature);
        assert!(!switch.signature.contains('\n'));
        assert_eq!(switch.doc_comment.as_deref(), Some("Switch the active engine."));

        let supervisor = entries
            .iter()
            .find(|entry| entry.name == "EngineSupervisor")
            .expect("struct extracted");
        assert_eq!(supervisor.start_line, 3);
        assert_eq!(supervisor.end_line, 5);
        assert_eq!(
            supervisor.doc_comment.as_deref(),
            Some("Engine lifecycle coordinator. Owns one active child process.")
        );
        assert_eq!(supervisor.signature, "pub struct EngineSupervisor");
    }

    #[test]
    fn extracts_typescript_javascript_and_python_definitions() {
        let ts = r#"
/** Loads a chat session. */
export async function loadSession(id: string): Promise<number> {
  return 1;
}

export class ChatStore {
  save(message: string): boolean {
    return true;
  }
  private onReady = (flag: boolean) => {
    return flag;
  };
}

export interface Session {
  id: string;
}

export type SessionId = string;

export enum Mode {
  Normal,
}

const helper = (value: number) => value + 1;
"#;
        let ts_entries = extract_symbols(Lang::TypeScript, ts, "src/chat.ts");
        let find = |name: &str| {
            ts_entries
                .iter()
                .find(|entry| entry.name == name)
                .unwrap_or_else(|| panic!("missing {name}: {ts_entries:?}"))
        };
        assert_eq!(find("loadSession").kind, SymbolKind::Function);
        assert!(find("loadSession").signature.starts_with("export async function loadSession"));
        assert_eq!(
            find("loadSession").doc_comment.as_deref(),
            Some("Loads a chat session.")
        );
        assert_eq!(find("ChatStore").kind, SymbolKind::Class);
        assert_eq!(find("save").kind, SymbolKind::Method);
        assert_eq!(find("save").qualified_name, "ChatStore.save");
        assert_eq!(find("Session").kind, SymbolKind::Interface);
        assert_eq!(find("SessionId").kind, SymbolKind::TypeAlias);
        assert_eq!(find("Mode").kind, SymbolKind::Enum);
        assert_eq!(find("helper").kind, SymbolKind::Function);
        assert!(find("helper").signature.contains("const helper"));

        let tsx_entries = extract_symbols(
            Lang::Tsx,
            "export function Panel() { return <div />; }\n",
            "src/Panel.tsx",
        );
        assert!(
            tsx_entries.iter().any(|entry| entry.name == "Panel" && entry.signature.starts_with("export function Panel")),
            "{tsx_entries:?}"
        );

        let js = r#"
function boot(port) { return port; }
class WindowState {
  refresh() { return 1; }
}
const render = () => 0;
"#;
        let js_entries = extract_symbols(Lang::JavaScript, js, "web/app.js");
        assert!(js_entries.iter().any(|entry| entry.name == "boot" && entry.kind == SymbolKind::Function));
        assert!(js_entries.iter().any(|entry| entry.name == "refresh" && entry.kind == SymbolKind::Method && entry.qualified_name == "WindowState.refresh"));
        assert!(js_entries.iter().any(|entry| entry.name == "render" && entry.kind == SymbolKind::Function));

        let py = r#"
# Top level runner.
def run(task):
    """Start a task."""
    return task

class Worker:
    def execute(self):
        return 1
"#;
        let py_entries = extract_symbols(Lang::Python, py, "tool/worker.py");
        let run = py_entries.iter().find(|entry| entry.name == "run").expect("run");
        assert_eq!(run.kind, SymbolKind::Function);
        assert_eq!(run.doc_comment.as_deref(), Some("Top level runner."));
        assert_eq!(run.signature, "def run(task)");
        let execute = py_entries
            .iter()
            .find(|entry| entry.name == "execute")
            .expect("execute");
        assert_eq!(execute.kind, SymbolKind::Method);
        assert_eq!(execute.qualified_name, "Worker.execute");
        assert_eq!(execute.signature, "def execute(self)");
    }

    #[test]
    fn extracts_go_c_and_cpp_definitions() {
        let go = r#"package server

type Server struct {
    port int
}

type Handler interface {
    Serve()
}

const MaxPort = 8080

func Start(port int) error {
    return nil
}

func (s *Server) Stop() error {
    return nil
}
"#;
        let go_entries = extract_symbols(Lang::Go, go, "server.go");
        assert!(go_entries.iter().any(|entry| entry.name == "Server" && entry.kind == SymbolKind::Struct));
        assert!(go_entries.iter().any(|entry| entry.name == "Handler" && entry.kind == SymbolKind::Interface));
        assert!(go_entries.iter().any(|entry| entry.name == "MaxPort" && entry.kind == SymbolKind::Constant));
        assert!(go_entries.iter().any(|entry| entry.name == "Start" && entry.kind == SymbolKind::Function));
        let stop = go_entries.iter().find(|entry| entry.name == "Stop").expect("Stop");
        assert_eq!(stop.kind, SymbolKind::Method);
        assert_eq!(stop.qualified_name, "Server.Stop");

        let c = r#"#define MAX_ITEMS 8

struct Point {
    int x;
};

enum Mode {
    MODE_A
};

typedef int Count;

int add(int a, int b) {
    return a + b;
}
"#;
        let c_entries = extract_symbols(Lang::C, c, "point.c");
        assert!(c_entries.iter().any(|entry| entry.name == "MAX_ITEMS" && entry.kind == SymbolKind::Constant));
        assert!(c_entries.iter().any(|entry| entry.name == "Point" && entry.kind == SymbolKind::Struct));
        assert!(c_entries.iter().any(|entry| entry.name == "Mode" && entry.kind == SymbolKind::Enum));
        assert!(c_entries.iter().any(|entry| entry.name == "Count" && entry.kind == SymbolKind::TypeAlias));
        assert!(c_entries.iter().any(|entry| entry.name == "add" && entry.kind == SymbolKind::Function));

        let cpp = r#"namespace app {

class Service {
public:
    int run(int value) {
        return value;
    }
};

void Service::reset() {
}
}
"#;
        let cpp_entries = extract_symbols(Lang::Cpp, cpp, "service.cpp");
        assert!(cpp_entries.iter().any(|entry| entry.name == "app" && entry.kind == SymbolKind::Module));
        assert!(cpp_entries.iter().any(|entry| entry.name == "Service" && entry.kind == SymbolKind::Class));
        assert!(cpp_entries.iter().any(|entry| entry.name == "run" && entry.kind == SymbolKind::Method));
        let reset = cpp_entries.iter().find(|entry| entry.name == "reset").expect("reset");
        assert_eq!(reset.kind, SymbolKind::Method);
        assert!(reset.qualified_name.contains("reset"));
    }

    #[test]
    fn incremental_indexing_updates_deletes_and_skips_unchanged_files() {
        let dir = fixture(
            "incremental",
            &[
                ("src/lib.rs", "pub fn alpha() {}\n"),
                ("src/other.rs", "pub struct Beta;\n"),
            ],
        );
        let (_cache, store) = store();
        let root = dir.path().to_string_lossy().to_string();

        let first = store.index_workspace(&root, false, None).expect("first index");
        assert_eq!(first.files_indexed, 2);
        assert_eq!(first.files_unchanged, 0);
        assert_eq!(first.symbol_count, 2);

        let second = store.index_workspace(&root, false, None).expect("second index");
        assert_eq!(second.files_indexed, 0);
        assert_eq!(second.files_unchanged, 2);
        assert_eq!(second.symbol_count, 2);

        // Modify one file: only that file is parsed again.
        fs::write(
            dir.path().join("src/lib.rs"),
            "pub fn alpha() {}\npub fn gamma() {}\n",
        )
        .expect("modify");
        let third = store.index_workspace(&root, false, None).expect("third index");
        assert_eq!(third.files_indexed, 1);
        assert_eq!(third.files_unchanged, 1);
        let outline = store.get_file_outline(&root, "src/lib.rs").expect("outline");
        assert!(outline.iter().any(|entry| entry.name == "gamma"));

        // Single-file refresh updates immediately without walking the tree.
        fs::write(
            dir.path().join("src/other.rs"),
            "pub struct Beta;\npub fn delta() -> usize { 1 }\n",
        )
        .expect("modify other");
        let count = store
            .reindex_single_file(&root, "src/other.rs")
            .expect("refresh");
        assert_eq!(count, 2);
        let outline = store.get_file_outline(&root, "src/other.rs").expect("outline");
        assert!(outline.iter().any(|entry| entry.name == "delta"));

        // Deleting a file removes its symbols.
        fs::remove_file(dir.path().join("src/other.rs")).expect("delete");
        let count = store.reindex_single_file(&root, "src/other.rs").expect("refresh delete");
        assert_eq!(count, 0);
        assert!(store.get_file_outline(&root, "src/other.rs").expect("outline").is_empty());
        // The single-file refresh already removed it from the cached index.
        let fourth = store.index_workspace(&root, false, None).expect("fourth index");
        assert_eq!(fourth.files_removed, 0);
        assert_eq!(fourth.symbol_count, 2);
        // A full pass notices a deleted file that was not refreshed first.
        fs::remove_file(dir.path().join("src/lib.rs")).expect("delete lib");
        let fifth = store.index_workspace(&root, false, None).expect("fifth index");
        assert_eq!(fifth.files_removed, 1);
        assert_eq!(fifth.symbol_count, 0);
    }

    #[test]
    fn fresh_store_loads_persisted_cache() {
        let dir = fixture("cache", &[("main.py", "def main():\n    return 0\n")]);
        let cache = tempfile::tempdir().expect("cache");
        let root = dir.path().to_string_lossy().to_string();
        {
            let store = SymbolIndexStore::new(cache.path().to_path_buf());
            let stats = store.index_workspace(&root, false, None).expect("index");
            assert_eq!(stats.files_indexed, 1);
            let canonical = fs::canonicalize(dir.path()).expect("canon");
            assert!(store.cache_path(&canonical).exists());
        }
        let reopened = SymbolIndexStore::new(cache.path().to_path_buf());
        let results = reopened.search_symbols(&root, "main", None, None).expect("search cached");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].name, "main");
        reopened.clear_cache(&root).expect("clear");
        assert!(!reopened.is_indexed(&root));
    }

    #[test]
    fn search_ranking_prefers_exact_then_prefix_then_substring() {
        let dir = fixture(
            "ranking",
            &[(
                "src/lib.rs",
                "pub fn run() {}\npub fn run_task() {}\npub fn pre_run() {}\npub fn long_runner_name() {}\n",
            )],
        );
        let (_cache, store) = store();
        let root = dir.path().to_string_lossy().to_string();
        let results = store.search_symbols(&root, "run", None, None).expect("search");
        let names: Vec<&str> = results.iter().map(|entry| entry.name.as_str()).collect();
        assert_eq!(names[0], "run");
        assert_eq!(names[1], "run_task");
        assert_eq!(names[2], "pre_run");
        assert!(names.contains(&"long_runner_name"));
        let methods = store
            .search_symbols(&root, "run", Some("function"), Some(2))
            .expect("filtered");
        assert_eq!(methods.len(), 2);
        assert_eq!(methods[0].name, "run");
    }

    #[test]
    fn repo_map_respects_the_token_budget() {
        let mut source = String::new();
        for index in 0..80 {
            source.push_str(&format!(
                "pub fn exported_function_{index}(value: usize) -> usize {{\n    value + {index}\n}}\n"
            ));
        }
        let dir = fixture("map", &[("src/big.rs", source.as_str())]);
        let (_cache, store) = store();
        let root = dir.path().to_string_lossy().to_string();
        let map = store.get_repo_map(&root, Some(64)).expect("map");
        assert!(!map.is_empty());
        assert!(
            map.chars().count() <= 64 * CHARS_PER_TOKEN,
            "map used {} chars for 64 tokens",
            map.chars().count()
        );
        let bigger = store.get_repo_map(&root, Some(400)).expect("bigger map");
        assert!(bigger.chars().count() > map.chars().count());
        assert!(bigger.chars().count() <= 400 * CHARS_PER_TOKEN);
        assert!(bigger.contains("src/big.rs"));
        assert!(bigger.contains("L1-3"));
    }

    #[test]
    fn repo_map_keeps_strict_low_budgets_and_prefers_exported_symbols() {
        let dir = fixture(
            "exports",
            &[("src/lib.rs", "pub fn public_api() {}\nfn hidden_helper() {}\n")],
        );
        let (_cache, store) = store();
        let root = dir.path().to_string_lossy().to_string();
        let map = store.get_repo_map(&root, Some(200)).expect("map");
        assert!(map.contains("public_api"), "{map}");
        assert!(!map.contains("hidden_helper"), "{map}");
        let tiny = store.get_repo_map(&root, Some(10)).expect("tiny");
        assert!(
            tiny.chars().count() <= 10 * CHARS_PER_TOKEN,
            "tiny map used {} chars for 10 tokens",
            tiny.chars().count()
        );
        assert!(store.get_repo_map(&root, Some(0)).expect("zero").is_empty());
    }

    #[test]
    fn non_exported_typescript_is_not_counted_as_exported() {
        let dir = fixture(
            "ts-exports",
            &[(
                "src/app.ts",
                "export function visible() {}\nfunction internal() {}\n",
            )],
        );
        let (_cache, store) = store();
        let root = dir.path().to_string_lossy().to_string();
        let map = store.get_repo_map(&root, Some(200)).expect("map");
        assert!(map.contains("visible"), "{map}");
        assert!(!map.contains("internal"), "{map}");
    }

    #[test]
    fn corrupted_cache_is_rebuilt_from_source() {
        let dir = fixture("corrupt", &[("src/lib.rs", "pub fn rebuilt() {}\n")]);
        let cache = tempfile::tempdir().expect("cache");
        let root = dir.path().to_string_lossy().to_string();
        let canonical = fs::canonicalize(dir.path()).expect("canon");
        {
            let store = SymbolIndexStore::new(cache.path().to_path_buf());
            store.index_workspace(&root, false, None).expect("index");
            fs::write(store.cache_path(&canonical), b"not gzip json").expect("corrupt");
        }
        let reopened = SymbolIndexStore::new(cache.path().to_path_buf());
        let results = reopened
            .search_symbols(&root, "rebuilt", None, None)
            .expect("rebuilt search");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].name, "rebuilt");
    }

    #[test]
    fn progress_callback_reports_phases_and_totals() {
        let dir = fixture(
            "progress",
            &[
                ("src/a.rs", "pub fn alpha() {}\n"),
                ("src/b.ts", "export function beta() {}\n"),
            ],
        );
        let (_cache, store) = store();
        let root = dir.path().to_string_lossy().to_string();
        let events = std::cell::RefCell::new(Vec::new());
        let stats = store
            .index_workspace(&root, false, Some(&|event| events.borrow_mut().push(event)))
            .expect("index");
        let events = events.into_inner();
        assert_eq!(events.first().map(|event| event.phase.as_str()), Some("scanning"));
        assert_eq!(events.first().map(|event| event.total_files), Some(2));
        assert!(events.iter().any(|event| event.phase == "indexing"));
        assert!(events.iter().any(|event| event.phase == "writing"));
        let last = events.last().expect("done event");
        assert_eq!(last.phase, "done");
        assert_eq!(last.indexed_files, 2);
        assert_eq!(last.total_files, 2);
        assert_eq!(last.symbol_count, stats.symbol_count);
    }

    #[test]
    fn repo_map_skips_ignored_directories_and_large_files() {
        let big = "fn huge() {}\n".repeat(MAX_SOURCE_FILE_BYTES as usize / 10 + 10);
        let dir = fixture(
            "ignored",
            &[
                ("src/keep.rs", "pub fn keep() {}\n"),
                ("node_modules/pkg/index.js", "export function nope() {}\n"),
                (".hidden/secret.ts", "export function hidden() {}\n"),
                ("target/build.rs", "pub fn built() {}\n"),
                ("src/large.rs", big.as_str()),
            ],
        );
        let (_cache, store) = store();
        let root = dir.path().to_string_lossy().to_string();
        let stats = store.index_workspace(&root, false, None).expect("index");
        assert_eq!(stats.files_indexed, 1);
        let results = store.search_symbols(&root, "", None, None).expect("all");
        let names: Vec<&str> = results.iter().map(|entry| entry.name.as_str()).collect();
        assert_eq!(names, vec!["keep"]);
    }

    #[cfg(unix)]
    #[test]
    fn symlink_escape_is_rejected_and_not_indexed() {
        use std::os::unix::fs::symlink;
        let outside = fixture("outside", &[("outside.rs", "pub fn escaped() {}\n")]);
        let dir = fixture("link-root", &[("src/inside.rs", "pub fn inside() {}\n")]);
        let link = dir.path().join("src/escape.rs");
        symlink(outside.path().join("outside.rs"), &link).expect("symlink");
        let (_cache, store) = store();
        let root = dir.path().to_string_lossy().to_string();
        let error = store
            .reindex_single_file(&root, "src/escape.rs")
            .expect_err("symlink escape must be rejected");
        assert!(error.to_string().to_lowercase().contains("outside") || error.to_string().contains("workspace"), "{error}");
        let stats = store.index_workspace(&root, false, None).expect("index");
        assert_eq!(stats.symbol_count, 1);
        let results = store.search_symbols(&root, "escaped", None, None).expect("search");
        assert!(results.is_empty());
    }

    fn wait_until(timeout: Duration, mut check: impl FnMut() -> bool) -> bool {
        let started = std::time::Instant::now();
        while started.elapsed() < timeout {
            if check() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        check()
    }

    #[test]
    fn watcher_refreshes_external_changes_and_skips_unchanged_content() {
        let dir = fixture(
            "watch",
            &[
                ("src/a.rs", "pub fn before() {}\n"),
                ("src/b.rs", "pub fn steady() {}\n"),
            ],
        );
        let cache = tempfile::tempdir().expect("cache");
        let events = Arc::new(Mutex::new(Vec::<SymbolIndexProgress>::new()));
        let sink_events = Arc::clone(&events);
        let store = Arc::new(
            SymbolIndexStore::new(cache.path().to_path_buf()).with_progress_sink(move |event| {
                if let Ok(mut list) = sink_events.lock() {
                    list.push(event);
                }
            }),
        );
        let root = dir.path().to_string_lossy().to_string();
        let canonical_root = fs::canonicalize(dir.path()).expect("canonical root");
        let stats = store.index_workspace(&root, false, None).expect("index");
        assert_eq!(stats.symbol_count, 2);
        store.watch_workspace(&root).expect("watch");
        store.watch_workspace(&root).expect("watch is idempotent");

        // Rewriting the same bytes changes mtime, not content: no reparse or event.
        fs::write(dir.path().join("src/a.rs"), "pub fn before() {}\n").expect("rewrite");
        std::thread::sleep(Duration::from_millis(700));
        assert!(
            events.lock().expect("events").is_empty(),
            "unchanged content must not reparse or emit"
        );
        let again = store.index_workspace(&root, false, None).expect("incremental");
        assert_eq!(again.files_indexed, 0);
        assert_eq!(again.files_unchanged, 2);

        // An external edit refreshes the index entry for that file.
        fs::write(dir.path().join("src/a.rs"), "pub fn after() {}\n").expect("external edit");
        assert!(
            wait_until(Duration::from_secs(5), || {
                store
                    .search_symbols(&root, "after", None, None)
                    .map(|entries| entries.len() == 1 && entries[0].name == "after")
                    .unwrap_or(false)
            }),
            "watcher did not refresh an external edit"
        );
        assert!(store
            .search_symbols(&root, "before", None, None)
            .expect("old search")
            .is_empty());
        assert_eq!(
            store
                .search_symbols(&root, "steady", None, None)
                .expect("steady")
                .len(),
            1
        );
        let done = events
            .lock()
            .expect("events")
            .last()
            .cloned()
            .expect("done event");
        assert_eq!(done.phase, "done");
        assert_eq!(done.symbol_count, 2);
        assert_eq!(done.workspace_root, canonical_root.to_string_lossy());

        // External deletion removes the file's symbols.
        fs::remove_file(dir.path().join("src/a.rs")).expect("delete");
        assert!(
            wait_until(Duration::from_secs(5), || {
                store
                    .search_symbols(&root, "after", None, None)
                    .map(|entries| entries.is_empty())
                    .unwrap_or(false)
            }),
            "watcher did not remove symbols for a deleted file"
        );

        // Ignored directory events must not index or trigger a refresh.
        let before_ignored = events.lock().expect("events").len();
        fs::create_dir_all(dir.path().join("node_modules/pkg")).expect("ignored dir");
        fs::write(
            dir.path().join("node_modules/pkg/x.js"),
            "export function ignored() {}\n",
        )
        .expect("ignored file");
        std::thread::sleep(Duration::from_millis(600));
        assert!(store
            .search_symbols(&root, "ignored", None, None)
            .expect("ignored search")
            .is_empty());
        assert_eq!(events.lock().expect("events").len(), before_ignored);
    }

    #[test]
    fn watcher_switches_with_the_active_workspace() {
        let dir_a = fixture("watch-a", &[("src/a.rs", "pub fn first_a() {}\n")]);
        let dir_b = fixture("watch-b", &[("src/b.rs", "pub fn first_b() {}\n")]);
        let cache = tempfile::tempdir().expect("cache");
        let events = Arc::new(Mutex::new(Vec::<SymbolIndexProgress>::new()));
        let sink_events = Arc::clone(&events);
        let store = Arc::new(
            SymbolIndexStore::new(cache.path().to_path_buf()).with_progress_sink(move |event| {
                if let Ok(mut list) = sink_events.lock() {
                    list.push(event);
                }
            }),
        );
        let root_a = dir_a.path().to_string_lossy().to_string();
        let root_b = dir_b.path().to_string_lossy().to_string();
        let canonical_b = fs::canonicalize(dir_b.path()).expect("canonical b");
        store.index_workspace(&root_a, false, None).expect("index a");
        store.index_workspace(&root_b, false, None).expect("index b");
        store.watch_workspace(&root_a).expect("watch a");
        store.watch_workspace(&root_b).expect("watch b");

        // The old workspace is no longer watched after the switch.
        fs::write(dir_a.path().join("src/a.rs"), "pub fn second_a() {}\n").expect("edit a");
        std::thread::sleep(Duration::from_millis(600));
        assert!(store
            .search_symbols(&root_a, "second_a", None, None)
            .expect("search a")
            .is_empty());
        assert!(events.lock().expect("events").is_empty());

        fs::write(dir_b.path().join("src/b.rs"), "pub fn second_b() {}\n").expect("edit b");
        assert!(
            wait_until(Duration::from_secs(5), || {
                store
                    .search_symbols(&root_b, "second_b", None, None)
                    .map(|entries| entries.len() == 1)
                    .unwrap_or(false)
            }),
            "active workspace watcher did not refresh"
        );
        let done = events
            .lock()
            .expect("events")
            .last()
            .cloned()
            .expect("done event");
        assert_eq!(done.workspace_root, canonical_b.to_string_lossy());

        // Stopping the active workspace also drops its watcher.
        store.unwatch_workspace(&root_b).expect("unwatch b");
        let before = events.lock().expect("events").len();
        fs::write(dir_b.path().join("src/b.rs"), "pub fn third_b() {}\n").expect("edit b again");
        std::thread::sleep(Duration::from_millis(600));
        assert!(store
            .search_symbols(&root_b, "third_b", None, None)
            .expect("search b")
            .is_empty());
        assert_eq!(events.lock().expect("events").len(), before);
    }

    #[test]
    fn unwatch_workspace_removes_watcher_after_folder_is_deleted() {
        let dir = fixture("watch-deleted", &[("src/a.rs", "pub fn gone() {}\n")]);
        let cache = tempfile::tempdir().expect("cache");
        let store = Arc::new(SymbolIndexStore::new(cache.path().to_path_buf()));
        let root = dir.path().to_string_lossy().to_string();
        let canonical = fs::canonicalize(dir.path()).expect("canonical root");
        store.index_workspace(&root, false, None).expect("index");
        store.watch_workspace(&root).expect("watch");
        assert!(store.watchers.lock().expect("watchers").contains_key(&canonical));

        fs::remove_dir_all(dir.path()).expect("delete workspace");
        assert!(!dir.path().exists());
        assert!(store.watchers.lock().expect("watchers").contains_key(&canonical));

        store
            .unwatch_workspace(&root)
            .expect("unwatch deleted workspace");
        assert!(store.watchers.lock().expect("watchers").is_empty());
        // A second call is harmless and still succeeds without the folder.
        store
            .unwatch_workspace(&root)
            .expect("unwatch deleted workspace again");
    }

    #[test]
    fn check_syntax_errors_reports_first_error_for_supported_extensions() {
        let broken = [
            ("bad.rs", "fn main( {\n"),
            ("bad.ts", "function run( {\n"),
            ("bad.tsx", "const view = <div>;\n"),
            ("bad.js", "function run( {\n"),
            ("bad.jsx", "function run( {\n"),
            ("bad.py", "def run(:\n    pass\n"),
            ("bad.go", "package main\nfunc run( {\n"),
            ("bad.c", "int main( {\n"),
            ("bad.cpp", "int main( {\n"),
        ];
        for (name, source) in broken {
            let location = check_syntax_errors(Path::new(name), source)
                .unwrap_or_else(|| panic!("{name} should report a syntax error"));
            assert!(
                location.starts_with("line ") && location.contains(", col "),
                "{name}: {location}"
            );
        }
        let valid = [
            ("ok.rs", "fn main() {}\n"),
            ("ok.ts", "function run(): number { return 1; }\n"),
            ("ok.tsx", "const view = <div>ok</div>;\n"),
            ("ok.js", "function run() { return 1; }\n"),
            ("ok.jsx", "const view = <div>ok</div>;\n"),
            ("ok.py", "def run():\n    return 1\n"),
            ("ok.go", "package main\nfunc run() {}\n"),
            ("ok.c", "int main(void) { return 0; }\n"),
            ("ok.cpp", "int main() { return 0; }\n"),
        ];
        for (name, source) in valid {
            assert!(
                check_syntax_errors(Path::new(name), source).is_none(),
                "{name} should be valid"
            );
        }
        assert!(check_syntax_errors(Path::new("notes.txt"), "anything ((( ").is_none());
    }
}
