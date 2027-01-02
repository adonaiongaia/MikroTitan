use std::{
    collections::{BTreeMap, HashMap},
    hash::{Hash, Hasher},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, OnceLock,
    },
    time::{Duration, Instant},
};

use base64::Engine as _;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tauri::{AppHandle, Emitter, Manager};
use tokio::io::AsyncWriteExt;

use crate::{
    converter::{ConvertRequest, ConverterManager},
    error::{AppError, AppResult},
    settings::{AppSettings, SettingsStore},
};

const USER_AGENT: &str = concat!(
    "MikroTitan/",
    env!("CARGO_PKG_VERSION"),
    " (+https://github.com/prabanta-dev/janas)"
);
const HF_API: &str = "https://huggingface.co/api/models";
const HF_RESOLVE: &str = "https://huggingface.co";

#[derive(Debug, Clone, Serialize)]
pub struct HfFile {
    pub path: String,
    pub size: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct HfQuant {
    pub quant: String,
    pub files: Vec<HfFile>,
    pub size_bytes: u64,
    /// `gguf` for convertible weights, `jns` for a pre-converted Janas build.
    pub format: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct HfMtpFile {
    pub path: String,
    pub size: u64,
    pub quant: String,
    /// `gguf` or `jns`; the download picker only offers the main build's format.
    pub format: String,
    /// The MTP head the dialog selects by default for this format.
    pub recommended: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct HfMmprojFile {
    pub path: String,
    pub size: u64,
    pub quant: String,
    /// `gguf` for llama.cpp mmproj, `jns` for Janas `.vision.jns`.
    pub format: String,
    /// The projector the dialog selects by default for this format.
    pub recommended: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct HfLoraFile {
    pub path: String,
    pub size: u64,
    pub quant: String,
    /// The adapter build the dialog selects by default (f16, then bf16).
    pub recommended: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct HfDraftHint {
    pub repo_id: String,
    pub size_label: String,
    pub reason: String,
}

/// A repository split into the parts a smart bundle needs: main quantizations,
/// vision projectors and an optional tiny sibling draft model.
#[derive(Debug, Clone, Serialize)]
pub struct HfRepoBundles {
    pub repo: String,
    /// `base`, `lora` or `mixed`, from the Hub tags and the file tree.
    pub repo_kind: String,
    pub quants: Vec<HfQuant>,
    pub available_mmproj: Vec<HfMmprojFile>,
    pub recommended_mmproj: Option<String>,
    /// Detached MTP heads (`mtp-*.gguf`), which llama.cpp needs beside a
    /// target model that has no built-in NextN layers.
    pub available_mtp: Vec<HfMtpFile>,
    pub recommended_mtp: Option<String>,
    /// LoRA adapter GGUFs, kept apart from the base quantizations.
    pub available_loras: Vec<HfLoraFile>,
    /// The base model the repository names in its card or tags.
    pub base_model_hint: Option<String>,
    /// Library base models that look compatible with `base_model_hint`.
    pub matching_local_bases: Vec<String>,
    pub draft_hint: Option<HfDraftHint>,
}

#[derive(Debug, Clone, Serialize)]
pub struct HfModel {
    pub id: String,
    pub author: String,
    pub name: String,
    pub downloads: u64,
    pub likes: u64,
    pub pipeline_tag: Option<String>,
    pub tags: Vec<String>,
    pub parameters: Option<u64>,
    pub last_modified: Option<String>,
    pub quants: Vec<HfQuant>,
    /// `base`, `lora` or `mixed`.
    pub repo_kind: String,
    /// `cardData.base_model` or a `base_model:*` tag.
    pub base_model_hint: Option<String>,
    /// `cardData.license`, or the `license:*` tag.
    pub license: Option<String>,
    /// `cardData.language`, or the `language:*` tags.
    pub languages: Vec<String>,
    /// `cardData.datasets`.
    pub datasets: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SearchRequest {
    #[serde(default)]
    pub query: String,
    #[serde(default)]
    pub gguf_only: bool,
    #[serde(default = "default_limit")]
    pub limit: u32,
    /// `all`, `base` or `lora`. An unknown value behaves like `all`.
    #[serde(default = "default_filter_mode")]
    pub filter_mode: String,
}

fn default_limit() -> u32 {
    24
}

fn default_filter_mode() -> String {
    "all".into()
}

/// The three marketplace filters. Anything else is treated as `all`.
fn normalize_filter_mode(value: &str) -> &'static str {
    match value.trim().to_ascii_lowercase().as_str() {
        "base" => "base",
        "lora" | "loras" => "lora",
        _ => "all",
    }
}

#[derive(Debug, Deserialize)]
struct ApiModel {
    id: String,
    #[serde(default)]
    author: Option<String>,
    #[serde(default)]
    downloads: Option<u64>,
    #[serde(default)]
    likes: Option<u64>,
    #[serde(default)]
    pipeline_tag: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    last_modified: Option<String>,
    #[serde(default)]
    safetensors: Option<SafetensorsInfo>,
    /// The model card fields, used only to read `base_model`. Kept as a raw
    /// JSON value because the Hub returns a string, a list or a list of
    /// objects for the same field, and a strict type would drop the whole
    /// search page.
    #[serde(default, rename = "cardData")]
    card_data: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct SafetensorsInfo {
    #[serde(default)]
    total: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
struct TreeEntry {
    #[serde(rename = "type", default)]
    kind: Option<String>,
    path: String,
    #[serde(default)]
    size: Option<u64>,
    #[serde(default)]
    lfs: Option<LfsInfo>,
}

#[derive(Debug, Clone, Deserialize)]
struct LfsInfo {
    #[serde(default)]
    size: Option<u64>,
    #[serde(default)]
    oid: Option<String>,
}

fn metadata_client() -> reqwest::Client {
    reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .timeout(Duration::from_secs(15))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

/// Add the optional access token. Callers in this module build only
/// huggingface.co URLs; reqwest removes the header on cross-host redirects.
fn authorized(builder: reqwest::RequestBuilder, token: &str) -> reqwest::RequestBuilder {
    let token = token.trim();
    if token.is_empty() {
        builder
    } else {
        builder.bearer_auth(token)
    }
}

fn access_error(status: reqwest::StatusCode) -> String {
    if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
        "Hugging Face rate limit reached (HTTP 429). Wait a minute before searching again; this app and your browser share the same limit.".into()
    } else if status == reqwest::StatusCode::UNAUTHORIZED {
        "Hugging Face rejected the access token (HTTP 401). The token may be missing, invalid or expired; update it in Settings, then retry.".into()
    } else if status == reqwest::StatusCode::FORBIDDEN {
        "Hugging Face denied access (HTTP 403). This repository may be gated or private: accept its licence on huggingface.co, then add or update the access token in Settings and retry.".into()
    } else if status == reqwest::StatusCode::NOT_FOUND {
        format!(
            "Hugging Face returned HTTP {status}. The repository or file may be missing, or private and in need of an access token in Settings."
        )
    } else {
        format!("Hugging Face returned HTTP {status}.")
    }
}

fn token_fingerprint(token: &str) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    token.hash(&mut hasher);
    hasher.finish()
}

static SEARCH_CACHE: OnceLock<Mutex<HashMap<String, (Instant, Vec<HfModel>)>>> = OnceLock::new();
const SEARCH_TTL: Duration = Duration::from_secs(180);

/// After a 429, stop sending Hub requests for a while. The limit is shared
/// with the user's browser, and retrying on every keystroke only extends it.
static RATE_LIMITED_UNTIL: OnceLock<Mutex<Option<Instant>>> = OnceLock::new();
const RATE_LIMIT_COOLDOWN: Duration = Duration::from_secs(60);

fn rate_limit_remaining() -> Option<u64> {
    let guard = RATE_LIMITED_UNTIL
        .get_or_init(Default::default)
        .lock()
        .ok()?;
    let until = (*guard)?;
    let now = Instant::now();
    if until > now {
        Some((until - now).as_secs().max(1))
    } else {
        None
    }
}

fn note_rate_limit() {
    if let Ok(mut guard) = RATE_LIMITED_UNTIL.get_or_init(Default::default).lock() {
        *guard = Some(Instant::now() + RATE_LIMIT_COOLDOWN);
    }
}

pub async fn search(request: SearchRequest, token: &str) -> AppResult<Vec<HfModel>> {
    let limit = request.limit.clamp(1, 40);
    let filter_mode = normalize_filter_mode(&request.filter_mode);
    let mut url = format!("{HF_API}?limit={limit}&sort=downloads&direction=-1&full=true");
    let query = request.query.trim();
    if !query.is_empty() {
        url.push_str("&search=");
        url.push_str(&urlencoding::encode(query));
    }
    let only_model_files = request.gguf_only;
    // The repository filter belongs on the Hub query: without it the default
    // page is dominated by non-model repositories and almost nothing survives
    // the local model-file check. Pre-converted `.jns` repositories are picked
    // up by the tag pass below and are not tagged `gguf`. The LoRA filter also
    // carries the `lora` tag so the Hub ranks adapter repositories itself.
    if request.gguf_only {
        if filter_mode == "lora" {
            url.push_str("&filter=gguf,lora");
        } else {
            url.push_str("&filter=gguf");
        }
    }
    let cache_key = format!(
        "{query}|{}|{limit}|{filter_mode}|{:x}",
        request.gguf_only,
        token_fingerprint(token)
    );
    if let Ok(guard) = SEARCH_CACHE.get_or_init(Default::default).lock() {
        if let Some((at, cached)) = guard.get(&cache_key) {
            if at.elapsed() < SEARCH_TTL {
                return Ok(cached.clone());
            }
        }
    }
    if let Some(seconds) = rate_limit_remaining() {
        return Err(AppError::message(format!(
            "Hugging Face rate limit reached (HTTP 429). The app is backing off for about {seconds}s; cached results still work. Your browser shares this limit."
        )));
    }

    let client = metadata_client();
    // `filter=gguf` hid every pre-converted Janas repository: they hold `.jns`
    // files and are tagged `janas`, not `gguf`. Run the plain query, then a
    // tag-scoped one so a low-download `*-JNS` repository still surfaces when
    // its model family is searched. The tag pass is best-effort; every result
    // gets its tree inspected below anyway.
    let mut queries = vec![url];
    if !query.is_empty() {
        let mut janas = format!(
            "{HF_API}?limit={}&sort=downloads&direction=-1&full=true&filter=janas&search=",
            limit.min(12)
        );
        janas.push_str(&urlencoding::encode(query));
        queries.push(janas);
    }
    // Many adapter repositories are not tagged `lora`, so a strict tag query
    // hides them. A best-effort "<query> lora" pass finds those by name; the
    // local classification below still decides what each result is.
    if filter_mode == "lora" && !query.is_empty() {
        let mut lora = format!(
            "{HF_API}?limit={}&sort=downloads&direction=-1&full=true&filter=gguf&search=",
            limit.min(16)
        );
        lora.push_str(&urlencoding::encode(&format!("{query} lora")));
        queries.push(lora);
    }

    let mut models: Vec<ApiModel> = Vec::new();
    for (index, url) in queries.iter().enumerate() {
        let response = authorized(client.get(url), token)
            .send()
            .await
            .map_err(|err| AppError::message(format!("Hugging Face search failed: {err}")))?;
        if !response.status().is_success() {
            let status = response.status();
            if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
                note_rate_limit();
            }
            if index == 0 {
                return Err(AppError::message(access_error(status)));
            }
            continue;
        }
        let batch: Vec<ApiModel> = match response.json().await {
            Ok(batch) => batch,
            // The tag pass is optional; a malformed reply must not hide the
            // ordinary search results.
            Err(_) if index > 0 => continue,
            Err(err) => {
                return Err(AppError::message(format!(
                    "Could not read the Hugging Face response: {err}"
                )))
            }
        };
        models.extend(batch);
    }
    let mut seen = std::collections::HashSet::new();
    models.retain(|model| seen.insert(model.id.clone()));

    let mut enriched = futures_util::stream::iter(models.into_iter().map(|model| {
        let client = client.clone();
        let token = token.to_string();
        async move {
            // One tree read supplies the quants, the repository kind and the
            // LoRA list. It comes from the shared tree cache.
            let entries = fetch_tree_from(&client, HF_API, &model.id, &token)
                .await
                .unwrap_or_default();
            let quants = build_quants(entries.clone());
            let repo_kind = classify_repo_kind(&model.tags, &entries);
            let base_model_hint = extract_base_model_hint(&model.tags, model.card_data.as_ref());
            let license = extract_license(&model.tags, model.card_data.as_ref());
            let languages = extract_languages(&model.tags, model.card_data.as_ref());
            let datasets = extract_datasets(model.card_data.as_ref());
            let author = model
                .author
                .clone()
                .or_else(|| model.id.split('/').next().map(str::to_string))
                .unwrap_or_else(|| "unknown".into());
            let name = model
                .id
                .split('/')
                .nth(1)
                .map(str::to_string)
                .unwrap_or_else(|| model.id.clone());
            HfModel {
                id: model.id,
                author,
                name,
                downloads: model.downloads.unwrap_or(0),
                likes: model.likes.unwrap_or(0),
                pipeline_tag: model.pipeline_tag,
                tags: model.tags,
                parameters: model.safetensors.and_then(|info| info.total),
                last_modified: model.last_modified,
                quants,
                repo_kind,
                base_model_hint,
                license,
                languages,
                datasets,
            }
        }
    }))
    // Eight concurrent tree reads made a short search burst look like abuse
    // to the Hub. Four stays responsive without tripping the rate limit.
    .buffer_unordered(4)
    .collect::<Vec<HfModel>>()
    .await;

    // A LoRA-only repository has no base quantization to download. It is
    // still a valid result under the LoRA and All filters, because its
    // adapters are listed in the download dialog.
    if only_model_files {
        enriched.retain(|model| !model.quants.is_empty() || model.repo_kind != "base");
    }
    match filter_mode {
        "lora" => enriched.retain(|model| model.repo_kind != "base"),
        "base" => enriched.retain(|model| model.repo_kind == "base" || model.repo_kind == "mixed"),
        _ => {}
    }
    enriched.sort_by(|a, b| b.downloads.cmp(&a.downloads));
    if let Ok(mut guard) = SEARCH_CACHE.get_or_init(Default::default).lock() {
        if guard.len() > 64 {
            guard.clear();
        }
        guard.insert(cache_key, (Instant::now(), enriched.clone()));
    }
    Ok(enriched)
}

pub async fn list_quants(repo: String, token: &str) -> AppResult<Vec<HfQuant>> {
    validate_repo(&repo)?;
    let client = metadata_client();
    fetch_quants(&client, &repo, token)
        .await
        .map_err(|err| AppError::message(format!("Could not list this model's files: {err}")))
}

/// A `janas-get` catalog id resolved to its repository, with the files the
/// download dialog needs. A pre-converted entry lists `.jns` files only; those
/// never go through `gguf2jns`.
#[derive(Debug, Clone, Serialize)]
pub struct CatalogListing {
    pub repo: String,
    pub quants: Vec<HfQuant>,
}

pub async fn catalog_quants(id: String, token: &str) -> AppResult<CatalogListing> {
    let entry = *crate::janas_catalog::resolve(&id)
        .ok_or_else(|| AppError::message(format!("`{id}` is not in the model catalog.")))?;
    let repo = entry.repo.to_string();
    let client = metadata_client();
    let quants = fetch_quants(&client, &repo, token)
        .await
        .map_err(|err| AppError::message(format!("Could not list this model's files: {err}")))?;
    Ok(CatalogListing { repo, quants })
}

/// The readable part of a repository's model card, fetched only when the user
/// opens the details view. The YAML header stays on the Hub; the prose below
/// it is enough to judge the model.
#[derive(Debug, Clone, Serialize)]
pub struct HfModelCard {
    pub repo: String,
    pub readme: String,
    /// The README was larger than the cap and is cut.
    pub truncated: bool,
}

const HF_MAX_CARD_BYTES: usize = 256 * 1024;
const HF_MAX_CARD_CHARS: usize = 120_000;
const CARD_TTL: Duration = Duration::from_secs(600);
static CARD_CACHE: OnceLock<Mutex<HashMap<String, (Instant, HfModelCard)>>> = OnceLock::new();

pub async fn model_card(repo: String, token: &str) -> AppResult<HfModelCard> {
    validate_repo(&repo)?;
    let cache_key = format!("{repo}|{:x}", token_fingerprint(token));
    if let Ok(guard) = CARD_CACHE.get_or_init(Default::default).lock() {
        if let Some((at, cached)) = guard.get(&cache_key) {
            if at.elapsed() < CARD_TTL {
                return Ok(cached.clone());
            }
        }
    }
    let client = metadata_client();
    let card = fetch_model_card(&client, &repo, token).await?;
    if let Ok(mut guard) = CARD_CACHE.get_or_init(Default::default).lock() {
        guard.insert(cache_key, (Instant::now(), card.clone()));
    }
    Ok(card)
}

async fn fetch_model_card(
    client: &reqwest::Client,
    repo: &str,
    token: &str,
) -> AppResult<HfModelCard> {
    let url = format!("{HF_RESOLVE}/{repo}/raw/main/README.md");
    let response = authorized(client.get(url), token)
        .header(reqwest::header::ACCEPT, "text/plain")
        .send()
        .await
        .map_err(|err| AppError::message(format!("Could not reach the model card: {err}")))?;
    let status = response.status();
    // A repository without a card is not an error: the facts still help.
    if status == reqwest::StatusCode::NOT_FOUND {
        return Ok(HfModelCard {
            repo: repo.to_string(),
            readme: String::new(),
            truncated: false,
        });
    }
    if !status.is_success() {
        if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
            note_rate_limit();
        }
        return Err(AppError::message(access_error(status)));
    }

    let mut body = Vec::new();
    let mut truncated = false;
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk
            .map_err(|err| AppError::message(format!("Could not read the model card: {err}")))?;
        let room = HF_MAX_CARD_BYTES.saturating_sub(body.len());
        if chunk.len() > room {
            body.extend_from_slice(&chunk[..room]);
            truncated = true;
            break;
        }
        body.extend_from_slice(&chunk);
    }

    let text = String::from_utf8_lossy(&body);
    let prose = strip_frontmatter(&text);
    let prose = prose.trim();
    let readme = if prose.chars().count() > HF_MAX_CARD_CHARS {
        truncated = true;
        truncate_chars(prose, HF_MAX_CARD_CHARS)
    } else {
        prose.to_string()
    };
    Ok(HfModelCard {
        repo: repo.to_string(),
        readme,
        truncated,
    })
}

/// Drop the YAML metadata block that starts a Hugging Face README. A card
/// without a closing marker is left whole.
fn strip_frontmatter(text: &str) -> &str {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut lines = text.split_inclusive('\n');
    let Some(first) = lines.next() else {
        return text;
    };
    if first.trim_end_matches(&['\r', '\n'][..]) != "---" {
        return text;
    }
    let mut offset = first.len();
    let mut looks_like_yaml = false;
    for line in lines {
        offset += line.len();
        let marker = line.trim_end_matches(&['\r', '\n'][..]);
        if marker == "---" || marker == "..." {
            // Two horizontal rules in a plain README are not frontmatter.
            return if looks_like_yaml {
                &text[offset..]
            } else {
                text
            };
        }
        let trimmed = line.trim();
        if !trimmed.is_empty() && trimmed.contains(':') {
            looks_like_yaml = true;
        }
    }
    text
}

fn truncate_chars(text: &str, max: usize) -> String {
    match text.char_indices().nth(max) {
        Some((index, _)) => text[..index].trim_end().to_string(),
        None => text.to_string(),
    }
}

/// A model card points at screenshots and badges with `https:` addresses,
/// which the app's `img-src` refuses. The backend fetches the bytes instead:
/// the webview policy stays closed, the token never reaches a page, and a
/// gated repository's own images still resolve. The reply is a data URL,
/// which `img-src` already allows.
const HF_MAX_CARD_IMAGE_BYTES: u64 = 5 * 1024 * 1024;
/// A cached picture larger than this is not kept; the cache stays small.
const HF_CARD_IMAGE_CACHE_MAX_CHARS: usize = 2 * 1024 * 1024;
const CARD_IMAGE_TTL: Duration = Duration::from_secs(600);
static CARD_IMAGE_CACHE: OnceLock<Mutex<HashMap<String, (Instant, String)>>> = OnceLock::new();

pub async fn model_card_image(repo: String, url: String, token: &str) -> AppResult<String> {
    validate_repo(&repo)?;
    let target = card_image_url(&url)?;
    let cache_key = format!("{target}|{:x}", token_fingerprint(token));
    if let Ok(guard) = CARD_IMAGE_CACHE.get_or_init(Default::default).lock() {
        if let Some((at, cached)) = guard.get(&cache_key) {
            if at.elapsed() < CARD_IMAGE_TTL {
                return Ok(cached.clone());
            }
        }
    }
    ensure_public_image_host(&target).await?;

    let client = metadata_client();
    let mut request = client
        .get(target.clone())
        .header(reqwest::header::ACCEPT, "image/*");
    // The Hub token belongs to the Hub. Any other image host must not see it.
    if is_hub_host(target.host_str().unwrap_or_default()) {
        request = authorized(request, token);
    }
    let response = request
        .send()
        .await
        .map_err(|err| AppError::message(format!("Could not reach this image: {err}")))?;
    let status = response.status();
    if !status.is_success() {
        if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
            note_rate_limit();
        }
        return Err(AppError::message(image_access_error(status)));
    }
    if response.content_length().unwrap_or(0) > HF_MAX_CARD_IMAGE_BYTES {
        return Err(image_too_large());
    }
    let header_mime = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .map(str::to_string);

    let mut body = Vec::new();
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk =
            chunk.map_err(|err| AppError::message(format!("Could not read this image: {err}")))?;
        if body.len() as u64 + chunk.len() as u64 > HF_MAX_CARD_IMAGE_BYTES {
            return Err(image_too_large());
        }
        body.extend_from_slice(&chunk);
    }

    let mime = card_image_mime(header_mime.as_deref(), &body)
        .ok_or_else(|| AppError::message("That address did not return an image."))?;
    let data_url = format!(
        "data:{mime};base64,{}",
        base64::engine::general_purpose::STANDARD.encode(&body)
    );
    if data_url.len() <= HF_CARD_IMAGE_CACHE_MAX_CHARS {
        if let Ok(mut guard) = CARD_IMAGE_CACHE.get_or_init(Default::default).lock() {
            if guard.len() >= 12 {
                guard.clear();
            }
            guard.insert(cache_key, (Instant::now(), data_url.clone()));
        }
    }
    Ok(data_url)
}

fn image_access_error(status: reqwest::StatusCode) -> String {
    if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
        "Hugging Face rate limit reached (HTTP 429). Wait a minute before you retry.".into()
    } else if matches!(
        status,
        reqwest::StatusCode::UNAUTHORIZED | reqwest::StatusCode::FORBIDDEN
    ) {
        "This image needs access that the saved token does not have.".into()
    } else {
        format!("The image server returned HTTP {status}.")
    }
}

fn image_too_large() -> AppError {
    AppError::message(format!(
        "That image is larger than {} MiB.",
        HF_MAX_CARD_IMAGE_BYTES / (1024 * 1024)
    ))
}

fn card_image_url(raw: &str) -> AppResult<reqwest::Url> {
    let url = reqwest::Url::parse(raw.trim())
        .map_err(|_| AppError::message("That image address is not valid."))?;
    if !matches!(url.scheme(), "http" | "https") || url.host_str().map_or(true, str::is_empty) {
        return Err(AppError::message("Only http and https images can load."));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(AppError::message("That image address is not valid."));
    }
    Ok(url)
}

/// A model card is untrusted text. Refuse image hosts that point into this
/// machine or the local network, so a card cannot make the app probe them.
async fn ensure_public_image_host(url: &reqwest::Url) -> AppResult<()> {
    let host = url
        .host_str()
        .ok_or_else(|| AppError::message("That image address has no host."))?
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_string();
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        return if is_public_ip(ip) {
            Ok(())
        } else {
            Err(image_host_blocked())
        };
    }
    let port = url.port_or_known_default().unwrap_or(443);
    let mut resolved = false;
    for address in tokio::net::lookup_host((host.as_str(), port))
        .await
        .map_err(|_| AppError::message("Could not find this image's server."))?
    {
        resolved = true;
        if !is_public_ip(address.ip()) {
            return Err(image_host_blocked());
        }
    }
    if !resolved {
        return Err(AppError::message("Could not find this image's server."));
    }
    Ok(())
}

fn image_host_blocked() -> AppError {
    AppError::message("That image is on a local or private address, so it was not loaded.")
}

fn is_public_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(ip) => {
            let octets = ip.octets();
            !(ip.is_unspecified()
                || ip.is_loopback()
                || ip.is_private()
                || ip.is_link_local()
                || ip.is_broadcast()
                || ip.is_documentation()
                || ip.is_multicast()
                || octets[0] == 0
                || (octets[0] == 100 && (64..=127).contains(&octets[1]))
                || (octets[0] == 198 && matches!(octets[1], 18 | 19))
                || octets[0] >= 240)
        }
        std::net::IpAddr::V6(ip) => {
            if let Some(mapped) = ip.to_ipv4_mapped() {
                return is_public_ip(std::net::IpAddr::V4(mapped));
            }
            let segments = ip.segments();
            !(ip.is_unspecified()
                || ip.is_loopback()
                || ip.is_multicast()
                || (segments[0] & 0xfe00) == 0xfc00
                || (segments[0] & 0xffc0) == 0xfe80)
        }
    }
}

fn is_hub_host(host: &str) -> bool {
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    host == "huggingface.co"
        || host.ends_with(".huggingface.co")
        || host == "hf.co"
        || host.ends_with(".hf.co")
}

/// Prefer the bytes over the header: a CDN may label a picture as a binary
/// stream, and a card may point at an HTML error page that claims an image.
fn card_image_mime(header: Option<&str>, body: &[u8]) -> Option<String> {
    if let Some(sniffed) = sniff_image_mime(body) {
        return Some(sniffed.to_string());
    }
    let header = header?
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    header.starts_with("image/").then_some(header)
}

fn sniff_image_mime(body: &[u8]) -> Option<&'static str> {
    if body.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Some("image/png");
    }
    if body.starts_with(b"\xff\xd8\xff") {
        return Some("image/jpeg");
    }
    if body.starts_with(b"GIF87a") || body.starts_with(b"GIF89a") {
        return Some("image/gif");
    }
    if body.len() >= 12 && &body[..4] == b"RIFF" && &body[8..12] == b"WEBP" {
        return Some("image/webp");
    }
    if body.len() >= 12 && &body[4..8] == b"ftyp" {
        return match &body[8..12] {
            b"avif" | b"avis" => Some("image/avif"),
            _ => None,
        };
    }
    None
}

pub async fn inspect_repo_bundles(repo: String, token: &str) -> AppResult<HfRepoBundles> {
    validate_repo(&repo)?;
    let client = metadata_client();
    let entries = fetch_tree_from(&client, HF_API, &repo, token)
        .await
        .map_err(|err| AppError::message(format!("Could not inspect this repository: {err}")))?;
    // The tags and the model card say whether this repository holds adapters,
    // and which base they were trained for. The metadata read is best-effort:
    // the file tree alone still classifies the repository.
    let api_model = fetch_api_model(&client, &repo, token).await.ok();
    let tags = api_model
        .as_ref()
        .map(|model| model.tags.clone())
        .unwrap_or_default();
    let base_model_hint = extract_base_model_hint(
        &tags,
        api_model
            .as_ref()
            .and_then(|model| model.card_data.as_ref()),
    );
    let repo_kind = classify_repo_kind(&tags, &entries);
    let quants = build_quants(entries.clone());
    let available_loras = build_lora_files(&entries);
    let mut available_mmproj = build_mmproj_files(&entries);
    // One recommendation per format: llama.cpp and Janas use different files.
    mark_format_recommendations(&mut available_mmproj);
    let recommended_mmproj = available_mmproj
        .iter()
        .find(|projector| projector.format == "gguf" && projector.recommended)
        .or_else(|| available_mmproj.first())
        .map(|projector| projector.path.clone());
    let mut available_mtp = build_mtp_files(&entries);
    mark_format_recommendations(&mut available_mtp);
    let recommended_mtp = available_mtp
        .iter()
        .find(|head| head.format == "gguf" && head.recommended)
        .or_else(|| available_mtp.first())
        .map(|head| head.path.clone());
    // A pure LoRA repository needs no draft hint: nothing here runs alone.
    let draft_hint = if repo_kind == "lora" {
        None
    } else {
        detect_draft_hint(&client, &repo, token).await
    };

    Ok(HfRepoBundles {
        repo,
        repo_kind,
        quants,
        available_mmproj,
        recommended_mmproj,
        available_mtp,
        recommended_mtp,
        available_loras,
        base_model_hint,
        matching_local_bases: Vec::new(),
        draft_hint,
    })
}

/// The Hub's model record for one repository. Used only for `tags` and
/// `cardData`; the token never appears in an error message.
async fn fetch_api_model(
    client: &reqwest::Client,
    repo: &str,
    token: &str,
) -> Result<ApiModel, String> {
    let url = format!("{HF_API}/{repo}");
    let response = authorized(client.get(url), token)
        .timeout(Duration::from_secs(8))
        .send()
        .await
        .map_err(|err| format!("Hugging Face request failed: {err}"))?;
    if !response.status().is_success() {
        return Err(access_error(response.status()));
    }
    response
        .json()
        .await
        .map_err(|err| format!("Unexpected Hugging Face response: {err}"))
}

/// Tokens used to compare a base-model hint with a local file name. Length-1
/// tokens (`3` from `3.1`) are dropped because they match unrelated sizes.
fn descriptor_tokens(text: &str) -> Vec<String> {
    text.to_ascii_lowercase()
        .split(|character: char| !character.is_ascii_alphanumeric())
        .filter(|token| token.len() >= 2)
        .filter(|token| {
            !matches!(
                *token,
                "gguf" | "lora" | "adapter" | "safetensors" | "peft" | "model" | "the"
            )
        })
        .map(str::to_string)
        .collect()
}

fn is_size_token(token: &str) -> bool {
    let digits = token.trim_end_matches(['b', 'm']);
    !digits.is_empty()
        && digits
            .chars()
            .all(|character| character.is_ascii_digit() || character == '.')
        && (token.ends_with('b') || token.ends_with('m'))
}

/// Local base models that plausibly match the repository's `base_model` hint
/// (or, when no hint exists, its own name). Only a runnable GGUF counts, and
/// two shared name tokens are required so one family alone is not a match.
/// A size mismatch (`8b` against `3b`) always rejects the pair.
pub fn matching_local_bases(
    hint: Option<&str>,
    repo: &str,
    library: &[crate::system::LibraryModel],
) -> Vec<String> {
    let descriptor = hint
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| repo.to_string());
    let target = descriptor_tokens(&descriptor);
    if target.is_empty() {
        return Vec::new();
    }
    let target_sizes: Vec<&String> = target.iter().filter(|token| is_size_token(token)).collect();
    let mut matches: Vec<(usize, String)> = library
        .iter()
        .filter(|model| !model.lora && model.format.eq_ignore_ascii_case("GGUF"))
        .filter_map(|model| {
            let haystack = format!("{} {}", model.name, model.architecture);
            let tokens = descriptor_tokens(&haystack);
            let shared = target.iter().filter(|token| tokens.contains(token)).count();
            let sizes: Vec<&String> = tokens.iter().filter(|token| is_size_token(token)).collect();
            if !target_sizes.is_empty()
                && !sizes.is_empty()
                && !sizes.iter().any(|size| target_sizes.contains(size))
            {
                return None;
            }
            let architecture = model.architecture.trim().to_ascii_lowercase();
            let architecture_ok = architecture.is_empty()
                || architecture == "unknown"
                || target.iter().any(|token| *token == architecture);
            (shared >= 2 && architecture_ok).then(|| (shared, model.name.clone()))
        })
        .collect();
    matches.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    matches.into_iter().map(|(_, name)| name).take(5).collect()
}

fn tree_entry_size(entry: &TreeEntry) -> u64 {
    entry
        .lfs
        .as_ref()
        .and_then(|lfs| lfs.size)
        .or(entry.size)
        .unwrap_or(0)
}

fn siblings_from_entries(
    entries: &[TreeEntry],
    extension: &str,
) -> Vec<crate::mtp_head::JnsSibling> {
    let suffix = format!(".{extension}");
    entries
        .iter()
        .filter_map(|entry| {
            let lower = entry.path.to_ascii_lowercase();
            if !lower.ends_with(&suffix) {
                return None;
            }
            Some(crate::mtp_head::JnsSibling {
                name: lower.rsplit('/').next()?.to_string(),
                size_bytes: tree_entry_size(entry),
            })
        })
        .collect()
}

fn jns_siblings_from_entries(entries: &[TreeEntry]) -> Vec<crate::mtp_head::JnsSibling> {
    siblings_from_entries(entries, "jns")
}

fn gguf_siblings_from_entries(entries: &[TreeEntry]) -> Vec<crate::mtp_head::JnsSibling> {
    siblings_from_entries(entries, "gguf")
}

/// Detached MTP heads: `mtp-*.gguf` beside a target, or the separate
/// `<model>-mtp-*.jns` head in a pre-converted Janas repository.
fn build_mtp_files(entries: &[TreeEntry]) -> Vec<HfMtpFile> {
    let jns_siblings = jns_siblings_from_entries(entries);
    let gguf_siblings = gguf_siblings_from_entries(entries);
    let mut heads: Vec<HfMtpFile> = entries
        .iter()
        .filter(|entry| {
            entry
                .kind
                .as_deref()
                .map(|kind| kind == "file")
                .unwrap_or(true)
        })
        .filter(|entry| {
            let lower = entry.path.to_ascii_lowercase();
            let name = lower.rsplit('/').next().unwrap_or(&lower);
            if !lower.ends_with(".gguf") && !lower.ends_with(".jns") {
                return false;
            }
            if lower.ends_with(".jns") {
                crate::mtp_head::is_detached_jns_head(
                    name,
                    tree_entry_size(entry),
                    &jns_siblings,
                )
            } else {
                crate::mtp_head::is_detached_gguf_head(
                    name,
                    tree_entry_size(entry),
                    &gguf_siblings,
                )
            }
        })
        .map(|entry| {
            let lower = entry.path.to_ascii_lowercase();
            let name = lower.rsplit('/').next().unwrap_or(&lower);
            let format = if lower.ends_with(".jns") { "jns" } else { "gguf" };
            HfMtpFile {
                path: entry.path.clone(),
                size: entry
                    .lfs
                    .as_ref()
                    .and_then(|lfs| lfs.size)
                    .or(entry.size)
                    .unwrap_or(0),
                quant: detect_quant(name).unwrap_or_else(|| {
                    if lower.ends_with(".jns") {
                        "JNS".into()
                    } else {
                        "GGUF".into()
                    }
                }),
                format: format.into(),
                recommended: false,
            }
        })
        .collect();
    heads.sort_by(|a, b| {
        a.format
            .cmp(&b.format)
            .then(mtp_rank(&a.quant).cmp(&mtp_rank(&b.quant)))
            .then(a.size.cmp(&b.size))
            .then(a.path.to_lowercase().cmp(&b.path.to_lowercase()))
    });
    heads
}

/// Prefer the Q8_0 head (the format the Qwen MTP releases publish), then
/// reference widths. A head is small, so quality-first is the safe default.
fn mtp_rank(quant: &str) -> usize {
    match quant.to_ascii_uppercase().as_str() {
        "Q8_0" => 0,
        "BF16" => 1,
        "F16" => 2,
        "F32" => 3,
        _ => 9,
    }
}

/// Mark the first ranked entry of each format as that format's recommendation.
/// The download dialog filters by the selected main format before it picks one.
trait FormatRecommendable {
    fn format_key(&self) -> &str;
    fn mark_recommended(&mut self);
}

impl FormatRecommendable for HfMmprojFile {
    fn format_key(&self) -> &str {
        &self.format
    }
    fn mark_recommended(&mut self) {
        self.recommended = true;
    }
}

impl FormatRecommendable for HfMtpFile {
    fn format_key(&self) -> &str {
        &self.format
    }
    fn mark_recommended(&mut self) {
        self.recommended = true;
    }
}

fn mark_format_recommendations<T: FormatRecommendable>(items: &mut [T]) {
    let mut seen = std::collections::HashSet::new();
    for item in items {
        if seen.insert(item.format_key().to_string()) {
            item.mark_recommended();
        }
    }
}

fn build_mmproj_files(entries: &[TreeEntry]) -> Vec<HfMmprojFile> {
    let mut projectors: Vec<HfMmprojFile> = entries
        .iter()
        .filter(|entry| {
            entry
                .kind
                .as_deref()
                .map(|kind| kind == "file")
                .unwrap_or(true)
        })
        .filter(|entry| {
            let lower = entry.path.to_ascii_lowercase();
            (lower.ends_with(".gguf") && lower.contains("mmproj"))
                || crate::jns::is_vision_jns_name(&entry.path)
        })
        .map(|entry| {
            let name = entry.path.rsplit('/').next().unwrap_or(&entry.path);
            let is_jns = crate::jns::is_vision_jns_name(&entry.path);
            HfMmprojFile {
                path: entry.path.clone(),
                size: entry
                    .lfs
                    .as_ref()
                    .and_then(|lfs| lfs.size)
                    .or(entry.size)
                    .unwrap_or(0),
                quant: if is_jns {
                    "JNS".into()
                } else {
                    detect_quant(name).unwrap_or_else(|| "GGUF".into())
                },
                format: if is_jns { "jns".into() } else { "gguf".into() },
                recommended: false,
            }
        })
        .collect();
    projectors.sort_by(|a, b| {
        a.format
            .cmp(&b.format)
            .then(projector_rank(&a.quant).cmp(&projector_rank(&b.quant)))
            .then(a.size.cmp(&b.size))
            .then(a.path.to_lowercase().cmp(&b.path.to_lowercase()))
    });
    projectors
}

/// f16 is the reference projector format; bf16 is equivalent in quality on
/// bf16-trained vision towers; q8_0 is a smaller, slightly lossy fallback.
fn projector_rank(quant: &str) -> usize {
    match quant.to_ascii_uppercase().as_str() {
        "F16" => 0,
        "BF16" => 1,
        "Q8_0" => 2,
        "F32" => 3,
        _ => 9,
    }
}

/// Look for a 0.5B / 1B / 1.5B sibling under the same publisher. This is a
/// hint, not a pairing decision: nothing is downloaded or bound from it.
async fn detect_draft_hint(
    client: &reqwest::Client,
    repo: &str,
    token: &str,
) -> Option<HfDraftHint> {
    let (author, name) = repo.split_once('/')?;
    let term = draft_search_term(name)?;
    let url = format!(
        "{HF_API}?author={}&search={}&limit=50&filter=gguf",
        urlencoding::encode(author),
        urlencoding::encode(&term)
    );
    let response = authorized(client.get(url), token)
        .timeout(Duration::from_secs(8))
        .send()
        .await
        .ok()?;
    if !response.status().is_success() {
        return None;
    }
    let models: Vec<ApiModel> = response.json().await.ok()?;
    models
        .iter()
        .filter(|model| !model.id.eq_ignore_ascii_case(repo))
        .find_map(|model| {
            let size_label = tiny_draft_label(&model.id)?;
            let reason = format!(
                "{} also publishes a {size_label} model in this family; a same-tokenizer draft can speed up generation.",
                author
            );
            Some(HfDraftHint {
                repo_id: model.id.clone(),
                size_label,
                reason,
            })
        })
}

fn tiny_draft_label(model_id: &str) -> Option<String> {
    // Keep the dot inside `0.5b`; splitting on it would break the size token.
    for segment in model_id.to_ascii_lowercase().split(['-', '_', '/']) {
        if matches!(segment, "0.5b" | "1b" | "1.5b") {
            return Some(segment.to_uppercase());
        }
    }
    None
}

fn draft_search_term(name: &str) -> Option<String> {
    let trimmed = name.trim_end_matches("-GGUF").trim_end_matches("-gguf");
    let mut kept: Vec<String> = Vec::new();
    for segment in trimmed.split('-') {
        let lower = segment.to_ascii_lowercase();
        if lower.is_empty() {
            continue;
        }
        if matches!(
            lower.as_str(),
            "gguf" | "instruct" | "it" | "chat" | "base" | "text" | "hf"
        ) {
            continue;
        }
        let starts_with_digit = lower
            .chars()
            .next()
            .map(|character| character.is_ascii_digit())
            .unwrap_or(false);
        let parameter_size = starts_with_digit
            && (lower.ends_with('b')
                || lower
                    .chars()
                    .all(|character| character.is_ascii_digit() || character == '.'));
        if parameter_size {
            continue;
        }
        kept.push(segment.to_string());
    }
    if kept.is_empty() {
        None
    } else {
        Some(kept.join("-"))
    }
}

async fn fetch_quants(
    client: &reqwest::Client,
    repo: &str,
    token: &str,
) -> Result<Vec<HfQuant>, String> {
    fetch_quants_from(client, HF_API, repo, token).await
}

async fn fetch_quants_from(
    client: &reqwest::Client,
    api_base: &str,
    repo: &str,
    token: &str,
) -> Result<Vec<HfQuant>, String> {
    Ok(build_quants(
        fetch_tree_from(client, api_base, repo, token).await?,
    ))
}

static TREE_CACHE: OnceLock<Mutex<HashMap<String, (Instant, Vec<TreeEntry>)>>> = OnceLock::new();
const TREE_TTL: Duration = Duration::from_secs(600);

async fn fetch_tree_from(
    client: &reqwest::Client,
    api_base: &str,
    repo: &str,
    token: &str,
) -> Result<Vec<TreeEntry>, String> {
    let key = format!("{api_base}/{repo}#{:x}", token_fingerprint(token));
    if let Ok(guard) = TREE_CACHE.get_or_init(Default::default).lock() {
        if let Some((at, entries)) = guard.get(&key) {
            if at.elapsed() < TREE_TTL {
                return Ok(entries.clone());
            }
        }
    }
    if rate_limit_remaining().is_some() {
        return Err("Hugging Face rate limit is cooling down.".into());
    }
    let url = format!("{api_base}/{repo}/tree/main?recursive=true&expand=true");
    let response = authorized(client.get(url), token)
        .timeout(Duration::from_secs(8))
        .send()
        .await
        .map_err(|err| format!("Hugging Face request failed: {err}"))?;
    if !response.status().is_success() {
        if response.status() == reqwest::StatusCode::TOO_MANY_REQUESTS {
            note_rate_limit();
        }
        return Err(access_error(response.status()));
    }
    let entries: Vec<TreeEntry> = response
        .json()
        .await
        .map_err(|err| format!("Unexpected Hugging Face response: {err}"))?;
    if let Ok(mut guard) = TREE_CACHE.get_or_init(Default::default).lock() {
        if guard.len() > 256 {
            guard.clear();
        }
        guard.insert(key, (Instant::now(), entries.clone()));
    }
    Ok(entries)
}

async fn fetch_checksums(
    client: &reqwest::Client,
    repo: &str,
    token: &str,
) -> Result<HashMap<String, String>, String> {
    fetch_checksums_from(client, HF_API, repo, token).await
}

async fn fetch_checksums_from(
    client: &reqwest::Client,
    api_base: &str,
    repo: &str,
    token: &str,
) -> Result<HashMap<String, String>, String> {
    Ok(fetch_tree_from(client, api_base, repo, token)
        .await?
        .into_iter()
        .filter_map(|entry| {
            entry
                .lfs
                .and_then(|lfs| lfs.oid)
                .map(|oid| (entry.path, oid))
        })
        .collect())
}

/// A GGUF file that holds LoRA weights, not a runnable model. Projectors and
/// MTP heads are excluded first so a `mmproj-lora.gguf` test file cannot look
/// like an adapter.
fn is_lora_file_name(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    if !lower.ends_with(".gguf") {
        return false;
    }
    let name = lower.rsplit('/').next().unwrap_or(&lower);
    if name.starts_with("mmproj") || crate::mtp_head::is_mtp_gguf_name(&name) {
        return false;
    }
    name.contains("lora") || name.contains("adapter")
}

/// A standard base-model quantization: a `.gguf` with a known quant token,
/// excluding adapters, projectors and MTP heads. A lone or similarly sized
/// `...-MTP-Q4_K_M.gguf` main stays a base build.
fn is_base_quant_file(entry: &TreeEntry, siblings: &[crate::mtp_head::JnsSibling]) -> bool {
    let path = entry.path.as_str();
    let lower = path.to_ascii_lowercase();
    if !lower.ends_with(".gguf") || is_lora_file_name(path) {
        return false;
    }
    let name = lower.rsplit('/').next().unwrap_or(&lower);
    if name.starts_with("mmproj")
        || crate::mtp_head::is_detached_gguf_head(
            name,
            tree_entry_size(entry),
            siblings,
        )
    {
        return false;
    }
    detect_quant(&lower).is_some()
}

/// Classify one repository from its tags and file tree.
///
/// A `lora`/`peft` tag marks the repository as an adapter even when its file
/// names are neutral. When base quantizations and adapters live side by side
/// the repository is `mixed`, because it can be downloaded either way.
fn classify_repo_kind(tags: &[String], entries: &[TreeEntry]) -> String {
    let tagged_lora = tags.iter().any(|tag| {
        let tag = tag.trim().to_ascii_lowercase();
        tag == "lora" || tag == "peft"
    });
    let files: Vec<&TreeEntry> = entries
        .iter()
        .filter(|entry| {
            entry
                .kind
                .as_deref()
                .map(|kind| kind == "file")
                .unwrap_or(true)
        })
        .collect();
    let gguf_siblings = gguf_siblings_from_entries(entries);
    let has_lora = files.iter().any(|entry| is_lora_file_name(&entry.path));
    let has_base = files
        .iter()
        .any(|entry| is_base_quant_file(entry, &gguf_siblings));
    if (tagged_lora || has_lora) && has_base {
        "mixed".into()
    } else if tagged_lora || has_lora {
        "lora".into()
    } else {
        "base".into()
    }
}

/// Strip the variant prefixes the Hub adds to a `base_model` value, such as
/// `adapter:org/model` or `quantized:org/model`.
fn clean_base_hint(value: &str) -> Option<String> {
    let mut value = value.trim();
    for prefix in ["adapter:", "quantized:"] {
        if value.len() > prefix.len() && value[..prefix.len()].eq_ignore_ascii_case(prefix) {
            value = value[prefix.len()..].trim();
        }
    }
    if value.is_empty() {
        None
    } else {
        Some(value.to_string())
    }
}

/// Read `cardData.base_model`. The Hub returns a string, a list of strings or
/// a list of objects with an `id`, so every shape is accepted.
fn base_model_from_card(card: Option<&serde_json::Value>) -> Option<String> {
    let value = card?.get("base_model")?;
    fn pick(value: &serde_json::Value) -> Option<String> {
        if let Some(text) = value.as_str() {
            return clean_base_hint(text);
        }
        if let Some(list) = value.as_array() {
            return list
                .iter()
                .filter_map(|item| {
                    item.as_str().map(str::to_string).or_else(|| {
                        item.get("id")
                            .and_then(|id| id.as_str())
                            .map(str::to_string)
                    })
                })
                .find_map(|text| clean_base_hint(&text));
        }
        None
    }
    pick(value)
}

/// The base model a repository states, from its card or its `base_model:*`
/// tags. This only informs the user; it never binds a file.
fn extract_base_model_hint(tags: &[String], card: Option<&serde_json::Value>) -> Option<String> {
    if let Some(hint) = base_model_from_card(card) {
        return Some(hint);
    }
    let prefix = "base_model:";
    tags.iter().find_map(|tag| {
        if tag.len() > prefix.len() && tag[..prefix.len()].eq_ignore_ascii_case(prefix) {
            clean_base_hint(&tag[prefix.len()..])
        } else {
            None
        }
    })
}

/// Read a `cardData` field that the Hub may send as a string, a list of
/// strings, or a list of objects. Order is kept and duplicates are dropped.
fn card_text_list(card: Option<&serde_json::Value>, key: &str) -> Vec<String> {
    fn push(value: &serde_json::Value, out: &mut Vec<String>) {
        match value {
            serde_json::Value::String(text) => {
                let text = text.trim();
                if !text.is_empty() {
                    out.push(text.to_string());
                }
            }
            serde_json::Value::Array(items) => {
                for item in items {
                    push(item, out);
                }
            }
            serde_json::Value::Object(map) => {
                for field in ["name", "id", "value"] {
                    if let Some(text) = map.get(field).and_then(|value| value.as_str()) {
                        let text = text.trim();
                        if !text.is_empty() {
                            out.push(text.to_string());
                            break;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    let Some(value) = card.and_then(|card| card.get(key)) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    push(value, &mut out);
    let mut seen = std::collections::HashSet::new();
    out.retain(|text| seen.insert(text.to_ascii_lowercase()));
    out
}

/// Tag values such as `license:mit` or `language:en`.
fn tag_values(tags: &[String], prefix: &str) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    tags.iter()
        .filter_map(|tag| tag.strip_prefix(prefix))
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .filter(|value| seen.insert(value.to_ascii_lowercase()))
        .collect()
}

fn extract_license(tags: &[String], card: Option<&serde_json::Value>) -> Option<String> {
    card_text_list(card, "license")
        .into_iter()
        .next()
        .or_else(|| tag_values(tags, "license:").into_iter().next())
}

fn extract_languages(tags: &[String], card: Option<&serde_json::Value>) -> Vec<String> {
    let from_card = card_text_list(card, "language");
    if from_card.is_empty() {
        tag_values(tags, "language:")
    } else {
        from_card
    }
}

fn extract_datasets(card: Option<&serde_json::Value>) -> Vec<String> {
    card_text_list(card, "datasets")
}

/// LoRA adapter builds in one repository, best quality first.
fn build_lora_files(entries: &[TreeEntry]) -> Vec<HfLoraFile> {
    let mut loras: Vec<HfLoraFile> = entries
        .iter()
        .filter(|entry| {
            entry
                .kind
                .as_deref()
                .map(|kind| kind == "file")
                .unwrap_or(true)
        })
        .filter(|entry| is_lora_file_name(&entry.path))
        .map(|entry| {
            let name = entry.path.rsplit('/').next().unwrap_or(&entry.path);
            HfLoraFile {
                path: entry.path.clone(),
                size: entry
                    .lfs
                    .as_ref()
                    .and_then(|lfs| lfs.size)
                    .or(entry.size)
                    .unwrap_or(0),
                quant: detect_quant(name).unwrap_or_else(|| "GGUF".into()),
                recommended: false,
            }
        })
        .collect();
    loras.sort_by(|a, b| {
        lora_rank(&a.quant)
            .cmp(&lora_rank(&b.quant))
            .then(a.size.cmp(&b.size))
            .then(a.path.to_lowercase().cmp(&b.path.to_lowercase()))
    });
    if let Some(first) = loras.first_mut() {
        first.recommended = true;
    }
    loras
}

/// f16 keeps the adapter at its trained precision; bf16 is equivalent on
/// bf16-trained weights; q8_0 is the smaller, slightly lossy fallback.
fn lora_rank(quant: &str) -> usize {
    match quant.to_ascii_uppercase().as_str() {
        "F16" => 0,
        "BF16" => 1,
        "F32" => 2,
        "Q8_0" => 3,
        _ => 9,
    }
}

fn build_quants(entries: Vec<TreeEntry>) -> Vec<HfQuant> {
    let mut groups: BTreeMap<String, HfQuant> = BTreeMap::new();
    let jns_siblings = jns_siblings_from_entries(&entries);
    let gguf_siblings = gguf_siblings_from_entries(&entries);

    for entry in entries {
        if entry
            .kind
            .as_deref()
            .map(|kind| kind != "file")
            .unwrap_or(false)
        {
            continue;
        }
        let lower = entry.path.to_ascii_lowercase();
        if !lower.ends_with(".gguf") && !lower.ends_with(".jns") {
            continue;
        }
        let file_name = lower.rsplit('/').next().unwrap_or(&lower);
        let jns = lower.ends_with(".jns");
        let format = if jns { "jns" } else { "gguf" };
        // Vision encoders, draft/MTP blocks and importance matrices are not the
        // chat model itself; keep them out of the download picker. A main `.jns`
        // can keep MTP in its name, so only the structural head check hides it.
        let mtp_sidecar = if jns {
            crate::mtp_head::is_detached_jns_head(
                file_name,
                tree_entry_size(&entry),
                &jns_siblings,
            )
        } else {
            crate::mtp_head::is_detached_gguf_head(
                file_name,
                tree_entry_size(&entry),
                &gguf_siblings,
            )
        };
        if file_name.starts_with("mmproj")
            || mtp_sidecar
            || lower.contains("imatrix")
            || lower.contains("vision")
            // A LoRA adapter is not a base build: the dialog offers it in its
            // own checklist so the two cannot be confused.
            || is_lora_file_name(&entry.path)
        {
            continue;
        }
        // A pre-converted build is one file per quantization, and its stem is
        // the only label the repository gives it. GGUF files still group by
        // their quant token so split shards stay one download.
        let quant = if jns {
            file_name.trim_end_matches(".jns").to_string()
        } else {
            detect_quant(&lower).unwrap_or_else(|| "GGUF".into())
        };
        let size = entry
            .lfs
            .and_then(|lfs| lfs.size)
            .or(entry.size)
            .unwrap_or(0);
        let key = format!("{format}:{quant}");
        let group = groups.entry(key).or_insert_with(|| HfQuant {
            quant,
            files: Vec::new(),
            size_bytes: 0,
            format: format.into(),
        });
        group.size_bytes = group.size_bytes.saturating_add(size);
        group.files.push(HfFile {
            path: entry.path,
            size,
        });
    }

    let mut quants: Vec<HfQuant> = groups.into_values().collect();
    for quant in &mut quants {
        quant
            .files
            .sort_by(|a, b| a.path.to_lowercase().cmp(&b.path.to_lowercase()));
    }
    quants.sort_by(|a, b| {
        let format_rank = |format: &str| if format == "jns" { 1 } else { 0 };
        format_rank(&a.format)
            .cmp(&format_rank(&b.format))
            .then(quant_rank(&a.quant).cmp(&quant_rank(&b.quant)))
            .then(a.size_bytes.cmp(&b.size_bytes))
    });
    quants
}

/// Longer, more specific tokens first: `Q4_K_M` must win over a bare `Q4_K`.
/// The list covers llama.cpp's types, Unsloth's dynamic "UD" mixes, the
/// ternary `PTQ1_0`/`TQ*` builds, and the LookAtMyQuant and GSQ names that
/// appear in the pre-converted Janas repositories.
const QUANT_TOKENS: &[&str] = &[
    "UD-Q6_K_XL",
    "UD-Q5_K_XL",
    "UD-Q4_K_XL",
    "UD-Q3_K_XL",
    "UD-Q2_K_XL",
    "Q4_K_M",
    "Q4_K_S",
    "Q5_K_M",
    "Q5_K_S",
    "Q6_K",
    "Q8_0",
    "Q4_1",
    "Q4_0",
    "Q5_1",
    "Q5_0",
    "Q3_K_M",
    "Q3_K_S",
    "Q3_K_L",
    "Q3_K",
    "Q2_K",
    "IQ4_XS",
    "IQ4_NL",
    "IQ3_XXS",
    "IQ3_S",
    "IQ2_XXS",
    "IQ2_XS",
    "IQ2_S",
    "IQ1_S",
    "IQ1_M",
    "MXFP4_MOE",
    "MXFP4",
    "NVFP4",
    "PTQ1_0",
    "TQ2_0",
    "TQ1_0",
    "LAMQ",
    "GSQ",
    "BF16",
    "F16",
    "Q4_K",
    "Q5_K",
];

pub(crate) fn detect_quant(file_name: &str) -> Option<String> {
    let upper = file_name.to_ascii_uppercase();
    QUANT_TOKENS
        .iter()
        .find(|token| upper.contains(**token))
        .map(|token| token.to_string())
}

fn quant_rank(quant: &str) -> usize {
    QUANT_TOKENS
        .iter()
        .position(|token| token.eq_ignore_ascii_case(quant))
        .unwrap_or(99)
}

#[derive(Debug, Clone, Deserialize)]
pub struct DownloadFile {
    pub path: String,
    #[serde(default)]
    pub size: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DownloadRequest {
    pub repo: String,
    pub files: Vec<DownloadFile>,
    /// Build a `.jns` copy with the Janas converter once every file verifies.
    #[serde(default)]
    pub auto_compile: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct DownloadStarted {
    pub id: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct DownloadProgress {
    pub id: String,
    pub repo: String,
    pub file: String,
    pub downloaded: u64,
    pub total: u64,
    pub percent: Option<f64>,
    pub files_done: usize,
    pub files_total: usize,
    pub status: String,
    pub message: String,
    pub saved_path: Option<String>,
    /// A local base model that can use a LoRA adapter from this download.
    /// `None` when the job downloaded no adapter, or no base matches it yet.
    pub matching_base: Option<String>,
    /// A downloaded `.gguf` whose own header says it is a detached MTP head.
    pub mtp_head: Option<String>,
    /// The main `.gguf` or `.jns` that head belongs to, so the tray can pair or convert both.
    pub mtp_main: Option<String>,
    /// A downloaded Janas `.vision.jns` projector.
    pub vision_projector: Option<String>,
    /// The `.jns` main model that projector belongs to.
    pub vision_main: Option<String>,
}

#[derive(Default)]
pub struct DownloadManager {
    tasks: Mutex<HashMap<String, Arc<AtomicBool>>>,
    paused: Mutex<HashMap<String, Arc<AtomicBool>>>,
}

impl DownloadManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn start(
        self: &Arc<Self>,
        app: AppHandle,
        settings: &AppSettings,
        request: DownloadRequest,
    ) -> AppResult<DownloadStarted> {
        validate_repo(&request.repo)?;
        if request.files.is_empty() {
            return Err(AppError::message(
                "Choose at least one GGUF file to download.",
            ));
        }
        if settings.models_dir.trim().is_empty() {
            return Err(AppError::message("Set a models folder in Settings first."));
        }
        for file in &request.files {
            safe_relative(&file.path)?;
        }

        let id = uuid::Uuid::new_v4().to_string();
        let cancel = Arc::new(AtomicBool::new(false));
        let pause = Arc::new(AtomicBool::new(false));
        self.tasks
            .lock()
            .map_err(|_| AppError::message("Download state is locked."))?
            .insert(id.clone(), cancel.clone());
        self.paused
            .lock()
            .map_err(|_| AppError::message("Download state is locked."))?
            .insert(id.clone(), pause.clone());

        let manager = Arc::clone(self);
        let repo = request.repo.clone();
        let files = request.files.clone();
        let destination = PathBuf::from(settings.models_dir.trim());
        let token = settings.hf_token.trim().to_string();
        let auto_compile = request.auto_compile;
        let task_id = id.clone();
        let app_handle = app.clone();

        let manifest_root = destination.clone();
        crate::system::record_download(
            &manifest_root,
            crate::system::DownloadRecord {
                repo: repo.clone(),
                quant: quant_from_files(&files),
                files: files.iter().map(|file| file.path.clone()).collect(),
                saved_at: crate::util::now_ms().to_string(),
                size_bytes: files.iter().map(|file| file.size).sum(),
                checksums: HashMap::new(),
            },
        );

        tauri::async_runtime::spawn(async move {
            run_download(
                app_handle,
                task_id.clone(),
                cancel,
                pause,
                repo,
                files,
                destination,
                token,
                auto_compile,
            )
            .await;
            manager.finish(&task_id);
        });

        Ok(DownloadStarted { id })
    }

    pub fn cancel(&self, id: &str) -> bool {
        let Ok(guard) = self.tasks.lock() else {
            return false;
        };
        if let Some(flag) = guard.get(id) {
            flag.store(true, Ordering::Relaxed);
            true
        } else {
            false
        }
    }

    /// Pausing keeps the HTTP stream open but stops consuming it, so a resume
    /// continues from the exact byte the disk already holds.
    pub fn pause(&self, id: &str) -> bool {
        self.paused
            .lock()
            .ok()
            .and_then(|guard| {
                guard
                    .get(id)
                    .map(|flag| (flag.store(true, Ordering::Relaxed), true).1)
            })
            .unwrap_or(false)
    }

    pub fn resume(&self, id: &str) -> bool {
        self.paused
            .lock()
            .ok()
            .and_then(|guard| {
                guard
                    .get(id)
                    .map(|flag| (flag.store(false, Ordering::Relaxed), true).1)
            })
            .unwrap_or(false)
    }

    fn finish(&self, id: &str) {
        if let Ok(mut guard) = self.tasks.lock() {
            guard.remove(id);
        }
        if let Ok(mut guard) = self.paused.lock() {
            guard.remove(id);
        }
    }
}

async fn run_download(
    app: AppHandle,
    id: String,
    cancel: Arc<AtomicBool>,
    pause: Arc<AtomicBool>,
    repo: String,
    files: Vec<DownloadFile>,
    models_dir: PathBuf,
    token: String,
    auto_compile: bool,
) {
    let files_total = files.len();
    let known_total: Option<u64> = if files.iter().all(|file| file.size > 0) {
        Some(files.iter().map(|file| file.size).sum())
    } else {
        None
    };
    let root = models_dir.join(repo.replace('/', std::path::MAIN_SEPARATOR_STR));
    let client = match reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(Duration::from_secs(20))
        .build()
    {
        Ok(client) => client,
        Err(_) => reqwest::Client::new(),
    };

    emit_progress(
        &app,
        DownloadProgress {
            id: id.clone(),
            repo: repo.clone(),
            file: String::new(),
            downloaded: 0,
            total: known_total.unwrap_or(0),
            percent: Some(0.0),
            files_done: 0,
            files_total,
            status: "preparing".into(),
            message: format!("Preparing {files_total} file(s)…"),
            saved_path: Some(root.to_string_lossy().to_string()),
            matching_base: None,
            mtp_head: None,
            mtp_main: None,
            vision_projector: None,
            vision_main: None,
        },
    );

    let expected = match fetch_checksums(&client, &repo, &token).await {
        Ok(expected) => expected,
        Err(message) => {
            // Do not download a file we cannot verify. A missing checksum
            // response is especially dangerous on a gated repository, where
            // it often means the token or licence is no longer valid.
            if let Some(file) = files.first() {
                emit_error(&app, &id, &repo, file, files_total, message);
            }
            return;
        }
    };
    let mut checksums: HashMap<String, String> = HashMap::new();
    let mut downloaded_total = 0u64;

    for (index, file) in files.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            emit_progress(
                &app,
                cancelled_payload(
                    &id,
                    &repo,
                    files_total,
                    downloaded_total,
                    known_total,
                    &root,
                ),
            );
            return;
        }

        let relative = match safe_relative(&file.path) {
            Ok(path) => path,
            Err(err) => {
                emit_error(
                    &app,
                    &id,
                    &repo,
                    file,
                    files_total,
                    format!("Unsafe file path: {err}"),
                );
                return;
            }
        };
        let destination = root.join(&relative);
        if let Some(parent) = destination.parent() {
            if let Err(err) = tokio::fs::create_dir_all(parent).await {
                emit_error(
                    &app,
                    &id,
                    &repo,
                    file,
                    files_total,
                    format!("Could not create {}: {err}", parent.display()),
                );
                return;
            }
        }

        let url = format!(
            "{HF_RESOLVE}/{}/resolve/main/{}?download=true",
            repo.split('/')
                .map(|segment| urlencoding::encode(segment).to_string())
                .collect::<Vec<_>>()
                .join("/"),
            file.path
                .split('/')
                .map(|segment| urlencoding::encode(segment).to_string())
                .collect::<Vec<_>>()
                .join("/")
        );

        let response = match authorized(client.get(url), &token).send().await {
            Ok(response) => response,
            Err(err) => {
                emit_error(
                    &app,
                    &id,
                    &repo,
                    file,
                    files_total,
                    format!("Download failed: {err}"),
                );
                return;
            }
        };
        if !response.status().is_success() {
            emit_error(
                &app,
                &id,
                &repo,
                file,
                files_total,
                access_error(response.status()),
            );
            return;
        }

        let file_total = response
            .content_length()
            .filter(|length| *length > 0)
            .unwrap_or(file.size);
        let total_for_display = known_total.unwrap_or(downloaded_total + file_total);
        let part = destination.with_extension(format!(
            "{}.part",
            destination
                .extension()
                .map(|ext| ext.to_string_lossy().to_string())
                .unwrap_or_default()
        ));

        let mut handle = match tokio::fs::File::create(&part).await {
            Ok(handle) => handle,
            Err(err) => {
                emit_error(
                    &app,
                    &id,
                    &repo,
                    file,
                    files_total,
                    format!("Could not write {}: {err}", part.display()),
                );
                return;
            }
        };

        let mut stream = response.bytes_stream();
        let mut file_downloaded = 0u64;
        let mut last_emit = Instant::now();
        let mut failed = None;
        let mut hasher = Sha256::new();

        while let Some(chunk) = stream.next().await {
            if pause.load(Ordering::Relaxed) {
                if let Err(err) = handle.flush().await {
                    failed = Some(format!("Could not flush the file: {err}"));
                    break;
                }
                emit_progress(
                    &app,
                    DownloadProgress {
                        id: id.clone(),
                        repo: repo.clone(),
                        file: file.path.clone(),
                        downloaded: downloaded_total,
                        total: total_for_display,
                        percent: Some(if total_for_display > 0 {
                            (downloaded_total as f64 / total_for_display as f64 * 100.0)
                                .clamp(0.0, 100.0)
                        } else {
                            0.0
                        }),
                        files_done: index,
                        files_total,
                        status: "paused".into(),
                        message: format!("Paused at {} - resume any time", file.path),
                        saved_path: Some(root.to_string_lossy().to_string()),
                        matching_base: None,
                        mtp_head: None,
                        mtp_main: None,
            vision_projector: None,
            vision_main: None,
                    },
                );
                while pause.load(Ordering::Relaxed) {
                    if cancel.load(Ordering::Relaxed) {
                        drop(handle);
                        let _ = tokio::fs::remove_file(&part).await;
                        emit_progress(
                            &app,
                            cancelled_payload(
                                &id,
                                &repo,
                                files_total,
                                downloaded_total,
                                known_total,
                                &root,
                            ),
                        );
                        return;
                    }
                    tokio::time::sleep(Duration::from_millis(150)).await;
                }
                emit_progress(
                    &app,
                    DownloadProgress {
                        id: id.clone(),
                        repo: repo.clone(),
                        file: file.path.clone(),
                        downloaded: downloaded_total,
                        total: total_for_display,
                        percent: Some(if total_for_display > 0 {
                            (downloaded_total as f64 / total_for_display as f64 * 100.0)
                                .clamp(0.0, 100.0)
                        } else {
                            0.0
                        }),
                        files_done: index,
                        files_total,
                        status: "downloading".into(),
                        message: format!("Resumed {}", file.path),
                        saved_path: Some(root.to_string_lossy().to_string()),
                        matching_base: None,
                        mtp_head: None,
                        mtp_main: None,
            vision_projector: None,
            vision_main: None,
                    },
                );
            }
            if cancel.load(Ordering::Relaxed) {
                drop(handle);
                let _ = tokio::fs::remove_file(&part).await;
                emit_progress(
                    &app,
                    cancelled_payload(
                        &id,
                        &repo,
                        files_total,
                        downloaded_total,
                        known_total,
                        &root,
                    ),
                );
                return;
            }
            let chunk = match chunk {
                Ok(chunk) => chunk,
                Err(err) => {
                    failed = Some(format!("Transfer interrupted: {err}"));
                    break;
                }
            };
            if let Err(err) = handle.write_all(&chunk).await {
                failed = Some(format!("Could not write to disk: {err}"));
                break;
            }
            let length = chunk.len() as u64;
            hasher.update(&chunk);
            file_downloaded = file_downloaded.saturating_add(length);
            downloaded_total = downloaded_total.saturating_add(length);

            if last_emit.elapsed() >= Duration::from_millis(140) {
                last_emit = Instant::now();
                emit_progress(
                    &app,
                    DownloadProgress {
                        id: id.clone(),
                        repo: repo.clone(),
                        file: file.path.clone(),
                        downloaded: downloaded_total,
                        total: total_for_display,
                        percent: Some(if total_for_display > 0 {
                            (downloaded_total as f64 / total_for_display as f64 * 100.0)
                                .clamp(0.0, 100.0)
                        } else {
                            0.0
                        }),
                        files_done: index,
                        files_total,
                        status: "downloading".into(),
                        message: format!("Downloading {}", file.path),
                        saved_path: Some(root.to_string_lossy().to_string()),
                        matching_base: None,
                        mtp_head: None,
                        mtp_main: None,
            vision_projector: None,
            vision_main: None,
                    },
                );
            }
        }

        if let Some(message) = failed {
            drop(handle);
            let _ = tokio::fs::remove_file(&part).await;
            emit_error(&app, &id, &repo, file, files_total, message);
            return;
        }

        if let Err(err) = handle.flush().await {
            drop(handle);
            let _ = tokio::fs::remove_file(&part).await;
            emit_error(
                &app,
                &id,
                &repo,
                file,
                files_total,
                format!("Could not flush the file: {err}"),
            );
            return;
        }
        drop(handle);

        let digest = format!("{:x}", hasher.finalize());
        if let Some(expected_hash) = expected.get(&file.path) {
            if !expected_hash.eq_ignore_ascii_case(&digest) {
                let _ = tokio::fs::remove_file(&part).await;
                emit_error(
                    &app,
                    &id,
                    &repo,
                    file,
                    files_total,
                    "Checksum mismatch. The downloaded file was discarded.".into(),
                );
                return;
            }
        }
        checksums.insert(file.path.clone(), digest);

        if let Err(err) = tokio::fs::rename(&part, &destination).await {
            let _ = tokio::fs::remove_file(&part).await;
            emit_error(
                &app,
                &id,
                &repo,
                file,
                files_total,
                format!("Could not finalize {}: {err}", destination.display()),
            );
            return;
        }

        emit_progress(
            &app,
            DownloadProgress {
                id: id.clone(),
                repo: repo.clone(),
                file: file.path.clone(),
                downloaded: downloaded_total,
                total: known_total.unwrap_or(downloaded_total),
                percent: Some(if let Some(total) = known_total {
                    (downloaded_total as f64 / total as f64 * 100.0).clamp(0.0, 100.0)
                } else {
                    (index + 1) as f64 / files_total as f64 * 100.0
                }),
                files_done: index + 1,
                files_total,
                status: "downloading".into(),
                message: format!("Saved {}", file.path),
                saved_path: Some(root.to_string_lossy().to_string()),
                matching_base: None,
                mtp_head: None,
                mtp_main: None,
            vision_projector: None,
            vision_main: None,
            },
        );
    }

    // Inspect every saved GGUF once so its real architecture is cached for the
    // Library, the Pair drawer and the LoRA compatibility check. Then look for
    // a local base that can use a downloaded adapter, so the tray can offer a
    // one-click Pair action.
    for file in &files {
        if !file.path.to_ascii_lowercase().ends_with(".gguf") {
            continue;
        }
        if let Ok(relative) = safe_relative(&file.path) {
            let _ =
                crate::companions::inspect_gguf_metadata(&root.join(relative).to_string_lossy());
        }
    }
    let matching_base = app.try_state::<Arc<SettingsStore>>().and_then(|store| {
        let models_dir = store.get().models_dir;
        files
            .iter()
            .filter(|file| is_lora_file_name(&file.path))
            .filter_map(|file| safe_relative(&file.path).ok())
            .map(|relative| root.join(relative))
            .find_map(|path| {
                crate::companions::find_compatible_local_base(&path.to_string_lossy(), &models_dir)
            })
    });

    // A detached head is recognised by its own header, not its file name, so
    // a renamed head still gets the one-click offer. The name only keeps the
    // download picker tidy.
    let (mtp_head, mtp_main) = download_mtp_pair(&root, &files);
    let (vision_projector, vision_main) = download_vision_pair(&root, &files);
    let head_note = if mtp_head.is_some() && mtp_main.is_some() {
        if mtp_head
            .as_deref()
            .map(|path| path.to_ascii_lowercase().ends_with(".jns"))
            .unwrap_or(false)
        {
            " A native .jns MTP head is ready; press Pair MTP in the downloads tray."
        } else {
            " A detached MTP head is ready; press Convert MTP head in the downloads tray."
        }
    } else if vision_projector.is_some() && vision_main.is_some() {
        " A Janas vision projector is ready; press Pair projector in the downloads tray."
    } else {
        ""
    };

    // The conversion belongs to the job, not the view that started it: the
    // dialog can close and the user can switch tabs while this runs.
    let message = if auto_compile {
        let note = match auto_compile_download(&app, &root, &files) {
            AutoCompile::Started { file } => format!(
                " Compiling {file} to .jns for Janas SSD streaming — progress is in the Compiler tab."
            ),
            AutoCompile::Failed(reason) => format!(" The .jns build could not start: {reason}"),
            AutoCompile::Skipped => " No .gguf file was found to compile.".to_string(),
        };
        format!("Downloaded {files_total} file(s).{note}{head_note}")
    } else {
        format!("Downloaded {files_total} file(s) to the models folder. Pair them in Library.{head_note}")
    };

    emit_progress(
        &app,
        DownloadProgress {
            id,
            repo: repo.clone(),
            file: String::new(),
            downloaded: downloaded_total,
            total: known_total.unwrap_or(downloaded_total),
            percent: Some(100.0),
            files_done: files_total,
            files_total,
            status: "complete".into(),
            message,
            saved_path: Some(root.to_string_lossy().to_string()),
            matching_base,
            mtp_head,
            mtp_main,
            vision_projector,
            vision_main,
        },
    );

    crate::system::record_download(
        &models_dir,
        crate::system::DownloadRecord {
            repo: repo.clone(),
            quant: quant_from_files(&files),
            files: files.iter().map(|file| file.path.clone()).collect(),
            saved_at: crate::util::now_ms().to_string(),
            size_bytes: files.iter().map(|file| file.size).sum(),
            checksums,
        },
    );
}

/// What a finished download does with its `.jns` request.
enum AutoCompile {
    Started {
        file: String,
    },
    Failed(String),
    /// The job had nothing convertible (for example only a projector).
    Skipped,
}

/// The downloaded detached head and its main model, when the job fetched
/// both. The GGUF header decides: a full model, even one named `mtp-*`, is not
/// offered as a head.
fn download_mtp_pair(root: &Path, files: &[DownloadFile]) -> (Option<String>, Option<String>) {
    let paths: Vec<PathBuf> = files
        .iter()
        .filter_map(|file| safe_relative(&file.path).ok())
        .map(|relative| root.join(relative))
        .filter(|path| {
            path.extension()
                .map(|ext| {
                    ext.eq_ignore_ascii_case("gguf") || ext.eq_ignore_ascii_case("jns")
                })
                .unwrap_or(false)
        })
        .collect();
    let gguf_paths: Vec<&PathBuf> = paths
        .iter()
        .filter(|path| {
            path.extension()
                .map(|ext| ext.eq_ignore_ascii_case("gguf"))
                .unwrap_or(false)
        })
        .collect();
    if let Some(head) = gguf_paths
        .iter()
        .find(|path| crate::mtp_head::is_head_file(path))
        .map(|path| (*path).clone())
    {
        let rest: Vec<PathBuf> = gguf_paths
            .iter()
            .filter(|path| ***path != head)
            .filter(|path| {
                path.file_name()
                    .map(|name| !crate::conversion_plan::is_sidecar_name(&name.to_string_lossy()))
                    .unwrap_or(false)
            })
            .map(|path| (*path).clone())
            .collect();
        if let Some(main) = crate::conversion_plan::first_shard(&rest) {
            return (
                Some(head.to_string_lossy().to_string()),
                Some(main.to_string_lossy().to_string()),
            );
        }
    }

    // A native `.jns` head is already in Janas's format: pair it directly.
    let jns_paths: Vec<PathBuf> = paths
        .iter()
        .filter(|path| {
            path.extension()
                .map(|ext| ext.eq_ignore_ascii_case("jns"))
                .unwrap_or(false)
        })
        .cloned()
        .collect();
    let siblings: Vec<crate::mtp_head::JnsSibling> = jns_paths
        .iter()
        .filter_map(|path| crate::mtp_head::jns_sibling_info(path))
        .collect();
    let is_head = |path: &Path| -> bool {
        let Some(name) = path.file_name().map(|name| name.to_string_lossy().to_string()) else {
            return false;
        };
        let size = std::fs::metadata(path).map(|meta| meta.len()).unwrap_or(0);
        crate::mtp_head::is_detached_jns_head(&name, size, &siblings)
    };
    for head in jns_paths.iter().filter(|path| is_head(path)) {
        for main in jns_paths.iter().filter(|path| *path != head && !is_head(path)) {
            let is_projector = main
                .file_name()
                .map(|name| crate::jns::is_vision_jns_name(&name.to_string_lossy()))
                .unwrap_or(false);
            if !is_projector && crate::mtp_head::validate_jns_head_pair(main, head).is_ok() {
                return (
                    Some(head.to_string_lossy().to_string()),
                    Some(main.to_string_lossy().to_string()),
                );
            }
        }
    }
    (None, None)
}

/// Find a downloaded `.vision.jns` and the `.jns` main it belongs to. The
/// longest-prefix rule mirrors Janas's own discovery.
fn download_vision_pair(root: &Path, files: &[DownloadFile]) -> (Option<String>, Option<String>) {
    let paths: Vec<PathBuf> = files
        .iter()
        .filter_map(|file| safe_relative(&file.path).ok())
        .map(|relative| root.join(relative))
        .filter(|path| path.is_file())
        .collect();
    let jns_paths: Vec<PathBuf> = paths
        .iter()
        .filter(|path| {
            path.extension()
                .map(|ext| ext.eq_ignore_ascii_case("jns"))
                .unwrap_or(false)
        })
        .cloned()
        .collect();
    let siblings: Vec<crate::mtp_head::JnsSibling> = jns_paths
        .iter()
        .filter_map(|path| crate::mtp_head::jns_sibling_info(path))
        .collect();
    let mut projectors = Vec::new();
    let mut mains = Vec::new();
    for path in &jns_paths {
        let Ok(info) = crate::jns::read_info(path) else {
            continue;
        };
        if info.is_vision_projector() {
            projectors.push(path.clone());
        } else if !crate::mtp_head::is_detached_jns_head(
            &info.file_name,
            info.byte_size,
            &siblings,
        ) {
            mains.push(path.clone());
        }
    }
    for projector in projectors {
        let Some(projector_lower) = projector
            .file_name()
            .map(|name| name.to_string_lossy().to_ascii_lowercase())
        else {
            continue;
        };
        let Some(prefix) = projector_lower.strip_suffix(".vision.jns") else {
            continue;
        };
        for main in &mains {
            let Some(main_name) = main
                .file_name()
                .map(|name| name.to_string_lossy().to_ascii_lowercase())
            else {
                continue;
            };
            if !prefix.is_empty() && main_name.starts_with(prefix) {
                return (
                    Some(projector.to_string_lossy().to_string()),
                    Some(main.to_string_lossy().to_string()),
                );
            }
        }
    }
    (None, None)
}

/// The main weights of a finished download: the first shard of the model the
/// job fetched. Projectors, MTP heads and adapters are skipped, so the
/// converter is never handed a sidecar.
fn compile_target(root: &Path, files: &[DownloadFile]) -> Option<(PathBuf, PathBuf)> {
    let paths: Vec<PathBuf> = files
        .iter()
        .filter_map(|file| safe_relative(&file.path).ok())
        .map(|relative| root.join(relative))
        .collect();
    let input = crate::conversion_plan::first_shard(&paths)?;
    let output = input.with_extension("jns");
    Some((input, output))
}

/// Hand a verified download to the Janas converter. Both managers are app
/// state, so this runs from the download task with no UI involved.
fn auto_compile_download(app: &AppHandle, root: &Path, files: &[DownloadFile]) -> AutoCompile {
    let Some((input, output)) = compile_target(root, files) else {
        return AutoCompile::Skipped;
    };
    let (Some(converter), Some(store)) = (
        app.try_state::<Arc<ConverterManager>>(),
        app.try_state::<Arc<SettingsStore>>(),
    ) else {
        return AutoCompile::Failed("the converter is not available".into());
    };
    let file = input
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| input.to_string_lossy().to_string());
    let request = ConvertRequest {
        input: input.to_string_lossy().to_string(),
        output: output.to_string_lossy().to_string(),
        overwrite: false,
        // The file decides: a ternary PTQ1_0 GGUF gets --panels.
        panels: None,
        extract_mtp: Some(true),
        delete_source: false,
        // The user asked for this build by ticking the box in the dialog.
        acknowledge_warnings: true,
    };
    match converter.start(app, &store.get(), request) {
        Ok(_) => AutoCompile::Started { file },
        Err(err) => AutoCompile::Failed(err.to_string()),
    }
}

fn quant_from_files(files: &[DownloadFile]) -> String {
    let haystack = files
        .iter()
        .map(|file| file.path.to_ascii_uppercase())
        .collect::<Vec<_>>()
        .join(" ");
    QUANT_TOKENS
        .iter()
        .find(|token| haystack.contains(**token))
        .map(|token| token.to_string())
        .unwrap_or_else(|| "GGUF".into())
}

fn cancelled_payload(
    id: &str,
    repo: &str,
    files_total: usize,
    downloaded: u64,
    total: Option<u64>,
    root: &Path,
) -> DownloadProgress {
    DownloadProgress {
        id: id.to_string(),
        repo: repo.to_string(),
        file: String::new(),
        downloaded,
        total: total.unwrap_or(downloaded),
        percent: None,
        files_done: 0,
        files_total,
        status: "cancelled".into(),
        message: "Download cancelled.".into(),
        saved_path: Some(root.to_string_lossy().to_string()),
        matching_base: None,
        mtp_head: None,
        mtp_main: None,
        vision_projector: None,
        vision_main: None,
    }
}

fn emit_progress(app: &AppHandle, payload: DownloadProgress) {
    let _ = app.emit("download://progress", payload);
}

fn emit_error(
    app: &AppHandle,
    id: &str,
    repo: &str,
    file: &DownloadFile,
    files_total: usize,
    message: String,
) {
    emit_progress(
        app,
        DownloadProgress {
            id: id.to_string(),
            repo: repo.to_string(),
            file: file.path.clone(),
            downloaded: 0,
            total: file.size,
            percent: None,
            files_done: 0,
            files_total,
            status: "error".into(),
            message,
            saved_path: None,
            matching_base: None,
            mtp_head: None,
            mtp_main: None,
            vision_projector: None,
            vision_main: None,
        },
    );
}

fn validate_repo(repo: &str) -> AppResult<()> {
    let parts: Vec<&str> = repo.split('/').collect();
    if parts.len() != 2
        || parts.iter().any(|part| {
            part.is_empty()
                || *part == "."
                || *part == ".."
                || !part
                    .chars()
                    .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.'))
        })
    {
        return Err(AppError::message(
            "A Hugging Face model id must look like \"owner/model\".",
        ));
    }
    Ok(())
}

fn safe_relative(path: &str) -> AppResult<PathBuf> {
    let mut out = PathBuf::new();
    for segment in path.split('/') {
        if segment.is_empty()
            || segment == "."
            || segment == ".."
            || segment.contains('\\')
            || segment.chars().any(|ch| ch == '\0')
        {
            return Err(AppError::message(
                "The file path contains an unsafe segment.",
            ));
        }
        out.push(segment);
    }
    if out.as_os_str().is_empty() {
        return Err(AppError::message("The file path is empty."));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::now_ms;
    use std::{
        fs,
        io::{Read, Write},
        net::TcpListener,
        time::{Duration, Instant},
    };

    fn entry(path: &str, size: u64) -> TreeEntry {
        TreeEntry {
            kind: Some("file".into()),
            path: path.into(),
            size: Some(size),
            lfs: None,
        }
    }

    #[test]
    fn detects_common_quants_without_matching_ud_prefix() {
        assert_eq!(
            detect_quant("Qwen_Qwen3-4B-Q4_K_M.gguf"),
            Some("Q4_K_M".into())
        );
        assert_eq!(
            detect_quant("qwen3-30b-a3b-ud-q4_k_xl.gguf"),
            Some("UD-Q4_K_XL".into())
        );
        assert_eq!(detect_quant("model.gguf"), None);
    }

    #[test]
    fn groups_split_shards_and_skips_sidecars() {
        let quants = build_quants(vec![
            entry("Q4_K_M/model-00001-of-00002.gguf", 100),
            entry("Q4_K_M/model-00002-of-00002.gguf", 100),
            entry("mmproj-model-f16.gguf", 50),
            entry("Q8_0/model.gguf", 400),
            entry("README.md", 2),
        ]);
        assert_eq!(quants.len(), 2);
        assert_eq!(quants[0].quant, "Q4_K_M");
        assert_eq!(quants[0].format, "gguf");
        assert_eq!(quants[0].files.len(), 2);
        assert_eq!(quants[0].size_bytes, 200);
        assert_eq!(quants[1].quant, "Q8_0");
    }

    #[test]
    fn lists_preconverted_jns_builds_apart_from_gguf_quants() {
        let quants = build_quants(vec![
            entry("qwen3.5-9b-q4km.jns", 120),
            entry("qwen3.5-9b-mtp-q4k.jns", 10),
            entry("Qwen3.5-9B-Q4_K_M.gguf", 200),
        ]);
        assert_eq!(quants.len(), 2);
        assert_eq!(quants[0].format, "gguf");
        let jns = quants
            .iter()
            .find(|quant| quant.format == "jns")
            .expect("the pre-converted build is listed");
        assert_eq!(jns.quant, "qwen3.5-9b-q4km");
        assert_eq!(jns.files.len(), 1);
        assert!(!jns.files[0].path.contains("mtp"));
    }

    #[test]
    fn finds_detached_mtp_heads_for_gguf_and_jns_repos() {
        let entries = vec![
            entry("Qwen4-35B-A3B-Target-Q4_K_M.gguf", 100),
            entry("mtp-Qwen4-35B-A3B-Q8_0.gguf", 20),
            entry("mtp-Qwen4-35B-A3B-F16.gguf", 40),
            entry("mmproj-Qwen4-35B-A3B-F16.gguf", 50),
        ];
        let heads = build_mtp_files(&entries);
        assert_eq!(heads.len(), 2);
        assert_eq!(heads[0].quant, "Q8_0");
        assert_eq!(heads[1].quant, "F16");
        assert!(heads.iter().all(|head| !head.path.contains("mmproj")));

        let janas = build_mtp_files(&[
            entry("qwen3.5-9b-q4km.jns", 120),
            entry("qwen3.5-9b-mtp-q4k.jns", 10),
            entry(
                "Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q4_K_M.jns",
                100,
            ),
        ]);
        assert_eq!(janas.len(), 1);
        assert_eq!(janas[0].path, "qwen3.5-9b-mtp-q4k.jns");
    }

    #[test]
    fn keeps_a_native_mtp_main_in_the_jns_download_picker() {
        let main = "Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q4_K_M.jns";
        let sidecar = "Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q4_K_M-mtp.jns";
        let quants = build_quants(vec![entry(main, 100), entry(sidecar, 10)]);
        assert_eq!(quants.len(), 1);
        assert_eq!(
            quants[0].quant,
            "qwen3.6-35b-a3b-uncensored-heretic-native-mtp-preserved-q4_k_m"
        );
        assert_eq!(quants[0].files.len(), 1);
        assert_eq!(quants[0].files[0].path, main);
    }

    #[test]
    fn keeps_a_native_mtp_gguf_main_out_of_the_head_list() {
        let native = "Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q4_K_M.gguf";
        let named = "Qwen3.6-35B-A3B-MTP-Q4_K_M.gguf";
        let plain = "Qwen3.6-35B-A3B-Q5_K_M.gguf";
        let head = "qwen4-mtp-q4k.gguf";
        let main = "qwen4-Q4_K_M.gguf";
        let entries = vec![
            entry(native, 200),
            entry(named, 210),
            entry(plain, 220),
            entry(head, 100),
            entry(main, 2_000),
        ];

        let quants = build_quants(entries.clone());
        let paths: Vec<&str> = quants
            .iter()
            .flat_map(|quant| quant.files.iter().map(|file| file.path.as_str()))
            .collect();
        assert!(paths.contains(&native), "{paths:?}");
        assert!(paths.contains(&named), "{paths:?}");
        assert!(paths.contains(&main), "{paths:?}");
        assert!(!paths.contains(&head), "{paths:?}");

        let heads = build_mtp_files(&entries);
        let head_paths: Vec<&str> = heads.iter().map(|head| head.path.as_str()).collect();
        assert!(!head_paths.contains(&native), "{head_paths:?}");
        assert!(!head_paths.contains(&named), "{head_paths:?}");
        assert!(head_paths.contains(&head), "{head_paths:?}");
    }

    #[test]
    fn groups_lamq_ternary_and_low_bit_quants() {
        let quants = build_quants(vec![
            entry("Qwen4-35B-A3B-LookAtMyQuant-14.7.jns", 100),
            entry("qwen4-35b-a3b-lamq-14.7-mtp.jns", 5),
            entry("Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf", 100),
            entry("Qwen4-35B-A3B-UD-IQ1_M-00002-of-00002.gguf", 100),
            entry("Ternary-Bonsai-2-27B-PTQ1_0.gguf", 90),
        ]);
        assert_eq!(quants.len(), 3, "{quants:?}");
        let jns = quants
            .iter()
            .find(|quant| quant.format == "jns")
            .expect("the LAMQ build is listed");
        assert_eq!(jns.files.len(), 1);
        assert!(!jns.files[0].path.contains("mtp"));
        let iq1 = quants
            .iter()
            .find(|quant| quant.quant == "IQ1_M")
            .expect("the IQ1_M pair is one download");
        assert_eq!(iq1.files.len(), 2);
        assert_eq!(iq1.size_bytes, 200);
        assert!(quants.iter().any(|quant| quant.quant == "PTQ1_0"));
    }

    #[test]
    fn compiles_the_first_shard_of_a_split_download() {
        let root = Path::new("/models/org/repo");
        let files = [
            DownloadFile {
                path: "Q4_K_M/m-00002-of-00003.gguf".into(),
                size: 1,
            },
            DownloadFile {
                path: "Q4_K_M/m-00001-of-00003.gguf".into(),
                size: 1,
            },
            DownloadFile {
                path: "mtp-Qwen4-Q8_0.gguf".into(),
                size: 1,
            },
        ];
        let (input, output) = compile_target(root, &files).expect("a target");
        assert_eq!(input, root.join("Q4_K_M").join("m-00001-of-00003.gguf"));
        assert_eq!(output, root.join("Q4_K_M").join("m-00001-of-00003.jns"));
    }

    #[test]
    fn mixed_repo_lists_vision_jns_heads_and_per_format_recommendations() {
        let entries = vec![
            entry("Qwen3.5-9B-Q4_K_M.gguf", 1000),
            entry("Qwen3.5-9B-Q8_0.gguf", 2000),
            entry("mmproj-F16.gguf", 50),
            entry("mmproj-Q8_0.gguf", 20),
            entry("mtp-Qwen3.5-9B-Q8_0.gguf", 40),
            entry("mtp-Qwen3.5-9B-F16.gguf", 80),
            entry("qwen3.5-9b-q4km.jns", 1200),
            entry("qwen3.5-9b-q4km.vision.jns", 30),
            entry("mmproj-qwen3.5.jns", 31),
            entry("qwen3.5-9b-mtp-q4k.jns", 25),
        ];
        let quants = build_quants(entries.clone());
        assert_eq!(quants.len(), 3, "{quants:?}");
        assert_eq!(quants.iter().filter(|q| q.format == "gguf").count(), 2);
        assert_eq!(quants.iter().filter(|q| q.format == "jns").count(), 1);
        assert!(quants
            .iter()
            .flat_map(|q| q.files.iter())
            .all(|file| !file.path.contains(".vision.jns")
                && !file.path.contains("mtp-")));

        let mut projectors = build_mmproj_files(&entries);
        assert_eq!(projectors.len(), 3, "{projectors:?}");
        assert_eq!(
            projectors.iter().filter(|item| item.format == "gguf").count(),
            2
        );
        assert_eq!(
            projectors.iter().filter(|item| item.format == "jns").count(),
            1
        );
        assert!(
            projectors
                .iter()
                .all(|item| !item.path.contains("mmproj-qwen3.5.jns")),
            "only .vision.jns files are Janas projectors"
        );
        mark_format_recommendations(&mut projectors);
        assert_eq!(
            projectors
                .iter()
                .find(|item| item.format == "gguf" && item.recommended)
                .map(|item| item.path.as_str()),
            Some("mmproj-F16.gguf")
        );
        assert_eq!(
            projectors
                .iter()
                .find(|item| item.format == "jns" && item.recommended)
                .map(|item| item.path.as_str()),
            Some("qwen3.5-9b-q4km.vision.jns")
        );

        let mut heads = build_mtp_files(&entries);
        assert_eq!(heads.len(), 3, "{heads:?}");
        assert_eq!(heads.iter().filter(|item| item.format == "gguf").count(), 2);
        assert_eq!(heads.iter().filter(|item| item.format == "jns").count(), 1);
        mark_format_recommendations(&mut heads);
        assert_eq!(
            heads
                .iter()
                .find(|item| item.format == "gguf" && item.recommended)
                .map(|item| item.path.as_str()),
            Some("mtp-Qwen3.5-9B-Q8_0.gguf")
        );
        assert_eq!(
            heads
                .iter()
                .find(|item| item.format == "jns" && item.recommended)
                .map(|item| item.path.as_str()),
            Some("qwen3.5-9b-mtp-q4k.jns")
        );
    }

    #[test]
    fn finished_download_detects_vision_and_native_jns_mtp_pairs() {
        let root = std::env::temp_dir().join(format!(
            "janas-download-pair-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).unwrap();
        let main = root.join("qwen3.5-9b-q4km.jns");
        let projector = root.join("qwen3.5-9b-q4km.vision.jns");
        let head = root.join("qwen3.5-9b-mtp-q4k.jns");
        // Make the main much larger than its head so the size check passes.
        let mut main_spec = crate::jns::TestJns::new("qwen35", 1024, 24);
        main_spec.pad_bytes = 64 * 1024;
        main_spec.write(&main).unwrap();
        let mut projector_spec = crate::jns::TestJns::new("qwen3vl_vision", 1024, 0);
        projector_spec.projection_dim = Some(1024);
        projector_spec.write(&projector).unwrap();
        crate::jns::TestJns::new("qwen35", 1024, 1)
            .write(&head)
            .unwrap();
        let files = vec![
            DownloadFile {
                path: "qwen3.5-9b-q4km.jns".into(),
                size: 5000,
            },
            DownloadFile {
                path: "qwen3.5-9b-q4km.vision.jns".into(),
                size: 300,
            },
            DownloadFile {
                path: "qwen3.5-9b-mtp-q4k.jns".into(),
                size: 300,
            },
        ];
        let (found_projector, found_main) = download_vision_pair(&root, &files);
        assert_eq!(found_projector.as_deref(), Some(projector.to_string_lossy().as_ref()));
        assert_eq!(found_main.as_deref(), Some(main.to_string_lossy().as_ref()));
        let (found_head, found_head_main) = download_mtp_pair(&root, &files);
        assert_eq!(found_head.as_deref(), Some(head.to_string_lossy().as_ref()));
        assert_eq!(found_head_main.as_deref(), Some(main.to_string_lossy().as_ref()));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn splits_mmproj_from_main_quants_and_prefers_f16() {
        let entries = vec![
            entry("Qwen2.5-VL-7B-Q4_K_M.gguf", 100),
            entry("Qwen2.5-VL-7B-Q8_0.gguf", 400),
            entry("mmproj-model-q8_0.gguf", 20),
            entry("mmproj-model-f16.gguf", 50),
            entry("mmproj-model-bf16.gguf", 45),
        ];
        let mains = build_quants(entries.clone());
        assert!(
            mains
                .iter()
                .all(|quant| quant.files.iter().all(|file| !file.path.contains("mmproj"))),
            "projectors must stay out of the main quantization list"
        );

        let projectors = build_mmproj_files(&entries);
        assert_eq!(projectors.len(), 3);
        assert_eq!(projectors[0].quant, "F16");
        assert_eq!(projectors[1].quant, "BF16");
        assert_eq!(projectors[2].quant, "Q8_0");
    }

    #[test]
    fn draft_search_term_drops_parameter_and_format_suffixes() {
        assert_eq!(
            draft_search_term("Qwen2.5-7B-Instruct-GGUF").as_deref(),
            Some("Qwen2.5")
        );
        assert_eq!(
            draft_search_term("gemma-3-4b-it-GGUF").as_deref(),
            Some("gemma")
        );
        assert_eq!(
            draft_search_term("Llama-3.2-3B-Instruct-GGUF").as_deref(),
            Some("Llama")
        );
    }

    #[test]
    fn tiny_draft_labels_only_match_whole_size_tokens() {
        assert_eq!(
            tiny_draft_label("Qwen/Qwen2.5-0.5B-Instruct-GGUF").as_deref(),
            Some("0.5B")
        );
        assert_eq!(
            tiny_draft_label("org/model-1.5b-it").as_deref(),
            Some("1.5B")
        );
        assert_eq!(tiny_draft_label("org/model-1B-it").as_deref(), Some("1B"));
        assert_eq!(tiny_draft_label("org/model-7B-it"), None);
        assert_eq!(tiny_draft_label("org/model-21B-it"), None);
    }

    #[test]
    fn rejects_path_traversal() {
        assert!(safe_relative("../../etc/passwd").is_err());
        assert!(safe_relative("sub/file.gguf").is_ok());
        assert_eq!(
            safe_relative("sub/file.gguf").unwrap(),
            Path::new("sub").join("file.gguf")
        );
    }

    #[test]
    fn validates_repo_ids() {
        assert!(validate_repo("Qwen/Qwen3-4B-GGUF").is_ok());
        assert!(validate_repo("not-a-repo").is_err());
        assert!(validate_repo("../evil").is_err());
    }

    #[test]
    fn card_image_urls_accept_web_addresses_only() {
        assert!(card_image_url("https://huggingface.co/a/b/resolve/main/x.png").is_ok());
        assert!(card_image_url("http://example.com/x.png").is_ok());
        assert!(card_image_url("file:///etc/passwd").is_err());
        assert!(card_image_url("javascript:alert(1)").is_err());
        assert!(card_image_url("data:image/png;base64,AAAA").is_err());
        assert!(card_image_url("https://user:pass@example.com/x.png").is_err());
        assert!(card_image_url("not a url").is_err());
    }

    #[test]
    fn private_image_hosts_are_refused() {
        assert!(!is_public_ip("127.0.0.1".parse().unwrap()));
        assert!(!is_public_ip("10.1.2.3".parse().unwrap()));
        assert!(!is_public_ip("192.168.0.2".parse().unwrap()));
        assert!(!is_public_ip("169.254.1.1".parse().unwrap()));
        assert!(!is_public_ip("100.64.0.1".parse().unwrap()));
        assert!(!is_public_ip("::1".parse().unwrap()));
        assert!(!is_public_ip("fd00::1".parse().unwrap()));
        assert!(!is_public_ip("::ffff:127.0.0.1".parse().unwrap()));
        assert!(is_public_ip("1.1.1.1".parse().unwrap()));
        assert!(is_public_ip("2606:4700::1111".parse().unwrap()));
    }

    #[test]
    fn only_hub_hosts_receive_the_token() {
        assert!(is_hub_host("huggingface.co"));
        assert!(is_hub_host("HuggingFace.co."));
        assert!(is_hub_host("cdn-lfs.hf.co"));
        assert!(!is_hub_host("hf.co.evil.example"));
        assert!(!is_hub_host("not-huggingface.co"));
        assert!(!is_hub_host("img.shields.io"));
    }

    #[test]
    fn card_image_mime_prefers_the_bytes() {
        assert_eq!(
            card_image_mime(Some("application/octet-stream"), b"\x89PNG\r\n\x1a\nrest"),
            Some("image/png".into())
        );
        assert_eq!(
            card_image_mime(Some("text/html"), b"GIF89a...."),
            Some("image/gif".into())
        );
        assert_eq!(
            card_image_mime(Some("image/webp"), b"RIFF\0\0\0\0WEBPVP8 "),
            Some("image/webp".into())
        );
        assert_eq!(
            card_image_mime(Some("image/svg+xml"), b"<svg/>"),
            Some("image/svg+xml".into())
        );
        assert_eq!(card_image_mime(Some("text/html"), b"<html>"), None);
        assert_eq!(card_image_mime(None, b"<html>"), None);
    }

    #[test]
    fn access_errors_separate_authentication_from_permission() {
        let unauthorized = access_error(reqwest::StatusCode::UNAUTHORIZED);
        assert!(unauthorized.contains("401"), "{unauthorized}");
        assert!(
            unauthorized.contains("rejected the access token"),
            "{unauthorized}"
        );
        assert!(
            unauthorized.contains("invalid or expired"),
            "{unauthorized}"
        );
        assert!(
            !unauthorized.contains("accept its licence"),
            "{unauthorized}"
        );

        let forbidden = access_error(reqwest::StatusCode::FORBIDDEN);
        assert!(forbidden.contains("403"), "{forbidden}");
        assert!(forbidden.contains("gated or private"), "{forbidden}");
        assert!(forbidden.contains("accept its licence"), "{forbidden}");
        assert!(forbidden.contains("access token"), "{forbidden}");

        let missing = access_error(reqwest::StatusCode::NOT_FOUND);
        assert!(missing.contains("404"));
        assert!(missing.contains("access token"));
    }

    fn mock_tree_server(
        status: &'static str,
        body: &'static str,
    ) -> (String, std::thread::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
        listener
            .set_nonblocking(true)
            .expect("nonblocking mock server");
        let address = listener.local_addr().expect("mock address");
        let handle = std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(5);
            let (mut stream, _) = loop {
                match listener.accept() {
                    Ok(pair) => break pair,
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        assert!(Instant::now() < deadline, "mock server accept timed out");
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(err) => panic!("mock server accept failed: {err}"),
                }
            };
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .expect("mock read timeout");
            let mut request = Vec::new();
            let mut buffer = [0u8; 1024];
            loop {
                let read = stream.read(&mut buffer).expect("mock request");
                if read == 0 {
                    break;
                }
                request.extend_from_slice(&buffer[..read]);
                if request.windows(4).any(|window| window == b"\r\n\r\n") {
                    break;
                }
            }
            write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .expect("mock response");
            String::from_utf8_lossy(&request).into_owned()
        });
        (format!("http://{address}/api/models"), handle)
    }

    #[tokio::test]
    async fn mock_gated_tree_sends_token_and_names_the_fix() {
        let client = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("mock client");
        for (status, code, expected) in [
            ("401 Unauthorized", "401", "rejected the access token"),
            ("403 Forbidden", "403", "accept its licence"),
        ] {
            let (base, server) = mock_tree_server(status, "{}");
            let error = fetch_quants_from(&client, &base, "org/private", "hf_mock_token")
                .await
                .expect_err("gated tree must fail");
            let request = server.join().expect("mock server result");
            let lower = request.to_ascii_lowercase();
            assert!(
                request.starts_with(
                    "GET /api/models/org/private/tree/main?recursive=true&expand=true HTTP/1.1"
                ),
                "unexpected request target: {request}"
            );
            assert!(
                lower.contains("authorization: bearer hf_mock_token"),
                "token was not sent: {request}"
            );
            assert!(error.contains(code), "{error}");
            assert!(error.contains(expected), "{error}");
            assert!(!error.contains("hf_mock_token"), "token leaked: {error}");
        }
    }

    #[tokio::test]
    async fn mock_gated_tree_without_token_stays_unauthenticated() {
        let client = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("mock client");
        let (base, server) = mock_tree_server("401 Unauthorized", "{}");
        let error = fetch_quants_from(&client, &base, "org/private", "")
            .await
            .expect_err("gated tree must fail");
        let request = server
            .join()
            .expect("mock server result")
            .to_ascii_lowercase();
        assert!(!request.contains("authorization:"), "{request}");
        assert!(error.contains("401"), "{error}");
        assert!(error.contains("rejected the access token"), "{error}");
    }

    #[tokio::test]
    async fn mock_public_tree_omits_blank_token() {
        let client = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("mock client");
        let (base, server) = mock_tree_server("200 OK", "[]");
        let quants = fetch_quants_from(&client, &base, "org/public", "   ")
            .await
            .expect("public tree");
        assert!(quants.is_empty());
        let request = server.join().expect("mock server result");
        assert!(
            request.starts_with(
                "GET /api/models/org/public/tree/main?recursive=true&expand=true HTTP/1.1"
            ),
            "{request}"
        );
        assert!(
            !request.to_ascii_lowercase().contains("authorization:"),
            "{request}"
        );
    }

    #[tokio::test]
    async fn mock_checksum_lookup_rejects_auth_errors() {
        let client = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("mock client");
        let (base, server) = mock_tree_server("403 Forbidden", "{}");
        let error = fetch_checksums_from(&client, &base, "org/private", "hf_mock_token")
            .await
            .expect_err("checksum lookup must fail");
        let request = server.join().expect("mock server result");
        assert!(
            request
                .to_ascii_lowercase()
                .contains("authorization: bearer hf_mock_token"),
            "token was not sent: {request}"
        );
        assert!(error.contains("403"), "{error}");
        assert!(error.contains("gated or private"), "{error}");
        assert!(!error.contains("hf_mock_token"), "token leaked: {error}");
    }

    #[tokio::test]
    async fn mock_checksum_lookup_returns_lfs_oids() {
        let client = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("mock client");
        let body = r#"[{"path":"model.gguf","lfs":{"size":3,"oid":"abc123"}}]"#;
        let (base, server) = mock_tree_server("200 OK", body);
        let checksums = fetch_checksums_from(&client, &base, "org/public", "")
            .await
            .expect("checksum lookup");
        assert_eq!(checksums.get("model.gguf"), Some(&"abc123".to_string()));
        let request = server
            .join()
            .expect("mock server result")
            .to_ascii_lowercase();
        assert!(!request.contains("authorization:"), "{request}");
    }

    #[test]
    fn timestamps_are_available() {
        assert!(now_ms() > 0);
    }

    #[test]
    fn compiles_the_first_gguf_of_a_finished_download() {
        let root = Path::new("/models/org/repo");
        let files = [
            DownloadFile {
                path: "Qwen-Q4_K_M.gguf".into(),
                size: 1,
            },
            DownloadFile {
                path: "mmproj-F16.gguf".into(),
                size: 1,
            },
        ];
        let (input, output) = compile_target(root, &files).expect("a target");
        assert_eq!(input, root.join("Qwen-Q4_K_M.gguf"));
        assert_eq!(output, root.join("Qwen-Q4_K_M.jns"));
    }

    #[test]
    fn skips_jobs_with_nothing_to_compile() {
        assert!(compile_target(Path::new("/models"), &[]).is_none());
        let readme = [DownloadFile {
            path: "README.md".into(),
            size: 1,
        }];
        assert!(compile_target(Path::new("/models"), &readme).is_none());
        let escape = [DownloadFile {
            path: "../escape.gguf".into(),
            size: 1,
        }];
        assert!(compile_target(Path::new("/models"), &escape).is_none());
    }

    fn library_model(name: &str, architecture: &str, lora: bool) -> crate::system::LibraryModel {
        crate::system::LibraryModel {
            name: name.into(),
            path: format!("/models/{name}.gguf"),
            format: "GGUF".into(),
            size_bytes: 100 * 1024 * 1024,
            quant: "Q4_K_M".into(),
            architecture: architecture.into(),
            parameters: "8B".into(),
            publisher: "local".into(),
            repo: None,
            downloaded_at: None,
            thinking: false,
            tools: false,
            capabilities_source: "test".into(),
            duplicate: false,
            same_repo_count: 1,
            fit: crate::fit::estimate_model_fit(
                100 * 1024 * 1024,
                Some(32),
                4_096,
                &crate::fit::HardwareProfile::default(),
            ),
            lora,
            mmproj: false,
            moe: false,
            expert_count: None,
            expert_used_count: None,
            mtp_sidecar: false,
            mtp_head: false,
            mtp_configured: false,
            mtp_sidecar_path: None,
        }
    }

    #[test]
    fn classifies_repositories_from_tags_and_file_trees() {
        let mixed = vec![
            entry("model-Q4_K_M.gguf", 100),
            entry("mmproj-f16.gguf", 10),
            entry("adapter-lora-f16.gguf", 5),
        ];
        let tags = vec![
            "gguf".to_string(),
            "lora".to_string(),
            "base_model:meta-llama/Llama-3.1-8B-Instruct".to_string(),
        ];
        assert_eq!(classify_repo_kind(&tags, &mixed), "mixed");

        let base_only = vec![
            entry("model-Q4_K_M.gguf", 100),
            entry("mmproj-f16.gguf", 10),
        ];
        assert_eq!(
            classify_repo_kind(&["gguf".to_string()], &base_only),
            "base"
        );
        assert_eq!(
            classify_repo_kind(&["gguf".to_string(), "peft".to_string()], &base_only),
            "mixed"
        );

        let lora_only = vec![entry("style-lora-f16.gguf", 5)];
        assert_eq!(
            classify_repo_kind(&["gguf".to_string()], &lora_only),
            "lora"
        );
        // A neutral file name still counts when the tag says adapter.
        assert_eq!(
            classify_repo_kind(
                &["gguf".to_string(), "lora".to_string()],
                &[entry("style.weights.gguf", 5)]
            ),
            "lora"
        );
        // Projectors and MTP heads are never adapters or base quants.
        assert!(!is_lora_file_name("mmproj-lora.gguf"));
        assert!(!is_lora_file_name("mtp-lora.gguf"));
        assert!(is_lora_file_name("Qwen2.5-7B-lora-Q8_0.gguf"));
    }

    #[test]
    fn reads_a_base_model_hint_from_the_card_or_tags() {
        let card = serde_json::json!({"base_model": "meta-llama/Llama-3.1-8B-Instruct"});
        assert_eq!(
            extract_base_model_hint(&[], Some(&card)).as_deref(),
            Some("meta-llama/Llama-3.1-8B-Instruct")
        );

        let list = serde_json::json!({"base_model": ["org/Model-A", "org/Model-B"]});
        assert_eq!(
            extract_base_model_hint(&[], Some(&list)).as_deref(),
            Some("org/Model-A")
        );

        let objects = serde_json::json!({"base_model": [{"id": "org/Model-C"}]});
        assert_eq!(
            extract_base_model_hint(&[], Some(&objects)).as_deref(),
            Some("org/Model-C")
        );

        let tags = vec![
            "gguf".to_string(),
            "lora".to_string(),
            "base_model:adapter:qwen/Qwen2.5-7B-Instruct".to_string(),
        ];
        assert_eq!(
            extract_base_model_hint(&tags, None).as_deref(),
            Some("qwen/Qwen2.5-7B-Instruct")
        );

        assert_eq!(extract_base_model_hint(&["gguf".to_string()], None), None);
    }

    #[test]
    fn lists_lora_adapters_apart_from_base_quants() {
        let entries = vec![
            entry("model-Q4_K_M.gguf", 100),
            entry("mmproj-f16.gguf", 10),
            entry("adapter-lora-q8_0.gguf", 3),
            entry("adapter-lora-f16.gguf", 5),
        ];
        let quants = build_quants(entries.clone());
        assert!(
            quants
                .iter()
                .all(|quant| quant.files.iter().all(|file| !file.path.contains("lora"))),
            "adapters must stay out of the base quantization list"
        );
        assert_eq!(quants.len(), 1);
        assert_eq!(quants[0].quant, "Q4_K_M");

        let loras = build_lora_files(&entries);
        assert_eq!(loras.len(), 2);
        assert_eq!(loras[0].path, "adapter-lora-f16.gguf");
        assert!(loras[0].recommended);
        assert_eq!(loras[1].quant, "Q8_0");
    }

    #[test]
    fn matching_local_bases_respects_family_and_size() {
        let library = vec![
            library_model("Llama-3.1-8B-Instruct-Q4_K_M", "Llama", false),
            library_model("Llama-3.2-3B-Instruct-Q4_K_M", "Llama", false),
            library_model("Qwen2.5-7B-Instruct-Q4_K_M", "Qwen2", false),
            library_model("style-lora-f16", "Llama", true),
        ];
        assert_eq!(
            matching_local_bases(
                Some("meta-llama/Llama-3.1-8B-Instruct"),
                "someone/Llama-3.1-8B-Instruct-lora",
                &library,
            ),
            vec!["Llama-3.1-8B-Instruct-Q4_K_M".to_string()]
        );
        // Without a hint, the repository name is the descriptor.
        assert_eq!(
            matching_local_bases(None, "someone/Qwen2.5-7B-Instruct-lora", &library),
            vec!["Qwen2.5-7B-Instruct-Q4_K_M".to_string()]
        );

        // A pre-converted .jns model cannot load a GGUF adapter.
        let mut janas = library_model("Llama-3.1-8B-Instruct", "Llama", false);
        janas.format = "JNS".into();
        assert!(matching_local_bases(
            Some("meta-llama/Llama-3.1-8B-Instruct"),
            "someone/lora",
            &[janas]
        )
        .is_empty());
    }

    #[test]
    fn reads_license_languages_and_datasets_from_every_card_shape() {
        let card = serde_json::json!({
            "license": "apache-2.0",
            "language": ["en", "fr", "en"],
            "datasets": [{"name": "squad"}, "wikitext"]
        });
        assert_eq!(
            extract_license(&[], Some(&card)).as_deref(),
            Some("apache-2.0")
        );
        assert_eq!(extract_languages(&[], Some(&card)), vec!["en", "fr"]);
        assert_eq!(extract_datasets(Some(&card)), vec!["squad", "wikitext"]);

        // Older cards carry the same facts as tags.
        let tags = vec!["license:mit".to_string(), "language:de".to_string()];
        assert_eq!(extract_license(&tags, None).as_deref(), Some("mit"));
        assert_eq!(extract_languages(&tags, None), vec!["de"]);
        assert!(extract_datasets(None).is_empty());
    }

    #[test]
    fn strips_yaml_frontmatter_from_model_cards() {
        let card = "---\nlicense: mit\nbase_model: org/base\n---\n# Title\n\nBody.\n";
        assert_eq!(strip_frontmatter(card), "# Title\n\nBody.\n");
        let crlf = "---\r\nlicense: mit\r\n---\r\nBody\r\n";
        assert_eq!(strip_frontmatter(crlf), "Body\r\n");
        assert_eq!(strip_frontmatter("# Plain\n"), "# Plain\n");
        assert_eq!(
            strip_frontmatter("---\nunterminated\n"),
            "---\nunterminated\n"
        );
        // Horizontal rules are not YAML and stay in the body.
        assert_eq!(
            strip_frontmatter("---\n\n---\nBody\n"),
            "---\n\n---\nBody\n"
        );
    }

    #[test]
    fn truncates_long_cards_on_a_character_boundary() {
        let text = "é".repeat(10);
        assert_eq!(truncate_chars(&text, 3), "ééé");
        assert_eq!(truncate_chars(&text, 10), text);
    }
}
