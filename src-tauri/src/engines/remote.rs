//! Remote Link mode runner.
//!
//! The remote engine is not an OS process. It is an OpenAI-compatible HTTP
//! endpoint reached through a profile saved in `settings.json`. `spawn_process`
//! runs a connection handshake (best-effort `/health` and `/props`, mandatory
//! `/v1/models`) and records the resolved model and context window in the
//! launch. `kill_process` only clears that state. No remote credential is ever
//! logged, stored in an error message, or sent to the webview.

use std::{
    sync::Mutex,
    time::Duration,
};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tauri::{AppHandle, Emitter, Runtime};

use crate::{
    engine::{EngineLog, EngineSnapshot, EngineStatus},
    engines::{
        supervisor_handle, EngineKind, EngineLaunch, EngineProbe, EngineRunner,
    },
    error::{AppError, AppResult},
    settings::{AppSettings, RemoteProfile},
    util::now_ms,
};

/// Connect timeout for every remote request. Stalled TCP or TLS handshakes
/// surface as `Disconnected` instead of parking a chat or agent turn.
pub const REMOTE_CONNECT_TIMEOUT_SECS: u64 = 10;
/// Idle timeout for a streaming remote reply. The SSE proxy enforces the same
/// number while reading response bytes.
pub const REMOTE_STREAM_IDLE_TIMEOUT_SECS: u64 = 120;

const PROBE_TIMEOUT_SECS: u64 = 30;
const DEFAULT_CONTEXT_WINDOW: u32 = 8_192;
const MIN_CONTEXT_WINDOW: u32 = 512;
const MAX_CONTEXT_WINDOW: u32 = 1_048_576;
const HEALTH_POLL_INTERVAL_SECS: u64 = 15;
const HEALTH_FAILURE_LIMIT: u32 = 2;

/// One model advertised by a remote endpoint's `GET /v1/models` route.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteModelInfo {
    pub id: String,
    #[serde(default)]
    pub context_length: Option<u32>,
}

/// Runtime snapshot of the active remote link. It carries the API key and is
/// never serialized or emitted.
#[derive(Clone)]
pub struct RemoteRuntime {
    pub profile_id: String,
    pub profile_name: String,
    /// Normalized base URL without a trailing slash or `/v1`.
    pub base_url: String,
    pub api_key: String,
    pub headers: Vec<(String, String)>,
    pub tls_insecure_skip_verify: bool,
}

impl std::fmt::Debug for RemoteRuntime {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RemoteRuntime")
            .field("profile_id", &self.profile_id)
            .field("profile_name", &self.profile_name)
            .field("base_url", &self.base_url)
            .field("api_key", &if self.api_key.is_empty() { "" } else { "<redacted>" })
            .field("headers", &self.headers.iter().map(|(name, _)| name).collect::<Vec<_>>())
            .field("tls_insecure_skip_verify", &self.tls_insecure_skip_verify)
            .finish()
    }
}

/// Serializable result of `remote_test_connection`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteTestResult {
    pub base_url: String,
    pub models: Vec<RemoteModelInfo>,
    pub selected_model: Option<String>,
    pub context_window: Option<u32>,
    pub health_status: Option<u16>,
    pub props_status: Option<u16>,
    pub message: String,
}

// ---------------------------------------------------------------------------
// URL helpers
// ---------------------------------------------------------------------------

/// Validate a user-entered remote base URL and return its canonical form.
///
/// Trailing slashes, a trailing `/v1`, duplicate slashes, query strings and
/// fragments are removed. `http://host:8080`, `http://host:8080/v1/` and
/// `https://openai.com/v1` all become clean bases that [`api_url`] and
/// [`root_url`] can extend without duplicating `/v1`.
pub fn normalize_base_url(raw: &str) -> AppResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(AppError::message(
            "Enter the remote endpoint URL, for example http://192.168.1.50:8080 or https://api.openai.com.",
        ));
    }
    let mut url = reqwest::Url::parse(trimmed).map_err(|err| {
        AppError::message(format!(
            "The remote endpoint URL is not valid: {err}. Include http:// or https://."
        ))
    })?;
    match url.scheme() {
        "http" | "https" => {}
        other => {
            return Err(AppError::message(format!(
                "The remote endpoint URL uses the unsupported scheme \"{other}\". Use http:// or https://."
            )))
        }
    }
    if url.host_str().map(str::trim).unwrap_or_default().is_empty() {
        return Err(AppError::message(
            "The remote endpoint URL has no host name. For example: http://192.168.1.50:8080.",
        ));
    }
    url.set_query(None);
    url.set_fragment(None);

    let mut path = url.path().trim_end_matches('/').to_string();
    while path.contains("//") {
        path = path.replace("//", "/");
    }
    if let Some(stripped) = path.strip_suffix("/v1") {
        path = stripped.trim_end_matches('/').to_string();
    }
    url.set_path(if path.is_empty() { "/" } else { &path });

    let mut normalized = url.to_string();
    while normalized.ends_with('/') {
        normalized.pop();
    }
    Ok(normalized)
}

/// Build an OpenAI-style API URL. Most endpoints serve their routes under
/// `/v1`, so the base may arrive with or without a trailing `/v1` and the
/// result has exactly one. Versioned OpenAI-compatible roots such as Gemini's
/// `https://generativelanguage.googleapis.com/v1beta/openai` already serve
/// `/models` and `/chat/completions` directly, so they get no extra `/v1`.
pub fn api_url(base_url: &str, path: &str) -> String {
    let base = base_url.trim().trim_end_matches('/');
    let base = base.strip_suffix("/v1").unwrap_or(base).trim_end_matches('/');
    let path = path.trim().trim_start_matches('/');
    let path = path.strip_prefix("v1/").unwrap_or(path);
    if base_serves_routes_directly(base) {
        format!("{base}/{path}")
    } else {
        format!("{base}/v1/{path}")
    }
}

/// True when the base URL path is an API root that already names a version
/// before its provider segment, such as Gemini's `/v1beta/openai`. Only the
/// path is checked, so a host like `openai.com` still gets `/v1`. Groq-style
/// bases end in `/openai` without a version (their `/v1` was stripped during
/// normalization), so they keep `/v1`.
fn base_serves_routes_directly(base: &str) -> bool {
    let without_scheme = base
        .split_once("://")
        .map(|(_, rest)| rest)
        .unwrap_or(base);
    let Some((_, path)) = without_scheme.split_once('/') else {
        return false;
    };
    let segments: Vec<&str> = path
        .trim_matches('/')
        .split('/')
        .filter(|segment| !segment.is_empty())
        .collect();
    let Some((&last, rest)) = segments.split_last() else {
        return false;
    };
    if !last.eq_ignore_ascii_case("openai") {
        return false;
    }
    rest.last()
        .map(|segment| is_api_version_segment(segment))
        .unwrap_or(false)
}

/// A path segment such as `v1`, `v1beta` or `v2alpha`.
fn is_api_version_segment(segment: &str) -> bool {
    let lower = segment.to_ascii_lowercase();
    let mut chars = lower.chars();
    matches!(chars.next(), Some('v'))
        && matches!(chars.next(), Some(version) if version.is_ascii_digit())
}

/// Build a server-root URL such as `/health` or `/props`.
pub fn root_url(base_url: &str, path: &str) -> String {
    let base = base_url.trim().trim_end_matches('/');
    let base = base.strip_suffix("/v1").unwrap_or(base).trim_end_matches('/');
    let path = path.trim().trim_start_matches('/');
    format!("{base}/{path}")
}

pub fn chat_completions_url(base_url: &str) -> String {
    api_url(base_url, "chat/completions")
}

/// True when a model id looks like a text chat model rather than a TTS,
/// embedding, image, video or live-audio model. Link mode lists and
/// auto-selection use this so providers whose model list starts with
/// non-chat models (Gemini starts with `gemini-2.5-flash-preview-tts`) do
/// not pick a model that rejects chat completions.
pub fn is_chat_capable_model(id: &str) -> bool {
    let lower = id.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|token| !token.is_empty())
        .collect();
    let has = |needle: &str| tokens.iter().any(|token| *token == needle);
    if has("tts")
        || has("embedding")
        || has("embed")
        || has("image")
        || has("images")
        || has("imagen")
        || has("veo")
        || has("lyria")
        || has("aqa")
        || has("sora")
        || lower.contains("nano-banana")
        || lower.contains("native-audio")
        || lower.contains("audio-dialog")
        || lower.contains("live-api")
    {
        return false;
    }
    // Gemini Live models use "-live-" or a leading "live-" segment.
    if lower.contains("-live") || lower.starts_with("live-") {
        return false;
    }
    true
}

/// The model a Remote Link profile is expected to run when its saved default
/// is chat-capable. Returns `None` when the default is unset or names a TTS,
/// embedding, image or live-audio model, because the handshake resolves a chat
/// model from the endpoint instead.
pub fn expected_chat_model(saved_model: Option<&str>) -> Option<String> {
    saved_model
        .map(str::trim)
        .filter(|model| !model.is_empty())
        .filter(|model| is_chat_capable_model(model))
        .map(str::to_string)
}

/// Keep chat models from a discovered model list. When an endpoint lists only
/// non-chat models, keep the original list so the user can still see what the
/// endpoint offers.
fn filter_chat_models(models: Vec<RemoteModelInfo>) -> Vec<RemoteModelInfo> {
    let chat: Vec<RemoteModelInfo> = models
        .iter()
        .filter(|model| is_chat_capable_model(&model.id))
        .cloned()
        .collect();
    if chat.is_empty() {
        models
    } else {
        chat
    }
}

/// Extra guidance appended to a Remote Link HTTP error when the selected
/// model cannot answer text chat.
pub fn non_chat_model_error_hint(model: &str, error_body: &str) -> Option<String> {
    let lower = error_body.to_ascii_lowercase();
    let model = model.trim();
    let mentions_non_chat = lower.contains("response modalities")
        || lower.contains("multiturn chat is not enabled")
        || lower.contains("does not support text")
        || lower.contains("not a chat model");
    let looks_like_rejection = lower.contains("invalid_argument")
        || lower.contains("not supported");
    if !mentions_non_chat
        && !(looks_like_rejection && !model.is_empty() && !is_chat_capable_model(model))
    {
        return None;
    }
    let label = if model.is_empty() {
        "the selected model".to_string()
    } else {
        format!("the selected model \"{model}\"")
    };
    Some(format!(
        "{label} cannot answer text chat because it is a TTS, embedding, image or live-audio model. Open Engine Settings → Link and choose a chat model in Model ID override, then reconnect."
    ))
}

// ---------------------------------------------------------------------------
// Client building and auth
// ---------------------------------------------------------------------------

fn runtime_headers(runtime: &RemoteRuntime) -> AppResult<reqwest::header::HeaderMap> {
    let mut headers = reqwest::header::HeaderMap::new();
    for (name, value) in &runtime.headers {
        let trimmed_name = name.trim();
        if trimmed_name.is_empty() {
            continue;
        }
        let header_name =
            reqwest::header::HeaderName::from_bytes(trimmed_name.as_bytes()).map_err(|_| {
                AppError::message(format!(
                    "The custom header name \"{trimmed_name}\" is not a valid HTTP header name."
                ))
            })?;
        let header_value =
            reqwest::header::HeaderValue::from_str(value.trim()).map_err(|_| {
                AppError::message(format!(
                    "The custom header \"{trimmed_name}\" has a value that is not valid for an HTTP header."
                ))
            })?;
        headers.insert(header_name, header_value);
    }
    Ok(headers)
}

/// Build a reqwest client for a remote runtime with an explicit connect
/// timeout, optional TLS verification bypass, and custom default headers.
pub fn build_client_with_connect_timeout(
    runtime: &RemoteRuntime,
    connect_timeout: Duration,
) -> AppResult<reqwest::Client> {
    let headers = runtime_headers(runtime)?;
    let mut builder = reqwest::Client::builder()
        .connect_timeout(connect_timeout)
        .default_headers(headers);
    if runtime.tls_insecure_skip_verify {
        builder = builder.danger_accept_invalid_certs(true);
    }
    builder.build().map_err(|err| {
        AppError::message(format!(
            "Could not prepare the remote HTTP client: {err}"
        ))
    })
}

/// Client used for chat, agent, gateway and benchmark traffic. It has no total
/// request timeout because a streaming reply may be long; the SSE proxy and the
/// runner enforce the 120 second idle timeout.
pub fn build_chat_client(runtime: &RemoteRuntime) -> AppResult<reqwest::Client> {
    build_client_with_connect_timeout(
        runtime,
        Duration::from_secs(REMOTE_CONNECT_TIMEOUT_SECS),
    )
}

fn has_custom_authorization(runtime: &RemoteRuntime) -> bool {
    runtime
        .headers
        .iter()
        .any(|(name, _)| name.trim().eq_ignore_ascii_case("authorization"))
}

/// Add bearer authentication unless a custom `Authorization` header overrides
/// it. Custom headers are already part of the client's default headers.
pub fn authorize(mut builder: reqwest::RequestBuilder, runtime: &RemoteRuntime) -> reqwest::RequestBuilder {
    if !runtime.api_key.trim().is_empty() && !has_custom_authorization(runtime) {
        builder = builder.bearer_auth(runtime.api_key.trim());
    }
    builder
}

/// Snapshot the saved profile into a runtime value used by requests.
pub fn runtime_from_profile(profile: &RemoteProfile) -> AppResult<RemoteRuntime> {
    let base_url = normalize_base_url(&profile.base_url)?;
    let mut headers = Vec::new();
    if let Some(map) = profile.custom_headers.as_ref() {
        let mut names: Vec<&String> = map.keys().collect();
        names.sort();
        for name in names {
            if let Some(value) = map.get(name) {
                headers.push((name.trim().to_string(), value.trim().to_string()));
            }
        }
    }
    Ok(RemoteRuntime {
        profile_id: profile.id.trim().to_string(),
        profile_name: profile.name.trim().to_string(),
        base_url,
        api_key: profile
            .api_key
            .as_deref()
            .map(str::trim)
            .unwrap_or_default()
            .to_string(),
        headers,
        tls_insecure_skip_verify: profile.tls_insecure_skip_verify,
    })
}

// ---------------------------------------------------------------------------
// Handshake and model discovery
// ---------------------------------------------------------------------------

struct Handshake {
    base_url: String,
    models: Vec<RemoteModelInfo>,
    selected_model: Option<String>,
    context_window: u32,
    health_status: Option<u16>,
    props_status: Option<u16>,
    message: String,
    /// Visible warning when the selected model cannot answer text chat or the
    /// saved model was replaced by a chat-capable fallback.
    model_warning: Option<String>,
}

fn parse_context_from_object(value: &Value) -> Option<u32> {
    for key in [
        "n_ctx",
        "context_window",
        "max_context_length",
        "n_ctx_train",
        "context_length",
        "max_model_len",
    ] {
        if let Some(number) = value.get(key).and_then(Value::as_u64) {
            if number >= u64::from(MIN_CONTEXT_WINDOW) {
                return Some(number.min(u64::from(MAX_CONTEXT_WINDOW)) as u32);
            }
        }
    }
    None
}

fn parse_props_context(value: &Value) -> Option<u32> {
    parse_context_from_object(value)
        .or_else(|| {
            value
                .get("default_generation_settings")
                .and_then(parse_context_from_object)
        })
        .or_else(|| value.get("meta").and_then(parse_context_from_object))
        .or_else(|| value.get("model_info").and_then(parse_context_from_object))
}

fn parse_models_payload(value: &Value) -> Vec<RemoteModelInfo> {
    let entries: Vec<&Value> = if let Some(data) = value.get("data").and_then(Value::as_array) {
        data.iter().collect()
    } else if let Some(models) = value.get("models").and_then(Value::as_array) {
        models.iter().collect()
    } else if let Some(array) = value.as_array() {
        array.iter().collect()
    } else {
        Vec::new()
    };

    let mut models: Vec<RemoteModelInfo> = Vec::new();
    for entry in entries {
        let (id, context_length) = match entry {
            Value::String(id) => (id.trim().to_string(), None),
            Value::Object(map) => {
                let id = map
                    .get("id")
                    .or_else(|| map.get("model"))
                    .or_else(|| map.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .trim()
                    .to_string();
                let mut context = parse_context_from_object(entry);
                if context.is_none() {
                    if let Some(meta) = map.get("meta") {
                        context = parse_context_from_object(meta);
                    }
                }
                (id, context)
            }
            _ => continue,
        };
        if id.is_empty() || models.iter().any(|existing| existing.id == id) {
            continue;
        }
        models.push(RemoteModelInfo {
            id,
            context_length,
        });
    }
    models
}

async fn probe_optional_json(
    client: &reqwest::Client,
    url: &str,
    runtime: &RemoteRuntime,
) -> Option<(u16, Option<Value>)> {
    let request = authorize(
        client
            .get(url)
            .timeout(Duration::from_secs(PROBE_TIMEOUT_SECS)),
        runtime,
    );
    match request.send().await {
        Ok(response) => {
            let status = response.status().as_u16();
            let value = if response.status().is_success() {
                response.json::<Value>().await.ok()
            } else {
                None
            };
            Some((status, value))
        }
        Err(_) => None,
    }
}

async fn fetch_models_with(
    client: &reqwest::Client,
    runtime: &RemoteRuntime,
) -> AppResult<Vec<RemoteModelInfo>> {
    let url = api_url(&runtime.base_url, "models");
    let request = authorize(
        client
            .get(&url)
            .timeout(Duration::from_secs(PROBE_TIMEOUT_SECS)),
        runtime,
    );
    let response = request.send().await.map_err(|err| {
        AppError::message(format!(
            "Could not reach the remote endpoint at {}: {err}",
            runtime.base_url
        ))
    })?;
    let status = response.status();
    let body = response.text().await.unwrap_or_default();
    if !status.is_success() {
        if status == reqwest::StatusCode::UNAUTHORIZED
            || status == reqwest::StatusCode::FORBIDDEN
        {
            return Err(AppError::message(format!(
                "The remote endpoint at {} rejected the credentials (HTTP {}). Check the API key for \"{}\".",
                runtime.base_url,
                status.as_u16(),
                runtime.profile_name
            )));
        }
        return Err(AppError::message(format!(
            "The remote endpoint returned HTTP {} for GET {url}. Check that it is an OpenAI-compatible server with a models route.",
            status.as_u16()
        )));
    }
    let value: Value = serde_json::from_str(&body).map_err(|err| {
        AppError::message(format!(
            "The remote endpoint's models reply is not valid JSON: {err}"
        ))
    })?;
    Ok(filter_chat_models(parse_models_payload(&value)))
}

async fn handshake(runtime: &RemoteRuntime, profile: &RemoteProfile) -> AppResult<Handshake> {
    let client = build_client_with_connect_timeout(
        runtime,
        Duration::from_secs(REMOTE_CONNECT_TIMEOUT_SECS),
    )?;

    // `/health` and `/props` are server-specific: llama.cpp and janas-server
    // expose them, while strict cloud providers answer 404 or 405. They are
    // best-effort probes only; `/v1/models` decides connectivity.
    let health = probe_optional_json(&client, &root_url(&runtime.base_url, "health"), runtime).await;
    let props = probe_optional_json(&client, &root_url(&runtime.base_url, "props"), runtime).await;
    let health_status = health.as_ref().map(|(status, _)| *status);
    let props_status = props.as_ref().map(|(status, _)| *status);
    let health_value = health.and_then(|(_, value)| value);
    let props_value = props.and_then(|(_, value)| value);

    // A `401` on `/health` when a key was supplied usually means the key is
    // wrong, but some servers put `/health` behind a different guard. Let the
    // mandatory `/v1/models` call make the final authentication decision.
    let models = fetch_models_with(&client, runtime).await?;

    let preferred = profile
        .default_model
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string);
    let mut replaced_model: Option<String> = None;
    let selected_model = match preferred {
        Some(model) if is_chat_capable_model(&model) => Some(model),
        Some(model) => {
            // A saved TTS, embedding or image model cannot answer chat. Fall
            // back to the first chat model the endpoint advertises and report
            // the replacement in the connection note.
            let fallback = models
                .iter()
                .find(|candidate| is_chat_capable_model(&candidate.id))
                .map(|candidate| candidate.id.clone());
            match fallback {
                Some(chat_model) if chat_model != model => {
                    replaced_model = Some(model);
                    Some(chat_model)
                }
                Some(chat_model) => Some(chat_model),
                None => Some(model),
            }
        }
        None => models.first().map(|model| model.id.clone()),
    };
    let Some(selected_model) = selected_model else {
        return Err(AppError::message(format!(
            "The remote endpoint at {} did not advertise any models. Set a default model in the Remote Link profile or load a model on the remote server.",
            runtime.base_url
        )));
    };
    let model_warning = if let Some(replaced) = replaced_model.as_deref() {
        Some(format!(
            "The saved model \"{replaced}\" cannot answer text chat, so the Remote Link uses \"{selected_model}\" instead. Open Engine Settings → Link and update Model ID override to keep this model."
        ))
    } else if !is_chat_capable_model(&selected_model) {
        Some(format!(
            "The selected model \"{selected_model}\" cannot answer text chat. Open Engine Settings → Link and choose a chat model in Model ID override."
        ))
    } else {
        None
    };

    let model_context = models
        .iter()
        .find(|model| model.id == selected_model)
        .and_then(|model| model.context_length);
    let props_context = props_value.as_ref().and_then(parse_props_context);
    let override_context = profile
        .context_window_override
        .filter(|value| *value >= MIN_CONTEXT_WINDOW)
        .map(|value| value.clamp(MIN_CONTEXT_WINDOW, MAX_CONTEXT_WINDOW));
    let context_window = override_context
        .or(props_context)
        .or(model_context)
        .unwrap_or(DEFAULT_CONTEXT_WINDOW)
        .clamp(MIN_CONTEXT_WINDOW, MAX_CONTEXT_WINDOW);

    let mut notes = Vec::new();
    if let Some(replaced) = replaced_model.as_deref() {
        notes.push(format!(
            "the saved model \"{replaced}\" cannot run text chat, so \"{selected_model}\" was selected instead"
        ));
    } else if !is_chat_capable_model(&selected_model) {
        notes.push(format!(
            "\"{selected_model}\" cannot run text chat; choose a chat model in Model ID override"
        ));
    }
    if health_value.is_none()
        && matches!(
            health_status,
            Some(404) | Some(405) | Some(501) | None
        )
    {
        notes.push(format!(
            "/health is not available; connectivity was checked with {}",
            api_url(&runtime.base_url, "models")
        ));
    }
    if override_context.is_some() {
        notes.push("the profile's context window override was used".to_string());
    } else if props_context.is_none() && model_context.is_none() {
        notes.push(format!(
            "no context metadata was advertised, so {DEFAULT_CONTEXT_WINDOW} tokens were assumed"
        ));
    }

    let label = if runtime.profile_name.is_empty() {
        runtime.base_url.clone()
    } else {
        runtime.profile_name.clone()
    };
    let message = if notes.is_empty() {
        format!(
            "Connected to {label} at {}. Selected model \"{selected_model}\" with a {context_window}-token context window.",
            runtime.base_url
        )
    } else {
        format!(
            "Connected to {label} at {}. Selected model \"{selected_model}\" with a {context_window}-token context window ({}).",
            runtime.base_url,
            notes.join("; ")
        )
    };

    Ok(Handshake {
        base_url: runtime.base_url.clone(),
        models,
        selected_model: Some(selected_model),
        context_window,
        health_status,
        props_status,
        message,
        model_warning,
    })
}

/// Test a Remote Link profile without saving it. Used by
/// `remote_test_connection`.
pub async fn test_profile(profile: &RemoteProfile) -> AppResult<RemoteTestResult> {
    let runtime = runtime_from_profile(profile)?;
    let result = handshake(&runtime, profile).await?;
    Ok(RemoteTestResult {
        base_url: result.base_url,
        models: result.models,
        selected_model: result.selected_model,
        context_window: Some(result.context_window),
        health_status: result.health_status,
        props_status: result.props_status,
        message: result.message,
    })
}

/// List the models advertised by a saved profile. Used by
/// `remote_list_models`.
pub async fn list_profile_models(profile: &RemoteProfile) -> AppResult<Vec<RemoteModelInfo>> {
    let runtime = runtime_from_profile(profile)?;
    let client = build_client_with_connect_timeout(
        &runtime,
        Duration::from_secs(REMOTE_CONNECT_TIMEOUT_SECS),
    )?;
    fetch_models_with(&client, &runtime).await
}

// ---------------------------------------------------------------------------
// Runner
// ---------------------------------------------------------------------------

/// The Remote Link `EngineRunner`. It never owns an OS child process.
pub struct RemoteRunner {
    state: Mutex<Option<RemoteRuntime>>,
}

impl Default for RemoteRunner {
    fn default() -> Self {
        Self::new()
    }
}

impl RemoteRunner {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(None),
        }
    }

    pub fn runtime(&self) -> Option<RemoteRuntime> {
        self.state
            .lock()
            .ok()
            .and_then(|guard| guard.clone())
    }

    pub fn is_connected(&self) -> bool {
        self.state
            .lock()
            .map(|guard| guard.is_some())
            .unwrap_or(false)
    }

    pub fn clear(&self) {
        if let Ok(mut guard) = self.state.lock() {
            *guard = None;
        }
    }

    fn clear_if_matches(&self, expected: &RemoteRuntime) {
        if let Ok(mut guard) = self.state.lock() {
            let same = guard
                .as_ref()
                .map(|current| {
                    current.base_url == expected.base_url
                        && current.profile_id == expected.profile_id
                })
                .unwrap_or(false);
            if same {
                *guard = None;
            }
        }
    }
}

#[async_trait]
impl<R: Runtime> EngineRunner<R> for RemoteRunner {
    async fn spawn_process(
        &self,
        _app: &AppHandle<R>,
        settings: &AppSettings,
    ) -> AppResult<EngineLaunch> {
        let profile = settings.active_remote_profile().cloned().ok_or_else(|| {
            AppError::message(
                "No remote endpoint is selected. Add a Remote Link profile in Settings and choose it first.",
            )
        })?;
        let runtime = runtime_from_profile(&profile)?;
        let result = handshake(&runtime, &profile).await?;
        let selected_model = result
            .selected_model
            .clone()
            .ok_or_else(|| AppError::message("The remote endpoint did not resolve a model."))?;
        let parsed = reqwest::Url::parse(&result.base_url).map_err(|err| {
            AppError::message(format!("The remote endpoint URL is not valid: {err}"))
        })?;
        let host = parsed.host_str().unwrap_or("remote").to_string();
        let port = parsed.port_or_known_default().unwrap_or_else(|| {
            if parsed.scheme() == "https" {
                443
            } else {
                80
            }
        });
        let launch = EngineLaunch {
            kind: EngineKind::Remote,
            // Remote links have no OS process. PID 0 is the sentinel; snapshots
            // publish `pid: None`.
            pid: 0,
            host,
            port,
            model: selected_model,
            context_window: result.context_window,
            mmproj_path: None,
            started_at_ms: now_ms(),
            probe: EngineProbe {
                version: None,
                build: None,
                adapter: "remote".into(),
                warning: result.model_warning.clone(),
            },
            metrics_enabled: false,
            calibration_supported: false,
            api_key: runtime.api_key.clone(),
            fallbacks: Vec::new(),
            exit_rx: None,
            base_url: Some(result.base_url.clone()),
        };
        if let Ok(mut guard) = self.state.lock() {
            *guard = Some(runtime);
        }
        Ok(launch)
    }

    async fn kill_process(&self, app: &AppHandle<R>, launch: &EngineLaunch) -> AppResult<()> {
        self.clear();
        let _ = app.emit(
            "engine://status",
            EngineSnapshot {
                status: EngineStatus::Disconnected,
                detail: format!("Remote link to {} stopped", launch.model),
                pid: None,
                model: Some(launch.model.clone()),
                port: launch.port,
                started_at_ms: None,
            },
        );
        Ok(())
    }

    async fn monitor_telemetry(
        &self,
        app: &AppHandle<R>,
        launch: EngineLaunch,
    ) -> AppResult<()> {
        let Some(runtime) = self.runtime() else {
            return Ok(());
        };
        let client = build_chat_client(&runtime)?;
        let base = runtime.base_url.clone();
        let health_url = root_url(&base, "health");
        let models_url = api_url(&base, "models");
        let metrics_url = root_url(&base, "metrics");
        let mut failures: u32 = 0;

        loop {
            tokio::time::sleep(Duration::from_secs(HEALTH_POLL_INTERVAL_SECS)).await;
            // A kill, switch or replacement launch ends this monitor quietly.
            let still_active = self
                .runtime()
                .map(|current| {
                    current.base_url == runtime.base_url
                        && current.profile_id == runtime.profile_id
                })
                .unwrap_or(false);
            if !still_active {
                return Ok(());
            }

            let health = authorize(
                client
                    .get(&health_url)
                    .timeout(Duration::from_secs(REMOTE_CONNECT_TIMEOUT_SECS)),
                &runtime,
            )
            .send()
            .await;
            let mut healthy = false;
            match health {
                Ok(response) => {
                    let status = response.status();
                    if status.is_success() {
                        healthy = true;
                        // `/metrics` is optional. Probe it gently; a missing or
                        // unreadable metrics route is not a disconnect.
                        let metrics = authorize(
                            client
                                .get(&metrics_url)
                                .timeout(Duration::from_secs(REMOTE_CONNECT_TIMEOUT_SECS)),
                            &runtime,
                        )
                        .send()
                        .await;
                        if let Ok(metrics) = metrics {
                            let _ = metrics.status();
                        }
                    } else if matches!(status.as_u16(), 404 | 405 | 501) {
                        // Cloud providers do not expose `/health`. Confirm the
                        // link through `/v1/models` instead.
                        let models = authorize(
                            client
                                .get(&models_url)
                                .timeout(Duration::from_secs(REMOTE_CONNECT_TIMEOUT_SECS)),
                            &runtime,
                        )
                        .send()
                        .await;
                        match models {
                            Ok(models) if models.status().is_success() => healthy = true,
                            Ok(_) | Err(_) => healthy = false,
                        }
                    } else if status.as_u16() == 401 || status.as_u16() == 403 {
                        // Auth is handled by /v1/models as well; a health route
                        // that rejects the key must not flap a working link.
                        let models = authorize(
                            client
                                .get(&models_url)
                                .timeout(Duration::from_secs(REMOTE_CONNECT_TIMEOUT_SECS)),
                            &runtime,
                        )
                        .send()
                        .await;
                        match models {
                            Ok(models) if models.status().is_success() => healthy = true,
                            Ok(models)
                                if models.status().as_u16() == 401
                                    || models.status().as_u16() == 403 =>
                            {
                                healthy = false
                            }
                            _ => healthy = false,
                        }
                    }
                }
                Err(_) => healthy = false,
            }

            if healthy {
                failures = 0;
                continue;
            }
            failures += 1;
            if failures >= HEALTH_FAILURE_LIMIT {
                let detail = format!(
                    "The remote link to {} at {} stopped answering. Start the remote server or reconnect the Remote Link profile.",
                    if runtime.profile_name.is_empty() {
                        "the remote endpoint"
                    } else {
                        runtime.profile_name.as_str()
                    },
                    runtime.base_url
                );
                self.clear_if_matches(&runtime);
                let _ = app.emit(
                    "engine://log",
                    EngineLog {
                        stream: "system".into(),
                        line: detail.clone(),
                        timestamp_ms: now_ms(),
                    },
                );
                let snapshot = EngineSnapshot {
                    status: EngineStatus::Disconnected,
                    detail: detail.clone(),
                    pid: None,
                    model: Some(launch.model.clone()),
                    port: launch.port,
                    started_at_ms: None,
                };
                let _ = app.emit("engine://status", snapshot);
                if let Some(supervisor) = supervisor_handle(app) {
                    supervisor.notify_remote_disconnect(app, detail).await;
                }
                return Ok(());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::{Read, Write},
        net::{SocketAddr, TcpListener, TcpStream},
        sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        },
        thread::{self, JoinHandle},
    };

    use serde_json::json;
    use tauri::{Listener, Manager};

    use crate::{
        engine::{ChatRequest, EngineManager, WireMessage},
        engines::EngineSupervisor,
        memory::MemoryStore,
        rag::KnowledgeStore,
    };

    #[derive(Clone)]
    struct MockRequest {
        method: String,
        path: String,
        header_list: Vec<(String, String)>,
        body: String,
    }

    impl MockRequest {
        fn header(&self, name: &str) -> Option<&str> {
            self.header_list
                .iter()
                .find(|(key, _)| key.eq_ignore_ascii_case(name))
                .map(|(_, value)| value.as_str())
        }
    }

    struct MockResponse {
        status: u16,
        content_type: &'static str,
        body: String,
    }

    impl MockResponse {
        fn json(status: u16, body: impl Into<String>) -> Self {
            Self {
                status,
                content_type: "application/json",
                body: body.into(),
            }
        }

        fn sse(body: impl Into<String>) -> Self {
            Self {
                status: 200,
                content_type: "text/event-stream",
                body: body.into(),
            }
        }
    }

    struct MockServer {
        address: SocketAddr,
        requests: Arc<Mutex<Vec<MockRequest>>>,
        stop: Arc<AtomicBool>,
        handle: Option<JoinHandle<()>>,
    }

    impl MockServer {
        fn start(
            handler: impl Fn(&MockRequest) -> MockResponse + Send + Sync + 'static,
        ) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock remote server");
            let address = listener.local_addr().expect("mock server address");
            listener
                .set_nonblocking(true)
                .expect("nonblocking mock server");
            let requests = Arc::new(Mutex::new(Vec::new()));
            let stop = Arc::new(AtomicBool::new(false));
            let handler = Arc::new(handler);
            let captured = requests.clone();
            let flag = stop.clone();
            let handle = thread::spawn(move || {
                while !flag.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let Some(request) = read_mock_request(&mut stream) else {
                                continue;
                            };
                            let response = handler(&request);
                            captured
                                .lock()
                                .expect("mock request lock")
                                .push(request);
                            write_mock_response(&mut stream, &response);
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => break,
                    }
                }
            });
            Self {
                address,
                requests,
                stop,
                handle: Some(handle),
            }
        }

        fn url(&self) -> String {
            format!("http://{}", self.address)
        }

        fn requests(&self) -> Vec<MockRequest> {
            self.requests
                .lock()
                .map(|guard| guard.clone())
                .unwrap_or_default()
        }
    }

    impl Drop for MockServer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    fn read_mock_request(stream: &mut TcpStream) -> Option<MockRequest> {
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .ok()?;
        let mut buffer = Vec::new();
        let mut chunk = [0u8; 4096];
        let header_end = loop {
            let read = stream.read(&mut chunk).ok()?;
            if read == 0 {
                return None;
            }
            buffer.extend_from_slice(&chunk[..read]);
            if let Some(position) = buffer
                .windows(4)
                .position(|window| window == b"\r\n\r\n")
            {
                break position;
            }
        };
        let head = String::from_utf8_lossy(&buffer[..header_end]).to_string();
        let mut lines = head.lines();
        let request_line = lines.next()?;
        let mut parts = request_line.split_whitespace();
        let method = parts.next()?.to_string();
        let path = parts.next()?.to_string();
        let mut header_list = Vec::new();
        for line in lines {
            if let Some((name, value)) = line.split_once(':') {
                header_list.push((name.trim().to_string(), value.trim().to_string()));
            }
        }
        let content_length = header_list
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
            .and_then(|(_, value)| value.parse::<usize>().ok())
            .unwrap_or(0);
        let body_start = header_end + 4;
        while buffer.len() < body_start + content_length {
            let read = stream.read(&mut chunk).ok()?;
            if read == 0 {
                break;
            }
            buffer.extend_from_slice(&chunk[..read]);
        }
        let body_end = (body_start + content_length).min(buffer.len());
        let body = String::from_utf8_lossy(&buffer[body_start..body_end]).to_string();
        let _ = head;
        Some(MockRequest {
            method,
            path,
            header_list,
            body,
        })
    }

    fn write_mock_response(stream: &mut TcpStream, response: &MockResponse) {
        let reason = if response.status < 400 { "OK" } else { "Error" };
        let head = format!(
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            response.status,
            reason,
            response.content_type,
            response.body.len()
        );
        let _ = stream.write_all(head.as_bytes());
        let _ = stream.write_all(response.body.as_bytes());
        let _ = stream.flush();
    }

    fn profile_for(base_url: &str) -> RemoteProfile {
        RemoteProfile {
            id: "profile-1".into(),
            name: "Mock Remote".into(),
            base_url: base_url.into(),
            api_key: Some("sk-remote-secret".into()),
            default_model: None,
            context_window_override: None,
            tls_insecure_skip_verify: false,
            custom_headers: None,
        }
    }

    #[test]
    fn url_normalization_avoids_duplicate_v1_segments() {
        assert_eq!(
            normalize_base_url("http://192.168.1.50:8080/").expect("normalize"),
            "http://192.168.1.50:8080"
        );
        assert_eq!(
            normalize_base_url("http://192.168.1.50:8080/v1/").expect("normalize"),
            "http://192.168.1.50:8080"
        );
        assert_eq!(
            normalize_base_url("https://openai.com/v1").expect("normalize"),
            "https://openai.com"
        );
        assert_eq!(
            normalize_base_url("  https://api.example.com/proxy/v1//?x=1#frag ").expect("normalize"),
            "https://api.example.com/proxy"
        );

        let base = "https://openai.com";
        assert_eq!(api_url(base, "models"), "https://openai.com/v1/models");
        assert_eq!(
            api_url("https://openai.com/v1/", "/v1/models"),
            "https://openai.com/v1/models"
        );
        assert_eq!(
            chat_completions_url("http://192.168.1.50:8080/v1"),
            "http://192.168.1.50:8080/v1/chat/completions"
        );
        assert_eq!(
            root_url("http://192.168.1.50:8080/v1/", "/health"),
            "http://192.168.1.50:8080/health"
        );

        // Gemini's OpenAI-compatible root keeps its own path and gets no /v1.
        let gemini = "https://generativelanguage.googleapis.com/v1beta/openai";
        assert_eq!(
            normalize_base_url("https://generativelanguage.googleapis.com/v1beta/openai/")
                .expect("normalize"),
            gemini
        );
        assert_eq!(api_url(gemini, "models"), format!("{gemini}/models"));
        assert_eq!(
            api_url(gemini, "/v1/models"),
            format!("{gemini}/models")
        );
        assert_eq!(
            api_url(&format!("{gemini}/v1/"), "/v1/models"),
            format!("{gemini}/models")
        );
        assert_eq!(
            chat_completions_url(&format!("{gemini}/")),
            format!("{gemini}/chat/completions")
        );
        // A host or path ending in "openai" without a version still gets /v1.
        assert_eq!(
            api_url("https://api.groq.com/openai", "models"),
            "https://api.groq.com/openai/v1/models"
        );
        assert_eq!(
            api_url("https://api.groq.com/openai/v1", "models"),
            "https://api.groq.com/openai/v1/models"
        );
        assert_eq!(
            api_url("https://openai.com", "models"),
            "https://openai.com/v1/models"
        );

        assert!(normalize_base_url("   ").is_err());
        assert!(normalize_base_url("ftp://example.com").is_err());
    }

    #[test]
    fn parse_models_payload_accepts_provider_shapes_and_context_keys() {
        let models = parse_models_payload(&json!({
            "data": [
                { "id": "qwen-remote", "context_length": 32768 },
                { "id": "qwen-remote", "context_length": 1024 },
                { "id": "llama-meta", "meta": { "n_ctx_train": 65536 } }
            ]
        }));
        assert_eq!(
            models,
            vec![
                RemoteModelInfo {
                    id: "qwen-remote".into(),
                    context_length: Some(32768),
                },
                RemoteModelInfo {
                    id: "llama-meta".into(),
                    context_length: Some(65536),
                },
            ]
        );

        let plain = parse_models_payload(&json!({ "models": [{ "name": "ollama-model" }] }));
        assert_eq!(plain[0].id, "ollama-model");
        let array = parse_models_payload(&json!(["bare-model"]));
        assert_eq!(array[0].id, "bare-model");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn remote_runner_lifecycle_bearer_auth_and_health_404_fallback() {
        let server = MockServer::start(|request| match request.path.as_str() {
            "/health" | "/props" => MockResponse::json(404, r#"{"error":"not found"}"#),
            "/v1/models" => {
                if request.header("authorization") != Some("Bearer sk-remote-secret") {
                    MockResponse::json(401, r#"{"error":"bad key"}"#)
                } else {
                    MockResponse::json(
                        200,
                        r#"{"data":[{"id":"remote-qwen","context_length":32768},{"id":"second","context_length":4096}]}"#,
                    )
                }
            }
            _ => MockResponse::json(404, r#"{"error":"not found"}"#),
        });
        let base = server.url();
        let app = tauri::test::mock_app();
        let handle = app.handle().clone();
        let manager = Arc::new(EngineManager::new(8080));
        app.manage(manager.clone());
        let supervisor = Arc::new(EngineSupervisor::<tauri::test::MockRuntime>::new_mock(manager));
        app.manage(supervisor.clone());

        let mut settings = AppSettings::default();
        let mut profile = profile_for(&format!("{base}/v1/"));
        profile.custom_headers = Some(
            [("X-MikroTitan-Test".to_string(), "1".to_string())]
                .into_iter()
                .collect(),
        );
        settings.remote_profiles = vec![profile];
        settings.active_remote_profile_id = Some("profile-1".into());

        assert_eq!(
            supervisor.snapshot().await.status,
            EngineStatus::Disconnected
        );

        let ready = supervisor
            .switch(&handle, &settings, Some(EngineKind::Remote))
            .await
            .expect("connect mock remote");
        assert_eq!(ready.status, EngineStatus::Ready);
        assert_eq!(ready.pid, None, "remote links must not publish an OS pid");
        assert!(!ready.detail.contains("sk-remote-secret"));

        let info = supervisor.active_info().await.expect("active remote info");
        assert_eq!(info.kind, EngineKind::Remote);
        assert_eq!(info.pid, 0);
        assert_eq!(info.host, server.address.ip().to_string());
        assert_eq!(info.port, server.address.port());
        assert_eq!(info.model, "remote-qwen");
        assert_eq!(info.context_window, 32_768);
        assert_eq!(info.base_url.as_deref(), Some(base.as_str()));
        assert_eq!(info.adapter, "remote");
        assert_eq!(
            supervisor
                .active_remote()
                .expect("active remote runtime")
                .api_key,
            "sk-remote-secret"
        );

        let requests = server.requests();
        assert!(requests.iter().any(|request| request.path == "/health"));
        assert!(requests.iter().any(|request| request.path == "/props"));
        let models_request = requests
            .iter()
            .find(|request| request.path == "/v1/models")
            .expect("GET /v1/models");
        assert_eq!(models_request.method, "GET");
        assert_eq!(
            models_request.header("authorization"),
            Some("Bearer sk-remote-secret")
        );
        assert_eq!(models_request.header("x-mikrotitan-test"), Some("1"));

        let stopped = supervisor
            .switch(&handle, &settings, None)
            .await
            .expect("stop remote");
        assert_eq!(stopped.status, EngineStatus::Disconnected);
        assert_eq!(stopped.pid, None);
        assert!(supervisor.active_info().await.is_none());
        assert!(supervisor.active_remote().is_none());
        assert!(!stopped.detail.contains("sk-remote-secret"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn connect_surfaces_a_repaired_non_chat_model_as_a_warning() {
        let server = MockServer::start(|request| match request.path.as_str() {
            "/health" | "/props" => MockResponse::json(404, r#"{"error":"not found"}"#),
            "/v1/models" => MockResponse::json(
                200,
                r#"{"data":[{"id":"models/gemini-2.5-flash-preview-tts"},{"id":"models/gemini-3.8-flash"}]}"#,
            ),
            _ => MockResponse::json(404, r#"{"error":"not found"}"#),
        });
        let app = tauri::test::mock_app();
        let handle = app.handle().clone();
        let manager = Arc::new(EngineManager::new(8080));
        app.manage(manager.clone());
        let supervisor = Arc::new(EngineSupervisor::<tauri::test::MockRuntime>::new_mock(manager));
        app.manage(supervisor.clone());

        let mut settings = AppSettings::default();
        let mut profile = profile_for(&server.url());
        profile.default_model = Some("models/gemini-2.5-flash-preview-tts".into());
        settings.remote_profiles = vec![profile];
        settings.active_remote_profile_id = Some("profile-1".into());

        let ready = supervisor
            .switch(&handle, &settings, Some(EngineKind::Remote))
            .await
            .expect("connect mock remote");
        assert_eq!(ready.status, EngineStatus::Ready);
        let info = supervisor.active_info().await.expect("active remote info");
        assert_eq!(info.model, "models/gemini-3.8-flash");
        let warning = info.warning.unwrap_or_default();
        assert!(
            warning.contains("cannot answer text chat"),
            "warning was: {warning}"
        );
        assert!(
            warning.contains("models/gemini-2.5-flash-preview-tts"),
            "warning was: {warning}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_profile_uses_override_and_never_leaks_the_api_key() {
        let server = MockServer::start(|request| match request.path.as_str() {
            "/health" => MockResponse::json(404, r#"{"error":"not found"}"#),
            "/props" => MockResponse::json(200, r#"{"n_ctx":4096}"#),
            "/v1/models" => {
                if request.header("authorization") != Some("Bearer sk-test-key") {
                    MockResponse::json(401, r#"{"error":"bad key"}"#)
                } else {
                    MockResponse::json(
                        200,
                        r#"{"models":[{"id":"first","context_length":2048},{"id":"chosen","context_length":8192}]}"#,
                    )
                }
            }
            _ => MockResponse::json(404, r#"{"error":"not found"}"#),
        });

        let mut profile = profile_for(&server.url());
        profile.api_key = Some("sk-test-key".into());
        profile.default_model = Some("chosen".into());
        profile.context_window_override = Some(16_384);
        let result = test_profile(&profile).await.expect("test remote profile");
        assert_eq!(result.selected_model.as_deref(), Some("chosen"));
        assert_eq!(result.context_window, Some(16_384));
        assert_eq!(result.models.len(), 2);
        assert_eq!(result.health_status, Some(404));
        assert_eq!(result.props_status, Some(200));
        assert!(!result.message.contains("sk-test-key"));

        profile.api_key = Some("sk-wrong-secret".into());
        let error = test_profile(&profile)
            .await
            .expect_err("wrong key must fail")
            .to_string();
        assert!(error.contains("401"), "error was: {error}");
        assert!(!error.contains("sk-wrong-secret"), "error leaked key: {error}");
        assert!(!format!("{profile:?}").contains("sk-wrong-secret"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn remote_stream_chat_proxies_sse_and_omits_local_sampling_fields() {
        let sse_body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2,\"total_tokens\":5}}\n\n",
            "data: [DONE]\n\n"
        );
        let server = MockServer::start(move |request| {
            if request.method == "POST" && request.path == "/v1/chat/completions" {
                MockResponse::sse(sse_body)
            } else {
                MockResponse::json(404, r#"{"error":"not found"}"#)
            }
        });

        let app = tauri::test::mock_app();
        let handle = app.handle().clone();
        let deltas = Arc::new(Mutex::new(String::new()));
        let deltas_for_listener = deltas.clone();
        let _delta_listener = app.listen("chat://delta", move |event| {
            if let Ok(value) = serde_json::from_str::<Value>(event.payload()) {
                if let Some(delta) = value.get("delta").and_then(Value::as_str) {
                    deltas_for_listener
                        .lock()
                        .expect("delta lock")
                        .push_str(delta);
                }
            }
        });
        let errors = Arc::new(Mutex::new(Vec::<String>::new()));
        let errors_for_listener = errors.clone();
        let _error_listener = app.listen("chat://error", move |event| {
            if let Ok(value) = serde_json::from_str::<Value>(event.payload()) {
                errors_for_listener.lock().expect("error lock").push(
                    value
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                );
            }
        });
        let done = Arc::new(Mutex::new(None::<Value>));
        let done_for_listener = done.clone();
        let _done_listener = app.listen("chat://done", move |event| {
            if let Ok(value) = serde_json::from_str::<Value>(event.payload()) {
                *done_for_listener.lock().expect("done lock") = Some(value);
            }
        });

        let root = std::env::temp_dir().join(format!(
            "mikrotitan-remote-stream-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&root).expect("create temp root");
        let memory = MemoryStore::load(root.join("memory.json"));
        let knowledge = Arc::new(KnowledgeStore::load(root.join("knowledge")));

        let mut settings = AppSettings::default();
        settings.model_path = "remote-model".into();
        settings.ctx_size = 8_192;
        settings.remote_endpoint = Some(RemoteRuntime {
            profile_id: "profile-1".into(),
            profile_name: "Mock Remote".into(),
            base_url: server.url(),
            api_key: "sk-stream-secret".into(),
            headers: Vec::new(),
            tls_insecure_skip_verify: false,
        });

        let manager = EngineManager::new(8080);
        let request = ChatRequest {
            request_id: "remote-sse-1".into(),
            chat_id: "chat-remote-1".into(),
            messages: vec![WireMessage {
                role: "user".into(),
                content: "Say hello".into(),
                pinned: false,
            }],
            system_prompt: None,
            temperature: 0.7,
            top_p: 0.9,
            top_k: Some(40),
            min_p: Some(0.05),
            repeat_penalty: Some(1.1),
            structured: false,
            thinking: Some(true),
            images: Vec::new(),
            max_tokens: Some(64),
            pinned_context: None,
            mcp_servers: Vec::new(),
            rag_collections: Vec::new(),
            rag_top_k: None,
            rag_max_tokens: None,
            rag_excluded_chunks: Vec::new(),
            pinned_mcp_servers: Vec::new(),
        };
        manager
            .stream_chat(&handle, &settings, &memory, knowledge, request)
            .await
            .expect("remote stream_chat");

        assert!(
            errors.lock().expect("error lock").is_empty(),
            "unexpected errors: {:?}",
            errors.lock().expect("error lock")
        );
        assert_eq!(*deltas.lock().expect("delta lock"), "Hello");
        let done = done
            .lock()
            .expect("done lock")
            .clone()
            .expect("chat://done event");
        assert_eq!(done["request_id"], "remote-sse-1");
        assert_eq!(done["finish_reason"], "stop");
        assert_eq!(done["usage"]["total_tokens"], 5);

        let requests = server.requests();
        let request = requests
            .iter()
            .find(|request| request.method == "POST")
            .expect("chat completion request");
        assert_eq!(request.path, "/v1/chat/completions");
        assert_eq!(
            request.header("authorization"),
            Some("Bearer sk-stream-secret")
        );
        let body: Value = serde_json::from_str(&request.body).expect("request JSON");
        assert_eq!(body["model"], "remote-model");
        assert_eq!(body["stream"], true);
        assert!(body.get("top_k").is_none(), "remote payload leaked top_k");
        assert!(body.get("min_p").is_none(), "remote payload leaked min_p");
        assert!(
            body.get("repeat_penalty").is_none(),
            "remote payload leaked repeat_penalty"
        );
        assert!(
            body.get("chat_template_kwargs").is_none(),
            "remote payload leaked chat_template_kwargs"
        );
        assert!(!request.body.contains("sk-stream-secret"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn chat_model_filter_skips_tts_embedding_image_and_live_models() {
        for id in [
            "models/gemini-2.5-flash-preview-tts",
            "models/gemini-2.5-pro-preview-tts",
            "gemini-3.8-flash-tts",
            "models/gemini-embedding-001",
            "text-embedding-3-small",
            "models/gemini-2.5-flash-image",
            "gemini-3-pro-image",
            "nano-banana-pro-preview",
            "veo-3.1-generate-preview",
            "models/gemini-2.5-flash-native-audio-preview-12-2025",
            "gemini-2.5-flash-live-001",
        ] {
            assert!(!is_chat_capable_model(id), "{id} must not be chat capable");
        }
        for id in [
            "models/gemini-2.5-flash",
            "models/gemini-flash-latest",
            "gemma-4-26b-a4b-it",
            "qwen3",
            "llama-3.2",
            "gpt-4o",
        ] {
            assert!(is_chat_capable_model(id), "{id} must be chat capable");
        }
        assert_eq!(
            expected_chat_model(Some("models/gemini-2.5-flash-preview-tts")),
            None
        );
        assert_eq!(expected_chat_model(Some("   ")), None);
        assert_eq!(expected_chat_model(None), None);
        assert_eq!(
            expected_chat_model(Some(" models/gemini-3.8-flash ")).as_deref(),
            Some("models/gemini-3.8-flash")
        );
    }

    #[test]
    fn non_chat_model_error_hint_explains_the_model_choice() {
        let hint = non_chat_model_error_hint(
            "models/gemini-2.5-flash-preview-tts",
            r#"[{"error":{"code":400,"message":"Multiturn chat is not enabled for models/gemini-2.5-flash-preview-tts","status":"INVALID_ARGUMENT"}}]"#,
        )
        .expect("hint for a TTS model");
        assert!(hint.contains("Engine Settings"));
        assert!(hint.contains("gemini-2.5-flash-preview-tts"));
        assert!(
            non_chat_model_error_hint(
                "models/gemini-2.5-flash",
                r#"{"error":{"message":"Invalid API key","status":"INVALID_ARGUMENT"}}"#,
            )
            .is_none()
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn gemini_openai_base_reaches_models_and_chat_completions_routes() {
        let server = MockServer::start(|request| match request.path.as_str() {
            "/v1beta/openai/models" => MockResponse::json(
                200,
                r#"{"data":[{"id":"models/gemini-3.8-flash"}]}"#,
            ),
            "/v1beta/openai/chat/completions" => {
                MockResponse::json(200, r#"{"choices":[]}"#)
            }
            _ => MockResponse::json(404, r#"{"error":"not found"}"#),
        });
        let mut profile = profile_for(&format!("{}/v1beta/openai/", server.url()));
        profile.default_model = Some("models/gemini-3.8-flash".into());
        let tested = test_profile(&profile).await.expect("Gemini test profile");
        assert_eq!(
            tested.selected_model.as_deref(),
            Some("models/gemini-3.8-flash")
        );
        assert!(
            tested.message.contains("/v1beta/openai/models"),
            "message was: {}",
            tested.message
        );
        assert!(!tested.message.contains("/openai/v1/"));

        let runtime = runtime_from_profile(&profile).expect("Gemini runtime");
        let client = build_chat_client(&runtime).expect("remote client");

        let models = fetch_models_with(&client, &runtime)
            .await
            .expect("Gemini models");
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "models/gemini-3.8-flash");

        let response = authorize(
            client.post(chat_completions_url(&runtime.base_url)).json(&json!({
                "model": "models/gemini-3.8-flash",
                "messages": [{ "role": "user", "content": "hi" }]
            })),
            &runtime,
        )
        .send()
        .await
        .expect("Gemini chat request");
        assert!(response.status().is_success());

        let paths: Vec<String> = server
            .requests()
            .into_iter()
            .map(|request| request.path)
            .collect();
        assert!(
            paths.iter().any(|path| path == "/v1beta/openai/models"),
            "paths were: {paths:?}"
        );
        assert!(
            paths
                .iter()
                .any(|path| path == "/v1beta/openai/chat/completions"),
            "paths were: {paths:?}"
        );
        assert!(
            !paths.iter().any(|path| path.contains("/openai/v1/")),
            "URL builder added an extra /v1: {paths:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_profile_filters_non_chat_models_and_repairs_a_saved_tts_default() {
        let server = MockServer::start(|request| match request.path.as_str() {
            "/health" | "/props" => MockResponse::json(404, r#"{"error":"not found"}"#),
            "/v1/models" => MockResponse::json(
                200,
                r#"{"data":[{"id":"models/gemini-2.5-flash-preview-tts"},{"id":"models/gemini-embedding-001"},{"id":"models/gemini-3.8-flash"}]}"#,
            ),
            _ => MockResponse::json(404, r#"{"error":"not found"}"#),
        });
        let mut profile = profile_for(&server.url());
        let result = test_profile(&profile).await.expect("test remote profile");
        assert_eq!(
            result.selected_model.as_deref(),
            Some("models/gemini-3.8-flash")
        );
        assert_eq!(
            result
                .models
                .iter()
                .map(|model| model.id.as_str())
                .collect::<Vec<_>>(),
            vec!["models/gemini-3.8-flash"]
        );

        profile.default_model = Some("models/gemini-2.5-flash-preview-tts".into());
        let repaired = test_profile(&profile).await.expect("test repaired profile");
        assert_eq!(
            repaired.selected_model.as_deref(),
            Some("models/gemini-3.8-flash")
        );
        assert!(
            repaired.message.contains("cannot run text chat"),
            "message was: {}",
            repaired.message
        );
    }
}
