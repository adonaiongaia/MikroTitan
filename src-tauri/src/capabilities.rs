//! Sampling capability discovery for the active engine.
//!
//! llama.cpp exposes generation defaults at `/props`. janas-server v2026.12.14
//! lists `supported_parameters` and `default_sampling` on `/v1/models`; the
//! same parser reads both, and keeps understanding any capability metadata a
//! later build may attach. When no engine advertises a parameter, the studio
//! returns a deliberately safe map: Min-P stays hidden while the established
//! sampling controls remain visible.

use std::{
    collections::BTreeMap,
    sync::Arc,
    time::{Duration, Instant},
};

use serde_json::Value;
use tauri::State;

use crate::{
    engine::EngineStatus,
    engines::{remote, EngineKind, EngineSupervisor},
    error::AppResult,
    settings::SettingsStore,
};

pub const SAMPLING_PARAMETERS: [&str; 6] = [
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repeat_penalty",
    "max_tokens",
];

/// `/props` has a complete generation-settings object, so a missing key there
/// means unsupported. `/v1/config` and `/v1/models` may expose only capability
/// overlays; those are merged onto the safe defaults.
const ENDPOINTS: [(&str, bool); 5] = [
    ("/props", false),
    ("/v1/config", true),
    ("/v1/capabilities", true),
    ("/capabilities", true),
    ("/v1/models", true),
];

/// One adapter llama-server pre-loaded from its command line. The `id` comes
/// from the server, so the studio never has to guess it from list order.
#[derive(Debug, Clone)]
pub struct LiveLoraAdapter {
    pub id: u32,
    pub path: String,
}

/// The conservative map used when the engine is stopped, unreachable, or does
/// not advertise its sampling surface yet.
pub fn fallback_capabilities() -> BTreeMap<String, bool> {
    let mut capabilities: BTreeMap<String, bool> = SAMPLING_PARAMETERS
        .iter()
        .map(|key| ((*key).to_string(), *key != "min_p"))
        .collect();
    capabilities.insert("supports_live_lora".into(), false);
    capabilities
}

/// A comparison key that survives `~`, relative segments and symlinks, so the
/// CLI path and the path the server reports always meet in the same place.
pub fn lora_path_key(path: &str) -> String {
    let expanded = crate::settings::expand_home(path.trim());
    expanded
        .canonicalize()
        .map(|value| value.to_string_lossy().to_string())
        .unwrap_or_else(|_| expanded.to_string_lossy().to_string())
}

/// A `None` probe means 404, 405, a timeout or an unparsable body. An empty
/// list means the endpoint exists but this launch passed no adapters. Neither
/// case may advertise live control.
pub fn has_live_lora_support(adapters: Option<&[LiveLoraAdapter]>) -> bool {
    adapters.map(|list| !list.is_empty()).unwrap_or(false)
}

/// The server-assigned `path -> id` map. IDs are only ever taken from here.
pub fn live_lora_id_map(adapters: &[LiveLoraAdapter]) -> BTreeMap<String, u32> {
    adapters
        .iter()
        .map(|adapter| (lora_path_key(&adapter.path), adapter.id))
        .collect()
}

/// Decode `GET /lora-adapters`. A malformed document is not usable: a wrong id
/// would change the wrong adapter, so one bad entry rejects the whole list.
pub fn parse_live_lora_adapters(value: &Value) -> Option<Vec<LiveLoraAdapter>> {
    let items = value.as_array()?;
    let mut adapters = Vec::with_capacity(items.len());
    for item in items {
        let object = item.as_object()?;
        let id = object.get("id")?.as_u64()?;
        let path = object.get("path")?.as_str()?.trim();
        if path.is_empty() {
            return None;
        }
        adapters.push(LiveLoraAdapter {
            id: u32::try_from(id).ok()?,
            path: path.to_string(),
        });
    }
    Some(adapters)
}

fn live_lora_client() -> Option<reqwest::Client> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_millis(450))
        .timeout(Duration::from_millis(900))
        .no_proxy()
        .build()
        .ok()
}

/// `GET /lora-adapters`. A 404, 405, timeout or malformed body all mean the
/// same thing: this build has no live adapter API, so the caller falls back to
/// a restart. Nothing is logged because a missing endpoint is not an error.
pub async fn fetch_live_lora_adapters(
    host: &str,
    port: u16,
    api_key: &str,
) -> Option<Vec<LiveLoraAdapter>> {
    let client = live_lora_client()?;
    let url = format!("http://{}:{}/lora-adapters", host.trim(), port);
    let mut request = client.get(url);
    if !api_key.trim().is_empty() {
        request = request.bearer_auth(api_key.trim());
    }
    let response = request.send().await.ok()?;
    if !response.status().is_success() {
        return None;
    }
    parse_live_lora_adapters(&response.json::<Value>().await.ok()?)
}

/// `POST /lora-adapters` with the full `[{id, scale}]` list.
pub async fn post_live_lora_adapters(
    host: &str,
    port: u16,
    api_key: &str,
    body: &[Value],
) -> Result<(), String> {
    let client = live_lora_client().ok_or_else(|| "Could not build the HTTP client.".to_string())?;
    let url = format!("http://{}:{}/lora-adapters", host.trim(), port);
    let mut request = client.post(url).json(body);
    if !api_key.trim().is_empty() {
        request = request.bearer_auth(api_key.trim());
    }
    let response = request
        .send()
        .await
        .map_err(|err| format!("Could not reach llama.cpp to update LoRA scales: {err}"))?;
    if !response.status().is_success() {
        return Err(format!(
            "llama.cpp refused the LoRA scale update (HTTP {}).",
            response.status().as_u16()
        ));
    }
    Ok(())
}

/// Query the active engine without blocking the UI thread. Every request has a
/// short timeout and the whole probe has a hard deadline, so a stopped or
/// black-holed engine cannot stall the panel.
#[tauri::command]
pub async fn get_backend_capabilities(
    supervisor: State<'_, Arc<EngineSupervisor>>,
    store: State<'_, Arc<SettingsStore>>,
) -> AppResult<BTreeMap<String, bool>> {
    backend_capabilities(supervisor.inner(), store.inner()).await
}

/// Shared capability probe used by the command and the live smoke harness.
pub(crate) async fn backend_capabilities<R: tauri::Runtime>(
    supervisor: &EngineSupervisor<R>,
    store: &SettingsStore,
) -> AppResult<BTreeMap<String, bool>> {
    let settings = store.get();
    let (active, launch_key) = match supervisor.active_connection().await {
        Some((active, key)) => (Some(active), key),
        None => (None, String::new()),
    };
    // A Remote Link has no local loopback endpoint. Probe the connected
    // profile's real URL with its API key, custom headers and TLS setting, or
    // return the safe defaults when its runtime is unavailable. Never fall
    // back to the saved local host and port while a Link is active.
    if let Some(info) = active.as_ref() {
        if info.kind == EngineKind::Remote {
            let runtime = supervisor.active_remote();
            return Ok(remote_capabilities(runtime.as_ref()).await);
        }
    }

    let host = active
        .as_ref()
        .map(|info| info.host.clone())
        .unwrap_or_else(|| settings.connect_host());
    let port = active.as_ref().map(|info| info.port).unwrap_or(settings.port);

    // Only llama.cpp has the endpoint, only a ready child can answer it, and
    // only a launch that passed adapters can report any. Janas is left alone.
    let llama_ready = active
        .as_ref()
        .map(|info| info.kind == EngineKind::Llama)
        .unwrap_or(false)
        && supervisor.snapshot().await.status == EngineStatus::Ready
        && (!settings.llama_loras.is_empty()
            || settings.llama_extra_args.contains("--lora"));
    let api_key = launch_key.trim();
    let mut capabilities = detect_capabilities(&host, port, api_key)
        .await
        .unwrap_or_else(fallback_capabilities);
    if llama_ready {
        let adapters = fetch_live_lora_adapters(&host, port, api_key).await;
        let supported = has_live_lora_support(adapters.as_deref());
        capabilities.insert("supports_live_lora".into(), supported);
    } else {
        capabilities.insert("supports_live_lora".into(), false);
    }

    Ok(capabilities)
}

/// Capability map for an active Remote Link. A missing runtime or an
/// unreachable endpoint returns the safe defaults; remote endpoints never
/// advertise llama.cpp's live LoRA route.
async fn remote_capabilities(
    runtime: Option<&remote::RemoteRuntime>,
) -> BTreeMap<String, bool> {
    let Some(runtime) = runtime else {
        return fallback_capabilities();
    };
    let mut capabilities = detect_remote_capabilities(runtime)
        .await
        .unwrap_or_else(fallback_capabilities);
    capabilities.insert("supports_live_lora".into(), false);
    capabilities
}

/// Probe the connected Remote Link using its canonical base URL (including any
/// path prefix, HTTPS and Skip TLS Verify), API key, custom headers and
/// optional custom Authorization override. Root routes use `root_url`, API
/// routes use `api_url`, so a base such as `https://host/api` probes
/// `/api/props` and `/api/v1/models` instead of a local `http://host:port`.
async fn detect_remote_capabilities(
    runtime: &remote::RemoteRuntime,
) -> Option<BTreeMap<String, bool>> {
    let client =
        remote::build_client_with_connect_timeout(runtime, Duration::from_millis(450)).ok()?;
    let deadline = Instant::now() + Duration::from_millis(1_800);
    for (url, overlay) in endpoint_probe_urls(&runtime.base_url) {
        if Instant::now() >= deadline {
            break;
        }
        let Some(value) = fetch_remote_json(&client, &url, runtime).await else {
            continue;
        };
        if let Some(capabilities) = parse_capabilities(&value, overlay) {
            return Some(capabilities);
        }
    }
    None
}

/// Capability probe URLs for a remote base. A direct API root such as Gemini's
/// `/v1beta/openai` resolves `/v1/capabilities` and `/capabilities` to the same
/// URL, so duplicates are probed once.
fn endpoint_probe_urls(base_url: &str) -> Vec<(String, bool)> {
    let mut urls: Vec<(String, bool)> = Vec::new();
    for (path, overlay) in ENDPOINTS {
        let url = if path.starts_with("/v1/") {
            remote::api_url(base_url, path)
        } else {
            remote::root_url(base_url, path)
        };
        if !urls.iter().any(|(existing, _)| *existing == url) {
            urls.push((url, overlay));
        }
    }
    urls
}

async fn fetch_remote_json(
    client: &reqwest::Client,
    url: &str,
    runtime: &remote::RemoteRuntime,
) -> Option<Value> {
    let request = remote::authorize(
        client.get(url).timeout(Duration::from_millis(700)),
        runtime,
    );
    let response = request.send().await.ok()?;
    if !response.status().is_success() {
        return None;
    }
    response.json::<Value>().await.ok()
}

/// The sampling map, or `None` when no endpoint answered with sampling keys.
async fn detect_capabilities(host: &str, port: u16, api_key: &str) -> Option<BTreeMap<String, bool>> {
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_millis(450))
        .timeout(Duration::from_millis(700))
        .no_proxy()
        .build()
        .ok()?;
    let base = format!("http://{}:{}", host.trim(), port);
    let deadline = Instant::now() + Duration::from_millis(1_800);

    for (path, overlay) in ENDPOINTS {
        if Instant::now() >= deadline {
            break;
        }
        let Some(value) = fetch_json(&client, &format!("{base}{path}"), api_key).await else {
            continue;
        };
        if let Some(capabilities) = parse_capabilities(&value, overlay) {
            return Some(capabilities);
        }
    }
    None
}

async fn fetch_json(client: &reqwest::Client, url: &str, api_key: &str) -> Option<Value> {
    let mut request = client.get(url);
    if !api_key.is_empty() {
        request = request.bearer_auth(api_key);
    }
    let response = request.send().await.ok()?;
    if !response.status().is_success() {
        return None;
    }
    response.json::<Value>().await.ok()
}

/// Parse a JSON document into the six parameter flags. `overlay` preserves the
/// safe defaults for keys the engine does not mention; strict mode maps every
/// missing key to false, which is what a full generation-settings object means.
fn parse_capabilities(value: &Value, overlay: bool) -> Option<BTreeMap<String, bool>> {
    let mut capabilities: BTreeMap<String, bool> = if overlay {
        fallback_capabilities()
    } else {
        SAMPLING_PARAMETERS
            .iter()
            .map(|key| ((*key).to_string(), false))
            .collect()
    };
    let mut found = false;
    scan(value, &mut capabilities, &mut found, 0);
    found.then_some(capabilities)
}

fn scan(
    value: &Value,
    capabilities: &mut BTreeMap<String, bool>,
    found: &mut bool,
    depth: u8,
) {
    if depth > 8 {
        return;
    }
    match value {
        Value::Object(object) => {
            for (key, value) in object {
                if let Some(parameter) = parameter_for_key(key) {
                    *found = true;
                    capabilities.insert(parameter.to_string(), enabled(value));
                }
                if is_capability_collection(key) {
                    mark_collection(value, capabilities, found);
                }
                scan(value, capabilities, found, depth + 1);
            }
        }
        Value::Array(items) => {
            for item in items {
                scan(item, capabilities, found, depth + 1);
            }
        }
        _ => {}
    }
}

fn mark_collection(
    value: &Value,
    capabilities: &mut BTreeMap<String, bool>,
    found: &mut bool,
) {
    match value {
        Value::Array(items) => {
            for item in items {
                if let Some(name) = item.as_str() {
                    mark_name(name, capabilities, found);
                } else if let Some(object) = item.as_object() {
                    for key in ["name", "id", "parameter"] {
                        if let Some(name) = object.get(key).and_then(Value::as_str) {
                            mark_name(name, capabilities, found);
                            break;
                        }
                    }
                }
            }
        }
        Value::String(text) => {
            for name in text.split([',', ';', ' ', '\n']) {
                mark_name(name, capabilities, found);
            }
        }
        _ => {}
    }
}

fn mark_name(name: &str, capabilities: &mut BTreeMap<String, bool>, found: &mut bool) {
    if let Some(parameter) = parameter_for_key(name) {
        *found = true;
        capabilities.insert(parameter.to_string(), true);
    }
}

fn is_capability_collection(key: &str) -> bool {
    matches!(
        normalize_key(key).as_str(),
        "capabilities"
            | "supported_parameters"
            | "supported_sampling_parameters"
            | "default_sampling"
            | "sampling_parameters"
            | "sampling"
            | "sampling_params"
            | "parameters"
            | "generation_settings"
            | "default_generation_settings"
    )
}

fn parameter_for_key(raw: &str) -> Option<&'static str> {
    match normalize_key(raw).as_str() {
        "temperature" => Some("temperature"),
        "top_p" | "top_p_sampling" | "topp" => Some("top_p"),
        "top_k" | "topk" => Some("top_k"),
        "min_p" | "minp" => Some("min_p"),
        "repeat_penalty" | "repetition_penalty" => Some("repeat_penalty"),
        "max_tokens" | "max_completion_tokens" | "n_predict" | "max_new_tokens"
        | "max_reply_tokens" => Some("max_tokens"),
        _ => None,
    }
}

fn normalize_key(raw: &str) -> String {
    raw.trim().to_ascii_lowercase().replace('-', "_")
}

fn enabled(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Object(object) => object
            .get("enabled")
            .or_else(|| object.get("supported"))
            .and_then(Value::as_bool)
            .unwrap_or(true),
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn fallback_hides_min_p_and_keeps_temperature() {
        let capabilities = fallback_capabilities();
        assert_eq!(capabilities["temperature"], true);
        assert_eq!(capabilities["min_p"], false);
        assert_eq!(capabilities["top_k"], true);
        assert_eq!(capabilities["supports_live_lora"], false);
    }

    #[test]
    fn parses_the_server_adapter_list_into_a_path_id_map() {
        let value = json!([
            { "id": 0, "path": "/models/style.gguf", "scale": 1.0 },
            { "id": 1, "path": "/models/tone.gguf", "scale": 0.5 }
        ]);
        let adapters = parse_live_lora_adapters(&value).expect("adapter list");
        assert_eq!(adapters.len(), 2);
        assert_eq!(adapters[1].id, 1);
        let ids = live_lora_id_map(&adapters);
        assert_eq!(ids.get(&lora_path_key("/models/style.gguf")), Some(&0));
        assert_eq!(ids.get(&lora_path_key("/models/tone.gguf")), Some(&1));
    }

    #[test]
    fn an_unsupported_probe_never_advertises_live_control() {
        let one = parse_live_lora_adapters(&json!([
            { "id": 0, "path": "/models/a.gguf", "scale": 1.0 }
        ]))
        .expect("adapter list");
        assert!(has_live_lora_support(Some(&one)));
        // A 404 or parse failure arrives as None; no adapters at launch is empty.
        assert!(!has_live_lora_support(None));
        assert!(!has_live_lora_support(Some(&[])));
    }

    #[test]
    fn a_malformed_adapter_entry_rejects_the_whole_list() {
        assert!(parse_live_lora_adapters(&json!({ "error": "not a list" })).is_none());
        assert!(parse_live_lora_adapters(&json!([{ "path": "/a.gguf" }])).is_none());
        assert!(
            parse_live_lora_adapters(&json!([{ "id": 0, "path": "  " }])).is_none()
        );
    }

    #[tokio::test]
    async fn a_missing_lora_endpoint_reports_no_live_support() {
        use std::{
            io::{Read, Write},
            net::TcpListener,
        };

        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind fake engine");
        let port = listener.local_addr().expect("fake engine address").port();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept lora probe");
            let mut request = [0u8; 2048];
            let _ = stream.read(&mut request);
            let body = r#"{"error":"not found"}"#;
            let response = format!(
                "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
        });

        assert!(fetch_live_lora_adapters("127.0.0.1", port, "")
            .await
            .is_none());
        server.join().expect("fake engine finished");
    }

    #[tokio::test]
    async fn a_supported_endpoint_returns_the_loaded_adapters() {
        use std::{
            io::{Read, Write},
            net::TcpListener,
        };

        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind fake engine");
        let port = listener.local_addr().expect("fake engine address").port();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept lora probe");
            let mut request = [0u8; 2048];
            let _ = stream.read(&mut request);
            let request = String::from_utf8_lossy(&request);
            assert!(request.starts_with("GET /lora-adapters "));
            let body = r#"[{"id":7,"path":"/models/voice.gguf","scale":0.8}]"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
        });

        let adapters = fetch_live_lora_adapters("127.0.0.1", port, "")
            .await
            .expect("adapter list");
        assert_eq!(adapters.len(), 1);
        assert_eq!(adapters[0].id, 7);
        assert_eq!(adapters[0].path, "/models/voice.gguf");
        server.join().expect("fake engine finished");
    }

    #[test]
    fn strict_props_map_missing_and_null_to_false() {
        let value = json!({
            "default_generation_settings": {
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 40,
                "min_p": null,
                "repeat_penalty": 1.05
            }
        });
        let capabilities = parse_capabilities(&value, false).expect("capability map");
        assert!(capabilities["temperature"]);
        assert!(capabilities["top_p"]);
        assert!(capabilities["top_k"]);
        assert!(!capabilities["min_p"]);
        assert!(capabilities["repeat_penalty"]);
        assert!(!capabilities["max_tokens"]);
    }

    #[test]
    fn forward_compatible_model_capabilities_overlay_safe_defaults() {
        let value = json!({
            "object": "list",
            "data": [{
                "id": "future-model",
                "capabilities": {
                    "sampling": ["temperature", "top_p", "min_p", "n_predict"],
                    "tools": true
                }
            }]
        });
        let capabilities = parse_capabilities(&value, true).expect("capability map");
        assert!(capabilities["temperature"]);
        assert!(capabilities["min_p"]);
        assert!(capabilities["max_tokens"]);
        assert!(capabilities["top_k"]);
    }

    #[test]
    fn janas_supported_parameters_and_default_sampling_unlock_the_panel() {
        let value = json!({
            "object": "list",
            "data": [{
                "id": "qwen3-4b",
                "supported_parameters": [
                    "temperature", "top_p", "top_k", "min_p",
                    "repeat_penalty", "max_tokens", "stop"
                ],
                "default_sampling": {
                    "temperature": 0.7,
                    "top_k": 40,
                    "top_p": 0.9,
                    "min_p": 0.02,
                    "repeat_penalty": 1.08
                }
            }]
        });
        let capabilities = parse_capabilities(&value, true).expect("capability map");
        for key in [
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repeat_penalty",
            "max_tokens",
        ] {
            assert!(capabilities[key], "{key} should be advertised");
        }
    }

    #[test]
    fn default_sampling_alone_names_a_capability_source() {
        let value = json!({
            "data": [{
                "id": "qwen3-4b",
                "default_sampling": { "temperature": 0.6, "min_p": 0.05 }
            }]
        });
        let capabilities = parse_capabilities(&value, true).expect("capability map");
        assert!(capabilities["temperature"]);
        assert!(capabilities["min_p"]);
        // Overlay keeps the safe defaults for keys the engine omits.
        assert!(capabilities["top_p"]);
    }

    #[test]
    fn a_model_without_sampling_keys_is_not_a_capability_source() {
        let value = json!({
            "object": "list",
            "data": [{
                "id": "qwen3-0.6b",
                "description": "Qwen3 with tool support"
            }]
        });
        assert!(parse_capabilities(&value, true).is_none());
    }

    #[test]
    fn explicit_false_and_dash_case_are_honoured() {
        let value = json!({
            "capabilities": {
                "temperature": true,
                "top-p": false,
                "min-p": null
            }
        });
        let capabilities = parse_capabilities(&value, true).expect("capability map");
        assert!(capabilities["temperature"]);
        assert!(!capabilities["top_p"]);
        assert!(!capabilities["min_p"]);
    }

    #[tokio::test]
    async fn probes_a_local_engine_and_reads_forward_compatible_model_capabilities() {
        use std::{
            io::{Read, Write},
            net::TcpListener,
        };

        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind fake engine");
        let port = listener.local_addr().expect("fake engine address").port();
        let server = std::thread::spawn(move || {
            for _ in 0..5 {
                let (mut stream, _) = listener.accept().expect("accept probe");
                let mut request = [0u8; 2048];
                let _ = stream.read(&mut request);
                let request = String::from_utf8_lossy(&request);
                let (status, body) = if request.starts_with("GET /v1/models ") {
                    (
                        "200 OK",
                        r#"{"object":"list","data":[{"id":"future","capabilities":{"min_p":true,"temperature":true}}]}"#,
                    )
                } else {
                    ("404 Not Found", r#"{"error":"unknown"}"#)
                };
                let response = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });

        let capabilities = detect_capabilities("127.0.0.1", port, "")
            .await
            .expect("capability response");
        assert!(capabilities["min_p"]);
        assert!(capabilities["temperature"]);
        server.join().expect("fake engine finished");
    }

    fn remote_runtime(
        base_url: &str,
        api_key: &str,
        headers: Vec<(String, String)>,
    ) -> remote::RemoteRuntime {
        remote::RemoteRuntime {
            profile_id: "remote-test".into(),
            profile_name: "Remote test".into(),
            base_url: base_url.into(),
            api_key: api_key.into(),
            headers,
            tls_insecure_skip_verify: false,
        }
    }

    #[tokio::test]
    async fn remote_probe_uses_base_path_bearer_auth_and_custom_headers() {
        use std::{
            io::{Read, Write},
            net::TcpListener,
            sync::{Arc, Mutex},
        };

        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind fake remote");
        let port = listener.local_addr().expect("fake remote address").port();
        let seen = Arc::new(Mutex::new(Vec::<String>::new()));
        let seen_on_server = Arc::clone(&seen);
        let server = std::thread::spawn(move || {
            for _ in 0..ENDPOINTS.len() {
                let (mut stream, _) = listener.accept().expect("accept remote probe");
                let mut request = [0u8; 4096];
                let read = stream.read(&mut request).expect("read remote probe");
                let request = String::from_utf8_lossy(&request[..read]).to_string();
                seen_on_server.lock().expect("seen lock").push(request.clone());
                let (status, body) = if request.starts_with("GET /api/v1/models ") {
                    (
                        "200 OK",
                        r#"{"object":"list","data":[{"id":"remote-model","capabilities":{"min_p":true,"temperature":true}}]}"#,
                    )
                } else {
                    ("404 Not Found", r#"{"error":"unknown"}"#)
                };
                let response = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });

        let runtime = remote_runtime(
            &format!("http://127.0.0.1:{port}/api"),
            "remote-secret",
            vec![("X-Tenant".into(), "studio".into())],
        );
        let capabilities = remote_capabilities(Some(&runtime)).await;
        assert!(capabilities["min_p"]);
        assert!(capabilities["temperature"]);
        assert!(capabilities["top_p"]);
        assert!(!capabilities["supports_live_lora"]);
        server.join().expect("fake remote finished");

        let requests = seen.lock().expect("seen lock");
        assert_eq!(requests.len(), ENDPOINTS.len());
        assert!(requests
            .iter()
            .any(|request| request.starts_with("GET /api/v1/models ")));
        for request in requests.iter() {
            let lower = request.to_ascii_lowercase();
            assert!(lower.contains("authorization: bearer remote-secret"));
            assert!(lower.contains("x-tenant: studio"));
        }
    }

    #[tokio::test]
    async fn remote_probe_prefers_a_custom_authorization_header() {
        use std::{
            io::{Read, Write},
            net::TcpListener,
            sync::{Arc, Mutex},
        };

        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind fake remote");
        let port = listener.local_addr().expect("fake remote address").port();
        let seen = Arc::new(Mutex::new(String::new()));
        let seen_on_server = Arc::clone(&seen);
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept remote probe");
            let mut request = [0u8; 4096];
            let read = stream.read(&mut request).expect("read remote probe");
            let request = String::from_utf8_lossy(&request[..read]).to_string();
            *seen_on_server.lock().expect("seen lock") = request.clone();
            let body = r#"{"default_generation_settings":{"temperature":0.7,"top_p":0.9,"min_p":null}}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
        });

        let runtime = remote_runtime(
            &format!("http://127.0.0.1:{port}/api"),
            "remote-secret",
            vec![("Authorization".into(), "Bearer custom-tenant".into())],
        );
        let capabilities = remote_capabilities(Some(&runtime)).await;
        assert!(capabilities["temperature"]);
        assert!(capabilities["top_p"]);
        assert!(!capabilities["min_p"]);
        assert!(!capabilities["supports_live_lora"]);
        server.join().expect("fake remote finished");

        let request = seen.lock().expect("seen lock").clone();
        assert!(request.starts_with("GET /api/props "));
        let lower = request.to_ascii_lowercase();
        assert!(lower.contains("authorization: bearer custom-tenant"));
        assert!(!lower.contains("remote-secret"));
    }

    #[tokio::test]
    async fn a_missing_or_unreachable_remote_runtime_returns_safe_defaults() {
        let missing = remote_capabilities(None).await;
        assert_eq!(missing, fallback_capabilities());
        assert!(!missing["min_p"]);
        assert!(missing["temperature"]);
        assert!(!missing["supports_live_lora"]);

        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind probe port");
        let port = listener.local_addr().expect("probe address").port();
        drop(listener);
        let runtime = remote_runtime(&format!("http://127.0.0.1:{port}"), "", Vec::new());
        let unreachable = remote_capabilities(Some(&runtime)).await;
        assert_eq!(unreachable, fallback_capabilities());
        assert!(!unreachable["supports_live_lora"]);
    }

    #[test]
    fn remote_probe_urls_dedupe_direct_api_roots() {
        let urls = endpoint_probe_urls("https://generativelanguage.googleapis.com/v1beta/openai");
        assert!(urls.iter().any(|(url, _)| {
            url == "https://generativelanguage.googleapis.com/v1beta/openai/models"
        }));
        assert_eq!(
            urls.iter()
                .filter(|(url, _)| url.ends_with("/capabilities"))
                .count(),
            1
        );
        assert!(urls
            .iter()
            .all(|(url, _)| !url.contains("/openai/v1/")));

        let prefixed = endpoint_probe_urls("http://host:8080/api");
        assert!(prefixed
            .iter()
            .any(|(url, _)| url == "http://host:8080/api/v1/models"));
        assert_eq!(prefixed.len(), ENDPOINTS.len());
    }
}
