//! Live Remote Link smoke test against a local OpenAI-compatible stub.
//!
//! The stub is a real loopback HTTP server with an `/api` path prefix, an API
//! key, a custom header, `/health`, `/props`, `/v1/models` and a streaming
//! `/v1/chat/completions` route that rejects local-only sampling fields. The
//! test drives the profile IPC commands and the shared production command
//! cores for capability probing, chat streaming and benchmarking, with Tauri's
//! mock runtime standing in for the webview.

use std::{
    collections::HashMap,
    convert::Infallible,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use axum::{
    body::{to_bytes, Body},
    extract::{Request, State},
    http::StatusCode,
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Value};
use tauri::{
    ipc::{CallbackFn, InvokeBody},
    test::{get_ipc_response, mock_builder, mock_context, noop_assets, MockRuntime},
    webview::InvokeRequest,
    Listener, Manager, WebviewWindow, WebviewWindowBuilder,
};
use tempfile::TempDir;
use tokio::{net::TcpListener, task::JoinHandle};

use crate::{
    benchmark_runner::{
        start_benchmark_suite_core, BenchmarkRunner, BenchmarkStatus, BenchmarkSuite,
        BenchmarkTarget, BenchmarkWorkload,
    },
    capabilities::backend_capabilities,
    engine::{ChatRequest, EngineManager, EngineStatus, WireMessage},
    engines::{
        remote::{RemoteModelInfo, RemoteTestResult},
        EngineKind, EngineSupervisor,
    },
    memory::MemoryStore,
    rag::KnowledgeStore,
    run_stream_chat,
    settings::{RemoteProfile, SettingsStore},
};

const EXPECTED_MODELS: [&str; 3] = ["smoke-chat", "smoke-bench-a", "smoke-bench-b"];
const API_KEY: &str = "smoke-api-key";
const TENANT_HEADER: &str = "blue";

#[derive(Clone, Debug)]
struct CapturedRequest {
    method: String,
    path: String,
    authorization: Option<String>,
    tenant: Option<String>,
    body: String,
}

#[derive(Clone)]
struct StubState {
    requests: Arc<Mutex<Vec<CapturedRequest>>>,
}

struct StubServer {
    address: std::net::SocketAddr,
    requests: Arc<Mutex<Vec<CapturedRequest>>>,
    task: JoinHandle<()>,
}

impl StubServer {
    async fn start() -> Self {
        let listener = TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("bind local stub endpoint");
        let address = listener.local_addr().expect("stub address");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let router = Router::new()
            .route("/api/health", get(|| async { Json(json!({"status": "ok"})) }))
            .route(
                "/api/props",
                get(|| async {
                    Json(json!({
                        "default_generation_settings": {
                            "n_ctx": 32768,
                            "temperature": 0.7,
                            "top_p": 0.9,
                            "top_k": 40,
                            "min_p": 0.05,
                            "repeat_penalty": 1.1,
                            "n_predict": -1
                        }
                    }))
                }),
            )
            .route(
                "/api/v1/models",
                get(|| async {
                    Json(json!({
                        "object": "list",
                        "data": [
                            {"id": "smoke-chat", "context_length": 32768},
                            {"id": "smoke-bench-a", "context_length": 16384},
                            {"id": "smoke-bench-b", "context_length": 8192}
                        ]
                    }))
                }),
            )
            .route("/api/v1/chat/completions", post(chat_completions))
            .route("/api/metrics", get(|| async { "# smoke metrics\n" }))
            .fallback(|| async {
                (
                    StatusCode::NOT_FOUND,
                    Json(json!({"error": "not found"})),
                )
            })
            .layer(middleware::from_fn_with_state(
                StubState {
                    requests: Arc::clone(&requests),
                },
                guard_and_capture,
            ));
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        Self {
            address,
            requests,
            task,
        }
    }

    fn root_url(&self) -> String {
        format!("http://{}/api", self.address)
    }

    fn requests(&self) -> Vec<CapturedRequest> {
        self.requests
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }
}

impl Drop for StubServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn guard_and_capture(
    State(state): State<StubState>,
    request: Request,
    next: Next,
) -> Response {
    let (parts, body) = request.into_parts();
    let bytes = match to_bytes(body, 256 * 1024).await {
        Ok(bytes) => bytes,
        Err(_) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": "request body too large"})),
            )
                .into_response()
        }
    };
    let header = |name: &str| {
        parts
            .headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .map(str::to_string)
    };
    let authorization = header("authorization");
    let tenant = header("x-smoke-tenant");
    state
        .requests
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .push(CapturedRequest {
            method: parts.method.to_string(),
            path: parts.uri.path().to_string(),
            authorization: authorization.clone(),
            tenant: tenant.clone(),
            body: String::from_utf8_lossy(&bytes).to_string(),
        });
    let expected_auth = format!("Bearer {API_KEY}");
    if authorization.as_deref() != Some(expected_auth.as_str())
        || tenant.as_deref() != Some(TENANT_HEADER)
    {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "unauthorized"})),
        )
            .into_response();
    }
    let request = Request::from_parts(parts, Body::from(bytes));
    next.run(request).await
}

async fn chat_completions(Json(body): Json<Value>) -> Response {
    if ["top_k", "min_p", "repeat_penalty", "chat_template_kwargs"]
        .iter()
        .any(|key| body.get(*key).is_some())
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {"message": "unsupported sampling field for OpenAI-compatible endpoint"}
            })),
        )
            .into_response();
    }
    if body.get("stream").and_then(Value::as_bool) != Some(true) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": "stream must be true"}})),
        )
            .into_response();
    }
    let model = body
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let bench = model.starts_with("smoke-bench");
    let tokens: &[&str] = if bench {
        &["Bench", " smoke", " result"]
    } else {
        &["Remote", " smoke", " test", "."]
    };
    let prompt_tokens = if bench { 20u64 } else { 12u64 };
    let completion_tokens = tokens.len() as u64;
    let first_delay_ms = if bench { 45 } else { 70 };
    let token_delay_ms = if bench { 80 } else { 20 };
    let mut frames: Vec<(u64, Vec<u8>)> = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        let delay = if index == 0 {
            first_delay_ms
        } else {
            token_delay_ms
        };
        let payload = format!(
            "data: {}\n\n",
            json!({"choices": [{"delta": {"content": token}}]})
        );
        frames.push((delay, payload.into_bytes()));
    }
    let final_payload = format!(
        "data: {}\n\n",
        json!({
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens
            }
        })
    );
    frames.push((token_delay_ms, final_payload.into_bytes()));
    frames.push((0, b"data: [DONE]\n\n".to_vec()));
    let stream = futures_util::stream::unfold(frames.into_iter(), |mut frames| async move {
        let (delay_ms, bytes) = frames.next()?;
        if delay_ms > 0 {
            tokio::time::sleep(Duration::from_millis(delay_ms)).await;
        }
        Some((Ok::<Vec<u8>, Infallible>(bytes), frames))
    });
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .body(Body::from_stream(stream))
        .expect("build SSE response")
}

fn invoke_ipc<T: serde::de::DeserializeOwned>(
    window: &WebviewWindow<MockRuntime>,
    command: &str,
    args: Value,
) -> Result<T, String> {
    let request = InvokeRequest {
        cmd: command.to_string(),
        callback: CallbackFn(0),
        error: CallbackFn(1),
        url: "tauri://localhost".parse().expect("valid IPC URL"),
        body: InvokeBody::Json(args),
        headers: Default::default(),
        invoke_key: tauri::test::INVOKE_KEY.to_string(),
    };
    let response = get_ipc_response(window, request)
        .map_err(|error| format!("{command} returned an error: {error}"))?;
    response
        .deserialize::<T>()
        .map_err(|error| format!("{command} returned unexpected JSON: {error}"))
}

#[derive(Default)]
struct ChatCapture {
    deltas: String,
    done: Option<Value>,
    errors: Vec<String>,
}

fn model_ids(models: &[RemoteModelInfo]) -> Vec<&str> {
    models.iter().map(|model| model.id.as_str()).collect()
}

fn model_of(request: &CapturedRequest) -> Option<String> {
    serde_json::from_str::<Value>(&request.body)
        .ok()
        .and_then(|value| value.get("model").and_then(Value::as_str).map(str::to_string))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn live_remote_link_smoke_covers_profiles_chat_telemetry_disconnect_and_benchmark() {
    let stub = StubServer::start().await;
    let root = TempDir::new().expect("create smoke temp directory");
    let config_dir = root.path().join("config");
    let data_dir = root.path().join("data");
    let store = Arc::new(
        SettingsStore::load(config_dir, data_dir.clone(), None)
            .expect("load smoke settings store"),
    );
    let runner =
        Arc::new(BenchmarkRunner::load(data_dir.join("benchmarks")).expect("load benchmark store"));

    let app = mock_builder()
        .invoke_handler(tauri::generate_handler![
            crate::get_settings,
            crate::settings::remote_list_profiles,
            crate::settings::remote_save_profile,
            crate::settings::remote_test_connection,
            crate::settings::remote_list_models,
            crate::benchmark_runner::list_benchmark_suites,
        ])
        .build(mock_context(noop_assets()))
        .expect("build smoke app");
    let handle = app.handle().clone();
    app.manage(store.clone());
    app.manage(runner.clone());
    let window = WebviewWindowBuilder::new(&app, "main", Default::default())
        .build()
        .expect("build smoke IPC window");

    let engine = Arc::new(EngineManager::new(store.get().port));
    app.manage(engine.clone());
    let supervisor = Arc::new(EngineSupervisor::<MockRuntime>::new_mock(engine.clone()));
    app.manage(supervisor.clone());

    let chat = Arc::new(Mutex::new(ChatCapture::default()));
    let chat_for_delta = Arc::clone(&chat);
    let _delta_listener = app.listen("chat://delta", move |event| {
        if let Ok(value) = serde_json::from_str::<Value>(event.payload()) {
            if value.get("request_id").and_then(Value::as_str) == Some("remote-smoke-chat") {
                if let Some(delta) = value.get("delta").and_then(Value::as_str) {
                    chat_for_delta
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .deltas
                        .push_str(delta);
                }
            }
        }
    });
    let chat_for_done = Arc::clone(&chat);
    let _done_listener = app.listen("chat://done", move |event| {
        if let Ok(value) = serde_json::from_str::<Value>(event.payload()) {
            if value.get("request_id").and_then(Value::as_str) == Some("remote-smoke-chat") {
                chat_for_done
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .done = Some(value);
            }
        }
    });
    let chat_for_error = Arc::clone(&chat);
    let _error_listener = app.listen("chat://error", move |event| {
        if let Ok(value) = serde_json::from_str::<Value>(event.payload()) {
            chat_for_error
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .errors
                .push(
                    value
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                );
        }
    });

    let profile = RemoteProfile {
        id: String::new(),
        name: "Smoke Stub".into(),
        base_url: format!("{}/v1/", stub.root_url()),
        api_key: Some(API_KEY.into()),
        default_model: Some("smoke-chat".into()),
        context_window_override: None,
        tls_insecure_skip_verify: false,
        custom_headers: Some(HashMap::from([(
            "X-Smoke-Tenant".into(),
            TENANT_HEADER.into(),
        )])),
    };

    // 1. Profile test and fetch through the real IPC commands.
    let tested: RemoteTestResult = invoke_ipc(
        &window,
        "remote_test_connection",
        json!({ "profile": profile }),
    )
    .expect("remote_test_connection");
    assert_eq!(tested.base_url, stub.root_url());
    assert_eq!(tested.selected_model.as_deref(), Some("smoke-chat"));
    assert_eq!(tested.context_window, Some(32_768));
    assert_eq!(tested.health_status, Some(200));
    assert_eq!(tested.props_status, Some(200));
    assert_eq!(model_ids(&tested.models), EXPECTED_MODELS.to_vec());
    assert!(!tested.message.contains(API_KEY));

    let saved: RemoteProfile = invoke_ipc(
        &window,
        "remote_save_profile",
        json!({ "profile": profile }),
    )
    .expect("remote_save_profile");
    assert!(!saved.id.is_empty(), "saved profile needs an id");
    assert_eq!(saved.base_url, stub.root_url());
    assert_eq!(
        store.get().active_remote_profile_id.as_deref(),
        Some(saved.id.as_str())
    );
    let fetched: Vec<RemoteModelInfo> = invoke_ipc(
        &window,
        "remote_list_models",
        json!({ "profile_id": saved.id }),
    )
    .expect("remote_list_models");
    assert_eq!(model_ids(&fetched), EXPECTED_MODELS.to_vec());
    let listed_profiles: Vec<RemoteProfile> =
        invoke_ipc(&window, "remote_list_profiles", json!({})).expect("remote_list_profiles");
    assert_eq!(listed_profiles.len(), 1);
    assert_eq!(listed_profiles[0].id, saved.id);
    let settings_json: Value =
        invoke_ipc(&window, "get_settings", json!({})).expect("get_settings");
    assert_eq!(
        settings_json["active_remote_profile_id"].as_str(),
        Some(saved.id.as_str())
    );

    // 2. Connect.
    let ready = supervisor
        .switch(&handle, &store.get(), Some(EngineKind::Remote))
        .await
        .expect("connect Remote Link");
    assert_eq!(ready.status, EngineStatus::Ready);
    assert_eq!(ready.pid, None, "remote links have no OS pid");
    assert!(!ready.detail.contains(API_KEY));
    let active = supervisor.active_info().await.expect("active remote info");
    assert_eq!(active.kind, EngineKind::Remote);
    assert_eq!(active.model, "smoke-chat");
    assert_eq!(active.context_window, 32_768);
    assert_eq!(active.base_url.as_deref(), Some(stub.root_url().as_str()));
    assert_eq!(active.adapter, "remote");
    let runtime = supervisor.active_remote().expect("active remote runtime");
    assert_eq!(runtime.profile_id, saved.id);
    assert_eq!(runtime.base_url, stub.root_url());
    assert_eq!(runtime.api_key, API_KEY);

    // 3. Capability probing uses the remote URL, path prefix, auth and custom
    // headers instead of a local host/port probe.
    let capabilities = backend_capabilities(&supervisor, &store)
        .await
        .expect("probe remote capabilities");
    for key in [
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "repeat_penalty",
        "max_tokens",
    ] {
        assert_eq!(capabilities.get(key), Some(&true), "capability {key}");
    }
    assert_eq!(capabilities.get("supports_live_lora"), Some(&false));

    // 4. Chat streaming over SSE, with timing and usage for remote telemetry.
    let memory = MemoryStore::load(data_dir.join("memory.json"));
    let knowledge = Arc::new(KnowledgeStore::load(data_dir.join("knowledge")));
    let request = ChatRequest {
        request_id: "remote-smoke-chat".into(),
        chat_id: "remote-smoke-chat".into(),
        messages: vec![WireMessage {
            role: "user".into(),
            content: "Say hello from the remote stub.".into(),
            pinned: false,
        }],
        system_prompt: None,
        temperature: 0.6,
        top_p: 0.9,
        top_k: Some(40),
        min_p: Some(0.05),
        repeat_penalty: Some(1.1),
        structured: false,
        thinking: Some(true),
        images: Vec::new(),
        max_tokens: Some(32),
        pinned_context: None,
        mcp_servers: Vec::new(),
        rag_collections: Vec::new(),
        rag_top_k: None,
        rag_max_tokens: None,
        rag_excluded_chunks: Vec::new(),
        pinned_mcp_servers: Vec::new(),
    };
    run_stream_chat(
        &handle,
        &engine,
        &supervisor,
        &store,
        &memory,
        &knowledge,
        request,
    )
    .await
    .expect("stream chat through Remote Link");

    {
        let capture = chat
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        assert!(
            capture.errors.is_empty(),
            "unexpected chat errors: {:?}",
            capture.errors
        );
        assert_eq!(capture.deltas, "Remote smoke test.");
        let done = capture.done.as_ref().expect("chat://done event");
        assert_eq!(done["finish_reason"], "stop");
        assert_eq!(done["cancelled"], false);
        assert_eq!(done["usage"]["prompt_tokens"], 12);
        assert_eq!(done["usage"]["completion_tokens"], 4);
        assert_eq!(done["usage"]["total_tokens"], 16);
        let first_token_ms = done["first_token_ms"]
            .as_u64()
            .expect("first_token_ms for remote telemetry");
        let elapsed_ms = done["elapsed_ms"]
            .as_u64()
            .expect("elapsed_ms for remote telemetry");
        assert!(
            first_token_ms >= 50,
            "stub delay should produce a measurable first token time, got {first_token_ms} ms"
        );
        assert!(
            elapsed_ms > first_token_ms,
            "elapsed {elapsed_ms} ms must leave a positive reply window after {first_token_ms} ms"
        );
    }

    // 5. Disconnect clears the remote runtime and returns to Disconnected.
    let stopped = supervisor
        .switch(&handle, &store.get(), None)
        .await
        .expect("disconnect Remote Link");
    assert_eq!(stopped.status, EngineStatus::Disconnected);
    assert_eq!(stopped.pid, None);
    assert!(supervisor.active_info().await.is_none());
    assert!(supervisor.active_remote().is_none());

    // 6. A side-by-side benchmark with two Remote Link targets.
    let bench_progress = Arc::new(Mutex::new(Vec::<Value>::new()));
    let bench_progress_for_listener = Arc::clone(&bench_progress);
    let _progress_listener = app.listen("benchmark://progress", move |event| {
        if let Ok(value) = serde_json::from_str::<Value>(event.payload()) {
            bench_progress_for_listener
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(value);
        }
    });
    let remote_target = |id: &str, label: &str, model: &str| BenchmarkTarget {
        id: id.into(),
        label: label.into(),
        engine: EngineKind::Remote,
        model_path: String::new(),
        ctx_size: 0,
        gpu_layers: 0,
        extra_flags: String::new(),
        remote_profile_id: Some(saved.id.clone()),
        remote_model_id: Some(model.into()),
    };
    let targets = vec![
        remote_target("smoke-a", "Smoke Remote A", "smoke-bench-a"),
        remote_target("smoke-b", "Smoke Remote B", "smoke-bench-b"),
    ];
    let workload = BenchmarkWorkload {
        preset: "custom".into(),
        label: "Smoke".into(),
        prompt: "Reply with a short benchmark smoke test.".into(),
        seed: 7,
        temperature: 0.7,
        max_tokens: 16,
        structured: false,
    };
    let suite_id = start_benchmark_suite_core(
        handle.clone(),
        runner.clone(),
        supervisor.clone(),
        store.clone(),
        targets,
        workload,
        true,
    )
    .await
    .expect("start remote benchmark suite");

    let started = Instant::now();
    let suite: BenchmarkSuite = loop {
        let suites: Vec<BenchmarkSuite> =
            invoke_ipc(&window, "list_benchmark_suites", json!({}))
                .expect("list_benchmark_suites");
        if let Some(suite) = suites.into_iter().find(|suite| suite.id == suite_id) {
            break suite;
        }
        if started.elapsed() > Duration::from_secs(30) {
            panic!("remote benchmark suite did not finish within 30s");
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    };
    assert_eq!(
        suite.status,
        BenchmarkStatus::Completed,
        "suite error: {:?}",
        suite.error
    );
    assert_eq!(
        suite
            .results
            .iter()
            .map(|result| result.target_id.as_str())
            .collect::<Vec<_>>(),
        vec!["smoke-a", "smoke-b"]
    );
    for result in &suite.results {
        assert_eq!(
            result.status,
            BenchmarkStatus::Completed,
            "{} failed: {:?} (warnings: {:?})",
            result.target_label,
            result.error,
            result.adapter_warnings
        );
        assert_eq!(result.engine, EngineKind::Remote);
        assert!(
            result.ttft_ms >= 20,
            "{} reported no remote TTFT: {}",
            result.target_label,
            result.ttft_ms
        );
        assert!(result.tokens_generated > 0);
        assert!(result.total_duration_ms >= result.ttft_ms);
        assert!(
            result.decode_tps > 0.0 && result.prefill_tps > 0.0,
            "{} has invalid remote throughput: prefill {} decode {}",
            result.target_label,
            result.prefill_tps,
            result.decode_tps
        );
        assert!(result.peak_rss_bytes.is_none());
        assert!(result.ssd_bytes_read.is_none());
        assert!(result.peak_ssd_mbps.is_none());
        assert!(result.peak_iops.is_none());
    }
    assert!(supervisor.active_info().await.is_none());
    assert!(supervisor.active_remote().is_none());
    let progress = bench_progress
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone();
    assert!(!progress.is_empty(), "remote benchmark emitted no progress");
    assert!(
        progress.iter().all(|event| event["engine"] == "remote"),
        "benchmark progress did not identify Remote Link: {progress:?}"
    );
    for phase in ["warmup", "measuring"] {
        assert!(
            progress
                .iter()
                .any(|event| event["phase"] == phase && event["engine"] == "remote"),
            "remote benchmark progress missed the {phase} phase: {progress:?}"
        );
    }
    for target_id in ["smoke-a", "smoke-b"] {
        let measuring: Vec<&Value> = progress
            .iter()
            .filter(|event| event["target_id"] == target_id && event["phase"] == "measuring")
            .collect();
        assert!(
            !measuring.is_empty(),
            "remote benchmark progress missed target {target_id}: {progress:?}"
        );
        assert!(
            measuring
                .iter()
                .any(|event| event["tokens_generated"].as_u64().unwrap_or(0) > 0),
            "remote benchmark progress reported no live tokens for {target_id}: {measuring:?}"
        );
        assert!(
            measuring
                .iter()
                .any(|event| event["live_tps"].as_f64().unwrap_or(0.0) > 0.0),
            "remote benchmark progress reported no live throughput for {target_id}: {measuring:?}"
        );
    }

    // Every stub request used the configured path prefix, API key and custom
    // header. Both benchmark model ids and the chat model were exercised.
    let requests = stub.requests();
    assert!(!requests.is_empty());
    let expected_auth = format!("Bearer {API_KEY}");
    for request in &requests {
        assert_eq!(
            request.authorization.as_deref(),
            Some(expected_auth.as_str()),
            "request {} {} lacked bearer auth",
            request.method,
            request.path
        );
        assert_eq!(
            request.tenant.as_deref(),
            Some(TENANT_HEADER),
            "request {} {} lacked the custom header",
            request.method,
            request.path
        );
        assert!(
            request.path.starts_with("/api/"),
            "request escaped the base path: {}",
            request.path
        );
        assert!(!request.body.contains(API_KEY));
    }
    for model in EXPECTED_MODELS {
        let completions: Vec<&CapturedRequest> = requests
            .iter()
            .filter(|request| {
                request.method == "POST"
                    && request.path == "/api/v1/chat/completions"
                    && model_of(request).as_deref() == Some(model)
            })
            .collect();
        assert!(
            !completions.is_empty(),
            "stub never received a completion for {model}"
        );
        if model.starts_with("smoke-bench") {
            assert!(
                completions.len() >= 2,
                "{model} did not run both the warm-up and measured pass"
            );
            assert!(
                completions
                    .iter()
                    .any(|request| request.body.contains("Warm-up pass")),
                "{model} had no warm-up request"
            );
            assert!(
                completions
                    .iter()
                    .any(|request| !request.body.contains("Warm-up pass")),
                "{model} had no measured request"
            );
        }
    }
    assert!(requests
        .iter()
        .filter(|request| request.path == "/api/props")
        .count()
        >= 2);
}
