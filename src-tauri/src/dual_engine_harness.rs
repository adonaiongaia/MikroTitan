//! End-to-end harness for the dual-engine supervisor.
//!
//! This test deliberately uses Tauri's mock runtime and exercises the real
//! supervisor, llama runner, process-group shutdown, log forwarding, telemetry
//! polling and managed paths. A tiny dependency-free server is compiled into a
//! disposable `bin/llama-server` so no real model, GPU or network service is
//! required.

use std::{
    fs,
    net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream, UdpSocket},
    path::{Path, PathBuf},
    process::Command,
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use tauri::{
    test::{mock_app, MockRuntime},
    Listener, Manager,
};

use crate::{
    engine::{EngineManager, EngineSnapshot, EngineStatus},
    engines::{self, set_test_bin_dir, EngineKind, EngineSupervisor},
    settings::{AppSettings, SettingsStore},
};

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mock_runtime_switches_engine_and_streams_logs_and_telemetry() {
    let root = std::env::temp_dir().join(format!(
        "janas-dual-engine-harness-{}",
        uuid::Uuid::new_v4()
    ));
    let bin = root.join("bin");
    fs::create_dir_all(&bin).expect("create harness bin directory");

    let cleanup = Cleanup {
        root: root.clone(),
        pid: Arc::new(AtomicU32::new(0)),
    };

    let fake_server = build_fake_server(&bin);
    let janas_server = bin.join("janas-server");
    fs::copy(&fake_server, &janas_server).expect("install fake janas-server");
    set_executable(&janas_server);
    set_test_bin_dir(bin.clone());

    let llama_model = root.join("harness-model.gguf");
    fs::write(&llama_model, b"GGUF-harness").expect("write fake llama model");
    let janas_model = root.join("harness-model.jns");
    fs::write(&janas_model, b"JNS-harness").expect("write fake Janas model");

    let mut settings = AppSettings::default();
    settings.host = "127.0.0.1".into();
    settings.port = free_port();
    settings.model_path = janas_model.to_string_lossy().to_string();
    settings.llama_model_path = llama_model.to_string_lossy().to_string();
    settings.llama_port = free_port();
    while settings.llama_port == settings.port {
        settings.llama_port = free_port();
    }
    settings.llama_gpu_layers = 0;
    settings.llama_ctx_size = 2_048;
    settings.llama_flash_attn = "auto".into();
    settings.llama_kv_cache_k = "f16".into();
    settings.llama_kv_cache_v = "f16".into();
    settings.llama_extra_args.clear();

    let app = mock_app();
    let handle = app.handle().clone();

    let logs = Arc::new(Mutex::new(Vec::<(String, String)>::new()));
    let logs_for_listener = logs.clone();
    let _log_listener = app.listen("engine://log", move |event| {
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(event.payload()) {
            let stream = value
                .get("stream")
                .and_then(|value| value.as_str())
                .unwrap_or("unknown");
            let line = value
                .get("line")
                .and_then(|value| value.as_str())
                .unwrap_or_default();
            logs_for_listener
                .lock()
                .expect("log capture lock")
                .push((stream.to_string(), line.to_string()));
        }
    });

    let telemetry = Arc::new(Mutex::new(Vec::<(u64, u64, f64)>::new()));
    let telemetry_for_listener = telemetry.clone();
    let _telemetry_listener = app.listen("engine://telemetry", move |event| {
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(event.payload()) {
            telemetry_for_listener
                .lock()
                .expect("telemetry capture lock")
                .push((
                    value
                        .get("completion_tokens_total")
                        .and_then(|value| value.as_u64())
                        .unwrap_or(0),
                    value
                        .get("prompt_tokens_total")
                        .and_then(|value| value.as_u64())
                        .unwrap_or(0),
                    value
                        .get("kv_cache_usage")
                        .and_then(|value| value.as_f64())
                        .unwrap_or(0.0),
                ));
        }
    });

    let active = Arc::new(Mutex::new(Vec::<Option<u64>>::new()));
    let active_for_listener = active.clone();
    let _active_listener = app.listen("engine://active", move |event| {
        let payload = serde_json::from_str::<Option<serde_json::Value>>(event.payload())
            .ok()
            .flatten();
        let pid = payload
            .as_ref()
            .and_then(|value| value.get("pid"))
            .and_then(|value| value.as_u64());
        active_for_listener
            .lock()
            .expect("active capture lock")
            .push(pid);
    });

    let manager = Arc::new(EngineManager::new(settings.port));
    app.manage(manager.clone());
    let supervisor = Arc::new(EngineSupervisor::<MockRuntime>::new_mock(manager));
    app.manage(supervisor.clone());

    let first = supervisor
        .switch(&handle, &settings, Some(EngineKind::Llama))
        .await
        .expect("start fake llama-server");
    let first_pid = first.pid.expect("first engine pid");
    cleanup.pid.store(first_pid, Ordering::SeqCst);
    assert!(matches!(
        first.status,
        EngineStatus::LoadingModel | EngineStatus::Ready
    ));

    let ready = wait_until_ready(&supervisor).await;
    assert_eq!(ready.status, EngineStatus::Ready);
    assert_eq!(ready.pid, Some(first_pid));
    wait_for_log(&logs, "HARNESS_FAKE_SERVER_READY").await;
    wait_for_telemetry(&telemetry).await;

    // Switch the same supervisor to Janas. This must stop llama.cpp first, then
    // probe and launch the managed janas-server, with readiness owned by the
    // existing EngineManager health watcher.
    let janas = supervisor
        .switch(&handle, &settings, Some(EngineKind::Janas))
        .await
        .expect("switch to fake janas-server");
    let janas_pid = janas.pid.expect("Janas engine pid");
    cleanup.pid.store(janas_pid, Ordering::SeqCst);
    assert!(
        !engines::pid_alive(first_pid),
        "llama.cpp should be stopped before Janas starts"
    );
    let janas_ready = wait_until_ready(&supervisor).await;
    assert_eq!(janas_ready.status, EngineStatus::Ready);
    let janas_active = supervisor.active_info().await.expect("Janas active info");
    assert_eq!(janas_active.kind, EngineKind::Janas);
    assert_eq!(janas_active.pid, janas_pid);

    let second = supervisor
        .switch(&handle, &settings, Some(EngineKind::Llama))
        .await
        .expect("switch back to fake llama-server");
    let second_pid = second.pid.expect("second llama engine pid");
    cleanup.pid.store(second_pid, Ordering::SeqCst);
    assert_ne!(first_pid, second_pid, "restart should create a new process");
    assert_ne!(janas_pid, second_pid, "the Janas process must not be reused");
    wait_until_ready(&supervisor).await;

    // Remote Link is mutually exclusive with local engines too: switching to
    // Remote stops the running llama.cpp, and switching back to Janas clears
    // the remote state and starts a fresh local process.
    let (remote_url, remote_mock) = start_remote_mock().await;
    settings.remote_profiles.push(crate::settings::RemoteProfile {
        id: "harness-remote".into(),
        name: "Harness Remote".into(),
        base_url: format!("{remote_url}/v1/"),
        api_key: Some("harness-remote-key".into()),
        default_model: None,
        context_window_override: None,
        tls_insecure_skip_verify: false,
        custom_headers: None,
    });
    settings.active_remote_profile_id = Some("harness-remote".into());
    let remote = supervisor
        .switch(&handle, &settings, Some(EngineKind::Remote))
        .await
        .expect("switch to mock Remote Link");
    assert_eq!(remote.status, EngineStatus::Ready);
    assert_eq!(remote.pid, None, "remote links publish no OS pid");
    assert!(
        !engines::pid_alive(second_pid),
        "llama.cpp must stop before Remote becomes active"
    );
    let remote_info = supervisor.active_info().await.expect("remote active info");
    assert_eq!(remote_info.kind, EngineKind::Remote);
    assert_eq!(remote_info.base_url.as_deref(), Some(remote_url.as_str()));
    assert_eq!(remote_info.model, "remote-harness");
    assert_eq!(remote_info.context_window, 16_384);
    assert!(supervisor.active_remote().is_some());

    let third = supervisor
        .switch(&handle, &settings, Some(EngineKind::Janas))
        .await
        .expect("switch from Remote back to Janas");
    let third_pid = third.pid.expect("third Janas pid");
    cleanup.pid.store(third_pid, Ordering::SeqCst);
    assert!(
        supervisor.active_remote().is_none(),
        "remote state must clear when switching away"
    );
    assert!(!engines::pid_alive(second_pid));
    let third_ready = wait_until_ready(&supervisor).await;
    assert_eq!(third_ready.status, EngineStatus::Ready);
    let third_active = supervisor
        .active_info()
        .await
        .expect("Janas active after Remote");
    assert_eq!(third_active.kind, EngineKind::Janas);
    assert_eq!(third_active.pid, third_pid);
    remote_mock.abort();

    wait_for_log(&logs, "HARNESS_FAKE_SERVER_STARTED").await;

    let active_snapshot = active.lock().expect("active capture lock").clone();
    assert!(
        active_snapshot.contains(&Some(first_pid as u64)),
        "active event should report the llama PID: {active_snapshot:?}"
    );
    assert!(
        active_snapshot.contains(&Some(janas_pid as u64)),
        "active event should report the Janas PID: {active_snapshot:?}"
    );
    assert!(
        active_snapshot.contains(&Some(second_pid as u64)),
        "active event should report the second llama PID: {active_snapshot:?}"
    );
    assert!(
        active_snapshot.contains(&Some(0)),
        "active event should report the remote sentinel pid: {active_snapshot:?}"
    );

    supervisor
        .switch(&handle, &settings, None)
        .await
        .expect("final stop");
    cleanup.pid.store(0, Ordering::SeqCst);
    assert!(!engines::pid_alive(second_pid));
    assert!(!engines::pid_alive(third_pid));
    assert!(supervisor.active_info().await.is_none());
    assert!(supervisor.active_remote().is_none());
}

async fn start_remote_mock() -> (String, tokio::task::JoinHandle<()>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock remote server");
    let address = listener.local_addr().expect("mock remote address");
    let handle = tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let mut buffer = Vec::new();
                let mut chunk = [0u8; 4096];
                loop {
                    let Ok(read) = socket.read(&mut chunk).await else {
                        return;
                    };
                    if read == 0 {
                        return;
                    }
                    buffer.extend_from_slice(&chunk[..read]);
                    if buffer
                        .windows(4)
                        .any(|window| window == b"\r\n\r\n")
                    {
                        break;
                    }
                }
                let head = String::from_utf8_lossy(&buffer);
                let path = head
                    .lines()
                    .next()
                    .and_then(|line| line.split_whitespace().nth(1))
                    .unwrap_or("/");
                let (status, body) = match path {
                    "/health" => (200, r#"{"status":"ok"}"#),
                    "/v1/models" => (
                        200,
                        r#"{"data":[{"id":"remote-harness","context_length":16384}]}"#,
                    ),
                    _ => (404, r#"{"error":"not found"}"#),
                };
                let response = format!(
                    "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = socket.write_all(response.as_bytes()).await;
                let _ = socket.flush().await;
            });
        }
    });
    (format!("http://{address}"), handle)
}

/// Manual test against the real managed llama-server and janas-server binaries
/// and models. Run with:
/// `cargo test --manifest-path src-tauri/Cargo.toml real_engines_fall_back \
///     -- --ignored --nocapture`
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "runs real llama-server and janas-server against local models"]
async fn real_engines_fall_back_to_loopback_and_keep_their_launch_key() {
    let home = PathBuf::from(std::env::var_os("HOME").expect("HOME is set"));
    let data_dir = std::env::var_os("MIKROTITAN_REAL_DATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join(".local/share/dev.mikrotitan.studio"));
    let source_bin = std::env::var_os("MIKROTITAN_REAL_BIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| data_dir.join("bin"));
    assert!(
        source_bin.join("llama-server").is_file(),
        "missing llama-server in {}",
        source_bin.display()
    );
    assert!(
        source_bin.join("janas-server").is_file(),
        "missing janas-server in {}",
        source_bin.display()
    );

    let env_file = |key: &str| {
        std::env::var_os(key)
            .map(PathBuf::from)
            .filter(|path| path.is_file())
    };
    let gguf = env_file("MIKROTITAN_REAL_GGUF")
        .or_else(|| {
            let path = data_dir
                .join("models/unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf");
            path.is_file().then_some(path)
        })
        .expect("no .gguf model: set MIKROTITAN_REAL_GGUF");
    let jns = env_file("MIKROTITAN_REAL_JNS")
        .or_else(|| {
            let path = data_dir.join("models/Qwen3.8-4B-Heretic-Q4_K_M.jns");
            path.is_file().then_some(path)
        })
        .expect("no .jns model: set MIKROTITAN_REAL_JNS");
    let lan_ip = real_lan_ipv4().expect("no LAN IPv4 address; set MIKROTITAN_REAL_LAN_IP");

    let root = std::env::temp_dir().join(format!(
        "mikrotitan-real-auth-{}",
        uuid::Uuid::new_v4()
    ));
    fs::create_dir_all(&root).expect("create real auth test root");
    let cleanup = Cleanup {
        root: root.clone(),
        pid: Arc::new(AtomicU32::new(0)),
    };
    let staged_bin = stage_real_bin_dir(&source_bin, &root);
    set_test_bin_dir(staged_bin);

    let app = mock_app();
    let handle = app.handle().clone();
    let logs = Arc::new(Mutex::new(Vec::<(String, String)>::new()));
    let logs_for_listener = logs.clone();
    let _log_listener = app.listen("engine://log", move |event| {
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(event.payload()) {
            let stream = value
                .get("stream")
                .and_then(|value| value.as_str())
                .unwrap_or("unknown");
            let line = value
                .get("line")
                .and_then(|value| value.as_str())
                .unwrap_or_default();
            logs_for_listener
                .lock()
                .expect("log capture lock")
                .push((stream.to_string(), line.to_string()));
        }
    });

    let manager = Arc::new(EngineManager::new(free_port()));
    app.manage(manager.clone());
    let supervisor = Arc::new(EngineSupervisor::<MockRuntime>::new_mock(manager));
    app.manage(supervisor.clone());
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(120))
        .no_proxy()
        .build()
        .expect("build real-engine test HTTP client");

    let baseline = real_engine_base_settings(&gguf, &jns);
    let mut keys: Vec<String> = Vec::new();

    for kind in [EngineKind::Llama, EngineKind::Janas] {
        // 1. A LAN host with no Local API key must bind loopback and ignore
        // managed extra arguments that try to override host, port or keys.
        let no_key_janas_port = free_port();
        let mut no_key_llama_port = free_port();
        while no_key_llama_port == no_key_janas_port {
            no_key_llama_port = free_port();
        }
        let managed_port = {
            let mut port = free_port();
            while port == no_key_janas_port || port == no_key_llama_port {
                port = free_port();
            }
            port
        };
        let mut no_key = baseline.clone();
        no_key.host = "0.0.0.0".into();
        no_key.api_key.clear();
        no_key.port = no_key_janas_port;
        no_key.llama_port = no_key_llama_port;
        match kind {
            EngineKind::Llama => {
                no_key.llama_extra_args = format!(
                    "--host 0.0.0.0 --port={managed_port} --api-key injected-key --api-key-file /tmp/mikrotitan-injected.keys --threads 8"
                );
            }
            EngineKind::Janas => {
                no_key.extra_args = format!(
                    "--host 0.0.0.0 --port {managed_port} --api-key injected-key --api-key-file /tmp/mikrotitan-injected.keys --no-gpu"
                );
            }
            EngineKind::Remote => unreachable!("local key harness only runs local engines"),
        }
        let no_key_port = engine_port(kind, &no_key);
        let snapshot = match supervisor
            .switch(&handle, &no_key, Some(kind))
            .await
        {
            Ok(snapshot) => snapshot,
            Err(err) => panic!(
                "{kind:?} failed to start without a key: {err}; logs: {:?}",
                log_tail(&logs)
            ),
        };
        let pid = snapshot.pid.expect("no-key engine pid");
        cleanup.pid.store(pid, Ordering::SeqCst);
        let ready = wait_until_ready_real(&supervisor, kind, &logs).await;
        assert_eq!(ready.pid, Some(pid), "{kind:?} ready pid");

        let info = supervisor.active_info().await.expect("no-key active info");
        assert_eq!(info.kind, kind);
        assert_eq!(info.host, "127.0.0.1", "{kind:?} connect host");
        assert_eq!(info.port, no_key_port);
        let warning = info.warning.clone().unwrap_or_default();
        assert!(
            warning.contains("Local API key"),
            "{kind:?} missing host fallback warning: {warning}"
        );
        assert!(
            warning.contains("ignored"),
            "{kind:?} missing managed-argument warning: {warning}"
        );

        if let Some(args) = process_args(pid) {
            assert!(
                follows(&args, "--host", "127.0.0.1"),
                "{kind:?} did not launch with loopback host"
            );
            assert!(
                follows(&args, "--port", &no_key_port.to_string()),
                "{kind:?} did not launch with the configured port"
            );
            assert!(
                !args.iter().any(|arg| {
                    arg == "--api-key"
                        || arg.starts_with("--api-key=")
                        || arg == "--api-key-file"
                        || arg.starts_with("--api-key-file=")
                        || arg == "injected-key"
                        || arg.contains("mikrotitan-injected.keys")
                }),
                "{kind:?} kept a managed extra argument"
            );
            assert!(
                !args.iter().any(|arg| arg == "0.0.0.0"),
                "{kind:?} extra arguments overrode the loopback host"
            );
        }

        #[cfg(target_os = "linux")]
        {
            let env_name = match kind {
                EngineKind::Llama => "LLAMA_API_KEY",
                EngineKind::Janas => "JANAS_API_KEY",
                EngineKind::Remote => unreachable!("local key harness only runs local engines"),
            };
            assert!(
                process_env(pid, env_name).is_none(),
                "{kind:?} kept a key environment variable without a saved key"
            );
        }

        let loopback_base = format!("http://127.0.0.1:{no_key_port}");
        assert_eq!(
            get_status(&client, &format!("{loopback_base}/v1/models"), None).await,
            200,
            "{kind:?} loopback without a key should serve requests"
        );
        assert!(
            TcpStream::connect_timeout(
                &SocketAddr::from((lan_ip, no_key_port)),
                Duration::from_millis(700)
            )
            .is_err(),
            "{kind:?} accepted a LAN connection without a Local API key"
        );

        supervisor
            .switch(&handle, &no_key, None)
            .await
            .expect("stop no-key engine");
        cleanup.pid.store(0, Ordering::SeqCst);

        // 2. A LAN host with a usable key must bind the LAN, require the key,
        // and keep accepting requests with that launch key after the saved key
        // is renamed.
        let keyed_janas_port = free_port();
        let mut keyed_llama_port = free_port();
        while keyed_llama_port == keyed_janas_port {
            keyed_llama_port = free_port();
        }
        let launch_key = format!(
            "mk-{}-{}",
            kind.storage_name(),
            uuid::Uuid::new_v4()
        );
        let renamed_key = format!("mk-renamed-{}", uuid::Uuid::new_v4());
        keys.push(launch_key.clone());
        keys.push(renamed_key.clone());

        let mut keyed = baseline.clone();
        keyed.host = "0.0.0.0".into();
        keyed.api_key = launch_key.clone();
        keyed.port = keyed_janas_port;
        keyed.llama_port = keyed_llama_port;
        match kind {
            EngineKind::Llama => keyed.llama_extra_args = "--threads 8".into(),
            EngineKind::Janas => keyed.extra_args = "--no-gpu".into(),
            EngineKind::Remote => unreachable!("local key harness only runs local engines"),
        }
        let keyed_port = engine_port(kind, &keyed);
        let snapshot = match supervisor
            .switch(&handle, &keyed, Some(kind))
            .await
        {
            Ok(snapshot) => snapshot,
            Err(err) => panic!(
                "{kind:?} failed to start with a key: {err}; logs: {:?}",
                log_tail(&logs)
            ),
        };
        let pid = snapshot.pid.expect("keyed engine pid");
        cleanup.pid.store(pid, Ordering::SeqCst);
        let ready = wait_until_ready_real(&supervisor, kind, &logs).await;
        assert_eq!(ready.pid, Some(pid), "{kind:?} keyed ready pid");

        let info = supervisor.active_info().await.expect("keyed active info");
        assert_eq!(info.kind, kind);
        assert_eq!(info.host, "127.0.0.1", "{kind:?} wildcard connect host");
        assert_eq!(info.port, keyed_port);
        let warning = info.warning.clone().unwrap_or_default();
        assert!(
            !warning.contains("Local API key") && !warning.contains("instead"),
            "{kind:?} unexpectedly fell back with a key: {warning}"
        );

        if let Some(args) = process_args(pid) {
            assert!(
                follows(&args, "--host", "0.0.0.0"),
                "{kind:?} did not bind the LAN host"
            );
            assert!(
                follows(&args, "--port", &keyed_port.to_string()),
                "{kind:?} did not launch with the keyed port"
            );
            assert!(
                !args.iter().any(|arg| {
                    arg == "--api-key"
                        || arg.starts_with("--api-key=")
                        || arg == "--api-key-file"
                        || arg.starts_with("--api-key-file=")
                }),
                "{kind:?} passed a key flag on the command line"
            );
            assert!(
                !args.iter().any(|arg| arg.contains(&launch_key)),
                "{kind:?} exposed the launch key in its command line"
            );
        }
        #[cfg(target_os = "linux")]
        {
            let env_name = match kind {
                EngineKind::Llama => "LLAMA_API_KEY",
                EngineKind::Janas => "JANAS_API_KEY",
                EngineKind::Remote => unreachable!("local key harness only runs local engines"),
            };
            let value = process_env(pid, env_name).expect("launch key environment variable");
            assert!(
                value == launch_key,
                "{kind:?} launch key environment mismatch"
            );
        }

        let loopback_base = format!("http://127.0.0.1:{keyed_port}");
        let lan_base = format!("http://{lan_ip}:{keyed_port}");
        let wrong_key = "not-the-launch-key";
        assert_eq!(
            get_status(&client, &format!("{lan_base}/v1/models"), None).await,
            401,
            "{kind:?} served the LAN without a key"
        );
        assert_eq!(
            get_status(
                &client,
                &format!("{lan_base}/v1/models"),
                Some(wrong_key)
            )
            .await,
            401,
            "{kind:?} accepted a wrong key on the LAN"
        );
        assert_eq!(
            get_status(
                &client,
                &format!("{lan_base}/v1/models"),
                Some(&launch_key)
            )
            .await,
            200,
            "{kind:?} rejected the launch key on the LAN"
        );
        assert_eq!(
            get_status(&client, &format!("{loopback_base}/v1/models"), None).await,
            401,
            "{kind:?} served loopback without a key while keyed"
        );
        assert_eq!(
            get_status(
                &client,
                &format!("{loopback_base}/v1/models"),
                Some(&launch_key)
            )
            .await,
            200,
            "{kind:?} rejected the launch key on loopback"
        );

        let mut renamed = keyed.clone();
        renamed.api_key = renamed_key.clone();
        let reused = supervisor
            .switch(&handle, &renamed, Some(kind))
            .await
            .expect("reuse running engine after saved key rename");
        assert_eq!(
            reused.pid,
            Some(pid),
            "{kind:?} restarted when the saved key was renamed"
        );
        let (active, launch) = supervisor
            .active_connection()
            .await
            .expect("active connection after rename");
        assert_eq!(launch, launch_key, "{kind:?} launch key changed in place");
        assert_eq!(active.pid, pid);

        let config = engines::active_chat_config(&renamed, &active, &launch);
        assert_eq!(config.api_key, launch_key, "{kind:?} chat config key");
        assert_eq!(config.host, "127.0.0.1");
        assert_eq!(config.port, keyed_port);
        let model_name = config.model_display_name().expect("chat model name");
        let config_key = config.api_key.trim();
        let config_base = format!("http://{}:{}", config.connect_host(), config.port);
        let (status, body) = chat_status(
            &client,
            &config_base,
            (!config_key.is_empty()).then_some(config_key),
            &model_name,
        )
        .await;
        assert_eq!(
            status, 200,
            "{kind:?} chat with launch key failed after saved key rename: {body}"
        );
        let (status, _) = chat_status(
            &client,
            &loopback_base,
            Some(&renamed_key),
            &model_name,
        )
        .await;
        assert_eq!(
            status, 401,
            "{kind:?} engine accepted the renamed saved key instead of its launch key"
        );

        let backend = crate::gateway::GatewayBackend::from_active(&active, launch.clone());
        assert_eq!(backend.api_key, launch_key, "{kind:?} gateway backend key");
        assert_eq!(backend.host, active.host);
        assert_eq!(backend.port, active.port);
        let backend_model = backend.model.clone().expect("gateway backend model");
        let backend_base = format!("http://{}:{}", backend.host, backend.port);
        let backend_key = backend.api_key.trim();
        let (status, body) = chat_status(
            &client,
            &backend_base,
            (!backend_key.is_empty()).then_some(backend_key),
            &backend_model,
        )
        .await;
        assert_eq!(
            status, 200,
            "{kind:?} gateway upstream request failed after saved key rename: {body}"
        );
        let (status, _) = chat_status(
            &client,
            &backend_base,
            Some(&renamed_key),
            &backend_model,
        )
        .await;
        assert_eq!(
            status, 401,
            "{kind:?} gateway backend upstream accepted the renamed saved key"
        );

        supervisor
            .switch(&handle, &renamed, None)
            .await
            .expect("stop keyed engine");
        cleanup.pid.store(0, Ordering::SeqCst);
    }

    let captured = logs.lock().expect("log capture lock");
    for key in &keys {
        assert!(
            !captured.iter().any(|(_, line)| line.contains(key)),
            "engine logs exposed a Local API key"
        );
    }
    drop(captured);
    drop(cleanup);
}

/// Manual live check of Auto-Tune on a real MoE GGUF.
///
/// It runs the real `auto_tune_for_model` command against a temporary
/// SettingsStore (the user's settings.json is never touched), then launches
/// the managed llama-server through the real supervisor and checks that the
/// child process received `--cpu-moe` and `--threads <physical P-cores>`.
///
/// Run with:
/// `MIKROTITAN_REAL_MOE_GGUF=/path/moe.gguf cargo test --manifest-path src-tauri/Cargo.toml \
///     auto_tune_real_moe_model_uses_cpu_moe_and_p_core_threads -- --ignored --nocapture`
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "runs Auto-Tune and real llama-server against a local MoE GGUF"]
async fn auto_tune_real_moe_model_uses_cpu_moe_and_p_core_threads() {
    let home = PathBuf::from(std::env::var_os("HOME").expect("HOME is set"));
    let data_dir = std::env::var_os("MIKROTITAN_REAL_DATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join(".local/share/dev.mikrotitan.studio"));
    let source_bin = std::env::var_os("MIKROTITAN_REAL_BIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| data_dir.join("bin"));
    assert!(
        source_bin.join("llama-server").is_file(),
        "missing llama-server in {}",
        source_bin.display()
    );
    let gguf = std::env::var_os("MIKROTITAN_REAL_MOE_GGUF")
        .map(PathBuf::from)
        .or_else(|| {
            let path = data_dir.join(
                "models/AtomicChat/LFM2.5-24B-A2B-Uncensored-GGUF/LFM2.5-24B-A2B-Uncensored-AD-Q4_K_M.gguf",
            );
            path.is_file().then_some(path)
        })
        .expect("no MoE GGUF: set MIKROTITAN_REAL_MOE_GGUF");
    assert!(gguf.is_file(), "missing MoE GGUF at {}", gguf.display());

    let root = std::env::temp_dir().join(format!(
        "mikrotitan-live-auto-tune-{}",
        uuid::Uuid::new_v4()
    ));
    fs::create_dir_all(&root).expect("create live auto-tune test root");
    let cleanup = Cleanup {
        root: root.clone(),
        pid: Arc::new(AtomicU32::new(0)),
    };

    // A temporary settings store keeps the live check away from the user's
    // real settings.json and model profiles.
    let store = Arc::new(
        SettingsStore::load(root.join("config"), root.join("data"), None)
            .expect("load temporary settings store"),
    );
    let mut initial = store.get();
    initial.host = "127.0.0.1".into();
    initial.llama_model_path = gguf.to_string_lossy().to_string();
    initial.llama_port = free_port();
    initial.llama_ctx_size = 16_384;
    initial.llama_flash_attn = "auto".into();
    initial.llama_direct_cpu_moe = false;
    initial.llama_cpu_threads = 0;
    initial.llama_mtp_mode = "off".into();
    initial.llama_mtp_path.clear();
    initial.llama_draft_path.clear();
    initial.llama_mmproj_path.clear();
    initial.llama_loras.clear();
    initial.llama_extra_args.clear();
    store.save(initial).expect("save temporary settings");

    let staged_bin = stage_real_bin_dir(&source_bin, &root);
    set_test_bin_dir(staged_bin);

    let app = mock_app();
    let handle = app.handle().clone();
    app.manage(store.clone());

    let result = crate::fit::auto_tune_for_model(
        app.state::<Arc<SettingsStore>>(),
        Some(gguf.to_string_lossy().to_string()),
    )
    .await
    .expect("auto-tune the real MoE model");
    println!("Auto-Tune notice: {}", result.notice);
    println!(
        "Auto-Tune values: direct_cpu_moe={} llama_cpu_threads={} llama_ctx_size={} llama_flash_attn={} llama_gpu_layers={}",
        result.settings.llama_direct_cpu_moe,
        result.settings.llama_cpu_threads,
        result.settings.llama_ctx_size,
        result.settings.llama_flash_attn,
        result.settings.llama_gpu_layers,
    );
    let expected_cores = crate::system::physical_performance_cores();
    assert!(
        result.settings.llama_direct_cpu_moe,
        "Auto-Tune did not enable Direct CPU MoE: {}",
        result.notice
    );
    assert_eq!(
        result.settings.llama_cpu_threads, expected_cores,
        "Auto-Tune did not set --threads to the physical P-cores"
    );
    assert!(
        result.notice.contains("experts"),
        "notice does not name the experts: {}",
        result.notice
    );
    assert!(
        result.notice.contains("physical P-cores"),
        "notice does not name the physical P-cores: {}",
        result.notice
    );
    assert!(!result.requires_engine_switch);

    let logs = Arc::new(Mutex::new(Vec::<(String, String)>::new()));
    let logs_for_listener = logs.clone();
    let _log_listener = app.listen("engine://log", move |event| {
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(event.payload()) {
            let stream = value
                .get("stream")
                .and_then(|value| value.as_str())
                .unwrap_or("unknown");
            let line = value
                .get("line")
                .and_then(|value| value.as_str())
                .unwrap_or_default();
            logs_for_listener
                .lock()
                .expect("log capture lock")
                .push((stream.to_string(), line.to_string()));
        }
    });

    let manager = Arc::new(EngineManager::new(free_port()));
    app.manage(manager.clone());
    let supervisor = Arc::new(EngineSupervisor::<MockRuntime>::new_mock(manager));
    app.manage(supervisor.clone());

    let mut launch_settings = store.get();
    launch_settings.llama_port = free_port();
    launch_settings.host = "127.0.0.1".into();
    let snapshot = match supervisor
        .switch(&handle, &launch_settings, Some(EngineKind::Llama))
        .await
    {
        Ok(snapshot) => snapshot,
        Err(err) => panic!(
            "llama-server failed to start with the Auto-Tune settings: {err}; logs: {:?}",
            log_tail(&logs)
        ),
    };
    if let Some(pid) = snapshot.pid {
        cleanup.pid.store(pid, Ordering::SeqCst);
    }
    let ready = wait_until_ready_real(&supervisor, EngineKind::Llama, &logs).await;
    let pid = ready.pid.expect("ready llama-server pid");
    cleanup.pid.store(pid, Ordering::SeqCst);
    println!("llama-server pid {pid} is ready");

    let args = process_args(pid).expect("read llama-server /proc/<pid>/cmdline");
    println!("llama-server args: {}", args.join(" "));
    assert!(
        args.iter().any(|arg| arg == "--cpu-moe"),
        "llama-server started without --cpu-moe: {}",
        args.join(" ")
    );
    assert!(
        follows(&args, "--threads", &expected_cores.to_string()),
        "llama-server started without --threads {expected_cores}: {}",
        args.join(" ")
    );
    let hardware = crate::fit::hardware_profile();
    let vram_budget = if hardware.vram_free_bytes > 0 {
        hardware.vram_free_bytes
    } else {
        hardware.vram_total_bytes
    };
    if vram_budget < 2048 * 1024 * 1024 {
        // The adapter must drop the 2 GiB GPU cache when the GPU cannot hold
        // it; llama-server otherwise loses the Vulkan device at load.
        assert!(
            !args
                .iter()
                .any(|arg| arg == "--moe-cache-mib" || arg == "--moe-cache-cpu-share"),
            "low-VRAM GPU kept the 2 GiB MoE cache flags: {}",
            args.join(" ")
        );
    } else {
        assert!(
            follows(&args, "--moe-cache-mib", "2048"),
            "llama-server started without the MoE cache: {}",
            args.join(" ")
        );
        assert!(
            follows(&args, "--moe-cache-cpu-share", "1.0"),
            "llama-server started without the MoE CPU share: {}",
            args.join(" ")
        );
    }

    let interesting: Vec<String> = logs
        .lock()
        .expect("log capture lock")
        .iter()
        .map(|(_, line)| line.clone())
        .filter(|line| {
            let lower = line.to_ascii_lowercase();
            lower.contains("moe")
                || lower.contains("expert")
                || lower.contains("thread")
                || lower.contains("offload")
                || lower.contains("cpu")
        })
        .take(30)
        .collect();
    println!("llama-server MoE/thread logs:\n{}", interesting.join("\n"));

    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(120))
        .no_proxy()
        .build()
        .expect("build live auto-tune HTTP client");
    let active = supervisor.active_info().await.expect("active llama info");
    let model_name = launch_settings
        .model_display_name()
        .unwrap_or_else(|| "local".into());
    let (status, body) = chat_status(
        &client,
        &format!("http://{}:{}", active.host, active.port),
        None,
        &model_name,
    )
    .await;
    println!("chat status {status}: {body}");
    assert_eq!(status, 200, "llama-server did not answer a chat request: {body}");

    supervisor
        .switch(&handle, &launch_settings, None)
        .await
        .expect("stop live llama-server");
    cleanup.pid.store(0, Ordering::SeqCst);

    // The same Auto-Tune settings with an explicit CPU-only layer count must
    // start too: `--device none` conflicts with the MoE GPU cache, so the
    // adapter has to drop the cache flags while keeping --cpu-moe and
    // --threads.
    let mut pinned = launch_settings.clone();
    pinned.llama_gpu_layers = 0;
    pinned.llama_port = free_port();
    let snapshot = match supervisor
        .switch(&handle, &pinned, Some(EngineKind::Llama))
        .await
    {
        Ok(snapshot) => snapshot,
        Err(err) => panic!(
            "CPU-pinned llama-server failed to start with Direct CPU MoE: {err}; logs: {:?}",
            log_tail(&logs)
        ),
    };
    if let Some(pid) = snapshot.pid {
        cleanup.pid.store(pid, Ordering::SeqCst);
    }
    let ready = wait_until_ready_real(&supervisor, EngineKind::Llama, &logs).await;
    let pid = ready.pid.expect("ready CPU-pinned llama-server pid");
    cleanup.pid.store(pid, Ordering::SeqCst);
    let args = process_args(pid).expect("read CPU-pinned llama-server cmdline");
    println!("CPU-pinned llama-server args: {}", args.join(" "));
    assert!(
        follows(&args, "--device", "none"),
        "CPU-only launch was not pinned with --device none: {}",
        args.join(" ")
    );
    assert!(args.iter().any(|arg| arg == "--cpu-moe"), "{}", args.join(" "));
    assert!(
        follows(&args, "--threads", &expected_cores.to_string()),
        "CPU-only launch lost --threads {expected_cores}: {}",
        args.join(" ")
    );
    assert!(
        !args
            .iter()
            .any(|arg| arg == "--moe-cache-mib" || arg == "--moe-cache-cpu-share"),
        "CPU-pinned launch kept the GPU-only MoE cache flags: {}",
        args.join(" ")
    );
    let active = supervisor.active_info().await.expect("active CPU-pinned info");
    println!("CPU-pinned adapter warning: {:?}", active.warning);
    let (status, body) = chat_status(
        &client,
        &format!("http://{}:{}", active.host, active.port),
        None,
        &model_name,
    )
    .await;
    println!("CPU-pinned chat status {status}: {body}");
    assert_eq!(
        status, 200,
        "CPU-pinned llama-server did not answer a chat request: {body}"
    );

    supervisor
        .switch(&handle, &pinned, None)
        .await
        .expect("stop CPU-pinned llama-server");
    cleanup.pid.store(0, Ordering::SeqCst);
    drop(cleanup);
}

fn real_lan_ipv4() -> Option<Ipv4Addr> {
    if let Some(ip) = std::env::var_os("MIKROTITAN_REAL_LAN_IP")
        .and_then(|value| value.to_string_lossy().parse::<Ipv4Addr>().ok())
    {
        return Some(ip);
    }
    let socket = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).ok()?;
    socket.connect("8.8.8.8:80").ok()?;
    match socket.local_addr().ok()?.ip() {
        IpAddr::V4(ip) if !ip.is_loopback() && !ip.is_unspecified() => Some(ip),
        _ => None,
    }
}

fn stage_real_bin_dir(source: &Path, root: &Path) -> PathBuf {
    let staged = root.join("bin");
    fs::create_dir_all(&staged).expect("create staged bin dir");
    for entry in fs::read_dir(source).expect("read real engine bin dir") {
        let entry = entry.expect("staged bin entry");
        let name = entry.file_name();
        let name_text = name.to_string_lossy();
        if matches!(name_text.as_ref(), ".runtime" | ".staging" | ".rollback") {
            continue;
        }
        let target = entry.path();
        let link = staged.join(&name);
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&target, &link).expect("link staged engine tool");
        }
        #[cfg(not(unix))]
        {
            if target.is_file() {
                fs::copy(&target, &link).expect("copy staged engine tool");
            }
        }
    }
    staged
}

fn real_engine_base_settings(gguf: &Path, jns: &Path) -> AppSettings {
    let mut settings = AppSettings::default();
    settings.model_path = jns.to_string_lossy().to_string();
    settings.llama_model_path = gguf.to_string_lossy().to_string();
    settings.host = "127.0.0.1".into();
    settings.ctx_size = 2048;
    settings.llama_ctx_size = 2048;
    settings.mtp_mode = "off".into();
    settings.mtp_path.clear();
    settings.draft_path.clear();
    settings.llama_mtp_mode = "off".into();
    settings.llama_mtp_path.clear();
    settings.llama_draft_path.clear();
    settings.llama_mmproj_path.clear();
    settings.llama_loras.clear();
    settings.llama_gpu_layers = 0;
    settings.llama_flash_attn = "auto".into();
    settings.llama_kv_cache_k = "f16".into();
    settings.llama_kv_cache_v = "f16".into();
    settings.llama_direct_cpu_moe = false;
    settings.launch_env.clear();
    settings
}

fn engine_port(kind: EngineKind, settings: &AppSettings) -> u16 {
    match kind {
        EngineKind::Llama => settings.llama_port,
        EngineKind::Janas => settings.port,
        EngineKind::Remote => 0,
    }
}

fn log_tail(logs: &Arc<Mutex<Vec<(String, String)>>>) -> Vec<String> {
    logs.lock()
        .map(|guard| {
            guard
                .iter()
                .rev()
                .take(20)
                .map(|(_, line)| line.clone())
                .collect::<Vec<_>>()
        })
        .unwrap_or_default()
}

async fn wait_until_ready_real(
    supervisor: &EngineSupervisor<MockRuntime>,
    kind: EngineKind,
    logs: &Arc<Mutex<Vec<(String, String)>>>,
) -> EngineSnapshot {
    let deadline = Instant::now() + Duration::from_secs(180);
    loop {
        let snapshot = supervisor.snapshot().await;
        if snapshot.status == EngineStatus::Ready {
            return snapshot;
        }
        if snapshot.status == EngineStatus::Disconnected {
            panic!(
                "{kind:?} failed before ready: {}; logs: {:?}",
                snapshot.detail,
                log_tail(logs)
            );
        }
        if Instant::now() >= deadline {
            panic!(
                "{kind:?} timed out before ready: {snapshot:?}; logs: {:?}",
                log_tail(logs)
            );
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

fn process_args(pid: u32) -> Option<Vec<String>> {
    #[cfg(target_os = "linux")]
    {
        let raw = fs::read(format!("/proc/{pid}/cmdline")).ok()?;
        Some(
            raw.split(|byte| *byte == 0)
                .filter(|part| !part.is_empty())
                .map(|part| String::from_utf8_lossy(part).to_string())
                .collect(),
        )
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        None
    }
}

fn process_env(pid: u32, name: &str) -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        let raw = fs::read(format!("/proc/{pid}/environ")).ok()?;
        raw.split(|byte| *byte == 0).find_map(|entry| {
            let entry = String::from_utf8_lossy(entry);
            let (key, value) = entry.split_once('=')?;
            (key == name).then(|| value.to_string())
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (pid, name);
        None
    }
}

fn follows(args: &[String], flag: &str, value: &str) -> bool {
    args.windows(2)
        .any(|pair| pair[0] == flag && pair[1] == value)
}

async fn get_status(client: &reqwest::Client, url: &str, bearer: Option<&str>) -> u16 {
    let mut request = client.get(url);
    if let Some(key) = bearer {
        request = request.bearer_auth(key);
    }
    request
        .send()
        .await
        .expect("real engine GET request")
        .status()
        .as_u16()
}

async fn chat_status(
    client: &reqwest::Client,
    base: &str,
    bearer: Option<&str>,
    model: &str,
) -> (u16, String) {
    let mut request = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": model,
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "max_tokens": 8,
            "temperature": 0,
            "stream": false
        }));
    if let Some(key) = bearer {
        request = request.bearer_auth(key);
    }
    let response = request
        .send()
        .await
        .expect("real engine completion request");
    let status = response.status().as_u16();
    let body = response.text().await.unwrap_or_default();
    (status, body)
}

fn set_executable(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o755))
            .expect("make fake server executable");
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

fn free_port() -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind ephemeral port");
    listener.local_addr().expect("ephemeral address").port()
}

pub(crate) fn build_fake_server(bin: &Path) -> PathBuf {
    let output = bin.join("llama-server");
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("harness")
        .join("fake_llama_server.rs");
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    let status = Command::new(rustc)
        .arg("--edition=2021")
        .arg("-O")
        .arg(&source)
        .arg("-o")
        .arg(&output)
        .status()
        .expect("run rustc for fake llama-server");
    assert!(status.success(), "fake llama-server did not compile");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&output, fs::Permissions::from_mode(0o755))
            .expect("make fake llama-server executable");
    }
    output
}

async fn wait_until_ready(
    supervisor: &EngineSupervisor<MockRuntime>,
) -> EngineSnapshot {
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        let snapshot = supervisor.snapshot().await;
        if snapshot.status == EngineStatus::Ready {
            return snapshot;
        }
        if snapshot.status == EngineStatus::Disconnected {
            panic!("engine failed before becoming ready: {}", snapshot.detail);
        }
        if Instant::now() >= deadline {
            panic!("timed out waiting for engine readiness: {snapshot:?}");
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

async fn wait_for_log(logs: &Arc<Mutex<Vec<(String, String)>>>, needle: &str) {
    let deadline = Instant::now() + Duration::from_secs(8);
    loop {
        let found = logs
            .lock()
            .expect("log capture lock")
            .iter()
            .any(|(_, line)| line.contains(needle));
        if found {
            return;
        }
        if Instant::now() >= deadline {
            panic!(
                "timed out waiting for log containing {needle:?}; captured: {:?}",
                logs.lock().expect("log capture lock")
            );
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

async fn wait_for_telemetry(telemetry: &Arc<Mutex<Vec<(u64, u64, f64)>>>) {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let found = telemetry
            .lock()
            .expect("telemetry capture lock")
            .iter()
            .any(|(completion, prompt, kv)| {
                *completion == 42 && *prompt == 7 && (*kv - 0.25).abs() < 0.001
            });
        if found {
            return;
        }
        if Instant::now() >= deadline {
            panic!(
                "timed out waiting for telemetry; captured: {:?}",
                telemetry.lock().expect("telemetry capture lock")
            );
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

struct Cleanup {
    root: PathBuf,
    pid: Arc<AtomicU32>,
}

impl Drop for Cleanup {
    fn drop(&mut self) {
        let pid = self.pid.load(Ordering::SeqCst);
        if pid > 1 {
            engines::signal_group(pid, libc::SIGTERM);
            for _ in 0..20 {
                if !engines::pid_alive(pid) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            if engines::pid_alive(pid) {
                engines::signal_group(pid, libc::SIGKILL);
            }
        }
        let _ = fs::remove_dir_all(&self.root);
    }
}
