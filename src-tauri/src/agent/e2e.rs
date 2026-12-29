//! Headless end-to-end coverage for Agent Mode.
//!
//! These tests drive the real loop in `agent.rs` against a fake
//! OpenAI-compatible server over loopback TCP. No webview, no model download
//! and no Tauri runtime are involved: approvals come from a driver thread and
//! progress is captured through `AgentEvents`.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::AtomicUsize;
use std::sync::mpsc;
use std::thread::{self, JoinHandle};

use serde_json::{json, Value};

use super::*;

// ---------------------------------------------------------------------------
// Fake OpenAI-compatible engine
// ---------------------------------------------------------------------------

struct FakeEngine {
    base_url: String,
    requests: Arc<Mutex<Vec<Value>>>,
    heads: Arc<Mutex<Vec<String>>>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl FakeEngine {
    fn start(responder: impl Fn(&Value) -> String + Send + Sync + 'static) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind fake engine");
        let address = listener.local_addr().expect("fake engine address");
        listener
            .set_nonblocking(true)
            .expect("nonblocking fake engine");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let heads = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let responder = Arc::new(responder);
        let captured = requests.clone();
        let captured_heads = heads.clone();
        let flag = stop.clone();
        let handle = thread::spawn(move || {
            while !flag.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let response = match read_json_request(&mut stream) {
                            Some((head, request)) => {
                                let body = responder(&request);
                                if let Ok(mut guard) = captured.lock() {
                                    guard.push(request);
                                }
                                if let Ok(mut guard) = captured_heads.lock() {
                                    guard.push(head);
                                }
                                body
                            }
                            None => json!({ "error": "bad request" }).to_string(),
                        };
                        write_response(&mut stream, &response);
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        Self {
            base_url: format!("http://{address}"),
            requests,
            heads,
            stop,
            handle: Some(handle),
        }
    }

    fn base_url(&self) -> String {
        self.base_url.clone()
    }

    fn requests(&self) -> Vec<Value> {
        self.requests
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }

    fn heads(&self) -> Vec<String> {
        self.heads
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }
}

impl Drop for FakeEngine {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn read_json_request(stream: &mut std::net::TcpStream) -> Option<(String, Value)> {
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .ok()?;
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        let read = stream.read(&mut chunk).ok()?;
        if read == 0 {
            return None;
        }
        buffer.extend_from_slice(&chunk[..read]);
        let header_end = find_bytes(&buffer, b"\r\n\r\n")?;
        let head = String::from_utf8_lossy(&buffer[..header_end]);
        let length = head
            .lines()
            .find_map(|line| {
                let (key, value) = line.split_once(':')?;
                if key.eq_ignore_ascii_case("content-length") {
                    value.trim().parse::<usize>().ok()
                } else {
                    None
                }
            })
            .unwrap_or(0);
        let body_start = header_end + 4;
        if buffer.len() >= body_start + length {
            let body = serde_json::from_slice(&buffer[body_start..body_start + length]).ok()?;
            return Some((head.to_string(), body));
        }
    }
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn write_response(stream: &mut std::net::TcpStream, body: &str) {
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

fn sse(chunks: &[Value]) -> String {
    let mut body = String::new();
    for chunk in chunks {
        body.push_str(&format!("data: {chunk}\n\n"));
    }
    body.push_str("data: [DONE]\n\n");
    body
}

fn sse_tool(name: &str, arguments: &str, id: &str) -> String {
    sse(&[
        json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":id,"type":"function","function":{"name":name,"arguments":arguments}}]}}]}),
        json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}),
    ])
}

fn sse_text(text: &str) -> String {
    sse(&[
        json!({"choices":[{"delta":{"content":text}}]}),
        json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
    ])
}

/// Number of `[PINNED WORKSPACE STATE]` blocks in a captured chat request.
/// Compaction keeps the block in the leading system prompt, so count markers
/// rather than messages.
fn pinned_blocks_in(request: &Value) -> usize {
    request
        .get("messages")
        .and_then(Value::as_array)
        .map(|messages| {
            messages
                .iter()
                .filter_map(|message| message.get("content").and_then(Value::as_str))
                .map(|content| content.matches("[PINNED WORKSPACE STATE]").count())
                .sum()
        })
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

fn workspace(label: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "janas-agent-e2e-{label}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).expect("create workspace");
    root
}

fn request_with(workspace: &Path, policy: ApprovalPolicy) -> AgentRequest {
    AgentRequest {
        run_id: format!("e2e-{}", std::process::id()),
        conversation_id: "e2e".into(),
        goal: "Inspect the workspace and report what you find.".into(),
        history: Vec::new(),
        system_prompt: None,
        temperature: 0.0,
        top_p: 1.0,
        top_k: None,
        min_p: None,
        repeat_penalty: None,
        thinking: Some(false),
        max_tokens: Some(256),
        max_iterations: 6,
        runtime_budget_secs: 0,
        token_budget: 0,
        approval_policy: policy,
        workspace_root: workspace.to_string_lossy().to_string(),
        planning_step: false,
        auto_compact: false,
        compaction_threshold: 0.75,
        web_search: false,
        verify_command: String::new(),
        mcp_servers: Vec::new(),
        rag_collections: Vec::new(),
        rag_top_k: None,
        rag_max_tokens: None,
        unattended: false,
        max_new_files_per_run: None,
        max_mutations_per_run: None,
        shell_new_file_spike_limit: None,
        strict_read_before_edit: None,
        post_edit_syntax_check: None,
    }
}

fn execute_headless(
    request: AgentRequest,
    base_url: String,
    context_window: usize,
    control: Arc<RunControl>,
    events: AgentEvents,
    journal: &RunJournal,
) -> Result<AgentFinish, AgentFailure> {
    execute_headless_with_recorder(
        request,
        base_url,
        context_window,
        control,
        events,
        journal,
        None,
    )
}

fn execute_headless_remote(
    request: AgentRequest,
    base_url: String,
    api_key: &str,
    context_window: usize,
    control: Arc<RunControl>,
    events: AgentEvents,
    journal: &RunJournal,
) -> Result<AgentFinish, AgentFailure> {
    execute_headless_with_mode(
        request,
        base_url,
        api_key.to_string(),
        "remote-model".into(),
        context_window,
        true,
        control,
        events,
        journal,
        None,
    )
}

fn execute_headless_with_recorder(
    request: AgentRequest,
    base_url: String,
    context_window: usize,
    control: Arc<RunControl>,
    events: AgentEvents,
    journal: &RunJournal,
    recorder: Option<Arc<RunRecorder>>,
) -> Result<AgentFinish, AgentFailure> {
    execute_headless_with_mode(
        request,
        base_url,
        String::new(),
        "fake-model".into(),
        context_window,
        false,
        control,
        events,
        journal,
        recorder,
    )
}

fn execute_headless_with_mode(
    request: AgentRequest,
    base_url: String,
    api_key: String,
    model: String,
    context_window: usize,
    remote: bool,
    control: Arc<RunControl>,
    events: AgentEvents,
    journal: &RunJournal,
    recorder: Option<Arc<RunRecorder>>,
) -> Result<AgentFinish, AgentFailure> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime");
    let http = reqwest::Client::new();
    let config = AgentRuntimeConfig {
        base_url,
        api_key,
        model,
        context_window,
        remote,
        custom_headers: Vec::new(),
        tls_insecure_skip_verify: false,
        sandbox: SandboxMode::Off,
        max_new_files_per_run: 25,
        max_mutations_per_run: 60,
        shell_new_file_spike_limit: 30,
        strict_read_before_edit: true,
        post_edit_syntax_check: true,
    };
    runtime.block_on(async {
        let context = RunContext {
            events: &events,
            control: control.as_ref(),
            journal,
            http: &http,
            config: &config,
            request: &request,
            run_id: &request.run_id,
            conversation_id: &request.conversation_id,
            recorder,
            knowledge: None,
            symbols: None,
            knowledge_sources: Default::default(),
            run_state: PinnedRunState::default(),
            guards: AgentGuards::default(),
            subagent_trace: Mutex::new(None),
        };
        execute(&context).await
    })
}

/// Stops a helper thread when the test ends.
struct Driver {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Drop for Driver {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Plays the user: approves every approval card exactly once.
fn approve_when_requested(events: AgentEvents, control: Arc<RunControl>) -> Driver {
    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    let handle = thread::spawn(move || {
        let mut approved = HashSet::new();
        while !flag.load(Ordering::SeqCst) {
            for event in events.captured() {
                if event.name != "agent:approval_needed" {
                    continue;
                }
                let Some(step_id) = event.payload.get("step_id").and_then(Value::as_str) else {
                    continue;
                };
                if approved.insert(step_id.to_string()) {
                    let _ = control.resolve(step_id, Resolution::Approved);
                }
            }
            thread::sleep(Duration::from_millis(10));
        }
    });
    Driver {
        stop,
        handle: Some(handle),
    }
}

/// Plays the user: hits Abort as soon as the approval card appears.
fn abort_when_requested(events: AgentEvents, control: Arc<RunControl>) -> Driver {
    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    let handle = thread::spawn(move || {
        while !flag.load(Ordering::SeqCst) {
            if events
                .captured()
                .iter()
                .any(|event| event.name == "agent:approval_needed")
            {
                control.cancel();
                return;
            }
            thread::sleep(Duration::from_millis(10));
        }
    });
    Driver {
        stop,
        handle: Some(handle),
    }
}

// ---------------------------------------------------------------------------
// Scenarios
// ---------------------------------------------------------------------------

#[test]
fn read_only_calls_skip_approval_and_duplicates_are_blocked() {
    let root = workspace("approval");
    std::fs::write(root.join("note.txt"), "hello agent\n").expect("write note");

    let turns = Arc::new(AtomicUsize::new(0));
    let engine_turns = turns.clone();
    let engine = FakeEngine::start(move |request| {
        assert_eq!(
            request.get("stream").and_then(Value::as_bool),
            Some(true),
            "agent turns must stream"
        );
        match engine_turns.fetch_add(1, Ordering::SeqCst) {
            0 => sse_tool("read_file", r#"{"path":"note.txt"}"#, "call_1"),
            1 => sse_tool("read_file", r#"{"path":"note.txt"}"#, "call_2"),
            2 => sse_tool("read_file", r#"{"path":"note.txt"}"#, "call_3"),
            _ => sse_text("The note says hello agent."),
        }
    });

    let control = Arc::new(RunControl::default());
    let events = AgentEvents::capture();
    let _approvals = approve_when_requested(events.clone(), control.clone());
    let journal = RunJournal::default();

    let mut request = request_with(&root, ApprovalPolicy::All);
    request.max_iterations = 5;
    let finish = execute_headless(
        request,
        engine.base_url(),
        16_384,
        control,
        events.clone(),
        &journal,
    )
    .expect("agent run should finish");

    assert_eq!(finish.status, "completed");
    assert!(finish.final_content.contains("hello agent"));

    let captured = events.captured();
    let approvals: Vec<_> = captured
        .iter()
        .filter(|event| event.name == "agent:approval_needed")
        .collect();
    assert!(
        approvals.is_empty(),
        "read-only tools are blanket-approved even under the strict policy"
    );

    assert_eq!(
        captured
            .iter()
            .filter(|event| event.name == "agent:tool_start")
            .count(),
        3,
        "the second call runs, the third is announced but blocked"
    );

    let results: Vec<_> = captured
        .iter()
        .filter(|event| event.name == "agent:tool_result")
        .collect();
    assert_eq!(results.len(), 3);
    assert!(results.iter().any(|event| {
        event.payload["ok"] == true
            && event.payload["output"]
                .as_str()
                .unwrap_or_default()
                .contains("hello agent")
    }));
    assert!(results.iter().any(|event| {
        event.payload["ok"] == true
            && event.payload["output"]
                .as_str()
                .unwrap_or_default()
                .contains("second identical")
    }));
    assert!(results.iter().any(|event| {
        event.payload["blocked"] == true
            && event.payload["output"]
                .as_str()
                .unwrap_or_default()
                .contains("third identical call")
    }));
    assert_eq!(
        engine.requests().len(),
        4,
        "read, repeated read, blocked third call and final answer"
    );
}

#[test]
fn unread_edit_is_rejected_before_approval() {
    let root = workspace("read-before-write");
    std::fs::write(root.join("note.txt"), "before\n").expect("write note");

    let turns = Arc::new(AtomicUsize::new(0));
    let engine_turns = turns.clone();
    let engine = FakeEngine::start(move |_request| {
        match engine_turns.fetch_add(1, Ordering::SeqCst) {
            0 => sse_tool(
                "edit_file",
                r#"{"path":"note.txt","old_text":"before","new_text":"after"}"#,
                "call_1",
            ),
            _ => sse_text("I could not edit note.txt."),
        }
    });

    let control = Arc::new(RunControl::default());
    let events = AgentEvents::capture();
    let _approvals = approve_when_requested(events.clone(), control.clone());
    let journal = RunJournal::default();
    let mut request = request_with(&root, ApprovalPolicy::All);
    request.max_iterations = 4;

    let finish = execute_headless(
        request,
        engine.base_url(),
        16_384,
        control,
        events.clone(),
        &journal,
    )
    .expect("agent run should finish");

    assert_eq!(finish.status, "completed");
    assert_eq!(
        std::fs::read_to_string(root.join("note.txt")).expect("read note"),
        "before\n",
        "the rejected edit must not touch the file"
    );

    let captured = events.captured();
    assert!(
        !captured
            .iter()
            .any(|event| event.name == "agent:approval_needed"),
        "an unread edit must be rejected before an approval card is shown"
    );
    let result = captured
        .iter()
        .find(|event| event.name == "agent:tool_result")
        .expect("blocked edit result");
    let output = result.payload["output"].as_str().unwrap_or_default();
    assert_eq!(result.payload["blocked"], true);
    assert!(output.contains("Read-before-write guardrail"), "{output}");
    assert!(output.contains("read_file"), "{output}");
    assert_eq!(
        engine.requests().len(),
        2,
        "blocked edit and final answer"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn claimed_change_without_a_tool_is_retried_once() {
    let root = workspace("claim");

    let turns = Arc::new(AtomicUsize::new(0));
    let engine_turns = turns.clone();
    let engine = FakeEngine::start(move |_request| {
        match engine_turns.fetch_add(1, Ordering::SeqCst) {
            0 => sse_text("Done. I've written 'after' to note.txt."),
            1 => sse_tool(
                "write_file",
                r#"{"path":"note.txt","content":"after\n"}"#,
                "call_1",
            ),
            _ => sse_text("The file now contains after."),
        }
    });

    let control = Arc::new(RunControl::default());
    let events = AgentEvents::capture();
    let _approvals = approve_when_requested(events.clone(), control.clone());
    let journal = RunJournal::default();
    let mut request = request_with(&root, ApprovalPolicy::All);
    request.max_iterations = 5;

    let finish = execute_headless(
        request,
        engine.base_url(),
        16_384,
        control,
        events.clone(),
        &journal,
    )
    .expect("the forced retry should complete the run");

    assert_eq!(finish.status, "completed");
    assert_eq!(
        std::fs::read_to_string(root.join("note.txt")).expect("read note"),
        "after\n"
    );
    assert!(events.captured().iter().any(|event| {
        event.name == "agent:notice"
            && event.payload["message"]
                .as_str()
                .unwrap_or_default()
                .contains("without calling a tool")
    }));
    assert_eq!(
        engine.requests().len(),
        3,
        "claim, forced tool attempt and final answer"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn invalid_tool_arguments_are_reported_and_repaired() {
    let root = workspace("schema");

    let turns = Arc::new(AtomicUsize::new(0));
    let engine_turns = turns.clone();
    let engine = FakeEngine::start(move |_request| {
        match engine_turns.fetch_add(1, Ordering::SeqCst) {
            // Missing the required `content` field.
            0 => sse_tool("write_file", r#"{"path":"note.txt"}"#, "call_1"),
            1 => sse_tool(
                "write_file",
                r#"{"path":"note.txt","content":"fixed\n"}"#,
                "call_2",
            ),
            _ => sse_text("The file now contains fixed."),
        }
    });

    let control = Arc::new(RunControl::default());
    let events = AgentEvents::capture();
    let _approvals = approve_when_requested(events.clone(), control.clone());
    let journal = RunJournal::default();
    let mut request = request_with(&root, ApprovalPolicy::All);
    request.max_iterations = 5;

    let finish = execute_headless(
        request,
        engine.base_url(),
        16_384,
        control,
        events.clone(),
        &journal,
    )
    .expect("the repaired call should complete the run");

    assert_eq!(finish.status, "completed");
    assert_eq!(
        std::fs::read_to_string(root.join("note.txt")).expect("read note"),
        "fixed\n"
    );
    let captured = events.captured();
    assert!(captured.iter().any(|event| {
        event.name == "agent:tool_result"
            && event.payload["ok"] == false
            && event.payload["output"]
                .as_str()
                .unwrap_or_default()
                .contains("missing the required argument")
    }));
    let approvals = captured
        .iter()
        .filter(|event| event.name == "agent:approval_needed")
        .count();
    assert_eq!(approvals, 1, "invalid arguments must not prompt for approval");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn compaction_runs_a_tool_free_summary_turn() {
    let root = workspace("compaction");
    let big = (1..=400)
        .map(|line| format!("line {line} of the big file"))
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(root.join("big.txt"), big).expect("write big file");

    let turns = Arc::new(AtomicUsize::new(0));
    let engine_turns = turns.clone();
    let engine = FakeEngine::start(move |request| {
        if request.get("stream").and_then(Value::as_bool) == Some(false) {
            assert!(
                request.get("tools").is_none(),
                "the summariser must not receive tool schemas"
            );
            assert_eq!(
                request.pointer("/chat_template_kwargs/enable_thinking"),
                Some(&Value::Bool(false)),
                "the summariser must not spend its budget on reasoning"
            );
            assert!(
                request
                    .get("max_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
                    <= 512
            );
            return json!({"choices":[{"message":{"content":"- inspected big.txt in slices\n- older steps compacted"}}]})
                .to_string();
        }
        match engine_turns.fetch_add(1, Ordering::SeqCst) {
            turn @ 0..=7 => {
                let first = turn * 20 + 1;
                let last = first + 19;
                let arguments =
                    format!(r#"{{"path":"big.txt","start_line":{first},"end_line":{last}}}"#);
                sse_tool("read_file", &arguments, &format!("call_{turn}"))
            }
            _ => sse_text("Compaction kept the run going."),
        }
    });

    let control = Arc::new(RunControl::default());
    let events = AgentEvents::capture();
    let journal = RunJournal::default();
    let mut request = request_with(&root, ApprovalPolicy::Auto);
    request.auto_compact = true;
    request.compaction_threshold = 0.5;
    request.max_iterations = 12;

    let finish = execute_headless(
        request,
        engine.base_url(),
        2_048,
        control,
        events.clone(),
        &journal,
    )
    .expect("agent run should finish");

    assert_eq!(finish.status, "completed");
    assert_eq!(finish.final_content, "Compaction kept the run going.");

    let captured = events.captured();
    let compactions: Vec<_> = captured
        .iter()
        .filter(|event| event.name == "agent:context_compacted")
        .collect();
    assert!(
        !compactions.is_empty(),
        "expected a compaction event; captured {captured:#?}"
    );
    assert!(
        compactions[0].payload["dropped_messages"]
            .as_u64()
            .unwrap_or(0)
            >= 2
    );
    assert!(
        compactions[0].payload["summary"]
            .as_str()
            .unwrap_or_default()
            .contains("compacted")
    );

    let requests = engine.requests();
    // Strict chat templates only accept a system message as the first message,
    // so compaction must fold its state into that one prompt.
    for request in &requests {
        let Some(messages) = request.get("messages").and_then(Value::as_array) else {
            continue;
        };
        assert!(
            messages.iter().enumerate().all(|(index, message)| {
                index == 0
                    || message.get("role").and_then(Value::as_str) != Some("system")
            }),
            "system messages must stay at the front of the conversation: {request:#?}"
        );
    }
    assert!(requests.iter().any(|request| {
        request.get("stream") == Some(&Value::Bool(false)) && request.get("tools").is_none()
    }));

    let summary_requests: Vec<&Value> = requests
        .iter()
        .filter(|request| request.get("stream") == Some(&Value::Bool(false)))
        .collect();
    assert!(
        summary_requests.len() >= 2,
        "expected repeated compactions; captured {} summary turns",
        summary_requests.len()
    );
    let second_summary = summary_requests[1]
        .pointer("/messages/1/content")
        .and_then(Value::as_str)
        .unwrap_or_default();
    assert!(
        second_summary.contains("Previous memory:")
            && second_summary.contains("inspected big.txt in slices"),
        "the second summary must carry the first one forward: {second_summary}"
    );

    // Every summary turn is followed by the chat request that must carry the
    // refreshed pinned block exactly once. A second cycle must replace the
    // block rather than append another copy.
    let mut checked = 0usize;
    let mut after_summary = false;
    for request in &requests {
        if request.get("stream") == Some(&Value::Bool(false)) {
            after_summary = true;
            continue;
        }
        if !after_summary {
            continue;
        }
        assert_eq!(
            pinned_blocks_in(request),
            1,
            "the pinned block must reach the request after a compaction exactly once: {request:#?}"
        );
        let restates_objective = request
            .get("messages")
            .and_then(Value::as_array)
            .map(|messages| {
                messages.iter().any(|message| {
                    message
                        .get("content")
                        .and_then(Value::as_str)
                        .map(|content| {
                            content.contains("[PINNED WORKSPACE STATE]")
                                && content
                                    .contains("Inspect the workspace and report what you find.")
                        })
                        .unwrap_or(false)
                })
            })
            .unwrap_or(false);
        assert!(
            restates_objective,
            "the pinned block must restate the original objective"
        );
        let restates_memory = request
            .get("messages")
            .and_then(Value::as_array)
            .map(|messages| {
                messages.iter().any(|message| {
                    message
                        .get("content")
                        .and_then(Value::as_str)
                        .map(|content| {
                            content.contains("<agent_memory>")
                                && content.contains("older steps compacted")
                        })
                        .unwrap_or(false)
                })
            })
            .unwrap_or(false);
        assert!(
            restates_memory,
            "the compacted memory must reach the post-compaction request"
        );
        checked += 1;
        after_summary = false;
    }
    assert!(
        checked >= 2,
        "expected pinned state after repeated compactions; checked {checked} requests"
    );
}

#[test]
fn file_edits_preview_and_undo() {
    let root = workspace("undo");
    std::fs::write(root.join("note.txt"), "before\n").expect("write note");

    let turns = Arc::new(AtomicUsize::new(0));
    let engine_turns = turns.clone();
    let engine = FakeEngine::start(move |request| {
        assert_eq!(
            request.get("stream").and_then(Value::as_bool),
            Some(true),
            "agent turns must stream"
        );
        match engine_turns.fetch_add(1, Ordering::SeqCst) {
            0 => sse_tool("read_file", r#"{"path":"note.txt"}"#, "call_1"),
            1 => sse_tool(
                "write_file",
                r#"{"path":"note.txt","content":"after\n"}"#,
                "call_2",
            ),
            2 => sse_tool(
                "write_file",
                r#"{"path":"new.txt","content":"created\n"}"#,
                "call_3",
            ),
            _ => sse_text("Wrote both files."),
        }
    });

    let control = Arc::new(RunControl::default());
    let events = AgentEvents::capture();
    let _approvals = approve_when_requested(events.clone(), control.clone());
    let journal = RunJournal::default();

    let mut request = request_with(&root, ApprovalPolicy::All);
    request.max_iterations = 5;
    let finish = execute_headless(
        request,
        engine.base_url(),
        16_384,
        control,
        events.clone(),
        &journal,
    )
    .expect("agent run should finish");
    assert_eq!(finish.status, "completed");
    assert_eq!(
        std::fs::read_to_string(root.join("note.txt")).unwrap(),
        "after\n"
    );
    assert_eq!(
        std::fs::read_to_string(root.join("new.txt")).unwrap(),
        "created\n"
    );

    let captured = events.captured();
    let previews: Vec<&Value> = captured
        .iter()
        .filter(|event| event.name == "agent:approval_needed")
        .filter_map(|event| event.payload.get("preview"))
        .filter(|preview| preview.is_object())
        .collect();
    assert_eq!(previews.len(), 2, "both writes need a diff preview");
    let note = previews
        .iter()
        .find(|preview| preview["path"] == "note.txt")
        .expect("note preview");
    assert!(note["diff"].as_str().unwrap_or_default().contains("-before"));
    assert!(note["diff"].as_str().unwrap_or_default().contains("+after"));
    assert_eq!(note["added"].as_u64(), Some(1));
    assert_eq!(note["removed"].as_u64(), Some(1));
    let created = previews
        .iter()
        .find(|preview| preview["path"] == "new.txt")
        .expect("new file preview");
    assert!(created["diff"]
        .as_str()
        .unwrap_or_default()
        .contains("+created"));
    assert_eq!(created["removed"].as_u64(), Some(0));

    let result = journal.undo_all();
    assert_eq!(result.restored, 1);
    assert_eq!(result.deleted, 1);
    assert!(result.files.is_empty(), "{:?}", result.files);
    assert_eq!(
        std::fs::read_to_string(root.join("note.txt")).unwrap(),
        "before\n"
    );
    assert!(!root.join("new.txt").exists());
}

#[test]
fn shell_command_does_not_attribute_concurrent_user_edits() {
    let root = workspace("shell-race");
    std::fs::write(root.join("builtin.txt"), "before\n").expect("write builtin");
    let checkpoint_root = root.with_extension("checkpoints");
    let _ = std::fs::remove_dir_all(&checkpoint_root);
    let store = Arc::new(CheckpointStore::new(checkpoint_root.clone()));
    let checkpoint = store
        .begin("e2e-shell-race", &root)
        .expect("begin checkpoint");
    let recorder = checkpoint.recorder();

    let turns = Arc::new(AtomicUsize::new(0));
    let engine_turns = turns.clone();
    let engine = FakeEngine::start(move |_request| {
        match engine_turns.fetch_add(1, Ordering::SeqCst) {
            0 => sse_tool("read_file", r#"{"path":"builtin.txt"}"#, "call_1"),
            // The shell step creates agent.txt while the test writes user.txt.
            // Neither path was named by a built-in file tool, so neither may
            // become undoable.
            1 => sse_tool(
                "run_command",
                r#"{"command":"touch started.flag; sleep 1; echo agent > agent.txt"}"#,
                "call_2",
            ),
            2 => sse_tool(
                "write_file",
                r#"{"path":"builtin.txt","content":"after\n"}"#,
                "call_3",
            ),
            _ => sse_text("Finished."),
        }
    });

    let control = Arc::new(RunControl::default());
    let events = AgentEvents::capture();
    let _approvals = approve_when_requested(events.clone(), control.clone());
    let journal = RunJournal::default();
    let mut request = request_with(&root, ApprovalPolicy::All);
    request.max_iterations = 6;

    let user_edit = {
        let root = root.clone();
        thread::spawn(move || {
            for _ in 0..200 {
                if root.join("started.flag").exists() {
                    break;
                }
                thread::sleep(Duration::from_millis(10));
            }
            assert!(
                root.join("started.flag").exists(),
                "the shell command never started"
            );
            std::fs::write(root.join("user.txt"), "user\n").expect("concurrent user edit");
        })
    };

    let finish = execute_headless_with_recorder(
        request,
        engine.base_url(),
        16_384,
        control,
        events.clone(),
        &journal,
        Some(recorder),
    )
    .expect("agent run should finish");
    user_edit.join().expect("user edit thread");

    assert_eq!(finish.status, "completed");
    assert_eq!(
        std::fs::read_to_string(root.join("builtin.txt")).expect("read builtin"),
        "after\n"
    );
    assert_eq!(
        std::fs::read_to_string(root.join("agent.txt")).expect("read agent file"),
        "agent\n"
    );
    assert_eq!(
        std::fs::read_to_string(root.join("user.txt")).expect("read user file"),
        "user\n"
    );

    assert_eq!(
        checkpoint.finish().expect("finish checkpoint"),
        1,
        "only the built-in edit is attributable"
    );
    let state = store.state("e2e-shell-race").expect("checkpoint state");
    let paths: Vec<&str> = state.files.iter().map(|file| file.path.as_str()).collect();
    assert_eq!(paths, vec!["builtin.txt"], "{:?}", state.files);
    assert!(!paths.contains(&"agent.txt"));
    assert!(!paths.contains(&"user.txt"));
    assert!(!paths.contains(&"started.flag"));

    let outcome = store.undo("e2e-shell-race").expect("undo");
    assert_eq!(outcome.restored, 1);
    assert_eq!(
        std::fs::read_to_string(root.join("builtin.txt")).expect("read builtin"),
        "before\n"
    );
    assert_eq!(
        std::fs::read_to_string(root.join("agent.txt")).expect("agent survives undo"),
        "agent\n"
    );
    assert_eq!(
        std::fs::read_to_string(root.join("user.txt")).expect("user survives undo"),
        "user\n"
    );
    assert!(root.join("started.flag").exists(), "shell file survives undo");

    let canonical = std::fs::canonicalize(&root).expect("canonical workspace");
    let approvals: Vec<_> = events
        .captured()
        .into_iter()
        .filter(|event| event.name == "agent:approval_needed")
        .collect();
    assert_eq!(approvals.len(), 2, "shell and built-in edit both prompt");
    for approval in approvals {
        assert_eq!(
            approval.payload["workspace_root"],
            canonical.to_string_lossy().as_ref(),
            "approval cards carry the pinned absolute workspace"
        );
    }

    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::remove_dir_all(&checkpoint_root);
}

#[test]
fn file_edit_allowance_does_not_cover_shell_commands() {
    let root = workspace("allow-edits");

    let turns = Arc::new(AtomicUsize::new(0));
    let engine_turns = turns.clone();
    let engine = FakeEngine::start(move |_request| {
        match engine_turns.fetch_add(1, Ordering::SeqCst) {
            0 => sse_tool(
                "write_file",
                r#"{"path":"note.txt","content":"written\n"}"#,
                "call_1",
            ),
            1 => sse_tool("run_command", r#"{"command":"true"}"#, "call_2"),
            _ => sse_text("Finished."),
        }
    });

    let control = Arc::new(RunControl::default());
    control.allow_file_edits();
    let events = AgentEvents::capture();
    let _approvals = approve_when_requested(events.clone(), control.clone());
    let journal = RunJournal::default();
    let mut request = request_with(&root, ApprovalPolicy::All);
    request.max_iterations = 6;

    let finish = execute_headless(
        request,
        engine.base_url(),
        16_384,
        control,
        events.clone(),
        &journal,
    )
    .expect("agent run should finish");

    assert_eq!(finish.status, "completed");
    assert_eq!(
        std::fs::read_to_string(root.join("note.txt")).expect("read note"),
        "written\n"
    );
    let approvals: Vec<_> = events
        .captured()
        .into_iter()
        .filter(|event| event.name == "agent:approval_needed")
        .collect();
    assert_eq!(approvals.len(), 1, "only the shell command should pause");
    assert_eq!(approvals[0].payload["tool"], "run_command");
    assert_eq!(approvals[0].payload["file_edit"], false);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn verification_gate_blocks_completion_until_the_command_passes() {
    let root = workspace("verify-gate");

    let turns = Arc::new(AtomicUsize::new(0));
    let engine_turns = turns.clone();
    let engine = FakeEngine::start(move |_request| {
        match engine_turns.fetch_add(1, Ordering::SeqCst) {
            0 => sse_tool(
                "write_file",
                r#"{"path":"broken.txt","content":"needs a fix\n"}"#,
                "call_1",
            ),
            1 => sse_text("Done. I wrote broken.txt."),
            2 => sse_tool(
                "write_file",
                r#"{"path":"fixed.txt","content":"ok\n"}"#,
                "call_2",
            ),
            _ => sse_text("Fixed the problem; verification should pass now."),
        }
    });

    let control = Arc::new(RunControl::default());
    let events = AgentEvents::capture();
    let journal = RunJournal::default();
    let mut request = request_with(&root, ApprovalPolicy::Auto);
    request.max_iterations = 8;
    request.verify_command = if cfg!(windows) {
        "if exist fixed.txt (exit 0) else (exit 1)".into()
    } else {
        "test -f fixed.txt".into()
    };

    let finish = execute_headless(
        request,
        engine.base_url(),
        16_384,
        control,
        events.clone(),
        &journal,
    )
    .expect("agent run should finish");

    assert_eq!(finish.status, "completed");
    assert!(finish.final_content.contains("verification should pass"));

    let captured = events.captured();
    let verifications: Vec<&Value> = captured
        .iter()
        .filter(|event| {
            event.name == "agent:tool_start" && event.payload["tool"] == "verify"
        })
        .map(|event| &event.payload)
        .collect();
    assert_eq!(verifications.len(), 2, "verification runs at each finish");
    let results: Vec<&Value> = captured
        .iter()
        .filter(|event| {
            event.name == "agent:tool_result" && event.payload["tool"] == "verify"
        })
        .map(|event| &event.payload)
        .collect();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0]["ok"], false);
    assert_eq!(results[1]["ok"], true);
    assert!(
        engine
            .requests()
            .iter()
            .any(|request| request["messages"]
                .to_string()
                .contains("verification command failed")),
        "the failure must be fed back to the model"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
#[cfg(unix)]
fn irreversible_shell_commands_prompt_even_in_full_auto() {
    let root = workspace("irreversible");
    std::fs::write(root.join("doomed.txt"), "keep me\n").expect("write doomed");

    let turns = Arc::new(AtomicUsize::new(0));
    let engine_turns = turns.clone();
    let engine = FakeEngine::start(move |_request| {
        match engine_turns.fetch_add(1, Ordering::SeqCst) {
            0 => sse_tool(
                "run_command",
                r#"{"command":"rm -rf doomed.txt"}"#,
                "call_1",
            ),
            _ => sse_text("Removed the file."),
        }
    });

    let control = Arc::new(RunControl::default());
    let events = AgentEvents::capture();
    let _approvals = approve_when_requested(events.clone(), control.clone());
    let journal = RunJournal::default();
    let mut request = request_with(&root, ApprovalPolicy::Auto);
    request.max_iterations = 4;

    let finish = execute_headless(
        request,
        engine.base_url(),
        16_384,
        control,
        events.clone(),
        &journal,
    )
    .expect("agent run should finish");

    assert_eq!(finish.status, "completed");
    let captured = events.captured();
    let approvals: Vec<&Value> = captured
        .iter()
        .filter(|event| event.name == "agent:approval_needed")
        .map(|event| &event.payload)
        .collect();
    assert_eq!(approvals.len(), 1, "Full auto must still stop here");
    assert_eq!(approvals[0]["risk"], "irreversible");
    assert!(approvals[0]["reason"]
        .as_str()
        .unwrap_or_default()
        .contains("Always confirm"));
    assert!(!root.join("doomed.txt").exists());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn sensitive_files_prompt_and_their_output_is_redacted() {
    let root = workspace("sensitive");
    std::fs::write(root.join(".env"), "API_KEY=sk-testsecret1234567890\nSAFE=yes\n")
        .expect("write env");

    let turns = Arc::new(AtomicUsize::new(0));
    let engine_turns = turns.clone();
    let engine = FakeEngine::start(move |_request| {
        match engine_turns.fetch_add(1, Ordering::SeqCst) {
            0 => sse_tool("read_file", r#"{"path":".env"}"#, "call_1"),
            _ => sse_text("Read the environment file."),
        }
    });

    let control = Arc::new(RunControl::default());
    let events = AgentEvents::capture();
    let _approvals = approve_when_requested(events.clone(), control.clone());
    let journal = RunJournal::default();
    let mut request = request_with(&root, ApprovalPolicy::Auto);
    request.max_iterations = 4;

    let finish = execute_headless(
        request,
        engine.base_url(),
        16_384,
        control,
        events.clone(),
        &journal,
    )
    .expect("agent run should finish");

    assert_eq!(finish.status, "completed");
    let captured = events.captured();
    let approvals: Vec<&Value> = captured
        .iter()
        .filter(|event| event.name == "agent:approval_needed")
        .map(|event| &event.payload)
        .collect();
    assert_eq!(approvals.len(), 1, "a sensitive read must always ask");
    assert!(approvals[0]["reason"]
        .as_str()
        .unwrap_or_default()
        .contains("Sensitive path guard"));
    let result = captured
        .iter()
        .find(|event| {
            event.name == "agent:tool_result" && event.payload["tool"] == "read_file"
        })
        .expect("read result");
    let output = result.payload["output"].as_str().unwrap_or_default();
    assert!(output.contains("[REDACTED]"), "{output}");
    assert!(!output.contains("sk-testsecret1234567890"), "{output}");
    assert!(
        !engine
            .requests()
            .iter()
            .any(|request| request.to_string().contains("sk-testsecret1234567890")),
        "the secret must not reach the model"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn token_budget_stops_the_run_before_its_first_tool() {
    let root = workspace("token-budget");
    let engine = FakeEngine::start(|_request| {
        sse_tool(
            "write_file",
            r#"{"path":"created.txt","content":"should not exist"}"#,
            "call_write",
        )
    });
    let control = Arc::new(RunControl::default());
    let journal = RunJournal::default();
    let mut request = request_with(&root, ApprovalPolicy::Auto);
    request.token_budget = 1;

    let finish = execute_headless(
        request,
        engine.base_url(),
        4_096,
        control,
        AgentEvents::capture(),
        &journal,
    )
    .expect("agent run should finish");

    assert_eq!(finish.status, "budget_exceeded");
    assert!(finish
        .stop_reason
        .expect("a stop reason")
        .contains("token budget"));
    assert!(!root.join("created.txt").exists(), "no tool may run");
    assert_eq!(engine.requests().len(), 1, "the budget stops the next turn");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn repeated_identical_failed_reads_stop_as_no_progress() {
    let root = workspace("no-progress");
    let engine = FakeEngine::start(|_request| {
        sse_tool("read_file", r#"{"path":"missing.txt"}"#, "call_read")
    });
    let control = Arc::new(RunControl::default());
    let journal = RunJournal::default();
    let mut request = request_with(&root, ApprovalPolicy::Auto);
    request.max_iterations = 50;

    let finish = execute_headless(
        request,
        engine.base_url(),
        4_096,
        control,
        AgentEvents::capture(),
        &journal,
    )
    .expect("agent run should finish");

    assert_eq!(finish.status, "no_progress");
    assert!(finish
        .stop_reason
        .expect("a stop reason")
        .contains("no new observation"));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn explore_codebase_isolates_its_transcript_and_rejects_writes() {
    let root = workspace("explore-subagent");
    std::fs::create_dir_all(root.join("src")).expect("create src");
    std::fs::write(root.join("src/lib.rs"), "ORIGINAL_SECRET\n").expect("write source");

    let turns = Arc::new(AtomicUsize::new(0));
    let engine_turns = turns.clone();
    let engine = FakeEngine::start(move |_request| {
        match engine_turns.fetch_add(1, Ordering::SeqCst) {
            0 => sse_tool(
                "explore_codebase",
                r#"{"question":"Where is ORIGINAL_SECRET defined?"}"#,
                "call_explore",
            ),
            1 => sse_tool(
                "write_file",
                r#"{"path":"src/lib.rs","content":"HACKED\n"}"#,
                "call_write",
            ),
            2 => sse_tool("read_file", r#"{"path":"src/lib.rs"}"#, "call_read"),
            3 => sse_text(
                "Findings:\n- ORIGINAL_SECRET is defined at `src/lib.rs:1`.\nRelevant files:\n- `src/lib.rs:1`\nOpen questions:\n- none",
            ),
            _ => sse_text("Outer agent received the isolated report."),
        }
    });

    let control = Arc::new(RunControl::default());
    let events = AgentEvents::capture();
    let journal = RunJournal::default();
    let mut request = request_with(&root, ApprovalPolicy::Auto);
    request.max_iterations = 6;
    let finish = execute_headless(
        request,
        engine.base_url(),
        16_384,
        control,
        events.clone(),
        &journal,
    )
    .expect("agent run should finish");

    assert_eq!(finish.status, "completed");
    assert_eq!(finish.final_content, "Outer agent received the isolated report.");
    assert_eq!(
        std::fs::read_to_string(root.join("src/lib.rs")).expect("read source"),
        "ORIGINAL_SECRET\n",
        "the inner write_file attempt must be rejected"
    );
    assert_eq!(journal.pending_count(), 0);

    let captured = events.captured();
    assert!(
        !captured
            .iter()
            .any(|event| event.name == "agent:approval_needed"),
        "explore_codebase is read-only and must auto-run"
    );
    let result = captured
        .iter()
        .find(|event| {
            event.name == "agent:tool_result" && event.payload["tool"] == "explore_codebase"
        })
        .expect("explore tool result");
    let output = result.payload["output"].as_str().unwrap_or_default();
    assert!(output.contains("Findings:"), "{output}");
    assert!(output.contains("src/lib.rs:1"), "{output}");
    assert!(!output.contains("ORIGINAL_SECRET\n"), "raw file content leaked: {output}");
    assert_eq!(result.payload["ok"], true);

    let requests = engine.requests();
    assert_eq!(requests.len(), 5, "outer, three inner turns, outer final");
    let outer_system = requests[0]["messages"][0]["content"]
        .as_str()
        .unwrap_or_default();
    assert!(outer_system.contains("MikroTitan Agent"));
    let outer_tools = requests[0]["tools"]
        .as_array()
        .expect("outer tools")
        .iter()
        .filter_map(|tool| tool.pointer("/function/name").and_then(Value::as_str))
        .collect::<Vec<_>>();
    assert!(outer_tools.contains(&"explore_codebase"));
    assert!(requests[2].to_string().contains("blocked `write_file`"));

    for inner in &requests[1..4] {
        let system = inner["messages"][0]["content"]
            .as_str()
            .unwrap_or_default();
        assert!(system.contains("read-only codebase exploration sub-agent"), "{system}");
        let inner_tools = inner["tools"]
            .as_array()
            .expect("inner tools")
            .iter()
            .filter_map(|tool| tool.pointer("/function/name").and_then(Value::as_str))
            .collect::<Vec<_>>();
        assert!(inner_tools.contains(&"read_file"));
        assert!(inner_tools.contains(&"list_directory"));
        assert!(inner_tools.contains(&"search_files"));
        assert!(!inner_tools.contains(&"write_file"));
        assert!(!inner_tools.contains(&"edit_file"));
        assert!(!inner_tools.contains(&"run_command"));
        assert!(!inner_tools.contains(&"explore_codebase"));
        assert!(!inner.to_string().contains("Inspect the workspace and report what you find"));
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn verify_changes_runs_the_approved_command_and_blocks_other_shells() {
    let root = workspace("verify-subagent");
    std::fs::create_dir_all(root.join("src")).expect("create src");
    std::fs::write(root.join("src/lib.rs"), "pub fn broken( {\n").expect("write source");

    let turns = Arc::new(AtomicUsize::new(0));
    let engine_turns = turns.clone();
    let engine = FakeEngine::start(move |_request| {
        match engine_turns.fetch_add(1, Ordering::SeqCst) {
            0 => sse_tool(
                "verify_changes",
                r#"{"command":"echo VERIFY_MARKER; exit 1","focus":"the parser"}"#,
                "call_verify",
            ),
            1 => sse_tool(
                "run_command",
                r#"{"command":"echo VERIFY_MARKER; exit 1"}"#,
                "call_cmd",
            ),
            2 => sse_tool(
                "run_command",
                r#"{"command":"rm -rf src"}"#,
                "call_other",
            ),
            3 => sse_text(
                "STATUS: FAIL\nFailures:\n- `src/lib.rs:1:15` — the function signature is unfinished.",
            ),
            _ => sse_text("Verification finished; one failure is reported."),
        }
    });

    let control = Arc::new(RunControl::default());
    let events = AgentEvents::capture();
    let _approvals = approve_when_requested(events.clone(), control.clone());
    let journal = RunJournal::default();
    let mut request = request_with(&root, ApprovalPolicy::Destructive);
    request.max_iterations = 6;
    let finish = execute_headless(
        request,
        engine.base_url(),
        16_384,
        control,
        events.clone(),
        &journal,
    )
    .expect("agent run should finish");

    assert_eq!(finish.status, "completed");
    assert_eq!(
        finish.final_content,
        "Verification finished; one failure is reported."
    );
    // The sub-agent cannot mutate: the unapproved command is refused and the
    // source file is untouched.
    assert_eq!(
        std::fs::read_to_string(root.join("src/lib.rs")).expect("read source"),
        "pub fn broken( {\n"
    );
    assert!(root.join("src").is_dir(), "rm -rf src must never run");
    assert_eq!(journal.pending_count(), 0);

    let captured = events.captured();
    let approvals: Vec<&Value> = captured
        .iter()
        .filter(|event| event.name == "agent:approval_needed")
        .map(|event| &event.payload)
        .collect();
    assert_eq!(approvals.len(), 1, "the verification run asks exactly once");
    assert_eq!(approvals[0]["tool"], "verify_changes");
    assert_eq!(
        approvals[0]["arguments"].as_str().unwrap_or_default(),
        "{\n  \"command\": \"echo VERIFY_MARKER; exit 1\"\n}",
        "the card shows the command that will run"
    );

    let result = captured
        .iter()
        .find(|event| {
            event.name == "agent:tool_result" && event.payload["tool"] == "verify_changes"
        })
        .expect("verify tool result");
    assert_eq!(result.payload["ok"], true);
    let output = result.payload["output"].as_str().unwrap_or_default();
    assert!(output.contains("STATUS: FAIL"), "{output}");
    assert!(output.contains("src/lib.rs:1:15"), "{output}");
    assert_eq!(result.payload["subagent"]["name"], "verify_changes");
    assert_eq!(result.payload["subagent"]["iterations"], 3);
    assert_eq!(result.payload["subagent"]["status"], "completed");

    let requests = engine.requests();
    assert_eq!(requests.len(), 5, "outer, three inner turns, outer final");
    let inner_system = requests[1]["messages"][0]["content"]
        .as_str()
        .unwrap_or_default();
    assert!(
        inner_system.contains("build-and-test verification sub-agent"),
        "{inner_system}"
    );
    assert!(inner_system.contains("echo VERIFY_MARKER"), "{inner_system}");
    let inner_tools: Vec<&str> = requests[1]["tools"]
        .as_array()
        .expect("inner tools")
        .iter()
        .filter_map(|tool| tool.pointer("/function/name").and_then(Value::as_str))
        .collect();
    assert!(inner_tools.contains(&"run_command"));
    assert!(inner_tools.contains(&"read_file"));
    assert!(inner_tools.contains(&"search_files"));
    assert!(!inner_tools.contains(&"write_file"));
    assert!(!inner_tools.contains(&"edit_file"));

    // The observation carries the real exit status and the command output.
    let after_command = requests[2].to_string();
    assert!(after_command.contains("exit_status: failure"), "{after_command}");
    assert!(after_command.contains("VERIFY_MARKER"), "{after_command}");
    // A different command is refused before it can execute.
    assert!(
        requests[3]
            .to_string()
            .contains("verify_changes sub-agent cannot run that command"),
        "{}",
        requests[3]
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn review_diff_injects_pinned_state_and_only_inspects_git() {
    let root = workspace("review-subagent");
    std::fs::create_dir_all(root.join("src")).expect("create src");
    let source = "pub fn answer() -> u32 {\n    println!(\"debug\");\n    42\n}\n";
    std::fs::write(root.join("src/lib.rs"), source).expect("write source");

    let turns = Arc::new(AtomicUsize::new(0));
    let engine_turns = turns.clone();
    let engine = FakeEngine::start(move |_request| {
        match engine_turns.fetch_add(1, Ordering::SeqCst) {
            0 => sse_tool(
                "review_diff",
                r#"{"goal":"Check the println! removal"}"#,
                "call_review",
            ),
            1 => sse_tool(
                "run_command",
                r#"{"command":"git status --short"}"#,
                "call_status",
            ),
            2 => sse_tool(
                "run_command",
                r#"{"command":"git checkout -- ."}"#,
                "call_restore",
            ),
            3 => sse_text(
                "Issues:\n- `src/lib.rs:2` — the leftover println! must be removed.",
            ),
            _ => sse_text("Review returned one actionable issue."),
        }
    });

    let control = Arc::new(RunControl::default());
    let events = AgentEvents::capture();
    let journal = RunJournal::default();
    // Even the strictest policy must not open an approval card for a review.
    let mut request = request_with(&root, ApprovalPolicy::All);
    request.max_iterations = 6;
    let finish = execute_headless(
        request,
        engine.base_url(),
        16_384,
        control,
        events.clone(),
        &journal,
    )
    .expect("agent run should finish");

    assert_eq!(finish.status, "completed");
    assert_eq!(finish.final_content, "Review returned one actionable issue.");
    assert_eq!(
        std::fs::read_to_string(root.join("src/lib.rs")).expect("read source"),
        source,
        "a restoring git command must never run"
    );

    let captured = events.captured();
    assert!(
        !captured
            .iter()
            .any(|event| event.name == "agent:approval_needed"),
        "review_diff is read-only and must auto-run"
    );

    let result = captured
        .iter()
        .find(|event| {
            event.name == "agent:tool_result" && event.payload["tool"] == "review_diff"
        })
        .expect("review tool result");
    assert_eq!(result.payload["ok"], true);
    let output = result.payload["output"].as_str().unwrap_or_default();
    assert!(output.contains("Issues:"), "{output}");
    assert!(output.contains("src/lib.rs:2"), "{output}");
    assert_eq!(result.payload["subagent"]["name"], "review_diff");
    assert_eq!(result.payload["subagent"]["iterations"], 3);
    assert_eq!(result.payload["subagent"]["status"], "completed");

    let requests = engine.requests();
    assert_eq!(requests.len(), 5, "outer, three inner turns, outer final");
    let first_inner = &requests[1];
    let inner_system = first_inner["messages"][0]["content"]
        .as_str()
        .unwrap_or_default();
    assert!(
        inner_system.contains("pre-completion review sub-agent"),
        "{inner_system}"
    );
    let task = first_inner["messages"][1]["content"]
        .as_str()
        .unwrap_or_default();
    assert!(task.contains("[PINNED WORKSPACE STATE]"), "{task}");
    assert!(
        task.contains("Inspect the workspace and report what you find."),
        "the original objective must be injected: {task}"
    );
    assert!(
        task.contains("Check the println! removal"),
        "the review goal must be injected: {task}"
    );
    assert!(task.contains("Files changed"), "{task}");

    let inner_tools: Vec<&str> = first_inner["tools"]
        .as_array()
        .expect("inner tools")
        .iter()
        .filter_map(|tool| tool.pointer("/function/name").and_then(Value::as_str))
        .collect();
    assert!(inner_tools.contains(&"run_command"));
    assert!(inner_tools.contains(&"read_file"));
    assert!(inner_tools.contains(&"search_files"));
    assert!(!inner_tools.contains(&"write_file"));
    assert!(!inner_tools.contains(&"edit_file"));
    assert!(!inner_tools.contains(&"list_directory"));

    // `git status` is admitted; a restoring command is refused instead of run.
    assert!(requests[2].to_string().contains("git status --short"));
    assert!(
        requests[3]
            .to_string()
            .contains("review_diff sub-agent cannot run that command"),
        "{}",
        requests[3]
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn abort_stops_a_pending_approval() {
    let root = workspace("abort");

    let engine = FakeEngine::start(|_| {
        sse_tool(
            "write_file",
            r#"{"path":"note.txt","content":"changed\n"}"#,
            "call_1",
        )
    });

    let control = Arc::new(RunControl::default());
    let events = AgentEvents::capture();
    let _abort = abort_when_requested(events.clone(), control.clone());
    let journal = RunJournal::default();

    let mut request = request_with(&root, ApprovalPolicy::All);
    request.max_iterations = 4;

    let (sender, receiver) = mpsc::channel();
    let run_events = events.clone();
    let run_control = control.clone();
    let base_url = engine.base_url();
    thread::spawn(move || {
        let outcome = execute_headless(
            request,
            base_url,
            16_384,
            run_control,
            run_events,
            &journal,
        );
        let _ = sender.send(matches!(outcome, Err(AgentFailure::Aborted)));
    });

    assert!(
        receiver
            .recv_timeout(Duration::from_secs(6))
            .expect("abort should stop a run waiting for approval"),
        "the run should end as Aborted"
    );
    assert!(events
        .captured()
        .iter()
        .any(|event| event.name == "agent:approval_needed"));
}

#[test]
fn unattended_run_skips_tools_that_need_approval() {
    let root = workspace("unattended");

    let turns = Arc::new(AtomicUsize::new(0));
    let engine_turns = turns.clone();
    let engine = FakeEngine::start(move |_request| {
        match engine_turns.fetch_add(1, Ordering::SeqCst) {
            0 => sse_tool(
                "write_file",
                r#"{"path":"blocked.txt","content":"changed\n"}"#,
                "call_1",
            ),
            _ => sse_text("The edit was skipped by the unattended policy."),
        }
    });

    let control = Arc::new(RunControl::default());
    let events = AgentEvents::capture();
    let journal = RunJournal::default();
    let mut request = request_with(&root, ApprovalPolicy::Destructive);
    request.unattended = true;
    request.max_iterations = 4;

    let finish = execute_headless(
        request,
        engine.base_url(),
        16_384,
        control.clone(),
        events.clone(),
        &journal,
    )
    .expect("unattended run should finish");

    assert_eq!(finish.status, "completed");
    let captured = events.captured();
    assert!(
        !captured
            .iter()
            .any(|event| event.name == "agent:approval_needed"),
        "an unattended run must not wait for an approval card"
    );
    let result = captured
        .iter()
        .find(|event| event.name == "agent:tool_result")
        .expect("skipped tool result");
    assert_eq!(result.payload["ok"], false);
    assert_eq!(result.payload["blocked"], true);
    assert_eq!(result.payload["rejected"], false);
    let output = result.payload["output"].as_str().unwrap_or_default();
    assert!(
        output.contains("Skipped by unattended safety policy"),
        "{output}"
    );
    assert!(
        !root.join("blocked.txt").exists(),
        "the skipped write must not touch the workspace"
    );
    let requests = engine.requests();
    assert_eq!(
        requests.len(),
        2,
        "the model gets the skip observation and then finishes"
    );
    assert!(
        requests[1]
            .to_string()
            .contains("Skipped by unattended safety policy"),
        "the second request must carry the blocked observation"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn file_creation_cap_rejects_the_26th_file_and_halts_when_ignored() {
    let root = workspace("file-cap");
    let turns = Arc::new(AtomicUsize::new(0));
    let engine_turns = turns.clone();
    let engine = FakeEngine::start(move |_request| {
        let turn = engine_turns.fetch_add(1, Ordering::SeqCst);
        if turn < 27 {
            let arguments = json!({
                "path": format!("generated/file_{turn}.txt"),
                "content": format!("content {turn}\n"),
            })
            .to_string();
            sse_tool("write_file", &arguments, &format!("call_{turn}"))
        } else {
            sse_text("stopped")
        }
    });
    let control = Arc::new(RunControl::default());
    let events = AgentEvents::capture();
    let journal = RunJournal::default();
    let mut request = request_with(&root, ApprovalPolicy::Auto);
    request.max_iterations = 40;
    request.max_new_files_per_run = Some(25);

    let finish = execute_headless(
        request,
        engine.base_url(),
        16_384,
        control,
        events.clone(),
        &journal,
    )
    .expect("agent run should finish");

    assert_eq!(finish.status, "no_progress");
    let reason = finish.stop_reason.expect("a stop reason");
    assert!(
        reason.contains("Stopped: runaway file creation cap reached"),
        "{reason}"
    );
    assert!(reason.contains("25 new files"), "{reason}");
    assert!(
        !finish.final_content.contains("Stopped automatically: Stopped:"),
        "the guard stop reason must not be prefixed twice: {}",
        finish.final_content
    );
    for index in 0..25 {
        assert!(
            root.join(format!("generated/file_{index}.txt")).exists(),
            "file {index} is inside the cap and must exist"
        );
    }
    assert!(!root.join("generated/file_25.txt").exists(), "the 26th file is rejected");
    assert!(!root.join("generated/file_26.txt").exists(), "the ignored retry is rejected");
    assert_eq!(engine.requests().len(), 27, "25 writes, two rejected calls, then halt");

    let captured = events.captured();
    assert!(captured.iter().any(|event| {
        event.name == "agent:error"
            && event.payload["message"]
                .as_str()
                .unwrap_or_default()
                .contains("file creation cap")
    }));
    let blocked: Vec<_> = captured
        .iter()
        .filter(|event| event.name == "agent:tool_result" && event.payload["blocked"] == true)
        .collect();
    assert_eq!(blocked.len(), 2, "both over-cap calls are blocked trace steps");
    for result in blocked {
        let output = result.payload["output"].as_str().unwrap_or_default();
        assert!(output.starts_with("POLICY:"), "{output}");
        assert!(output.contains("Consolidate"), "{output}");
        assert!(output.contains("ask the user"), "{output}");
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn shell_file_spike_aborts_and_attributes_created_files_to_checkpoint() {
    let root = workspace("shell-spike");
    let checkpoint_root = root.with_extension("checkpoints");
    let _ = std::fs::remove_dir_all(&checkpoint_root);
    let store = Arc::new(CheckpointStore::new(checkpoint_root.clone()));
    let run_id = "e2e-shell-spike";
    let checkpoint = store.begin(run_id, &root).expect("begin checkpoint");
    let recorder = checkpoint.recorder();
    let command = json!({
        "command": "for i in $(seq 1 35); do echo x > \"bulk_$i.txt\"; done",
        "timeout_seconds": 60,
    })
    .to_string();
    let engine = FakeEngine::start(move |_request| {
        sse_tool("run_command", &command, "call_spike")
    });
    let control = Arc::new(RunControl::default());
    let events = AgentEvents::capture();
    let journal = RunJournal::default();
    let mut request = request_with(&root, ApprovalPolicy::Auto);
    request.max_iterations = 4;

    let finish = execute_headless_with_recorder(
        request,
        engine.base_url(),
        16_384,
        control,
        events.clone(),
        &journal,
        Some(recorder),
    )
    .expect("agent run should finish");

    assert_eq!(finish.status, "no_progress");
    let reason = finish.stop_reason.expect("a stop reason");
    assert_eq!(reason, "Stopped: runaway file creation (+35 files)");
    assert!(finish.final_content.contains(&reason), "{}", finish.final_content);
    assert!(root.join("bulk_1.txt").exists());
    assert!(root.join("bulk_35.txt").exists());

    let captured = events.captured();
    assert!(captured.iter().any(|event| {
        event.name == "agent:error"
            && event.payload["message"]
                .as_str()
                .unwrap_or_default()
                .contains("runaway file creation (+35 files)")
    }));
    assert!(captured.iter().any(|event| {
        event.name == "agent:notice"
            && event.payload["message"]
                .as_str()
                .unwrap_or_default()
                .contains("runaway file creation (+35 files)")
    }));
    let result = captured
        .iter()
        .find(|event| event.name == "agent:tool_result")
        .expect("shell spike tool result");
    assert_eq!(result.payload["blocked"], true);
    assert!(result.payload["output"]
        .as_str()
        .unwrap_or_default()
        .contains("Stopped: runaway file creation (+35 files)"));

    let changed = checkpoint.finish().expect("finish checkpoint");
    assert_eq!(changed, 35, "the spike's created files are undoable");
    let state = store.state(run_id).expect("checkpoint state");
    let paths: Vec<String> = state.files.iter().map(|file| file.path.clone()).collect();
    assert_eq!(paths.len(), 35, "{paths:?}");
    assert!(paths.contains(&"bulk_1.txt".to_string()), "{paths:?}");
    assert!(paths.contains(&"bulk_35.txt".to_string()), "{paths:?}");
    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::remove_dir_all(&checkpoint_root);
}

#[test]
fn alternating_reads_trigger_loop_guard_and_stop_as_oscillation() {
    let root = workspace("oscillation");
    std::fs::write(root.join("a.txt"), "alpha\n").expect("write a");
    std::fs::write(root.join("b.txt"), "beta\n").expect("write b");
    let turns = Arc::new(AtomicUsize::new(0));
    let engine_turns = turns.clone();
    let engine = FakeEngine::start(move |_request| {
        let turn = engine_turns.fetch_add(1, Ordering::SeqCst);
        let path = if turn % 2 == 0 { "a.txt" } else { "b.txt" };
        let arguments = json!({"path": path}).to_string();
        sse_tool("read_file", &arguments, &format!("call_{turn}"))
    });
    let control = Arc::new(RunControl::default());
    let events = AgentEvents::capture();
    let journal = RunJournal::default();
    let mut request = request_with(&root, ApprovalPolicy::Auto);
    request.max_iterations = 12;

    let finish = execute_headless(
        request,
        engine.base_url(),
        16_384,
        control,
        events.clone(),
        &journal,
    )
    .expect("agent run should finish");

    assert_eq!(finish.status, "no_progress");
    let reason = finish.stop_reason.expect("a stop reason");
    assert!(
        reason.starts_with("Stopped: oscillation loop detected"),
        "{reason}"
    );
    assert_eq!(engine.requests().len(), 6, "A, B, A, B, third A, third B");
    let captured = events.captured();
    assert!(captured.iter().any(|event| {
        event.name == "agent:error"
            && event.payload["message"]
                .as_str()
                .unwrap_or_default()
                .contains("oscillation loop detected")
    }));
    let loop_guard_blocks: Vec<_> = captured
        .iter()
        .filter(|event| {
            event.name == "agent:tool_result"
                && event.payload["blocked"] == true
                && event.payload["output"]
                    .as_str()
                    .unwrap_or_default()
                    .starts_with("LOOP GUARD:")
        })
        .collect();
    assert_eq!(loop_guard_blocks.len(), 2, "both oscillation triggers are visible");
    assert!(loop_guard_blocks.iter().any(|event| event.payload["output"]
        .as_str()
        .unwrap_or_default()
        .contains("Do not repeat it; synthesize your findings or change strategy.")));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn tool_batch_is_capped_at_eight_calls_per_turn() {
    let root = workspace("tool-cap");
    for index in 0..10 {
        std::fs::write(
            root.join(format!("note{index}.txt")),
            format!("note {index}\n"),
        )
        .expect("write note");
    }
    let calls: Vec<Value> = (0..10)
        .map(|index| {
            json!({
                "index": index,
                "id": format!("call_{index}"),
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": json!({"path": format!("note{index}.txt")}).to_string(),
                }
            })
        })
        .collect();
    let batch = sse(&[
        json!({"choices":[{"delta":{"tool_calls": calls}}]}),
        json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}),
    ]);
    let turns = Arc::new(AtomicUsize::new(0));
    let engine_turns = turns.clone();
    let engine = FakeEngine::start(move |_request| {
        if engine_turns.fetch_add(1, Ordering::SeqCst) == 0 {
            batch.clone()
        } else {
            sse_text("Finished.")
        }
    });
    let control = Arc::new(RunControl::default());
    let events = AgentEvents::capture();
    let journal = RunJournal::default();
    let mut request = request_with(&root, ApprovalPolicy::Auto);
    request.max_iterations = 4;

    let finish = execute_headless(
        request,
        engine.base_url(),
        16_384,
        control,
        events.clone(),
        &journal,
    )
    .expect("agent run should finish");

    assert_eq!(finish.status, "completed");
    let captured = events.captured();
    let results = captured
        .iter()
        .filter(|event| event.name == "agent:tool_result")
        .count();
    assert_eq!(results, 8, "only the first 8 calls execute");
    assert!(captured.iter().any(|event| {
        event.name == "agent:notice"
            && event.payload["message"]
                .as_str()
                .unwrap_or_default()
                .contains("Only the first 8 were kept")
    }));
    let requests = engine.requests();
    assert_eq!(requests.len(), 2);
    let second = requests[1].to_string();
    assert!(
        second.contains("[Guardrail] This turn requested 10 tool calls"),
        "{second}"
    );
    assert!(second.contains("note7.txt"), "the 8th call ran");
    assert!(second.contains("2 excess call(s) were discarded"), "{second}");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn legacy_broken_file_edit_appends_syntax_warning() {
    let root = workspace("syntax-warning");
    std::fs::write(root.join("legacy.rs"), "fn main() {\n    let value = ;\n}\n")
        .expect("write legacy source");
    let fixed_ish = json!({
        "path": "legacy.rs",
        "content": "fn main() {\n    let value = ;\n    let added = 1;\n}\n",
    })
    .to_string();
    let turns = Arc::new(AtomicUsize::new(0));
    let engine_turns = turns.clone();
    let engine = FakeEngine::start(move |_request| match engine_turns.fetch_add(1, Ordering::SeqCst) {
        0 => sse_tool("read_file", r#"{"path":"legacy.rs"}"#, "call_read"),
        1 => sse_tool("write_file", &fixed_ish, "call_write"),
        _ => sse_text("Done."),
    });
    let control = Arc::new(RunControl::default());
    let events = AgentEvents::capture();
    let journal = RunJournal::default();
    let mut request = request_with(&root, ApprovalPolicy::Auto);
    request.max_iterations = 5;

    let finish = execute_headless(
        request,
        engine.base_url(),
        16_384,
        control,
        events.clone(),
        &journal,
    )
    .expect("agent run should finish");

    assert_eq!(finish.status, "completed");
    let captured = events.captured();
    let warning = captured
        .iter()
        .filter_map(|event| event.payload["output"].as_str())
        .find(|output| output.contains("SYNTAX WARNING"))
        .expect("the edit output carries a syntax warning");
    assert!(
        warning.contains("Your edit introduced a syntax error at line "),
        "{warning}"
    );
    assert!(
        warning.contains("Fix this immediately before moving on."),
        "{warning}"
    );
    assert!(
        std::fs::read_to_string(root.join("legacy.rs"))
            .expect("read legacy")
            .contains("let added = 1;"),
        "the legacy edit was written despite the tolerated syntax error"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn syntax_gate_rejection_also_carries_the_syntax_warning_location() {
    let root = workspace("syntax-gate-warning");
    std::fs::write(root.join("main.rs"), "fn main() {\n    let value = 1;\n}\n")
        .expect("write valid source");
    let broken = json!({
        "path": "main.rs",
        "content": "fn main() {\n    let value = ;\n}\n"
    })
    .to_string();
    let turns = Arc::new(AtomicUsize::new(0));
    let engine_turns = turns.clone();
    let engine = FakeEngine::start(move |_request| match engine_turns.fetch_add(1, Ordering::SeqCst) {
        0 => sse_tool("read_file", r#"{"path":"main.rs"}"#, "call_read"),
        1 => sse_tool("write_file", &broken, "call_write"),
        _ => sse_text("Done."),
    });
    let control = Arc::new(RunControl::default());
    let events = AgentEvents::capture();
    let journal = RunJournal::default();
    let mut request = request_with(&root, ApprovalPolicy::Auto);
    request.max_iterations = 5;
    request.post_edit_syntax_check = Some(true);

    let finish = execute_headless(
        request,
        engine.base_url(),
        16_384,
        control,
        events.clone(),
        &journal,
    )
    .expect("agent run should finish");

    assert_eq!(finish.status, "completed");
    let captured = events.captured();
    let output = captured
        .iter()
        .filter_map(|event| event.payload["output"].as_str())
        .find(|output| output.contains("Syntax gate rejected"))
        .expect("the gate rejection is reported");
    assert!(output.contains("SYNTAX WARNING"), "{output}");
    assert!(output.contains("Fix this immediately before moving on."), "{output}");
    assert!(
        std::fs::read_to_string(root.join("main.rs"))
            .expect("read source")
            .contains("let value = 1;"),
        "the rejected write must leave the file untouched"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn repeated_edit_error_context_is_redacted_before_trace_and_model() {
    let root = workspace("redact-edit-error");
    let secret = "sk-testsecret1234567890";
    std::fs::write(
        root.join("notes.txt"),
        format!("API_KEY={secret}\nsecond line\nthird line\n"),
    )
    .expect("write notes");
    let bad_edit = json!({
        "path": "notes.txt",
        "old_text": "missing text",
        "new_text": "replacement"
    })
    .to_string();
    let turns = Arc::new(AtomicUsize::new(0));
    let engine_turns = turns.clone();
    let engine = FakeEngine::start(move |_request| match engine_turns.fetch_add(1, Ordering::SeqCst) {
        0 => sse_tool("read_file", r#"{"path":"notes.txt"}"#, "call_read"),
        1 => sse_tool("edit_file", &bad_edit, "call_edit_1"),
        2 => sse_tool("edit_file", &bad_edit, "call_edit_2"),
        _ => sse_text("Done."),
    });
    let control = Arc::new(RunControl::default());
    let events = AgentEvents::capture();
    let journal = RunJournal::default();
    let mut request = request_with(&root, ApprovalPolicy::Auto);
    request.max_iterations = 8;

    let finish = execute_headless(
        request,
        engine.base_url(),
        16_384,
        control,
        events.clone(),
        &journal,
    )
    .expect("agent run should finish");

    assert_eq!(finish.status, "completed");
    let captured = events.captured();
    let outputs: Vec<&str> = captured
        .iter()
        .filter_map(|event| event.payload["output"].as_str())
        .collect();
    assert!(
        outputs
            .iter()
            .any(|output| output.contains("Current content of notes.txt")),
        "the repeated edit error must include the current file context"
    );
    assert!(
        outputs.iter().all(|output| !output.contains(secret)),
        "raw file secret leaked into a tool result"
    );
    let requests = engine.requests();
    assert!(
        requests
            .iter()
            .all(|request| !request.to_string().contains(secret)),
        "raw file secret leaked into the model request"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn shell_modified_file_must_be_read_again_before_edit() {
    let root = workspace("shell-read-invalidate");
    std::fs::write(root.join("notes.txt"), "before\n").expect("write notes");
    let engine = FakeEngine::start(|request| {
        let turn = request["messages"]
            .as_array()
            .map(|messages| {
                messages
                    .iter()
                    .filter(|message| message["role"] == "assistant")
                    .count()
            })
            .unwrap_or(0);
        match turn {
            0 => sse_tool("read_file", r#"{"path":"notes.txt"}"#, "call_read_1"),
            1 => sse_tool(
                "run_command",
                r#"{"command":"echo changed > notes.txt"}"#,
                "call_shell",
            ),
            2 => sse_tool(
                "edit_file",
                r#"{"path":"notes.txt","old_text":"before","new_text":"after"}"#,
                "call_edit_blocked",
            ),
            3 => sse_tool("read_file", r#"{"path":"notes.txt"}"#, "call_read_2"),
            4 => sse_tool(
                "edit_file",
                r#"{"path":"notes.txt","old_text":"changed","new_text":"after"}"#,
                "call_edit_ok",
            ),
            _ => sse_text("Done."),
        }
    });
    let control = Arc::new(RunControl::default());
    let events = AgentEvents::capture();
    let journal = RunJournal::default();
    let mut request = request_with(&root, ApprovalPolicy::Auto);
    request.max_iterations = 10;

    let finish = execute_headless(
        request,
        engine.base_url(),
        16_384,
        control,
        events.clone(),
        &journal,
    )
    .expect("agent run should finish");

    assert_eq!(finish.status, "completed");
    assert_eq!(
        std::fs::read_to_string(root.join("notes.txt")).expect("read notes"),
        "after\n"
    );
    let captured = events.captured();
    assert!(captured.iter().any(|event| {
        event.name == "agent:tool_result"
            && event.payload["blocked"] == true
            && event.payload["output"]
                .as_str()
                .unwrap_or_default()
                .starts_with("POLICY: You must call read_file on 'notes.txt' before editing or overwriting it.")
    }));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn remote_agent_replays_gemini_thought_signature_on_tool_calls() {
    let root = workspace("remote-gemini-signature");
    std::fs::write(root.join("notes.txt"), "hello\n").expect("write notes");
    let counter = Arc::new(AtomicUsize::new(0));
    let engine = FakeEngine::start(move |_request| match counter.fetch_add(1, Ordering::SeqCst) {
        0 => sse(&[
            json!({"choices":[{"delta":{"tool_calls":[{"id":"call_gemini_1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"notes.txt\"}"},"extra_content":{"google":{"thought_signature":"sig-gemini-1"}}}]}}]}),
            json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}),
        ]),
        _ => sse_text("Done."),
    });
    let control = Arc::new(RunControl::default());
    let events = AgentEvents::capture();
    let journal = RunJournal::default();
    let mut request = request_with(&root, ApprovalPolicy::Auto);
    request.max_iterations = 4;

    let finish = execute_headless_remote(
        request,
        engine.base_url(),
        "sk-agent-remote",
        16_384,
        control,
        events,
        &journal,
    )
    .expect("remote agent run should finish");

    assert_eq!(finish.status, "completed");
    let requests = engine.requests();
    assert!(requests.len() >= 2, "expected a follow-up turn after the tool call");
    let replayed = requests[1]["messages"]
        .as_array()
        .and_then(|messages| {
            messages.iter().find(|message| {
                message["role"] == "assistant"
                    && message["tool_calls"][0]["id"] == "call_gemini_1"
            })
        })
        .expect("assistant tool call was not sent back");
    assert_eq!(replayed["tool_calls"][0]["function"]["name"], "read_file");
    assert_eq!(
        replayed["tool_calls"][0]["extra_content"]["google"]["thought_signature"],
        "sig-gemini-1"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn remote_agent_runs_read_and_edit_file_locally_and_omits_local_sampling_fields() {
    let root = workspace("remote-local-tools");
    std::fs::write(root.join("notes.txt"), "before\n").expect("write notes");
    let counter = Arc::new(AtomicUsize::new(0));
    let engine = FakeEngine::start(move |_request| match counter.fetch_add(1, Ordering::SeqCst) {
        0 => sse_tool("read_file", r#"{"path":"notes.txt"}"#, "remote_read_1"),
        1 => sse_tool(
            "edit_file",
            r#"{"path":"notes.txt","old_text":"before","new_text":"after"}"#,
            "remote_edit_1",
        ),
        _ => sse_text("Done."),
    });
    let control = Arc::new(RunControl::default());
    let events = AgentEvents::capture();
    let journal = RunJournal::default();
    let mut request = request_with(&root, ApprovalPolicy::Auto);
    request.max_iterations = 8;
    request.top_k = Some(40);
    request.min_p = Some(0.05);
    request.repeat_penalty = Some(1.1);
    request.thinking = Some(true);

    let finish = execute_headless_remote(
        request,
        engine.base_url(),
        "sk-agent-remote",
        16_384,
        control,
        events.clone(),
        &journal,
    )
    .expect("remote agent run should finish");

    assert_eq!(finish.status, "completed");
    assert_eq!(
        std::fs::read_to_string(root.join("notes.txt")).expect("read notes"),
        "after\n",
        "edit_file must run locally inside the pinned workspace"
    );
    let captured = events.captured();
    assert!(
        captured.iter().any(|event| {
            event.name == "agent:tool_result"
                && event.payload["tool"] == "read_file"
                && event.payload["blocked"] != true
        }),
        "read_file did not execute locally: {captured:?}"
    );
    assert!(
        captured.iter().any(|event| {
            event.name == "agent:tool_result"
                && event.payload["tool"] == "edit_file"
                && event.payload["blocked"] != true
        }),
        "edit_file did not execute locally: {captured:?}"
    );

    let requests = engine.requests();
    assert!(requests.len() >= 3, "expected 3 remote turns, got {}", requests.len());
    for request in &requests {
        assert_eq!(request["model"], "remote-model");
        assert!(request.get("top_k").is_none(), "remote payload leaked top_k");
        assert!(request.get("min_p").is_none(), "remote payload leaked min_p");
        assert!(
            request.get("repeat_penalty").is_none(),
            "remote payload leaked repeat_penalty"
        );
        assert!(
            request.get("chat_template_kwargs").is_none(),
            "remote payload leaked chat_template_kwargs"
        );
    }
    let heads = engine.heads();
    assert_eq!(heads.len(), requests.len());
    for head in &heads {
        let lower = head.to_ascii_lowercase();
        assert!(
            head.starts_with("POST /v1/chat/completions "),
            "remote agent used unexpected path: {head}"
        );
        assert!(
            lower.contains("authorization: bearer sk-agent-remote"),
            "remote agent did not send bearer auth: {head}"
        );
    }
    let _ = std::fs::remove_dir_all(&root);
}
