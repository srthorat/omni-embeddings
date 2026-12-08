mod common;
use axum::{body::Body, http::{Request, StatusCode}, Router};
use common::{vector_for, Mock};
use omni_embeddings::routes::{create_router, RouterConfig};
use omni_embeddings::{Engine, EngineConfig};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;
use tower::ServiceExt;

fn app_with(mock: Arc<Mock>, cfg: RouterConfig, ecfg: EngineConfig) -> Router {
    create_router(Arc::new(Engine::new(mock, ecfg)), cfg)
}

fn app(mock: Arc<Mock>) -> Router {
    app_with(mock, RouterConfig::default(), EngineConfig::default())
}

async fn call(app: &Router, method: &str, path: &str, body: serde_json::Value, key: Option<&str>) -> (StatusCode, serde_json::Value) {
    let mut req = Request::builder().method(method).uri(path).header("content-type", "application/json");
    if let Some(k) = key {
        req = req.header("authorization", format!("Bearer {k}"));
    }
    let resp = app.clone().oneshot(req.body(Body::from(body.to_string())).unwrap()).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 10_000_000).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null))
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn floats(v: &serde_json::Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

#[tokio::test]
async fn a_repeated_text_is_answered_from_the_cache() {
    let mock = Mock::new();
    let app = app(mock.clone());
    for _ in 0..3 {
        let (s, _) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["hello"]}), None).await;
        assert_eq!(s, StatusCode::OK);
    }
    assert_eq!(mock.call_count.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn the_same_new_text_asked_at_once_is_computed_once() {
    let mock = Mock::slow(Duration::from_millis(150));
    let app = app(mock.clone());
    let reqs = (0..8).map(|_| call(&app, "POST", "/embed", serde_json::json!({"inputs": ["same text"]}), None));
    let results = futures::future::join_all(reqs).await;
    assert!(results.iter().all(|(s, _)| *s == StatusCode::OK));
    let texts: usize = mock.calls.lock().unwrap().iter().map(|c| c.1.len()).sum();
    assert_eq!(texts, 1, "eight identical concurrent requests must share one computation");
}

#[tokio::test]
async fn in_batch_mode_a_lone_text_starts_at_once_and_texts_arriving_while_the_model_is_busy_share_a_call() {
    let mock = Mock::slow(Duration::from_millis(100));
    let app = app_with(mock.clone(), RouterConfig::default(), EngineConfig { batch: true, ..Default::default() });
    let first = tokio::spawn({
        let app = app.clone();
        async move { call(&app, "POST", "/embed", serde_json::json!({"inputs": ["the first text"]}), None).await }
    });
    tokio::time::sleep(Duration::from_millis(30)).await;
    let reqs = (0..5).map(|i| call(&app, "POST", "/embed", serde_json::json!({"inputs": [format!("text number {i}")]}), None));
    let results = futures::future::join_all(reqs).await;
    assert!(results.iter().all(|(s, _)| *s == StatusCode::OK));
    assert_eq!(first.await.unwrap().0, StatusCode::OK);
    let calls = mock.calls.lock().unwrap();
    let sizes: Vec<usize> = calls.iter().map(|c| c.1.len()).collect();
    assert_eq!(sizes, vec![1, 5], "the first text does not wait for the others; the rest arrive while the model is busy and go together");
}

#[tokio::test]
async fn a_short_question_overtakes_long_documents_and_each_text_runs_alone() {
    let mock = Mock::slow(Duration::from_millis(60));
    let app = app_with(mock.clone(), RouterConfig::default(), EngineConfig { short_tokens: 8, ..Default::default() });
    let doc = |i: usize| format!("a long document number {i} {}", "with many more words ".repeat(4));
    // an indexing job sends three documents; the model starts on the first
    let docs = tokio::spawn({
        let app = app.clone();
        let inputs: Vec<String> = (0..3).map(doc).collect();
        async move { call(&app, "POST", "/embed", serde_json::json!({"inputs": inputs, "truncate": true}), None).await }
    });
    tokio::time::sleep(Duration::from_millis(20)).await;
    let (s, _) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["short question"]}), None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(docs.await.unwrap().0, StatusCode::OK);
    let calls = mock.calls.lock().unwrap();
    assert!(calls.iter().all(|c| c.1.len() == 1), "every text is run alone, so its vector cannot depend on a batch");
    let order: Vec<&str> = calls.iter().map(|c| c.1[0].as_str()).collect();
    assert_eq!(order[1], "short question", "the question goes ahead of the documents still waiting: {order:?}");
}

#[tokio::test]
async fn with_a_fast_lane_a_question_runs_beside_a_document_instead_of_waiting_for_it() {
    let mock = Mock::with_fast_lane(Duration::from_millis(300));
    let app = app_with(mock.clone(), RouterConfig::default(), EngineConfig { short_tokens: 8, ..Default::default() });
    let doc = format!("a long document {}", "with many more words ".repeat(5));
    let docs = tokio::spawn({
        let app = app.clone();
        let inputs = vec![format!("{doc} one"), format!("{doc} two")];
        async move { call(&app, "POST", "/embed", serde_json::json!({"inputs": inputs, "truncate": true}), None).await }
    });
    tokio::time::sleep(Duration::from_millis(30)).await;
    let started = std::time::Instant::now();
    let (s, _) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["short question"]}), None).await;
    assert_eq!(s, StatusCode::OK);
    assert!(started.elapsed() < Duration::from_millis(450), "the question took {:?}: it waited for a document", started.elapsed());
    assert_eq!(docs.await.unwrap().0, StatusCode::OK);
    let lanes = mock.lane_log.lock().unwrap().clone();
    let calls = mock.calls.lock().unwrap();
    let question = calls.iter().position(|c| c.1[0] == "short question").unwrap();
    assert_eq!(lanes[question], 1, "the question used the fast lane");
    assert!(calls.iter().zip(&lanes).all(|(c, lane)| *lane == 0 || c.1[0].len() <= 40), "documents never use the fast lane");
}

#[tokio::test]
async fn several_fast_lanes_answer_questions_side_by_side_and_a_lone_question_uses_the_main_lane() {
    let mock = Mock::with_fast_lanes(Duration::from_millis(200), 3);
    let app = app(mock.clone());
    let (s, _) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["a lone question"]}), None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(*mock.lane_log.lock().unwrap(), vec![0], "alone, a question runs in the main lane, which has every thread");
    let started = std::time::Instant::now();
    let reqs = (0..4).map(|i| call(&app, "POST", "/embed", serde_json::json!({"inputs": [format!("question {i}")]}), None));
    let results = futures::future::join_all(reqs).await;
    assert!(results.iter().all(|(s, _)| *s == StatusCode::OK));
    assert!(started.elapsed() < Duration::from_millis(390), "four questions on four lanes took {:?}: they ran one after another", started.elapsed());
    let mut lanes = mock.lane_log.lock().unwrap()[1..].to_vec();
    lanes.sort();
    assert_eq!(lanes, vec![0, 1, 2, 3], "each question had its own lane");
}

#[tokio::test]
async fn waiting_questions_are_grouped_together_and_never_with_documents() {
    let mock = Mock::slow(Duration::from_millis(80));
    let app = app_with(mock.clone(), RouterConfig::default(), EngineConfig { short_tokens: 8, group_short: 8, group_long: 2, ..Default::default() });
    let doc = |i: usize| format!("a long document number {i} {}", "with many more words ".repeat(4));
    let first = tokio::spawn({
        let app = app.clone();
        let inputs = vec![doc(0)];
        async move { call(&app, "POST", "/embed", serde_json::json!({"inputs": inputs, "truncate": true}), None).await }
    });
    tokio::time::sleep(Duration::from_millis(20)).await;
    // while the model is busy: three documents and four questions arrive
    let docs = call(&app, "POST", "/embed", serde_json::json!({"inputs": [doc(1), doc(2), doc(3)], "truncate": true}), None);
    let questions = (0..4).map(|i| call(&app, "POST", "/embed", serde_json::json!({"inputs": [format!("question {i}")], "truncate": true}), None));
    let (d, q) = tokio::join!(docs, futures::future::join_all(questions));
    assert_eq!(d.0, StatusCode::OK);
    assert!(q.iter().all(|(s, _)| *s == StatusCode::OK));
    assert_eq!(first.await.unwrap().0, StatusCode::OK);
    let calls = mock.calls.lock().unwrap();
    let shape: Vec<(usize, bool)> = calls.iter().map(|c| (c.1.len(), c.1.iter().all(|t| t.len() <= 40))).collect();
    assert_eq!(shape, vec![(1, false), (4, true), (2, false), (1, false)], "the four questions go next as one batch, then the documents two at a time");
}

#[tokio::test]
async fn a_long_text_is_not_starved_by_a_stream_of_short_ones() {
    let mock = Mock::slow(Duration::from_millis(40));
    let app = app_with(mock.clone(), RouterConfig::default(), EngineConfig { max_starve: Duration::from_millis(100), ..Default::default() });
    let long = format!("the long one {}", "word ".repeat(10));
    let reqs = (0..12).map(|i| call(&app, "POST", "/embed", serde_json::json!({"inputs": [format!("short {i}")]}), None));
    let (long_result, _) = tokio::join!(call(&app, "POST", "/embed", serde_json::json!({"inputs": [long.clone()]}), None), futures::future::join_all(reqs));
    assert_eq!(long_result.0, StatusCode::OK);
    let calls = mock.calls.lock().unwrap();
    let position = calls.iter().position(|c| c.1[0] == long).unwrap();
    assert!(position < 8, "after waiting 100 ms the long text goes next, not last (it ran at position {position} of {})", calls.len());
}

#[tokio::test]
async fn loose_cache_matching_is_off_unless_asked_for() {
    let strict = Mock::new();
    let app_strict = app(strict.clone());
    let loose = Mock::new();
    let app_loose = app_with(loose.clone(), RouterConfig::default(), EngineConfig { cache_loose: true, ..Default::default() });
    for text in ["What are your opening hours?", "what are  your opening hours", "WHAT ARE YOUR OPENING HOURS!"] {
        call(&app_strict, "POST", "/embed", serde_json::json!({"inputs": [text]}), None).await;
        call(&app_loose, "POST", "/embed", serde_json::json!({"inputs": [text]}), None).await;
    }
    assert_eq!(strict.call_count.load(Ordering::SeqCst), 3, "by default only an identical text is a cache hit");
    assert_eq!(loose.call_count.load(Ordering::SeqCst), 1, "with loose matching, case, spacing and end punctuation do not matter");
    call(&app_loose, "POST", "/embed", serde_json::json!({"inputs": ["what are your closing hours"]}), None).await;
    assert_eq!(loose.call_count.load(Ordering::SeqCst), 2, "a different question is still a different entry");
}

#[tokio::test]
async fn a_cached_cut_text_is_not_given_to_a_caller_who_forbade_cutting() {
    let mock = Mock::new();
    let app = app(mock.clone());
    let long = vec!["word"; 30].join(" ");
    let (s, _) = call(&app, "POST", "/embed", serde_json::json!({"inputs": [long.clone()], "truncate": true}), None).await;
    assert_eq!(s, StatusCode::OK);
    let (s, _) = call(&app, "POST", "/embed", serde_json::json!({"inputs": [long.clone()]}), None).await;
    assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE, "the cached vector is of the cut text");
    let (s, _) = call(&app, "POST", "/embed", serde_json::json!({"inputs": [long], "truncate": true}), None).await;
    assert_eq!(s, StatusCode::OK);
    // a text that fits is the same vector either way, so one computation serves both kinds of caller
    let before = mock.call_count.load(Ordering::SeqCst);
    let (_, a) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["short text"], "truncate": true}), None).await;
    let (_, b) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["  short text\n"]}), None).await;
    assert_eq!(a, b);
    assert_eq!(mock.call_count.load(Ordering::SeqCst), before + 1, "surrounding whitespace and the truncate flag do not make a new cache entry");
}

#[tokio::test]
async fn health_answers_while_every_request_slot_is_taken() {
    let mock = Mock::slow(Duration::from_millis(400));
    let app = app_with(mock, RouterConfig { max_concurrent_requests: 1, ..Default::default() }, EngineConfig::default());
    let busy = tokio::spawn({
        let app = app.clone();
        async move { call(&app, "POST", "/embed", serde_json::json!({"inputs": ["slow one"]}), None).await }
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    let (s, _) = tokio::time::timeout(Duration::from_millis(200), call(&app, "GET", "/health", serde_json::Value::Null, None)).await.expect("/health must not queue behind embedding requests");
    assert_eq!(s, StatusCode::OK);
    assert_eq!(busy.await.unwrap().0, StatusCode::OK);
}

#[tokio::test]
async fn a_backend_failure_is_a_502_and_is_not_cached() {
    let mock = Mock::new();
    let app = app(mock.clone());
    mock.fail.store(true, Ordering::SeqCst);
    let (s, body) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["x"]}), None).await;
    assert_eq!(s, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(body["error"]["type"], "backend_error");
    let (s, _) = call(&app, "POST", "/v1/embeddings", serde_json::json!({"input": "x"}), None).await;
    assert_eq!(s, StatusCode::INTERNAL_SERVER_ERROR);
    mock.fail.store(false, Ordering::SeqCst);
    let (s, v) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["x"]}), None).await;
    assert_eq!(s, StatusCode::OK, "the failure must not have been remembered");
    assert_ne!(floats(&v[0]), vec![0.0; 8], "never a placeholder vector");
}

#[tokio::test]
async fn input_type_is_accepted_but_changes_nothing() {
    let mock = Mock::new();
    let app = app(mock.clone());
    let (_, q) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["hello"], "input_type": "query"}), None).await;
    let (_, p) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["hello"], "input_type": "passage"}), None).await;
    assert_eq!(q, p, "bge-m3 treats queries and passages the same");
    assert_eq!(mock.call_count.load(Ordering::SeqCst), 1, "so the second one is a cache hit");
    let (s, _) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["hello"], "input_type": "other"}), None).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn normalize_flag_is_honoured() {
    let app = app(Mock::new());
    let (_, v) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["hello"]}), None).await;
    assert!((norm(&floats(&v[0])) - 1.0).abs() < 1e-5);
    let (_, raw) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["hello"], "normalize": false}), None).await;
    let expected: Vec<f64> = vector_for("hello").iter().map(|x| *x as f64).collect();
    assert_eq!(floats(&raw[0]), expected);
}

#[tokio::test]
async fn only_the_models_own_dimension_is_allowed() {
    let app = app(Mock::new());
    let (s, v) = call(&app, "POST", "/v1/embeddings", serde_json::json!({"input": "hi", "dimensions": 8}), None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(floats(&v["data"][0]["embedding"]).len(), 8);
    for d in [4, 5, 16, 0] {
        let (s, body) = call(&app, "POST", "/v1/embeddings", serde_json::json!({"input": "hi", "dimensions": d}), None).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "dimensions {d}");
        assert!(body["error"]["message"].as_str().unwrap().contains("only supports 8"));
    }
}

#[tokio::test]
async fn bad_input_is_a_400_not_a_silent_drop() {
    let app = app(Mock::new());
    let (s, b) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["ok", 5, "also ok"]}), None).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(b["error"]["message"].as_str().unwrap().contains("input 1"));
    for body in [serde_json::json!({"inputs": []}), serde_json::json!({"inputs": [""]}), serde_json::json!({"inputs": ["   "]})] {
        let (s, _) = call(&app, "POST", "/embed", body, None).await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
    }
}

#[tokio::test]
async fn limits_on_count_and_length() {
    let app = app_with(Mock::new(), RouterConfig::default(), EngineConfig { max_inputs_per_request: 3, max_chars_per_input: 10, ..Default::default() });
    let (s, _) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["a", "b", "c", "d"]}), None).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let (s, _) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["this is more than ten characters"]}), None).await;
    assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE);
}

#[tokio::test]
async fn too_long_is_refused_unless_truncation_is_asked_for() {
    let app = app(Mock::new());
    let long = vec!["word"; 30].join(" ");
    let (s, b) = call(&app, "POST", "/embed", serde_json::json!({"inputs": [long.clone()]}), None).await;
    assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(b["error"]["type"], "input_too_long");
    let (s, _) = call(&app, "POST", "/embed", serde_json::json!({"inputs": [long], "truncate": true}), None).await;
    assert_eq!(s, StatusCode::OK);
}

#[tokio::test]
async fn a_too_long_text_is_refused_at_once_and_does_not_touch_other_requests() {
    // batch mode with a long wait, so anything that reached the queue would share one backend call
    let mock = Mock::new();
    let app = app_with(mock.clone(), RouterConfig::default(), EngineConfig { batch: true, max_wait: Duration::from_millis(200), ..Default::default() });
    let long = vec!["word"; 30].join(" ");
    let (bad, good) = tokio::join!(
        call(&app, "POST", "/embed", serde_json::json!({"inputs": ["fine", long]}), None),
        call(&app, "POST", "/embed", serde_json::json!({"inputs": ["another caller's text"]}), None),
    );
    assert_eq!(mock.call_count.load(Ordering::SeqCst), 1, "one backend call, for the other caller's text only");
    assert_eq!(bad.0, StatusCode::PAYLOAD_TOO_LARGE);
    assert!(bad.1["error"]["message"].as_str().unwrap().contains("input 1"), "{}", bad.1);
    assert_eq!(good.0, StatusCode::OK, "{}", good.1);
    // The refused request is refused whole and at once (the long text is found when it is tokenized, before anything waits
    // for the model), so its other text was dropped with it: nothing was computed for a caller who had already been answered.
    let texts: Vec<String> = mock.calls.lock().unwrap().iter().flat_map(|c| c.1.clone()).collect();
    assert_eq!(texts, vec!["another caller's text".to_string()]);
    let (s, _) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["fine"]}), None).await;
    assert_eq!(s, StatusCode::OK);
}

#[tokio::test]
async fn openai_route_checks_the_model_and_reports_usage() {
    let app = app(Mock::new());
    let (s, _) = call(&app, "POST", "/v1/embeddings", serde_json::json!({"input": "hi", "model": "other/model"}), None).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    let (s, v) = call(&app, "POST", "/v1/embeddings", serde_json::json!({"input": ["one two three", "four"], "model": "test/model"}), None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["model"], "test/model");
    assert_eq!(v["data"][1]["index"], 1);
    assert_eq!(v["usage"]["prompt_tokens"], 4);
}

#[tokio::test]
async fn health_reflects_the_backend() {
    let mock = Mock::new();
    let app = app(mock.clone());
    let (s, b) = call(&app, "GET", "/health", serde_json::json!({}), None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(b["status"], "ready");
    mock.fail.store(true, Ordering::SeqCst);
    let (s, b) = call(&app, "GET", "/health", serde_json::json!({}), None).await;
    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(b["status"], "unavailable");
}

#[tokio::test]
async fn api_key_protects_everything_but_health() {
    let app = app_with(Mock::new(), RouterConfig { api_key: Some("s3cret".into()), ..Default::default() }, EngineConfig::default());
    let body = serde_json::json!({"inputs": ["hi"]});
    assert_eq!(call(&app, "POST", "/embed", body.clone(), None).await.0, StatusCode::UNAUTHORIZED);
    assert_eq!(call(&app, "POST", "/embed", body.clone(), Some("wrong!")).await.0, StatusCode::UNAUTHORIZED);
    assert_eq!(call(&app, "POST", "/embed", body.clone(), Some("s3cret")).await.0, StatusCode::OK);
    assert_eq!(call(&app, "GET", "/models", serde_json::json!({}), None).await.0, StatusCode::UNAUTHORIZED);
    assert_eq!(call(&app, "GET", "/health", serde_json::json!({}), None).await.0, StatusCode::OK);
}

#[tokio::test]
async fn models_lists_what_is_really_served() {
    let app = app(Mock::new());
    let (s, b) = call(&app, "GET", "/v1/models", serde_json::json!({}), None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(b["data"][0]["id"], "test/model");
    assert_eq!(b["data"][0]["dimension"], 8);
}

#[tokio::test]
async fn results_keep_the_order_of_the_inputs() {
    let app = app(Mock::new());
    let inputs: Vec<String> = (0..20).map(|i| format!("text {i}")).collect();
    let (_, v) = call(&app, "POST", "/embed", serde_json::json!({"inputs": inputs.clone(), "normalize": false}), None).await;
    for (i, t) in inputs.iter().enumerate() {
        let expected: Vec<f64> = vector_for(t).iter().map(|x| *x as f64).collect();
        assert_eq!(floats(&v[i]), expected, "input {i}");
    }
}

// ---- crash handling ----

#[tokio::test]
async fn a_panicking_backend_is_an_error_and_nobody_waits_forever() {
    let mock = Mock::new();
    let app = app(mock.clone());
    mock.panic.store(true, Ordering::SeqCst);
    for _ in 0..2 {
        // the second request is for the same text: a stale in-flight entry would make it wait forever
        let r = tokio::time::timeout(Duration::from_secs(5), call(&app, "POST", "/embed", serde_json::json!({"inputs": ["boom"]}), None)).await;
        let (s, body) = r.expect("a panic in the backend must not leave the request hanging");
        assert_eq!(s, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(body["error"]["type"], "backend_error");
    }
    mock.panic.store(false, Ordering::SeqCst);
    let (s, _) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["boom"]}), None).await;
    assert_eq!(s, StatusCode::OK, "the server keeps working after a backend panic");
}

#[tokio::test]
async fn waiters_on_the_same_text_all_get_the_failure() {
    let mock = Mock::slow(Duration::from_millis(100));
    let app = app(mock.clone());
    mock.fail.store(true, Ordering::SeqCst);
    let reqs = (0..5).map(|_| call(&app, "POST", "/embed", serde_json::json!({"inputs": ["same"]}), None));
    let results = tokio::time::timeout(Duration::from_secs(5), futures::future::join_all(reqs)).await.expect("no request may hang");
    assert!(results.iter().all(|(s, _)| *s == StatusCode::INTERNAL_SERVER_ERROR));
}

#[tokio::test]
async fn a_full_queue_is_a_503_with_retry_after() {
    let mock = Mock::slow(Duration::from_millis(300));
    let app = app_with(mock, RouterConfig::default(), EngineConfig { queue_depth: 1, max_batch_size: 1, ..Default::default() });
    let reqs = (0..12).map(|i| {
        let app = app.clone();
        async move {
            let req = Request::builder().method("POST").uri("/embed").header("content-type", "application/json")
                .body(Body::from(serde_json::json!({"inputs": [format!("text {i}")]}).to_string())).unwrap();
            app.oneshot(req).await.unwrap()
        }
    });
    let responses = tokio::time::timeout(Duration::from_secs(10), futures::future::join_all(reqs)).await.expect("overload must not hang");
    let rejected: Vec<_> = responses.iter().filter(|r| r.status() == StatusCode::SERVICE_UNAVAILABLE).collect();
    assert!(!rejected.is_empty(), "some of 12 simultaneous requests must be refused when the queue holds 1");
    assert!(rejected.iter().all(|r| r.headers().get("retry-after").is_some()));
    assert!(responses.iter().any(|r| r.status() == StatusCode::OK), "and some must still be served");
}

#[tokio::test]
async fn an_overloaded_server_refuses_texts_that_arrive_one_by_one() {
    // The model is busy and texts keep arriving one at a time (not all in one instant): once the few the server will
    // consider and the queue are full, the rest must be refused, not collected without limit.
    let mock = Mock::slow(Duration::from_millis(400));
    let app = app_with(mock.clone(), RouterConfig::default(), EngineConfig { queue_depth: 2, max_batch_size: 1, ..Default::default() });
    let mut handles = Vec::new();
    for i in 0..40 {
        let app = app.clone();
        handles.push(tokio::spawn(async move { call(&app, "POST", "/embed", serde_json::json!({"inputs": [format!("text {i}")]}), None).await.0 }));
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    let mut refused = 0;
    for h in handles {
        if tokio::time::timeout(Duration::from_secs(20), h).await.expect("no request may hang").unwrap() == StatusCode::SERVICE_UNAVAILABLE {
            refused += 1;
        }
    }
    // one running, two on the collector's list, two in the channel: 35 of the 40 are refused
    assert!(refused >= 25, "only {refused} of 40 were refused");
    // a refused text costs the server nothing: it is turned away before it is tokenized
    let tokenized = mock.tokenize_count.load(Ordering::SeqCst);
    assert!(tokenized <= 40 - refused, "{tokenized} texts were tokenized although {refused} of 40 were refused");
    assert!(mock.call_count.load(Ordering::SeqCst) <= 12, "the model was asked for {} texts", mock.call_count.load(Ordering::SeqCst));
}

#[tokio::test]
async fn work_nobody_is_waiting_for_is_not_computed() {
    let mock = Mock::slow(Duration::from_millis(300));
    let app = app(mock.clone());
    // the model starts on one text
    let running = tokio::spawn({
        let app = app.clone();
        async move { call(&app, "POST", "/embed", serde_json::json!({"inputs": ["text 0"]}), None).await.0 }
    });
    tokio::time::sleep(Duration::from_millis(30)).await;
    // five more callers arrive and then go away (disconnect) before their texts are started
    let gone: Vec<_> = (1..6)
        .map(|i| {
            let app = app.clone();
            tokio::spawn(async move { call(&app, "POST", "/embed", serde_json::json!({"inputs": [format!("text {i}")]}), None).await.0 })
        })
        .collect();
    tokio::time::sleep(Duration::from_millis(50)).await;
    for h in &gone {
        h.abort();
    }
    assert_eq!(running.await.unwrap(), StatusCode::OK);
    // give the abandoned texts every chance to run
    tokio::time::sleep(Duration::from_millis(700)).await;
    assert_eq!(mock.call_count.load(Ordering::SeqCst), 1, "only the text someone was waiting for was computed");
    // the same server is not left behind or confused: one of the abandoned texts, asked again, is computed now
    let (s, _) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["text 3"]}), None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(mock.call_count.load(Ordering::SeqCst), 2);
    let (s, _) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["text 0"]}), None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(mock.call_count.load(Ordering::SeqCst), 2, "and the text that did finish is in the cache");
}

#[tokio::test]
async fn a_question_is_seen_at_once_however_many_documents_are_waiting() {
    let mock = Mock::slow(Duration::from_millis(20));
    let app = app_with(mock.clone(), RouterConfig::default(), EngineConfig { short_tokens: 8, ..Default::default() });
    // an indexing job queues 200 documents; the model starts on the first
    let docs = tokio::spawn({
        let app = app.clone();
        let inputs: Vec<String> = (0..200).map(|i| format!("document number {i} {}", "with many more words ".repeat(3))).collect();
        async move { call(&app, "POST", "/embed", serde_json::json!({"inputs": inputs}), None).await.0 }
    });
    tokio::time::sleep(Duration::from_millis(30)).await;
    let (s, _) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["short question"]}), None).await;
    assert_eq!(s, StatusCode::OK);
    let position = mock.calls.lock().unwrap().iter().position(|c| c.1[0] == "short question").unwrap();
    assert!(position <= 3, "the question ran at position {position}: it waited behind documents");
    assert_eq!(docs.await.unwrap(), StatusCode::OK);
}

#[tokio::test]
async fn documents_are_ordered_by_tokens_not_by_bytes() {
    let mock = Mock::slow(Duration::from_millis(60));
    // with a limit of one token, both texts below count as documents
    let app = app_with(mock.clone(), RouterConfig::default(), EngineConfig { short_tokens: 1, ..Default::default() });
    let busy = tokio::spawn({
        let app = app.clone();
        async move { call(&app, "POST", "/embed", serde_json::json!({"inputs": ["keeps the model busy"]}), None).await.0 }
    });
    tokio::time::sleep(Duration::from_millis(20)).await;
    // few tokens but many bytes, against many tokens but few bytes
    let two_long_words = format!("{} {}", "x".repeat(300), "y".repeat(300));
    let ten_short_words = "a b c d e f g h i j".to_string();
    let (a, b) = tokio::join!(
        call(&app, "POST", "/embed", serde_json::json!({"inputs": [ten_short_words.clone()]}), None),
        call(&app, "POST", "/embed", serde_json::json!({"inputs": [two_long_words.clone()]}), None),
    );
    assert_eq!((a.0, b.0), (StatusCode::OK, StatusCode::OK));
    assert_eq!(busy.await.unwrap(), StatusCode::OK);
    let order: Vec<String> = mock.calls.lock().unwrap().iter().map(|c| c.1[0].clone()).collect();
    assert_eq!(order[1], two_long_words, "two tokens go before ten, whatever their size in bytes");
}

#[tokio::test]
async fn questions_are_answered_in_the_order_they_arrived() {
    let mock = Mock::slow(Duration::from_millis(60));
    let app = app(mock.clone());
    let busy = tokio::spawn({
        let app = app.clone();
        async move { call(&app, "POST", "/embed", serde_json::json!({"inputs": ["keeps the model busy"]}), None).await.0 }
    });
    tokio::time::sleep(Duration::from_millis(15)).await;
    // the longer question arrives first; a shorter one that arrives after it must not overtake it
    let longer = tokio::spawn({
        let app = app.clone();
        async move { call(&app, "POST", "/embed", serde_json::json!({"inputs": ["a question of nine words that came in first"]}), None).await.0 }
    });
    tokio::time::sleep(Duration::from_millis(15)).await;
    let (s, _) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["came second"]}), None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!((busy.await.unwrap(), longer.await.unwrap()), (StatusCode::OK, StatusCode::OK));
    let order: Vec<String> = mock.calls.lock().unwrap().iter().map(|c| c.1[0].clone()).collect();
    assert_eq!(order, ["keeps the model busy", "a question of nine words that came in first", "came second"]);
}

#[tokio::test]
async fn a_long_text_is_tokenized_off_the_request_and_still_answered() {
    let mock = Mock::new();
    let app = app(mock.clone());
    // over 2048 bytes: tokenized in the background
    let long = "word ".repeat(600);
    let (s, body) = call(&app, "POST", "/embed", serde_json::json!({"inputs": [long.clone()]}), None).await;
    assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE, "600 words do not fit and cutting was not allowed: {body}");
    let reqs = (0..4).map(|_| call(&app, "POST", "/embed", serde_json::json!({"inputs": [long.clone()], "truncate": true}), None));
    let results = futures::future::join_all(reqs).await;
    assert!(results.iter().all(|(s, _)| *s == StatusCode::OK));
    assert_eq!(mock.call_count.load(Ordering::SeqCst), 1, "four callers of the same long text share one computation");
    assert_eq!(mock.tokenize_count.load(Ordering::SeqCst), 2, "and it was tokenized once for them (and once for the refused request)");
}

#[tokio::test]
async fn the_same_new_text_asked_at_once_is_tokenized_once() {
    let mock = Mock::slow(Duration::from_millis(100));
    let app = app(mock.clone());
    let reqs = (0..8).map(|_| call(&app, "POST", "/embed", serde_json::json!({"inputs": ["same short text"]}), None));
    let results = futures::future::join_all(reqs).await;
    assert!(results.iter().all(|(s, _)| *s == StatusCode::OK));
    assert_eq!(mock.tokenize_count.load(Ordering::SeqCst), 1, "callers who join a text that is already on its way do no work of their own");
}

#[tokio::test]
async fn a_tokenizer_crash_fails_that_text_and_does_not_leave_it_stuck() {
    let mock = Mock::new();
    let app = app(mock.clone());
    for round in 0..2 {
        // the second round would wait for the request timeout if the first had left the text marked as "on its way"
        let (s, body) = tokio::time::timeout(Duration::from_secs(5), call(&app, "POST", "/embed", serde_json::json!({"inputs": ["a text with a TOKENIZER-BUG in it"]}), None))
            .await
            .unwrap_or_else(|_| panic!("round {round}: the request hung"));
        assert_eq!(s, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
    }
    let (s, _) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["a healthy text"]}), None).await;
    assert_eq!(s, StatusCode::OK, "the server keeps working");
}

#[tokio::test]
async fn a_slow_request_is_a_504() {
    let mock = Mock::slow(Duration::from_millis(1500));
    let app = app_with(mock, RouterConfig::default(), EngineConfig { request_timeout: Duration::from_millis(100), ..Default::default() });
    let (s, body) = call(&app, "POST", "/embed", serde_json::json!({"inputs": ["slow"]}), None).await;
    assert_eq!(s, StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(body["error"]["type"], "timeout");
}
