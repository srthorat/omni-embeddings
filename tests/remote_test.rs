use axum::{extract::State, http::StatusCode, routing::post, Json, Router};
use omni_embeddings::backend::Backend;
use omni_embeddings::model::{InputKind, ModelSpec, Pooling};
use omni_embeddings::remote::RemoteBackend;
use omni_embeddings::EmbedError;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

fn spec() -> ModelSpec {
    ModelSpec { id: "m".into(), dimension: 4, max_tokens: 512, pooling: Pooling::Mean, query_prefix: "query: ".into(), passage_prefix: "passage: ".into(), matryoshka_dims: vec![] }
}

#[derive(Clone)]
struct Fake {
    mode: &'static str,
    hits: Arc<AtomicUsize>,
    seen: Arc<std::sync::Mutex<Vec<serde_json::Value>>>,
}

async fn serve(mode: &'static str) -> (String, Fake) {
    let fake = Fake { mode, hits: Arc::new(AtomicUsize::new(0)), seen: Arc::default() };
    async fn embed(State(f): State<Fake>, Json(body): Json<serde_json::Value>) -> axum::response::Response {
        use axum::response::IntoResponse;
        let n = f.hits.fetch_add(1, Ordering::SeqCst);
        f.seen.lock().unwrap().push(body.clone());
        let count = body["inputs"].as_array().unwrap().len();
        match f.mode {
            "ok" => Json(vec![vec![1.0f32, 2.0, 3.0, 4.0]; count]).into_response(),
            "flaky" if n == 0 => (StatusCode::SERVICE_UNAVAILABLE, "warming up").into_response(),
            "flaky" => Json(vec![vec![1.0f32, 2.0, 3.0, 4.0]; count]).into_response(),
            "short" => Json(vec![vec![0.5f32; 3]; count]).into_response(),
            "missing" => Json(vec![vec![0.5f32; 4]; count - 1]).into_response(),
            "garbage" => "not json".into_response(),
            _ => (StatusCode::INTERNAL_SERVER_ERROR, "boom").into_response(),
        }
    }
    let app = Router::new().route("/embed", post(embed)).with_state(fake.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (format!("http://{addr}/embed"), fake)
}

fn backend(url: String, retries: usize) -> RemoteBackend {
    RemoteBackend::new(spec(), url, Duration::from_secs(5), retries)
}

#[tokio::test]
async fn sends_prefixed_raw_requests() {
    let (url, fake) = serve("ok").await;
    let b = backend(url, 0);
    let out = b.embed(vec!["hello ".into()], InputKind::Query, true).await.unwrap();
    assert_eq!(out[0].vector, vec![1.0, 2.0, 3.0, 4.0]);
    let seen = fake.seen.lock().unwrap();
    assert_eq!(seen[0]["inputs"][0], "query: hello");
    assert_eq!(seen[0]["normalize"], false, "this server normalises, the backend must send raw vectors");
    assert_eq!(seen[0]["truncate"], true);
}

#[tokio::test]
async fn a_failing_first_attempt_is_retried() {
    let (url, fake) = serve("flaky").await;
    let b = backend(url, 2);
    assert!(b.embed(vec!["x".into()], InputKind::Passage, true).await.is_ok());
    assert_eq!(fake.hits.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn every_kind_of_bad_reply_is_an_error() {
    for mode in ["short", "missing", "garbage", "boom"] {
        let (url, _) = serve(mode).await;
        let r = backend(url, 0).embed(vec!["a".into(), "b".into()], InputKind::Passage, true).await;
        assert!(matches!(r, Err(EmbedError::Backend(_))), "mode {mode}: {:?}", r.err());
    }
}

#[tokio::test]
async fn an_unreachable_backend_is_an_error_and_not_ready() {
    let b = backend("http://127.0.0.1:9/embed".into(), 1);
    assert!(matches!(b.embed(vec!["a".into()], InputKind::Passage, true).await, Err(EmbedError::Backend(_))));
    assert!(matches!(b.ready().await, Err(EmbedError::Unavailable(_))));
}
