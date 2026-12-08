use crate::engine::Engine;
use crate::error::EmbedError;
use base64::Engine as _;
use axum::{
    extract::{DefaultBodyLimit, Request, State},
    http::{header, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Json, Response},
    routing::{get, post},
    Router,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tower::limit::ConcurrencyLimitLayer;

#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<Engine>,
    /// When set, every route except /health needs `Authorization: Bearer <key>`.
    pub api_key: Option<Arc<str>>,
}

pub struct RouterConfig {
    pub api_key: Option<String>,
    pub max_body_bytes: usize,
    pub max_concurrent_requests: usize,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self { api_key: None, max_body_bytes: 8 * 1024 * 1024, max_concurrent_requests: 256 }
    }
}

pub fn create_router(engine: Arc<Engine>, cfg: RouterConfig) -> Router {
    let state = AppState { engine, api_key: cfg.api_key.map(|k| k.into()) };
    Router::new()
        .route("/v1/embeddings", post(openai_embeddings))
        .route("/embed", post(tei_embed))
        .route("/models", get(models))
        .route("/v1/models", get(models))
        .layer(middleware::from_fn_with_state(state.clone(), auth))
        .layer(DefaultBodyLimit::max(cfg.max_body_bytes))
        .layer(ConcurrencyLimitLayer::new(cfg.max_concurrent_requests))
        // /health is added after the limits, so a supervisor still gets an answer while the server is saturated
        .route("/health", get(health))
        .with_state(state)
}

async fn auth(State(state): State<AppState>, req: Request, next: Next) -> Response {
    if let Some(key) = &state.api_key {
        if req.uri().path() != "/health" {
            let given = req.headers().get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer "));
            // constant-time compare, so response time does not leak how much of the key matched
            let ok = given.map(|g| g.len() == key.len() && g.bytes().zip(key.bytes()).fold(0u8, |a, (x, y)| a | (x ^ y)) == 0).unwrap_or(false);
            if !ok {
                return EmbedError::Unauthorized.into_response();
            }
        }
    }
    next.run(req).await
}

async fn health(State(state): State<AppState>) -> Response {
    let spec = state.engine.spec();
    let ready = state.engine.ready().await;
    // no cache sync here: a probe must not run cache maintenance, so these counts can lag a little
    let (hits, misses, entries) = state.engine.batcher.cache.stats();
    let total = hits + misses;
    let body = serde_json::json!({
        "status": if ready.is_ok() { "ready" } else { "unavailable" },
        "error": ready.as_ref().err().map(|e| e.to_string()),
        "backend": state.engine.batcher.backend.describe(),
        "model_id": spec.id,
        "dimension": spec.dimension,
        "max_tokens": spec.max_tokens,
        "cache": {"entries": entries, "hits": hits, "misses": misses, "hit_rate": if total > 0 { hits as f64 / total as f64 } else { 0.0 },
            // results that could not be written to the cache file (the disk stalled or a write failed); 0 when all is well
            "not_saved_to_file": state.engine.batcher.cache.dropped()},
    });
    let code = if ready.is_ok() { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE };
    (code, Json(body)).into_response()
}

async fn models(State(state): State<AppState>) -> Json<serde_json::Value> {
    let spec = state.engine.spec();
    Json(serde_json::json!({"object": "list", "data": [{"id": spec.id, "object": "model", "owned_by": "local", "dimension": spec.dimension,
        "max_tokens": spec.max_tokens, "supported_dimensions": [spec.dimension]}]}))
}

#[derive(Deserialize)]
#[serde(untagged)]
enum OneOrMany {
    One(String),
    Many(Vec<serde_json::Value>),
}

fn check_input_type(t: Option<&str>) -> Result<(), EmbedError> {
    match t.map(str::to_ascii_lowercase).as_deref() {
        None | Some("query") | Some("passage") | Some("document") => Ok(()),
        Some(other) => Err(EmbedError::BadRequest(format!("input_type must be \"query\" or \"passage\", got {other:?}"))),
    }
}

fn strings(input: OneOrMany) -> Result<Vec<String>, EmbedError> {
    match input {
        OneOrMany::One(s) => Ok(vec![s]),
        OneOrMany::Many(list) => list
            .into_iter()
            .enumerate()
            .map(|(i, v)| match v {
                serde_json::Value::String(s) => Ok(s),
                _ => Err(EmbedError::BadRequest(format!("input {i} is not a string"))),
            })
            .collect(),
    }
}

#[derive(Deserialize)]
struct OpenAIRequest {
    input: OneOrMany,
    model: Option<String>,
    dimensions: Option<usize>,
    /// Accepted for compatibility ("query" or "passage"). bge-m3 treats both the same, so it changes nothing.
    input_type: Option<String>,
    /// Extension: cut a text that is too long instead of refusing it (default: refuse).
    #[serde(default)]
    truncate: bool,
    /// "float" (default) or "base64". Kept as text so a wrong value gets our own 400 message.
    encoding_format: Option<String>,
}

/// One vector, in the form the client asked for.
#[derive(Serialize)]
#[serde(untagged)]
enum Embedding {
    Float(Vec<f32>),
    /// The vector's little-endian f32 bytes in base64, as the OpenAI API returns them.
    Base64(String),
}

#[derive(Clone, Copy)]
enum Encoding {
    Float,
    Base64,
}

impl Encoding {
    fn parse(format: Option<&str>) -> Result<Self, EmbedError> {
        match format {
            None | Some("float") => Ok(Encoding::Float),
            Some("base64") => Ok(Encoding::Base64),
            Some(other) => Err(EmbedError::BadRequest(format!("encoding_format must be \"float\" or \"base64\", got {other:?}"))),
        }
    }

    fn encode(self, vector: Vec<f32>) -> Embedding {
        match self {
            Encoding::Float => Embedding::Float(vector),
            Encoding::Base64 => {
                let bytes: Vec<u8> = vector.iter().flat_map(|x| x.to_le_bytes()).collect();
                Embedding::Base64(base64::engine::general_purpose::STANDARD.encode(bytes))
            }
        }
    }
}

#[derive(Serialize)]
struct OpenAIItem {
    object: &'static str,
    index: usize,
    embedding: Embedding,
}

#[derive(Serialize)]
struct OpenAIUsage {
    prompt_tokens: usize,
    total_tokens: usize,
}

// Typed, not `json!`: that would turn every f32 into an f64 `Value`, printed with about twice the digits.
#[derive(Serialize)]
struct OpenAIResponse {
    object: &'static str,
    data: Vec<OpenAIItem>,
    model: String,
    usage: OpenAIUsage,
}

async fn openai_embeddings(State(state): State<AppState>, Json(req): Json<OpenAIRequest>) -> Result<Json<OpenAIResponse>, EmbedError> {
    let served = state.engine.spec().id.clone();
    if let Some(m) = &req.model {
        if m != &served {
            return Err(EmbedError::NotFound(format!("this server serves {served:?}, not {m:?}")));
        }
    }
    check_input_type(req.input_type.as_deref())?;
    let encoding = Encoding::parse(req.encoding_format.as_deref())?;
    let out = state.engine.embed(strings(req.input)?, req.dimensions, true, req.truncate).await?;
    let data = out.vectors.into_iter().enumerate().map(|(index, v)| OpenAIItem { object: "embedding", index, embedding: encoding.encode(v) }).collect();
    Ok(Json(OpenAIResponse { object: "list", data, model: served, usage: OpenAIUsage { prompt_tokens: out.tokens, total_tokens: out.tokens } }))
}

#[derive(Deserialize)]
struct TeiRequest {
    inputs: OneOrMany,
    #[serde(default = "yes")]
    normalize: bool,
    #[serde(default)]
    truncate: bool,
    input_type: Option<String>,
    dimensions: Option<usize>,
}

fn yes() -> bool {
    true
}

async fn tei_embed(State(state): State<AppState>, Json(req): Json<TeiRequest>) -> Result<Json<Vec<Vec<f32>>>, EmbedError> {
    check_input_type(req.input_type.as_deref())?;
    let out = state.engine.embed(strings(req.inputs)?, req.dimensions, req.normalize, req.truncate).await?;
    Ok(Json(out.vectors))
}
