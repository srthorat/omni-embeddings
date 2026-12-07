use clap::{Parser, ValueEnum};
use omni_embeddings::backend::Backend;
use omni_embeddings::model::{known_family, ModelSpec, Pooling};
use omni_embeddings::native::{NativeBackend, Overrides};
use omni_embeddings::remote::RemoteBackend;
use omni_embeddings::routes::{create_router, RouterConfig};
use omni_embeddings::{Engine, EngineConfig};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

#[derive(Clone, Copy, ValueEnum, Debug)]
enum Mode {
    /// Run the model in this process.
    Native,
    /// Forward to a TEI-compatible server.
    Remote,
}

#[derive(Clone, Copy, ValueEnum, Debug)]
enum PoolingArg {
    Mean,
    Cls,
}

#[derive(Parser, Debug)]
#[command(name = "omni-embeddings", version, about = "Embedding server: runs bert/xlm-roberta encoders in-process, with cache, batching and OpenAI/TEI-compatible APIs")]
struct Args {
    #[arg(short, long, env = "PORT", default_value_t = 8000)]
    port: u16,
    /// Address to bind. Loopback by default: set OMNI_API_KEY before listening on anything else.
    #[arg(long, env = "HOST", default_value = "127.0.0.1")]
    host: String,
    /// Hugging Face model id, e.g. intfloat/multilingual-e5-base or BAAI/bge-m3.
    #[arg(short, long, env = "MODEL_ID")]
    model_id: String,
    #[arg(long, env = "OMNI_MODE", value_enum, default_value_t = Mode::Native)]
    mode: Mode,
    /// Directory with config.json, tokenizer.json and the weights. Default: download to the cache directory.
    #[arg(long, env = "MODEL_DIR")]
    model_dir: Option<PathBuf>,
    #[arg(long, env = "OMNI_CACHE_DIR", default_value = "./models")]
    model_cache_dir: PathBuf,
    /// Native mode: pooling, when the model is not one this server knows (e5: mean, bge-m3: cls).
    #[arg(long, env = "OMNI_POOLING", value_enum)]
    pooling: Option<PoolingArg>,
    #[arg(long, env = "OMNI_QUERY_PREFIX")]
    query_prefix: Option<String>,
    #[arg(long, env = "OMNI_PASSAGE_PREFIX")]
    passage_prefix: Option<String>,
    /// Remote mode: the TEI /embed URL.
    #[arg(long, env = "OMNI_BACKEND_URL")]
    backend_url: Option<String>,
    /// Remote mode: the model's output size and context (the remote server does not say).
    #[arg(long, env = "OMNI_REMOTE_DIMENSION")]
    remote_dimension: Option<usize>,
    #[arg(long, env = "OMNI_REMOTE_MAX_TOKENS", default_value_t = 512)]
    remote_max_tokens: usize,
    #[arg(long, env = "OMNI_BACKEND_TIMEOUT_SECS", default_value_t = 30)]
    backend_timeout_secs: u64,
    #[arg(long, env = "OMNI_BACKEND_RETRIES", default_value_t = 2)]
    backend_retries: usize,
    /// Most padded tokens run through the model at once.
    #[arg(long, env = "MAX_BATCH_TOKENS", default_value_t = 8192)]
    max_batch_tokens: usize,
    #[arg(long, env = "MAX_BATCH_SIZE", default_value_t = 64)]
    max_batch_size: usize,
    #[arg(long, env = "OMNI_MAX_WAIT_MS", default_value_t = 3)]
    max_wait_ms: u64,
    /// Batches computed at the same time (inference already uses every core, so 1 is usually right).
    #[arg(long, env = "OMNI_WORKERS", default_value_t = 1)]
    workers: usize,
    #[arg(long, env = "OMNI_CACHE_SIZE", default_value_t = 100_000)]
    cache_size: u64,
    /// Require `Authorization: Bearer <key>` on every route except /health.
    #[arg(long, env = "OMNI_API_KEY")]
    api_key: Option<String>,
    #[arg(long, env = "OMNI_MAX_INPUTS", default_value_t = 256)]
    max_inputs: usize,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::registry()
        .with(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "omni_embeddings=info,tower_http=info".into()))
        .with(tracing_subscriber::fmt::layer())
        .init();
    let args = Args::parse();

    let backend: Arc<dyn Backend> = match args.mode {
        Mode::Native => {
            let dir = omni_embeddings::download::ensure_model_dir(&args.model_id, args.model_dir.clone(), &args.model_cache_dir).await?;
            let over = Overrides {
                pooling: args.pooling.map(|p| match p { PoolingArg::Mean => Pooling::Mean, PoolingArg::Cls => Pooling::Cls }),
                query_prefix: args.query_prefix.clone(),
                passage_prefix: args.passage_prefix.clone(),
            };
            let (id, bt, w) = (args.model_id.clone(), args.max_batch_tokens, args.workers);
            tracing::info!("loading {id} from {}", dir.display());
            Arc::new(tokio::task::spawn_blocking(move || NativeBackend::load(&id, &dir, over, bt, w)).await??)
        }
        Mode::Remote => {
            let url = args.backend_url.clone().ok_or_else(|| anyhow::anyhow!("--backend-url is required in remote mode"))?;
            let dimension = args.remote_dimension.ok_or_else(|| anyhow::anyhow!("--remote-dimension is required in remote mode"))?;
            let family = known_family(&args.model_id);
            let spec = ModelSpec {
                id: args.model_id.clone(),
                dimension,
                max_tokens: args.remote_max_tokens,
                pooling: Pooling::Mean,
                query_prefix: args.query_prefix.clone().or_else(|| family.as_ref().map(|f| f.query_prefix.to_string())).unwrap_or_default(),
                passage_prefix: args.passage_prefix.clone().or_else(|| family.as_ref().map(|f| f.passage_prefix.to_string())).unwrap_or_default(),
                matryoshka_dims: vec![],
            };
            Arc::new(RemoteBackend::new(spec, url, Duration::from_secs(args.backend_timeout_secs), args.backend_retries))
        }
    };
    tracing::info!("serving {} — {}", backend.spec().id, backend.describe());

    let engine = Arc::new(Engine::new(
        backend,
        EngineConfig { max_inputs_per_request: args.max_inputs, max_batch_size: args.max_batch_size, max_wait: Duration::from_millis(args.max_wait_ms), cache_capacity: args.cache_size, ..Default::default() },
    ));
    if args.api_key.is_none() && args.host != "127.0.0.1" && args.host != "localhost" && args.host != "::1" {
        tracing::warn!("listening on {} without OMNI_API_KEY: anyone who can reach this port can use the server", args.host);
    }
    let app = create_router(engine, RouterConfig { api_key: args.api_key.clone(), ..Default::default() });
    let addr = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!("listening on http://{addr}");
    axum::serve(listener, app).await?;
    Ok(())
}
