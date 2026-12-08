#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

use clap::Parser;
use omni_embeddings::backend::Backend;
use omni_embeddings::download::ensure_model_files;
use omni_embeddings::onnx::OnnxBackend;
use omni_embeddings::routes::{create_router, RouterConfig};
use omni_embeddings::{Engine, EngineConfig};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;
use tower_http::trace::TraceLayer;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

#[derive(Parser, Debug)]
#[command(name = "omni-embeddings", version, about = "Embedding server for BAAI/bge-m3 (int8 ONNX) with cache, batching and OpenAI/TEI-compatible APIs")]
struct Args {
    #[arg(short, long, env = "PORT", default_value_t = 8000)]
    port: u16,
    /// Address to bind. Loopback by default: set OMNI_API_KEY before listening on anything else.
    #[arg(long, env = "HOST", default_value = "127.0.0.1")]
    host: String,
    /// Where the model files are kept (downloaded here on first start, checked against a pinned checksum).
    #[arg(long, env = "MODEL_DIR", default_value = "./models/bge-m3-int8")]
    model_dir: PathBuf,
    /// Never download: fail at start-up if a model file is missing.
    #[arg(long, env = "OMNI_OFFLINE")]
    offline: bool,
    /// Threads ONNX Runtime may use. Default: all cores.
    #[arg(long, env = "OMNI_THREADS")]
    threads: Option<usize>,
    /// Let the runtime's worker threads sleep between the steps of an inference. Saves CPU while embedding, but with
    /// several threads a text takes about half as long again.
    #[arg(long, env = "OMNI_NO_SPIN")]
    no_spin: bool,
    /// Compute every token in the model's last layer, as the model file is written. By default only the first token is
    /// computed there, because the vector is taken from that token alone: a few percent faster, and the vector differs
    /// very slightly (cosine about 0.9995). Use the same setting for indexing and for querying.
    #[arg(long, env = "OMNI_FULL_LAST_LAYER")]
    full_last_layer: bool,
    /// Most padded tokens run through the model at once.
    #[arg(long, env = "MAX_BATCH_TOKENS", default_value_t = 8192)]
    max_batch_tokens: usize,
    #[arg(long, env = "MAX_BATCH_SIZE", default_value_t = 64)]
    max_batch_size: usize,
    /// Run texts that wait together as one padded batch. Off by default: texts run one at a time, questions (in arrival order) ahead of documents (shortest first), so a
    /// question is not kept behind a long document and a vector never depends on its batch.
    #[arg(long, env = "OMNI_BATCH")]
    batch: bool,
    /// With --batch: extra milliseconds to wait for more texts before starting a batch.
    #[arg(long, env = "OMNI_MAX_WAIT_MS", default_value_t = 0)]
    max_wait_ms: u64,
    /// Without --batch: milliseconds a text may be overtaken by shorter ones before it goes next.
    #[arg(long, env = "OMNI_MAX_STARVE_MS", default_value_t = 10_000)]
    max_starve_ms: u64,
    /// Load a second copy of the model for short texts, so a question runs beside a long document instead of waiting for
    /// it. Costs about 0.65 GB more memory. Not used with --batch. The same as --fast-lanes 1.
    #[arg(long, env = "OMNI_FAST_LANE")]
    fast_lane: bool,
    /// Extra copies of the model for short texts, one thread each (about 0.65 GB apiece). With several cores, questions
    /// that arrive together then run side by side instead of one after another.
    #[arg(long, env = "OMNI_FAST_LANES", default_value_t = 0)]
    fast_lanes: usize,
    /// Texts of at most this many tokens count as short (questions): they may use a fast lane and are grouped together.
    #[arg(long, env = "OMNI_SHORT_TOKENS", default_value_t = 64)]
    short_tokens: usize,
    /// Most questions (short texts) that are waiting together to run as one batch. Default: 32 with several threads,
    /// 1 with one thread (batching gains nothing there). 1 keeps every vector independent of what it was queued with.
    #[arg(long, env = "OMNI_GROUP_QUESTIONS")]
    group_questions: Option<usize>,
    /// Most documents (long texts) that are waiting together to run as one batch. Default: 8 with several threads and a
    /// fast lane (questions then run beside the batch), otherwise 1 so a question never waits for more than one document.
    #[arg(long, env = "OMNI_GROUP_DOCUMENTS")]
    group_documents: Option<usize>,
    /// Cache: treat texts that differ only in case, spacing or end punctuation as the same text (an approximation).
    #[arg(long, env = "OMNI_CACHE_LOOSE_MATCH")]
    cache_loose_match: bool,
    /// No longer used (the main lane runs one group at a time; see --fast-lanes). Accepted so existing deployments still start.
    #[arg(long, env = "OMNI_WORKERS", hide = true)]
    workers: Option<usize>,
    /// Replaced by --short-tokens. Accepted so existing deployments still start.
    #[arg(long, env = "OMNI_FAST_LANE_BYTES", hide = true)]
    fast_lane_bytes: Option<usize>,
    /// Texts allowed to wait for a batch before new ones are refused with 503.
    #[arg(long, env = "OMNI_QUEUE_DEPTH", default_value_t = 1024)]
    queue_depth: usize,
    #[arg(long, env = "OMNI_CACHE_SIZE", default_value_t = 100_000)]
    cache_size: u64,
    /// Seconds an unused cached result is kept. 0: until the cache is full.
    #[arg(long, env = "OMNI_CACHE_TTL_SECS", default_value_t = 0)]
    cache_ttl_secs: u64,
    /// Keep cached results in this file, so they survive a restart.
    #[arg(long, env = "OMNI_CACHE_FILE")]
    cache_file: Option<PathBuf>,
    /// A text file with one text per line (common questions) to embed at start-up, so the first caller gets a cached answer.
    #[arg(long, env = "OMNI_WARM_FILE")]
    warm_file: Option<PathBuf>,
    /// Require `Authorization: Bearer <key>` on every route except /health.
    #[arg(long, env = "OMNI_API_KEY")]
    api_key: Option<String>,
    #[arg(long, env = "OMNI_MAX_INPUTS", default_value_t = 256)]
    max_inputs: usize,
    /// A request that takes longer than this is answered with 504.
    #[arg(long, env = "OMNI_REQUEST_TIMEOUT_SECS", default_value_t = 120)]
    request_timeout_secs: u64,
    /// On shutdown, how long requests already running may take to finish.
    #[arg(long, env = "OMNI_SHUTDOWN_GRACE_SECS", default_value_t = 20)]
    shutdown_grace_secs: u64,
}

/// On shutdown, how long writing the queued cache entries to the file may take.
const CACHE_CLOSE_TIMEOUT: Duration = Duration::from_secs(30);

/// Why the server stopped.
#[derive(Clone)]
enum Stop {
    /// SIGINT or SIGTERM: a normal stop.
    Signal,
    /// The model or the batching task failed: exit non-zero so the supervisor restarts a clean process.
    Failed(String),
}

/// The signals that ask the server to stop. The listeners are made once and kept: a signal that arrives while no
/// listener exists is never seen.
#[cfg(unix)]
struct Signals {
    term: Option<tokio::signal::unix::Signal>,
    int: Option<tokio::signal::unix::Signal>,
}

#[cfg(unix)]
impl Signals {
    fn new() -> Self {
        use tokio::signal::unix::{signal, SignalKind};
        let listen = |kind, name: &str| match signal(kind) {
            Ok(s) => Some(s),
            Err(e) => {
                tracing::warn!("cannot listen for {name} ({e}); it will not stop the server cleanly");
                None
            }
        };
        Self { term: listen(SignalKind::terminate(), "SIGTERM"), int: listen(SignalKind::interrupt(), "SIGINT (Ctrl-C)") }
    }

    /// Returns when SIGTERM or SIGINT has arrived, including one that arrived while nobody was waiting here.
    async fn recv(&mut self) {
        async fn one(s: &mut Option<tokio::signal::unix::Signal>) {
            // a listener that is missing or has ended never fires
            let fired = match s {
                Some(s) => s.recv().await.is_some(),
                None => false,
            };
            if !fired {
                std::future::pending::<()>().await;
            }
        }
        tokio::select! {
            _ = one(&mut self.term) => {}
            _ = one(&mut self.int) => {}
        }
    }
}

#[cfg(not(unix))]
struct Signals {
    ctrl_c: std::pin::Pin<Box<dyn std::future::Future<Output = std::io::Result<()>> + Send>>,
}

#[cfg(not(unix))]
impl Signals {
    fn new() -> Self {
        Self { ctrl_c: Box::pin(tokio::signal::ctrl_c()) }
    }

    /// Returns when Ctrl-C has been pressed. The one future is kept between calls, so its listener stays registered.
    async fn recv(&mut self) {
        if let Err(e) = self.ctrl_c.as_mut().await {
            tracing::warn!("cannot listen for Ctrl-C ({e}); it will not stop the server cleanly");
            std::future::pending::<()>().await;
        }
    }
}

fn main() -> ExitCode {
    tracing_subscriber::registry()
        .with(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "omni_embeddings=info,tower_http=info".into()))
        .with(tracing_subscriber::fmt::layer())
        .init();
    // a panic in any thread is logged with its location instead of disappearing into stderr
    std::panic::set_hook(Box::new(|info| {
        let location = info.location().map(|l| format!("{}:{}", l.file(), l.line())).unwrap_or_default();
        tracing::error!("panic at {location}: {info}");
    }));

    let runtime = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
        Ok(rt) => rt,
        Err(e) => {
            tracing::error!("cannot start the async runtime: {e}");
            return ExitCode::from(1);
        }
    };
    let code = match runtime.block_on(run(Args::parse())) {
        Ok(code) => code,
        Err(e) => {
            tracing::error!("{e:#}");
            ExitCode::from(1)
        }
    };
    // Dropping the runtime would wait without limit for a blocking task that is still running (a write to a stalled disk,
    // for one). The server has already drained its requests and tried to flush the cache: leave after a short wait.
    runtime.shutdown_timeout(Duration::from_secs(5));
    code
}

async fn run(args: Args) -> anyhow::Result<ExitCode> {
    if args.workers.is_some() {
        tracing::warn!("--workers / OMNI_WORKERS is no longer used and is ignored; use --fast-lanes to run short texts beside the main lane");
    }
    if args.fast_lane_bytes.is_some() {
        tracing::warn!("--fast-lane-bytes / OMNI_FAST_LANE_BYTES is no longer used and is ignored; the threshold is now in tokens: --short-tokens (default 64)");
    }
    if args.queue_depth < args.max_inputs {
        tracing::warn!("--queue-depth {} is smaller than --max-inputs {}: using {} so that a full request can be queued", args.queue_depth, args.max_inputs, args.max_inputs);
    }
    let files = ensure_model_files(&args.model_dir, args.offline).await?;
    let threads = args.threads.unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1));
    tracing::info!("loading the model with {threads} threads");
    let (bt, fl) = (args.max_batch_tokens, if args.batch { 0 } else { args.fast_lanes.max(usize::from(args.fast_lane)) });
    // loading also runs a self-test embedding: a model that loads but gives bad vectors stops the server here
    let spin = !args.no_spin;
    let trim = !args.full_last_layer;
    let backend = tokio::task::spawn_blocking(move || OnnxBackend::load(&files, threads, bt, fl, spin, trim)).await??;
    // results kept in the cache file belong to one way of running the model
    let fingerprint = if backend.is_trimmed() { format!("{}+first-token-last-layer", omni_embeddings::download::MODEL.sha256) } else { omni_embeddings::download::MODEL.sha256.to_string() };
    let backend: Arc<dyn Backend> = Arc::new(backend);
    tracing::info!("serving {} — {}", backend.spec().id, backend.describe());

    let engine = Arc::new(Engine::new(
        backend,
        EngineConfig {
            max_inputs_per_request: args.max_inputs,
            max_batch_size: args.max_batch_size,
            max_wait: Duration::from_millis(args.max_wait_ms),
            batch: args.batch,
            max_starve: Duration::from_millis(args.max_starve_ms),
            cache_loose: args.cache_loose_match,
            short_tokens: args.short_tokens,
            group_short: args.group_questions.unwrap_or(if threads > 1 { 32 } else { 1 }),
            group_long: args.group_documents.unwrap_or(if threads > 1 && fl > 0 { 8 } else { 1 }),
            // one request may carry `max_inputs` texts, and they are queued in one step: a smaller queue could never take it
            queue_depth: args.queue_depth.max(args.max_inputs),
            request_timeout: Duration::from_secs(args.request_timeout_secs),
            cache_capacity: args.cache_size,
            cache_ttl_secs: args.cache_ttl_secs,
            ..Default::default()
        },
    ));
    if let Some(path) = args.cache_file.clone() {
        let loaded = engine.batcher.cache.restore(path.clone(), &fingerprint, engine.spec().dimension).await;
        tracing::info!("cache file {}: {loaded} results loaded", path.display());
    }
    if let Some(path) = args.warm_file.clone() {
        // in the background: the server answers while the common questions are being embedded
        let engine = engine.clone();
        tokio::spawn(async move {
            let text = match tokio::fs::read_to_string(&path).await {
                Ok(t) => t,
                Err(e) => {
                    tracing::warn!("cannot read the warm file {}: {e}", path.display());
                    return;
                }
            };
            let lines: Vec<String> = text.lines().map(str::trim).filter(|l| !l.is_empty()).map(String::from).collect();
            let mut done = 0usize;
            for chunk in lines.chunks(16) {
                match engine.embed(chunk.to_vec(), None, true, true).await {
                    Ok(_) => done += chunk.len(),
                    Err(e) => tracing::warn!("warm file: {e}"),
                }
            }
            tracing::info!("warm file {}: {done} of {} texts are in the cache", path.display(), lines.len());
        });
    }
    if args.api_key.is_none() && !["127.0.0.1", "localhost", "::1"].contains(&args.host.as_str()) {
        tracing::warn!("listening on {} without OMNI_API_KEY: anyone who can reach this port can use the server", args.host);
    }
    let app = create_router(engine.clone(), RouterConfig { api_key: args.api_key.clone(), ..Default::default() }).layer(TraceLayer::new_for_http());
    let addr = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&addr).await.map_err(|e| anyhow::anyhow!("cannot listen on {addr}: {e}"))?;
    tracing::info!("listening on http://{addr}");

    // Two ways to stop: a signal, or the engine reporting that it can no longer serve.
    let (stop_tx, mut stop_rx) = tokio::sync::watch::channel::<Option<Stop>>(None);
    // The listeners exist from here until the watcher ends, so a signal during a health check is kept for the next wait.
    let mut signals = Signals::new();
    tokio::spawn({
        let engine = engine.clone();
        async move {
            let second = Duration::from_secs(1);
            let mut health = tokio::time::interval_at(tokio::time::Instant::now() + second, second);
            // after a slow check, wait a full second again instead of catching up with a burst of checks
            health.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            let stop = loop {
                tokio::select! {
                    biased; // a signal wins over a health check that is due at the same moment
                    _ = signals.recv() => break Stop::Signal,
                    _ = health.tick() => {
                        if let Err(e) = engine.ready().await {
                            break Stop::Failed(e.to_string());
                        }
                    }
                }
            };
            let _ = stop_tx.send(Some(stop));
        }
    });

    let mut graceful_rx = stop_rx.clone();
    let graceful = async move {
        let _ = graceful_rx.wait_for(|v| v.is_some()).await;
    };
    let mut server = tokio::spawn(async move { axum::serve(listener, app).with_graceful_shutdown(graceful).await });

    let stop = tokio::select! {
        changed = stop_rx.wait_for(|v| v.is_some()) => match changed {
            Ok(v) => v.clone().unwrap_or(Stop::Signal),
            Err(_) => Stop::Failed("the stop watcher ended unexpectedly".into()),
        },
        ended = &mut server => {
            // the server returned before anyone asked it to stop: it failed
            return match ended {
                Ok(Ok(())) => Err(anyhow::anyhow!("the HTTP server stopped unexpectedly")),
                Ok(Err(e)) => Err(anyhow::anyhow!("the HTTP server failed: {e}")),
                Err(e) => Err(anyhow::anyhow!("the HTTP server task crashed: {e}")),
            };
        }
    };

    match &stop {
        Stop::Signal => tracing::info!("stopping: signal received; finishing running requests (up to {} s)", args.shutdown_grace_secs),
        Stop::Failed(why) => tracing::error!("stopping: {why}; finishing running requests (up to {} s), then exiting for a restart", args.shutdown_grace_secs),
    }
    match tokio::time::timeout(Duration::from_secs(args.shutdown_grace_secs), &mut server).await {
        Ok(Ok(Ok(()))) => tracing::info!("stopped cleanly"),
        Ok(Ok(Err(e))) => tracing::warn!("server error while stopping: {e}"),
        Ok(Err(e)) => tracing::warn!("server task failed while stopping: {e}"),
        Err(_) => tracing::warn!("grace period over: stopping with requests still running"),
    }
    // After the drain, so the results of the last requests are in the file too. Bounded: a stalled disk must not hold up the exit.
    match tokio::time::timeout(CACHE_CLOSE_TIMEOUT, engine.batcher.cache.close()).await {
        Ok(true) => tracing::info!("cache file flushed to disk"),
        Ok(false) if args.cache_file.is_some() => tracing::warn!("the cache file was not flushed: it could not be used at start-up, or a write failed earlier (see above)"),
        Ok(false) => {}
        Err(_) => tracing::warn!("the cache file could not be flushed in {} s; the newest results may be missing from it", CACHE_CLOSE_TIMEOUT.as_secs()),
    }
    Ok(match stop {
        Stop::Signal => ExitCode::SUCCESS,
        Stop::Failed(_) => ExitCode::from(1),
    })
}
