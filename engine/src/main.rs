//! VocalSynth — inference engine, Phase 0.
//! HTTP API: GET /v1/voices, POST /v1/render  (see SPECS.md section 4).

use std::sync::Arc;

use axum::{
    body::Bytes,
    extract::{DefaultBodyLimit, Query, State},
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};

use vocalsynth_engine::engine::{Engine, RenderError};
use vocalsynth_engine::phonemizer;
use vocalsynth_engine::llm::Llm;
use vocalsynth_engine::lyrics::MelodyNote;
use vocalsynth_engine::songwriter::{self, Song, WriteError};
use vocalsynth_engine::types::{ChordOut, LyricsRequest, LyricsResponse, PlainNote, RenderRequest, VoicesResponse};

#[derive(Clone)]
struct AppState {
    engine: Arc<Engine>,
    api_key: Option<String>,
    /// Lyrics LLM; `None` if no DeepInfra API key is set.
    llm: Option<Arc<Llm>>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info".into()),
        )
        .init();

    let engine = Engine::new()?;
    let api_key = std::env::var("VOCALSYNTH_API_KEY")
        .ok()
        .map(|k| k.trim().to_string())
        .filter(|k| !k.is_empty());
    if api_key.is_none() {
        tracing::warn!("VOCALSYNTH_API_KEY not set: API is running WITHOUT authentication.");
    }

    let llm = Llm::from_env()?.map(Arc::new);
    match &llm {
        Some(l) => tracing::info!("LLM lyrics enabled: {}", l.model),
        None => tracing::info!("no DeepInfra key: /v1/lyrics disabled"),
    }

    let state = AppState {
        engine: Arc::new(engine),
        api_key,
        llm,
    };

    let app = Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/v1/voices", get(list_voices))
        .route("/v1/rvc", get(list_rvc))
        .route("/v1/render", post(render))
        .route("/v1/phonemize", post(phonemize))
        .route("/v1/lyrics", post(write_lyrics))
        // Import singing voice: body is the full WAV (up to 300 MB, ~25 min stereo at 48 kHz).
        .route("/v1/transcribe", post(transcribe).layer(DefaultBodyLimit::max(300 * 1024 * 1024)))
        .with_state(state);

    let addr = std::env::var("VOCALSYNTH_ADDR").unwrap_or_else(|_| "0.0.0.0:8080".into());
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!("VocalSynth listening on http://{addr}");
    axum::serve(listener, app).with_graceful_shutdown(shutdown_signal()).await?;
    Ok(())
}

/// Waits for SIGINT or SIGTERM to shut down gracefully without interrupting in-flight renders.
async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
    tracing::info!("shutdown signal received, stopping server...");
}

/// Constant-time comparison of two byte slices (prevents timing leaks of the API key).
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Checks the `Authorization: Bearer <key>` header if `api_key` is configured.
fn check_auth(state: &AppState, headers: &HeaderMap) -> Result<(), StatusCode> {
    let Some(expected) = &state.api_key else {
        return Ok(()); // no key configured: auth not required
    };
    let ok = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .map(|t| constant_time_eq(t.as_bytes(), expected.as_bytes()))
        .unwrap_or(false);
    if ok {
        Ok(())
    } else {
        Err(StatusCode::UNAUTHORIZED)
    }
}

async fn list_voices(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<VoicesResponse>, StatusCode> {
    check_auth(&state, &headers)?;
    Ok(Json(VoicesResponse {
        voices: state.engine.voices().to_vec(),
    }))
}

async fn list_rvc(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, StatusCode> {
    check_auth(&state, &headers)?;
    Ok(Json(serde_json::json!({ "models": state.engine.rvc_models() })))
}

async fn render(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<RenderRequest>,
) -> Response {
    if let Err(code) = check_auth(&state, &headers) {
        return (code, "unauthorized").into_response();
    }
    if !state.engine.has_voice(&req.voice) {
        return (StatusCode::BAD_REQUEST, format!("unknown voice: {}", req.voice))
            .into_response();
    }
    if req.notes.is_empty() {
        return (StatusCode::BAD_REQUEST, "no notes provided").into_response();
    }

    // Synthesis is CPU/GPU intensive: run off the async runtime.
    let engine = state.engine.clone();
    let started = std::time::Instant::now();
    let result = tokio::task::spawn_blocking(move || {
        engine.render(&req.voice, &req.notes, req.sample_rate, &req.language, &req.expression, &req.curves)
    })
    .await;
    let audio = match result {
        Ok(Ok(a)) => a,
        Ok(Err(RenderError::BadRequest(msg))) => return (StatusCode::BAD_REQUEST, msg).into_response(),
        Ok(Err(RenderError::Internal(e))) => {
            tracing::error!("render error: {e:#}");
            return (StatusCode::INTERNAL_SERVER_ERROR, "render error").into_response();
        }
        Err(e) => {
            tracing::error!("render task aborted: {e}");
            return (StatusCode::INTERNAL_SERVER_ERROR, "render error").into_response();
        }
    };
    tracing::info!(
        "rendered {:.2}s of audio in {:.2}s",
        audio.samples.len() as f64 / audio.sample_rate as f64,
        started.elapsed().as_secs_f64()
    );
    match encode_wav(&audio.samples, audio.sample_rate) {
        Ok(bytes) => (
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, "audio/wav".to_string()),
                (header::HeaderName::from_static("x-audio-start-seconds"), format!("{:.4}", audio.start_s)),
            ],
            bytes,
        )
            .into_response(),
        Err(e) => {
            tracing::error!("error encoding wav: {e}");
            (StatusCode::INTERNAL_SERVER_ERROR, "render error").into_response()
        }
    }
}

fn melody(notes: &[PlainNote]) -> Vec<MelodyNote> {
    notes
        .iter()
        .map(|n| MelodyNote { start: n.start as f64, duration: n.duration as f64, midi: n.midi })
        .collect()
}

/// POST /v1/lyrics — the LLM writes lyrics for the melody, validated against the voice.
async fn write_lyrics(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<LyricsRequest>,
) -> Response {
    if let Err(code) = check_auth(&state, &headers) {
        return (code, "unauthorized").into_response();
    }
    let Some(llm) = state.llm.clone() else {
        return (StatusCode::SERVICE_UNAVAILABLE, "lyrics disabled: DeepInfra API key missing in the engine")
            .into_response();
    };
    if !state.engine.has_voice(&req.voice) {
        return (StatusCode::BAD_REQUEST, format!("unknown voice: {}", req.voice)).into_response();
    }
    // Without this check, a non-English voice (placeholder_tone) would waste 3 paid LLM calls.
    if let Err(e) = state.engine.word_vowels(&req.voice, "love") {
        return (StatusCode::BAD_REQUEST, format!("voice {:?} does not support English lyrics: {e}", req.voice)).into_response();
    }
    if req.notes.iter().chain(&req.chords).any(|n| !n.start.is_finite() || !n.duration.is_finite() || n.duration <= 0.0) {
        return (StatusCode::BAD_REQUEST, "some notes have invalid start time or duration").into_response();
    }
    if req.notes.iter().chain(&req.chords).any(|n| n.midi > 127) {
        return (StatusCode::BAD_REQUEST, "some MIDI notes are out of range (0..=127)").into_response();
    }
    let engine = state.engine.clone();
    let started = std::time::Instant::now();
    let result = tokio::task::spawn_blocking(move || {
        let (mel, acc) = (melody(&req.notes), melody(&req.chords));
        let song = Song {
            melody: &mel,
            accompaniment: &acc,
            style: &req.style,
            theme: &req.theme,
            tempo_bpm: req.tempo.filter(|t| t.is_finite() && *t > 0.0).map(|t| t as f64),
            phrase_gap_s: engine.frame_s(&req.voice),
        };
        songwriter::write(&llm, &song, |w| engine.word_vowels(&req.voice, w)).map(|w| (w, llm.model.clone()))
    })
    .await;
    match result {
        Ok(Ok((w, model))) => {
            tracing::info!("lyrics in {:.1}s, {} attempt(s): {}", started.elapsed().as_secs_f64(), w.attempts, w.lyrics.join(" "));
            Json(LyricsResponse {
                key: w.key.map(|k| k.name()),
                chords: w.chords.into_iter().map(|c| ChordOut { start: c.start, end: c.end, name: c.name }).collect(),
                lyrics: w.lyrics,
                attempts: w.attempts,
                model,
            })
            .into_response()
        }
        Ok(Err(WriteError::BadRequest(msg))) => (StatusCode::BAD_REQUEST, msg).into_response(),
        Ok(Err(WriteError::Unfit(errors))) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            format!(
                "the LLM did not produce fitting lyrics after {} attempts:\n- {}",
                songwriter::MAX_ATTEMPTS,
                errors.join("\n- ")
            ),
        )
            .into_response(),
        Ok(Err(WriteError::Llm(e))) => {
            tracing::error!("LLM: {e:#}");
            (StatusCode::BAD_GATEWAY, format!("LLM failure: {e}")).into_response()
        }
        Err(e) => {
            tracing::error!("lyrics task aborted: {e}");
            (StatusCode::INTERNAL_SERVER_ERROR, "error generating lyrics").into_response()
        }
    }
}

/// POST /v1/phonemize — debug: notes -> timed phonemes (no audio).
async fn phonemize(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<RenderRequest>,
) -> Response {
    if let Err(code) = check_auth(&state, &headers) {
        return (code, "unauthorized").into_response();
    }
    let mut notes: Vec<(f32, f32, &str)> = req
        .notes
        .iter()
        .map(|n| (n.start, n.duration, n.lyric.as_str()))
        .collect();
    notes.sort_by(|a, b| a.0.total_cmp(&b.0));
    let timed = phonemizer::distribute(&notes);
    Json(timed).into_response()
}

/// Encodes f32 [-1, 1] samples as in-memory 16-bit mono PCM WAV.
fn encode_wav(samples: &[f32], sample_rate: u32) -> anyhow::Result<Vec<u8>> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cursor = std::io::Cursor::new(Vec::<u8>::new());
    {
        let mut writer = hound::WavWriter::new(&mut cursor, spec)?;
        for &s in samples {
            let v = (s.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
            writer.write_sample(v)?;
        }
        writer.finalize()?;
    }
    Ok(cursor.into_inner())
}

#[derive(serde::Deserialize)]
struct TranscribeQuery {
    /// "es", "en", or empty to auto-detect.
    #[serde(default)]
    #[cfg_attr(not(feature = "transcribe"), allow(dead_code))]
    language: String,
}

/// RMVPE and Whisper are loaded lazily the first time a vocal is imported (~1 GB).
#[cfg(feature = "transcribe")]
fn transcriber() -> Result<&'static vocalsynth_engine::transcribe::Transcriber, String> {
    use std::sync::OnceLock;
    static T: OnceLock<Result<vocalsynth_engine::transcribe::Transcriber, String>> = OnceLock::new();
    T.get_or_init(|| vocalsynth_engine::transcribe::Transcriber::load_from_env().map_err(|e| format!("{e:#}")))
        .as_ref()
        .map_err(|e| e.clone())
}

/// POST /v1/transcribe?language=es — body: WAV. Returns notes, per-note lyrics, and pitch curve.
async fn transcribe(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<TranscribeQuery>,
    body: Bytes,
) -> Response {
    if let Err(code) = check_auth(&state, &headers) {
        return code.into_response();
    }
    #[cfg(not(feature = "transcribe"))]
    {
        let _ = (q, body);
        (StatusCode::NOT_IMPLEMENTED, "this engine was compiled without vocal import (feature `transcribe`)").into_response()
    }
    #[cfg(feature = "transcribe")]
    {
        let lang = match q.language.trim() {
            "" | "auto" => None,
            l => Some(l.to_string()),
        };
        let started = std::time::Instant::now();
        let result = tokio::task::spawn_blocking(move || -> Result<_, (StatusCode, String)> {
            let t = transcriber().map_err(|e| (StatusCode::SERVICE_UNAVAILABLE, format!("failed to load RMVPE/Whisper: {e}")))?;
            t.transcribe(&body, lang.as_deref()).map_err(|e| (StatusCode::BAD_REQUEST, format!("{e:#}")))
        })
        .await;
        match result {
            Ok(Ok(out)) => {
                tracing::info!(
                    "transcription: {:.1}s of audio, {} notes, {} words ({}) in {:.1}s",
                    out.duration,
                    out.notes.len(),
                    out.words.len(),
                    out.language,
                    started.elapsed().as_secs_f64()
                );
                Json(out).into_response()
            }
            Ok(Err((code, msg))) => {
                tracing::warn!("transcription failed: {msg}");
                (code, msg).into_response()
            }
            Err(e) => {
                tracing::error!("transcription task aborted: {e}");
                (StatusCode::INTERNAL_SERVER_ERROR, "transcription error").into_response()
            }
        }
    }
}
