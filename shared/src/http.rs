//! Blocking HTTP calls to the engine (never call from the audio thread).

use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde::Serialize;

use crate::api::{CurvePoint, LyricsRequest, LyricsResponse, RenderRequest, Voice, VoicesResponse};

/// Audio returned by /v1/render.
#[derive(Debug, Clone)]
pub struct Rendered {
    /// Mono, -1..1.
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    /// Song time in seconds at which `samples[0]` starts (may be < 0:
    /// the leading consonant of the first syllable sounds before time 0).
    pub start_s: f64,
    /// Raw WAV bytes as received (for saving without re-encoding).
    pub wav: Vec<u8>,
}

/// Note extracted from a sung vocal (seconds).
#[derive(Debug, Clone, serde::Deserialize)]
pub struct HeardNote {
    pub start: f64,
    pub duration: f64,
    pub midi: u8,
}

/// Response from /v1/transcribe: notes, one lyric token per note, and actual pitch contour.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct Transcription {
    pub language: String,
    pub duration: f64,
    pub notes: Vec<HeardNote>,
    pub lyrics: Vec<String>,
    #[serde(default)]
    pub pitch: Vec<CurvePoint>,
}

pub struct EngineClient {
    base: String,
    key: Option<String>,
    agent: ureq::Agent,
}

impl EngineClient {
    /// `key`: the engine API key (`VOCALSYNTH_API_KEY`), if required by the engine.
    pub fn new(base: &str, key: Option<String>) -> Self {
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(5))
            // The LLM thinks ~15 s per attempt for up to 3 attempts; a long CPU render takes longer.
            .timeout(Duration::from_secs(300))
            .build();
        Self { base: base.trim().trim_end_matches('/').to_string(), key, agent }
    }

    fn call(&self, method: &str, path: &str) -> ureq::Request {
        let mut req = self.agent.request(method, &format!("{}{path}", self.base));
        if let Some(k) = &self.key {
            req = req.set("Authorization", &format!("Bearer {k}"));
        }
        req
    }

    fn check(&self, path: &str, r: Result<ureq::Response, ureq::Error>) -> Result<ureq::Response> {
        match r {
            Ok(r) => Ok(r),
            Err(ureq::Error::Status(code, r)) => {
                let body = r.into_string().unwrap_or_default();
                bail!("engine returned {code}: {}", body.trim());
            }
            Err(e) => bail!("could not connect to engine at {}{path}: {e}", self.base),
        }
    }

    pub fn post(&self, path: &str, body: &impl Serialize) -> Result<ureq::Response> {
        let r = self
            .call("POST", path)
            .set("Content-Type", "application/json")
            .send_string(&serde_json::to_string(body)?);
        self.check(path, r)
    }

    pub fn voices(&self) -> Result<Vec<Voice>> {
        let r = self.check("/v1/voices", self.call("GET", "/v1/voices").call())?;
        Ok(r.into_json::<VoicesResponse>().context("/v1/voices response")?.voices)
    }

    /// RVC models loaded on the engine (empty if RVC is not configured).
    pub fn rvc_models(&self) -> Result<Vec<String>> {
        #[derive(serde::Deserialize)]
        struct R {
            models: Vec<String>,
        }
        let r = self.check("/v1/rvc", self.call("GET", "/v1/rvc").call())?;
        Ok(r.into_json::<R>().context("/v1/rvc response")?.models)
    }

    pub fn lyrics(&self, req: &LyricsRequest) -> Result<LyricsResponse> {
        self.post("/v1/lyrics", req)?.into_json().context("/v1/lyrics response")
    }

    /// Listens to a sung vocal (WAV) and returns notes, lyrics, and pitch contour.
    /// `language`: "es", "en", or "" to let the engine auto-detect.
    pub fn transcribe(&self, wav: &[u8], language: &str) -> Result<Transcription> {
        let path = format!("/v1/transcribe?language={}", if language.chars().all(|c| c.is_ascii_alphabetic()) { language } else { "" });
        let r = self
            .call("POST", &path)
            .timeout(Duration::from_secs(900))
            .set("Content-Type", "audio/wav")
            .send_bytes(wav);
        self.check("/v1/transcribe", r)?.into_json().context("/v1/transcribe response")
    }

    pub fn render(&self, req: &RenderRequest) -> Result<Rendered> {
        let resp = self.post("/v1/render", req)?;
        let start_s = resp
            .header("x-audio-start-seconds")
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|s| s.is_finite())
            .unwrap_or(0.0);
        let mut wav = Vec::new();
        std::io::Read::read_to_end(&mut resp.into_reader(), &mut wav).context("read WAV response")?;
        let (samples, sample_rate) = decode_wav(&wav)?;
        Ok(Rendered { samples, sample_rate, start_s, wav })
    }
}

/// WAV (integer or float PCM, mono or stereo) -> mono f32 samples.
pub fn decode_wav(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    let mut reader = hound::WavReader::new(std::io::Cursor::new(bytes)).context("invalid WAV")?;
    let spec = reader.spec();
    let ch = spec.channels.max(1) as usize;
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1_i64 << (spec.bits_per_sample - 1)) as f32;
            reader.samples::<i32>().map(|s| s.map(|v| v as f32 * scale)).collect::<Result<_, _>>()?
        }
    };
    let mono = interleaved.chunks(ch).map(|f| f.iter().sum::<f32>() / ch as f32).collect();
    Ok((mono, spec.sample_rate))
}

/// Engine API key: `VOCALSYNTH_API_KEY`, or `~/.config/vocalsynth/api.key`
/// (with mode 600). `None` if not set (unauthenticated engine).
pub fn api_key() -> Result<Option<String>> {
    if let Ok(k) = std::env::var("VOCALSYNTH_API_KEY") {
        let k = k.trim().to_string();
        if !k.is_empty() {
            return Ok(Some(k));
        }
    }
    let Some(home) = std::env::var_os("HOME") else { return Ok(None) };
    let path = std::path::Path::new(&home).join(".config/vocalsynth/api.key");
    let Ok(meta) = std::fs::metadata(&path) else { return Ok(None) };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o077 != 0 {
            bail!("{} is readable by other users: run chmod 600", path.display());
        }
    }
    #[cfg(not(unix))]
    let _ = meta;
    let k = std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
    let k = k.trim().to_string();
    Ok((!k.is_empty()).then_some(k))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_16bit_wav() {
        let spec = hound::WavSpec { channels: 1, sample_rate: 48_000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
        let mut cur = std::io::Cursor::new(Vec::new());
        {
            let mut w = hound::WavWriter::new(&mut cur, spec).unwrap();
            for v in [0_i16, 16384, -32768] {
                w.write_sample(v).unwrap();
            }
            w.finalize().unwrap();
        }
        let (s, sr) = decode_wav(&cur.into_inner()).unwrap();
        assert_eq!(sr, 48_000);
        assert_eq!(s, vec![0.0, 0.5, -1.0]);
    }
}
