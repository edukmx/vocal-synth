//! Llamadas al motor por HTTP (bloqueantes: nunca desde el hilo de audio).

use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde::Serialize;

use crate::api::{LyricsRequest, LyricsResponse, RenderRequest, Voice, VoicesResponse};

/// Audio devuelto por /v1/render.
#[derive(Debug, Clone)]
pub struct Rendered {
    /// Mono, -1..1.
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    /// Segundo de la canción en el que empieza `samples[0]` (puede ser < 0:
    /// la consonante de la primera sílaba suena antes del tiempo 0).
    pub start_s: f64,
    /// El WAV tal cual llegó (para guardarlo sin recodificar).
    pub wav: Vec<u8>,
}

pub struct EngineClient {
    base: String,
    key: Option<String>,
    agent: ureq::Agent,
}

impl EngineClient {
    /// `key`: la clave del motor (`VOCALSYNTH_API_KEY`), si el motor la pide.
    pub fn new(base: &str, key: Option<String>) -> Self {
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(5))
            // El LLM razona ~15 s por intento y hasta 3 intentos; un render largo en CPU tarda más.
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
                bail!("el motor respondió {code}: {}", body.trim());
            }
            Err(e) => bail!("no se pudo conectar con el motor en {}{path}: {e}", self.base),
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
        Ok(r.into_json::<VoicesResponse>().context("respuesta de /v1/voices")?.voices)
    }

    /// Modelos RVC cargados en el motor (vacío si RVC no está configurado).
    pub fn rvc_models(&self) -> Result<Vec<String>> {
        #[derive(serde::Deserialize)]
        struct R {
            models: Vec<String>,
        }
        let r = self.check("/v1/rvc", self.call("GET", "/v1/rvc").call())?;
        Ok(r.into_json::<R>().context("respuesta de /v1/rvc")?.models)
    }

    pub fn lyrics(&self, req: &LyricsRequest) -> Result<LyricsResponse> {
        self.post("/v1/lyrics", req)?.into_json().context("respuesta de /v1/lyrics")
    }

    pub fn render(&self, req: &RenderRequest) -> Result<Rendered> {
        let resp = self.post("/v1/render", req)?;
        let start_s = resp
            .header("x-audio-start-seconds")
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|s| s.is_finite())
            .unwrap_or(0.0);
        let mut wav = Vec::new();
        std::io::Read::read_to_end(&mut resp.into_reader(), &mut wav).context("leer el wav")?;
        let (samples, sample_rate) = decode_wav(&wav)?;
        Ok(Rendered { samples, sample_rate, start_s, wav })
    }
}

/// WAV (PCM entero o float, mono o estéreo) -> muestras mono f32.
pub fn decode_wav(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    let mut reader = hound::WavReader::new(std::io::Cursor::new(bytes)).context("wav inválido")?;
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

/// Clave del motor: `VOCALSYNTH_API_KEY`, o el fichero `~/.config/vocalsynth/api.key`
/// (con permisos 600). `None` si no hay ninguna (motor sin clave).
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
            bail!("{} es legible por otros usuarios: chmod 600", path.display());
        }
    }
    let k = std::fs::read_to_string(&path).with_context(|| format!("leer {}", path.display()))?;
    let k = k.trim().to_string();
    Ok((!k.is_empty()).then_some(k))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodifica_wav_16_bits() {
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
