//! Cliente mínimo de chat para el LLM que escribe letras (API compatible con
//! OpenAI; por defecto DeepSeek V4.1 Flash en DeepInfra).
//!
//! Configuración:
//! - Clave: `DEEPINFRA_API_KEY` o el fichero `~/.config/vocalsynth/deepinfra.key`
//!   (permisos 600). La clave vive solo en la máquina del motor.
//! - `VOCALSYNTH_LLM_MODEL`: id del modelo (por defecto `deepseek-ai/DeepSeek-V4.1-Flash-1214`).
//! - `VOCALSYNTH_LLM_URL`: base de la API (por defecto `https://api.deepinfra.com/v1/openai`).

use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};

pub const DEFAULT_MODEL: &str = "deepseek-ai/DeepSeek-V4.1-Flash-1214";
pub const DEFAULT_URL: &str = "https://api.deepinfra.com/v1/openai";

pub struct Llm {
    agent: ureq::Agent,
    key: String,
    pub model: String,
    url: String,
}

/// Un mensaje de chat.
pub struct Message {
    pub role: &'static str,
    pub content: String,
}

impl Llm {
    /// `Ok(None)` si no hay clave configurada (la letra con LLM queda desactivada).
    pub fn from_env() -> Result<Option<Self>> {
        let key = match std::env::var("DEEPINFRA_API_KEY") {
            Ok(k) if !k.trim().is_empty() => k.trim().to_string(),
            _ => match key_file() {
                Some(path) if path.is_file() => {
                    check_permissions(&path)?;
                    std::fs::read_to_string(&path)
                        .with_context(|| format!("leer {}", path.display()))?
                        .trim()
                        .to_string()
                }
                _ => return Ok(None),
            },
        };
        if key.is_empty() {
            return Ok(None);
        }
        let tls = native_tls::TlsConnector::new().context("TLS")?;
        let agent = ureq::AgentBuilder::new()
            .tls_connector(Arc::new(tls))
            .timeout_connect(Duration::from_secs(10))
            .timeout(Duration::from_secs(300))
            .build();
        Ok(Some(Self {
            agent,
            key,
            model: std::env::var("VOCALSYNTH_LLM_MODEL").unwrap_or_else(|_| DEFAULT_MODEL.to_string()),
            url: std::env::var("VOCALSYNTH_LLM_URL").unwrap_or_else(|_| DEFAULT_URL.to_string()),
        }))
    }

    /// Una respuesta de chat en modo JSON. Devuelve el texto del asistente.
    pub fn chat_json(&self, messages: &[Message]) -> Result<String> {
        let body = json!({
            "model": self.model,
            "messages": messages.iter().map(|m| json!({"role": m.role, "content": m.content})).collect::<Vec<_>>(),
            "response_format": {"type": "json_object"},
            "temperature": 0.9,
            // DeepSeek razona aparte (reasoning_content) y eso cuenta: ~1600 tokens para una frase.
            "max_tokens": 32000,
        });
        let resp = self
            .agent
            .post(&format!("{}/chat/completions", self.url.trim_end_matches('/')))
            .set("Authorization", &format!("Bearer {}", self.key))
            .send_json(body);
        let value: Value = match resp {
            Ok(r) => r.into_json().context("respuesta del LLM no es JSON")?,
            Err(ureq::Error::Status(code, r)) => {
                let text = r.into_string().unwrap_or_default();
                bail!("el LLM respondió {code}: {}", text.chars().take(300).collect::<String>())
            }
            Err(e) => bail!("no se pudo llamar al LLM: {e}"),
        };
        if std::env::var_os("VOCALSYNTH_DEBUG_LLM").is_some() {
            eprintln!("LLM respuesta: {}", value["choices"][0]["message"]["content"]);
            eprintln!("LLM uso: {}", value["usage"]);
        }
        if value["choices"][0]["finish_reason"].as_str() == Some("length") {
            bail!("el LLM se quedó sin tokens antes de terminar (razonamiento demasiado largo); prueba otra vez o con menos notas");
        }
        value["choices"][0]["message"]["content"]
            .as_str()
            .filter(|c| !c.trim().is_empty())
            .map(str::to_string)
            .ok_or_else(|| anyhow!("respuesta del LLM sin texto: {}", value.to_string().chars().take(300).collect::<String>()))
    }
}

fn key_file() -> Option<std::path::PathBuf> {
    std::env::var_os("HOME").map(|h| std::path::Path::new(&h).join(".config/vocalsynth/deepinfra.key"))
}

/// El fichero de la clave no debe poder leerlo nadie más.
fn check_permissions(path: &std::path::Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(path)?.permissions().mode();
        if mode & 0o077 != 0 {
            bail!("{} tiene permisos {:o}; ejecuta: chmod 600 {}", path.display(), mode & 0o777, path.display());
        }
    }
    Ok(())
}
