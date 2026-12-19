//! Herramienta: lista entradas y salidas (nombre, tipo, forma) de modelos ONNX.
//!     cargo run --features onnx --bin inspect -- modelo1.onnx [modelo2.onnx ...]

use anyhow::{Context, Result};
use ort::session::Session;

fn main() -> Result<()> {
    let env = ort::environment::init().with_name("inspect").build()?;
    for path in std::env::args().skip(1) {
        let s = Session::builder(&env)?
            .commit_from_file(&path)
            .with_context(|| format!("cargar {path}"))?;
        println!("=== {path}");
        for i in s.inputs() {
            println!("  in   {:<22} {}", i.name(), i.dtype());
        }
        for o in s.outputs() {
            println!("  out  {:<22} {}", o.name(), o.dtype());
        }
    }
    Ok(())
}
