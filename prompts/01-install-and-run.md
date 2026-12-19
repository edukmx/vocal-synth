# Prompt 01 — Full Installation, Build, and Launch (Standalone + VST3 + MCP)

Copy and paste the block below into your AI agent (**Codex**, **Claude Code**, **Antigravity**, **Cursor**, etc.) with this repository open:

```text
Install, build, and launch VocalSynth on this machine from this repository.

Follow these steps, verifying each one before continuing:

1. System prerequisites:
   - Check that `rustc` and `cargo` are installed (if not, tell me how to install rustup or install it).
   - Detect my operating system and architecture (macOS Apple Silicon/Intel, Linux, or Windows) and check the required build dependencies (Xcode CLT on macOS, audio/X11 libs on Linux, Build Tools on Windows).

2. Voicebanks (required for the engine to sing):
   - Check whether any DiffSinger voicebank already exists inside `./voicebanks/`.
   - If `./voicebanks/` is empty, download and install at least the free CHiAKi voicebank from its official Hugging Face repository (`https://huggingface.co/chiakic/chiaki-diffsinger`) into `./voicebanks/Chiaki/` (includes its Apache-2.0 vocoder at `./voicebanks/Chiaki/dsvocoder`).
   - Ask me whether I also want to download any additional bank (such as Nishiren or Lem) or the optional RVC / Whisper+RMVPE models.

3. Build:
   - Build the engine in `./engine`:
     - Use `cargo build --release --features onnx` by default (or `--features coreml` on Apple Silicon / `--features cuda` if I have an NVIDIA GPU).
   - Build the MCP server and CLI client in `./client`:
     - `cargo build --release --bin vocalsynth-mcp --bin vocalsynth-client`
   - Build the standalone app in `./plugin`:
     - `cargo build --release --bin vocalsynth`
     - On macOS, run `plugin/scripts/make_app.sh` to generate `plugin/target/bundled/VocalSynth.app`, bundle `vocalsynth-mcp` in `Contents/Helpers/`, and symlink `~/.local/bin/vocalsynth-mcp`.
   - Build the VST3 and CLAP plugins in `./plugin`:
     - `cargo xtask bundle vocalsynth-plugin --release`
     - Install them in my system's standard plugin folder (on macOS: `~/Library/Audio/Plug-Ins/VST3/` and `~/Library/Audio/Plug-Ins/CLAP/`; on Linux: `~/.vst3/` and `~/.clap/`).

4. Launch and verify:
   - Start the local engine with `./start_engine.sh` (or by setting the variables from `.env.example`) and verify it responds at `http://127.0.0.1:8080/v1/voices` with at least 1 voice loaded.
   - Open `VocalSynth.app` (or `./plugin/target/release/vocalsynth`).
   - Verify the MCP bridge by calling `POST http://127.0.0.1:8085/mcp` with `tools/list` and confirming it returns all 20 tools.
   - When done, give me a short summary of what was installed, the app and VST3/CLAP paths, and the available voices.
```
