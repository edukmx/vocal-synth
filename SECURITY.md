# Security Policy

## VocalSynth Local Security Model

VocalSynth is designed to run **100% locally**:

- **HTTP Engine (`vocalsynth-engine`):** listens by default only on `127.0.0.1:8080` (loopback). If you expose it on a local network, always configure `VOCALSYNTH_API_KEY` (the plugin reads it from the environment or from `~/.config/vocalsynth/api.key` with `0600` permissions).
- **MCP Bridge (`VocalSynth.app`):** listens only on `127.0.0.1:8085`, generates a random token in `~/.config/vocalsynth/bridge.json` with `0600` permissions for `/v1/...` routes, and blocks cross-origin requests (`Origin` other than `localhost` / `127.0.0.1`) on `POST /mcp`.
- **LLM Keys (`DEEPINFRA_API_KEY`):** live exclusively in the engine environment and are never saved in `.vsp` project files or DAW plugin state.

## Reporting a Vulnerability

If you find a security issue (for example, local bridge authentication bypass, arbitrary code execution, key exposure, or a bug in the MIDI/JSON parser):

1. **Do not open a public issue** with exploitable details.
2. Use **GitHub Security Advisories** ("Report a vulnerability" in the repository's *Security* tab) or contact the repository owner (`edukmx`) directly.
3. Include minimal reproduction steps and the affected version or commit.
