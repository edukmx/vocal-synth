# Contributing to VocalSynth

Thank you for your interest in contributing to **VocalSynth**! This project is open source for **noncommercial** use (see [LICENSE](LICENSE)) and is owned by **Eduard Camacho (`edukmx`)**.

## Before You Start

1. Check open issues and pull requests to avoid duplicating work.
2. For large changes (architecture, inference engine, `.vsp` format, or MCP API), open an issue first describing your proposal.
3. Never commit to the repository:
   - Model weights (`.onnx`, `.pth`, `.ckpt`, `.bin`), voicebanks, or datasets.
   - API keys, tokens, or `.env` / `*.key` files.
   - Generated audio files (`.wav`) or build artifacts (`target/`).

## Development Workflow

1. Fork the repository and create a descriptive branch from `main`:
   ```bash
   git checkout -b feat/my-improvement
   ```
2. Keep the 4 crates independent (`shared/`, `engine/`, `plugin/`, `client/`) without creating a root Cargo workspace that would break `target/release/` paths.
3. Before opening a Pull Request, run tests and `clippy` with zero warnings in every crate you modified:
   ```bash
   (cd shared && cargo test && cargo clippy --all-targets -- -D warnings)
   (cd client && cargo test && cargo clippy --all-targets -- -D warnings)
   (cd engine && cargo test && cargo clippy --all-targets -- -D warnings)
   (cd plugin && cargo test && cargo clippy --all-targets -- -D warnings)
   ```
4. Open the PR against `main` clearly explaining the problem solved, how to test it, and screenshots if it touches the UI.

## Contribution License (CLA / DCO)

By submitting a Pull Request or contribution to this repository, you confirm that:

1. You are the original author of the contribution (or have the legal right to submit it).
2. Your contribution is licensed to the **VocalSynth** project and its owner (**Eduard Camacho / `edukmx`**) under the terms of the repository license ([PolyForm Noncommercial License 1.0.0](LICENSE)), allowing the owner to maintain, relicense, distribute, and integrate the contribution within VocalSynth.
3. You respect the third-party licenses detailed in [THIRD_PARTY.md](THIRD_PARTY.md) and do not introduce proprietary code or models with incompatible licenses.
