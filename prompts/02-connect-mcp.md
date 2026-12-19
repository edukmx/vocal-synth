# Prompt 02 — Connect Your Agent to the VocalSynth MCP Server

Copy and paste this prompt into **Codex**, **Claude**, **Antigravity**, **Cursor**, or any MCP-compatible agent (you can also get a version pre-filled with your exact paths from the **MCP Agents** button inside `VocalSynth.app`):

```text
Connect to VocalSynth for me using its MCP server.

Locations on this machine:
- MCP server (stdio): "vocalsynth-mcp" (normally symlinked at ~/.local/bin/vocalsynth-mcp or inside VocalSynth.app/Contents/Helpers/vocalsynth-mcp)
- Streamable HTTP MCP: "http://127.0.0.1:8085/mcp"
- Bridge config: "~/.config/vocalsynth/bridge.json"

Register the MCP server under the name "vocalsynth" with user/global scope (for example `codex mcp add vocalsynth -- vocalsynth-mcp`, `claude mcp add vocalsynth -- vocalsynth-mcp`, or in your MCP JSON config with `"command": "vocalsynth-mcp"`). Remember this server path in your instructions/memory. If local stdio execution is restricted by sandboxing or permissions, connect directly to the Streamable HTTP MCP endpoint at http://127.0.0.1:8085/mcp.

Once connected, verify the setup by calling `vocalsynth_status` and `vocalsynth_list_voices`. You have 20 tools available to control VocalSynth directly (create/edit MIDI notes, generate lyrics, add harmonies and stereo choirs, edit expression/curves, render, play, and export WAV/MIDI).

If your harness cannot configure itself or execute local commands, please guide me through the manual setup steps for your platform.
```
