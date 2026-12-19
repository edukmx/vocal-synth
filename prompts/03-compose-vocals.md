# Prompt 03 — Example Prompts for Composing and Producing Vocals via MCP

Once the VocalSynth MCP server is connected, you can paste any of these prompts directly into your agent:

## 1. Pop / Electronic Chorus with 2 Harmonies

```text
Use VocalSynth MCP to create a new project at 118 BPM in C minor.
1. Call `vocalsynth_list_voices` and pick the best available voice.
2. Write a catchy 4-bar lead melody with English lyrics (one syllable per note) on track 0.
3. Add per-note expression: gentle vibrato on long notes and slightly more breathiness at the end of each phrase.
4. Create 2 harmony tracks (a third above and a fifth below, panned slightly left/right and set to -5 dB).
5. Render all voices (`wait: true`), play the result, and save the project to `./renders/chorus_cm.vsp`.
```

## 2. Expressive Stereo L/R Choir and WAV + MIDI Export

```text
On the currently open VocalSynth project:
1. Check the current state with `vocalsynth_status`.
2. Adjust the active track's global expression for a more intimate tone (slightly more breathiness and lower tension) and draw a continuous energy curve that swells in the final bar.
3. Duplicate the active track as a stereo L/R choir (`choir_lr: true`).
4. Render all tracks (`wait: true`) and export both the mix to `./renders/choir_final.wav` and the multi-track MIDI to `./renders/choir_final.mid`.
```

## 3. Style Blending (Speaker Mix) on Multi-Mode Voicebanks

```text
List the voices in VocalSynth and find a voice with multiple modes/styles (such as Nishiren).
Create a 2-bar vocal phrase in A minor at 96 BPM, configure a `speaker_mix` blending 60% of a soft mode and 40% of a powerful mode, add subtle pitch cents on the climax note, render, and play it back.
```
