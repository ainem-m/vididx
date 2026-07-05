# Reference Notes: Video Agent Tools

This document records design ideas from two video-to-agent tools and maps them to `vidx`.

- `HUANGCHIHHUNGLeo/claude-real-video`: <https://github.com/HUANGCHIHHUNGLeo/claude-real-video>
- `bradautomates/claude-video`: <https://github.com/bradautomates/claude-video>

`vidx` is a Rust CLI for local mp4 to RAG-ready JSONL and Markdown. These projects are not direct substitutes. They are useful references for frame selection, token budgeting, agent-facing reports, fallback transparency, and skill/plugin UX.

## Executive Summary

The highest-value ideas to bring into `vidx` are:

1. Select visual evidence by distinct moments, not by fixed intervals alone.
2. Detect candidates first, deduplicate second, and apply frame caps last using even sampling across the whole video.
3. Separate modes for cheap transcript-only runs, fast keyframe scans, balanced scene-aware runs, and uncapped complete visual coverage.
4. Add focused `--start` / `--end` processing so long videos can be inspected densely in the relevant range.
5. Prefer existing captions/subtitles before ASR.
6. Produce a model-readable report or manifest in addition to the pipeline/cache manifest.
7. Make every degraded path explicit: fallback reason, missing transcript reason, frame cap, dedup count, and sparse coverage warning.
8. Add tests for long-video coverage, static-video dedup, scene/keyframe fallback, and timestamp-pinned frames.

## Project 1: claude-real-video

### What It Is

`claude-real-video` is a Python CLI that turns a video URL or local file into scene-aware frames, transcript text, optional audio, contact sheets, and an LLM-readable manifest. It is positioned as a way to let Claude or any LLM work with video by reading selected still frames and transcript text.

### Useful Design Elements

- **Scene-change extraction plus density floor**: extracts scene changes while still guaranteeing periodic coverage.
- **Dedup after extraction**: removes near-duplicate frames before the user pays context cost.
- **Sliding-window dedup**: compares against recently kept frames so repeated A-B-A cuts do not resend the same shot too often.
- **RGB pixel-difference comparator**: uses downscaled RGB difference rather than only perceptual hash, avoiding some flat-color / equal-luma blind spots.
- **Post-dedup frame cap**: caps after dedup so the final budget is spent on distinct frames.
- **Contact sheets**: `--grid` packs ordered frames into 3x3 grids so an LLM can read progression with fewer image inputs.
- **Tuning report**: `--report` writes a visual HTML report showing kept, dropped, and capped frames.
- **Purpose-aware manifest**: `--why` records why the video is being watched, so later analysis is not a generic summary.
- **Knowledge-base export**: `--kb` saves a dated note for long-term reuse.
- **Transcript source preference**: uses existing sidecar or embedded subtitles before Whisper.
- **Optional original audio**: `--keep-audio` preserves soundtrack for models that can listen directly.
- **Local-first privacy framing**: extraction happens locally; only chosen artifacts are pasted or sent onward.

### Direct Mapping To vidx

- `vidx` already has scene detection and frame extraction, but Stage6 should be reshaped from "select timestamps then cap" to "detect candidates, dedup, then cap".
- `vidx` currently uses dHash in `crates/vidx-vision/src/dhash.rs`; add a simple downscaled RGB or luma-delta comparator as a second dedup strategy.
- Add frame selection metadata: candidate count, kept count, dropped duplicate count, cap count, dedup threshold, dedup window, comparator type.
- Add a model-facing `report.md` or `MANIFEST.txt` separate from `manifest.json`, because the existing manifest is a pipeline state/cache record.
- Add `--why` and propagate it into semantic chunking, annotation prompts, Markdown output, and `processing_meta`.
- Add grid/contact-sheet output as an optional artifact for agent workflows.

## Project 2: claude-video

### What It Is

`claude-video` is a self-contained agent skill/plugin that exposes `/watch <url-or-path> [question]`. It downloads or resolves video, gets captions first, extracts frames according to a detail mode, optionally falls back to Whisper API, and prints a Markdown report that an agent can use to read images and answer with timestamps.

### Useful Design Elements

- **Agent-native command shape**: `/watch <source> [question]` is the primary interface, not a low-level media CLI.
- **Detail modes**:
  - `transcript`: no frames, caption/transcript only.
  - `efficient`: fast keyframe extraction.
  - `balanced`: scene-aware frames with cap.
  - `token-burner`: scene-aware, uncapped, explicit high-token mode.
- **Duration-aware frame budget**: shorter videos get dense coverage; long videos get capped sparse coverage with warnings.
- **Focused mode**: `--start` / `--end` gives denser frame coverage for a named segment.
- **Manual timestamp pins**: `--timestamps` forces frames at specific absolute times, useful for transcript cues like "look here".
- **Pinned frame budget reservation**: cue frames are counted first and are not evicted by later sampling.
- **Keyframe fast path**: `efficient` mode uses `ffmpeg -skip_frame nokey` for a near-instant scan.
- **Scene fallback**: scene mode falls back to uniform sampling when too few scene candidates are found.
- **Detect-all, then even-sample**: capped modes detect candidates across the full range and then sample first-to-last, avoiding "first N frames only" coverage bugs.
- **Frame reason labels**: outputs reason values such as `keyframe`, `scene-change`, `uniform`, and `transcript-cue`.
- **Caption-first URL flow**: checks captions without downloading video when possible.
- **Whisper fallback via API**: prefers Groq, falls back to OpenAI, and supports `--no-whisper`.
- **Small audio upload strategy**: extracts mono 16 kHz 64 kbps mp3 and chunks audio under API upload limits.
- **Markdown stdout report**: prints source, duration, detail, frame stats, frame paths with timestamps, transcript, and work dir.
- **Setup/doctor workflow**: first-run setup checks dependencies, creates config, and stays quiet once complete.
- **Skill/plugin packaging**: ships `SKILL.md`, scripts, plugin manifests, marketplace metadata, and release bundle automation.
- **Synthetic ffmpeg tests**: tests create static clips and hard-cut clips to verify extraction, fallback, cap, and dedup behavior without network.

### Direct Mapping To vidx

- Add a `vidx watch` or `vidx agent-report` subcommand for agent-facing runs, while keeping `vidx process` as the RAG pipeline.
- Add `--detail transcript|efficient|balanced|complete` or equivalent profiles.
- Implement `--start` / `--end` for focused processing and connect the existing CLI placeholders to the pipeline.
- Add `--timestamps` for pinned visual evidence.
- Make frame extraction output include `reason`, not only `Periodic` or `SceneChange`.
- Add sparse-scan warnings in `estimate`, `inspect`, and the agent-facing report.
- Add `vidx doctor` or `vidx setup` for `ffmpeg`, `ffprobe`, `whisper-cli`, `tesseract`, and API-key readiness.
- Add tests that synthesize videos with ffmpeg and assert coverage properties.

## Combined Design Direction For vidx

### Frame Selection Pipeline

Preferred order:

1. Determine processing range: full video or `--start` / `--end`.
2. Determine detail profile and frame budget.
3. Generate candidate frames:
   - transcript-only: no candidates unless `--timestamps` is present.
   - efficient: keyframes.
   - balanced: scene changes, fallback to uniform if under-produced.
   - complete: all scene changes, with warnings when frame count is high.
4. Add pinned timestamp frames.
5. Deduplicate near-identical candidates.
6. Apply caps after dedup using even sampling across the full candidate list.
7. Write final frames with stable chronological names.
8. Emit frame metadata: timestamp, reason, candidate source, dedup/cap decision, chunk id.

### Output Artifacts

Keep the current RAG outputs:

- `manifest.json`
- `stage*.json`
- `<video_id>.chunks.jsonl`
- `<video_id>.index.json`
- `<video_id>.md`

Add agent/debug outputs:

- `report.md`: model-readable summary of source, processing settings, frame stats, frame list, transcript source, warnings, degraded paths.
- `frames_report.html`: optional visual keep/drop/cap report.
- `grids/`: optional contact sheets.
- `transcript.txt`: plain timestamped transcript with source metadata.
- `audio.m4a` or `audio.mp3`: optional audio artifact when requested.

### Configuration Candidates

Add these fields over time:

```toml
[frames]
detail = "balanced"
max_fps = 2.0
resolution_width = 512
max_read_height = 1998
dedup_enabled = true
dedup_method = "pixel_delta"
dedup_threshold = 2.0
dedup_window = 1
scene_min_frames = 8
keyframe_min_frames = 4

[output]
generate_agent_report = true
generate_frame_report = false
generate_contact_sheets = false

[agent]
default_detail = "balanced"
keep_work_dir = false
```

### CLI Candidates

```text
vidx process <VIDEO> --detail balanced --start 2:15 --end 2:45 --why "find the bug"
vidx watch <VIDEO_OR_URL> "what happens at 0:30?"
vidx estimate <VIDEO> --detail balanced
vidx inspect <OUT_DIR> --strict
vidx doctor
```

URL support conflicts with the current `SPEC.md` non-goal of local mp4 only. If added, keep it behind `vidx watch` or an optional feature so the core RAG pipeline remains local-file-first.

## Priority Backlog

### P0: Frame Coverage Correctness

- Detect all frame candidates before applying caps.
- Deduplicate before cap.
- Even-sample over the full candidate span, always preserving first and last.
- Record candidate/selected/dropped/capped counts.
- Add tests for "over-cap scene detection spans the full clip, not only the first N cuts".

### P1: Focused and Budgeted Modes

- Add `--detail`.
- Add `--start` / `--end` pipeline support.
- Add sparse-scan warning for long videos under capped modes.
- Add estimate output for expected frame count and approximate image-token cost.

### P2: Model-Readable Report

- Generate `report.md`.
- Include frame list with timestamps and reasons.
- Include transcript source and fallback/degraded reasons.
- Include `--why` and suggested follow-up focused ranges when applicable.

### P3: Transcript Improvements

- Prefer sidecar/embedded subtitles before ASR.
- For URL-oriented future work, fetch native captions before download.
- Preserve reason when no transcript exists: no audio, no captions, ASR disabled, tool missing, ASR failed.
- Consider Groq/OpenAI Whisper adapters only as optional alternatives to the current `whisper.cpp` adapter.

### P4: Agent/Skill Packaging

- Add a `skills/vidx-watch/SKILL.md` that invokes `vidx watch` or `vidx process`.
- Add `.codex-plugin/plugin.json` if distributing as a plugin.
- Document security boundaries: local processing, optional external transcription, no secrets in artifacts.

## Test Ideas

Use ffmpeg-generated fixtures, similar to `claude-video`:

- **Static clip**: one color for several seconds. Expected: uniform fallback, dedup collapses to one frame unless `--no-dedup`.
- **Hard-cut clip**: multiple colored segments. Expected: scene/keyframe candidate count above floor.
- **Over-cap clip**: more cuts than `max_frames`. Expected: selected frames span first-to-last, not first N only.
- **Cue timestamps**: pinned frames are present and ordered with detail frames.
- **Focus range**: frames and transcript are filtered to absolute `--start` / `--end`; out-of-range cues are reported.
- **Transcript unavailable**: report distinguishes no audio, no captions, ASR disabled, tool missing, and ASR failure.
- **Strict mode**: unexpected fallback or degraded path fails validation.

## Notes On What Not To Copy Blindly

- `claude-video` is optimized for an interactive agent session, not a stable RAG artifact pipeline.
- `claude-real-video` is intentionally small and Python-first; `vidx` should preserve typed Rust stage boundaries and JSONL schema discipline.
- URL download support is useful for `/watch`, but it is outside the current core `vidx` spec. Keep it optional.
- API Whisper fallback can be useful, but local `whisper.cpp` should remain the default for privacy and reproducibility unless the user opts in.
