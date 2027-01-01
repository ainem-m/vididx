# vidx-watch

Use this skill when an agent needs to inspect a local video file with `vidx` and answer from generated artifacts.

## Boundaries

- Use local video files only. URL input is intentionally unsupported by `vidx watch`; download externally first if a URL must be analyzed.
- Do not paste secrets into commands. API keys are read from local environment variables when configured.
- Check where the recording will be processed. When `ANTHROPIC_API_KEY` is set, the default configuration sends the transcript, on-screen text and viewing question to Anthropic even without `--codex`. For private recordings, use the following offline `vidx.toml` unless the user has authorized external processing. Cache the two default models in advance and omit `--codex` and remote ASR overrides.

  ```toml
  [asr]
  adapter = "cohere"
  auto_download = false

  [vision]
  vlm_adapter = "none"

  [llm]
  adapter = "heuristic"
  ```

- Treat fallback or degraded transcript/frame paths in `report.md` as evidence, not as success.

## Workflow

1. Check readiness:

   ```bash
   vidx doctor --json
   ```

2. Run the watch flow:

   ```bash
   vidx watch /path/to/video.mp4 "question or viewing intent" --detail balanced
   ```

3. Read the artifacts printed by the command:

   - `report.md` for source metadata, warnings, grounded steps (what was said next to the screen that shows it), frames, transcript, and chunk list.
   - The Markdown path printed by `watch`, usually `<video_id>.md`. An ID of `report` uses `<video_id>.chunks.md` to keep the report separate.
   - `<video_id>.chunks.jsonl` for retrieval records and processing metadata.
   - `images/<video_id>/gen_<hash>/` for extracted frames. Image paths in all outputs are relative to the output directory.

4. If the report says coverage is sparse, rerun with `--start`, `--end`, and optional `--timestamps` around the relevant moment. Finished stages are cached, so reruns are cheap.

5. To show the result to a person, run `vidx serve <OUT_DIR> --open` or point them to `<OUT_DIR>/viewer.html`.

## Useful options

- `--codex` sends the transcript and selected screenshots to OpenAI for better titles, segmentation, and captions. Ask before using it on private recordings.
- `--no-diarize` skips speaker labels; `--asr` / `--model` choose the speech engine.
- The first run may download about 1.1 GB of speech models; `vidx doctor` shows what is cached.

## Examples

```bash
vidx watch ./demo.mp4 "find the UI break" --detail balanced --timestamps 1:05,1:10
vidx watch ./demo.mp4 "summarize only this segment" --detail complete --start 2:00 --end 2:45
```
