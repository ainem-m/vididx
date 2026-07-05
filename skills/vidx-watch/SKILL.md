# vidx-watch

Use this skill when an agent needs to inspect a local video file with `vidx` and answer from generated artifacts.

## Boundaries

- Use local video files only. URL input is intentionally unsupported by `vidx watch`; download externally first if a URL must be analyzed.
- Do not paste secrets into commands. API keys are read from local environment variables when configured.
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

   - `report.md` for source metadata, transcript source, warnings, frame stats, frame paths, transcript, and chunk list.
   - `<video_id>.md` for chunk-oriented Markdown.
   - `<video_id>.chunks.jsonl` for retrieval records and processing metadata.
   - `images/<video_id>/` for extracted frames referenced by `report.md`.

4. If the report says coverage is sparse, rerun with `--start`, `--end`, and optional `--timestamps` around the relevant moment.

## Examples

```bash
vidx watch ./demo.mp4 "find the UI break" --detail balanced --timestamps 1:05,1:10
vidx watch ./demo.mp4 "summarize only this segment" --detail complete --start 2:00 --end 2:45
```
