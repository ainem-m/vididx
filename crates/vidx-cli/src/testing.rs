//! Shared test fixtures.

use std::path::{Path, PathBuf};
use vidx_core::{Chunk, SCHEMA_VERSION};
use vidx_output::{OutputIndex, write_chunks_jsonl, write_index};

/// Valid chunk of video `demo` with one image and one grounded step.
pub fn sample_chunk() -> Chunk {
    serde_json::from_value(serde_json::json!({
        "schema_version": SCHEMA_VERSION,
        "video_id": "demo", "source_type": "local_mp4", "source_path": "/v/demo.mp4",
        "source_hash": "sha256:x", "chunk_id": "demo_chunk_0000",
        "parent_segment_id": "demo_seg_0000", "start_sec": 10.0, "end_sec": 40.0,
        "start_tc": "00:00:10.000", "end_tc": "00:00:40.000", "duration_sec": 30.0,
        "content_type": "screen_recording", "speaker_info": [], "title": "t", "summary": "s",
        "transcript": "click save", "ocr_text": null, "visual_caption": null, "keywords": [],
        "embedding_text": "e",
        "image_refs": [{
            "path": "images/demo/frame_000.jpg", "at_sec": 13.0,
            "kind": "settled_ui_change", "analyzed": true
        }],
        "source_jump_ref": {"type": "local", "start_sec": 10.0},
        "modality_flags": {"has_speech": true, "has_ocr": false, "has_visual": true},
        "processing_meta": {"segmentation_rationale": null, "asr_adapter": "a",
            "vlm_adapter": "none", "generated_at": "2026-01-01T00:00:00Z"},
        "grounded_steps": [{
            "step_index": 0, "start_sec": 11.0, "end_sec": 14.0, "transcript": "click save",
            "image_path": "images/demo/frame_000.jpg", "frame_at_sec": 13.0
        }]
    }))
    .expect("fixture matches the schema")
}

/// Write `chunks`, their index and the sample image; returns the JSONL path.
pub fn write_output(out_dir: &Path, chunks: &[Chunk]) -> PathBuf {
    let images = out_dir.join("images/demo");
    std::fs::create_dir_all(&images).expect("create image dir");
    std::fs::write(images.join("frame_000.jpg"), b"jpeg").expect("write image");
    let jsonl = out_dir.join("demo.chunks.jsonl");
    write_chunks_jsonl(chunks, &jsonl).expect("write chunks");
    write_index(
        &OutputIndex {
            video_id: "demo".to_string(),
            total_chunks: chunks.len(),
            total_duration_sec: 60.0,
            chunks_file: "demo.chunks.jsonl".to_string(),
            markdown_file: "demo.md".to_string(),
            report_file: None,
            viewer_file: None,
        },
        &out_dir.join("demo.index.json"),
    )
    .expect("write index");
    jsonl
}
