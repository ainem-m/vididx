//! Shared test data.

use vidx_core::Chunk;

/// A v2 chunk with one grounded step.
pub(crate) fn sample_chunk() -> Chunk {
    serde_json::from_value(serde_json::json!({
        "schema_version": "2.0",
        "video_id": "demo", "source_type": "local_mp4", "source_path": "/videos/demo.mp4",
        "source_hash": "sha256:x", "chunk_id": "demo_chunk_0000",
        "parent_segment_id": "demo_seg_0000",
        "start_sec": 0.0, "end_sec": 30.0,
        "start_tc": "00:00:00.000", "end_tc": "00:00:30.000", "duration_sec": 30.0,
        "content_type": "screen_recording", "speaker_info": ["speaker_0"],
        "title": "設定を開く", "summary": "設定画面を開く手順。", "transcript": "ここをクリックします",
        "ocr_text": "設定\n保存", "visual_caption": "The settings dialog is open.",
        "keywords": ["設定"], "embedding_text": "設定を開く",
        "image_refs": [{
            "path": "images/demo/frame_001.jpg", "at_sec": 6.0, "kind": "settled_ui_change",
            "analyzed": true, "grounding_score": 0.82, "matched_cue": "クリック"
        }],
        "source_jump_ref": {"type": "local", "start_sec": 0.0},
        "modality_flags": {"has_speech": true, "has_ocr": true, "has_visual": true},
        "processing_meta": {"segmentation_rationale": null, "asr_adapter": "a",
            "vlm_adapter": "b", "generated_at": "2026-01-01T00:00:00Z"},
        "grounded_steps": [{
            "step_index": 0, "start_sec": 2.0, "end_sec": 5.0, "transcript": "ここをクリックします",
            "deictic_cues": ["ここ", "クリック"], "image_path": "images/demo/frame_001.jpg",
            "frame_at_sec": 6.0, "grounding_score": 0.82, "ocr_snippet": "設定 / 保存",
            "visual_caption": "The settings dialog is open.", "speaker": "speaker_0"
        }]
    }))
    .expect("valid fixture")
}
