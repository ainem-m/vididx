//! Media processing: ffmpeg/ffprobe wrappers, frame extraction, silence detection.

pub mod audio;
pub mod frames;
pub mod keyframes;
pub mod probe;
pub mod scene;
pub mod silence;
pub mod subtitle;
pub mod visual_scan;

pub use audio::extract_audio;
pub use frames::{FrameExtractOptions, extract_frames};
pub use keyframes::list_keyframes;
pub use probe::probe;
pub use scene::detect_scene_changes;
pub use silence::detect_silence;
pub use subtitle::extract_embedded_subtitle;
pub use visual_scan::{
    VisualCandidate, VisualScanOptions, VisualScanReport, VisualScanResult, VisualScanner,
    scan_visual_candidates,
};
