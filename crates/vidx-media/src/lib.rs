//! Media processing: ffmpeg/ffprobe wrappers, frame extraction, silence detection.

use std::process::Output;
use vidx_core::VidxError;

pub mod audio;
pub mod frames;
pub mod keyframes;
pub mod probe;
pub mod scene;
pub mod silence;
pub mod subtitle;
#[cfg(all(test, unix))]
mod testing;
pub mod visual_scan;

/// Standard error of a finished ffmpeg analysis.
///
/// Findings are parsed from there, so a run that broke off looks like a short result unless
/// its exit status is checked.
fn analysis_log(output: &Output, what: &str) -> Result<String, VidxError> {
    let log = String::from_utf8_lossy(&output.stderr);
    if output.status.success() {
        return Ok(log.into_owned());
    }
    let lines = log.lines().filter(|line| !line.trim().is_empty());
    let mut last = lines.rev().take(3).collect::<Vec<_>>();
    last.reverse();
    Err(VidxError::Media(format!(
        "ffmpeg {what} detection failed ({}): {}",
        output.status,
        last.join("; ")
    )))
}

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
