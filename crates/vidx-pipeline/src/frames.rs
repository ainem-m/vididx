//! Screenshot selection: what to extract, what is redundant, and what fits the budget.

use std::cmp::Ordering;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use vidx_core::{FrameDetail, FrameKind, FrameVisualMeta, SceneChange, VidxError, hash};
use vidx_media::{
    FrameExtractOptions, VisualCandidate, VisualScanOptions, extract_frames, list_keyframes,
    scan_visual_candidates,
};
use vidx_vision::{dhash_from_path, hamming_distance, luma_thumb_from_path, mean_abs_delta};

use crate::artifacts::{
    FrameArtifact, FrameSelectionReport, FrameStageArtifact, ProcessingRange, relative_message,
};
use crate::stage::JobContext;

const FRAME_DELTA_DEDUP_THRESHOLD: f64 = 2.0;
/// MJPEG quality scale for extracted frames (2 = best); 3 keeps small UI text legible.
const FRAME_JPEG_QSCALE: u8 = 3;
/// Stretches without any candidate get anchor frames once they are this long.
const STATIC_STRETCH_SEC: f64 = 20.0;
/// Anchor spacing floor outside `complete` detail; static screens change rarely by definition.
const MIN_ANCHOR_INTERVAL_SEC: f64 = 10.0;
/// With fewer keyframes per second than this, keyframes miss too much and a 1 fps scan runs.
const MIN_KEYFRAME_RATE: f64 = 1.0 / 20.0;
const EFFICIENT_SCAN_FPS: f64 = 1.0;
/// Seeking closer to the end than this may yield no frame.
const END_MARGIN_SEC: f64 = 0.5;
/// Automatic requests closer together than this show the same screen.
const MIN_REQUEST_GAP_SEC: f64 = 0.25;
const SCAN_END_MARGIN_SEC: f64 = 0.1;

#[derive(Debug, Clone)]
struct FrameRequest {
    at_sec: f64,
    kind: FrameKind,
    meta: FrameVisualMeta,
}

/// Frames to extract, sorted by time, and how they were chosen.
#[derive(Debug, Default)]
struct FramePlan {
    requests: Vec<FrameRequest>,
    pinned_count: usize,
    dropped_cue_count: usize,
    transitions: Vec<f64>,
    engine: &'static str,
    fallback: bool,
    warning: Option<String>,
}

#[derive(Debug)]
struct FrameCandidate {
    /// Where the image is until it is published.
    file: PathBuf,
    /// File name; the directory is known once all frames are selected.
    path: String,
    at_sec: f64,
    kind: FrameKind,
    meta: FrameVisualMeta,
    dhash: Option<u64>,
    luma_thumb: Option<Vec<u8>>,
}

/// Limits applied to extracted candidates.
#[derive(Debug, Clone, Copy)]
struct SelectionLimits {
    max_frames: Option<usize>,
    delta_threshold: f64,
    distance_threshold: usize,
}

/// Choose, extract and deduplicate the screenshots of the focus range.
pub(crate) async fn select_frames(
    ctx: &JobContext,
    range: ProcessingRange,
    scenes: &[SceneChange],
    video_fps: Option<f64>,
) -> Result<FrameStageArtifact, VidxError> {
    let detail = ctx.config.frames.detail;
    let budget = ctx
        .config
        .frames
        .frame_budget_for_duration(range.duration_sec());
    let Some(fps) = video_fps else {
        let mut stage = no_frames(
            detail,
            "none",
            range,
            budget,
            true,
            "video stream not available",
        );
        stage.selection.dropped_cue_count = ctx.cue_timestamps.len();
        return Ok(stage);
    };
    if detail == FrameDetail::Transcript && ctx.cue_timestamps.is_empty() {
        return Ok(no_frames(
            detail,
            "transcript_only",
            range,
            budget,
            false,
            "frame extraction skipped by transcript detail",
        ));
    }

    let mut plan = plan_frames(ctx, range, scenes).await?;
    let staged = StagedFrames::create(&ctx.out_dir, &ctx.video_id)?;
    let candidates = extract_candidates(ctx, &mut plan, range, fps, staged.staging.path()).await?;
    let extracted_cues = candidates
        .iter()
        .filter(|candidate| candidate.kind == FrameKind::TimestampCue)
        .count();
    plan.dropped_cue_count += plan.pinned_count - extracted_cues;
    plan.pinned_count = extracted_cues;
    let limits = SelectionLimits {
        // Pinned cues are an explicit request and may exceed the budget.
        max_frames: budget.map(|max_frames| max_frames.max(plan.pinned_count)),
        delta_threshold: FRAME_DELTA_DEDUP_THRESHOLD,
        distance_threshold: ctx.config.frames.dhash_distance_threshold,
    };
    let mut stage = select_frame_candidates(candidates, limits, detail, range, plan);
    stage.selection.warning = stage
        .selection
        .warning
        .map(|warning| relative_message(&ctx.out_dir, &warning));
    staged.publish(&mut stage.frames)?;
    Ok(stage)
}

/// Whether the images of a stored result are still the ones it describes.
pub(crate) fn frames_are_intact(stage: &FrameStageArtifact, out_dir: &Path) -> bool {
    stage.frames.iter().all(|frame| {
        hash::sha256_file(&out_dir.join(&frame.path)).is_ok_and(|hash| hash == frame.image_hash)
    })
}

/// Length of the hash in `gen_<hash>`.
const GENERATION_HASH_LEN: usize = 12;

/// Newly extracted frames that nothing refers to yet.
///
/// Every set of frames gets a directory of its own, `images/<video_id>/gen_<hash>`, named after
/// its contents and never changed afterwards. Results that refer to an earlier set keep their
/// images until [`prune_generations`] finds that all of them have been replaced.
struct StagedFrames {
    /// `images/<video_id>` below the output directory, with `/` on every platform.
    parent: String,
    out_dir: PathBuf,
    staging: tempfile::TempDir,
}

impl StagedFrames {
    fn create(out_dir: &Path, video_id: &str) -> Result<Self, VidxError> {
        let images = out_dir.join("images");
        std::fs::create_dir_all(&images)?;
        Ok(Self {
            parent: frames_dir(video_id),
            out_dir: out_dir.to_path_buf(),
            staging: tempfile::Builder::new()
                .prefix(".frames-")
                .tempdir_in(images)?,
        })
    }

    /// Move the staged frames, whose paths are bare file names, to their generation and fill
    /// in their final paths and hashes.
    fn publish(&self, frames: &mut [FrameArtifact]) -> Result<(), VidxError> {
        if frames.is_empty() {
            return Ok(());
        }
        for frame in frames.iter_mut() {
            frame.image_hash = hash::sha256_file(&self.staging.path().join(&frame.path))?;
        }
        let generation = format!("{}/{}", self.parent, generation_name(frames)?);
        let published = self.out_dir.join(&generation);
        if published.exists() {
            // The same images are there already. Replacing each one that was damaged since,
            // instead of the directory, leaves no moment without them.
            for frame in frames.iter() {
                let target = published.join(&frame.path);
                if hash::sha256_file(&target).ok().as_ref() != Some(&frame.image_hash) {
                    std::fs::rename(self.staging.path().join(&frame.path), target)?;
                }
            }
        } else {
            std::fs::create_dir_all(self.out_dir.join(&self.parent))?;
            std::fs::rename(self.staging.path(), &published)?;
        }
        for frame in frames {
            frame.path = format!("{generation}/{}", frame.path);
        }
        Ok(())
    }
}

fn frames_dir(video_id: &str) -> String {
    format!("images/{video_id}")
}

/// `gen_<hash>` of the names and contents of `frames`.
fn generation_name(frames: &[FrameArtifact]) -> Result<String, VidxError> {
    let contents = frames
        .iter()
        .map(|frame| (&frame.path, &frame.image_hash))
        .collect::<Vec<_>>();
    let digest = hash::sha256_str(&serde_json::to_string(&contents)?);
    let hex = digest.trim_start_matches("sha256:");
    Ok(format!(
        "gen_{}",
        hex.chars().take(GENERATION_HASH_LEN).collect::<String>()
    ))
}

fn is_generation(name: &std::ffi::OsStr) -> bool {
    name.to_str()
        .and_then(|name| name.strip_prefix("gen_"))
        .is_some_and(|hash| {
            hash.len() == GENERATION_HASH_LEN && hash.chars().all(|c| c.is_ascii_hexdigit())
        })
}

/// Delete the frames of earlier runs, which `frames` does not refer to.
///
/// Only for use once every output has been written from `frames`. Files with other names are
/// not ours and stay.
pub(crate) fn prune_generations(
    out_dir: &Path,
    video_id: &str,
    frames: &[FrameArtifact],
) -> Result<(), VidxError> {
    let parent = out_dir.join(frames_dir(video_id));
    if !parent.is_dir() {
        return Ok(());
    }
    let used = frames
        .iter()
        .map(|frame| out_dir.join(&frame.path))
        .collect::<HashSet<_>>();
    let remove_unused = |path: &Path| -> std::io::Result<()> {
        if path.file_name().is_some_and(is_frame_file) && !used.contains(path) {
            std::fs::remove_file(path)?;
        }
        Ok(())
    };
    for entry in std::fs::read_dir(&parent)? {
        let entry = entry?;
        let path = entry.path();
        if !entry.file_type()?.is_dir() {
            // Earlier versions put frames here directly.
            remove_unused(&path)?;
        } else if is_generation(&entry.file_name())
            && !used.iter().any(|frame| frame.parent() == Some(&path))
        {
            for file in std::fs::read_dir(&path)? {
                remove_unused(&file?.path())?;
            }
            if std::fs::read_dir(&path)?.next().is_none() {
                std::fs::remove_dir(&path)?;
            }
        }
    }
    Ok(())
}

fn is_frame_file(name: &std::ffi::OsStr) -> bool {
    name.to_str()
        .and_then(|name| name.strip_prefix("frame_")?.strip_suffix(".jpg"))
        .is_some_and(|number| !number.is_empty() && number.chars().all(|c| c.is_ascii_digit()))
}

async fn plan_frames(
    ctx: &JobContext,
    range: ProcessingRange,
    scenes: &[SceneChange],
) -> Result<FramePlan, VidxError> {
    let frames = &ctx.config.frames;
    let (mut requests, mut plan) = match frames.detail {
        FrameDetail::Transcript => (
            Vec::new(),
            FramePlan {
                engine: "transcript_only",
                ..FramePlan::default()
            },
        ),
        FrameDetail::Efficient => {
            let keyframes = list_keyframes(
                &ctx.config.media.ffmpeg_path,
                &ctx.source_path,
                range.start_sec,
                range.end_sec,
            )
            .await?;
            if keyframes.len() as f64 >= (range.duration_sec() * MIN_KEYFRAME_RATE).max(2.0) {
                (
                    keyframe_requests(&keyframes, range),
                    FramePlan {
                        engine: "keyframe",
                        ..FramePlan::default()
                    },
                )
            } else {
                scan_or_legacy(ctx, range, scenes, EFFICIENT_SCAN_FPS, "settle_scan_1fps").await?
            }
        }
        FrameDetail::Balanced | FrameDetail::Complete => {
            scan_or_legacy(
                ctx,
                range,
                scenes,
                ctx.config.vision.scan_fps,
                "settle_scan",
            )
            .await?
        }
    };

    if frames.detail != FrameDetail::Transcript {
        let interval = if frames.detail == FrameDetail::Complete {
            frames.periodic_interval_sec
        } else {
            frames.periodic_interval_sec.max(MIN_ANCHOR_INTERVAL_SEC)
        };
        if frames.periodic_interval_sec > 0.0 {
            add_static_anchors(&mut requests, range, interval);
        }
        let warning = coverage_warning(frames.detail, range.duration_sec());
        plan.warning = match (plan.warning.take(), warning) {
            (Some(first), Some(second)) => Some(format!("{first}; {second}")),
            (first, second) => first.or(second),
        };
    }

    (plan.pinned_count, plan.dropped_cue_count) =
        pin_cues(&mut requests, range, &ctx.cue_timestamps);
    requests.sort_by(|a, b| a.at_sec.total_cmp(&b.at_sec));
    plan.requests = requests;
    Ok(plan)
}

/// Settle-frame scan, or the periodic + scene-change plan if this file cannot be scanned.
async fn scan_or_legacy(
    ctx: &JobContext,
    range: ProcessingRange,
    scenes: &[SceneChange],
    scan_fps: f64,
    engine: &'static str,
) -> Result<(Vec<FrameRequest>, FramePlan), VidxError> {
    let options = VisualScanOptions {
        scan_fps,
        settle_window_sec: ctx.config.vision.settle_window_sec,
        dedup_window: ctx.config.vision.dedup_window,
        start_sec: range.start_sec,
        end_sec: Some(range.end_sec),
        ..VisualScanOptions::default()
    };
    match scan_visual_candidates(&ctx.config.media.ffmpeg_path, &ctx.source_path, &options).await {
        Ok(scan) => Ok((
            scan_requests(&scan.candidates, range),
            FramePlan {
                transitions: transition_times(&scan.candidates),
                engine,
                ..FramePlan::default()
            },
        )),
        Err(err @ (VidxError::ToolNotFound(_) | VidxError::Config(_))) => Err(err),
        Err(err) => Ok((
            periodic_scene_requests(range, scenes, ctx.config.frames.periodic_interval_sec),
            FramePlan {
                engine: "periodic_scene",
                fallback: true,
                warning: Some(format!("settle-frame scan failed ({err})")),
                ..FramePlan::default()
            },
        )),
    }
}

fn scan_requests(candidates: &[VisualCandidate], range: ProcessingRange) -> Vec<FrameRequest> {
    let end = (range.end_sec - SCAN_END_MARGIN_SEC).max(range.start_sec);
    candidates
        .iter()
        .map(|candidate| FrameRequest {
            at_sec: candidate.at_sec.clamp(range.start_sec, end),
            kind: candidate.kind.clone(),
            meta: FrameVisualMeta {
                sharpness_score: Some(candidate.sharpness_score),
                change_score: Some(candidate.change_score),
                settle_delay_ms: Some(candidate.settle_delay_ms),
                ..FrameVisualMeta::default()
            },
        })
        .collect()
}

/// When each settled state began to appear; topic boundaries belong there, not where the
/// animation ended.
fn transition_times(candidates: &[VisualCandidate]) -> Vec<f64> {
    candidates
        .iter()
        .filter(|candidate| candidate.kind == FrameKind::SettledUiChange)
        .map(|candidate| (candidate.at_sec - candidate.settle_delay_ms as f64 / 1000.0).max(0.0))
        .collect()
}

fn keyframe_requests(keyframes: &[f64], range: ProcessingRange) -> Vec<FrameRequest> {
    let mut requests = Vec::new();
    let end = safe_end(range);
    push_frame_request(
        &mut requests,
        range.start_sec,
        FrameKind::FirstFrame,
        range,
        end,
    );
    for &at_sec in keyframes {
        push_frame_request(&mut requests, at_sec, FrameKind::Keyframe, range, end);
    }
    requests
}

fn periodic_scene_requests(
    range: ProcessingRange,
    scenes: &[SceneChange],
    periodic_interval_sec: f64,
) -> Vec<FrameRequest> {
    let mut requests = Vec::new();
    if range.duration_sec() <= 0.0 {
        return requests;
    }
    let end = safe_end(range);
    push_frame_request(
        &mut requests,
        range.start_sec,
        FrameKind::FirstFrame,
        range,
        end,
    );
    let middle = (range.start_sec + range.end_sec) / 2.0;
    push_frame_request(&mut requests, middle, FrameKind::Periodic, range, end);
    if periodic_interval_sec > 0.0 {
        let mut at_sec = range.start_sec + periodic_interval_sec;
        while at_sec < end {
            push_frame_request(&mut requests, at_sec, FrameKind::Periodic, range, end);
            at_sec += periodic_interval_sec;
        }
    }
    for scene in scenes {
        if scene.at_sec >= range.start_sec && scene.at_sec <= range.end_sec {
            push_frame_request(
                &mut requests,
                scene.at_sec,
                FrameKind::SceneChange,
                range,
                end,
            );
        }
    }
    requests.sort_by(|a, b| a.at_sec.total_cmp(&b.at_sec));
    requests
}

/// Sample long stretches without candidates: the scanner ignores changes too small or too
/// slow to register, and identical anchors are dropped again by deduplication.
fn add_static_anchors(requests: &mut Vec<FrameRequest>, range: ProcessingRange, interval: f64) {
    let end = safe_end(range);
    let mut times = requests.iter().map(|r| r.at_sec).collect::<Vec<_>>();
    times.sort_by(f64::total_cmp);
    if times.is_empty() {
        push_frame_request(requests, range.start_sec, FrameKind::FirstFrame, range, end);
        times.push(range.start_sec);
    }
    times.insert(0, range.start_sec);
    times.push(end);
    for pair in times.windows(2) {
        let gap = pair[1] - pair[0];
        if gap <= STATIC_STRETCH_SEC {
            continue;
        }
        let parts = (gap / interval).ceil() as usize;
        for index in 1..parts {
            let at_sec = pair[0] + gap * index as f64 / parts as f64;
            push_frame_request(requests, at_sec, FrameKind::Periodic, range, end);
        }
    }
}

/// Add `--timestamps` cues at exactly the requested times; returns how many were pinned and
/// how many lie outside the range.
fn pin_cues(
    requests: &mut Vec<FrameRequest>,
    range: ProcessingRange,
    cue_timestamps: &[f64],
) -> (usize, usize) {
    let mut dropped = 0;
    for &at_sec in cue_timestamps {
        if at_sec < range.start_sec || at_sec > range.end_sec {
            dropped += 1;
        } else if let Some(nearby) = requests.iter_mut().find(|request| {
            request.kind != FrameKind::TimestampCue
                && (request.at_sec - at_sec).abs() < MIN_REQUEST_GAP_SEC
        }) {
            nearby.kind = FrameKind::TimestampCue;
            nearby.at_sec = at_sec;
        } else {
            requests.push(FrameRequest {
                at_sec,
                kind: FrameKind::TimestampCue,
                meta: FrameVisualMeta::default(),
            });
        }
    }
    (cue_timestamps.len() - dropped, dropped)
}

fn safe_end(range: ProcessingRange) -> f64 {
    if range.duration_sec() > END_MARGIN_SEC {
        range.end_sec - END_MARGIN_SEC
    } else {
        range.end_sec
    }
}

fn push_frame_request(
    requests: &mut Vec<FrameRequest>,
    at_sec: f64,
    kind: FrameKind,
    range: ProcessingRange,
    safe_end: f64,
) {
    let at_sec = at_sec.clamp(range.start_sec, safe_end);
    if let Some(existing) = requests
        .iter_mut()
        .find(|request| (request.at_sec - at_sec).abs() < MIN_REQUEST_GAP_SEC)
    {
        if frame_kind_priority(&kind) > frame_kind_priority(&existing.kind) {
            existing.kind = kind;
            existing.at_sec = at_sec;
        }
        return;
    }

    requests.push(FrameRequest {
        at_sec,
        kind,
        meta: FrameVisualMeta::default(),
    });
}

fn frame_kind_priority(kind: &FrameKind) -> u8 {
    match kind {
        FrameKind::TimestampCue => 5,
        FrameKind::SceneChange | FrameKind::SettledUiChange => 4,
        FrameKind::Keyframe | FrameKind::PreTransition => 3,
        FrameKind::FirstFrame => 2,
        FrameKind::Periodic | FrameKind::Uniform => 1,
    }
}

fn coverage_warning(detail: FrameDetail, duration_sec: f64) -> Option<String> {
    match detail {
        FrameDetail::Efficient => {
            Some("efficient detail samples keyframes and can miss short-lived screens".to_string())
        }
        FrameDetail::Balanced if duration_sec > 600.0 => Some(format!(
            "balanced detail is sparse for long videos ({:.1}s); use a focused range or complete detail for denser coverage",
            duration_sec
        )),
        FrameDetail::Complete if duration_sec > 600.0 => {
            Some("complete detail is uncapped and may produce many image artifacts".to_string())
        }
        _ => None,
    }
}

async fn extract_candidates(
    ctx: &JobContext,
    plan: &mut FramePlan,
    range: ProcessingRange,
    fps: f64,
    image_dir: &Path,
) -> Result<Vec<FrameCandidate>, VidxError> {
    let mut requests = std::mem::take(&mut plan.requests);
    let options = FrameExtractOptions {
        max_width: ctx.config.vision.max_width,
        jpeg_qscale: FRAME_JPEG_QSCALE,
        concurrency: ctx.config.general.parallelism,
    };
    let extract = async |stamps: &[f64], dir: &Path| {
        extract_frames(
            &ctx.config.media.ffmpeg_path,
            &ctx.source_path,
            stamps,
            dir,
            &options,
        )
        .await
    };
    let stamps = requests
        .iter()
        .map(|request| request.at_sec)
        .collect::<Vec<_>>();
    let files = extract(&stamps, image_dir).await?;

    // Only back up if a seek actually reached EOF. Round down to the precision of
    // ffmpeg's -ss argument so it doesn't skip the last picture at fractional rates.
    let interval = if fps.is_finite() && fps > 0.0 {
        1.0 / fps
    } else {
        END_MARGIN_SEC
    };
    let end = (((range.end_sec - interval) * 1000.0).floor() / 1000.0).max(range.start_sec);
    let is_cue = |request: &FrameRequest| request.kind == FrameKind::TimestampCue;
    let after_last_frame = requests
        .iter()
        .zip(&files)
        .position(|(request, file)| is_cue(request) && request.at_sec > end && !file.is_file());
    let end_is_pinned = requests
        .iter()
        .zip(&files)
        .any(|(request, file)| is_cue(request) && request.at_sec >= end && file.is_file());
    if let Some(index) = after_last_frame.filter(|_| !end_is_pinned) {
        let retry_dir = image_dir.join("end");
        let last = extract(&[end], &retry_dir).await?;
        if last[0].is_file() {
            std::fs::rename(&last[0], &files[index])?;
            let warning = format!("no frame at {:.3}s, used {end:.3}s", requests[index].at_sec);
            plan.warning = Some(match plan.warning.take() {
                Some(previous) => format!("{previous}; {warning}"),
                None => warning,
            });
            plan.fallback = true;
            requests[index].at_sec = end;
        }
        std::fs::remove_dir(&retry_dir)?;
    }

    let mut candidates = files
        .into_iter()
        .zip(&requests)
        .filter(|(file, _)| file.is_file())
        .map(|(file, request)| FrameCandidate {
            path: file
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string(),
            at_sec: request.at_sec,
            kind: request.kind.clone(),
            meta: request.meta.clone(),
            dhash: dhash_from_path(&file).ok(),
            luma_thumb: luma_thumb_from_path(&file).ok(),
            file,
        })
        .collect::<Vec<_>>();
    candidates.sort_by(|a, b| a.at_sec.total_cmp(&b.at_sec));
    Ok(candidates)
}

fn no_frames(
    detail: FrameDetail,
    engine: &str,
    range: ProcessingRange,
    max_frames: Option<usize>,
    fallback: bool,
    warning: &str,
) -> FrameStageArtifact {
    FrameStageArtifact {
        frames: Vec::new(),
        selection: FrameSelectionReport {
            detail,
            engine: engine.to_string(),
            focus_start_sec: range.start_sec,
            focus_end_sec: range.end_sec,
            pinned_count: 0,
            dropped_cue_count: 0,
            candidate_count: 0,
            selected_count: 0,
            deduped_count: 0,
            capped_count: 0,
            max_frames,
            dedup_method: "none".to_string(),
            fallback,
            warning: Some(warning.to_string()),
        },
        transitions: Vec::new(),
        ocr_error: None,
        ocr: None,
    }
}

fn select_frame_candidates(
    candidates: Vec<FrameCandidate>,
    limits: SelectionLimits,
    detail: FrameDetail,
    range: ProcessingRange,
    plan: FramePlan,
) -> FrameStageArtifact {
    let candidate_count = candidates.len();
    let deduped = dedupe_frame_candidates(
        candidates,
        limits.delta_threshold,
        limits.distance_threshold,
    );
    let deduped_count = candidate_count - deduped.len();
    let selected = cap_frame_candidates(deduped, limits.max_frames);
    let capped_count = candidate_count - deduped_count - selected.len();
    let frames = selected
        .into_iter()
        .map(|candidate| FrameArtifact {
            path: candidate.path,
            at_sec: candidate.at_sec,
            kind: candidate.kind,
            analyzed: true,
            image_hash: String::new(),
            meta: candidate.meta,
        })
        .collect::<Vec<_>>();

    FrameStageArtifact {
        selection: FrameSelectionReport {
            detail,
            engine: plan.engine.to_string(),
            focus_start_sec: range.start_sec,
            focus_end_sec: range.end_sec,
            pinned_count: plan.pinned_count,
            dropped_cue_count: plan.dropped_cue_count,
            candidate_count,
            selected_count: frames.len(),
            deduped_count,
            capped_count,
            max_frames: limits.max_frames,
            dedup_method: "luma_delta_or_dhash".to_string(),
            fallback: plan.fallback,
            warning: plan.warning,
        },
        frames,
        transitions: plan.transitions,
        ocr_error: None,
        ocr: None,
    }
}

/// Drop frames that look like the previously kept one.
///
/// Pinned cues are always kept. So are scanner candidates: the scanner already deduplicated
/// them block by block, and this whole-frame comparison would discard small dialogs.
fn dedupe_frame_candidates(
    candidates: Vec<FrameCandidate>,
    delta_threshold: f64,
    distance_threshold: usize,
) -> Vec<FrameCandidate> {
    let mut kept: Vec<FrameCandidate> = Vec::new();
    let mut last_luma_thumb: Option<Vec<u8>> = None;
    let mut last_dhash: Option<u64> = None;

    for candidate in candidates {
        let exempt =
            candidate.kind == FrameKind::TimestampCue || candidate.meta.change_score.is_some();
        let duplicate_by_delta = candidate
            .luma_thumb
            .as_ref()
            .zip(last_luma_thumb.as_ref())
            .is_some_and(|(thumb, previous)| mean_abs_delta(thumb, previous) <= delta_threshold);
        let duplicate_by_hash = candidate
            .dhash
            .zip(last_dhash)
            .is_some_and(|(hash, previous)| hamming_distance(hash, previous) <= distance_threshold);

        if !exempt && (duplicate_by_delta || duplicate_by_hash) {
            delete_candidate_file(&candidate);
            continue;
        }

        if let Some(thumb) = candidate.luma_thumb.as_ref() {
            last_luma_thumb = Some(thumb.clone());
        }
        if candidate.dhash.is_some() {
            last_dhash = candidate.dhash;
        }
        kept.push(candidate);
    }

    kept
}

/// Enforce the budget: pinned cues first, then settled states, then transitional frames,
/// then anchors. The first group that does not fit is sampled evenly over time.
fn cap_frame_candidates(
    candidates: Vec<FrameCandidate>,
    max_frames: Option<usize>,
) -> Vec<FrameCandidate> {
    let Some(max_frames) = max_frames.filter(|max_frames| candidates.len() > *max_frames) else {
        return candidates;
    };

    let tier = |kind: &FrameKind| match kind {
        FrameKind::TimestampCue => 0,
        FrameKind::SettledUiChange
        | FrameKind::SceneChange
        | FrameKind::FirstFrame
        | FrameKind::Keyframe => 1,
        FrameKind::PreTransition => 2,
        FrameKind::Periodic | FrameKind::Uniform => 3,
    };
    let mut keep = vec![false; candidates.len()];
    let mut remaining = max_frames;
    for current in 0..=3 {
        let members = (0..candidates.len())
            .filter(|&index| tier(&candidates[index].kind) == current)
            .collect::<Vec<_>>();
        for position in even_sample_indices(members.len(), remaining) {
            keep[members[position]] = true;
            remaining -= 1;
        }
    }

    let mut selected = Vec::with_capacity(max_frames);
    for (candidate, keep) in candidates.into_iter().zip(keep) {
        if keep {
            selected.push(candidate);
        } else {
            delete_candidate_file(&candidate);
        }
    }
    selected
}

fn even_sample_indices(count: usize, n: usize) -> Vec<usize> {
    if count == 0 || n == 0 {
        return Vec::new();
    }
    if n >= count {
        return (0..count).collect();
    }
    if n == 1 {
        return vec![0];
    }

    let last = count - 1;
    (0..n)
        .map(|idx| (idx * last + (n - 1) / 2) / (n - 1))
        .collect()
}

fn delete_candidate_file(candidate: &FrameCandidate) {
    let _ = std::fs::remove_file(&candidate.file);
}

/// Frames worth a caption, at most `max_per_chunk` per `(start, end)` range: settled changes
/// first, the largest change first, then by time.
pub(crate) fn select_caption_frames(
    frames: &[FrameArtifact],
    chunk_ranges: &[(f64, f64)],
    max_per_chunk: usize,
) -> Vec<usize> {
    let mut selected = Vec::new();
    for &(start_sec, end_sec) in chunk_ranges {
        let mut indices = (0..frames.len())
            .filter(|&index| (start_sec..=end_sec).contains(&frames[index].at_sec))
            .collect::<Vec<_>>();
        indices.sort_by(|&left, &right| {
            let (left, right) = (&frames[left], &frames[right]);
            let change = |frame: &FrameArtifact| frame.meta.change_score.unwrap_or(0.0);
            frame_kind_priority(&right.kind)
                .cmp(&frame_kind_priority(&left.kind))
                .then(change(right).total_cmp(&change(left)))
                .then(
                    left.at_sec
                        .partial_cmp(&right.at_sec)
                        .unwrap_or(Ordering::Equal),
                )
        });
        selected.extend(indices.into_iter().take(max_per_chunk));
    }
    selected.sort_unstable();
    selected.dedup();
    selected
}

#[cfg(test)]
mod tests {
    use super::*;

    fn range(start_sec: f64, end_sec: f64) -> ProcessingRange {
        ProcessingRange { start_sec, end_sec }
    }

    fn scene(at_sec: f64) -> SceneChange {
        SceneChange { at_sec, score: 0.0 }
    }

    fn limits(max_frames: Option<usize>, delta_threshold: f64) -> SelectionLimits {
        SelectionLimits {
            max_frames,
            delta_threshold,
            distance_threshold: 0,
        }
    }

    fn select(candidates: Vec<FrameCandidate>, limits: SelectionLimits) -> FrameStageArtifact {
        select_frame_candidates(
            candidates,
            limits,
            FrameDetail::Balanced,
            range(0.0, 60.0),
            FramePlan::default(),
        )
    }

    fn frame_candidate(at_sec: f64, luma: Option<Vec<u8>>) -> FrameCandidate {
        let path = format!("/tmp/nonexistent_frame_{at_sec:.1}.jpg");
        FrameCandidate {
            file: PathBuf::from(&path),
            path,
            at_sec,
            kind: FrameKind::SceneChange,
            meta: FrameVisualMeta::default(),
            dhash: None,
            luma_thumb: luma,
        }
    }

    fn times(artifact: &FrameStageArtifact) -> Vec<f64> {
        artifact.frames.iter().map(|frame| frame.at_sec).collect()
    }

    #[test]
    fn test_periodic_scene_requests_bounds_without_cap() {
        let requests = periodic_scene_requests(range(0.0, 60.0), &[scene(10.0), scene(50.0)], 20.0);

        assert!(
            requests
                .iter()
                .all(|request| request.at_sec >= 0.0 && request.at_sec <= 60.0)
        );
        assert!(
            requests
                .iter()
                .any(|request| request.kind == FrameKind::SceneChange)
        );
        assert!(
            requests.len() > 5,
            "candidate generation must not apply frame caps"
        );
    }

    #[test]
    fn test_requests_apply_focus_and_cue_pins() {
        let focus = range(20.0, 40.0);
        let mut requests = periodic_scene_requests(focus, &[scene(10.0), scene(30.0)], 10.0);
        let (pinned, dropped) = pin_cues(&mut requests, focus, &[15.0, 25.0, 45.0]);

        assert!(
            requests
                .iter()
                .all(|request| request.at_sec >= 20.0 && request.at_sec <= 40.0)
        );
        assert!(
            requests
                .iter()
                .any(|request| request.kind == FrameKind::SceneChange && request.at_sec == 30.0)
        );
        assert!(
            requests
                .iter()
                .any(|request| request.kind == FrameKind::TimestampCue && request.at_sec == 25.0)
        );
        assert_eq!((pinned, dropped), (1, 2));
    }

    fn scan_candidate(at_sec: f64, settle_delay_ms: u64, kind: FrameKind) -> VisualCandidate {
        VisualCandidate {
            at_sec,
            kind,
            change_score: 42.0,
            sharpness_score: 310.0,
            settle_delay_ms,
            dhash: 0,
            block_luma: Vec::new(),
            hot_block: 0,
        }
    }

    #[test]
    fn test_scan_requests_keep_scores_and_transitions_start_before_settling() {
        let candidates = [
            scan_candidate(0.5, 0, FrameKind::FirstFrame),
            scan_candidate(9.98, 1500, FrameKind::SettledUiChange),
        ];
        let requests = scan_requests(&candidates, range(0.0, 10.0));
        assert_eq!(requests[1].at_sec, 9.9);
        assert_eq!(requests[1].meta.change_score, Some(42.0));
        assert_eq!(requests[1].meta.sharpness_score, Some(310.0));
        assert_eq!(requests[1].meta.settle_delay_ms, Some(1500));
        let transitions = transition_times(&candidates);
        assert_eq!(transitions.len(), 1);
        assert!((transitions[0] - 8.48).abs() < 1e-9);
    }

    #[test]
    fn test_static_anchors_only_fill_long_gaps() {
        let focus = range(0.0, 70.0);
        let mut requests = scan_requests(
            &[
                scan_candidate(1.0, 0, FrameKind::FirstFrame),
                scan_candidate(15.0, 0, FrameKind::SettledUiChange),
            ],
            focus,
        );
        add_static_anchors(&mut requests, focus, 10.0);
        let anchors = requests
            .iter()
            .filter(|request| request.kind == FrameKind::Periodic)
            .map(|request| request.at_sec)
            .collect::<Vec<_>>();
        assert_eq!(anchors.len(), 5, "{anchors:?}");
        assert!(anchors.iter().all(|at_sec| *at_sec > 15.0));

        let mut empty = Vec::new();
        add_static_anchors(&mut empty, range(5.0, 12.0), 10.0);
        assert_eq!(empty.len(), 1);
        assert_eq!(empty[0].kind, FrameKind::FirstFrame);
    }

    #[test]
    fn test_even_sample_indices_preserves_first_and_last() {
        assert_eq!(even_sample_indices(10, 4), vec![0, 3, 6, 9]);
        assert_eq!(even_sample_indices(10, 1), vec![0]);
        assert_eq!(even_sample_indices(3, 5), vec![0, 1, 2]);
    }

    #[test]
    fn test_select_frame_candidates_dedupes_before_cap() {
        let candidates = vec![
            frame_candidate(0.0, Some(vec![0, 0, 0, 0])),
            frame_candidate(1.0, Some(vec![0, 0, 0, 0])),
            frame_candidate(2.0, Some(vec![255, 255, 255, 255])),
            frame_candidate(3.0, Some(vec![255, 255, 255, 255])),
            frame_candidate(4.0, Some(vec![0, 0, 0, 0])),
        ];

        let artifact = select(candidates, limits(Some(10), 2.0));

        assert_eq!(artifact.selection.candidate_count, 5);
        assert_eq!(artifact.selection.deduped_count, 2);
        assert_eq!(artifact.selection.capped_count, 0);
        assert_eq!(times(&artifact), vec![0.0, 2.0, 4.0]);
    }

    #[test]
    fn test_dedupe_keeps_scanner_candidates_that_look_alike_as_a_whole() {
        let mut dialog = frame_candidate(1.0, Some(vec![1, 0, 0, 0]));
        dialog.meta.change_score = Some(30.0);
        let anchor = frame_candidate(2.0, Some(vec![1, 0, 0, 0]));
        let kept = dedupe_frame_candidates(
            vec![frame_candidate(0.0, Some(vec![0; 4])), dialog, anchor],
            2.0,
            0,
        );
        assert_eq!(
            kept.iter().map(|frame| frame.at_sec).collect::<Vec<_>>(),
            vec![0.0, 1.0]
        );
    }

    #[test]
    fn test_select_frame_candidates_caps_by_even_sampling() {
        let candidates = (0..12)
            .map(|idx| frame_candidate(idx as f64, Some(vec![idx as u8 * 20; 4])))
            .collect::<Vec<_>>();

        let artifact = select(candidates, limits(Some(5), 0.0));

        assert_eq!(artifact.selection.candidate_count, 12);
        assert_eq!(artifact.selection.selected_count, 5);
        assert_eq!(artifact.selection.capped_count, 7);
        assert_eq!(times(&artifact), vec![0.0, 3.0, 6.0, 8.0, 11.0]);
    }

    #[test]
    fn test_select_frame_candidates_preserves_timestamp_cues_over_cap() {
        let mut candidates = (0..8)
            .map(|idx| frame_candidate(idx as f64, Some(vec![idx as u8; 4])))
            .collect::<Vec<_>>();
        candidates[3].kind = FrameKind::TimestampCue;
        candidates[6].kind = FrameKind::TimestampCue;

        let artifact = select(candidates, limits(Some(3), 0.0));

        assert_eq!(artifact.frames.len(), 3);
        assert!(times(&artifact).contains(&3.0));
        assert!(times(&artifact).contains(&6.0));
    }

    #[test]
    fn test_cap_drops_anchors_before_settled_frames() {
        let mut candidates = (0..6)
            .map(|idx| frame_candidate(idx as f64, None))
            .collect::<Vec<_>>();
        for index in [0, 2, 4] {
            candidates[index].kind = FrameKind::Periodic;
        }
        let artifact = select(candidates, limits(Some(3), 0.0));
        assert_eq!(times(&artifact), vec![1.0, 3.0, 5.0]);
    }

    #[test]
    fn test_coverage_warning_by_detail() {
        assert!(
            coverage_warning(FrameDetail::Efficient, 30.0)
                .unwrap()
                .contains("keyframes")
        );
        assert_eq!(coverage_warning(FrameDetail::Balanced, 30.0), None);
        assert!(coverage_warning(FrameDetail::Balanced, 900.0).is_some());
    }

    #[test]
    fn test_select_caption_frames_prefers_largest_settled_changes() {
        let frame = |at_sec: f64, kind: FrameKind, change: f64| FrameArtifact {
            path: format!("{at_sec}.jpg"),
            at_sec,
            kind,
            analyzed: true,
            image_hash: String::new(),
            meta: FrameVisualMeta {
                change_score: Some(change),
                ..FrameVisualMeta::default()
            },
        };
        let frames = vec![
            frame(1.0, FrameKind::Periodic, 0.0),
            frame(2.0, FrameKind::SettledUiChange, 12.0),
            frame(3.0, FrameKind::SettledUiChange, 90.0),
            frame(4.0, FrameKind::SettledUiChange, 40.0),
            frame(11.0, FrameKind::Periodic, 0.0),
        ];
        let ranges = [(0.0, 10.0), (10.0, 20.0)];
        assert_eq!(select_caption_frames(&frames, &ranges, 2), vec![2, 3, 4]);
        assert!(select_caption_frames(&frames, &ranges, 0).is_empty());
    }

    #[cfg(unix)]
    fn write_script(path: &Path, body: &str) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::write(path, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    fn names(dir: &Path) -> Vec<String> {
        let mut names = std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().to_string())
            .collect::<Vec<_>>();
        names.sort();
        names
    }

    /// Job whose ffmpeg runs `body`, with cues at 1 s and 3 s and no other frames.
    #[cfg(unix)]
    fn cue_job(dir: &Path, body: &str) -> JobContext {
        use crate::testing::{job_context, offline_config};

        let ffmpeg = dir.join("ffmpeg");
        write_script(&ffmpeg, &format!("[ \"$1\" = -version ] && exit 0\n{body}"));
        let mut config = offline_config();
        config.media.ffmpeg_path = ffmpeg.to_string_lossy().to_string();
        config.frames.detail = FrameDetail::Transcript;
        let mut ctx = job_context("a.mp4".into(), dir.join("out"), config);
        ctx.cue_timestamps = vec![1.0, 3.0];
        ctx
    }

    /// ffmpeg writes its last argument.
    #[cfg(unix)]
    fn writes(content: &str) -> String {
        format!("for out; do :; done; echo {content} > \"$out\"")
    }

    #[cfg(unix)]
    async fn select_in(ctx: &JobContext) -> Result<FrameStageArtifact, VidxError> {
        select_frames(ctx, range(0.0, 10.0), &[], Some(0.0)).await
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_select_frames_publishes_a_new_generation_next_to_the_old_one() {
        let dir = tempfile::tempdir().unwrap();
        let old_ctx = cue_job(dir.path(), &writes("old"));
        let images = old_ctx.out_dir.join("images");
        let old = select_in(&old_ctx).await.unwrap();
        assert!(frames_are_intact(&old, &old_ctx.out_dir));
        assert_eq!(old.frames[0].image_hash, hash::sha256_str("old\n"));
        let generation = Path::new(&old.frames[0].path).parent().unwrap();
        assert!(is_generation(generation.file_name().unwrap()));
        assert_eq!(generation.parent(), Some(Path::new("images/test_video")));

        // The first frame is written before the second one fails.
        let failing = cue_job(
            dir.path(),
            &format!(
                "case \"$*\" in *' 3.000 '*) sleep 0.2; exit 1 ;; esac\n{}",
                writes("new")
            ),
        );
        assert!(select_in(&failing).await.is_err());
        assert!(frames_are_intact(&old, &old_ctx.out_dir));
        assert_eq!(names(&images), ["test_video"], "no staging leftovers");

        let ctx = cue_job(dir.path(), &writes("new"));
        let new = select_in(&ctx).await.unwrap();
        assert_ne!(new.frames[0].path, old.frames[0].path);
        for stage in [&old, &new] {
            assert!(frames_are_intact(stage, &ctx.out_dir));
        }
        assert_eq!(names(&images.join("test_video")).len(), 2);

        prune_generations(&ctx.out_dir, "test_video", &new.frames).unwrap();
        assert!(frames_are_intact(&new, &ctx.out_dir));
        assert_eq!(names(&images.join("test_video")).len(), 1);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_select_frames_repairs_a_damaged_generation_in_place() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = cue_job(dir.path(), &writes("same"));
        let first = select_in(&ctx).await.unwrap();
        let paths = [0, 1].map(|index| ctx.out_dir.join(&first.frames[index].path));
        std::fs::write(&paths[0], "edited").unwrap();
        std::fs::remove_file(&paths[1]).unwrap();
        assert!(!frames_are_intact(&first, &ctx.out_dir));

        let second = select_in(&ctx).await.unwrap();

        assert_eq!(second.frames[0].path, first.frames[0].path);
        assert!(frames_are_intact(&first, &ctx.out_dir));
        assert_eq!(names(&ctx.out_dir.join("images")), ["test_video"]);
    }

    #[test]
    fn test_staging_does_not_remove_a_preexisting_directory() {
        let dir = tempfile::tempdir().unwrap();
        let other = dir.path().join("images/.sample.staging");
        std::fs::create_dir_all(&other).unwrap();
        std::fs::write(other.join("keep"), "mine").unwrap();
        drop(StagedFrames::create(dir.path(), "sample").unwrap());
        assert_eq!(std::fs::read(other.join("keep")).unwrap(), b"mine");
    }

    #[test]
    fn test_prune_generations_leaves_foreign_files_alone() {
        let dir = tempfile::tempdir().unwrap();
        let parent = dir.path().join("images/v");
        for file in [
            "gen_aaaaaaaaaaaa/frame_000.jpg",
            "gen_bbbbbbbbbbbb/frame_000.jpg",
            "gen_cccccccccccc/frame_000.jpg",
            "gen_cccccccccccc/notes.txt",
            "gen_mine/frame_000.jpg",
            "frame_000.jpg",
            "notes.txt",
        ] {
            let path = parent.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, "x").unwrap();
        }
        let current = FrameArtifact {
            path: "images/v/gen_aaaaaaaaaaaa/frame_000.jpg".to_string(),
            at_sec: 0.0,
            kind: FrameKind::FirstFrame,
            analyzed: true,
            image_hash: String::new(),
            meta: FrameVisualMeta::default(),
        };

        prune_generations(dir.path(), "v", &[current]).unwrap();

        assert_eq!(
            names(&parent),
            [
                "gen_aaaaaaaaaaaa",
                "gen_cccccccccccc",
                "gen_mine",
                "notes.txt"
            ]
        );
        assert_eq!(names(&parent.join("gen_cccccccccccc")), ["notes.txt"]);
        assert_eq!(names(&parent.join("gen_mine")), ["frame_000.jpg"]);
        prune_generations(dir.path(), "no such video", &[]).unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_no_video_stream_reports_all_requested_cues_as_dropped() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = cue_job(dir.path(), "exit 1");
        let stage = select_frames(&ctx, range(0.0, 10.0), &[], None)
            .await
            .unwrap();
        assert_eq!(stage.selection.dropped_cue_count, 2);
        assert_eq!(stage.selection.pinned_count, 0);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_pinned_cues_keep_their_exact_times() {
        let dir = tempfile::tempdir().unwrap();
        let mut ctx = cue_job(dir.path(), &writes("same"));
        ctx.cue_timestamps = vec![1.0, 1.2, 9.8];

        let stage = select_in(&ctx).await.unwrap();

        assert_eq!(times(&stage), [1.0, 1.2, 9.8]);
        assert_eq!(stage.selection.pinned_count, 3);
        assert_eq!(stage.selection.dropped_cue_count, 0);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_cues_after_the_last_frame_share_it_and_are_counted_as_dropped() {
        let dir = tempfile::tempdir().unwrap();
        let body = format!(
            "case \"$*\" in *' 9.950 '*|*' 10.000 '*) exit 0 ;; esac\n{}",
            writes("image")
        );
        let mut ctx = cue_job(dir.path(), &body);
        ctx.cue_timestamps = vec![1.0, 9.95, 10.0, 12.0];

        let stage = select_in(&ctx).await.unwrap();

        assert_eq!(times(&stage), [1.0, 9.5]);
        assert!(frames_are_intact(&stage, &ctx.out_dir));
        assert_eq!(stage.selection.pinned_count, 2);
        assert_eq!(stage.selection.dropped_cue_count, 2);
    }
}
