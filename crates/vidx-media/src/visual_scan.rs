//! Single-pass streaming visual scanner.
//!
//! One `ffmpeg` process decodes the video to `320x180` grayscale at `scan_fps` and
//! pipes raw frames to us. For every frame we measure localized change on an 8x6
//! block grid (so a small menu or dialog is not averaged away by a static screen),
//! track transition bursts, and emit a frame once the UI has settled for
//! `settle_window_sec`, choosing the sharpest (Laplacian variance) frame of the settle
//! window. Candidates are deduplicated against a sliding window of recent candidates
//! with both a 64-bit dHash and the block-luma layout.

use std::collections::VecDeque;
use std::path::Path;
use std::process::Stdio;

use tokio::io::AsyncReadExt;
use tokio::process::Command;
use vidx_core::{FrameKind, VidxError};

/// Scan frame width in pixels.
pub const SCAN_WIDTH: usize = 320;
/// Scan frame height in pixels.
pub const SCAN_HEIGHT: usize = 180;
/// Block grid columns for localized change detection.
pub const GRID_COLS: usize = 8;
/// Block grid rows for localized change detection.
pub const GRID_ROWS: usize = 6;
const BLOCKS: usize = GRID_COLS * GRID_ROWS;

/// Scanner tunables. Change scores are mean absolute luma differences (0-255) of the
/// most-changed block.
#[derive(Debug, Clone)]
pub struct VisualScanOptions {
    pub scan_fps: f64,
    pub settle_window_sec: f64,
    pub dedup_window: usize,
    /// Block change at or above this starts (or continues) a transition burst.
    pub change_threshold: f64,
    /// Block change below this counts as "still" for settling.
    pub stable_threshold: f64,
    /// Candidates within this dHash distance *and* block-luma delta are duplicates.
    pub dhash_distance: u32,
    pub block_dedup_threshold: f64,
    /// Absolute source start time (seconds) to scan from.
    pub start_sec: f64,
    /// Optional absolute source end time.
    pub end_sec: Option<f64>,
}

impl Default for VisualScanOptions {
    fn default() -> Self {
        Self {
            scan_fps: 4.0,
            settle_window_sec: 0.5,
            dedup_window: 12,
            change_threshold: 8.0,
            stable_threshold: 2.5,
            dhash_distance: 4,
            block_dedup_threshold: 6.0,
            start_sec: 0.0,
            end_sec: None,
        }
    }
}

/// A frame worth extracting at full resolution.
#[derive(Debug, Clone, PartialEq)]
pub struct VisualCandidate {
    pub at_sec: f64,
    pub kind: FrameKind,
    /// Block-level change between this frame and the state before the transition.
    pub change_score: f64,
    /// Laplacian variance on the scan-resolution frame.
    pub sharpness_score: f64,
    /// Time from the start of the transition burst to this frame.
    pub settle_delay_ms: u64,
    pub dhash: u64,
    /// Mean luma per 8x6 grid block, row-major.
    pub block_luma: Vec<f32>,
    /// Index of the grid block that changed most (where the UI change happened).
    pub hot_block: usize,
}

/// Counters describing one scan.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VisualScanReport {
    pub frames_scanned: usize,
    pub transitions: usize,
    pub candidates: usize,
    pub deduped: usize,
}

/// Scan output.
#[derive(Debug, Clone, Default)]
pub struct VisualScanResult {
    pub candidates: Vec<VisualCandidate>,
    pub report: VisualScanReport,
}

/// Decode `video_path` once through ffmpeg and return settle-frame candidates.
pub async fn scan_visual_candidates(
    ffmpeg_path: &str,
    video_path: &Path,
    options: &VisualScanOptions,
) -> Result<VisualScanResult, VidxError> {
    if !(options.scan_fps.is_finite() && options.scan_fps > 0.0) {
        return Err(VidxError::Config(format!(
            "vision.scan_fps must be positive, got {}",
            options.scan_fps
        )));
    }

    let mut command = Command::new(ffmpeg_path);
    command.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
    if options.start_sec > 0.0 {
        command.arg("-ss").arg(format!("{:.3}", options.start_sec));
    }
    command.arg("-i").arg(video_path);
    if let Some(end_sec) = options.end_sec {
        command
            .arg("-t")
            .arg(format!("{:.3}", (end_sec - options.start_sec).max(0.0)));
    }
    command
        .arg("-an")
        .arg("-vf")
        .arg(format!(
            "fps={},scale={SCAN_WIDTH}:{SCAN_HEIGHT}:flags=area,format=gray",
            options.scan_fps
        ))
        .args(["-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let mut child = command.spawn().map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            VidxError::ToolNotFound(format!("ffmpeg not found at: {ffmpeg_path}"))
        } else {
            VidxError::Media(format!("failed to start ffmpeg visual scan: {e}"))
        }
    })?;

    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| VidxError::Media("ffmpeg stdout not captured".to_string()))?;
    let mut stderr = child
        .stderr
        .take()
        .ok_or_else(|| VidxError::Media("ffmpeg stderr not captured".to_string()))?;
    // Drain stderr concurrently so a chatty ffmpeg can never block on a full pipe.
    let stderr_task = tokio::spawn(async move {
        let mut buf = Vec::new();
        stderr.read_to_end(&mut buf).await.map(|_| buf)
    });

    let mut scanner = VisualScanner::new(options.clone());
    let mut frame = vec![0u8; SCAN_WIDTH * SCAN_HEIGHT];
    let mut index = 0usize;
    let leftover = loop {
        let filled = read_frame(&mut stdout, &mut frame)
            .await
            .map_err(|e| VidxError::Media(format!("ffmpeg pipe read failed: {e}")))?;
        if filled < frame.len() {
            break filled;
        }
        scanner.push_frame(options.start_sec + index as f64 / options.scan_fps, &frame);
        index += 1;
    };

    let status = child
        .wait()
        .await
        .map_err(|e| VidxError::Media(format!("ffmpeg visual scan did not exit: {e}")))?;
    let stderr_bytes = stderr_task
        .await
        .map_err(|e| VidxError::Media(format!("ffmpeg stderr task failed: {e}")))?
        .map_err(|e| VidxError::Media(format!("ffmpeg stderr read failed: {e}")))?;
    if !status.success() {
        return Err(VidxError::Media(format!(
            "ffmpeg visual scan failed after {index} frames ({status}): {}",
            String::from_utf8_lossy(&stderr_bytes).trim()
        )));
    }
    if leftover > 0 {
        return Err(VidxError::Media(format!(
            "ffmpeg visual scan ended with an incomplete frame after {index} frames"
        )));
    }

    Ok(scanner.finish())
}

/// Fill `frame` and return how much was read; less than its length means end of output.
async fn read_frame(
    stdout: &mut (impl AsyncReadExt + Unpin),
    frame: &mut [u8],
) -> std::io::Result<usize> {
    let mut filled = 0;
    while filled < frame.len() {
        match stdout.read(&mut frame[filled..]).await? {
            0 => break,
            count => filled += count,
        }
    }
    Ok(filled)
}

/// Per-frame features computed once and reused for change, settle, and dedup logic.
#[derive(Debug, Clone)]
struct FrameFeatures {
    at_sec: f64,
    block_luma: [f32; BLOCKS],
    dhash: u64,
    sharpness: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Phase {
    /// Before the first frame settled.
    Initial,
    /// Inside a transition burst that started at `started_sec`.
    Transition { started_sec: f64 },
    /// Settled and already emitted.
    Settled,
}

/// Incremental scanner state machine; feed frames with [`VisualScanner::push_frame`].
pub struct VisualScanner {
    options: VisualScanOptions,
    settle_frames: usize,
    previous: Option<Vec<u8>>,
    phase: Phase,
    /// Consecutive still frames since the last change.
    still_run: Vec<FrameFeatures>,
    /// Whether the current still run already produced a candidate.
    still_run_emitted: bool,
    /// Block layout of the last settled state (reference for gradual drift and score).
    reference: Option<[f32; BLOCKS]>,
    /// Frames seen during the current burst (used if the video ends mid-transition).
    burst_frames: Vec<FrameFeatures>,
    hot_block: usize,
    recent: VecDeque<(u64, [f32; BLOCKS])>,
    result: VisualScanResult,
}

impl VisualScanner {
    /// Create a scanner.
    pub fn new(options: VisualScanOptions) -> Self {
        let settle_frames = ((options.settle_window_sec * options.scan_fps).ceil() as usize).max(1);
        Self {
            options,
            settle_frames,
            previous: None,
            phase: Phase::Initial,
            still_run: Vec::new(),
            still_run_emitted: false,
            reference: None,
            burst_frames: Vec::new(),
            hot_block: 0,
            recent: VecDeque::new(),
            result: VisualScanResult::default(),
        }
    }

    /// Feed one `SCAN_WIDTH x SCAN_HEIGHT` grayscale frame.
    pub fn push_frame(&mut self, at_sec: f64, gray: &[u8]) {
        debug_assert_eq!(gray.len(), SCAN_WIDTH * SCAN_HEIGHT);
        self.result.report.frames_scanned += 1;
        let features = FrameFeatures {
            at_sec,
            block_luma: block_luma(gray),
            dhash: dhash64(gray),
            sharpness: laplacian_variance(gray),
        };
        let (change, hot) = match &self.previous {
            Some(previous) => block_change(previous, gray),
            None => (0.0, 0),
        };
        self.previous = Some(gray.to_vec());

        let drift = self
            .reference
            .map(|reference| max_block_delta(&reference, &features.block_luma))
            .unwrap_or(0.0);

        if change >= self.options.change_threshold
            || (self.phase == Phase::Settled && drift >= self.options.change_threshold)
        {
            self.begin_or_continue_transition(features, hot);
        } else if change < self.options.stable_threshold {
            self.still_run.push(features);
            self.try_settle();
        } else {
            // Moderate motion (scrolling, animation): not still, not a new burst.
            if let Phase::Transition { .. } = self.phase {
                self.burst_frames.push(features.clone());
            }
            self.still_run.clear();
            self.still_run.push(features);
            self.still_run_emitted = self.phase == Phase::Settled;
        }
    }

    fn begin_or_continue_transition(&mut self, features: FrameFeatures, hot: usize) {
        let in_burst = matches!(self.phase, Phase::Transition { .. });
        let paused = !self.still_run.is_empty();
        // A brief state that never reached the settle window is still worth keeping:
        // it is what the screen showed right before the next change. Inside a burst it
        // must differ from the last settled state, so a momentary pause in the middle
        // of an animation does not count.
        if !self.still_run_emitted
            && let Some(best) = sharpest(&self.still_run)
        {
            let best = best.clone();
            let score = self
                .reference
                .map(|r| max_block_delta(&r, &best.block_luma))
                .unwrap_or(0.0);
            if !in_burst || self.reference.is_none() || score >= self.options.change_threshold {
                self.emit(best, FrameKind::PreTransition, score, 0);
            }
        }
        if !in_burst || paused {
            self.result.report.transitions += 1;
            self.phase = Phase::Transition {
                started_sec: features.at_sec,
            };
            self.burst_frames.clear();
            self.hot_block = hot;
        }
        self.burst_frames.push(features);
        self.still_run.clear();
        self.still_run_emitted = false;
    }

    fn try_settle(&mut self) {
        if self.still_run_emitted || self.still_run.len() < self.settle_frames {
            return;
        }
        let window = &self.still_run[..self.settle_frames];
        let Some(best) = sharpest(window).cloned() else {
            return;
        };
        let (kind, delay_ms) = match self.phase {
            Phase::Initial => (FrameKind::FirstFrame, 0),
            Phase::Transition { started_sec } => (
                FrameKind::SettledUiChange,
                ((best.at_sec - started_sec).max(0.0) * 1000.0).round() as u64,
            ),
            Phase::Settled => (FrameKind::SettledUiChange, 0),
        };
        let score = self
            .reference
            .map(|r| max_block_delta(&r, &best.block_luma))
            .unwrap_or(0.0);
        self.reference = Some(best.block_luma);
        self.emit(best, kind, score, delay_ms);
        self.still_run_emitted = true;
        self.phase = Phase::Settled;
        self.burst_frames.clear();
    }

    fn emit(&mut self, frame: FrameFeatures, kind: FrameKind, change_score: f64, delay_ms: u64) {
        let duplicate = self.recent.iter().any(|(hash, blocks)| {
            (hash ^ frame.dhash).count_ones() <= self.options.dhash_distance
                && max_block_delta(blocks, &frame.block_luma) <= self.options.block_dedup_threshold
        });
        if duplicate {
            self.result.report.deduped += 1;
            return;
        }
        self.recent.push_back((frame.dhash, frame.block_luma));
        while self.recent.len() > self.options.dedup_window.max(1) {
            self.recent.pop_front();
        }
        self.result.candidates.push(VisualCandidate {
            at_sec: frame.at_sec,
            kind,
            change_score,
            sharpness_score: frame.sharpness,
            settle_delay_ms: delay_ms,
            dhash: frame.dhash,
            block_luma: frame.block_luma.to_vec(),
            hot_block: self.hot_block,
        });
        self.result.report.candidates += 1;
    }

    /// Flush pending state at end of stream and return all candidates.
    pub fn finish(mut self) -> VisualScanResult {
        if !self.still_run_emitted {
            let (pool, kind, started) = match self.phase {
                Phase::Initial => (&self.still_run, FrameKind::FirstFrame, None),
                Phase::Transition { started_sec } => {
                    let pool = if self.still_run.is_empty() {
                        &self.burst_frames
                    } else {
                        &self.still_run
                    };
                    (pool, FrameKind::SettledUiChange, Some(started_sec))
                }
                Phase::Settled => (&self.still_run, FrameKind::SettledUiChange, None),
            };
            if let Some(best) = sharpest(pool).cloned() {
                let score = self
                    .reference
                    .map(|r| max_block_delta(&r, &best.block_luma))
                    .unwrap_or(0.0);
                let delay = started
                    .map(|s| ((best.at_sec - s).max(0.0) * 1000.0).round() as u64)
                    .unwrap_or(0);
                self.emit(best, kind, score, delay);
            }
        }
        self.result
    }
}

fn sharpest(frames: &[FrameFeatures]) -> Option<&FrameFeatures> {
    frames
        .iter()
        .max_by(|a, b| a.sharpness.total_cmp(&b.sharpness))
}

fn block_bounds(index: usize) -> (usize, usize, usize, usize) {
    let (row, col) = (index / GRID_COLS, index % GRID_COLS);
    let (bw, bh) = (SCAN_WIDTH / GRID_COLS, SCAN_HEIGHT / GRID_ROWS);
    (col * bw, row * bh, bw, bh)
}

/// Mean luma per grid block.
fn block_luma(gray: &[u8]) -> [f32; BLOCKS] {
    let mut out = [0f32; BLOCKS];
    for (index, slot) in out.iter_mut().enumerate() {
        let (x0, y0, bw, bh) = block_bounds(index);
        let mut sum = 0u64;
        for y in y0..y0 + bh {
            let row = &gray[y * SCAN_WIDTH + x0..y * SCAN_WIDTH + x0 + bw];
            sum += row.iter().map(|&p| p as u64).sum::<u64>();
        }
        *slot = sum as f32 / (bw * bh) as f32;
    }
    out
}

/// Largest per-block mean absolute pixel difference and the block where it occurred.
fn block_change(previous: &[u8], current: &[u8]) -> (f64, usize) {
    let mut best = (0.0, 0);
    for index in 0..BLOCKS {
        let (x0, y0, bw, bh) = block_bounds(index);
        let mut sum = 0u64;
        for y in y0..y0 + bh {
            let start = y * SCAN_WIDTH + x0;
            sum += previous[start..start + bw]
                .iter()
                .zip(&current[start..start + bw])
                .map(|(&a, &b)| a.abs_diff(b) as u64)
                .sum::<u64>();
        }
        let mad = sum as f64 / (bw * bh) as f64;
        if mad > best.0 {
            best = (mad, index);
        }
    }
    best
}

fn max_block_delta(a: &[f32; BLOCKS], b: &[f32; BLOCKS]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs() as f64)
        .fold(0.0, f64::max)
}

/// 64-bit difference hash on a 9x8 area-averaged thumbnail.
fn dhash64(gray: &[u8]) -> u64 {
    let (tw, th) = (9usize, 8usize);
    let mut thumb = [0f32; 72];
    for ty in 0..th {
        for tx in 0..tw {
            let (x0, x1) = (tx * SCAN_WIDTH / tw, (tx + 1) * SCAN_WIDTH / tw);
            let (y0, y1) = (ty * SCAN_HEIGHT / th, (ty + 1) * SCAN_HEIGHT / th);
            let mut sum = 0u64;
            for y in y0..y1 {
                sum += gray[y * SCAN_WIDTH + x0..y * SCAN_WIDTH + x1]
                    .iter()
                    .map(|&p| p as u64)
                    .sum::<u64>();
            }
            thumb[ty * tw + tx] = sum as f32 / ((x1 - x0) * (y1 - y0)) as f32;
        }
    }
    let mut hash = 0u64;
    for y in 0..th {
        for x in 0..8 {
            if thumb[y * tw + x] > thumb[y * tw + x + 1] {
                hash |= 1 << (y * 8 + x);
            }
        }
    }
    hash
}

/// Variance of the 4-neighbour Laplacian: a standard focus/blur measure.
fn laplacian_variance(gray: &[u8]) -> f64 {
    let (w, h) = (SCAN_WIDTH, SCAN_HEIGHT);
    let mut sum = 0f64;
    let mut sum_sq = 0f64;
    let mut n = 0f64;
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let c = gray[y * w + x] as f64;
            let lap = 4.0 * c
                - gray[(y - 1) * w + x] as f64
                - gray[(y + 1) * w + x] as f64
                - gray[y * w + x - 1] as f64
                - gray[y * w + x + 1] as f64;
            sum += lap;
            sum_sq += lap * lap;
            n += 1.0;
        }
    }
    if n == 0.0 {
        0.0
    } else {
        (sum_sq / n - (sum / n).powi(2)).max(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canvas(value: u8) -> Vec<u8> {
        vec![value; SCAN_WIDTH * SCAN_HEIGHT]
    }

    /// Screen with fine text-like texture so frames have measurable sharpness.
    fn textured() -> Vec<u8> {
        (0..SCAN_WIDTH * SCAN_HEIGHT)
            .map(|i| {
                if (i % SCAN_WIDTH / 3 + i / SCAN_WIDTH).is_multiple_of(5) {
                    40
                } else {
                    200
                }
            })
            .collect()
    }

    fn with_box(mut frame: Vec<u8>, x: usize, y: usize, w: usize, h: usize, v: u8) -> Vec<u8> {
        for row in y..y + h {
            for col in x..x + w {
                frame[row * SCAN_WIDTH + col] = v;
            }
        }
        frame
    }

    fn blur(frame: &[u8]) -> Vec<u8> {
        let mut out = frame.to_vec();
        for y in 1..SCAN_HEIGHT - 1 {
            for x in 1..SCAN_WIDTH - 1 {
                let i = y * SCAN_WIDTH + x;
                let s = frame[i] as u32 * 4
                    + frame[i - 1] as u32
                    + frame[i + 1] as u32
                    + frame[i - SCAN_WIDTH] as u32
                    + frame[i + SCAN_WIDTH] as u32;
                out[i] = (s / 8) as u8;
            }
        }
        out
    }

    fn soften(mut frame: Vec<u8>, x0: usize, y0: usize, size: usize) -> Vec<u8> {
        let blurred = blur(&frame);
        for y in y0..y0 + size {
            for x in x0..x0 + size {
                frame[y * SCAN_WIDTH + x] = blurred[y * SCAN_WIDTH + x];
            }
        }
        frame
    }

    fn run(frames: &[Vec<u8>], fps: f64) -> VisualScanResult {
        let mut scanner = VisualScanner::new(VisualScanOptions {
            scan_fps: fps,
            ..VisualScanOptions::default()
        });
        for (i, frame) in frames.iter().enumerate() {
            scanner.push_frame(i as f64 / fps, frame);
        }
        scanner.finish()
    }

    #[test]
    fn test_static_video_emits_single_first_frame() {
        let frames = vec![textured(); 20];
        let result = run(&frames, 4.0);
        assert_eq!(result.candidates.len(), 1);
        assert_eq!(result.candidates[0].kind, FrameKind::FirstFrame);
        assert_eq!(result.report.frames_scanned, 20);
    }

    #[test]
    fn test_small_popup_in_one_block_is_detected_and_settles() {
        let base = textured();
        let popup = with_box(base.clone(), 250, 2, 30, 24, 255);
        let mut frames = vec![base.clone(); 8];
        frames.extend(vec![popup; 8]);

        let result = run(&frames, 4.0);

        assert_eq!(result.candidates.len(), 2, "{:?}", result.report);
        let settled = &result.candidates[1];
        assert_eq!(settled.kind, FrameKind::SettledUiChange);
        assert!(
            settled.at_sec >= 2.0 && settled.at_sec <= 2.75,
            "{}",
            settled.at_sec
        );
        assert!(settled.change_score >= 8.0);
        assert_eq!(settled.hot_block, 6, "popup lies in row 0, column 6");
    }

    #[test]
    fn test_settle_picks_sharpest_frame_in_window() {
        let base = textured();
        let changed = with_box(base.clone(), 0, 0, 160, 90, 0);
        let soft = soften(changed.clone(), 200, 100, 6);
        let mut frames = vec![base; 6];
        frames.push(canvas(128)); // transition burst starts at 1.5 s
        frames.push(soft.clone());
        frames.push(changed); // sharpest still frame at 2.0 s
        frames.extend(vec![soft; 3]);

        let result = run(&frames, 4.0);

        let settled = result
            .candidates
            .iter()
            .find(|c| c.kind == FrameKind::SettledUiChange)
            .expect("settled candidate");
        assert!(
            (settled.at_sec - 8.0 / 4.0).abs() < 1e-9,
            "{}",
            settled.at_sec
        );
        assert_eq!(settled.settle_delay_ms, 500);
    }

    #[test]
    fn test_flicker_back_to_same_screen_is_deduplicated() {
        let base = textured();
        let mut frames = vec![base.clone(); 6];
        frames.push(canvas(0));
        frames.extend(vec![base; 6]);

        let result = run(&frames, 4.0);

        assert_eq!(result.candidates.len(), 1);
        assert_eq!(result.report.deduped, 1);
        assert_eq!(result.report.transitions, 1);
    }

    #[test]
    fn test_brief_state_before_next_transition_emits_pre_transition() {
        let a = textured();
        let b = with_box(a.clone(), 0, 0, 120, 90, 0);
        let c = with_box(a.clone(), 160, 90, 160, 90, 255);
        let mut frames = vec![a; 4];
        frames.push(b.clone()); // change to B, still for only 1 frame (< settle window)
        frames.push(b);
        frames.push(c.clone());
        frames.extend(vec![c; 4]);

        let result = run(&frames, 4.0);

        let kinds = result
            .candidates
            .iter()
            .map(|c| c.kind.clone())
            .collect::<Vec<_>>();
        assert_eq!(
            kinds,
            vec![
                FrameKind::FirstFrame,
                FrameKind::PreTransition,
                FrameKind::SettledUiChange
            ]
        );
    }

    #[test]
    fn test_dhash_and_sharpness_basics() {
        let flat = canvas(90);
        assert_eq!(laplacian_variance(&flat), 0.0);
        assert!(laplacian_variance(&textured()) > laplacian_variance(&blur(&textured())));
        assert_ne!(
            dhash64(&textured()),
            dhash64(&with_box(textured(), 0, 0, 160, 180, 0))
        );
    }

    #[tokio::test]
    async fn test_scan_missing_ffmpeg_is_tool_not_found() {
        let result = scan_visual_candidates(
            "nonexistent_ffmpeg_xyz",
            Path::new("/tmp/none.mp4"),
            &VisualScanOptions::default(),
        )
        .await;
        assert!(matches!(result, Err(VidxError::ToolNotFound(_))));
    }

    #[tokio::test]
    async fn test_scan_synthetic_video_detects_box_appearing() {
        if std::process::Command::new("ffmpeg")
            .arg("-version")
            .output()
            .is_err()
        {
            eprintln!("ffmpeg not installed; skipping");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let video = dir.path().join("synthetic.mp4");
        let status = std::process::Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i"])
            .arg("color=c=0x404040:s=640x360:r=10:d=4,drawgrid=w=40:h=40:t=2:c=white,drawbox=x=480:y=30:w=100:h=70:color=white:t=fill:enable='gte(t,2)'")
            .args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-y"])
            .arg(&video)
            .status()
            .unwrap();
        assert!(status.success());

        let result = scan_visual_candidates("ffmpeg", &video, &VisualScanOptions::default())
            .await
            .unwrap();

        assert!(result.report.frames_scanned >= 14, "{:?}", result.report);
        assert_eq!(result.candidates[0].kind, FrameKind::FirstFrame);
        let settled = result
            .candidates
            .iter()
            .find(|c| c.kind == FrameKind::SettledUiChange)
            .unwrap_or_else(|| panic!("no settled frame: {:?}", result.candidates));
        assert!(
            settled.at_sec >= 2.0 && settled.at_sec <= 3.0,
            "{}",
            settled.at_sec
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_scan_that_breaks_off_is_an_error_not_a_short_result() {
        let dir = tempfile::tempdir().unwrap();
        let frame = SCAN_WIDTH * SCAN_HEIGHT;
        for (name, body, expected) in [
            (
                "failing",
                format!("head -c {frame} /dev/zero; echo broken packet >&2; exit 1"),
                "broken packet",
            ),
            (
                "truncated",
                format!("head -c {} /dev/zero", frame + 7),
                "incomplete frame",
            ),
        ] {
            let ffmpeg = crate::testing::script(dir.path(), name, &body);

            let error =
                scan_visual_candidates(&ffmpeg, Path::new("a.mp4"), &VisualScanOptions::default())
                    .await
                    .unwrap_err();

            assert!(matches!(error, VidxError::Media(_)), "{error}");
            assert!(error.to_string().contains(expected), "{error}");
        }
    }
}
