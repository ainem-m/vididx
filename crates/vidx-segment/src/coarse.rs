use vidx_core::{CoarseSegment, SilenceInterval, TranscriptTimeline, VidxError};

use crate::signals::BoundarySignals;

/// Coarse segmentation: divide video into ~300s segments, snapping to auxiliary signals.
pub fn coarse_segment(
    duration_sec: f64,
    transcript: &TranscriptTimeline,
    signals: &BoundarySignals<'_>,
    max_duration: f64,
    snap_window: f64,
) -> Result<Vec<CoarseSegment>, VidxError> {
    if duration_sec <= 0.0 {
        return Err(VidxError::Segment("Duration must be positive".to_string()));
    }

    let mut segments = Vec::new();
    let mut current_start = 0.0;
    let mut segment_index = 0;

    while current_start < duration_sec {
        let mut segment_end = (current_start + max_duration).min(duration_sec);

        // The video's own end needs no snapping; moving it would only add a stray segment.
        if segment_end < duration_sec {
            let snap_start = (segment_end - snap_window).max(current_start);
            let snap_end = (segment_end + snap_window).min(duration_sec);
            if let Some(new_end) = find_snap_point(segment_end, snap_start, snap_end, signals) {
                segment_end = new_end;
            }
        }

        // Ensure segment_end is at least slightly past segment_start
        if segment_end <= current_start {
            segment_end = (current_start + 1.0).min(duration_sec);
        }

        // Collect transcript text for this segment
        let transcript_text = transcript.text_in_range(current_start, segment_end);

        segments.push(CoarseSegment {
            index: segment_index,
            start_sec: current_start,
            end_sec: segment_end,
            transcript_text,
        });

        current_start = segment_end;
        segment_index += 1;
    }

    // Verify invariants
    if !segments.is_empty() {
        if (segments[0].start_sec - 0.0).abs() > 0.01 {
            return Err(VidxError::Segment(
                "First segment must start at 0".to_string(),
            ));
        }

        if (segments.last().unwrap().end_sec - duration_sec).abs() > 0.01 {
            return Err(VidxError::Segment(
                "Last segment must end at duration".to_string(),
            ));
        }

        for i in 0..segments.len() - 1 {
            if (segments[i].end_sec - segments[i + 1].start_sec).abs() > 0.01 {
                return Err(VidxError::Segment(
                    "Segments must be continuous".to_string(),
                ));
            }
        }

        for seg in &segments {
            if seg.end_sec <= seg.start_sec {
                return Err(VidxError::Segment(
                    "Segment end must be > start".to_string(),
                ));
            }
        }
    }

    Ok(segments)
}

/// Signal closest to `target` within the window, preferring later in case of tie.
fn find_snap_point(
    target: f64,
    window_start: f64,
    window_end: f64,
    signals: &BoundarySignals<'_>,
) -> Option<f64> {
    signals
        .silences
        .iter()
        .flat_map(|SilenceInterval { start_sec, end_sec }| [*start_sec, *end_sec])
        .chain(signals.scene_changes.iter().map(|change| change.at_sec))
        .chain(signals.speaker_turns.iter().map(|turn| turn.at_sec))
        .chain(signals.visual_transitions.iter().copied())
        .filter(|at_sec| (window_start..=window_end).contains(at_sec))
        .min_by(|a, b| {
            (a - target)
                .abs()
                .total_cmp(&(b - target).abs())
                .then(b.total_cmp(a))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vidx_core::SpeakerTurn;

    #[test]
    fn test_coarse_segment_basic() {
        let transcript = TranscriptTimeline { segments: vec![] };

        let result = coarse_segment(
            100.0,
            &transcript,
            &BoundarySignals::default(),
            50.0, // max_duration
            10.0,
        );

        assert!(result.is_ok());
        let segs = result.unwrap();
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].start_sec, 0.0);
        assert_eq!(segs[0].end_sec, 50.0);
        assert_eq!(segs[1].start_sec, 50.0);
        assert_eq!(segs[1].end_sec, 100.0);
    }

    #[test]
    fn test_coarse_segment_with_snap() {
        let transcript = TranscriptTimeline { segments: vec![] };
        let silence = vec![SilenceInterval {
            start_sec: 45.0,
            end_sec: 55.0,
        }];

        let result = coarse_segment(
            100.0,
            &transcript,
            &BoundarySignals {
                silences: &silence,
                ..BoundarySignals::default()
            },
            50.0,
            10.0, // snap_window: 40-60 window around 50
        );

        assert!(result.is_ok());
        let segs = result.unwrap();
        // Should snap to 45 or 55
        assert!(segs[0].end_sec > 45.0 && segs[0].end_sec < 60.0);
    }

    #[test]
    fn test_coarse_segment_continuity() {
        let transcript = TranscriptTimeline { segments: vec![] };

        let result = coarse_segment(300.0, &transcript, &BoundarySignals::default(), 100.0, 10.0);

        assert!(result.is_ok());
        let segs = result.unwrap();
        for i in 0..segs.len() - 1 {
            assert!((segs[i].end_sec - segs[i + 1].start_sec).abs() < 0.01);
        }
    }

    #[test]
    fn test_coarse_segment_zero_duration() {
        let transcript = TranscriptTimeline { segments: vec![] };

        let result = coarse_segment(0.0, &transcript, &BoundarySignals::default(), 100.0, 10.0);
        assert!(result.is_err());
    }

    #[test]
    fn test_coarse_segment_short_video_is_not_split_by_far_signals() {
        let transcript = TranscriptTimeline { segments: vec![] };
        let signals = BoundarySignals {
            visual_transitions: &[10.0, 40.0, 55.0],
            ..BoundarySignals::default()
        };
        let segments = coarse_segment(60.0, &transcript, &signals, 300.0, 30.0).unwrap();
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].end_sec, 60.0);
    }

    #[test]
    fn test_coarse_segment_snaps_to_speaker_turn_and_visual_transition() {
        let transcript = TranscriptTimeline { segments: vec![] };
        let turns = [SpeakerTurn {
            at_sec: 96.0,
            from_speaker: "speaker_0".to_string(),
            to_speaker: "speaker_1".to_string(),
        }];
        let signals = BoundarySignals {
            speaker_turns: &turns,
            visual_transitions: &[50.0, 203.0],
            ..BoundarySignals::default()
        };
        let segments = coarse_segment(290.0, &transcript, &signals, 100.0, 10.0).unwrap();
        let ends = segments.iter().map(|s| s.end_sec).collect::<Vec<_>>();
        assert_eq!(ends[..2], [96.0, 203.0]);
        assert_eq!(ends.last(), Some(&290.0));
    }
}
