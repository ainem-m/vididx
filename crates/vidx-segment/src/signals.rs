use vidx_core::{SceneChange, SilenceInterval, SpeakerTurn};

/// Auxiliary evidence for where a topic or activity changes.
#[derive(Debug, Clone, Copy, Default)]
pub struct BoundarySignals<'a> {
    pub silences: &'a [SilenceInterval],
    pub scene_changes: &'a [SceneChange],
    pub speaker_turns: &'a [SpeakerTurn],
    /// Times at which the screen started changing into a new settled state.
    pub visual_transitions: &'a [f64],
}
