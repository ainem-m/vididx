use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

use crate::stage::StageError;

/// Status of a pipeline stage execution.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum StageStatus {
    Pending,
    Running,
    Done,
    Failed,
}

/// Record of a single stage's execution state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageRecord {
    pub status: StageStatus,
    pub input_hash: String,
    /// Artifact file, relative to the output directory so that it can be moved as a whole.
    pub output_path: String,
    pub completed_at: Option<DateTime<Utc>>,
    /// Hash of what every artifact of a run has in common (source file, processed range).
    /// `--from` reuses earlier artifacts by this hash even if their settings changed.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub scope_hash: String,
    /// Hash of the artifacts of earlier stages this one was made from.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub upstream_hash: String,
    /// Hash of this stage's own artifact file; empty until the stage is done.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub output_hash: String,
    /// The stage finished on a fallback (missing model, unreachable server). Its output is
    /// usable, but it is attempted again on the next run.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub degraded: bool,
    /// The degraded result is complete enough to keep: it stays cached, and only the part that
    /// failed (OCR, speaker labels) is attempted again, if that is worthwhile at all.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub kept: bool,
}

/// What a finished stage's artifact was made from and what it contains.
#[derive(Debug, Clone, Copy, Default)]
pub struct StageProvenance<'a> {
    pub scope_hash: &'a str,
    pub upstream_hash: &'a str,
    pub output_hash: &'a str,
    pub degraded: bool,
}

/// Manifest tracking the state of all stages for a single video.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub manifest_version: String,
    pub video_id: String,
    pub source_path: String,
    pub source_hash: String,
    pub config_hash: String,
    pub stages: BTreeMap<String, StageRecord>,
}

impl Manifest {
    /// Create a new manifest for a video processing job.
    pub fn new(video_id: &str, source_path: &str, source_hash: &str, config_hash: &str) -> Self {
        Self {
            manifest_version: "1.0".to_string(),
            video_id: video_id.to_string(),
            source_path: source_path.to_string(),
            source_hash: source_hash.to_string(),
            config_hash: config_hash.to_string(),
            stages: BTreeMap::new(),
        }
    }

    /// Load manifest from file.
    pub fn load(path: &Path) -> Result<Self, StageError> {
        let contents = std::fs::read_to_string(path)?;
        let manifest = serde_json::from_str(&contents)?;
        Ok(manifest)
    }

    /// Save manifest to file.
    pub fn save(&self, path: &Path) -> Result<(), StageError> {
        let contents = serde_json::to_string_pretty(self)?;
        std::fs::write(path, contents)?;
        Ok(())
    }

    /// Check if a stage has completed and its cache is valid.
    /// Returns true if: status == Done AND input_hash matches AND the result is either not
    /// degraded or kept nevertheless.
    pub fn is_cached(&self, stage_name: &str, input_hash: &str) -> bool {
        self.stages.get(stage_name).is_some_and(|record| {
            record.status == StageStatus::Done
                && record.input_hash == input_hash
                && (!record.degraded || record.kept)
        })
    }

    /// Check if a stage completed for the same source and range and from the artifacts that
    /// earlier stages have now, whatever its settings were.
    pub fn is_reusable(&self, stage_name: &str, scope_hash: &str, upstream_hash: &str) -> bool {
        self.stages.get(stage_name).is_some_and(|record| {
            record.status == StageStatus::Done
                && record.scope_hash == scope_hash
                && record.upstream_hash == upstream_hash
        })
    }

    /// Hash of a stage's current artifact; empty if the stage is not done.
    pub fn output_hash(&self, stage_name: &str) -> &str {
        self.stages
            .get(stage_name)
            .map_or("", |record| record.output_hash.as_str())
    }

    /// Record that the artifact of a finished stage has new contents.
    pub fn set_output_hash(&mut self, stage_name: &str, output_hash: &str) {
        if let Some(record) = self.stages.get_mut(stage_name) {
            record.output_hash = output_hash.to_string();
        }
    }

    /// Require a finished stage to run again, because what it was made from is gone.
    pub fn mark_stale(&mut self, stage_name: &str) {
        if let Some(record) = self.stages.get_mut(stage_name)
            && record.status == StageStatus::Done
        {
            record.status = StageStatus::Pending;
        }
    }

    /// Record whether part of a finished stage is degraded, without making the whole stage run
    /// again. Returns whether that changed anything.
    pub fn mark_degraded(&mut self, stage_name: &str, degraded: bool) -> bool {
        match self.stages.get_mut(stage_name) {
            // A stage that is degraded as a whole stays so until it runs again.
            Some(record) if record.degraded == record.kept && record.kept != degraded => {
                record.degraded = degraded;
                record.kept = degraded;
                true
            }
            _ => false,
        }
    }

    /// Names of the stages that finished on a fallback.
    pub fn degraded_stages(&self) -> impl Iterator<Item = &str> {
        self.stages
            .iter()
            .filter(|(_, record)| record.degraded)
            .map(|(name, _)| name.as_str())
    }

    /// Mark a stage as running.
    pub fn mark_running(&mut self, stage_name: &str, input_hash: &str) {
        self.stages.insert(
            stage_name.to_string(),
            StageRecord {
                status: StageStatus::Running,
                input_hash: input_hash.to_string(),
                output_path: String::new(),
                completed_at: None,
                scope_hash: String::new(),
                upstream_hash: String::new(),
                output_hash: String::new(),
                degraded: false,
                kept: false,
            },
        );
    }

    /// Record what a stage's artifact belongs to and whether it came from a fallback.
    pub fn annotate(&mut self, stage_name: &str, provenance: StageProvenance<'_>) {
        if let Some(record) = self.stages.get_mut(stage_name) {
            record.scope_hash = provenance.scope_hash.to_string();
            record.upstream_hash = provenance.upstream_hash.to_string();
            record.output_hash = provenance.output_hash.to_string();
            record.degraded = provenance.degraded;
            record.kept = false;
        }
    }

    /// Mark a stage as done. `output_path` is relative to the output directory.
    pub fn mark_done(&mut self, stage_name: &str, output_path: &str) {
        if let Some(record) = self.stages.get_mut(stage_name) {
            record.status = StageStatus::Done;
            record.output_path = output_path.to_string();
            record.completed_at = Some(Utc::now());
        }
    }

    /// Mark a stage as failed.
    pub fn mark_failed(&mut self, stage_name: &str) {
        if let Some(record) = self.stages.get_mut(stage_name) {
            record.status = StageStatus::Failed;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_manifest_new() {
        let m = Manifest::new("vid_001", "/path/video.mp4", "sha256:vid", "sha256:cfg");
        assert_eq!(m.video_id, "vid_001");
        assert_eq!(m.manifest_version, "1.0");
        assert!(m.stages.is_empty());
    }

    #[test]
    fn test_manifest_save_and_load() {
        let temp_dir = tempfile::tempdir().unwrap();
        let manifest_path = temp_dir.path().join("manifest.json");

        let mut manifest = Manifest::new("vid_001", "/path/video.mp4", "sha256:vid", "sha256:cfg");
        manifest.mark_running("stage0", "hash123");
        manifest.mark_done("stage0", "output/stage0.json");

        manifest.save(&manifest_path).unwrap();

        let loaded = Manifest::load(&manifest_path).unwrap();
        assert_eq!(loaded.video_id, manifest.video_id);
        assert_eq!(loaded.stages.len(), 1);
        assert_eq!(loaded.stages["stage0"].status, StageStatus::Done);
    }

    #[test]
    fn test_is_cached_hit() {
        let mut manifest = Manifest::new("vid_001", "/path/video.mp4", "sha256:vid", "sha256:cfg");
        manifest.mark_running("stage0", "hash123");
        manifest.mark_done("stage0", "output/stage0.json");

        assert!(manifest.is_cached("stage0", "hash123"));
    }

    #[test]
    fn test_is_cached_miss_different_hash() {
        let mut manifest = Manifest::new("vid_001", "/path/video.mp4", "sha256:vid", "sha256:cfg");
        manifest.mark_running("stage0", "hash123");
        manifest.mark_done("stage0", "output/stage0.json");

        assert!(!manifest.is_cached("stage0", "hash456"));
    }

    #[test]
    fn test_is_cached_miss_not_done() {
        let mut manifest = Manifest::new("vid_001", "/path/video.mp4", "sha256:vid", "sha256:cfg");
        manifest.mark_running("stage0", "hash123");

        assert!(!manifest.is_cached("stage0", "hash123"));
    }

    #[test]
    fn test_is_cached_miss_not_exists() {
        let manifest = Manifest::new("vid_001", "/path/video.mp4", "sha256:vid", "sha256:cfg");

        assert!(!manifest.is_cached("stage0", "hash123"));
    }

    #[test]
    fn test_mark_done_updates_status_and_timestamp() {
        let mut manifest = Manifest::new("vid_001", "/path/video.mp4", "sha256:vid", "sha256:cfg");
        manifest.mark_running("stage0", "hash123");
        manifest.mark_done("stage0", "output/stage0.json");

        let record = &manifest.stages["stage0"];
        assert_eq!(record.status, StageStatus::Done);
        assert_eq!(record.output_path, "output/stage0.json");
        assert!(record.completed_at.is_some());
    }

    #[test]
    fn test_mark_failed() {
        let mut manifest = Manifest::new("vid_001", "/path/video.mp4", "sha256:vid", "sha256:cfg");
        manifest.mark_running("stage0", "hash123");
        manifest.mark_failed("stage0");

        let record = &manifest.stages["stage0"];
        assert_eq!(record.status, StageStatus::Failed);
    }

    #[test]
    fn test_degraded_stage_is_reusable_but_not_cached() {
        let mut manifest = Manifest::new("vid_001", "/path/video.mp4", "sha256:vid", "sha256:cfg");
        manifest.mark_running("stage0", "hash123");
        manifest.annotate(
            "stage0",
            StageProvenance {
                scope_hash: "scope1",
                upstream_hash: "up1",
                output_hash: "out1",
                degraded: true,
            },
        );
        manifest.mark_done("stage0", "output/stage0.json");

        assert!(!manifest.is_cached("stage0", "hash123"));
        assert!(manifest.is_reusable("stage0", "scope1", "up1"));
        assert!(!manifest.is_reusable("stage0", "scope2", "up1"));
        assert!(!manifest.is_reusable("stage0", "scope1", "up2"));
        assert_eq!(manifest.degraded_stages().collect::<Vec<_>>(), ["stage0"]);

        assert!(!manifest.mark_degraded("stage0", false));
        assert!(manifest.stages["stage0"].degraded);

        manifest.mark_stale("stage0");
        assert!(!manifest.is_reusable("stage0", "scope1", "up1"));
    }

    #[test]
    fn test_mark_degraded_reports_the_stage_but_keeps_it_cached() {
        let mut manifest = Manifest::new("vid_001", "/path/video.mp4", "sha256:vid", "sha256:cfg");
        manifest.mark_running("stage0", "hash123");
        manifest.mark_done("stage0", "stage0.json");

        assert!(manifest.mark_degraded("stage0", true));
        assert!(!manifest.mark_degraded("stage0", true));
        assert!(manifest.is_cached("stage0", "hash123"));
        assert_eq!(manifest.degraded_stages().collect::<Vec<_>>(), ["stage0"]);

        assert!(manifest.mark_degraded("stage0", false));
        assert_eq!(manifest.degraded_stages().count(), 0);
        assert!(!manifest.mark_degraded("unknown", true));
    }
}
