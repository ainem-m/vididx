//! Stage bookkeeping: names, cache keys, artifact reload, and `--from` / `--to`.

use serde::Serialize;
use serde::de::DeserializeOwned;
use std::path::Path;
use vidx_core::{VidxError, hash};

use crate::artifacts::stored_path;
use crate::manifest::{Manifest, StageProvenance, StageStatus};
use crate::stage::{JobContext, StageError};

/// Pipeline stages in execution order; the index is what `--from` / `--to` refer to.
pub const STAGES: &[&str] = &[
    "stage0_probe",
    "stage1_audio",
    "stage2_asr",
    "stage3_silence",
    "stage4_scene",
    "stage5_frames",
    "stage6_coarse",
    "stage7_semantic",
    "stage8_normalize",
    "stage9_annotate",
    "stage10_caption",
    "stage11_ground",
];

pub(crate) const PROBE: usize = 0;
pub(crate) const AUDIO: usize = 1;
pub(crate) const ASR: usize = 2;
pub(crate) const SILENCE: usize = 3;
pub(crate) const SCENE: usize = 4;
pub(crate) const FRAMES: usize = 5;
pub(crate) const COARSE: usize = 6;
pub(crate) const SEMANTIC: usize = 7;
pub(crate) const NORMALIZE: usize = 8;
pub(crate) const ANNOTATE: usize = 9;
pub(crate) const CAPTION: usize = 10;
pub(crate) const GROUND: usize = 11;

/// Bump when a stage's artifact format or algorithm changes, so old artifacts are redone.
const CACHE_REVISION: u32 = 3;

/// Earlier stages whose artifacts each stage is made from.
const UPSTREAM: [&[usize]; STAGES.len()] = [
    &[],
    &[PROBE],
    &[PROBE, AUDIO],
    &[PROBE],
    &[PROBE],
    &[PROBE, SCENE],
    &[PROBE, ASR, SILENCE, SCENE, FRAMES],
    &[ASR, SILENCE, SCENE, FRAMES, COARSE],
    &[ASR, COARSE, SEMANTIC],
    &[FRAMES, NORMALIZE],
    &[FRAMES, NORMALIZE],
    &[ASR, FRAMES, NORMALIZE, CAPTION],
];

/// Resolve a stage given as index (`7`), full name (`stage7_semantic`) or short name
/// (`semantic`).
pub fn parse_stage(value: &str) -> Result<usize, VidxError> {
    let value = value.trim();
    value
        .parse::<usize>()
        .ok()
        .filter(|index| *index < STAGES.len())
        .or_else(|| {
            STAGES.iter().position(|name| {
                *name == value
                    || name
                        .split_once('_')
                        .is_some_and(|(_, short)| short == value)
            })
        })
        .ok_or_else(|| {
            VidxError::Config(format!(
                "unknown stage '{value}' (use 0-{} or one of: {})",
                STAGES.len() - 1,
                STAGES.join(", ")
            ))
        })
}

/// Result of a stage body.
pub(crate) struct StageOutput<T> {
    pub value: T,
    /// The value came from a fallback whose cause may be gone on the next run.
    pub degraded: bool,
}

impl<T> StageOutput<T> {
    pub fn done(value: T) -> Self {
        Self {
            value,
            degraded: false,
        }
    }
}

/// A stage value and where it came from.
pub(crate) struct StageRun<T> {
    pub value: T,
    pub cached: bool,
}

/// Reject stage ranges that cannot run.
pub(crate) fn check_stage_range(ctx: &JobContext) -> Result<(), VidxError> {
    for index in [ctx.from_stage, ctx.to_stage].into_iter().flatten() {
        if index >= STAGES.len() {
            return Err(VidxError::Config(format!(
                "stage {index} does not exist (0-{})",
                STAGES.len() - 1
            )));
        }
    }
    if let (Some(from), Some(to)) = (ctx.from_stage, ctx.to_stage)
        && from > to
    {
        return Err(VidxError::Config(format!(
            "--from {} comes after --to {}",
            STAGES[from], STAGES[to]
        )));
    }
    Ok(())
}

/// Whether `--to` ends the run after stage `index`.
pub(crate) async fn stops_after(ctx: &JobContext, index: usize) -> bool {
    let stops = ctx.to_stage == Some(index) && index + 1 < STAGES.len();
    if stops {
        eprintln!("stopped after {} (--to)", STAGES[index]);
        let index_file = ctx.out_dir.join(format!("{}.index.json", ctx.video_id));
        if index_file.exists() && has_unfinished_stage(&*ctx.manifest.lock().await, index + 1) {
            eprintln!(
                "warning: report, viewer and chunks in {} still describe the previous results; \
                 run without --to to update them",
                ctx.out_dir.display()
            );
        }
    }
    stops
}

fn has_unfinished_stage(manifest: &Manifest, first: usize) -> bool {
    STAGES[first..].iter().any(|name| {
        manifest
            .stages
            .get(*name)
            .is_none_or(|record| record.status != StageStatus::Done)
    })
}

/// Run stage `index`, or reload its JSON artifact.
///
/// `inputs` must cover everything the result depends on besides the source file and the
/// artifacts of the stages in [`UPSTREAM`], which are part of the key by their hash.
/// Reloaded artifacts must stem from the upstream artifacts that are there now, so results
/// of partial runs are never combined with leftovers of earlier ones. `is_intact` checks side files of a reloaded artifact
/// (images, audio). Stages before `--from` are always reloaded; stages from there on are
/// always recomputed.
pub(crate) async fn run_stage<I, T, F>(
    ctx: &JobContext,
    index: usize,
    inputs: I,
    is_intact: impl Fn(&T) -> bool,
    body: F,
) -> Result<StageRun<T>, VidxError>
where
    I: Serialize,
    T: Serialize + DeserializeOwned,
    F: Future<Output = Result<StageOutput<T>, VidxError>>,
{
    let name = STAGES[index];
    let path = ctx.out_dir.join(format!("{name}.json"));
    let scope = scope_hash(ctx, index).await?;
    let upstream = upstream_hash(&*ctx.manifest.lock().await, index)?;
    let input_hash = hash::sha256_str(&serde_json::to_string(&(name, &scope, &upstream, inputs))?);
    let before_from = ctx.from_stage.is_some_and(|from| index < from);

    let reusable = {
        let manifest = ctx.manifest.lock().await;
        let reuse = if before_from {
            manifest.is_reusable(name, &scope, &upstream)
        } else {
            !ctx.force && ctx.from_stage.is_none() && manifest.is_cached(name, &input_hash)
        };
        manifest
            .stages
            .get(name)
            .filter(|_| reuse)
            .map(|record| ctx.out_dir.join(&record.output_path))
    };
    if let Some((value, output_hash)) = reusable
        .and_then(|path| load_artifact::<T>(&path))
        .filter(|(value, _)| is_intact(value))
    {
        // Artifacts may be corrected by hand; what was made from the old one is then stale.
        if ctx.manifest.lock().await.output_hash(name) != output_hash {
            update_output_hash(ctx, index, &output_hash).await?;
        }
        eprintln!("✓ {name} (cached)");
        return Ok(StageRun {
            value,
            cached: true,
        });
    }
    if before_from {
        return Err(VidxError::Config(format!(
            "--from needs a finished {name} for this video and range, but the one in {} is \
             missing or was made from older results of an earlier stage; start at {name} or \
             earlier",
            ctx.out_dir.display()
        )));
    }

    with_manifest(ctx, |manifest| {
        manifest.mark_running(name, &input_hash);
        Ok(())
    })
    .await?;
    match body.await {
        Ok(output) => {
            let output_hash = write_json_pretty(&path, &output.value)?;
            with_manifest(ctx, |manifest| {
                manifest.annotate(
                    name,
                    StageProvenance {
                        scope_hash: &scope,
                        upstream_hash: &upstream,
                        output_hash: &output_hash,
                        degraded: output.degraded,
                    },
                );
                manifest.mark_done(name, &stored_path(&ctx.out_dir, &path));
                mark_stale_dependents(manifest, index)
            })
            .await?;
            eprintln!("✓ {name}");
            Ok(StageRun {
                value: output.value,
                cached: false,
            })
        }
        Err(err) => {
            with_manifest(ctx, |manifest| {
                manifest.mark_failed(name);
                Ok(())
            })
            .await?;
            eprintln!("✗ {name} - {err}");
            Err(err)
        }
    }
}

/// Replace the artifact of a finished stage after part of it was redone.
pub(crate) async fn rewrite_artifact<T: Serialize>(
    ctx: &JobContext,
    index: usize,
    value: &T,
) -> Result<(), VidxError> {
    let path = ctx.out_dir.join(format!("{}.json", STAGES[index]));
    let output_hash = write_json_pretty(&path, value)?;
    update_output_hash(ctx, index, &output_hash).await
}

/// Record in the manifest whether part of a finished stage came from a fallback.
pub(crate) async fn mark_degraded(
    ctx: &JobContext,
    index: usize,
    degraded: bool,
) -> Result<(), VidxError> {
    let mut manifest = ctx.manifest.lock().await;
    if manifest.mark_degraded(STAGES[index], degraded) {
        manifest
            .save(&ctx.out_dir.join("manifest.json"))
            .map_err(stage_error_to_vidx)?;
    }
    Ok(())
}

async fn update_output_hash(
    ctx: &JobContext,
    index: usize,
    output_hash: &str,
) -> Result<(), VidxError> {
    with_manifest(ctx, |manifest| {
        manifest.set_output_hash(STAGES[index], output_hash);
        mark_stale_dependents(manifest, index)
    })
    .await
}

/// Combined hash of the artifacts that stage `index` is made from, as they are now.
fn upstream_hash(manifest: &Manifest, index: usize) -> Result<String, VidxError> {
    let outputs = UPSTREAM[index]
        .iter()
        .map(|&upstream| (STAGES[upstream], manifest.output_hash(STAGES[upstream])))
        .collect::<Vec<_>>();
    Ok(hash::sha256_str(&serde_json::to_string(&outputs)?))
}

/// Invalidate the stages that were made from an earlier artifact of stage `index`.
fn mark_stale_dependents(manifest: &mut Manifest, index: usize) -> Result<(), VidxError> {
    for dependent in (index + 1..STAGES.len()).filter(|&stage| UPSTREAM[stage].contains(&index)) {
        let current = upstream_hash(manifest, dependent)?;
        let name = STAGES[dependent];
        if manifest
            .stages
            .get(name)
            .is_some_and(|record| record.upstream_hash != current)
        {
            manifest.mark_stale(name);
        }
    }
    Ok(())
}

/// Stages up to scene detection always cover the whole source, so they survive a change of
/// `--start` / `--end` / `--timestamps`. Include the revision here so even `--from`, which
/// ignores changes to settings, cannot reload results from an incompatible algorithm.
async fn scope_hash(ctx: &JobContext, index: usize) -> Result<String, VidxError> {
    let source_hash = ctx.manifest.lock().await.source_hash.clone();
    let focus = (index >= FRAMES).then_some((&ctx.time_range, &ctx.cue_timestamps));
    Ok(hash::sha256_str(&serde_json::to_string(&(
        CACHE_REVISION,
        source_hash,
        &ctx.video_id,
        focus,
    ))?))
}

async fn with_manifest(
    ctx: &JobContext,
    change: impl FnOnce(&mut Manifest) -> Result<(), VidxError>,
) -> Result<(), VidxError> {
    let mut manifest = ctx.manifest.lock().await;
    change(&mut manifest)?;
    manifest
        .save(&ctx.out_dir.join("manifest.json"))
        .map_err(stage_error_to_vidx)
}

/// Value and content hash of an artifact. An unreadable or outdated one is a cache miss, not
/// an error.
fn load_artifact<T: DeserializeOwned>(path: &Path) -> Option<(T, String)> {
    let text = std::fs::read_to_string(path).ok()?;
    Some((serde_json::from_str(&text).ok()?, hash::sha256_str(&text)))
}

/// Write an artifact and return its content hash.
fn write_json_pretty<T: Serialize>(path: &Path, value: &T) -> Result<String, VidxError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let text = serde_json::to_string_pretty(value)?;
    std::fs::write(path, &text)?;
    Ok(hash::sha256_str(&text))
}

fn stage_error_to_vidx(err: StageError) -> VidxError {
    VidxError::Config(err.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::job_context;
    use std::cell::Cell;
    use std::path::PathBuf;
    use vidx_core::{Config, TimeRange};

    async fn run(ctx: &JobContext, index: usize, input: &str, runs: &Cell<u32>) -> StageRun<u32> {
        run_stage(ctx, index, input, |_| true, async {
            runs.set(runs.get() + 1);
            Ok(StageOutput::done(runs.get()))
        })
        .await
        .unwrap()
    }

    fn context(dir: &tempfile::TempDir) -> JobContext {
        job_context(
            PathBuf::from("/v/a.mp4"),
            dir.path().to_path_buf(),
            Config::default(),
        )
    }

    #[test]
    fn test_parse_stage_accepts_index_and_names() {
        assert_eq!(parse_stage("7").unwrap(), SEMANTIC);
        assert_eq!(parse_stage("stage11_ground").unwrap(), GROUND);
        assert_eq!(parse_stage("asr").unwrap(), ASR);
        assert!(parse_stage("12").is_err());
        assert!(parse_stage("nope").is_err());
    }

    #[tokio::test]
    async fn test_run_stage_hits_cache_until_inputs_change_or_force() {
        let dir = tempfile::tempdir().unwrap();
        let mut ctx = context(&dir);
        let runs = Cell::new(0);

        assert!(!run(&ctx, COARSE, "a", &runs).await.cached);
        let hit = run(&ctx, COARSE, "a", &runs).await;
        assert!(hit.cached);
        assert_eq!((hit.value, runs.get()), (1, 1));

        assert!(!run(&ctx, COARSE, "b", &runs).await.cached);
        ctx.force = true;
        assert!(!run(&ctx, COARSE, "b", &runs).await.cached);
        assert_eq!(runs.get(), 3);
    }

    #[tokio::test]
    async fn test_run_stage_recomputes_missing_corrupt_or_incomplete_artifacts() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = context(&dir);
        let runs = Cell::new(0);
        let artifact = dir.path().join("stage6_coarse.json");

        run(&ctx, COARSE, "a", &runs).await;
        std::fs::write(&artifact, "{broken").unwrap();
        assert!(!run(&ctx, COARSE, "a", &runs).await.cached);
        std::fs::remove_file(&artifact).unwrap();
        assert!(!run(&ctx, COARSE, "a", &runs).await.cached);

        let incomplete = run_stage(&ctx, COARSE, "a", |_: &u32| false, async {
            Ok(StageOutput::done(9))
        })
        .await
        .unwrap();
        assert!(!incomplete.cached);
    }

    #[tokio::test]
    async fn test_run_stage_retries_degraded_results() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = context(&dir);
        for _ in 0..2 {
            let result = run_stage(&ctx, ASR, "a", |_: &u32| true, async {
                Ok(StageOutput {
                    value: 1,
                    degraded: true,
                })
            })
            .await
            .unwrap();
            assert!(!result.cached);
        }
    }

    #[tokio::test]
    async fn test_from_stage_reuses_earlier_artifacts_and_recomputes_the_rest() {
        let dir = tempfile::tempdir().unwrap();
        let mut ctx = context(&dir);
        let runs = Cell::new(0);
        run(&ctx, COARSE, "a", &runs).await;
        run(&ctx, SEMANTIC, "a", &runs).await;

        ctx.from_stage = Some(SEMANTIC);
        ctx.force = true;
        assert!(
            run(&ctx, COARSE, "changed settings", &runs).await.cached,
            "stages before --from are never recomputed"
        );
        assert!(!run(&ctx, SEMANTIC, "a", &runs).await.cached);

        // Artifacts of another focus range describe different content.
        ctx.time_range = Some(TimeRange {
            start_sec: 5.0,
            end_sec: None,
        });
        let error = run_stage(&ctx, COARSE, "a", |_: &u32| true, async {
            Ok(StageOutput::done(1))
        })
        .await
        .err()
        .expect("no artifact for this range");
        assert!(error.to_string().contains("--from needs a finished"));
    }

    #[tokio::test]
    async fn test_from_rejects_results_made_before_timeline_correction() {
        let dir = tempfile::tempdir().unwrap();
        let mut ctx = context(&dir);
        produce(&ctx, AUDIO, 1).await.unwrap();
        // Version 2 scoped audio by source, video id, and a null focus.
        let mut manifest = ctx.manifest.lock().await;
        let old_scope = serde_json::to_string(&(&manifest.source_hash, &ctx.video_id, ())).unwrap();
        manifest.stages.get_mut(STAGES[AUDIO]).unwrap().scope_hash = hash::sha256_str(&old_scope);
        drop(manifest);

        ctx.from_stage = Some(ASR);
        let error = produce(&ctx, AUDIO, 1).await.unwrap_err();
        assert!(error.to_string().contains("stage1_audio"), "{error}");
    }

    #[tokio::test]
    async fn test_source_wide_stages_survive_a_range_change() {
        let dir = tempfile::tempdir().unwrap();
        let mut ctx = context(&dir);
        let runs = Cell::new(0);
        run(&ctx, ASR, "a", &runs).await;
        run(&ctx, FRAMES, "a", &runs).await;

        ctx.time_range = Some(TimeRange {
            start_sec: 1.0,
            end_sec: Some(2.0),
        });
        assert!(run(&ctx, ASR, "a", &runs).await.cached);
        assert!(!run(&ctx, FRAMES, "a", &runs).await.cached);
    }

    #[test]
    fn test_check_stage_range_rejects_impossible_ranges() {
        let dir = tempfile::tempdir().unwrap();
        let mut ctx = context(&dir);
        ctx.from_stage = Some(7);
        ctx.to_stage = Some(3);
        assert!(check_stage_range(&ctx).is_err());
        ctx.to_stage = Some(7);
        assert!(check_stage_range(&ctx).is_ok());
        ctx.to_stage = Some(99);
        assert!(check_stage_range(&ctx).is_err());
    }

    /// A stage that returns `value`.
    async fn produce(ctx: &JobContext, index: usize, value: u32) -> Result<bool, VidxError> {
        run_stage(ctx, index, "same settings", |_: &u32| true, async {
            Ok(StageOutput::done(value))
        })
        .await
        .map(|run| run.cached)
    }

    async fn status(ctx: &JobContext, index: usize) -> StageStatus {
        ctx.manifest.lock().await.stages[STAGES[index]].status
    }

    #[test]
    fn test_upstream_stages_precede_their_dependents() {
        for (index, upstream) in UPSTREAM.iter().enumerate() {
            assert!(upstream.iter().all(|stage| *stage < index), "{index}");
        }
    }

    #[tokio::test]
    async fn test_partial_rerun_with_changed_output_invalidates_dependents() {
        let dir = tempfile::tempdir().unwrap();
        let mut ctx = context(&dir);
        for index in [FRAMES, NORMALIZE, CAPTION] {
            assert!(!produce(&ctx, index, 1).await.unwrap());
        }

        // Same output again: everything stays valid.
        ctx.from_stage = Some(FRAMES);
        produce(&ctx, FRAMES, 1).await.unwrap();
        assert_eq!(status(&ctx, CAPTION).await, StageStatus::Done);

        produce(&ctx, FRAMES, 2).await.unwrap();
        assert_eq!(status(&ctx, CAPTION).await, StageStatus::Pending);
        assert_eq!(status(&ctx, NORMALIZE).await, StageStatus::Done);

        ctx.from_stage = Some(GROUND);
        let error = produce(&ctx, CAPTION, 1).await.unwrap_err().to_string();
        assert!(error.contains("--from needs a finished stage10_caption"));
        assert!(error.contains("older results"), "{error}");

        ctx.from_stage = None;
        assert!(produce(&ctx, FRAMES, 2).await.unwrap());
        assert!(!produce(&ctx, CAPTION, 1).await.unwrap());
        assert!(produce(&ctx, CAPTION, 1).await.unwrap());
    }

    #[tokio::test]
    async fn test_failed_upstream_makes_dependents_unusable() {
        let dir = tempfile::tempdir().unwrap();
        let mut ctx = context(&dir);
        produce(&ctx, FRAMES, 1).await.unwrap();
        produce(&ctx, CAPTION, 1).await.unwrap();

        ctx.from_stage = Some(FRAMES);
        let failed = run_stage(&ctx, FRAMES, "x", |_: &u32| true, async {
            Err(VidxError::Media("disk full".to_string()))
        })
        .await;
        assert!(failed.is_err());

        ctx.from_stage = Some(GROUND);
        assert!(produce(&ctx, CAPTION, 1).await.is_err());
    }

    #[tokio::test]
    async fn test_rewritten_or_edited_artifact_invalidates_dependents() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = context(&dir);
        produce(&ctx, FRAMES, 1).await.unwrap();
        produce(&ctx, CAPTION, 1).await.unwrap();
        rewrite_artifact(&ctx, FRAMES, &2).await.unwrap();
        assert_eq!(status(&ctx, CAPTION).await, StageStatus::Pending);

        produce(&ctx, CAPTION, 1).await.unwrap();
        std::fs::write(dir.path().join("stage5_frames.json"), "3").unwrap();
        assert!(produce(&ctx, FRAMES, 1).await.unwrap());
        assert!(!produce(&ctx, CAPTION, 1).await.unwrap());
    }

    #[tokio::test]
    async fn test_artifacts_are_found_after_the_output_directory_moved() {
        let dir = tempfile::tempdir().unwrap();
        let mut ctx = context(&dir);
        ctx.out_dir = dir.path().join("before");
        std::fs::create_dir_all(&ctx.out_dir).unwrap();
        produce(&ctx, COARSE, 1).await.unwrap();
        assert_eq!(
            ctx.manifest.lock().await.stages[STAGES[COARSE]].output_path,
            "stage6_coarse.json"
        );

        let moved = dir.path().join("after");
        std::fs::rename(&ctx.out_dir, &moved).unwrap();
        ctx.out_dir = moved;
        assert!(produce(&ctx, COARSE, 1).await.unwrap());
    }
}
