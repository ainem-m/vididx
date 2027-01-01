//! `vidx models`: list and download model presets.

use anyhow::bail;
use std::path::Path;
use vidx_asr::{
    MODEL_PRESETS, ModelFamily, ModelFile, ModelResolver, ONNX_MODEL_PRESETS, default_model_dir,
    find_onnx_preset, find_preset,
};

const BYTES_PER_MB: u64 = 1_000_000;

/// How much of a preset is on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheState {
    Cached,
    /// Some files of a multi-file model are missing; `pull` resumes.
    Partial,
    Missing,
}

/// One downloadable preset and its local state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelStatus {
    pub name: &'static str,
    pub family: ModelFamily,
    pub download_mb: u64,
    pub state: CacheState,
    pub cached_bytes: u64,
}

/// State of every preset under the cache directory `dir`.
pub fn model_statuses(dir: &Path) -> Vec<ModelStatus> {
    let resolver = ModelResolver::new(dir.to_path_buf(), false);
    let onnx = ONNX_MODEL_PRESETS.iter().map(|preset| {
        let (state, cached_bytes) = cache_state(preset.files, &resolver.onnx_preset_dir(preset));
        ModelStatus {
            name: preset.name,
            family: preset.family,
            download_mb: preset.download_mb(),
            state,
            cached_bytes,
        }
    });
    let whisper = MODEL_PRESETS.iter().map(|preset| {
        let (state, cached_bytes) = cache_state(&[preset.file], dir);
        ModelStatus {
            name: preset.name,
            family: ModelFamily::Whisper,
            download_mb: preset.download_mb(),
            state,
            cached_bytes,
        }
    });
    onnx.chain(whisper).collect()
}

/// How many of `files` are complete in `dir`, and their size.
fn cache_state(files: &[ModelFile], dir: &Path) -> (CacheState, u64) {
    let sizes = files
        .iter()
        .filter(|file| file.is_in(dir))
        .map(|file| file.size)
        .collect::<Vec<_>>();
    let state = match sizes.len() {
        0 => CacheState::Missing,
        count if count == files.len() => CacheState::Cached,
        _ => CacheState::Partial,
    };
    (state, sizes.iter().sum())
}

/// Print all presets.
pub fn list() -> anyhow::Result<()> {
    let dir = default_model_dir()?;
    print!("{}", format_list(&model_statuses(&dir), &dir));
    Ok(())
}

fn format_list(statuses: &[ModelStatus], dir: &Path) -> String {
    let mut lines = vec![
        format!("Model cache: {}", dir.display()),
        String::new(),
        format!("{:<28} {:<16} {:>9}  STATUS", "NAME", "ENGINE", "DOWNLOAD"),
    ];
    for status in statuses {
        let on_disk = status.cached_bytes / BYTES_PER_MB;
        let state = match status.state {
            CacheState::Cached => format!("cached ({on_disk} MB)"),
            CacheState::Partial => format!("partial ({on_disk} MB; pull to resume)"),
            CacheState::Missing => "not downloaded".to_string(),
        };
        lines.push(format!(
            "{:<28} {:<16} {:>6} MB  {state}",
            status.name,
            engine_label(status.family),
            status.download_mb,
        ));
    }
    lines.extend([
        String::new(),
        "Download one with: vidx models pull <NAME>".to_string(),
        String::new(),
    ]);
    lines.join("\n")
}

fn engine_label(family: ModelFamily) -> &'static str {
    match family {
        ModelFamily::Whisper => "whisper",
        ModelFamily::Cohere => "cohere",
        ModelFamily::ParakeetTdt => "parakeet-tdt",
        ModelFamily::MultitalkerTdt => "multitalker-tdt",
        ModelFamily::Diarization => "diarization",
    }
}

/// Download a preset into the cache, or verify the one that is there and repair it.
pub async fn pull(name: &str) -> anyhow::Result<()> {
    pull_with(&ModelResolver::new(default_model_dir()?, true), name).await
}

async fn pull_with(resolver: &ModelResolver, name: &str) -> anyhow::Result<()> {
    if find_preset(name).is_none() && find_onnx_preset(name).is_none() {
        bail!("unknown model '{name}'; see `vidx models list`");
    }
    let path = resolver.resolve(name).await?;
    println!("✓ {name}: {}", path.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use vidx_core::testutil::{MockResponse, MockServer};

    fn status(dir: &Path, name: &str) -> ModelStatus {
        model_statuses(dir)
            .into_iter()
            .find(|status| status.name == name)
            .unwrap()
    }

    #[test]
    fn test_model_statuses_distinguish_cached_partial_missing() {
        let dir = tempfile::tempdir().unwrap();
        let sized = |path: PathBuf, size: u64| {
            std::fs::File::create(path).unwrap().set_len(size).unwrap();
        };
        let whisper = find_preset("base.en").unwrap().file;
        sized(dir.path().join(whisper.name), whisper.size);
        std::fs::write(dir.path().join("ggml-small.bin"), b"truncated").unwrap();
        let onnx = dir.path().join("parakeet-tdt-0.6b-v3");
        std::fs::create_dir_all(&onnx).unwrap();
        let vocab = find_onnx_preset("parakeet-tdt-0.6b-v3").unwrap().files[3];
        sized(onnx.join(vocab.name), vocab.size);

        assert_eq!(status(dir.path(), "base.en").state, CacheState::Cached);
        assert_eq!(status(dir.path(), "small").state, CacheState::Missing);
        assert_eq!(
            status(dir.path(), "parakeet-tdt-0.6b-v3").state,
            CacheState::Partial
        );
        assert_eq!(
            status(dir.path(), "nemotron-3-diarization").state,
            CacheState::Missing
        );
        let listing = format_list(&model_statuses(dir.path()), dir.path());
        assert!(listing.contains("cached (147 MB)"));
        assert!(listing.contains("cohere-transcribe-2.0-nano"));
    }

    #[tokio::test]
    async fn test_pull_refuses_wrong_weights_and_unknown_names() {
        let dir = tempfile::tempdir().unwrap();
        let server = MockServer::start(vec![MockResponse::bytes(200, b"weights".to_vec())]).await;
        let resolver =
            ModelResolver::new(dir.path().to_path_buf(), true).with_endpoint(&server.base_url);

        assert!(pull_with(&resolver, "base.en").await.is_err());

        assert_eq!(server.requests().len(), 1);
        assert_eq!(status(dir.path(), "base.en").state, CacheState::Missing);
        assert!(pull_with(&resolver, "/etc/hosts").await.is_err());
    }
}
