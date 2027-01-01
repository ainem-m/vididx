//! `vidx models`: list and download model presets.

use anyhow::bail;
use std::path::Path;
use vidx_asr::{
    MODEL_PRESETS, ModelFamily, ModelResolver, ONNX_MODEL_PRESETS, default_model_dir,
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
    pub download_mb: u32,
    pub state: CacheState,
    pub cached_bytes: u64,
}

/// State of every preset under the cache directory `dir`.
pub fn model_statuses(dir: &Path) -> Vec<ModelStatus> {
    let resolver = ModelResolver::new(dir.to_path_buf(), false);
    let size = |path: &Path| std::fs::metadata(path).ok().map(|meta| meta.len());
    let onnx = ONNX_MODEL_PRESETS.iter().map(|preset| {
        let model_dir = resolver.onnx_preset_dir(preset);
        let sizes = preset
            .files
            .iter()
            .filter_map(|file| size(&model_dir.join(file)))
            .collect::<Vec<_>>();
        ModelStatus {
            name: preset.name,
            family: preset.family,
            download_mb: preset.approx_size_mb,
            state: match sizes.len() {
                0 => CacheState::Missing,
                count if count == preset.files.len() => CacheState::Cached,
                _ => CacheState::Partial,
            },
            cached_bytes: sizes.iter().sum(),
        }
    });
    let whisper = MODEL_PRESETS.iter().map(|preset| {
        let bytes = size(&resolver.preset_path(preset));
        ModelStatus {
            name: preset.name,
            family: ModelFamily::Whisper,
            download_mb: preset.approx_size_mb,
            state: bytes.map_or(CacheState::Missing, |_| CacheState::Cached),
            cached_bytes: bytes.unwrap_or_default(),
        }
    });
    onnx.chain(whisper).collect()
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

/// Download a preset into the cache.
pub async fn pull(name: &str) -> anyhow::Result<()> {
    pull_with(&ModelResolver::new(default_model_dir()?, true), name).await
}

async fn pull_with(resolver: &ModelResolver, name: &str) -> anyhow::Result<()> {
    if find_preset(name).is_none() && find_onnx_preset(name).is_none() {
        bail!("unknown model '{name}'; see `vidx models list`");
    }
    if let Some(path) = resolver.locate(name)? {
        println!("{name} is already cached: {}", path.display());
        return Ok(());
    }
    let path = resolver.resolve(name).await?;
    println!("✓ {name}: {}", path.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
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
        std::fs::write(dir.path().join("ggml-base.en.bin"), vec![0; 2_000_000]).unwrap();
        let onnx = dir.path().join("parakeet-tdt-0.6b-v3");
        std::fs::create_dir_all(&onnx).unwrap();
        std::fs::write(onnx.join("vocab.txt"), b"x").unwrap();

        assert_eq!(status(dir.path(), "base.en").state, CacheState::Cached);
        assert_eq!(
            status(dir.path(), "parakeet-tdt-0.6b-v3").state,
            CacheState::Partial
        );
        assert_eq!(
            status(dir.path(), "nemotron-3-diarization").state,
            CacheState::Missing
        );
        let listing = format_list(&model_statuses(dir.path()), dir.path());
        assert!(listing.contains("cached (2 MB)"));
        assert!(listing.contains("cohere-transcribe-2.0-nano"));
    }

    #[tokio::test]
    async fn test_pull_downloads_preset_once_and_rejects_unknown_names() {
        let dir = tempfile::tempdir().unwrap();
        let server = MockServer::start(vec![MockResponse::bytes(200, b"weights".to_vec())]).await;
        let resolver =
            ModelResolver::new(dir.path().to_path_buf(), true).with_endpoint(&server.base_url);

        pull_with(&resolver, "base.en").await.unwrap();
        pull_with(&resolver, "base.en").await.unwrap();

        assert_eq!(server.requests().len(), 1);
        assert_eq!(status(dir.path(), "base.en").state, CacheState::Cached);
        assert!(pull_with(&resolver, "/etc/hosts").await.is_err());
    }
}
