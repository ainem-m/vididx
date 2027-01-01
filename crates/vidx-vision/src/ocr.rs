//! OCR adapters: Apple Vision (macOS), Windows.Media.Ocr (Windows), and preprocessed
//! Tesseract, plus an `auto` chain that falls back in that order.

use async_trait::async_trait;
use image::GrayImage;
use image::imageops::FilterType;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;
use tokio::sync::OnceCell;

use vidx_core::{OcrAdapterKind, VidxError, hash};

/// Images per helper invocation (keeps command lines well under OS limits).
const HELPER_BATCH: usize = 64;
/// Tesseract upscaling stops once the longest side would exceed this.
const MAX_UPSCALED_SIDE: u32 = 4096;

/// How a batch was recognized, and what went wrong on the way.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OcrOutcome {
    /// Name of the backend that produced the texts (never `auto`).
    pub backend_used: String,
    /// Why preferred backends were not used, and errors on single images.
    pub fallback_warnings: Vec<String>,
    /// Images that have no text because of an error.
    pub failed_images: usize,
}

impl OcrOutcome {
    /// Whether the texts are less than the primary backend should have given.
    pub fn is_degraded(&self) -> bool {
        self.failed_images > 0 || !self.fallback_warnings.is_empty()
    }
}

/// Recognized texts, one per image in input order, and how they came about.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OcrBatch {
    /// Empty for images without text and for failed images.
    pub texts: Vec<String>,
    pub outcome: OcrOutcome,
}

impl OcrBatch {
    /// Combine per-image results. Single failures are recorded in the outcome; only a batch
    /// in which every image failed is an error, so one corrupt frame does not discard the rest.
    fn collect(backend: &str, results: Vec<Result<String, String>>) -> Result<Self, VidxError> {
        let total = results.len();
        let mut errors = Vec::new();
        let texts = results
            .into_iter()
            .map(|result| {
                result.unwrap_or_else(|error| {
                    errors.push(error);
                    String::new()
                })
            })
            .collect();
        if total > 0 && errors.len() == total {
            return Err(VidxError::Vision(format!(
                "OCR failed for every image: {}",
                summarize(&errors)
            )));
        }
        let warning = (!errors.is_empty()).then(|| {
            format!(
                "{backend} failed for {} of {total} images: {}",
                errors.len(),
                summarize(&errors)
            )
        });
        Ok(Self {
            texts,
            outcome: OcrOutcome {
                backend_used: backend.to_string(),
                fallback_warnings: warning.into_iter().collect(),
                failed_images: errors.len(),
            },
        })
    }
}

/// The first few errors; hundreds of frames tend to fail for the same reason.
fn summarize(errors: &[String]) -> String {
    const SHOWN: usize = 3;
    let mut text = errors[..errors.len().min(SHOWN)].join("; ");
    if errors.len() > SHOWN {
        text.push_str(&format!("; and {} more", errors.len() - SHOWN));
    }
    text
}

/// Trait for OCR adapters.
#[async_trait]
pub trait OcrAdapter: Send + Sync {
    /// Extract text from an image file.
    async fn extract_text(
        &self,
        image_path: &Path,
        languages: &[&str],
    ) -> Result<String, VidxError> {
        let mut batch = self
            .extract_batch(&[image_path.to_path_buf()], languages)
            .await?;
        Ok(batch.texts.pop().unwrap_or_default())
    }

    /// Extract text from many images. Fails only if no image could be processed.
    async fn extract_batch(
        &self,
        image_paths: &[PathBuf],
        languages: &[&str],
    ) -> Result<OcrBatch, VidxError>;

    /// Stable backend name for metadata.
    fn name(&self) -> &'static str;
}

/// Build the configured OCR adapter; `None` disables OCR.
pub fn build_ocr_adapter(
    kind: OcrAdapterKind,
    tesseract_path: &str,
) -> Option<Box<dyn OcrAdapter>> {
    match kind {
        OcrAdapterKind::None => None,
        OcrAdapterKind::Tesseract => Some(Box::new(TesseractAdapter::new(tesseract_path))),
        OcrAdapterKind::AppleVision => Some(Box::new(AppleVisionOcrAdapter::new())),
        OcrAdapterKind::WindowsOcr => Some(Box::new(WindowsOcrAdapter::new())),
        OcrAdapterKind::Auto => {
            let chain: Vec<Box<dyn OcrAdapter>> = platform_native_ocr()
                .into_iter()
                .chain(std::iter::once(
                    Box::new(TesseractAdapter::new(tesseract_path)) as Box<dyn OcrAdapter>,
                ))
                .collect();
            Some(Box::new(AutoOcrAdapter::new(chain)))
        }
    }
}

/// The OS-provided OCR engine for the build target, if any.
fn platform_native_ocr() -> Option<Box<dyn OcrAdapter>> {
    #[cfg(target_os = "macos")]
    return Some(Box::new(AppleVisionOcrAdapter::new()));
    #[cfg(target_os = "windows")]
    return Some(Box::new(WindowsOcrAdapter::new()));
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    return None;
}

/// Tries each adapter in order and uses the first that succeeds.
pub struct AutoOcrAdapter {
    chain: Vec<Box<dyn OcrAdapter>>,
}

impl AutoOcrAdapter {
    /// Create a fallback chain.
    pub fn new(chain: Vec<Box<dyn OcrAdapter>>) -> Self {
        Self { chain }
    }
}

#[async_trait]
impl OcrAdapter for AutoOcrAdapter {
    async fn extract_batch(
        &self,
        image_paths: &[PathBuf],
        languages: &[&str],
    ) -> Result<OcrBatch, VidxError> {
        let mut errors = Vec::new();
        for adapter in &self.chain {
            match adapter.extract_batch(image_paths, languages).await {
                Ok(mut batch) => {
                    batch.outcome.fallback_warnings.splice(0..0, errors);
                    return Ok(batch);
                }
                Err(err) => errors.push(format!("{}: {err}", adapter.name())),
            }
        }
        Err(VidxError::ToolNotFound(format!(
            "no OCR backend succeeded ({})",
            errors.join("; ")
        )))
    }

    fn name(&self) -> &'static str {
        "auto"
    }
}

// ---------------------------------------------------------------------------
// Tesseract
// ---------------------------------------------------------------------------

/// Tesseract OCR with 2x Lanczos upscale + contrast stretch preprocessing and
/// language selection restricted to installed traineddata.
pub struct TesseractAdapter {
    binary_path: String,
    installed: OnceCell<Vec<String>>,
    probe_timeout: Duration,
    image_timeout: Duration,
}

/// Limit for `--version` and `--list-langs`.
const TESSERACT_PROBE_TIMEOUT: Duration = Duration::from_secs(30);
/// Limit per image; a dense 4K screen takes several seconds on a slow CPU.
const TESSERACT_IMAGE_TIMEOUT: Duration = Duration::from_secs(60);
/// After this many timeouts in a row the remaining images are not attempted.
const MAX_CONSECUTIVE_TIMEOUTS: usize = 3;

impl TesseractAdapter {
    /// Create a new TesseractAdapter.
    pub fn new(binary_path: &str) -> Self {
        Self {
            binary_path: binary_path.to_string(),
            installed: OnceCell::new(),
            probe_timeout: TESSERACT_PROBE_TIMEOUT,
            image_timeout: TESSERACT_IMAGE_TIMEOUT,
        }
    }

    /// Installed languages; an error if Tesseract does not run.
    async fn installed_languages(&self) -> Result<&[String], VidxError> {
        self.installed
            .get_or_try_init(|| async {
                let probe = async |arg: &str| {
                    output_within(
                        Command::new(&self.binary_path).arg(arg),
                        self.probe_timeout,
                        "tesseract",
                    )
                    .await
                    .map_err(|e| {
                        VidxError::ToolNotFound(format!(
                            "tesseract not usable at: {} ({e})",
                            self.binary_path
                        ))
                    })
                };
                let version = probe("--version").await?;
                if !version.status.success() {
                    return Err(VidxError::ToolNotFound(format!(
                        "tesseract not usable at: {} (--version exited with {})",
                        self.binary_path, version.status
                    )));
                }
                let output = probe("--list-langs").await?;
                // Older tesseract versions print the list on stderr.
                let mut listing = String::from_utf8_lossy(&output.stdout).to_string();
                listing.push_str(&String::from_utf8_lossy(&output.stderr));
                Ok(parse_tesseract_languages(&listing))
            })
            .await
            .map(Vec::as_slice)
    }

    async fn recognize(&self, image_path: &Path, lang_arg: &str) -> Result<String, VidxError> {
        let source = image_path.to_path_buf();
        let prepared = tokio::task::spawn_blocking(move || -> Result<_, VidxError> {
            let processed = preprocess_for_ocr(&source)?;
            let file = tempfile::Builder::new()
                .prefix("vidx-ocr-")
                .suffix(".png")
                .tempfile()
                .map_err(VidxError::Io)?;
            processed
                .save_with_format(file.path(), image::ImageFormat::Png)
                .map_err(|e| VidxError::Vision(format!("failed to write OCR input: {e}")))?;
            Ok(file)
        })
        .await
        .map_err(|e| VidxError::Vision(format!("OCR preprocessing panicked: {e}")))??;

        let output = output_within(
            Command::new(&self.binary_path)
                .arg(prepared.path())
                .arg("-")
                .args(["-l", lang_arg, "--psm", "3"]),
            self.image_timeout,
            "tesseract",
        )
        .await?;

        if !output.status.success() {
            return Err(VidxError::Vision(format!(
                "tesseract failed: {}",
                String::from_utf8_lossy(&output.stderr)
            )));
        }

        let text = String::from_utf8(output.stdout)
            .map_err(|e| VidxError::Vision(format!("tesseract output not UTF-8: {}", e)))?;
        Ok(normalize_ocr_text(&text))
    }
}

#[async_trait]
impl OcrAdapter for TesseractAdapter {
    async fn extract_batch(
        &self,
        image_paths: &[PathBuf],
        languages: &[&str],
    ) -> Result<OcrBatch, VidxError> {
        if image_paths.is_empty() {
            return OcrBatch::collect(self.name(), Vec::new());
        }
        let lang_arg = select_tesseract_languages(languages, self.installed_languages().await?);
        let mut results = Vec::with_capacity(image_paths.len());
        let mut timeouts = 0;
        for path in image_paths {
            if timeouts >= MAX_CONSECUTIVE_TIMEOUTS {
                results.push(Err(format!(
                    "{}: skipped, tesseract keeps hanging",
                    path.display()
                )));
                continue;
            }
            let started = tokio::time::Instant::now();
            let result = self.recognize(path, &lang_arg).await;
            timeouts = if result.is_err() && started.elapsed() >= self.image_timeout {
                timeouts + 1
            } else {
                0
            };
            results.push(result.map_err(|e| format!("{}: {e}", path.display())));
        }
        OcrBatch::collect(self.name(), results)
    }

    fn name(&self) -> &'static str {
        "tesseract"
    }
}

/// Parse `tesseract --list-langs` output into language codes (excluding `osd`).
pub fn parse_tesseract_languages(listing: &str) -> Vec<String> {
    listing
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.contains(' ') && !line.ends_with(':'))
        .filter(|line| !matches!(*line, "osd" | "equ"))
        .map(str::to_string)
        .collect()
}

/// Map requested languages to installed Tesseract codes, joined with `+`.
///
/// Missing traineddata (e.g. `jpn` on a default install) is skipped instead of making
/// Tesseract abort; if nothing requested is installed, `eng` is used.
pub fn select_tesseract_languages(requested: &[&str], installed: &[String]) -> String {
    let mut selected: Vec<String> = Vec::new();
    for code in requested.iter().map(|lang| tesseract_code(lang)) {
        if installed.iter().any(|have| have == &code) && !selected.contains(&code) {
            selected.push(code);
        }
    }
    if selected.is_empty() {
        let fallback = if installed.iter().any(|l| l == "eng") || installed.is_empty() {
            "eng".to_string()
        } else {
            installed[0].clone()
        };
        selected.push(fallback);
    }
    selected.join("+")
}

fn tesseract_code(lang: &str) -> String {
    let lower = lang.trim().to_ascii_lowercase();
    let primary = lower.split(['-', '_']).next().unwrap_or("");
    match (lower.as_str(), primary) {
        ("zh-hans" | "zh-cn" | "chi_sim", _) => "chi_sim".to_string(),
        ("zh-hant" | "zh-tw" | "chi_tra", _) => "chi_tra".to_string(),
        (_, "ja" | "jpn") => "jpn".to_string(),
        (_, "en" | "eng") => "eng".to_string(),
        (_, "ko" | "kor") => "kor".to_string(),
        (_, "fr" | "fra") => "fra".to_string(),
        (_, "de" | "deu") => "deu".to_string(),
        (_, "es" | "spa") => "spa".to_string(),
        (_, "it" | "ita") => "ita".to_string(),
        (_, "pt" | "por") => "por".to_string(),
        _ => lower,
    }
}

/// Grayscale, stretch contrast (1st-99th percentile), and upscale 2x with Lanczos.
///
/// Screen text is small and often low-contrast (grey on white); Tesseract's LSTM is
/// markedly more accurate with ~30 px x-height and full dynamic range.
pub fn preprocess_for_ocr(path: &Path) -> Result<GrayImage, VidxError> {
    let image = image::open(path)
        .map_err(|e| VidxError::Vision(format!("failed to open {}: {e}", path.display())))?;
    let gray = contrast_stretch(image.to_luma8());
    let (w, h) = gray.dimensions();
    let factor = if w.max(h) * 2 <= MAX_UPSCALED_SIDE {
        2
    } else {
        1
    };
    if factor == 1 {
        return Ok(gray);
    }
    Ok(image::imageops::resize(
        &gray,
        w * factor,
        h * factor,
        FilterType::Lanczos3,
    ))
}

/// Linearly map the 1st..99th luma percentile range to 0..255.
pub fn contrast_stretch(mut image: GrayImage) -> GrayImage {
    let mut histogram = [0u64; 256];
    for pixel in image.pixels() {
        histogram[pixel[0] as usize] += 1;
    }
    let total: u64 = histogram.iter().sum();
    if total == 0 {
        return image;
    }
    let percentile = |p: f64| {
        let target = (total as f64 * p) as u64;
        let mut seen = 0u64;
        for (value, count) in histogram.iter().enumerate() {
            seen += count;
            if seen > target {
                return value as u8;
            }
        }
        255
    };
    let (low, high) = (percentile(0.01), percentile(0.99));
    if high <= low.saturating_add(8) {
        return image;
    }
    let scale = 255.0 / (high - low) as f32;
    for pixel in image.pixels_mut() {
        let v = (pixel[0].saturating_sub(low) as f32 * scale).round();
        pixel[0] = v.clamp(0.0, 255.0) as u8;
    }
    image
}

// ---------------------------------------------------------------------------
// Apple Vision (macOS)
// ---------------------------------------------------------------------------

/// Swift helper using `VNRecognizeTextRequest` (accurate). Reads image paths from argv
/// and prints one JSON object per image.
const APPLE_VISION_HELPER_SOURCE: &str = r#"import Foundation
import Vision
import ImageIO

struct OcrLine: Encodable {
    let path: String
    let text: String
    let error: String?
}

var languages = ["ja-JP", "en-US"]
var paths: [String] = []
var arguments = CommandLine.arguments.dropFirst().makeIterator()
while let argument = arguments.next() {
    if argument == "--langs", let value = arguments.next() {
        languages = value.split(separator: ",").map(String.init)
    } else {
        paths.append(argument)
    }
}

func recognize(_ path: String) -> OcrLine {
    let url = URL(fileURLWithPath: path)
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
          let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
        return OcrLine(path: path, text: "", error: "cannot decode image")
    }
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = true
    let supported = (try? request.supportedRecognitionLanguages()) ?? []
    let wanted = languages.filter { supported.contains($0) }
    request.recognitionLanguages = wanted.isEmpty ? ["en-US"] : wanted
    let handler = VNImageRequestHandler(cgImage: image, options: [:])
    do {
        try handler.perform([request])
    } catch {
        return OcrLine(path: path, text: "", error: error.localizedDescription)
    }
    // Vision boxes use a bottom-left origin: group observations into visual rows
    // top-to-bottom, then read each row left-to-right.
    let byY = (request.results ?? []).sorted { $0.boundingBox.midY > $1.boundingBox.midY }
    var rows: [[VNRecognizedTextObservation]] = []
    for observation in byY {
        if let last = rows.last?.last,
           abs(last.boundingBox.midY - observation.boundingBox.midY)
               < max(last.boundingBox.height, observation.boundingBox.height) * 0.5 {
            rows[rows.count - 1].append(observation)
        } else {
            rows.append([observation])
        }
    }
    let text = rows.map { row in
        row.sorted { $0.boundingBox.minX < $1.boundingBox.minX }
            .compactMap { $0.topCandidates(1).first?.string }
            .joined(separator: " ")
    }.joined(separator: "\n")
    return OcrLine(path: path, text: text, error: nil)
}

let encoder = JSONEncoder()
for path in paths {
    autoreleasepool {
        if var data = try? encoder.encode(recognize(path)) {
            data.append(0x0A)
            FileHandle.standardOutput.write(data)
        }
    }
}
"#;

/// The Vision framework can block forever while loading its models, so the helper is killed
/// after this long plus [`HELPER_IMAGE_TIMEOUT`] per image and started once more. A cold
/// start takes ~15 s.
const HELPER_STARTUP_TIMEOUT: Duration = Duration::from_secs(60);
const HELPER_IMAGE_TIMEOUT: Duration = Duration::from_secs(5);
/// `swiftc` takes a few seconds, but much longer right after an Xcode update.
const SWIFTC_TIMEOUT: Duration = Duration::from_secs(180);

/// macOS Vision framework OCR via a Swift helper compiled once with `swiftc`.
pub struct AppleVisionOcrAdapter {
    swiftc_path: PathBuf,
    bin_dir: Option<PathBuf>,
    helper: OnceCell<PathBuf>,
    startup_timeout: Duration,
}

impl Default for AppleVisionOcrAdapter {
    fn default() -> Self {
        Self::new()
    }
}

impl AppleVisionOcrAdapter {
    /// Adapter caching the helper binary under `~/.cache/vidx/bin`.
    pub fn new() -> Self {
        Self {
            swiftc_path: PathBuf::from("/usr/bin/swiftc"),
            bin_dir: None,
            helper: OnceCell::new(),
            startup_timeout: HELPER_STARTUP_TIMEOUT,
        }
    }

    /// Cache the compiled helper in `bin_dir` instead of `~/.cache/vidx/bin`.
    pub fn with_bin_dir(mut self, bin_dir: PathBuf) -> Self {
        self.bin_dir = Some(bin_dir);
        self
    }

    /// Path of the compiled helper, compiling it on first use.
    pub async fn helper_path(&self) -> Result<&Path, VidxError> {
        if !cfg!(target_os = "macos") {
            return Err(VidxError::ToolNotFound(
                "Apple Vision OCR is only available on macOS".to_string(),
            ));
        }
        self.helper
            .get_or_try_init(|| async {
                let bin_dir = match &self.bin_dir {
                    Some(dir) => dir.clone(),
                    None => vidx_core::cache_dir()?.join("bin"),
                };
                compile_swift_helper(
                    &self.swiftc_path,
                    &bin_dir,
                    APPLE_VISION_HELPER_SOURCE,
                    "vidx-apple-ocr",
                    SWIFTC_TIMEOUT,
                )
                .await
            })
            .await
            .map(PathBuf::as_path)
    }
}

#[async_trait]
impl OcrAdapter for AppleVisionOcrAdapter {
    async fn extract_batch(
        &self,
        image_paths: &[PathBuf],
        languages: &[&str],
    ) -> Result<OcrBatch, VidxError> {
        if image_paths.is_empty() {
            return OcrBatch::collect(self.name(), Vec::new());
        }
        let helper = self.helper_path().await?;
        let langs = apple_vision_languages(languages).join(",");
        let mut results = Vec::with_capacity(image_paths.len());
        for batch in image_paths.chunks(HELPER_BATCH) {
            let limit = self.startup_timeout + HELPER_IMAGE_TIMEOUT * batch.len() as u32;
            let command = || {
                let mut command = Command::new(helper);
                command.arg("--langs").arg(&langs).args(batch);
                command
            };
            let parse = |output: std::process::Output| {
                if !output.status.success() {
                    return Err(VidxError::Vision(format!(
                        "Apple Vision helper exited with {}: {}",
                        output.status,
                        String::from_utf8_lossy(&output.stderr).trim()
                    )));
                }
                parse_helper_output(&String::from_utf8_lossy(&output.stdout), batch)
            };
            // A fresh process can recover from a cold-start hang. Retrying launch
            // failures or invalid output would just hide the original diagnostic.
            let parsed = match output_before(&mut command(), limit, "Apple Vision").await? {
                Some(output) => parse(output)?,
                None => {
                    let first = format!(
                        "Apple Vision first attempt did not answer within {}s",
                        limit.as_secs_f64()
                    );
                    eprintln!("warning: {first}, retrying once");
                    output_within(&mut command(), limit, "Apple Vision")
                        .await
                        .and_then(parse)
                        .map_err(|error| {
                            VidxError::Vision(format!("{first}, second attempt: {error}"))
                        })?
                }
            };
            results.extend(parsed);
        }
        OcrBatch::collect(self.name(), results)
    }

    fn name(&self) -> &'static str {
        "apple_vision"
    }
}

/// Map Tesseract-style or bare language codes to Vision BCP-47 tags.
pub fn apple_vision_languages(requested: &[&str]) -> Vec<String> {
    let mut tags: Vec<String> = Vec::new();
    for lang in requested {
        let tag = match tesseract_code(lang).as_str() {
            "jpn" => "ja-JP".to_string(),
            "eng" => "en-US".to_string(),
            "chi_sim" => "zh-Hans".to_string(),
            "chi_tra" => "zh-Hant".to_string(),
            "kor" => "ko-KR".to_string(),
            "fra" => "fr-FR".to_string(),
            "deu" => "de-DE".to_string(),
            "spa" => "es-ES".to_string(),
            "ita" => "it-IT".to_string(),
            "por" => "pt-BR".to_string(),
            _ => lang.to_string(),
        };
        if !tags.contains(&tag) {
            tags.push(tag);
        }
    }
    if tags.is_empty() {
        tags = vec!["ja-JP".to_string(), "en-US".to_string()];
    }
    tags
}

/// Compile a Swift helper into `bin_dir`, keyed by a hash of its source so edits to the
/// helper invalidate the cache. The binary is renamed into place atomically.
async fn compile_swift_helper(
    swiftc: &Path,
    bin_dir: &Path,
    source: &str,
    stem: &str,
    limit: Duration,
) -> Result<PathBuf, VidxError> {
    let digest = hash::sha256_str(source);
    let short = digest
        .trim_start_matches("sha256:")
        .get(..16)
        .unwrap_or("0");
    let binary = bin_dir.join(format!("{stem}-{short}"));
    if binary.is_file() {
        return Ok(binary);
    }
    if !swiftc.is_file() {
        return Err(VidxError::ToolNotFound(format!(
            "swiftc not found at {} (install Xcode Command Line Tools)",
            swiftc.display()
        )));
    }
    tokio::fs::create_dir_all(bin_dir).await?;
    let work = tempfile::Builder::new()
        .prefix(&format!("{stem}-build-"))
        .tempdir_in(bin_dir)
        .map_err(VidxError::Io)?;
    let main = work.path().join("main.swift");
    tokio::fs::write(&main, source).await?;
    let staged = work.path().join(stem);
    let output = output_within(
        Command::new(swiftc)
            .arg("-O")
            .arg("-o")
            .arg(&staged)
            .arg(&main),
        limit,
        "swiftc",
    )
    .await?;
    if !output.status.success() {
        return Err(VidxError::Vision(format!(
            "swiftc failed to build {stem}: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    tokio::fs::rename(&staged, &binary).await?;
    Ok(binary)
}

// ---------------------------------------------------------------------------
// Windows.Media.Ocr (Windows)
// ---------------------------------------------------------------------------

/// PowerShell script driving WinRT `Windows.Media.Ocr`. Reads image paths from stdin
/// (one per line) and prints one JSON object per image.
const WINDOWS_OCR_SCRIPT: &str = r#"param([string]$Lang = "")
$ErrorActionPreference = "Stop"
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]
$null = [Windows.Storage.Streams.IRandomAccessStream, Windows.Storage.Streams, ContentType = WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics, ContentType = WindowsRuntime]
$null = [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics, ContentType = WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Media.Ocr.OcrResult, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType = WindowsRuntime]
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
} | Select-Object -First 1
function Await($operation, [Type]$resultType) {
    $task = $asTask.MakeGenericMethod($resultType).Invoke($null, @($operation))
    $null = $task.Wait(-1)
    $task.Result
}
$engine = $null
if ($Lang) {
    $language = New-Object Windows.Globalization.Language($Lang)
    if ([Windows.Media.Ocr.OcrEngine]::IsLanguageSupported($language)) {
        $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($language)
    }
}
if ($null -eq $engine) { $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages() }
while ($null -ne ($path = [Console]::In.ReadLine())) {
    if ($path.Trim() -eq "") { continue }
    $result = [ordered]@{ path = $path; text = ""; error = $null }
    try {
        if ($null -eq $engine) { throw "no Windows OCR language pack is installed" }
        $file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($path)) ([Windows.Storage.StorageFile])
        $stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
        try {
            $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
            $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
            $ocr = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
            $result.text = (($ocr.Lines | ForEach-Object { $_.Text }) -join "`n")
        } finally {
            $stream.Dispose()
        }
    } catch {
        $result.error = $_.Exception.Message
    }
    [Console]::Out.WriteLine(($result | ConvertTo-Json -Compress))
}
"#;

/// Windows OCR (`Windows.Media.Ocr`) through a cached PowerShell script.
pub struct WindowsOcrAdapter {
    powershell: String,
    script_dir: Option<PathBuf>,
    script: OnceCell<PathBuf>,
    startup_timeout: Duration,
}

impl Default for WindowsOcrAdapter {
    fn default() -> Self {
        Self::new()
    }
}

impl WindowsOcrAdapter {
    /// Adapter caching the script under `~/.cache/vidx/bin`.
    pub fn new() -> Self {
        Self {
            powershell: "powershell".to_string(),
            script_dir: None,
            script: OnceCell::new(),
            startup_timeout: HELPER_STARTUP_TIMEOUT,
        }
    }

    async fn script_path(&self) -> Result<&Path, VidxError> {
        self.script
            .get_or_try_init(|| async {
                if !cfg!(target_os = "windows") {
                    return Err(VidxError::ToolNotFound(
                        "Windows OCR is only available on Windows".to_string(),
                    ));
                }
                let dir = match &self.script_dir {
                    Some(dir) => dir.clone(),
                    None => vidx_core::cache_dir()?.join("bin"),
                };
                let digest = hash::sha256_str(WINDOWS_OCR_SCRIPT);
                let short = digest
                    .trim_start_matches("sha256:")
                    .get(..16)
                    .unwrap_or("0");
                let path = dir.join(format!("vidx-windows-ocr-{short}.ps1"));
                if !path.is_file() {
                    tokio::fs::create_dir_all(&dir).await?;
                    let staged = dir.join(format!(
                        "vidx-windows-ocr-{short}.ps1.{}",
                        std::process::id()
                    ));
                    // UTF-8 BOM so Windows PowerShell 5.1 reads the script as UTF-8.
                    let mut bytes = vec![0xEF, 0xBB, 0xBF];
                    bytes.extend_from_slice(WINDOWS_OCR_SCRIPT.as_bytes());
                    tokio::fs::write(&staged, bytes).await?;
                    tokio::fs::rename(&staged, &path).await?;
                }
                Ok(path)
            })
            .await
            .map(PathBuf::as_path)
    }
}

#[async_trait]
impl OcrAdapter for WindowsOcrAdapter {
    async fn extract_batch(
        &self,
        image_paths: &[PathBuf],
        languages: &[&str],
    ) -> Result<OcrBatch, VidxError> {
        if image_paths.is_empty() {
            return OcrBatch::collect(self.name(), Vec::new());
        }
        let script = self.script_path().await?;
        // The WinRT file API only takes absolute paths, and results are matched by path.
        let paths = image_paths
            .iter()
            .map(|path| absolute_image_path(path))
            .collect::<Result<Vec<_>, _>>()?;
        let mut input = String::new();
        for path in &paths {
            input.push_str(&path.to_string_lossy());
            input.push('\n');
        }
        let mut command = Command::new(&self.powershell);
        command
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
            ])
            .arg(script)
            .arg("-Lang")
            .arg(windows_ocr_language(languages));
        let limit = self.startup_timeout + HELPER_IMAGE_TIMEOUT * paths.len() as u32;
        let output = run_with_input(command, input, limit, "Windows OCR").await?;
        if !output.status.success() {
            return Err(VidxError::Vision(format!(
                "Windows OCR exited with {}: {}",
                output.status,
                String::from_utf8_lossy(&output.stderr).trim()
            )));
        }
        let results = parse_helper_output(&String::from_utf8_lossy(&output.stdout), &paths)?
            .into_iter()
            .map(|result| result.map(|text| normalize_ocr_text(&text)))
            .collect();
        OcrBatch::collect(self.name(), results)
    }

    fn name(&self) -> &'static str {
        "windows_ocr"
    }
}

/// Windows OCR engines take a single BCP-47 language; use the first requested one.
pub fn windows_ocr_language(requested: &[&str]) -> String {
    apple_vision_languages(requested)
        .into_iter()
        .next()
        .map(|tag| {
            if tag == "ja-JP" {
                "ja".to_string()
            } else {
                tag
            }
        })
        .unwrap_or_else(|| "ja".to_string())
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// Run `command` without input, killing it after `limit`.
async fn output_within(
    command: &mut Command,
    limit: Duration,
    what: &str,
) -> Result<std::process::Output, VidxError> {
    output_before(command, limit, what).await?.ok_or_else(|| {
        VidxError::Vision(format!(
            "{what} did not answer within {}s",
            limit.as_secs_f64()
        ))
    })
}

/// Like [`output_within`], but `None` if the time ran out.
async fn output_before(
    command: &mut Command,
    limit: Duration,
    what: &str,
) -> Result<Option<std::process::Output>, VidxError> {
    let run = command.stdin(Stdio::null()).kill_on_drop(true).output();
    match tokio::time::timeout(limit, run).await {
        Ok(output) => output
            .map(Some)
            .map_err(|e| VidxError::Vision(format!("{what} did not run: {e}"))),
        Err(_) => Ok(None),
    }
}

/// Run `command` with `input` on stdin, killing it after `limit`.
///
/// Input is written while output is being read: a helper that answers line by line fills
/// its output pipe long before it has read a large batch, and both sides would wait forever.
async fn run_with_input(
    mut command: Command,
    input: String,
    limit: Duration,
    what: &str,
) -> Result<std::process::Output, VidxError> {
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| VidxError::ToolNotFound(format!("{what} helper not available: {e}")))?;
    let stdin = child.stdin.take();
    let writer = tokio::spawn(async move {
        match stdin {
            // Dropping stdin afterwards tells the helper that the batch is complete.
            Some(mut stdin) => stdin.write_all(input.as_bytes()).await,
            None => Ok(()),
        }
    });
    let stop_writer = writer.abort_handle();
    let output = match tokio::time::timeout(limit, child.wait_with_output()).await {
        Ok(output) => output.map_err(|e| VidxError::Vision(format!("{what} failed: {e}")))?,
        Err(_) => {
            stop_writer.abort();
            return Err(VidxError::Vision(format!(
                "{what} did not answer within {}s",
                limit.as_secs()
            )));
        }
    };
    // A helper that failed explains itself on stderr; the broken pipe is only a symptom.
    if output.status.success() {
        writer
            .await
            .map_err(|e| VidxError::Vision(format!("{what} input task failed: {e}")))?
            .map_err(|e| VidxError::Vision(format!("{what} did not read its input: {e}")))?;
    }
    Ok(output)
}

/// Absolute form of `path` that the WinRT file API accepts.
fn absolute_image_path(path: &Path) -> Result<PathBuf, VidxError> {
    let absolute = match std::fs::canonicalize(path) {
        Ok(path) => path,
        Err(_) => std::env::current_dir()?.join(path),
    };
    if !cfg!(target_os = "windows") {
        return Ok(absolute);
    }
    Ok(PathBuf::from(winrt_path(&absolute.to_string_lossy())))
}

/// WinRT rejects the `\\?\` prefix that `canonicalize` adds on Windows, and forward slashes.
fn winrt_path(path: &str) -> String {
    let path = path.replace('/', "\\");
    if let Some(share) = path.strip_prefix(r"\\?\UNC\") {
        return format!(r"\\{share}");
    }
    path.strip_prefix(r"\\?\").unwrap_or(&path).to_string()
}

#[derive(Debug, Deserialize)]
struct HelperLine {
    path: String,
    #[serde(default)]
    text: String,
    #[serde(default)]
    error: Option<String>,
}

/// Parse helper JSON lines into one result per path, in the order of `paths`.
fn parse_helper_output(
    stdout: &str,
    paths: &[PathBuf],
) -> Result<Vec<Result<String, String>>, VidxError> {
    let mut by_path: HashMap<String, HelperLine> = HashMap::new();
    for line in stdout.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let parsed: HelperLine = serde_json::from_str(line)
            .map_err(|e| VidxError::Vision(format!("invalid OCR helper output: {e}")))?;
        by_path.insert(parsed.path.clone(), parsed);
    }
    Ok(paths
        .iter()
        .map(|path| {
            let line = by_path
                .get(path.to_string_lossy().as_ref())
                .ok_or_else(|| format!("{}: no result", path.display()))?;
            match &line.error {
                Some(err) => Err(format!("{}: {err}", path.display())),
                None => Ok(line.text.trim().to_string()),
            }
        })
        .collect())
}

/// Trim lines, drop empty ones, and remove spaces OCR engines insert between CJK
/// characters ("設 定 を 保 存" -> "設定を保存").
pub fn normalize_ocr_text(text: &str) -> String {
    text.lines()
        .map(|line| {
            let chars = line.trim().chars().collect::<Vec<_>>();
            let mut out = String::with_capacity(line.len());
            for (i, &c) in chars.iter().enumerate() {
                if c == ' '
                    && i > 0
                    && i + 1 < chars.len()
                    && vidx_core::is_cjk(chars[i - 1])
                    && vidx_core::is_cjk(chars[i + 1])
                {
                    continue;
                }
                out.push(c);
            }
            out
        })
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_tesseract_adapter_nonexistent() {
        let adapter = TesseractAdapter::new("nonexistent_tesseract");
        let result = adapter
            .extract_text(Path::new("/tmp/image.jpg"), &["jpn", "eng"])
            .await;

        assert!(matches!(result, Err(VidxError::ToolNotFound(_))));
    }

    #[test]
    fn test_parse_tesseract_languages_skips_header_and_osd() {
        let listing = "List of available languages in \"/opt/homebrew/share/tessdata/\" (3):\neng\nosd\nsnum\n";
        assert_eq!(parse_tesseract_languages(listing), vec!["eng", "snum"]);
    }

    #[test]
    fn test_select_tesseract_languages_skips_missing_jpn() {
        let installed = vec!["eng".to_string()];
        assert_eq!(
            select_tesseract_languages(&["jpn", "eng"], &installed),
            "eng"
        );
        assert_eq!(select_tesseract_languages(&["jpn"], &installed), "eng");
        let both = vec!["eng".to_string(), "jpn".to_string()];
        assert_eq!(
            select_tesseract_languages(&["ja-JP", "en"], &both),
            "jpn+eng"
        );
    }

    #[test]
    fn test_apple_and_windows_language_mapping() {
        assert_eq!(
            apple_vision_languages(&["jpn", "eng"]),
            vec!["ja-JP", "en-US"]
        );
        assert_eq!(apple_vision_languages(&[]), vec!["ja-JP", "en-US"]);
        assert_eq!(apple_vision_languages(&["zh-Hans"]), vec!["zh-Hans"]);
        assert_eq!(windows_ocr_language(&["jpn", "eng"]), "ja");
        assert_eq!(windows_ocr_language(&["eng"]), "en-US");
    }

    #[test]
    fn test_contrast_stretch_expands_low_contrast_range() {
        let image = GrayImage::from_fn(10, 10, |x, _| image::Luma([if x < 5 { 120 } else { 160 }]));
        let stretched = contrast_stretch(image);
        assert_eq!(stretched.get_pixel(0, 0)[0], 0);
        assert_eq!(stretched.get_pixel(9, 0)[0], 255);
    }

    #[test]
    fn test_preprocess_upscales_2x() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.png");
        GrayImage::from_fn(40, 20, |x, _| image::Luma([(x * 6) as u8]))
            .save(&path)
            .unwrap();
        assert_eq!(preprocess_for_ocr(&path).unwrap().dimensions(), (80, 40));
    }

    #[test]
    fn test_parse_helper_output_orders_by_input_and_tolerates_partial_failure() {
        let paths = vec![PathBuf::from("/a.jpg"), PathBuf::from("/b.jpg")];
        let stdout = "{\"path\":\"/b.jpg\",\"text\":\"Save\",\"error\":null}\n{\"path\":\"/a.jpg\",\"text\":\"\",\"error\":\"bad\"}\n";
        let collect = |stdout: &str| {
            OcrBatch::collect("helper", parse_helper_output(stdout, &paths).unwrap())
        };
        let batch = collect(stdout).unwrap();
        assert_eq!(batch.texts, ["", "Save"]);
        assert_eq!(batch.outcome.failed_images, 1);
        assert_eq!(
            batch.outcome.fallback_warnings,
            ["helper failed for 1 of 2 images: /a.jpg: bad"]
        );
        let all_bad = "{\"path\":\"/a.jpg\",\"text\":\"\",\"error\":\"x\"}\n";
        assert!(collect(all_bad).is_err());
    }

    #[test]
    fn test_normalize_ocr_text_removes_cjk_inner_spaces() {
        assert_eq!(
            normalize_ocr_text(" 設 定 を 保 存 \n\nSave  As "),
            "設定を保存\nSave  As"
        );
    }

    #[tokio::test]
    async fn test_auto_chain_falls_back_and_reports_all_errors() {
        let auto = AutoOcrAdapter::new(vec![
            Box::new(TesseractAdapter::new("nonexistent_tesseract_a")),
            Box::new(TesseractAdapter::new("nonexistent_tesseract_b")),
        ]);
        let err = auto
            .extract_batch(&[PathBuf::from("/tmp/x.png")], &["eng"])
            .await
            .unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("nonexistent_tesseract_a")
                && message.contains("nonexistent_tesseract_b")
        );
    }

    #[test]
    fn test_build_ocr_adapter_kinds() {
        assert!(build_ocr_adapter(OcrAdapterKind::None, "tesseract").is_none());
        assert_eq!(
            build_ocr_adapter(OcrAdapterKind::Auto, "tesseract")
                .unwrap()
                .name(),
            "auto"
        );
        assert_eq!(
            build_ocr_adapter(OcrAdapterKind::Tesseract, "tesseract")
                .unwrap()
                .name(),
            "tesseract"
        );
    }

    /// Render `text` to a PNG with CoreText (macOS only; test fixture generator).
    #[cfg(target_os = "macos")]
    async fn render_text_png(work: &Path, text: &str, out: &Path) -> bool {
        const RENDER: &str = r#"import Foundation
import CoreGraphics
import CoreText
import ImageIO
import UniformTypeIdentifiers
let text = CommandLine.arguments[1]
let out = CommandLine.arguments[2]
let width = 1400, height = 240
let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
    space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
context.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
context.fill(CGRect(x: 0, y: 0, width: width, height: height))
let font = CTFontCreateWithName("HiraginoSans-W6" as CFString, 80, nil)
let attributes: [NSAttributedString.Key: Any] = [
    NSAttributedString.Key(kCTFontAttributeName as String): font,
    NSAttributedString.Key(kCTForegroundColorAttributeName as String): CGColor(red: 0, green: 0, blue: 0, alpha: 1),
]
let line = CTLineCreateWithAttributedString(NSAttributedString(string: text, attributes: attributes))
context.textPosition = CGPoint(x: 40, y: 80)
CTLineDraw(line, context)
let destination = CGImageDestinationCreateWithURL(URL(fileURLWithPath: out) as CFURL,
    UTType.png.identifier as CFString, 1, nil)!
CGImageDestinationAddImage(destination, context.makeImage()!, nil)
exit(CGImageDestinationFinalize(destination) ? 0 : 1)
"#;
        let renderer = match compile_swift_helper(
            Path::new("/usr/bin/swiftc"),
            work,
            RENDER,
            "render-text",
            SWIFTC_TIMEOUT,
        )
        .await
        {
            Ok(path) => path,
            Err(err) => {
                eprintln!("cannot build text renderer: {err}");
                return false;
            }
        };
        Command::new(renderer)
            .arg(text)
            .arg(out)
            .status()
            .await
            .map(|s| s.success())
            .unwrap_or(false)
    }

    #[cfg(target_os = "macos")]
    #[tokio::test(start_paused = true)]
    async fn test_apple_vision_hanging_helper_times_out() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let helper = dir.path().join("helper");
        std::fs::write(&helper, "#!/bin/sh\nexec sleep 600\n").unwrap();
        std::fs::set_permissions(&helper, std::fs::Permissions::from_mode(0o755)).unwrap();
        let adapter = AppleVisionOcrAdapter {
            helper: OnceCell::from(helper),
            ..AppleVisionOcrAdapter::new()
        };
        let error = adapter
            .extract_batch(&[PathBuf::from("a.png")], &["eng"])
            .await
            .unwrap_err();
        let diagnostic = error.to_string();
        assert!(diagnostic.contains("first attempt"), "{diagnostic}");
        assert!(diagnostic.contains("second attempt"), "{diagnostic}");
        assert!(
            diagnostic.contains("did not answer within 65s"),
            "{diagnostic}"
        );
    }

    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn test_apple_vision_helper_hanging_once_is_restarted() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let helper = dir.path().join("helper");
        std::fs::write(
            &helper,
            "#!/bin/sh\nif [ ! -e \"$0.ran\" ]; then touch \"$0.ran\"; exec sleep 600; fi\n\
             echo '{\"path\":\"a.png\",\"text\":\"Save\"}'\n",
        )
        .unwrap();
        std::fs::set_permissions(&helper, std::fs::Permissions::from_mode(0o755)).unwrap();
        let adapter = AppleVisionOcrAdapter {
            helper: OnceCell::from(helper),
            startup_timeout: Duration::ZERO,
            ..AppleVisionOcrAdapter::new()
        };
        let batch = adapter
            .extract_batch(&[PathBuf::from("a.png")], &["eng"])
            .await
            .unwrap();
        assert_eq!(batch.texts, ["Save"]);
        assert!(!batch.outcome.is_degraded());
    }

    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn test_apple_vision_helper_recognizes_rendered_english_and_japanese() {
        if !Path::new("/usr/bin/swiftc").is_file() {
            eprintln!("swiftc not present; skipping Apple Vision test");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let english = dir.path().join("english.png");
        let japanese = dir.path().join("japanese.png");
        assert!(render_text_png(dir.path(), "Save Project Settings", &english).await);
        assert!(render_text_png(dir.path(), "設定を保存します", &japanese).await);
        let adapter = AppleVisionOcrAdapter::new().with_bin_dir(dir.path().join("bin"));

        let batch = adapter
            .extract_batch(&[english.clone(), japanese], &["jpn", "eng"])
            .await
            .unwrap();
        assert_eq!(batch.outcome.backend_used, "apple_vision");
        assert!(!batch.outcome.is_degraded());
        let texts = batch.texts;

        assert!(
            texts[0].to_lowercase().contains("save project"),
            "{texts:?}"
        );
        assert!(texts[1].contains("設定"), "{texts:?}");
        assert!(
            adapter
                .helper_path()
                .await
                .unwrap()
                .starts_with(dir.path().join("bin"))
        );

        let tesseract = TesseractAdapter::new("tesseract");
        if tesseract.installed_languages().await.is_ok() {
            let text = tesseract
                .extract_text(&english, &["jpn", "eng"])
                .await
                .unwrap();
            assert!(text.to_lowercase().contains("save"), "{text}");
        }
    }

    #[test]
    fn test_winrt_path_drops_verbatim_prefix_and_forward_slashes() {
        assert_eq!(
            winrt_path(r"\\?\C:\out\images/v/a.jpg"),
            r"C:\out\images\v\a.jpg"
        );
        assert_eq!(winrt_path(r"\\?\UNC\nas\v\a.jpg"), r"\\nas\v\a.jpg");
        assert_eq!(winrt_path(r"D:\a.jpg"), r"D:\a.jpg");
    }

    #[test]
    fn test_absolute_image_path_resolves_existing_and_missing_files() {
        let cwd = std::env::current_dir().unwrap();
        let existing = absolute_image_path(Path::new("Cargo.toml")).unwrap();
        assert!(existing.is_absolute() && existing.is_file());
        assert_eq!(
            absolute_image_path(Path::new("missing/a.png")).unwrap(),
            cwd.join("missing/a.png")
        );
    }

    /// Windows adapter whose PowerShell is a shell script. It sees the script path and
    /// `-Lang` as arguments and the image list on stdin, like the real one.
    #[cfg(unix)]
    fn windows_adapter(dir: &Path, body: &str) -> WindowsOcrAdapter {
        let shell = script(dir, "powershell", body);
        WindowsOcrAdapter {
            powershell: shell.to_string_lossy().to_string(),
            script: OnceCell::from(dir.join("ocr.ps1")),
            ..WindowsOcrAdapter::new()
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_windows_ocr_passes_absolute_paths_and_maps_results_back() {
        let dir = tempfile::tempdir().unwrap();
        let adapter = windows_adapter(
            dir.path(),
            r#"while read -r path; do
  case "$path" in /*) text=absolute ;; *) text=relative ;; esac
  printf '{"path":"%s","text":"%s","error":null}\n' "$path" "$text"
done"#,
        );
        let texts = adapter
            .extract_batch(
                &[
                    PathBuf::from("Cargo.toml"),
                    PathBuf::from("images/missing.jpg"),
                ],
                &["eng"],
            )
            .await
            .unwrap()
            .texts;
        assert_eq!(texts, ["absolute", "absolute"]);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_windows_ocr_large_batch_does_not_deadlock_on_full_pipes() {
        let dir = tempfile::tempdir().unwrap();
        // Output is produced before any input is read, and both exceed a pipe buffer.
        let adapter = windows_adapter(
            dir.path(),
            r#"yes '                                                               ' | head -n 8000
yes noise | head -n 40000 >&2
sed 's/.*/{"path":"&","text":"ok"}/'"#,
        );
        let paths = (0..3000)
            .map(|index| PathBuf::from(format!("/images/a-rather-long-name/frame_{index:05}.jpg")))
            .collect::<Vec<_>>();

        let texts = tokio::time::timeout(
            Duration::from_secs(30),
            adapter.extract_batch(&paths, &["eng"]),
        )
        .await
        .expect("no deadlock")
        .unwrap()
        .texts;

        assert_eq!(texts.len(), 3000);
        assert!(texts.iter().all(|text| text == "ok"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_windows_ocr_hanging_helper_is_killed_after_the_batch_timeout() {
        let dir = tempfile::tempdir().unwrap();
        let pid_file = dir.path().join("pid");
        let mut adapter = windows_adapter(
            dir.path(),
            &format!("echo $$ > '{}'\nexec sleep 600", pid_file.display()),
        );
        adapter.startup_timeout = Duration::ZERO;

        // One image allows 5 s, enough for the script to start on a busy machine.
        let error = adapter
            .extract_batch(&[PathBuf::from("/a.png")], &["eng"])
            .await
            .unwrap_err();

        assert!(
            error.to_string().contains("did not answer within 5s"),
            "{error}"
        );
        assert_killed(&pid_file).await;
    }

    /// The process that wrote its id to `pid_file` must be gone soon.
    #[cfg(unix)]
    async fn assert_killed(pid_file: &Path) {
        let pid = std::fs::read_to_string(pid_file).unwrap();
        for _ in 0..50 {
            if !signal(&["-0", pid.trim()]).await {
                return;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        panic!("process {pid} still runs");
    }

    /// Executable shell script in `dir`.
    #[cfg(unix)]
    fn script(dir: &Path, name: &str, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join(name);
        std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    /// Tesseract whose recognition runs `body`, and `count` images for it.
    #[cfg(unix)]
    fn fake_tesseract(dir: &Path, body: &str, count: usize) -> (TesseractAdapter, Vec<PathBuf>) {
        let binary = script(
            dir,
            "tesseract",
            &format!(
                "case \"$1\" in --version) exit 0 ;; --list-langs) echo eng; exit 0 ;; esac\n\
                 echo run >> '{0}/runs'\n{body}",
                dir.display()
            ),
        );
        let images = (0..count)
            .map(|index| {
                let path = dir.join(format!("{index}.png"));
                GrayImage::new(8, 8).save(&path).unwrap();
                path
            })
            .collect();
        (TesseractAdapter::new(&binary.to_string_lossy()), images)
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_hanging_tesseract_is_killed_and_abandoned_after_repeated_timeouts() {
        let dir = tempfile::tempdir().unwrap();
        let pid_file = dir.path().join("pid");
        let (mut adapter, images) = fake_tesseract(
            dir.path(),
            &format!("echo $$ > '{}'\nexec sleep 600", pid_file.display()),
            5,
        );
        // The script has already run twice by the time this applies, so it starts quickly.
        adapter.image_timeout = Duration::from_secs(1);

        let error = adapter.extract_batch(&images, &["eng"]).await.unwrap_err();

        let message = error.to_string();
        assert!(message.contains("did not answer within 1s"), "{message}");
        let runs = std::fs::read_to_string(dir.path().join("runs")).unwrap();
        assert_eq!(runs.lines().count(), MAX_CONSECUTIVE_TIMEOUTS);
        assert_killed(&pid_file).await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_hanging_tesseract_probes_time_out() {
        let dir = tempfile::tempdir().unwrap();
        for (name, hangs_on) in [("a", "--version"), ("b", "--list-langs")] {
            let binary = script(
                dir.path(),
                name,
                &format!("[ \"$1\" = {hangs_on} ] && exec sleep 600\nexit 0"),
            );
            let mut adapter = TesseractAdapter::new(&binary.to_string_lossy());
            adapter.probe_timeout = Duration::from_secs(5);
            let error = adapter
                .extract_text(Path::new("a.png"), &["eng"])
                .await
                .unwrap_err();
            assert!(matches!(error, VidxError::ToolNotFound(_)), "{error}");
            assert!(error.to_string().contains("within 5s"), "{error}");
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_hanging_swiftc_times_out() {
        let dir = tempfile::tempdir().unwrap();
        let swiftc = script(dir.path(), "swiftc", "exec sleep 600");
        let error = compile_swift_helper(
            &swiftc,
            &dir.path().join("bin"),
            "source",
            "helper",
            Duration::from_secs(1),
        )
        .await
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("swiftc did not answer within 1s"),
            "{error}"
        );
        let left = std::fs::read_dir(dir.path().join("bin")).unwrap().count();
        assert_eq!(left, 0, "no build leftovers");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_auto_reports_the_fallback_and_single_failed_images() {
        let dir = tempfile::tempdir().unwrap();
        let (tesseract, mut images) = fake_tesseract(dir.path(), "echo Save", 2);
        images.insert(1, dir.path().join("missing.png"));
        let auto = AutoOcrAdapter::new(vec![
            Box::new(TesseractAdapter::new("nonexistent_primary")),
            Box::new(tesseract),
        ]);

        let batch = auto.extract_batch(&images, &["eng"]).await.unwrap();

        assert_eq!(batch.texts, ["Save", "", "Save"]);
        assert!(batch.outcome.is_degraded());
        assert_eq!(batch.outcome.backend_used, "tesseract");
        assert_eq!(batch.outcome.failed_images, 1);
        let warnings = &batch.outcome.fallback_warnings;
        assert_eq!(warnings.len(), 2, "{warnings:?}");
        assert!(warnings[0].contains("nonexistent_primary"), "{warnings:?}");
        assert!(warnings[1].contains("1 of 3 images"), "{warnings:?}");
        assert!(warnings[1].contains("missing.png"), "{warnings:?}");
    }

    #[cfg(unix)]
    async fn signal(kill_args: &[&str]) -> bool {
        Command::new("kill")
            .args(kill_args)
            .stderr(Stdio::null())
            .status()
            .await
            .is_ok_and(|status| status.success())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_windows_ocr_failure_reports_stderr_not_the_broken_pipe() {
        let dir = tempfile::tempdir().unwrap();
        let adapter = windows_adapter(dir.path(), "echo 'policy forbids scripts' >&2\nexit 3");
        let paths = vec![PathBuf::from("/images/some-frame.jpg"); 20_000];
        let error = adapter.extract_batch(&paths, &["eng"]).await.unwrap_err();
        assert!(
            error.to_string().contains("policy forbids scripts"),
            "{error}"
        );
    }
}
