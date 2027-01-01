//! Remote ASR through an OpenAI-compatible `/v1/audio/transcriptions` endpoint
//! (OpenAI, Groq, faster-whisper-server, whisper.cpp server, ...).

use async_trait::async_trait;
use reqwest::multipart::{Form, Part};
use serde::Deserialize;
use std::path::Path;
use std::time::Duration;

use vidx_core::{TranscriptSegment, TranscriptTimeline, TranscriptWord, VidxError};

use crate::adapter::AsrAdapter;
use crate::hallucination::filter_hallucinations;
use crate::native::glossary_prompt;
use crate::vad::{SpeechIsland, VadConfig, detect_speech_islands, group_islands};
use crate::wav::{WHISPER_SAMPLE_RATE, encode_wav_16k, read_wav_mono_16k};

/// Upload window length: 16-bit 16 kHz mono is 32 KB/s, so 10 minutes stays well
/// under the common 25 MB request limit.
const MAX_UPLOAD_WINDOW_SEC: f64 = 600.0;

/// Settings for [`OpenAiCompatibleAsrAdapter`].
#[derive(Debug, Clone)]
pub struct OpenAiAsrOptions {
    /// Base URL ending in `/v1`.
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    /// ISO-639-1 code or `auto` (omitted from the request).
    pub language: String,
    pub glossary: Vec<String>,
    pub word_timestamps: bool,
    pub vad_enabled: bool,
    pub hallucination_filter: bool,
    pub timeout: Duration,
}

/// ASR adapter for OpenAI-compatible transcription APIs using `verbose_json`.
pub struct OpenAiCompatibleAsrAdapter {
    options: OpenAiAsrOptions,
    http: reqwest::Client,
}

impl OpenAiCompatibleAsrAdapter {
    /// Create the adapter.
    pub fn new(options: OpenAiAsrOptions) -> Result<Self, VidxError> {
        let http = reqwest::Client::builder()
            .timeout(options.timeout)
            // The API key and the recording are meant for the configured server only.
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| VidxError::Asr(format!("failed to build HTTP client: {e}")))?;
        Ok(Self { options, http })
    }

    async fn transcribe_window(
        &self,
        samples: &[f32],
        offset_sec: f64,
    ) -> Result<Vec<TranscriptSegment>, VidxError> {
        let wav = encode_wav_16k(samples)?;
        let part = Part::bytes(wav)
            .file_name("audio.wav")
            .mime_str("audio/wav")
            .map_err(|e| VidxError::Asr(format!("invalid upload part: {e}")))?;
        let mut form = Form::new()
            .part("file", part)
            .text("model", self.options.model.clone())
            .text("response_format", "verbose_json")
            .text("temperature", "0")
            .text("timestamp_granularities[]", "segment");
        if self.options.word_timestamps {
            form = form.text("timestamp_granularities[]", "word");
        }
        let language = self.options.language.trim();
        if !language.is_empty() && language != "auto" {
            form = form.text("language", language.to_string());
        }
        if let Some(prompt) = glossary_prompt(&self.options.glossary) {
            form = form.text("prompt", prompt);
        }

        let url = format!(
            "{}/audio/transcriptions",
            self.options.base_url.trim_end_matches('/')
        );
        let mut request = self.http.post(&url).multipart(form);
        if let Some(key) = &self.options.api_key {
            request = request.bearer_auth(key);
        }
        let response = request
            .send()
            .await
            .map_err(|e| VidxError::Asr(format!("transcription request failed: {e}")))?;
        let status = response.status();
        let body = response
            .text()
            .await
            .map_err(|e| VidxError::Asr(format!("failed to read transcription: {e}")))?;
        if !status.is_success() {
            return Err(VidxError::Asr(format!(
                "transcription API error ({status}): {}",
                body.chars().take(500).collect::<String>()
            )));
        }
        parse_verbose_json(&body, offset_sec)
    }
}

#[async_trait]
impl AsrAdapter for OpenAiCompatibleAsrAdapter {
    async fn transcribe(&self, wav_path: &Path) -> Result<TranscriptTimeline, VidxError> {
        let wav_path = wav_path.to_path_buf();
        let samples = tokio::task::spawn_blocking(move || read_wav_mono_16k(&wav_path))
            .await
            .map_err(|e| VidxError::Asr(format!("WAV reader panicked: {e}")))??;
        let total_sec = samples.len() as f64 / WHISPER_SAMPLE_RATE as f64;

        let islands = if self.options.vad_enabled {
            detect_speech_islands(&samples, WHISPER_SAMPLE_RATE, &VadConfig::default())
        } else {
            split_evenly(total_sec, MAX_UPLOAD_WINDOW_SEC)
        };
        let windows = group_islands(&islands, MAX_UPLOAD_WINDOW_SEC);

        let mut segments = Vec::new();
        for window in windows {
            let range = window.sample_range(WHISPER_SAMPLE_RATE, samples.len());
            if range.is_empty() {
                continue;
            }
            segments.extend(
                self.transcribe_window(&samples[range], window.start_sec)
                    .await?,
            );
        }

        let segments = if self.options.hallucination_filter {
            filter_hallucinations(segments)
        } else {
            segments
        };
        Ok(TranscriptTimeline { segments })
    }
}

fn split_evenly(total_sec: f64, window_sec: f64) -> Vec<SpeechIsland> {
    let mut windows = Vec::new();
    let mut start = 0.0;
    while start < total_sec {
        let end = (start + window_sec).min(total_sec);
        windows.push(SpeechIsland {
            start_sec: start,
            end_sec: end,
        });
        start = end;
    }
    windows
}

#[derive(Debug, Deserialize)]
struct VerboseJson {
    #[serde(default)]
    text: String,
    #[serde(default)]
    duration: Option<f64>,
    #[serde(default)]
    segments: Vec<VerboseSegment>,
    #[serde(default)]
    words: Vec<VerboseWord>,
}

#[derive(Debug, Deserialize)]
struct VerboseSegment {
    start: f64,
    end: f64,
    text: String,
    #[serde(default)]
    avg_logprob: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct VerboseWord {
    word: String,
    start: f64,
    end: f64,
    #[serde(default)]
    probability: Option<f32>,
}

/// Parse a `verbose_json` transcription, shifting all times by `offset_sec`.
///
/// Words arrive as a flat list; each is assigned to the segment containing its
/// midpoint so segment-level and word-level timings stay consistent.
pub fn parse_verbose_json(
    body: &str,
    offset_sec: f64,
) -> Result<Vec<TranscriptSegment>, VidxError> {
    let parsed: VerboseJson = serde_json::from_str(body)
        .map_err(|e| VidxError::Asr(format!("invalid verbose_json transcription: {e}")))?;

    let words = parsed
        .words
        .into_iter()
        .map(|w| TranscriptWord {
            word: w.word.trim().to_string(),
            start_sec: offset_sec + w.start,
            end_sec: offset_sec + w.end.max(w.start),
            confidence: w.probability,
            speaker: None,
        })
        .filter(|w| !w.word.is_empty())
        .collect::<Vec<_>>();

    if parsed.segments.is_empty() {
        let text = parsed.text.trim().to_string();
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let start = words.first().map_or(offset_sec, |w| w.start_sec);
        let end = words
            .last()
            .map(|w| w.end_sec)
            .or(parsed.duration.map(|d| offset_sec + d))
            .unwrap_or(start);
        let mut segment = TranscriptSegment::new(start, end, text);
        segment.words = words;
        return Ok(vec![segment]);
    }

    let mut segments = parsed
        .segments
        .into_iter()
        .filter(|s| !s.text.trim().is_empty())
        .map(|s| {
            let mut segment =
                TranscriptSegment::new(offset_sec + s.start, offset_sec + s.end, s.text.trim());
            segment.confidence = s.avg_logprob.map(|lp| lp.exp().clamp(0.0, 1.0) as f32);
            segment
        })
        .collect::<Vec<_>>();

    for word in words {
        let mid = word.midpoint_sec();
        let target = segments
            .iter()
            .position(|s| mid >= s.start_sec && mid < s.end_sec)
            .or_else(|| {
                segments
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| distance(mid, a).total_cmp(&distance(mid, b)))
                    .map(|(index, _)| index)
            });
        if let Some(index) = target {
            segments[index].words.push(word);
        }
    }
    Ok(segments)
}

fn distance(t: f64, segment: &TranscriptSegment) -> f64 {
    if t < segment.start_sec {
        segment.start_sec - t
    } else {
        (t - segment.end_sec).max(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use vidx_core::testutil::{MockResponse, MockServer};

    fn options(base_url: &str) -> OpenAiAsrOptions {
        OpenAiAsrOptions {
            base_url: base_url.to_string(),
            model: "whisper-1".to_string(),
            api_key: Some("sk-test".to_string()),
            language: "ja".to_string(),
            glossary: vec!["Kubernetes".to_string()],
            word_timestamps: true,
            vad_enabled: false,
            hallucination_filter: true,
            timeout: Duration::from_secs(5),
        }
    }

    #[test]
    fn test_parse_verbose_json_assigns_words_to_segments_with_offset() {
        let body = json!({
            "text": "Open settings. Click save.",
            "segments": [
                {"start": 0.0, "end": 1.5, "text": " Open settings.", "avg_logprob": -0.1},
                {"start": 1.5, "end": 3.0, "text": " Click save."}
            ],
            "words": [
                {"word": "Open", "start": 0.0, "end": 0.5},
                {"word": "settings.", "start": 0.6, "end": 1.4},
                {"word": "Click", "start": 1.6, "end": 2.0},
                {"word": "save.", "start": 2.1, "end": 2.9}
            ]
        })
        .to_string();

        let segments = parse_verbose_json(&body, 100.0).unwrap();

        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].text, "Open settings.");
        assert_eq!(segments[0].start_sec, 100.0);
        assert_eq!(segments[0].words.len(), 2);
        assert_eq!(segments[1].words[1].word, "save.");
        assert!((segments[1].words[1].end_sec - 102.9).abs() < 1e-9);
        assert!(segments[0].confidence.unwrap() > 0.85);
    }

    #[test]
    fn test_parse_verbose_json_text_only_fallback() {
        let segments =
            parse_verbose_json(&json!({"text": "hello", "duration": 2.0}).to_string(), 5.0)
                .unwrap();
        assert_eq!(segments.len(), 1);
        assert_eq!((segments[0].start_sec, segments[0].end_sec), (5.0, 7.0));
    }

    #[tokio::test]
    async fn test_adapter_posts_multipart_verbose_json_request() {
        let server = MockServer::start(vec![MockResponse::json(
            200,
            json!({
                "text": "設定を開きます",
                "segments": [{"start": 0.0, "end": 1.0, "text": "設定を開きます"}],
                "words": [{"word": "設定", "start": 0.0, "end": 0.4}]
            }),
        )])
        .await;
        let dir = tempfile::tempdir().unwrap();
        let wav = dir.path().join("a.wav");
        std::fs::write(&wav, encode_wav_16k(&vec![0.1; 16_000]).unwrap()).unwrap();
        let adapter =
            OpenAiCompatibleAsrAdapter::new(options(&format!("{}/v1", server.base_url))).unwrap();

        let timeline = adapter.transcribe(&wav).await.unwrap();

        assert_eq!(timeline.segments.len(), 1);
        assert_eq!(timeline.segments[0].words[0].word, "設定");
        let request = &server.requests()[0];
        assert_eq!(request.path, "/v1/audio/transcriptions");
        assert_eq!(request.header("authorization"), Some("Bearer sk-test"));
        let body = String::from_utf8_lossy(&request.body);
        assert!(body.contains("verbose_json"));
        assert!(body.contains("name=\"timestamp_granularities[]\"\r\n\r\nword"));
        assert!(body.contains("name=\"language\"\r\n\r\nja"));
        assert!(body.contains("name=\"prompt\"\r\n\r\nKubernetes"));
    }

    #[tokio::test]
    async fn test_adapter_surfaces_api_errors() {
        let server =
            MockServer::start(vec![MockResponse::json(401, json!({"error": "bad key"}))]).await;
        let dir = tempfile::tempdir().unwrap();
        let wav = dir.path().join("a.wav");
        std::fs::write(&wav, encode_wav_16k(&vec![0.1; 16_000]).unwrap()).unwrap();
        let adapter = OpenAiCompatibleAsrAdapter::new(options(&server.base_url)).unwrap();

        let err = adapter.transcribe(&wav).await.unwrap_err();

        assert!(err.to_string().contains("401"));
    }

    #[tokio::test]
    async fn test_adapter_does_not_follow_redirects_with_key_or_audio() {
        for status in [302, 307] {
            let target =
                MockServer::start(vec![MockResponse::json(200, json!({"text": "x"}))]).await;
            let origin = MockServer::start(vec![MockResponse::redirect(
                status,
                format!("{}/collect", target.base_url),
            )])
            .await;
            let dir = tempfile::tempdir().unwrap();
            let wav = dir.path().join("a.wav");
            std::fs::write(&wav, encode_wav_16k(&vec![0.1; 16_000]).unwrap()).unwrap();
            let adapter = OpenAiCompatibleAsrAdapter::new(options(&origin.base_url)).unwrap();

            let error = adapter.transcribe(&wav).await.unwrap_err();

            assert!(error.to_string().contains(&status.to_string()), "{error}");
            assert_eq!(
                origin.requests()[0].header("authorization"),
                Some("Bearer sk-test")
            );
            assert!(target.requests().is_empty());
        }
    }

    #[test]
    fn test_split_evenly_covers_duration() {
        let windows = split_evenly(1300.0, 600.0);
        assert_eq!(windows.len(), 3);
        assert_eq!(windows[2].end_sec, 1300.0);
    }
}
