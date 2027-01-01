//! WAV loading into mono 16 kHz `f32` PCM, the input format whisper.cpp expects.

use std::io::Cursor;
use std::path::Path;

use vidx_core::VidxError;

/// Sample rate required by Whisper models.
pub const WHISPER_SAMPLE_RATE: u32 = 16_000;

/// Read a WAV file as mono `f32` samples at 16 kHz (downmixing/resampling if needed).
pub fn read_wav_mono_16k(path: &Path) -> Result<Vec<f32>, VidxError> {
    let reader = hound::WavReader::open(path)
        .map_err(|e| VidxError::Asr(format!("failed to open WAV {}: {e}", path.display())))?;
    decode(reader)
}

fn decode<R: std::io::Read>(reader: hound::WavReader<R>) -> Result<Vec<f32>, VidxError> {
    let spec = reader.spec();
    let channels = spec.channels.max(1) as usize;
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .into_samples::<f32>()
            .collect::<Result<_, _>>()
            .map_err(wav_err)?,
        hound::SampleFormat::Int => {
            let scale = (1i64 << (spec.bits_per_sample.clamp(1, 32) - 1)) as f32;
            reader
                .into_samples::<i32>()
                .map(|s| s.map(|v| v as f32 / scale))
                .collect::<Result<_, _>>()
                .map_err(wav_err)?
        }
    };

    let mono = if channels == 1 {
        interleaved
    } else {
        interleaved
            .chunks(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect()
    };
    Ok(resample_linear(
        &mono,
        spec.sample_rate,
        WHISPER_SAMPLE_RATE,
    ))
}

fn wav_err(e: hound::Error) -> VidxError {
    VidxError::Asr(format!("failed to decode WAV samples: {e}"))
}

/// Linear-interpolation resampler; adequate for speech recognition input.
pub fn resample_linear(samples: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if from_rate == to_rate || samples.is_empty() || from_rate == 0 {
        return samples.to_vec();
    }
    let ratio = from_rate as f64 / to_rate as f64;
    let out_len = ((samples.len() as f64) / ratio).floor() as usize;
    (0..out_len)
        .map(|i| {
            let pos = i as f64 * ratio;
            let idx = pos.floor() as usize;
            let frac = (pos - idx as f64) as f32;
            let a = samples[idx.min(samples.len() - 1)];
            let b = samples[(idx + 1).min(samples.len() - 1)];
            a + (b - a) * frac
        })
        .collect()
}

/// Encode mono 16 kHz `f32` samples as a 16-bit PCM WAV byte buffer.
pub fn encode_wav_16k(samples: &[f32]) -> Result<Vec<u8>, VidxError> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: WHISPER_SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cursor = Cursor::new(Vec::with_capacity(samples.len() * 2 + 44));
    {
        let mut writer = hound::WavWriter::new(&mut cursor, spec)
            .map_err(|e| VidxError::Asr(format!("failed to start WAV encoding: {e}")))?;
        for &sample in samples {
            let value = (sample.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
            writer
                .write_sample(value)
                .map_err(|e| VidxError::Asr(format!("failed to encode WAV: {e}")))?;
        }
        writer
            .finalize()
            .map_err(|e| VidxError::Asr(format!("failed to finalize WAV: {e}")))?;
    }
    Ok(cursor.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_encode_then_read_roundtrip_mono_16k() {
        let samples = (0..1600)
            .map(|i| (i as f32 / 1600.0) - 0.5)
            .collect::<Vec<_>>();
        let bytes = encode_wav_16k(&samples).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.wav");
        std::fs::write(&path, bytes).unwrap();

        let decoded = read_wav_mono_16k(&path).unwrap();

        assert_eq!(decoded.len(), samples.len());
        assert!((decoded[800] - samples[800]).abs() < 1e-3);
    }

    #[test]
    fn test_stereo_48k_is_downmixed_and_resampled() {
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 48_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s.wav");
        let mut writer = hound::WavWriter::create(&path, spec).unwrap();
        for _ in 0..48_000 {
            writer.write_sample(i16::MAX / 2).unwrap();
            writer.write_sample(0i16).unwrap();
        }
        writer.finalize().unwrap();

        let decoded = read_wav_mono_16k(&path).unwrap();

        assert_eq!(decoded.len(), 16_000);
        assert!((decoded[100] - 0.25).abs() < 1e-2);
    }
}
