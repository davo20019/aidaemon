use std::path::{Path, PathBuf};

use async_trait::async_trait;

use crate::config::NodeSpeechConfig;

pub fn configured_synthesizer(
    config: &NodeSpeechConfig,
) -> anyhow::Result<std::sync::Arc<dyn NodeSpeechSynthesizer>> {
    if !config.enabled {
        return Ok(std::sync::Arc::new(DisabledSpeech));
    }
    anyhow::ensure!(
        config.provider == "macos_say",
        "unsupported Node speech provider"
    );
    Ok(std::sync::Arc::new(MacOsSaySpeech::new(config.clone())))
}

#[derive(Debug, Clone)]
pub struct SpeechArtifact {
    pub path: PathBuf,
    pub content_type: String,
    pub size_bytes: u64,
}

#[async_trait]
pub trait NodeSpeechSynthesizer: Send + Sync {
    /// Gets ready for the next [`Self::synthesize`] ahead of time (a
    /// provider that starts a process, say). Writes nothing but scratch
    /// files under `output_dir`.
    fn prewarm(&self, output_dir: &Path) {
        let _ = output_dir;
    }
    async fn synthesize(
        &self,
        text: &str,
        output_dir: &Path,
        max_bytes: usize,
    ) -> anyhow::Result<Option<SpeechArtifact>>;
}

pub struct DisabledSpeech;
#[async_trait]
impl NodeSpeechSynthesizer for DisabledSpeech {
    async fn synthesize(
        &self,
        _text: &str,
        _output_dir: &Path,
        _max_bytes: usize,
    ) -> anyhow::Result<Option<SpeechArtifact>> {
        Ok(None)
    }
}

/// macOS `say`, kept one process ahead.
///
/// Most of a reply's synthesis time is `say` starting and loading its voice
/// (about a second; the synthesis of two sentences takes ~150 ms), so a
/// spare process is started ahead of time and waits on stdin for the next
/// text. Its mono PCM is shaped for the Companion's small speaker in process
/// (the filters ffmpeg used to apply) and written as canonical stereo WAV.
pub struct MacOsSaySpeech {
    config: NodeSpeechConfig,
    spare: std::sync::Mutex<Option<SpareSay>>,
}

/// A started `say` waiting for its text on stdin; it writes `output`.
struct SpareSay {
    child: tokio::process::Child,
    output: PathBuf,
}

impl Drop for SpareSay {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
        let _ = std::fs::remove_file(&self.output);
    }
}

impl MacOsSaySpeech {
    pub fn new(config: NodeSpeechConfig) -> Self {
        Self {
            config,
            spare: std::sync::Mutex::new(None),
        }
    }

    fn start_say(&self, output_dir: &Path) -> anyhow::Result<SpareSay> {
        std::fs::create_dir_all(output_dir)?;
        let id = uuid::Uuid::new_v4().simple().to_string();
        let output = output_dir.join(format!("speech-{id}.say.wav"));
        let child = tokio::process::Command::new("/usr/bin/say")
            .arg("-v")
            .arg(&self.config.voice)
            .arg("--file-format=WAVE")
            .arg(format!(
                "--data-format=LEI16@{}",
                self.config.sample_rate_hz
            ))
            .arg("-o")
            .arg(&output)
            .arg("-f")
            .arg("-")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .kill_on_drop(true)
            .spawn()?;
        Ok(SpareSay { child, output })
    }

    /// The spare if it is still waiting, else a fresh process.
    fn take_say(&self, output_dir: &Path) -> anyhow::Result<SpareSay> {
        let spare = self
            .spare
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .take();
        if let Some(mut spare) = spare
            && matches!(spare.child.try_wait(), Ok(None))
        {
            return Ok(spare);
        }
        self.start_say(output_dir)
    }

    fn keep_spare(&self, output_dir: &Path) {
        if tokio::runtime::Handle::try_current().is_err() {
            return;
        }
        let mut slot = self
            .spare
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if slot.is_none() {
            match self.start_say(output_dir) {
                Ok(spare) => *slot = Some(spare),
                Err(error) => tracing::debug!(%error, "could not start a spare speech process"),
            }
        }
    }
}

#[async_trait]
impl NodeSpeechSynthesizer for MacOsSaySpeech {
    fn prewarm(&self, output_dir: &Path) {
        if cfg!(target_os = "macos") {
            self.keep_spare(output_dir);
        }
    }

    async fn synthesize(
        &self,
        text: &str,
        output_dir: &Path,
        max_bytes: usize,
    ) -> anyhow::Result<Option<SpeechArtifact>> {
        anyhow::ensure!(
            cfg!(target_os = "macos"),
            "macos_say speech provider requires macOS"
        );
        anyhow::ensure!(
            !text.trim().is_empty() && text.chars().count() <= 2_000,
            "speech text is outside the supported bounds"
        );
        tokio::fs::create_dir_all(output_dir).await?;
        let mut say = self.take_say(output_dir)?;
        let result = async {
            use tokio::io::AsyncWriteExt;
            let mut stdin = say
                .child
                .stdin
                .take()
                .ok_or_else(|| anyhow::anyhow!("speech process has no input"))?;
            stdin.write_all(text.as_bytes()).await?;
            drop(stdin);
            let status = tokio::time::timeout(
                std::time::Duration::from_secs(self.config.timeout_seconds),
                say.child.wait(),
            )
            .await
            .map_err(|_| timed_out("speech synthesis"))??;
            anyhow::ensure!(status.success(), "speech synthesis command failed");
            tokio::fs::read(&say.output)
                .await
                .map_err(anyhow::Error::from)
        }
        .await;
        drop(say);
        self.keep_spare(output_dir);
        let (sample_rate, mono) = parse_mono_pcm16_wav(&result?)?;
        let wav = speaker_stereo_wav(sample_rate, &mono);
        anyhow::ensure!(
            wav.len() <= max_bytes,
            "synthesized response audio exceeds the configured limit"
        );
        let id = uuid::Uuid::new_v4().simple().to_string();
        let path = output_dir.join(format!("response-{id}.wav"));
        tokio::fs::write(&path, &wav).await?;
        Ok(Some(SpeechArtifact {
            path,
            content_type: "audio/wav".to_string(),
            size_bytes: wav.len() as u64,
        }))
    }
}

/// Reads `say`'s mono 16-bit PCM WAV (it adds a padding chunk before `data`).
fn parse_mono_pcm16_wav(bytes: &[u8]) -> anyhow::Result<(u32, Vec<i16>)> {
    anyhow::ensure!(
        bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE",
        "speech output is not WAV"
    );
    let mut offset = 12;
    let mut format: Option<(u16, u16, u32, u16)> = None;
    while offset + 8 <= bytes.len() {
        let id = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into()?) as usize;
        let body = offset + 8;
        if id == b"fmt " {
            anyhow::ensure!(
                size >= 16 && body + 16 <= bytes.len(),
                "speech format chunk is short"
            );
            let field = |at: usize| u16::from_le_bytes([bytes[body + at], bytes[body + at + 1]]);
            let rate = u32::from_le_bytes(bytes[body + 4..body + 8].try_into()?);
            format = Some((field(0), field(2), rate, field(14)));
        } else if id == b"data" {
            let (tag, channels, rate, bits) =
                format.ok_or_else(|| anyhow::anyhow!("speech data precedes its format"))?;
            anyhow::ensure!(
                tag == 1 && channels == 1 && bits == 16 && (8_000..=48_000).contains(&rate),
                "speech output is not mono 16-bit PCM"
            );
            let end = body.saturating_add(size).min(bytes.len());
            let samples = bytes[body..end]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| i16::from_le_bytes(*pair))
                .collect::<Vec<_>>();
            anyhow::ensure!(!samples.is_empty(), "speech output is empty");
            return Ok((rate, samples));
        }
        offset = body.saturating_add(size + (size & 1));
    }
    anyhow::bail!("speech output has no data")
}

/// The Companion speaker's shaping, as ffmpeg applied it before
/// (`highpass=f=120,lowpass=f=9500,equalizer=f=2800:t=q:w=1:g=2`), then the
/// canonical 44-byte stereo WAV the Device plays.
fn speaker_stereo_wav(sample_rate: u32, mono: &[i16]) -> Vec<u8> {
    let rate = sample_rate as f64;
    let mut filters = vec![
        Biquad::high_pass(rate, 120.0, std::f64::consts::FRAC_1_SQRT_2),
        Biquad::peaking(rate, 2_800.0, 1.0, 2.0),
    ];
    if 9_500.0 < rate * 0.45 {
        filters.push(Biquad::low_pass(
            rate,
            9_500.0,
            std::f64::consts::FRAC_1_SQRT_2,
        ));
    }
    let data_bytes = mono.len() * 4;
    let mut wav = Vec::with_capacity(44 + data_bytes);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&((36 + data_bytes) as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&2_u16.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&(sample_rate * 4).to_le_bytes());
    wav.extend_from_slice(&4_u16.to_le_bytes());
    wav.extend_from_slice(&16_u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data_bytes as u32).to_le_bytes());
    for &sample in mono {
        let mut value = f64::from(sample);
        for filter in &mut filters {
            value = filter.process(value);
        }
        let shaped = value
            .round()
            .clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16;
        let bytes = shaped.to_le_bytes();
        wav.extend_from_slice(&bytes);
        wav.extend_from_slice(&bytes);
    }
    wav
}

/// A second-order section from the Audio EQ Cookbook (direct form I).
struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
    x: [f64; 2],
    y: [f64; 2],
}

impl Biquad {
    fn normalized(b: [f64; 3], a: [f64; 3]) -> Self {
        Self {
            b: [b[0] / a[0], b[1] / a[0], b[2] / a[0]],
            a: [a[1] / a[0], a[2] / a[0]],
            x: [0.0; 2],
            y: [0.0; 2],
        }
    }

    fn terms(rate: f64, frequency: f64, q: f64) -> (f64, f64) {
        let omega = 2.0 * std::f64::consts::PI * frequency / rate;
        (omega.cos(), omega.sin() / (2.0 * q))
    }

    fn high_pass(rate: f64, frequency: f64, q: f64) -> Self {
        let (cos, alpha) = Self::terms(rate, frequency, q);
        Self::normalized(
            [(1.0 + cos) / 2.0, -(1.0 + cos), (1.0 + cos) / 2.0],
            [1.0 + alpha, -2.0 * cos, 1.0 - alpha],
        )
    }

    fn low_pass(rate: f64, frequency: f64, q: f64) -> Self {
        let (cos, alpha) = Self::terms(rate, frequency, q);
        Self::normalized(
            [(1.0 - cos) / 2.0, 1.0 - cos, (1.0 - cos) / 2.0],
            [1.0 + alpha, -2.0 * cos, 1.0 - alpha],
        )
    }

    fn peaking(rate: f64, frequency: f64, q: f64, gain_db: f64) -> Self {
        let (cos, alpha) = Self::terms(rate, frequency, q);
        let amplitude = 10_f64.powf(gain_db / 40.0);
        Self::normalized(
            [1.0 + alpha * amplitude, -2.0 * cos, 1.0 - alpha * amplitude],
            [1.0 + alpha / amplitude, -2.0 * cos, 1.0 - alpha / amplitude],
        )
    }

    fn process(&mut self, input: f64) -> f64 {
        let output = self.b[0] * input + self.b[1] * self.x[0] + self.b[2] * self.x[1]
            - self.a[0] * self.y[0]
            - self.a[1] * self.y[1];
        self.x = [input, self.x[0]];
        self.y = [output, self.y[0]];
        output
    }
}

#[cfg(test)]
mod shaping_tests {
    use super::*;

    fn say_like_wav(rate: u32, samples: &[i16]) -> Vec<u8> {
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF\0\0\0\0WAVEfmt ");
        wav.extend_from_slice(&16_u32.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes());
        wav.extend_from_slice(&rate.to_le_bytes());
        wav.extend_from_slice(&(rate * 2).to_le_bytes());
        wav.extend_from_slice(&2_u16.to_le_bytes());
        wav.extend_from_slice(&16_u16.to_le_bytes());
        wav.extend_from_slice(b"FLLR");
        wav.extend_from_slice(&6_u32.to_le_bytes());
        wav.extend_from_slice(&[0; 6]);
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&((samples.len() * 2) as u32).to_le_bytes());
        for sample in samples {
            wav.extend_from_slice(&sample.to_le_bytes());
        }
        wav
    }

    fn tone(rate: u32, frequency: f64, count: usize) -> Vec<i16> {
        (0..count)
            .map(|index| {
                let phase = 2.0 * std::f64::consts::PI * frequency * index as f64 / rate as f64;
                (phase.sin() * 8_000.0) as i16
            })
            .collect()
    }

    fn rms(samples: impl Iterator<Item = i16>) -> f64 {
        let values: Vec<f64> = samples.map(f64::from).collect();
        (values.iter().map(|value| value * value).sum::<f64>() / values.len() as f64).sqrt()
    }

    #[test]
    fn say_output_with_a_padding_chunk_parses() {
        let (rate, samples) = parse_mono_pcm16_wav(&say_like_wav(22_050, &[1, -2, 3])).unwrap();
        assert_eq!((rate, samples), (22_050, vec![1, -2, 3]));
    }

    #[test]
    fn stereo_or_compressed_speech_output_is_refused() {
        let mut wav = say_like_wav(22_050, &[1, 2]);
        wav[22] = 2;
        assert!(parse_mono_pcm16_wav(&wav).is_err());
        assert!(parse_mono_pcm16_wav(b"RIFF\0\0\0\0WAVE").is_err());
    }

    #[test]
    fn shaped_audio_is_canonical_stereo_with_both_channels_equal() {
        let wav = speaker_stereo_wav(22_050, &tone(22_050, 1_000.0, 2_205));
        assert_eq!(&wav[..4], b"RIFF");
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 2);
        assert_eq!(wav.len(), 44 + 2_205 * 4);
        for frame in wav[44..].as_chunks::<4>().0 {
            assert_eq!(frame[..2], frame[2..]);
        }
    }

    #[test]
    fn the_speaker_filter_cuts_rumble_and_keeps_speech() {
        let left = |wav: &[u8]| {
            wav[44..]
                .as_chunks::<4>()
                .0
                .iter()
                .skip(4_410)
                .map(|frame| i16::from_le_bytes([frame[0], frame[1]]))
                .collect::<Vec<_>>()
        };
        let rumble =
            rms(left(&speaker_stereo_wav(22_050, &tone(22_050, 40.0, 22_050))).into_iter());
        let speech =
            rms(left(&speaker_stereo_wav(22_050, &tone(22_050, 1_000.0, 22_050))).into_iter());
        let input = rms(tone(22_050, 1_000.0, 22_050).into_iter());
        assert!(rumble < input * 0.2, "rumble {rumble} against {input}");
        assert!(
            (speech / input - 1.0).abs() < 0.15,
            "speech {speech} against {input}"
        );
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[tokio::test]
    async fn macos_say_produces_bounded_canonical_stereo_wav() {
        let directory = tempfile::tempdir().unwrap();
        let config = NodeSpeechConfig {
            enabled: true,
            ..NodeSpeechConfig::default()
        };
        let artifact = MacOsSaySpeech::new(config)
            .synthesize("Hi Bella.", directory.path(), 512 * 1024)
            .await
            .unwrap()
            .unwrap();
        let bytes = std::fs::read(&artifact.path).unwrap();
        assert_eq!(&bytes[..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        assert_eq!(&bytes[36..40], b"data");
        assert!(bytes.len() < 512 * 1024);
    }
}
/// A speech step that ran out of time, raised as a typed
/// [`aidaemon_tools::ToolTimedOut`] so it is retryable, not a failure.
fn timed_out(step: &str) -> anyhow::Error {
    aidaemon_tools::ToolTimedOut(format!("{step} timed out")).into()
}

#[cfg(test)]
mod timeout_tests {
    #[test]
    fn a_speech_timeout_is_typed() {
        assert!(aidaemon_tools::timed_out(&super::timed_out(
            "speech synthesis"
        )));
    }
}
