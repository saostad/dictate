//! BuzzASR: Whisper-large-v3 fine-tuned for one language (English or Persian).
//!
//! BuzzASR replaces Whisper's tokenizer, which moves the special tokens away
//! from the ids whisper.cpp hard-codes, so these models run through ONNX
//! Runtime instead (`scripts/export-buzzasr-onnx.py` writes the graphs):
//!
//! - the encoder turns a 30 s Whisper log-mel window into every decoder
//!   layer's cross-attention keys and values, computed once per window;
//! - the decoder runs greedily from `<|startoftranscript|> <|lang|>
//!   <|transcribe|> <|notimestamps|>` with a growing self-attention cache,
//!   applying the model card's repetition penalty and no-repeat n-gram rule.
//!
//! Whisper fine-tunes invent text for silence and noise (and BuzzASR's
//! no-speech token no longer fires), so each window is decoded only when the
//! Silero voice detector hears speech in it, at the same threshold Pauses
//! uses to start a segment.
//!
//! Prompt ids, EOS, decode rules and feature settings come from the export's
//! `dictate.json`. Audio longer than one window is cut at quiet points (the
//! Cohere chunker) and the pieces joined. No word timestamps, so Pauses
//! decodes each segment alone, like Whisper Tiny and the Cohere models.

use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;
use std::path::Path;

use anyhow::{Context, bail};
use parakeet_rs::ort::session::Session;
use parakeet_rs::ort::value::{DynValue, Tensor};
use realfft::RealFftPlanner;

use crate::fluid::NpyF32;
use crate::segment::Scorer;

/// The model settings in `dictate.json`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Meta {
    pub(crate) prompt_ids: Vec<i64>,
    pub(crate) eos_token_id: u32,
    pub(crate) max_new_tokens: usize,
    pub(crate) repetition_penalty: f32,
    pub(crate) no_repeat_ngram_size: usize,
    pub(crate) suppress_tokens: Vec<u32>,
    pub(crate) begin_suppress_tokens: Vec<u32>,
    pub(crate) sampling_rate: usize,
    pub(crate) n_fft: usize,
    pub(crate) hop_length: usize,
    pub(crate) num_mel_bins: usize,
    pub(crate) chunk_length_s: f64,
    pub(crate) overlap_chunk_second: f64,
    pub(crate) min_energy_window_samples: usize,
    /// Least voiced audio (milliseconds of detector frames at or above the
    /// Pauses speech threshold) a window needs before it is decoded.
    pub(crate) min_speech_ms: usize,
    pub(crate) decoder_layers: usize,
    pub(crate) d_model: usize,
}

/// Whisper's decoder has 448 learned positions, the prompt included.
const MAX_DECODER_POSITIONS: usize = 448;

impl Meta {
    fn load(path: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("Could not read {}", path.display()))?;
        Self::from_json(&text)
            .with_context(|| format!("Could not parse model settings {}", path.display()))
    }

    pub(crate) fn from_json(text: &str) -> anyhow::Result<Self> {
        let value: serde_json::Value =
            serde_json::from_str(text).context("invalid JSON in dictate.json")?;
        let field = |key: &str| -> anyhow::Result<&serde_json::Value> {
            value
                .get(key)
                .ok_or_else(|| anyhow::anyhow!("dictate.json is missing \"{key}\""))
        };
        let count = |key: &str| -> anyhow::Result<usize> {
            let number = field(key)?.as_u64().ok_or_else(|| {
                anyhow::anyhow!("dictate.json \"{key}\" must be a non-negative integer")
            })?;
            anyhow::ensure!(number > 0, "dictate.json \"{key}\" must be greater than 0");
            Ok(number as usize)
        };
        let number = |key: &str| -> anyhow::Result<f64> {
            field(key)?
                .as_f64()
                .ok_or_else(|| anyhow::anyhow!("dictate.json \"{key}\" must be a number"))
        };
        let ids = |key: &str| -> anyhow::Result<Vec<u32>> {
            field(key)?
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("dictate.json \"{key}\" must be a list"))?
                .iter()
                .map(|id| {
                    id.as_u64()
                        .and_then(|id| u32::try_from(id).ok())
                        .ok_or_else(|| {
                            anyhow::anyhow!("dictate.json \"{key}\" must hold token ids")
                        })
                })
                .collect()
        };
        let prompt_ids: Vec<i64> = ids("prompt_ids")?.into_iter().map(i64::from).collect();
        anyhow::ensure!(
            !prompt_ids.is_empty(),
            "dictate.json \"prompt_ids\" must not be empty"
        );
        let no_repeat_ngram_size = field("no_repeat_ngram_size")?.as_u64().ok_or_else(|| {
            anyhow::anyhow!("dictate.json \"no_repeat_ngram_size\" must be a non-negative integer")
        })? as usize;
        let meta = Self {
            eos_token_id: field("eos_token_id")?
                .as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .ok_or_else(|| {
                    anyhow::anyhow!("dictate.json \"eos_token_id\" must be a token id")
                })?,
            max_new_tokens: count("max_new_tokens")?,
            repetition_penalty: number("repetition_penalty")? as f32,
            no_repeat_ngram_size,
            suppress_tokens: ids("suppress_tokens")?,
            begin_suppress_tokens: ids("begin_suppress_tokens")?,
            sampling_rate: count("sampling_rate")?,
            n_fft: count("n_fft")?,
            hop_length: count("hop_length")?,
            num_mel_bins: count("num_mel_bins")?,
            chunk_length_s: number("chunk_length_s")?,
            overlap_chunk_second: number("overlap_chunk_second")?,
            min_energy_window_samples: count("min_energy_window_samples")?,
            min_speech_ms: count("min_speech_ms")?,
            decoder_layers: count("decoder_layers")?,
            d_model: count("d_model")?,
            prompt_ids,
        };
        anyhow::ensure!(
            meta.repetition_penalty > 0.0,
            "dictate.json \"repetition_penalty\" must be greater than 0"
        );
        anyhow::ensure!(
            meta.prompt_ids.len() + meta.max_new_tokens <= MAX_DECODER_POSITIONS,
            "dictate.json prompt_ids plus max_new_tokens exceed Whisper's {MAX_DECODER_POSITIONS} decoder positions"
        );
        anyhow::ensure!(
            meta.chunk_length_s > meta.overlap_chunk_second && meta.overlap_chunk_second >= 0.0,
            "dictate.json needs chunk_length_s > overlap_chunk_second >= 0"
        );
        Ok(meta)
    }

    /// Samples in one encoder window (30 s).
    fn window_samples(&self) -> usize {
        (self.chunk_length_s * self.sampling_rate as f64).round() as usize
    }
}

/// Whisper's byte-level BPE tokenizer from `tokenizer.json`, decode side
/// only: each vocabulary character stands for one byte (GPT-2's
/// `bytes_to_unicode` table), added tokens (specials and timestamps) are
/// skipped and the result is trimmed.
pub(crate) struct Tokenizer {
    pieces: HashMap<u32, Vec<u8>>,
    skip: HashSet<u32>,
}

impl Tokenizer {
    fn load(path: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("Could not read {}", path.display()))?;
        Self::from_json(&text)
            .with_context(|| format!("Could not parse tokenizer {}", path.display()))
    }

    pub(crate) fn from_json(text: &str) -> anyhow::Result<Self> {
        let value: serde_json::Value =
            serde_json::from_str(text).context("invalid JSON in tokenizer.json")?;
        let vocab = value
            .get("model")
            .and_then(|model| model.get("vocab"))
            .and_then(serde_json::Value::as_object)
            .ok_or_else(|| anyhow::anyhow!("tokenizer.json has no model.vocab"))?;
        let bytes = unicode_to_bytes();
        let mut pieces = HashMap::with_capacity(vocab.len());
        for (piece, id) in vocab {
            let Some(id) = id.as_u64().and_then(|id| u32::try_from(id).ok()) else {
                continue;
            };
            let decoded = piece
                .chars()
                .map(|ch| bytes.get(&ch).copied())
                .collect::<Option<Vec<u8>>>()
                .ok_or_else(|| anyhow::anyhow!("token {id} is not byte-level BPE: {piece:?}"))?;
            pieces.insert(id, decoded);
        }
        let skip = value
            .get("added_tokens")
            .and_then(serde_json::Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|token| token.get("id").and_then(serde_json::Value::as_u64))
            .filter_map(|id| u32::try_from(id).ok())
            .collect();
        Ok(Self { pieces, skip })
    }

    /// Decode generated token ids (prompt excluded) to trimmed text.
    pub(crate) fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for id in ids {
            if self.skip.contains(id) {
                continue;
            }
            if let Some(piece) = self.pieces.get(id) {
                bytes.extend_from_slice(piece);
            }
        }
        String::from_utf8_lossy(&bytes).trim().to_string()
    }
}

/// The inverse of GPT-2's `bytes_to_unicode`: printable Latin-1 bytes map to
/// themselves, the other 68 bytes to U+0100 onwards, in byte order.
fn unicode_to_bytes() -> HashMap<char, u8> {
    let printable = |byte: u8| matches!(byte, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
    let mut map = HashMap::with_capacity(256);
    let mut extra = 0u32;
    for byte in 0..=255u8 {
        let ch = if printable(byte) {
            char::from(byte)
        } else {
            extra += 1;
            char::from_u32(255 + extra).expect("U+0100..U+0143 are valid chars")
        };
        map.insert(ch, byte);
    }
    map
}

/// Whisper log-mel features for one window: the audio is zero-padded (or
/// cut) to `window` samples, framed with a centered periodic Hann window
/// (reflect padding), turned into a power spectrum, mel-filtered, then
/// `log10`, clamped to 8 below the maximum and scaled as `(x + 4) / 4`.
/// Returns `[num_mel_bins, frames]` row-major, matching the encoder input.
pub(crate) fn log_mel(
    samples: &[f32],
    meta: &Meta,
    window: usize,
    filters: &NpyF32,
) -> anyhow::Result<(Vec<f32>, usize)> {
    let n_fft = meta.n_fft;
    let bins = n_fft / 2 + 1;
    let mels = meta.num_mel_bins;
    if filters.shape != [mels, bins] {
        bail!(
            "mel filters have shape {:?}, expected [{mels}, {bins}]",
            filters.shape
        );
    }
    let mut audio = samples[..samples.len().min(window)].to_vec();
    audio.resize(window, 0.0);
    let pad = n_fft / 2;
    if audio.len() <= pad {
        bail!("audio window is shorter than one FFT frame");
    }
    // numpy "reflect": the edge sample is not repeated.
    let mut padded = Vec::with_capacity(audio.len() + 2 * pad);
    padded.extend((1..=pad).rev().map(|index| audio[index]));
    padded.extend_from_slice(&audio);
    padded.extend((1..=pad).map(|index| audio[audio.len() - 1 - index]));
    // Whisper drops the last STFT frame.
    let frames = audio.len() / meta.hop_length;
    let hann: Vec<f64> = (0..n_fft)
        .map(|index| 0.5 - 0.5 * (2.0 * PI * index as f64 / n_fft as f64).cos())
        .collect();
    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(n_fft);
    let mut input = r2c.make_input_vec();
    let mut output = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();
    let mut power = vec![0.0f64; bins];
    let mut mel = vec![0.0f32; mels * frames];
    let mut max = f32::NEG_INFINITY;
    for frame in 0..frames {
        let offset = frame * meta.hop_length;
        for (index, sample) in padded[offset..offset + n_fft].iter().enumerate() {
            input[index] = f64::from(*sample) * hann[index];
        }
        r2c.process_with_scratch(&mut input, &mut output, &mut scratch)?;
        for (bin, value) in output.iter().enumerate() {
            power[bin] = value.re * value.re + value.im * value.im;
        }
        for mel_index in 0..mels {
            let filter = &filters.data[mel_index * bins..(mel_index + 1) * bins];
            let energy: f64 = filter
                .iter()
                .zip(&power)
                .map(|(weight, value)| f64::from(*weight) * value)
                .sum();
            let log = energy.max(1e-10).log10() as f32;
            max = max.max(log);
            mel[mel_index * frames + frame] = log;
        }
    }
    let floor = max - 8.0;
    for value in &mut mel {
        *value = (value.max(floor) + 4.0) / 4.0;
    }
    Ok((mel, frames))
}

/// Adjust the next-token logits like the model card's `generate` call:
/// repetition penalty over every id so far (prompt included), no-repeat
/// n-gram ban, suppressed tokens, and the first-step suppressions.
pub(crate) fn apply_rules(logits: &mut [f32], ids: &[i64], step: usize, meta: &Meta) {
    let mut seen = HashSet::new();
    for id in ids {
        let index = *id as usize;
        if index < logits.len() && seen.insert(index) {
            let value = logits[index];
            logits[index] = if value > 0.0 {
                value / meta.repetition_penalty
            } else {
                value * meta.repetition_penalty
            };
        }
    }
    let n = meta.no_repeat_ngram_size;
    if n > 0 && ids.len() + 1 >= n {
        let prefix = &ids[ids.len() + 1 - n..];
        // Every n-gram already in `ids` whose first n-1 ids equal the last
        // n-1 ids bans its final id.
        for start in 0..(ids.len() + 1).saturating_sub(n) {
            if &ids[start..start + n - 1] == prefix {
                let banned = ids[start + n - 1] as usize;
                if banned < logits.len() {
                    logits[banned] = f32::NEG_INFINITY;
                }
            }
        }
    }
    let mut suppress = |token: u32| {
        if let Some(value) = logits.get_mut(token as usize) {
            *value = f32::NEG_INFINITY;
        }
    };
    meta.suppress_tokens.iter().copied().for_each(&mut suppress);
    if step == 0 {
        meta.begin_suppress_tokens
            .iter()
            .copied()
            .for_each(suppress);
    }
}

/// True when at least `min_frames` detector frames of `samples` (16 kHz,
/// whole 512-sample frames) score at or above the Pauses speech threshold.
pub(crate) fn has_speech<S: Scorer>(
    scorer: &mut S,
    samples: &[f32],
    min_frames: usize,
) -> anyhow::Result<bool> {
    let mut voiced = 0;
    let (frames, _partial) = samples.as_chunks::<{ crate::vad::FRAME_LEN }>();
    for frame in frames {
        if scorer.prob(frame)? >= crate::segment::SPEECH_START_PROB {
            voiced += 1;
            if voiced >= min_frames {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Detector frames needed for `min_speech_ms` (at least one).
fn min_voiced_frames(meta: &Meta) -> usize {
    let frame_ms = crate::vad::FRAME_LEN * 1000 / meta.sampling_rate;
    meta.min_speech_ms.div_ceil(frame_ms).max(1)
}

/// One BuzzASR model: encoder and decoder sessions plus tokenizer, mel
/// filters, settings and the voice detector that gates each window.
pub struct BuzzModel {
    meta: Meta,
    filters: NpyF32,
    tokenizer: Tokenizer,
    encoder: Session,
    decoder: Session,
    vad: crate::vad::Vad,
}

impl BuzzModel {
    /// Load the model from `dir` with `threads` intra-op threads per graph.
    pub(crate) fn load_with_threads(dir: &Path, threads: usize) -> anyhow::Result<Self> {
        let meta = Meta::load(&dir.join("dictate.json"))?;
        let filters = NpyF32::load(&dir.join("mel_filters.npy"))?;
        let bins = meta.n_fft / 2 + 1;
        if filters.shape != [meta.num_mel_bins, bins] {
            bail!(
                "mel_filters.npy has shape {:?}, expected [{}, {bins}]",
                filters.shape,
                meta.num_mel_bins
            );
        }
        let tokenizer = Tokenizer::load(&dir.join("tokenizer.json"))?;
        let env = crate::asr::shared_environment()?;
        let encoder = crate::fluid::open_session(&env, &dir.join("encoder_int8.onnx"), threads)?;
        let decoder = crate::fluid::open_session(&env, &dir.join("decoder_int8.onnx"), threads)?;
        let vad = crate::vad::Vad::load_default()
            .context("BuzzASR needs the voice detector to skip silent audio")?;
        Ok(Self {
            meta,
            filters,
            tokenizer,
            encoder,
            decoder,
            vad,
        })
    }

    /// Transcribe 16 kHz mono audio. Very short audio yields `""`; audio
    /// longer than one window is cut at quiet points and the pieces joined
    /// with spaces.
    pub fn transcribe(&mut self, samples: &[f32]) -> anyhow::Result<String> {
        if samples.len() < self.meta.hop_length * 2 {
            return Ok(String::new());
        }
        let ranges = crate::cohere::split_at_quiet_points(
            samples,
            self.meta.sampling_rate,
            self.meta.chunk_length_s,
            self.meta.overlap_chunk_second,
            self.meta.min_energy_window_samples,
        );
        let mut parts = Vec::new();
        for (start, end) in ranges {
            let text = self.transcribe_window(&samples[start..end])?;
            if !text.is_empty() {
                parts.push(text);
            }
        }
        Ok(parts.join(" "))
    }

    fn transcribe_window(&mut self, samples: &[f32]) -> anyhow::Result<String> {
        if samples.len() < self.meta.hop_length * 2 {
            return Ok(String::new());
        }
        self.vad.reset();
        if !has_speech(&mut self.vad, samples, min_voiced_frames(&self.meta))? {
            return Ok(String::new());
        }
        let window = self.meta.window_samples();
        let (mel, frames) = log_mel(samples, &self.meta, window, &self.filters)?;
        let mut outputs = self.encoder.run(parakeet_rs::ort::inputs![
            "mel" => Tensor::from_array(([1usize, self.meta.num_mel_bins, frames], mel))?,
        ])?;
        let cross_k = outputs
            .remove("cross_k")
            .context("encoder returned no cross_k")?;
        let cross_v = outputs
            .remove("cross_v")
            .context("encoder returned no cross_v")?;
        drop(outputs);
        let generated = self.greedy_decode(&cross_k, &cross_v)?;
        Ok(self.tokenizer.decode(&generated))
    }

    /// Greedy decoding with a self-attention cache: the prompt goes in as one
    /// step, then one token per step until EOS or the position budget.
    fn greedy_decode(
        &mut self,
        cross_k: &DynValue,
        cross_v: &DynValue,
    ) -> anyhow::Result<Vec<u32>> {
        let meta = &self.meta;
        let empty = || {
            Tensor::<f32>::from_array((
                [meta.decoder_layers, 1usize, 0usize, meta.d_model],
                Vec::<f32>::new(),
            ))
            .map(|tensor| tensor.into_dyn())
        };
        let mut self_k: DynValue = empty()?;
        let mut self_v: DynValue = empty()?;
        let mut ids = meta.prompt_ids.clone();
        let mut feed = ids.clone();
        let mut generated = Vec::new();
        for step in 0..meta.max_new_tokens {
            let mut outputs = self.decoder.run(parakeet_rs::ort::inputs![
                "tokens" => Tensor::from_array(([1usize, feed.len()], feed))?,
                "self_k" => self_k,
                "self_v" => self_v,
                "cross_k" => cross_k,
                "cross_v" => cross_v,
            ])?;
            let mut logits = {
                let (shape, logits) = outputs["logits"]
                    .try_extract_tensor::<f32>()
                    .context("decoder returned no logits")?;
                let vocab = *shape.as_ref().last().unwrap_or(&0) as usize;
                if shape.as_ref().len() != 2 || vocab == 0 || logits.len() != vocab {
                    bail!("decoder returned logits of shape {shape:?}, expected [1, V]");
                }
                logits.to_vec()
            };
            self_k = outputs
                .remove("new_self_k")
                .context("decoder returned no new_self_k")?;
            self_v = outputs
                .remove("new_self_v")
                .context("decoder returned no new_self_v")?;
            drop(outputs);
            apply_rules(&mut logits, &ids, step, meta);
            let next = crate::cohere::argmax(&logits) as u32;
            if next == meta.eos_token_id {
                return Ok(generated);
            }
            generated.push(next);
            ids.push(i64::from(next));
            feed = vec![i64::from(next)];
        }
        eprintln!(
            "warning: BuzzASR decoder hit its {}-token budget without an end-of-text token; the text may be cut short",
            meta.max_new_tokens
        );
        Ok(generated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const META: &str = r#"{
        "layout": 1,
        "source_model": "BuzzASR/persian",
        "language": "fa",
        "prompt_ids": [51866, 51908, 51968, 51972],
        "eos_token_id": 51865,
        "max_new_tokens": 444,
        "repetition_penalty": 1.2,
        "no_repeat_ngram_size": 3,
        "suppress_tokens": [],
        "begin_suppress_tokens": [220, 50257],
        "sampling_rate": 16000,
        "n_fft": 400,
        "hop_length": 160,
        "num_mel_bins": 128,
        "chunk_length_s": 30,
        "overlap_chunk_second": 5,
        "min_energy_window_samples": 1600,
        "min_speech_ms": 100,
        "decoder_layers": 32,
        "d_model": 1280
    }"#;

    fn meta() -> Meta {
        Meta::from_json(META).unwrap()
    }

    #[test]
    fn parses_dictate_json() {
        let meta = meta();
        assert_eq!(meta.prompt_ids, vec![51866, 51908, 51968, 51972]);
        assert_eq!(meta.eos_token_id, 51865);
        assert_eq!(meta.begin_suppress_tokens, vec![220, 50257]);
        assert_eq!(meta.window_samples(), 480_000);
        assert_eq!(meta.no_repeat_ngram_size, 3);
    }

    #[test]
    fn rejects_bad_dictate_json() {
        for (from, to) in [
            ("\"max_new_tokens\": 444", "\"max_new_tokens\": 445"),
            ("\"max_new_tokens\": 444", "\"max_new_tokens\": 0"),
            ("[51866, 51908, 51968, 51972]", "[]"),
            ("\"repetition_penalty\": 1.2", "\"repetition_penalty\": 0"),
            (
                "\"overlap_chunk_second\": 5",
                "\"overlap_chunk_second\": 30",
            ),
            ("[220, 50257]", "[-1]"),
        ] {
            let broken = META.replace(from, to);
            assert_ne!(broken, META, "fixture did not contain {from}");
            assert!(Meta::from_json(&broken).is_err(), "accepted {to}");
        }
        assert!(Meta::from_json("{}").is_err());
    }

    #[test]
    fn byte_table_matches_gpt2() {
        let table = unicode_to_bytes();
        assert_eq!(table.len(), 256);
        assert_eq!(table[&'Ġ'], b' ');
        assert_eq!(table[&'Ċ'], b'\n');
        assert_eq!(table[&'A'], b'A');
        assert_eq!(table[&'\u{0100}'], 0);
        assert_eq!(table[&'\u{0143}'], 0xAD);
    }

    #[test]
    fn tokenizer_decodes_byte_level_pieces_and_skips_added_tokens() {
        // "سلام" is D8 B3 D9 84 D8 A7 D9 85; byte-level BPE spells each byte
        // with one character: D8 -> Ø, B3 -> ³, D9 -> Ù, 84 -> Ħ (U+0126),
        // A7 -> §, 85 -> ħ (U+0127).
        let json = r#"{
            "model": {"vocab": {"ĠØ³Ù": 10, "ĦØ§": 11, "Ùħ": 12, "Ġworld": 13, "!": 14}},
            "added_tokens": [
                {"id": 51865, "content": "<|endoftext|>", "special": true},
                {"id": 51973, "content": "<|0.00|>", "special": false}
            ]
        }"#;
        let tokenizer = Tokenizer::from_json(json).unwrap();
        assert_eq!(tokenizer.decode(&[10, 11, 12, 51865]), "سلام");
        assert_eq!(tokenizer.decode(&[51973, 13, 14]), "world!");
        assert_eq!(tokenizer.decode(&[]), "");
    }

    #[test]
    fn repetition_penalty_and_ngram_ban_follow_transformers() {
        let mut meta = meta();
        meta.begin_suppress_tokens = vec![0];
        meta.suppress_tokens = vec![5];
        let mut logits = vec![1.0, 2.0, -2.0, 3.0, 4.0, 5.0, 6.0];
        // ... 3 4 1 3 4 -> "3 4" was followed by 1 before, so 1 is banned.
        let ids = [3, 4, 1, 3, 4, 2];
        apply_rules(&mut logits, &ids[..5], 1, &meta);
        assert_eq!(logits[1], f32::NEG_INFINITY);
        assert!((logits[3] - 2.5).abs() < 1e-6);
        assert!((logits[4] - 4.0 / 1.2).abs() < 1e-6);
        assert_eq!(logits[5], f32::NEG_INFINITY);
        assert_eq!(logits[0], 1.0, "begin suppression applies only at step 0");
        let mut logits = vec![1.0, 2.0, -2.0];
        apply_rules(&mut logits, &[2], 0, &meta);
        assert!((logits[2] - -2.4).abs() < 1e-6);
        assert_eq!(logits[0], f32::NEG_INFINITY);
    }

    /// Scores frames by their first sample, so tests script the detector.
    struct FirstSample;

    impl Scorer for FirstSample {
        fn prob(&mut self, frame: &[f32]) -> anyhow::Result<f32> {
            Ok(frame[0])
        }
    }

    #[test]
    fn speech_gate_needs_enough_voiced_frames() {
        let meta = meta();
        // 100 ms at 32 ms per frame needs 4 voiced frames.
        assert_eq!(min_voiced_frames(&meta), 4);
        let frames = |probs: &[f32]| -> Vec<f32> {
            probs
                .iter()
                .flat_map(|prob| std::iter::repeat_n(*prob, crate::vad::FRAME_LEN))
                .collect()
        };
        let silence = frames(&[0.1; 20]);
        assert!(!has_speech(&mut FirstSample, &silence, 4).unwrap());
        // Three voiced frames (one below the 0.5 threshold) are not enough.
        let blip = frames(&[0.1, 0.9, 0.49, 0.8, 0.6, 0.1]);
        assert!(!has_speech(&mut FirstSample, &blip, 4).unwrap());
        // Voiced frames need not be consecutive.
        let speech = frames(&[0.9, 0.1, 0.5, 0.7, 0.1, 0.95]);
        assert!(has_speech(&mut FirstSample, &speech, 4).unwrap());
        // A trailing partial frame is not scored.
        assert!(!has_speech(&mut FirstSample, &[0.9; 511], 1).unwrap());
    }

    #[test]
    fn log_mel_has_whisper_shape_and_range() {
        let meta = meta();
        let bins = meta.n_fft / 2 + 1;
        // A flat filter bank keeps the test independent of the shipped file.
        let filters = NpyF32 {
            shape: vec![meta.num_mel_bins, bins],
            data: vec![1.0 / bins as f32; meta.num_mel_bins * bins],
        };
        let samples: Vec<f32> = (0..16_000)
            .map(|index| (index as f32 * 440.0 * 2.0 * std::f32::consts::PI / 16_000.0).sin() * 0.5)
            .collect();
        let (mel, frames) = log_mel(&samples, &meta, meta.window_samples(), &filters).unwrap();
        assert_eq!(frames, 3000);
        assert_eq!(mel.len(), 128 * 3000);
        let max = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let min = mel.iter().copied().fold(f32::INFINITY, f32::min);
        assert!(
            max - min <= 2.0 + 1e-5,
            "clamped to 8 log10 units (2 after scaling)"
        );
        // The padded silence sits at the floor.
        assert!((mel[2999] - min).abs() < 1e-6);
    }
}
