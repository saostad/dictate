//! Cohere Transcribe 2.0 Persian: the Persian (Farsi) Whole/Pauses models.
//!
//! Both sizes (2B and Nano) are encoder-decoder transformers exported to two
//! INT8 ONNX graphs. The encoder turns normalized log-mel features (the same
//! Parakeet-style front end Fluid uses, see [`crate::fluid::log_mel`]) into
//! hidden states; the decoder is run greedily from a fixed task prompt
//! (`<|startoftranscript|> <|pnc|> <|verbatim|> <|fa|>` and friends) until
//! the end-of-text token. Everything model-specific (prompt ids, EOS id,
//! feature settings, long-audio chunking and the decode budget) is read from
//! the model's `dictate.json`, written by the export script that produced the
//! graphs, so a new export needs no code change here.
//!
//! The decoder has no word timestamps, so like Whisper it reports streaming
//! pieces decoded on their own (disjoint) and never exposes word times.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, bail};
use parakeet_rs::ort::session::Session;
use parakeet_rs::ort::value::Tensor;

use crate::fluid::{MelSettings, NpyF32, log_mel};

/// The model settings in `dictate.json`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Meta {
    pub(crate) prompt_ids: Vec<i64>,
    pub(crate) eos_token_id: u32,
    pub(crate) max_new_tokens: usize,
    pub(crate) sampling_rate: usize,
    pub(crate) mel: MelSettings,
    pub(crate) max_audio_clip_s: f64,
    pub(crate) overlap_chunk_second: f64,
    pub(crate) min_energy_window_samples: usize,
    pub(crate) encoder_inputs: [String; 2],
    pub(crate) encoder_output: String,
    pub(crate) decoder_inputs: [String; 2],
    pub(crate) decoder_output: String,
}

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
        let seconds = |key: &str| -> anyhow::Result<f64> {
            field(key)?
                .as_f64()
                .ok_or_else(|| anyhow::anyhow!("dictate.json \"{key}\" must be a number"))
        };
        let names = |graph: &str| -> anyhow::Result<([String; 2], String)> {
            let io = field(graph)?;
            let inputs = io
                .get("inputs")
                .and_then(serde_json::Value::as_array)
                .and_then(|inputs| {
                    let [first, second] = inputs.as_slice() else {
                        return None;
                    };
                    Some([first.as_str()?.to_string(), second.as_str()?.to_string()])
                })
                .ok_or_else(|| {
                    anyhow::anyhow!("dictate.json \"{graph}.inputs\" must list two names")
                })?;
            let output = io
                .get("output")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| anyhow::anyhow!("dictate.json \"{graph}.output\" must be a name"))?
                .to_string();
            Ok((inputs, output))
        };
        let prompt_ids = field("prompt_ids")?
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("dictate.json \"prompt_ids\" must be a list"))?
            .iter()
            .map(|id| {
                id.as_i64().filter(|id| *id >= 0).ok_or_else(|| {
                    anyhow::anyhow!("dictate.json \"prompt_ids\" must hold token ids")
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        anyhow::ensure!(
            !prompt_ids.is_empty(),
            "dictate.json \"prompt_ids\" must not be empty"
        );
        let (encoder_inputs, encoder_output) = names("encoder")?;
        let (decoder_inputs, decoder_output) = names("decoder")?;
        let meta = Self {
            prompt_ids,
            eos_token_id: field("eos_token_id")?.as_u64().ok_or_else(|| {
                anyhow::anyhow!("dictate.json \"eos_token_id\" must be a token id")
            })? as u32,
            max_new_tokens: count("max_new_tokens")?,
            sampling_rate: count("sampling_rate")?,
            mel: MelSettings {
                n_fft: count("n_fft")?,
                hop_length: count("hop_length")?,
                win_length: count("win_length")?,
                preemphasis: field("preemphasis")?.as_f64().map(|value| value as f32),
                num_mel_bins: count("num_mel_bins")?,
            },
            max_audio_clip_s: seconds("max_audio_clip_s")?,
            overlap_chunk_second: seconds("overlap_chunk_second")?,
            min_energy_window_samples: count("min_energy_window_samples")?,
            encoder_inputs,
            encoder_output,
            decoder_inputs,
            decoder_output,
        };
        anyhow::ensure!(
            meta.max_audio_clip_s > meta.overlap_chunk_second && meta.overlap_chunk_second >= 0.0,
            "dictate.json needs max_audio_clip_s > overlap_chunk_second >= 0"
        );
        Ok(meta)
    }
}

/// The byte-fallback BPE tokenizer in `tokenizer.json`, decode side only:
/// `▁` becomes a space, `<0xNN>` pieces are raw UTF-8 bytes (Persian letters
/// outside the vocabulary arrive this way), special tokens are skipped and
/// the one leading space is stripped.
pub(crate) struct Tokenizer {
    pieces: HashMap<u32, Piece>,
    skip: HashSet<u32>,
}

enum Piece {
    Text(String),
    Byte(u8),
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
        let mut pieces = HashMap::with_capacity(vocab.len());
        for (piece, id) in vocab {
            if let Some(id) = id.as_u64() {
                pieces.insert(id as u32, parse_piece(piece));
            }
        }
        let mut skip = HashSet::new();
        for token in value
            .get("added_tokens")
            .and_then(serde_json::Value::as_array)
            .into_iter()
            .flatten()
        {
            let (Some(id), Some(content)) = (
                token.get("id").and_then(serde_json::Value::as_u64),
                token.get("content").and_then(serde_json::Value::as_str),
            ) else {
                continue;
            };
            pieces.insert(id as u32, Piece::Text(content.to_string()));
            if token
                .get("special")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false)
            {
                skip.insert(id as u32);
            }
        }
        Ok(Self { pieces, skip })
    }

    /// Decode generated token ids (prompt excluded) to text.
    pub(crate) fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for id in ids {
            if self.skip.contains(id) {
                continue;
            }
            match self.pieces.get(id) {
                Some(Piece::Text(text)) => {
                    bytes.extend_from_slice(text.replace('▁', " ").as_bytes())
                }
                Some(Piece::Byte(byte)) => bytes.push(*byte),
                None => {}
            }
        }
        let text = String::from_utf8_lossy(&bytes);
        text.strip_prefix(' ').unwrap_or(&text).to_string()
    }
}

/// `<0xNN>` byte-fallback pieces become bytes; anything else is text.
fn parse_piece(piece: &str) -> Piece {
    piece
        .strip_prefix("<0x")
        .and_then(|rest| rest.strip_suffix('>'))
        .filter(|hex| hex.len() == 2)
        .and_then(|hex| u8::from_str_radix(hex, 16).ok())
        .map_or_else(|| Piece::Text(piece.to_string()), Piece::Byte)
}

/// One Cohere Transcribe Persian model: encoder and decoder sessions plus the
/// tokenizer, mel filters and settings.
pub struct CohereModel {
    meta: Meta,
    filters: NpyF32,
    tokenizer: Tokenizer,
    encoder: Session,
    decoder: Session,
}

impl CohereModel {
    /// Load the model from `dir` with `threads` intra-op threads per graph.
    pub(crate) fn load_with_threads(dir: &Path, threads: usize) -> anyhow::Result<Self> {
        let meta = Meta::load(&dir.join("dictate.json"))?;
        let filters = NpyF32::load(&dir.join("mel_filters.npy"))?;
        let bins = meta.mel.n_fft / 2 + 1;
        if filters.shape != [meta.mel.num_mel_bins, bins] {
            bail!(
                "mel_filters.npy has shape {:?}, expected [{}, {bins}]",
                filters.shape,
                meta.mel.num_mel_bins
            );
        }
        let tokenizer = Tokenizer::load(&dir.join("tokenizer.json"))?;
        let env = crate::asr::shared_environment()?;
        let encoder = crate::fluid::open_session(&env, &dir.join("encoder_int8.onnx"), threads)?;
        let decoder = crate::fluid::open_session(&env, &dir.join("decoder_int8.onnx"), threads)?;
        Ok(Self {
            meta,
            filters,
            tokenizer,
            encoder,
            decoder,
        })
    }

    /// Transcribe 16 kHz mono audio. Very short audio yields `""`; audio
    /// longer than one pass is cut at quiet points and the pieces joined with
    /// spaces, exactly like the reference processor.
    pub fn transcribe(&mut self, samples: &[f32]) -> anyhow::Result<String> {
        if samples.len() < self.meta.mel.hop_length * 2 {
            return Ok(String::new());
        }
        let mut parts = Vec::new();
        for (start, end) in split_points(samples, &self.meta) {
            let text = self.transcribe_pass(&samples[start..end])?;
            let text = text.trim();
            if !text.is_empty() {
                parts.push(text.to_string());
            }
        }
        Ok(parts.join(" "))
    }

    fn transcribe_pass(&mut self, samples: &[f32]) -> anyhow::Result<String> {
        if samples.len() < self.meta.mel.hop_length * 2 {
            return Ok(String::new());
        }
        let (features, mask, frames) = log_mel(samples, &self.meta.mel, &self.filters)?;
        let mels = self.meta.mel.num_mel_bins;
        let [features_name, mask_name] = &self.meta.encoder_inputs;
        let outputs = self.encoder.run(parakeet_rs::ort::inputs![
            features_name.as_str() => Tensor::from_array(([1usize, frames, mels], features))?,
            mask_name.as_str() => Tensor::from_array(([1usize, frames], mask))?,
        ])?;
        let (shape, hidden) = outputs[self.meta.encoder_output.as_str()]
            .try_extract_tensor::<f32>()
            .context("encoder returned no hidden states")?;
        let shape = shape.as_ref();
        if shape.len() != 3 || shape[0] != 1 {
            bail!("encoder returned hidden states of shape {shape:?}, expected [1, S, D]");
        }
        let hidden_shape = [1usize, shape[1] as usize, shape[2] as usize];
        let hidden = hidden.to_vec();
        drop(outputs);
        let generated = self.greedy_decode(&hidden, hidden_shape)?;
        Ok(self.tokenizer.decode(&generated))
    }

    /// Greedy decoding from the task prompt until EOS or the token budget.
    /// The graph has no KV cache, so every step feeds the whole sequence.
    fn greedy_decode(&mut self, hidden: &[f32], shape: [usize; 3]) -> anyhow::Result<Vec<u32>> {
        let mut ids = self.meta.prompt_ids.clone();
        let mut generated = Vec::new();
        let [ids_name, hidden_name] = &self.meta.decoder_inputs;
        for _ in 0..self.meta.max_new_tokens {
            let outputs = self.decoder.run(parakeet_rs::ort::inputs![
                ids_name.as_str() => Tensor::from_array(([1usize, ids.len()], ids.clone()))?,
                hidden_name.as_str() => Tensor::from_array((shape, hidden.to_vec()))?,
            ])?;
            let (logits_shape, logits) = outputs[self.meta.decoder_output.as_str()]
                .try_extract_tensor::<f32>()
                .context("decoder returned no logits")?;
            let logits_shape = logits_shape.as_ref();
            let vocab = *logits_shape.last().unwrap_or(&0) as usize;
            if logits_shape.len() != 3 || vocab == 0 || logits.len() < vocab {
                bail!("decoder returned logits of shape {logits_shape:?}, expected [1, L, V]");
            }
            let next = argmax(&logits[logits.len() - vocab..]) as u32;
            if next == self.meta.eos_token_id {
                return Ok(generated);
            }
            generated.push(next);
            ids.push(i64::from(next));
        }
        eprintln!(
            "warning: Persian decoder hit its {}-token budget without an end-of-text token; the text may be cut short",
            self.meta.max_new_tokens
        );
        Ok(generated)
    }
}

/// `(start, end)` sample ranges for one recording: one range up to
/// `max_audio_clip_s - overlap_chunk_second`, otherwise chunks of
/// `max_audio_clip_s` cut at the quietest `min_energy_window_samples` window
/// within the last `overlap_chunk_second` of each chunk (the reference
/// `CohereAsrFeatureExtractor` split).
pub(crate) fn split_points(samples: &[f32], meta: &Meta) -> Vec<(usize, usize)> {
    split_at_quiet_points(
        samples,
        meta.sampling_rate,
        meta.max_audio_clip_s,
        meta.overlap_chunk_second,
        meta.min_energy_window_samples,
    )
}

/// The chunking behind [`split_points`], shared with BuzzASR (which needs
/// pieces of at most 30 s): ranges never exceed `max_audio_clip_s`.
pub(crate) fn split_at_quiet_points(
    samples: &[f32],
    sampling_rate: usize,
    max_audio_clip_s: f64,
    overlap_chunk_second: f64,
    window: usize,
) -> Vec<(usize, usize)> {
    let rate = sampling_rate as f64;
    let total = samples.len();
    let fast_path = ((max_audio_clip_s - overlap_chunk_second).max(0.0) * rate) as usize;
    if total <= fast_path {
        return vec![(0, total)];
    }
    let chunk = ((max_audio_clip_s * rate).round() as usize).max(1);
    let context = ((overlap_chunk_second * rate).round() as usize).max(1);
    let mut ranges = Vec::new();
    let mut start = 0;
    while start < total {
        if start + chunk >= total {
            ranges.push((start, total));
            break;
        }
        let search_start = start.max(start + chunk - context);
        let search_end = (start + chunk).min(total);
        let split = if search_end <= search_start {
            start + chunk
        } else {
            quietest(samples, search_start, search_end, window)
        };
        let split = split.clamp(start + 1, total);
        ranges.push((start, split));
        start = split;
    }
    ranges
}

/// Start of the lowest-RMS `window` in `samples[start..end]` (the midpoint
/// when the range is no longer than one window).
fn quietest(samples: &[f32], start: usize, end: usize, window: usize) -> usize {
    let length = end - start;
    if length <= window {
        return (start + end) / 2;
    }
    let mut best = start;
    let mut best_energy = f64::INFINITY;
    for offset in (0..length - window).step_by(window) {
        let slice = &samples[start + offset..start + offset + window];
        let energy = (slice
            .iter()
            .map(|s| f64::from(*s) * f64::from(*s))
            .sum::<f64>()
            / window as f64)
            .sqrt();
        if energy < best_energy {
            best_energy = energy;
            best = start + offset;
        }
    }
    best
}

/// Index of the largest value (first on ties).
pub(crate) fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    let mut best_value = f32::NEG_INFINITY;
    for (index, value) in values.iter().enumerate() {
        if *value > best_value {
            best = index;
            best_value = *value;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    const META: &str = r#"{
        "prompt_ids": [13764, 7, 4, 5, 221, 147],
        "eos_token_id": 3,
        "max_new_tokens": 256,
        "sampling_rate": 16000,
        "n_fft": 512,
        "hop_length": 160,
        "win_length": 400,
        "preemphasis": 0.97,
        "num_mel_bins": 128,
        "max_audio_clip_s": 35,
        "overlap_chunk_second": 5,
        "min_energy_window_samples": 1600,
        "encoder": {"inputs": ["input_features", "attention_mask"], "output": "encoder_hidden_states"},
        "decoder": {"inputs": ["decoder_input_ids", "encoder_hidden_states"], "output": "logits"}
    }"#;

    #[test]
    fn parses_dictate_json() {
        let meta = Meta::from_json(META).unwrap();
        assert_eq!(meta.prompt_ids, vec![13764, 7, 4, 5, 221, 147]);
        assert_eq!(meta.eos_token_id, 3);
        assert_eq!(meta.mel.num_mel_bins, 128);
        assert_eq!(meta.mel.preemphasis, Some(0.97));
        assert_eq!(meta.encoder_inputs[1], "attention_mask");
        assert_eq!(meta.decoder_output, "logits");
    }

    #[test]
    fn rejects_bad_dictate_json() {
        for (from, to) in [
            ("\"max_new_tokens\": 256", "\"max_new_tokens\": 0"),
            ("[13764, 7, 4, 5, 221, 147]", "[]"),
            (
                "\"overlap_chunk_second\": 5",
                "\"overlap_chunk_second\": 40",
            ),
            (
                "[\"input_features\", \"attention_mask\"]",
                "[\"input_features\"]",
            ),
        ] {
            let broken = META.replace(from, to);
            assert_ne!(broken, META, "fixture did not contain {from}");
            assert!(Meta::from_json(&broken).is_err(), "accepted {to}");
        }
        assert!(Meta::from_json("{}").is_err());
    }

    #[test]
    fn tokenizer_decodes_metaspace_byte_fallback_and_skips_specials() {
        // "پ" is U+067E = D9 BE in UTF-8 and arrives as two byte pieces.
        let json = r#"{
            "model": {"vocab": {"<unk>": 0, "<|endoftext|>": 3, "▁سلام": 10, "▁": 11,
                                "<0xD9>": 12, "<0xBE>": 13, "در": 14, "،": 15}},
            "added_tokens": [
                {"id": 0, "content": "<unk>", "special": true},
                {"id": 3, "content": "<|endoftext|>", "special": true}
            ]
        }"#;
        let tokenizer = Tokenizer::from_json(json).unwrap();
        assert_eq!(tokenizer.decode(&[10, 15, 11, 12, 13, 14, 3]), "سلام، پدر");
        assert_eq!(tokenizer.decode(&[]), "");
        // A lone continuation byte cannot form a character.
        assert_eq!(tokenizer.decode(&[10, 13]), "سلام\u{FFFD}");
    }

    #[test]
    fn short_audio_is_one_chunk() {
        let meta = Meta::from_json(META).unwrap();
        let samples = vec![0.1f32; 16_000 * 30];
        assert_eq!(split_points(&samples, &meta), vec![(0, samples.len())]);
    }

    #[test]
    fn long_audio_splits_at_the_quietest_window() {
        let meta = Meta::from_json(META).unwrap();
        let mut samples = vec![0.5f32; 16_000 * 50];
        // Silence at 32.0–32.1 s, inside the 30–35 s search window.
        let quiet = 16_000 * 32;
        samples[quiet..quiet + 1600].fill(0.0);
        let ranges = split_points(&samples, &meta);
        assert_eq!(ranges, vec![(0, quiet), (quiet, samples.len())]);
    }

    #[test]
    fn split_ranges_cover_the_audio_without_gaps() {
        let meta = Meta::from_json(META).unwrap();
        let samples = (0..16_000 * 125)
            .map(|index| ((index as f32) * 0.01).sin())
            .collect::<Vec<_>>();
        let ranges = split_points(&samples, &meta);
        assert!(ranges.len() >= 4);
        assert_eq!(ranges.first().unwrap().0, 0);
        assert_eq!(ranges.last().unwrap().1, samples.len());
        for pair in ranges.windows(2) {
            assert_eq!(pair[0].1, pair[1].0);
            assert!(pair[0].1 - pair[0].0 <= 16_000 * 35);
        }
    }
}
