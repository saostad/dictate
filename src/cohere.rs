//! Cohere Transcribe 2.0 Persian: the Persian (Farsi) Whole/Pauses models.
//!
//! Nano (and the removed 2B) are encoder-decoder transformers with an INT8
//! ONNX encoder. The encoder turns normalized log-mel features (the same
//! Parakeet-style front end Fluid uses, see [`crate::fluid::log_mel`]) into
//! hidden states; the decoder is run greedily from a fixed task prompt
//! (`<|startoftranscript|> <|pnc|> <|verbatim|> <|fa|>` and friends) until
//! the end-of-text token. Everything model-specific (prompt ids, EOS id,
//! feature settings, long-audio chunking and the decode budget) is read from
//! the model's `dictate.json`, written by the export script that produced the
//! graphs, so a new export needs no code change here.
//!
//! The decoder comes in two layouts (see [`Decoder`]), told apart by the files
//! in the model folder. Nano's second version has a cached decoder and is cut
//! at pauses with the voice detector (see [`pause_ranges`]): given several
//! sentences at once it skips whole sentences, and for silence it invents one.
//!
//! The decoder has no word timestamps, so like Whisper it reports streaming
//! pieces decoded on their own (disjoint) and never exposes word times.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, bail};
use parakeet_rs::ort::session::Session;
use parakeet_rs::ort::value::{DynValue, Tensor};

use crate::fluid::{MelSettings, NpyF32, log_mel};
use crate::segment::{SPEECH_END_PROB, SPEECH_START_PROB, Scorer};
use crate::vad::{FRAME_LEN, Vad};

/// The cached decoder's graphs. Their presence selects [`Decoder::Cached`].
const CROSS_FILE: &str = "decoder_cross_fp16.onnx";
const CACHED_FILE: &str = "decoder_cached_fp16.onnx";

/// Where a recording is cut for the cached Nano, in seconds. The defaults were
/// measured on held-out Persian recordings; `pause_split` in `dictate.json`
/// overrides any of them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PauseSplit {
    /// Speech a piece needs before it may end at a pause.
    min_speech_before_s: f64,
    /// Speech that must remain after a cut.
    min_speech_after_s: f64,
    /// Shortest silence that counts as a pause.
    min_pause_s: f64,
    /// Longest piece; without a pause the cut is forced before this length.
    max_piece_s: f64,
    /// How far back from `max_piece_s` a forced cut looks for a quiet moment.
    quiet_search_s: f64,
    /// Pieces with less speech than this are silence and are not decoded.
    min_speech_s: f64,
}

impl Default for PauseSplit {
    fn default() -> Self {
        Self {
            min_speech_before_s: 4.0,
            min_speech_after_s: 2.0,
            min_pause_s: 0.3,
            max_piece_s: 20.0,
            quiet_search_s: 8.0,
            min_speech_s: 0.1,
        }
    }
}

impl PauseSplit {
    fn from_json(value: Option<&serde_json::Value>) -> anyhow::Result<Self> {
        let mut split = Self::default();
        let Some(value) = value else {
            return Ok(split);
        };
        let fields = value
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("dictate.json \"pause_split\" must be an object"))?;
        for (key, value) in fields {
            let target = match key.as_str() {
                "min_speech_before_s" => &mut split.min_speech_before_s,
                "min_speech_after_s" => &mut split.min_speech_after_s,
                "min_pause_s" => &mut split.min_pause_s,
                "max_piece_s" => &mut split.max_piece_s,
                "quiet_search_s" => &mut split.quiet_search_s,
                "min_speech_s" => &mut split.min_speech_s,
                _ => bail!("dictate.json has an unknown setting \"pause_split.{key}\""),
            };
            *target = value.as_f64().filter(|s| *s > 0.0).ok_or_else(|| {
                anyhow::anyhow!("dictate.json \"pause_split.{key}\" must be a number above 0")
            })?;
        }
        anyhow::ensure!(
            split.max_piece_s > split.quiet_search_s && split.quiet_search_s >= 1.0,
            "dictate.json needs pause_split.max_piece_s > quiet_search_s >= 1"
        );
        Ok(split)
    }
}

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
    pub(crate) pause_split: PauseSplit,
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
            pause_split: PauseSplit::from_json(value.get("pause_split"))?,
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

/// The decoder graphs of one model folder.
enum Decoder {
    /// One INT8 graph fed the whole sequence at every step (2B, first Nano).
    Plain(Session),
    /// Nano's second version, with weights stored as float16: `cross` runs once
    /// per piece, `step` once per token on the new token only. `vad` finds the
    /// pauses and skips silence.
    Cached {
        cross: Session,
        step: Session,
        /// `past` before the first step: `[2 * layers, heads, 0, head size]`.
        empty_past: [usize; 4],
        vad: Box<Vad>,
    },
}

impl Decoder {
    fn load(dir: &Path, threads: usize) -> anyhow::Result<Self> {
        let env = crate::asr::shared_environment()?;
        let open = |name: &str| crate::fluid::open_session(&env, &dir.join(name), threads);
        if !dir.join(CACHED_FILE).is_file() {
            return Ok(Self::Plain(open("decoder_int8.onnx")?));
        }
        let step = open(CACHED_FILE)?;
        let shape: Vec<i64> = step
            .inputs()
            .iter()
            .find(|input| input.name() == "past")
            .and_then(|input| input.dtype().tensor_shape())
            .map(|shape| shape.to_vec())
            .unwrap_or_default();
        let [states, heads, _, head_size] = shape[..] else {
            bail!("{CACHED_FILE} has no 4-dimensional \"past\" input (found {shape:?})");
        };
        if states <= 0 || heads <= 0 || head_size <= 0 {
            bail!("{CACHED_FILE} has a \"past\" input of unknown size ({shape:?})");
        }
        Ok(Self::Cached {
            cross: open(CROSS_FILE)?,
            step,
            empty_past: [states as usize, heads as usize, 0, head_size as usize],
            vad: Box::new(
                Vad::load_default()
                    .context("Persian Nano needs the voice detector to find pauses")?,
            ),
        })
    }
}

/// One Cohere Transcribe Persian model: encoder and decoder sessions plus the
/// tokenizer, mel filters and settings.
pub struct CohereModel {
    meta: Meta,
    filters: NpyF32,
    tokenizer: Tokenizer,
    encoder: Session,
    decoder: Decoder,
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
        let decoder = Decoder::load(dir, threads)?;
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
    /// spaces, exactly like the reference processor. The cached Nano is cut at
    /// pauses instead, and silence yields `""`.
    pub fn transcribe(&mut self, samples: &[f32]) -> anyhow::Result<String> {
        if samples.len() < self.meta.mel.hop_length * 2 {
            return Ok(String::new());
        }
        let ranges = match &mut self.decoder {
            Decoder::Plain(_) => split_points(samples, &self.meta),
            Decoder::Cached { vad, .. } => {
                vad.reset();
                pause_ranges(
                    &speech_probs(vad.as_mut(), samples)?,
                    samples.len(),
                    &self.meta,
                )
            }
        };
        let mut parts = Vec::new();
        for (start, end) in ranges {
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
        let mut outputs = self.encoder.run(parakeet_rs::ort::inputs![
            features_name.as_str() => Tensor::from_array(([1usize, frames, mels], features))?,
            mask_name.as_str() => Tensor::from_array(([1usize, frames], mask))?,
        ])?;
        let hidden = outputs
            .remove(self.meta.encoder_output.as_str())
            .context("encoder returned no hidden states")?;
        drop(outputs);
        let generated = match &mut self.decoder {
            Decoder::Plain(decoder) => decode_plain(decoder, &self.meta, &hidden)?,
            Decoder::Cached {
                cross,
                step,
                empty_past,
                ..
            } => decode_cached(cross, step, *empty_past, &self.meta, hidden)?,
        };
        Ok(self.tokenizer.decode(&generated))
    }
}

/// Greedy decoding from the task prompt until EOS or the token budget. The
/// graph has no cache, so every step feeds the whole sequence.
fn decode_plain(decoder: &mut Session, meta: &Meta, hidden: &DynValue) -> anyhow::Result<Vec<u32>> {
    let mut ids = meta.prompt_ids.clone();
    let mut generated = Vec::new();
    let [ids_name, hidden_name] = &meta.decoder_inputs;
    for _ in 0..meta.max_new_tokens {
        let outputs = decoder.run(parakeet_rs::ort::inputs![
            ids_name.as_str() => Tensor::from_array(([1usize, ids.len()], ids.clone()))?,
            hidden_name.as_str() => hidden,
        ])?;
        let next = best_token(&outputs[meta.decoder_output.as_str()])?;
        if next == meta.eos_token_id {
            return Ok(generated);
        }
        generated.push(next);
        ids.push(i64::from(next));
    }
    warn_budget(meta);
    Ok(generated)
}

/// The same greedy decoding with a cache: the prompt goes in as one step, then
/// one token per step.
fn decode_cached(
    cross: &mut Session,
    step: &mut Session,
    empty_past: [usize; 4],
    meta: &Meta,
    hidden: DynValue,
) -> anyhow::Result<Vec<u32>> {
    let cross = cross
        .run(parakeet_rs::ort::inputs!["encoder_hidden_states" => hidden])?
        .remove("cross")
        .context("decoder returned no cross-attention states")?;
    let mut past: DynValue = Tensor::from_array((empty_past, Vec::<f32>::new()))?.into_dyn();
    let mut feed = meta.prompt_ids.clone();
    let mut generated = Vec::new();
    for _ in 0..meta.max_new_tokens {
        let mut outputs = step.run(parakeet_rs::ort::inputs![
            "decoder_input_ids" => Tensor::from_array(([1usize, feed.len()], feed))?,
            "past" => past,
            "cross" => &cross,
        ])?;
        let next = best_token(&outputs["logits"])?;
        if next == meta.eos_token_id {
            return Ok(generated);
        }
        past = outputs
            .remove("present")
            .context("decoder returned no cache")?;
        generated.push(next);
        feed = vec![i64::from(next)];
    }
    warn_budget(meta);
    Ok(generated)
}

/// The most likely next token: the argmax of the last position's logits.
fn best_token(logits: &DynValue) -> anyhow::Result<u32> {
    let (shape, logits) = logits
        .try_extract_tensor::<f32>()
        .context("decoder returned no logits")?;
    let shape = shape.as_ref();
    let vocab = *shape.last().unwrap_or(&0) as usize;
    if shape.len() != 3 || vocab == 0 || logits.len() < vocab {
        bail!("decoder returned logits of shape {shape:?}, expected [1, L, V]");
    }
    Ok(argmax(&logits[logits.len() - vocab..]) as u32)
}

fn warn_budget(meta: &Meta) {
    eprintln!(
        "warning: Persian decoder hit its {}-token budget without an end-of-text token; the text may be cut short",
        meta.max_new_tokens
    );
}

/// Speech probability of every complete detector frame.
fn speech_probs<S: Scorer>(scorer: &mut S, samples: &[f32]) -> anyhow::Result<Vec<f32>> {
    let (frames, _partial) = samples.as_chunks::<FRAME_LEN>();
    frames.iter().map(|frame| scorer.prob(frame)).collect()
}

/// Frames of a forced cut's quiet moment: 4 x 32 ms.
const QUIET_FRAMES: usize = 4;

/// `(start, end)` sample ranges to decode, cut at pauses. Each cut takes the
/// longest pause within `max_piece_s` that leaves enough speech on both sides;
/// without one, a longer rest is cut at its quietest moment. Ranges without
/// speech are left out, so silence gives no ranges at all.
fn pause_ranges(probs: &[f32], total: usize, meta: &Meta) -> Vec<(usize, usize)> {
    let split = &meta.pause_split;
    let frames = probs.len();
    let count = |seconds: f64| -> usize {
        (seconds * meta.sampling_rate as f64 / FRAME_LEN as f64).ceil() as usize
    };
    let (before, after, pause) = (
        count(split.min_speech_before_s),
        count(split.min_speech_after_s),
        count(split.min_pause_s),
    );
    let (longest_piece, search) = (count(split.max_piece_s), count(split.quiet_search_s));

    // Speech frames before each frame, and the pauses as (length, middle).
    let mut spoken = Vec::with_capacity(frames + 1);
    spoken.push(0usize);
    let mut pauses = Vec::new();
    let mut silent_from = None;
    let mut speaking = false;
    for (index, prob) in probs.iter().enumerate() {
        speaking = *prob
            >= if speaking {
                SPEECH_END_PROB
            } else {
                SPEECH_START_PROB
            };
        spoken.push(spoken[index] + usize::from(speaking));
        if !speaking {
            silent_from.get_or_insert(index);
        } else if let Some(start) = silent_from.take()
            && index - start >= pause
        {
            pauses.push((index - start, (start + index) / 2));
        }
    }

    let mut cuts = vec![0];
    let mut start = 0;
    loop {
        let best = pauses
            .iter()
            .filter(|(_, middle)| {
                *middle > start
                    && *middle <= start + longest_piece
                    && spoken[*middle] - spoken[start] >= before
                    && spoken[frames] - spoken[*middle] >= after
            })
            .max_by_key(|(length, middle)| (*length, std::cmp::Reverse(*middle)));
        start = match best {
            Some((_, middle)) => *middle,
            None if frames - start <= longest_piece => break,
            None => {
                let end = start + longest_piece;
                quietest_frame(probs, end - search, end)
            }
        };
        cuts.push(start);
    }
    cuts.push(frames);

    let needed = count(split.min_speech_s).max(1);
    cuts.windows(2)
        .filter(|cut| spoken[cut[1]] - spoken[cut[0]] >= needed)
        .map(|cut| {
            let end = if cut[1] == frames {
                total
            } else {
                cut[1] * FRAME_LEN
            };
            (cut[0] * FRAME_LEN, end)
        })
        .collect()
}

/// Middle of the [`QUIET_FRAMES`] frames in `start..end` least like speech.
fn quietest_frame(probs: &[f32], start: usize, end: usize) -> usize {
    let mut best = start;
    let mut best_sum = f32::INFINITY;
    for (offset, window) in probs[start..end].windows(QUIET_FRAMES).enumerate() {
        let sum = window.iter().sum::<f32>();
        if sum < best_sum {
            best_sum = sum;
            best = start + offset;
        }
    }
    best + QUIET_FRAMES / 2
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
    fn pause_split_settings_are_optional_and_checked() {
        let with = |json: &str| {
            Meta::from_json(&META.replacen('{', &format!("{{\"pause_split\": {json},"), 1))
        };
        assert_eq!(
            Meta::from_json(META).unwrap().pause_split,
            PauseSplit::default()
        );
        let changed = with(r#"{"max_piece_s": 15}"#).unwrap().pause_split;
        assert_eq!(changed.max_piece_s, 15.0);
        assert_eq!(changed.min_pause_s, PauseSplit::default().min_pause_s);
        for bad in [
            "3",
            r#"{"min_pause_s": 0}"#,
            r#"{"min_pause_s": "long"}"#,
            r#"{"typo_s": 1}"#,
            r#"{"max_piece_s": 5}"#,
        ] {
            assert!(with(bad).is_err(), "accepted {bad}");
        }
    }

    /// Probabilities for (seconds, probability) stretches.
    fn probs(parts: &[(f64, f32)]) -> Vec<f32> {
        parts
            .iter()
            .flat_map(|(seconds, prob)| {
                std::iter::repeat_n(*prob, (seconds * 16_000.0 / FRAME_LEN as f64) as usize)
            })
            .collect()
    }

    /// Ranges in seconds for those probabilities.
    fn ranges(parts: &[(f64, f32)]) -> Vec<(f64, f64)> {
        let probs = probs(parts);
        let meta = Meta::from_json(META).unwrap();
        pause_ranges(&probs, probs.len() * FRAME_LEN, &meta)
            .into_iter()
            .map(|(start, end)| (start as f64 / 16_000.0, end as f64 / 16_000.0))
            .collect()
    }

    fn assert_close(got: &[(f64, f64)], want: &[(f64, f64)]) {
        assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
        for (got, want) in got.iter().zip(want) {
            assert!(
                (got.0 - want.0).abs() < 0.15 && (got.1 - want.1).abs() < 0.15,
                "{got:?} vs {want:?}"
            );
        }
    }

    #[test]
    fn pauses_between_sentences_become_cuts() {
        assert_close(
            &ranges(&[(5.0, 0.9), (0.6, 0.1), (6.0, 0.9), (0.6, 0.1), (5.0, 0.9)]),
            &[(0.0, 5.3), (5.3, 11.9), (11.9, 17.2)],
        );
        // Too little speech on either side keeps the pause inside the piece.
        assert_eq!(ranges(&[(2.0, 0.9), (0.6, 0.1), (5.0, 0.9)]).len(), 1);
        assert_eq!(ranges(&[(5.0, 0.9), (0.6, 0.1), (1.0, 0.9)]).len(), 1);
        // A breath is not a pause.
        assert_eq!(ranges(&[(5.0, 0.9), (0.2, 0.1), (5.0, 0.9)]).len(), 1);
    }

    #[test]
    fn silence_is_never_decoded() {
        assert!(ranges(&[(30.0, 0.1)]).is_empty());
        assert!(ranges(&[(3.0, 0.1), (0.064, 0.9), (3.0, 0.1)]).is_empty());
        // A long silent ending does not become a piece of its own.
        let got = ranges(&[(8.0, 0.9), (40.0, 0.1)]);
        assert_eq!(got.len(), 1);
        assert!(got[0].0 == 0.0 && got[0].1 >= 8.0, "{got:?}");
        // One short word is still decoded.
        assert_eq!(ranges(&[(0.3, 0.1), (0.3, 0.9), (0.3, 0.1)]).len(), 1);
    }

    #[test]
    fn speech_without_pauses_is_cut_at_its_quietest_moment() {
        let got = ranges(&[(15.0, 0.9), (0.15, 0.6), (20.0, 0.9)]);
        assert!(
            got.iter().all(|(start, end)| end - start <= 20.1),
            "{got:?}"
        );
        assert!((got[0].1 - 15.07).abs() < 0.1, "{got:?}");
        assert!(got.windows(2).all(|pair| pair[0].1 == pair[1].0));
    }

    #[test]
    fn audio_after_the_last_full_frame_is_kept() {
        let meta = Meta::from_json(META).unwrap();
        let probs = probs(&[(1.0, 0.9)]);
        let total = probs.len() * FRAME_LEN + 100;
        assert_eq!(pause_ranges(&probs, total, &meta), vec![(0, total)]);
        assert!(pause_ranges(&[], 100, &meta).is_empty());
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
