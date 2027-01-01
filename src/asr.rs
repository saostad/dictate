use std::path::Path;
use std::sync::OnceLock;

use anyhow::Context;
use parakeet_rs::ort::environment::Environment;
use parakeet_rs::ort::session::Session;
use parakeet_rs::ort::session::builder::{AutoDevicePolicy, SessionBuilder};
use parakeet_rs::{ExecutionConfig, ParakeetTDT, TimestampMode, Transcriber};

use crate::avaznevis::{Transcript, Vowels};
use crate::config::SpeechModel;
use crate::segment::SegmentStart;

/// The loaded Whole/Pauses recognizer. Both engines expose the same two
/// operations, so every call site keeps calling [`Asr::transcribe`] and
/// [`Asr::transcribe_words`] regardless of the selected model.
enum Engine {
    Parakeet(ParakeetTDT),
    Fluid(crate::fluid::FluidModel),
    Whisper(crate::whisper::Whisper),
    Cohere(crate::cohere::CohereModel),
    // Boxed: the model with its voice detector dwarfs the other variants.
    Buzz(Box<crate::buzz::BuzzModel>),
    AvazNevis(Box<crate::avaznevis::Recognizer>),
    TinyAsr(Box<crate::tinyasr_engine::TinyAsrModel>),
}

pub struct Asr {
    engine: Engine,
    vowels: Option<Box<Vowels>>,
    cpu_fallback: Option<CpuFallback>,
}

struct CpuFallback {
    dir: std::path::PathBuf,
    threads: usize,
}

pub(crate) fn shared_environment() -> anyhow::Result<Environment> {
    static ENV: OnceLock<Environment> = OnceLock::new();
    if let Some(env) = ENV.get() {
        return Ok(env.clone());
    }
    let env = build_environment()?;
    if ENV.set(env.clone()).is_err() {
        // Another thread initialized first; prefer its environment.
        if let Some(first) = ENV.get() {
            return Ok(first.clone());
        }
    }
    Ok(env)
}

/// A session builder that runs on the CPU. `ort` starts every builder with a
/// "most efficient device" policy, which on macOS hands parts of the graph to
/// CoreML. CoreML rejects the empty caches the Persian decoders start from, so
/// every recording failed there.
pub(crate) fn cpu_session_builder(env: &Environment) -> anyhow::Result<SessionBuilder> {
    Session::builder(env)
        .context("Could not create an ONNX Runtime session")?
        .with_auto_device(AutoDevicePolicy::PreferCPU)
        .map_err(|err| anyhow::anyhow!("Could not select the CPU for ONNX Runtime: {err}"))
}

#[cfg(feature = "bundled-ort")]
fn build_environment() -> anyhow::Result<Environment> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if !std::arch::is_x86_feature_detected!("avx2") {
        anyhow::bail!(
            "This CPU has no AVX2, but this build bundles an ONNX Runtime that needs AVX2. Install ONNX Runtime from your package manager and rebuild with: cargo build --release --no-default-features --features system-ort (see the README section \"CPUs without AVX2\"), or use Whisper Tiny English, which does not need AVX2"
        );
    }
    Ok(parakeet_rs::ort::init().build()?)
}

#[cfg(feature = "system-ort")]
fn build_environment() -> anyhow::Result<Environment> {
    let exe = std::env::current_exe().ok();
    let exe_dir = exe.as_ref().and_then(|p| p.parent());
    let path = ort_dylib_path(std::env::var_os("ORT_DYLIB_PATH"), exe_dir, |p| p.exists());
    let builder = parakeet_rs::ort::init_from(&path).map_err(|err| {
        anyhow::anyhow!(
            "Could not load ONNX Runtime from {}: {err:#}. Put the onnxruntime library next to the dictate binary, install it (Arch: sudo pacman -S onnxruntime-cpu), or set ORT_DYLIB_PATH to its full path.",
            path.display()
        )
    })?;
    Ok(builder.build()?)
}

/// Path of the ONNX Runtime library for system-ort builds: `ORT_DYLIB_PATH`
/// when it is set and non-empty, otherwise the library file next to the
/// running binary when it exists, otherwise the platform's default library
/// file name (resolved through the system search path).
#[cfg(feature = "system-ort")]
fn ort_dylib_path(
    env: Option<std::ffi::OsString>,
    exe_dir: Option<&Path>,
    mut exists: impl FnMut(&Path) -> bool,
) -> std::path::PathBuf {
    use std::env::consts::{DLL_PREFIX, DLL_SUFFIX};
    if let Some(path) = env
        && !path.is_empty()
    {
        return std::path::PathBuf::from(path);
    }
    let file_name = format!("{DLL_PREFIX}onnxruntime{DLL_SUFFIX}");
    if let Some(dir) = exe_dir {
        let next_to_binary = dir.join(&file_name);
        if exists(&next_to_binary) {
            return next_to_binary;
        }
    }
    std::path::PathBuf::from(file_name)
}

/// True when the transcript holds no recognized speech.
pub(crate) fn is_empty_transcript(text: &str) -> bool {
    text.trim().is_empty()
}

/// Message for `stderr` when no speech was recognized in `seconds` of audio.
pub(crate) fn no_speech_message(seconds: f32) -> String {
    format!("No speech recognized in {seconds:.1} s of audio.")
}

/// One word with its timestamps in seconds.
#[derive(Debug, Clone)]
pub struct Word {
    pub text: String,
    pub start: f32,
    pub end: f32,
}

/// One decoded streaming piece ready for [`join_piece`].
pub(crate) struct Piece {
    pub(crate) words: Vec<String>,
    pub(crate) boundary: Option<char>,
    /// True when the decode covered only the new segment (no repeated left
    /// context), so the join must not treat matching words as overlap.
    pub(crate) disjoint: bool,
}

/// How a streaming piece joins already-typed text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum JoinMode {
    /// Context decode trimmed at the boundary: the narrow 1-2 word overlap
    /// dedupe applies (all engines when left context is present).
    Overlap,
    /// Decoded alone (the first segment or a timing fallback): the audio is
    /// disjoint, so repeated words are speech. Spacing and punctuation only.
    Disjoint,
}

impl JoinMode {
    pub(crate) fn from_disjoint(disjoint: bool) -> Self {
        if disjoint {
            Self::Disjoint
        } else {
            Self::Overlap
        }
    }
}

/// Keep the words decoded at/after the context boundary: a word belongs to
/// the segment when its midpoint is at or past `context_s` (seconds).
pub(crate) fn keep_words_after(words: &[Word], context_s: f32) -> Vec<Word> {
    words
        .iter()
        .filter(|word| (word.start + word.end) / 2.0 >= context_s)
        .cloned()
        .collect()
}

/// Join kept words exactly as the model spells them: single spaces, with
/// standalone punctuation attached to the preceding word (mirrors parakeet-rs
/// `rebuild_text` for `TimestampMode::Words`).
pub(crate) fn join_words(words: &[Word]) -> String {
    let mut out = String::new();
    for (index, word) in words.iter().enumerate() {
        let text = word.text.as_str();
        let is_standalone_punct = text.chars().count() == 1
            && text
                .chars()
                .all(|c| matches!(c, '.' | ',' | '!' | '?' | ';' | ':' | ')' | '،' | '؛' | '؟'));
        if index > 0 && !is_standalone_punct {
            out.push(' ');
        }
        out.push_str(text);
    }
    out
}

/// Punctuation held back between streaming pieces.
const BOUNDARY_PUNCT: &[char] = &['.', ',', '!', '?', ';', ':', '،', '؛', '؟'];

/// Trailing punctuation of one word (`.,?!;:`), if any.
pub(crate) fn trailing_punct(word: &str) -> Option<char> {
    word.chars()
        .last()
        .filter(|last| BOUNDARY_PUNCT.contains(last))
}

/// Punctuation the context decode attaches to the last context word before
/// the boundary (None when the context region holds no words or no trailing
/// punctuation).
pub(crate) fn boundary_punct_before(words: &[Word], context_s: f32) -> Option<char> {
    words
        .iter()
        .rfind(|word| (word.start + word.end) / 2.0 < context_s)
        .and_then(|word| trailing_punct(&word.text))
}

/// Join one streaming piece onto already-typed text.
///
/// `prev_tail_words` are the last up to 2 typed words (for overlap dedupe).
/// `pending_punct` is the previous piece's held trailing punctuation.
/// `context_boundary_punct` is the punctuation from the context decode on the
/// last context word before the boundary; punctuation leading the kept words
/// supersedes it (the fresher decode). `kept_words` are the current piece's
/// decoded word texts (at/after the boundary). `mode` selects the overlap
/// policy:
///
/// - [`JoinMode::Overlap`]: the piece was decoded with left context, so the
///   narrow 1-2 word dedupe applies and `pending_punct` is superseded by the
///   boundary (typed instead, or dropped when the context decode has none).
/// - [`JoinMode::Disjoint`]: the piece was decoded alone (the first segment or
///   a timing fallback), so repeated words are real speech: no dedupe, and the
///   previous piece's pending punctuation is typed because no context decode
///   will replace it. A sentence-ending pending mark wins over a leading
///   comma/colon.
///
/// Returns the text to type (boundary punctuation plus spacing included) and
/// the new pending trailing punctuation (held for the next boundary or `End`).
/// Kept words are typed exactly as decoded: no lowercasing, since the context
/// decode already capitalizes correctly.
pub(crate) fn join_piece(
    prev_tail_words: &[String],
    pending_punct: Option<char>,
    context_boundary_punct: Option<char>,
    kept_words: &[String],
    mode: JoinMode,
) -> (String, Option<char>) {
    let mut kept: Vec<String> = kept_words.to_vec();
    let mut boundary = match mode {
        JoinMode::Overlap => context_boundary_punct,
        JoinMode::Disjoint => None,
    };
    // Leading punctuation (standalone tokens and prefixes) is the boundary:
    // the context decode placed it at/after the cut.
    strip_leading_punct(&mut kept, &mut boundary);
    match mode {
        JoinMode::Overlap => {
            // Overlap dedupe: drop the first 1-2 kept words when they equal the
            // last 1-2 typed words (case and punctuation-insensitive).
            dedupe_overlap(prev_tail_words, &mut kept);
            // Dedupe can expose a new leading punctuation token; it is a
            // boundary too (and never typed with a space before it).
            strip_leading_punct(&mut kept, &mut boundary);
        }
        JoinMode::Disjoint => {
            boundary = disjoint_boundary(pending_punct, boundary, context_boundary_punct);
        }
    }
    // Hold back the new trailing punctuation.
    let mut new_pending = None;
    if let Some(last) = kept.last_mut()
        && let Some(punct) = trailing_punct(last)
    {
        new_pending = Some(punct);
        last.pop();
        if last.is_empty() {
            kept.pop();
        }
    }
    let dummy: Vec<Word> = kept
        .iter()
        .map(|text| Word {
            text: text.clone(),
            start: 0.0,
            end: 0.0,
        })
        .collect();
    let joined = join_words(&dummy);
    if prev_tail_words.is_empty() {
        return (joined, new_pending);
    }
    if joined.is_empty() {
        let boundary = boundary.map(|c| c.to_string()).unwrap_or_default();
        return (boundary, new_pending);
    }
    match boundary {
        Some(boundary) => (format!("{boundary} {joined}"), new_pending),
        None => (format!(" {joined}"), new_pending),
    }
}

/// Boundary for a disjoint piece: keep the previous piece's held punctuation,
/// because the fresh decode never saw that audio. A sentence-ending mark is
/// not replaced by a leading clause comma/colon; otherwise the fresher leading
/// punctuation wins. `context` is a fallback for a timing fallback that still
/// decoded the context for punctuation.
fn disjoint_boundary(
    pending: Option<char>,
    leading: Option<char>,
    context: Option<char>,
) -> Option<char> {
    match (pending, leading) {
        (Some(pending), Some(leading)) => {
            Some(if is_sentence_end(pending) && !is_sentence_end(leading) {
                pending
            } else {
                leading
            })
        }
        (Some(pending), None) => Some(pending),
        (None, Some(leading)) => Some(leading),
        (None, None) => context,
    }
}

/// Whether punctuation ends a sentence rather than a clause.
fn is_sentence_end(punct: char) -> bool {
    matches!(punct, '.' | '!' | '?' | '؟')
}

/// Move leading punctuation (standalone tokens and prefixes) into the
/// boundary; the last one wins. Boundary punctuation is ASCII, so the byte
/// split below always lands on a char boundary.
fn strip_leading_punct(kept: &mut Vec<String>, boundary: &mut Option<char>) {
    while !kept.is_empty() {
        let stripped = kept[0].trim_start_matches(BOUNDARY_PUNCT).to_string();
        if stripped.len() == kept[0].len() {
            break;
        }
        *boundary = kept[0][..kept[0].len() - stripped.len()].chars().last();
        if stripped.is_empty() {
            kept.remove(0);
        } else {
            kept[0] = stripped;
            break;
        }
    }
}

/// Drop the first 1-2 kept words when they repeat the last typed words.
/// Comparison is lowercase with punctuation removed; empty normalizations
/// never match. This narrow overlap is the established behavior for
/// Parakeet/Fluid; it does not remove repeated phrases inside new audio.
fn dedupe_overlap(prev_tail_words: &[String], kept: &mut Vec<String>) {
    fn norm(word: &str) -> String {
        word.chars()
            .filter(|c| c.is_alphanumeric())
            .collect::<String>()
            .to_lowercase()
    }
    if kept.is_empty() || prev_tail_words.is_empty() {
        return;
    }
    if kept.len() >= 2 && prev_tail_words.len() >= 2 {
        let prev_len = prev_tail_words.len();
        let kept0 = norm(&kept[0]);
        let kept1 = norm(&kept[1]);
        let prev0 = norm(&prev_tail_words[prev_len - 2]);
        let prev1 = norm(&prev_tail_words[prev_len - 1]);
        if !kept0.is_empty() && !kept1.is_empty() && kept0 == prev0 && kept1 == prev1 {
            kept.drain(..2);
            return;
        }
    }
    let Some(prev_last) = prev_tail_words.last() else {
        return;
    };
    let kept0 = norm(&kept[0]);
    if !kept0.is_empty() && kept0 == norm(prev_last) {
        kept.drain(..1);
    }
}

/// Record the words a successful `type_text` call added: split on whitespace,
/// dropping a leading boundary-punctuation token (it attaches to the previous
/// word rather than starting a new one).
pub(crate) fn append_typed_words(typed_words: &mut Vec<String>, to_type: &str) {
    let mut words = to_type.split_whitespace();
    if let Some(first) = words.clone().next()
        && first.chars().all(|c| BOUNDARY_PUNCT.contains(&c))
    {
        words.next();
    }
    typed_words.extend(words.map(|word| word.to_string()));
}

/// ONNX Runtime intra-op threads: use all cores, clamped to a sane range.
/// Falls back to parakeet-rs's default (4) when the count is unavailable.
pub(crate) fn thread_count(parallelism: Option<usize>) -> usize {
    parallelism.unwrap_or(4).clamp(1, 16)
}

pub(crate) fn intra_threads() -> usize {
    thread_count(
        std::thread::available_parallelism()
            .ok()
            .map(|threads| threads.get()),
    )
}

impl Asr {
    /// Load the standard (NVIDIA Parakeet) model from `dir`.
    pub fn load(dir: &Path) -> anyhow::Result<Self> {
        Self::load_with_threads(dir, intra_threads())
    }

    /// Load the standard model with an explicit intra-op thread count. The
    /// default [`Asr::load`] path and all production call sites are unchanged;
    /// the benchmark uses this to measure 1 and 2 threads through the real
    /// constructor parameter.
    pub(crate) fn load_with_threads(dir: &Path, threads: usize) -> anyhow::Result<Self> {
        let directml = directml_enabled(dir);
        let model = load_inner(dir, threads, directml)
            .with_context(|| format!("Loading speech model from {} failed", dir.display()))?;
        eprintln!(
            "using {threads} threads ({})",
            if directml {
                "DirectML encoder, CPU decoder"
            } else {
                "CPU"
            }
        );
        Ok(Self {
            vowels: None,
            engine: Engine::Parakeet(model),
            cpu_fallback: directml.then(|| CpuFallback {
                dir: dir.to_path_buf(),
                threads,
            }),
        })
    }

    /// Load Fluid Speech Mini from `dir`.
    pub fn load_fluid(dir: &Path) -> anyhow::Result<Self> {
        Self::load_fluid_with_threads(dir, intra_threads())
    }

    /// Load Fluid Speech Mini with an explicit thread count. Production keeps
    /// using [`Asr::load_fluid`]; the benchmark needs the same constructor
    /// with a measured 1/2-thread setting.
    pub(crate) fn load_fluid_with_threads(dir: &Path, threads: usize) -> anyhow::Result<Self> {
        let model = crate::fluid::FluidModel::load_with_threads(dir, threads)
            .with_context(|| {
                format!(
                    "Loading Fluid Speech Mini from {} failed. If this keeps happening, delete that folder and run \"dictate download --fluid\" again",
                    dir.display()
                )
            })?;
        eprintln!("using {threads} threads");
        Ok(Self {
            vowels: None,
            engine: Engine::Fluid(model),
            cpu_fallback: None,
        })
    }

    /// Load Whisper Tiny English from `dir` with the configured small-model
    /// thread count.
    pub fn load_whisper(dir: &Path) -> anyhow::Result<Self> {
        Self::load_whisper_with_threads(dir, crate::config::small_model_threads())
    }

    /// Load Whisper Tiny English with an explicit thread count. whisper.cpp
    /// receives it through `FullParams::set_n_threads` on every decode.
    pub(crate) fn load_whisper_with_threads(dir: &Path, threads: usize) -> anyhow::Result<Self> {
        let path = crate::model::whisper_model_path_in(dir);
        let model = crate::whisper::Whisper::load(&path, threads)
            .with_context(|| format!("Loading Whisper model from {} failed", path.display()))?;
        Ok(Self {
            vowels: None,
            engine: Engine::Whisper(model),
            cpu_fallback: None,
        })
    }

    /// Load a Cohere Transcribe Persian model from `dir`.
    pub fn load_cohere(dir: &Path) -> anyhow::Result<Self> {
        Self::load_cohere_with_threads(dir, intra_threads())
    }

    /// Load a Cohere Transcribe Persian model with an explicit thread count
    /// (the benchmark measures 1/2 threads through this constructor).
    pub(crate) fn load_cohere_with_threads(dir: &Path, threads: usize) -> anyhow::Result<Self> {
        let model = crate::cohere::CohereModel::load_with_threads(dir, threads).with_context(|| {
            format!(
                "Loading the Persian speech model from {} failed. If this keeps happening, delete that folder and download it again",
                dir.display()
            )
        })?;
        eprintln!("using {threads} threads");
        Ok(Self {
            vowels: Some(Box::default()),
            engine: Engine::Cohere(model),
            cpu_fallback: None,
        })
    }

    /// Load a BuzzASR model (English or Persian) from `dir`.
    pub fn load_buzz(dir: &Path, persian: bool) -> anyhow::Result<Self> {
        Self::load_buzz_with_threads(dir, intra_threads(), persian)
    }

    /// Load a BuzzASR model with an explicit thread count (the benchmark
    /// measures 1/2 threads through this constructor).
    pub(crate) fn load_buzz_with_threads(
        dir: &Path,
        threads: usize,
        persian: bool,
    ) -> anyhow::Result<Self> {
        let model = crate::buzz::BuzzModel::load_with_threads(dir, threads).with_context(|| {
            format!(
                "Loading the BuzzASR speech model from {} failed. If this keeps happening, delete that folder and download it again",
                dir.display()
            )
        })?;
        eprintln!("using {threads} threads");
        Ok(Self {
            vowels: persian.then(Box::default),
            engine: Engine::Buzz(Box::new(model)),
            cpu_fallback: None,
        })
    }

    /// Load TinyASR Persian from `dir` together with the shared Silero VAD.
    pub fn load_tinyasr_persian(dir: &Path) -> anyhow::Result<Self> {
        Self::load_tinyasr_persian_with_threads(dir, intra_threads())
    }

    /// Load TinyASR Persian with an explicit thread count.
    pub(crate) fn load_tinyasr_persian_with_threads(
        dir: &Path,
        threads: usize,
    ) -> anyhow::Result<Self> {
        let vad_path = crate::model::vad_model_path_checked()?;
        let model = crate::tinyasr_engine::TinyAsrModel::load_with_threads(dir, &vad_path, threads)
            .with_context(|| {
                format!(
                    "Loading TinyASR Persian from {} failed. If this keeps happening, delete that folder and run \"dictate download --tinyasr-persian\" again",
                    dir.display()
                )
            })?;
        eprintln!("using {threads} threads");
        Ok(Self {
            vowels: Some(Box::default()),
            engine: Engine::TinyAsr(Box::new(model)),
            cpu_fallback: None,
        })
    }

    /// Access the resident TinyASR model for Live streaming sessions.
    pub(crate) fn tinyasr(
        &mut self,
    ) -> Option<(&crate::tinyasr_engine::TinyAsrModel, &mut Vowels)> {
        match &self.engine {
            Engine::TinyAsr(model) => Some((model, self.vowels.as_deref_mut()?)),
            _ => None,
        }
    }

    /// Load the speech model selected in the settings (`model = "standard"`,
    /// `"fluid"` or `"whisper"`, with `DICTATE_SPEECH_MODEL` winning).
    pub fn load_configured() -> anyhow::Result<Self> {
        Self::load_model(crate::config::speech_model())
    }

    /// Load one Whole/Pauses speech model from its downloaded files.
    pub(crate) fn load_model(model: SpeechModel) -> anyhow::Result<Self> {
        match model {
            SpeechModel::Standard => Self::load(&crate::model::model_dir_checked()?),
            SpeechModel::Fluid => Self::load_fluid(&crate::model::fluid_model_dir_checked()?),
            SpeechModel::FluidPro => Self::load(&crate::model::fluid_pro_model_dir_checked()?),
            SpeechModel::Whisper => Self::load_whisper(&crate::model::whisper_model_dir_checked()?),
            SpeechModel::PersianNano => {
                Self::load_cohere(&crate::model::configured_persian_nano_dir()?)
            }
            SpeechModel::BuzzEnglish => {
                Self::load_buzz(&crate::model::buzz_english_model_dir_checked()?, false)
            }
            SpeechModel::AvazNevis => Ok(Self {
                vowels: None,
                engine: Engine::AvazNevis(Box::new(crate::avaznevis::Recognizer::load()?)),
                cpu_fallback: None,
            }),
            SpeechModel::BuzzPersian => {
                Self::load_buzz(&crate::model::buzz_persian_model_dir_checked()?, true)
            }
            SpeechModel::TinyAsrPersian => {
                Self::load_tinyasr_persian(&crate::model::tinyasr_persian_model_dir_checked()?)
            }
        }
    }

    /// Shared by the API, plain dictation, timestamped output and Pauses.
    /// Only TinyASR and AvazNevis can trim left context using native times.
    fn persian(
        &mut self,
        samples: &[f32],
        reference: &str,
        context: f32,
    ) -> anyhow::Result<Transcript> {
        if let Engine::AvazNevis(model) = &mut self.engine {
            return model.review(samples, reference, context);
        }
        let vowels = self
            .vowels
            .as_deref_mut()
            .context("Expected a Persian recognizer")?;
        if let Engine::TinyAsr(model) = &self.engine {
            let mut words = model.transcribe_words(samples)?;
            let times: Vec<_> = words.iter().map(|w| (w.start, w.end)).collect();
            let mut parts: Vec<_> = words.iter_mut().map(|w| &mut w.text).collect();
            let review = vowels.apply(samples, &mut parts, Some(&times), reference, context)?;
            if context > 0. {
                words = keep_words_after(&words, context);
            }
            return Ok(Transcript {
                text: join_words(&words),
                words,
                review,
            });
        }
        let mut text = match &mut self.engine {
            Engine::Buzz(model) => model.transcribe(samples)?,
            Engine::Cohere(model) => model.transcribe(samples)?,
            _ => anyhow::bail!("Expected a Persian recognizer"),
        }
        .trim()
        .to_owned();
        let review = vowels.apply(samples, &mut [&mut text], None, reference, 0.)?;
        Ok(Transcript {
            text,
            words: Vec::new(),
            review,
        })
    }

    pub(crate) fn vowels_unavailable(&self) -> bool {
        self.vowels.as_deref().is_some_and(|v| v.unavailable)
    }

    pub(crate) fn review_vowels(
        &mut self,
        piece: &crate::segment::Segment,
        reference: &str,
    ) -> anyhow::Result<Transcript> {
        if piece.context.is_empty()
            || !matches!(self.engine, Engine::AvazNevis(_) | Engine::TinyAsr(_))
        {
            return self.persian(&piece.audio, reference, 0.);
        }
        let mut audio = piece.context.clone();
        audio.extend_from_slice(&piece.audio);
        self.persian(
            &audio,
            reference,
            piece.context.len() as f32 / crate::audio::TARGET_SAMPLE_RATE as f32,
        )
    }

    pub fn transcribe(&mut self, samples: &[f32]) -> anyhow::Result<String> {
        if self.vowels.is_some() {
            return self.persian(samples, "", 0.).map(|t| t.text);
        }
        let result = match &mut self.engine {
            Engine::Parakeet(model) => model
                .transcribe_samples(samples.to_vec(), 16_000, 1, None)
                .map(|result| result.text.trim().to_string())
                .map_err(anyhow::Error::from),
            Engine::Fluid(model) => model
                .transcribe(samples)
                .map(|text| text.trim().to_string()),
            Engine::Whisper(model) => model.transcribe(samples),
            Engine::Cohere(_) | Engine::TinyAsr(_) => unreachable!("Persian models handled above"),
            Engine::AvazNevis(model) => model.transcribe(samples).map(|result| result.text),
            Engine::Buzz(model) => model
                .transcribe(samples)
                .map(|text| text.trim().to_string()),
        };
        match result {
            Err(err) if self.activate_cpu_fallback(&err)? => self.transcribe(samples),
            result => result,
        }
    }

    /// Transcribe with word-level timestamps (seconds).
    pub fn transcribe_words(&mut self, samples: &[f32]) -> anyhow::Result<Vec<Word>> {
        let result = match &mut self.engine {
            Engine::Parakeet(model) => model
                .transcribe_samples(samples.to_vec(), 16_000, 1, Some(TimestampMode::Words))
                .map(|result| {
                    result
                        .tokens
                        .into_iter()
                        .map(|token| Word {
                            text: token.text,
                            start: token.start,
                            end: token.end,
                        })
                        .collect()
                })
                .map_err(anyhow::Error::from),
            Engine::Fluid(model) => model.transcribe_words(samples),
            Engine::Whisper(_) => {
                anyhow::bail!("Whisper Tiny English does not expose word timestamps")
            }
            Engine::Cohere(_) => {
                anyhow::bail!("The Persian speech models do not expose word timestamps")
            }
            Engine::AvazNevis(model) => model.transcribe(samples).map(|result| result.words),
            Engine::Buzz(_) => {
                anyhow::bail!("The BuzzASR speech models do not expose word timestamps")
            }
            Engine::TinyAsr(_) => self.persian(samples, "", 0.).map(|t| t.words),
        };
        match result {
            Err(err) if self.activate_cpu_fallback(&err)? => self.transcribe_words(samples),
            result => result,
        }
    }

    fn activate_cpu_fallback(&mut self, inference_error: &anyhow::Error) -> anyhow::Result<bool> {
        let Some(fallback) = self.cpu_fallback.take() else {
            return Ok(false);
        };
        eprintln!(
            "warning: DirectML inference failed ({inference_error:#}); reloading the encoder on CPU and retrying"
        );
        self.engine = Engine::Parakeet(
            load_inner(&fallback.dir, fallback.threads, false).with_context(|| {
                format!(
                    "DirectML inference failed and the CPU fallback from {} could not be loaded",
                    fallback.dir.display()
                )
            })?,
        );
        Ok(true)
    }

    /// Transcribe one streaming segment, returning the kept words, the
    /// boundary punctuation and whether the piece is disjoint from the
    /// previous one. Segments after the first are decoded with left `context`
    /// audio for accuracy at the cut, then trimmed to the words at/after the
    /// context boundary; the boundary is the trailing punctuation on the last
    /// context word before it. Whisper follows the same rule and reports a
    /// segment-only decode as disjoint (the first segment, or its timing
    /// fallback). `start` is the segment's provenance for logs and benchmark
    /// boundaries; it does not change the decode. The first segment (empty
    /// context) decodes alone via plain transcribe, split into words. Empty
    /// results hold no words and are skipped silently.
    pub(crate) fn transcribe_segment_pieces(
        &mut self,
        context: &[f32],
        segment: &[f32],
        start: SegmentStart,
    ) -> anyhow::Result<Piece> {
        if let Engine::Whisper(model) = &mut self.engine {
            return model.transcribe_pieces(context, segment, start.in_known_silence());
        }
        if let Engine::Cohere(_) | Engine::Buzz(_) = &self.engine {
            // No word timestamps to trim a context decode at the boundary, so
            // the segment is decoded alone and joined as disjoint text.
            let text = self.transcribe(segment)?;
            return Ok(Piece {
                words: text.split_whitespace().map(str::to_string).collect(),
                boundary: None,
                disjoint: true,
            });
        }
        if context.is_empty() {
            let text = self.transcribe(segment)?;
            if is_empty_transcript(&text) {
                return Ok(Piece {
                    words: Vec::new(),
                    boundary: None,
                    disjoint: false,
                });
            }
            let words = text.split_whitespace().map(str::to_string).collect();
            return Ok(Piece {
                words,
                boundary: None,
                disjoint: false,
            });
        }
        let mut audio = Vec::with_capacity(context.len() + segment.len());
        audio.extend_from_slice(context);
        audio.extend_from_slice(segment);
        let words = self.transcribe_words(&audio)?;
        let context_s = context.len() as f32 / 16_000.0;
        let boundary = boundary_punct_before(&words, context_s);
        let kept = keep_words_after(&words, context_s);
        let texts = kept.into_iter().map(|word| word.text).collect();
        Ok(Piece {
            words: texts,
            boundary,
            disjoint: false,
        })
    }
}

#[cfg(target_os = "windows")]
fn directml_enabled(dir: &Path) -> bool {
    let fluid_pro = dir
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name == "fluid-speech-pro-onnx");
    directml_policy(crate::config::gpu_on(), fluid_pro, crate::config::mode())
}

#[cfg(not(target_os = "windows"))]
fn directml_enabled(_dir: &Path) -> bool {
    false
}

#[cfg(any(target_os = "windows", test))]
fn directml_policy(gpu: bool, fluid_pro: bool, mode: crate::config::Mode) -> bool {
    gpu && (fluid_pro || mode == crate::config::Mode::Whole)
}

fn load_inner(dir: &Path, threads: usize, directml: bool) -> anyhow::Result<ParakeetTDT> {
    let env = shared_environment()?;
    let encoder = ExecutionConfig::new()
        .with_environment(env.clone())
        .with_intra_threads(threads);
    #[cfg(target_os = "windows")]
    let encoder = if directml {
        encoder.with_custom_configure(|builder| {
            Ok(builder.with_execution_providers([
                parakeet_rs::ort::ep::DirectML::default()
                    .with_performance_preference(
                        parakeet_rs::ort::ep::directml::PerformancePreference::HighPerformance,
                    )
                    .build(),
                parakeet_rs::ort::ep::CPU::default()
                    .build()
                    .error_on_failure(),
            ])?)
        })
    } else {
        encoder
    };
    #[cfg(not(target_os = "windows"))]
    let encoder = {
        let _ = directml;
        encoder
    };
    let joint = ExecutionConfig::new()
        .with_environment(env)
        .with_intra_threads(1);
    Ok(ParakeetTDT::from_pretrained_with_joint_config(
        dir,
        Some(encoder),
        Some(joint),
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_transcript_check_ignores_whitespace() {
        assert!(is_empty_transcript(""));
        assert!(is_empty_transcript("   "));
        assert!(!is_empty_transcript("hello"));
    }

    #[test]
    fn no_speech_message_names_duration() {
        assert_eq!(
            no_speech_message(3.9),
            "No speech recognized in 3.9 s of audio."
        );
    }

    #[test]
    fn thread_count_clamps_parallelism() {
        assert_eq!(thread_count(Some(8)), 8);
        assert_eq!(thread_count(Some(1)), 1);
        assert_eq!(thread_count(Some(16)), 16);
        assert_eq!(thread_count(Some(64)), 16);
        assert_eq!(thread_count(Some(0)), 1);
        assert_eq!(thread_count(None), 4);
    }

    #[test]
    fn intra_threads_stays_in_range() {
        assert!((1..=16).contains(&intra_threads()));
    }

    #[test]
    fn directml_prefers_whole_recordings_and_fluid_pro() {
        assert!(directml_policy(true, false, crate::config::Mode::Whole));
        assert!(!directml_policy(true, false, crate::config::Mode::Pauses));
        assert!(directml_policy(true, true, crate::config::Mode::Pauses));
        assert!(!directml_policy(false, true, crate::config::Mode::Whole));
    }

    fn word(text: &str, start: f32, end: f32) -> Word {
        Word {
            text: text.to_string(),
            start,
            end,
        }
    }

    fn kept_texts(words: &[Word], context_s: f32) -> Vec<String> {
        keep_words_after(words, context_s)
            .iter()
            .map(|word| word.text.clone())
            .collect()
    }

    #[test]
    fn keep_words_after_drops_context_words() {
        let words = vec![
            word("country", 0.5, 0.9),
            word("can", 1.0, 1.2),
            word("ask", 1.6, 1.9),
            word("what", 2.0, 2.2),
        ];
        assert_eq!(kept_texts(&words, 1.5), vec!["ask", "what"]);
    }

    #[test]
    fn keep_words_after_keeps_boundary_word() {
        // Midpoint exactly on the boundary belongs to the segment.
        let words = vec![word("ask", 1.4, 1.6)];
        assert_eq!(kept_texts(&words, 1.5), vec!["ask"]);
    }

    #[test]
    fn keep_words_after_drops_straddling_word() {
        // A word straddling the cut with its midpoint before it is context.
        let words = vec![word("you,", 1.2, 1.6), word("ask", 1.7, 1.9)];
        assert_eq!(kept_texts(&words, 1.5), vec!["ask"]);
    }

    #[test]
    fn keep_words_after_empty_is_empty() {
        assert!(keep_words_after(&[], 1.5).is_empty());
    }

    #[test]
    fn join_words_attaches_standalone_punctuation() {
        let words = vec![
            word("you", 1.6, 1.8),
            word(",", 1.8, 1.9),
            word("ask", 1.9, 2.1),
        ];
        assert_eq!(join_words(&words), "you, ask");
        assert_eq!(join_words(&[]), "");
    }

    fn texts(words: &[&str]) -> Vec<String> {
        words.iter().map(|word| (*word).to_string()).collect()
    }

    #[test]
    fn trailing_punct_finds_final_punctuation() {
        assert_eq!(trailing_punct("you,"), Some(','));
        assert_eq!(trailing_punct("you."), Some('.'));
        assert_eq!(trailing_punct(","), Some(','));
        assert_eq!(trailing_punct("you"), None);
        assert_eq!(trailing_punct(""), None);
    }

    #[test]
    fn boundary_punct_comes_from_last_context_word() {
        let words = vec![
            word("country", 0.5, 0.9),
            word("you,", 1.0, 1.4),
            word("ask", 1.6, 1.9),
        ];
        assert_eq!(boundary_punct_before(&words, 1.5), Some(','));
        assert_eq!(boundary_punct_before(&words, 0.4), None);
        assert!(boundary_punct_before(&[], 1.5).is_none());
    }

    #[test]
    fn join_piece_first_piece_holds_trailing_punctuation() {
        let (text, pending) =
            join_piece(&[], None, None, &texts(&["And", "so"]), JoinMode::Overlap);
        assert_eq!((text.as_str(), pending), ("And so", None));
        let (text, pending) = join_piece(
            &[],
            None,
            None,
            &texts(&["hello", "you."]),
            JoinMode::Overlap,
        );
        assert_eq!((text.as_str(), pending), ("hello you", Some('.')));
    }

    #[test]
    fn join_piece_segmented_fixture_has_no_double_punctuation() {
        // `--segmented jfk.wav` joined as `... for you., ask what ...`: the
        // pending `.` plus a leading `,` both reached the page.
        let prev = texts(&["for", "you"]);
        let kept = texts(&[",", "ask", "what"]);
        let (text, pending) = join_piece(&prev, Some('.'), Some(','), &kept, JoinMode::Overlap);
        assert_eq!((text.as_str(), pending), (", ask what", None));
    }

    #[test]
    fn join_piece_live_run_keeps_non_overlap_words() {
        // Live run 1: `... for you, and what ...` ("and" is mis-heard, but the
        // join must keep it rather than drop or garble it).
        let prev = texts(&["for", "you"]);
        let kept = texts(&["and", "what"]);
        let (text, pending) = join_piece(&prev, Some(','), Some(','), &kept, JoinMode::Overlap);
        assert_eq!((text.as_str(), pending), (", and what", None));
    }

    #[test]
    fn join_piece_live_run_dedupes_repeated_word() {
        // Live run 2: `... for you. you, and what ...` (the leading `you,`
        // repeats the typed `you`).
        let prev = texts(&["for", "you"]);
        let kept = texts(&["you,", "and", "what"]);
        let (text, pending) = join_piece(&prev, Some('.'), Some('.'), &kept, JoinMode::Overlap);
        assert_eq!((text.as_str(), pending), (". and what", None));
    }

    #[test]
    fn join_piece_live_run_drops_pending_without_context_punct() {
        // Live run 3: `... country. can do ...` (a period typed mid-sentence;
        // the context decode has no punctuation, so none is typed).
        let prev = texts(&["your", "country"]);
        let kept = texts(&["can", "do"]);
        let (text, pending) = join_piece(&prev, Some('.'), None, &kept, JoinMode::Overlap);
        assert_eq!((text.as_str(), pending), (" can do", None));
    }

    #[test]
    fn join_piece_keeps_a_short_spoken_repetition() {
        let (text, _) = join_piece(
            &[],
            None,
            None,
            &texts(&["no", "no", "thanks"]),
            JoinMode::Overlap,
        );
        assert_eq!(text, "no no thanks");
    }

    #[test]
    fn join_piece_keeps_a_deliberate_repeated_phrase() {
        // The speaker really said "I agree with you" again. Repetition is
        // speech: only the narrow 1-2 word overlap at the cut is removed, not
        // an adjacent phrase inside the new audio.
        let prev = texts(&["I", "agree", "with", "you"]);
        let kept = texts(&["I", "agree", "with", "you", "again"]);
        let (text, pending) = join_piece(&prev, None, None, &kept, JoinMode::Overlap);
        assert_eq!((text.as_str(), pending), (" I agree with you again", None));

        let prev = texts(&["And", "so", "my", "fellow", "Americans"]);
        let kept = texts(&[
            "And",
            "so",
            "my",
            "fellow",
            "Americans.",
            "Ask",
            "not",
            "what",
        ]);
        let (text, pending) = join_piece(&prev, Some('.'), None, &kept, JoinMode::Overlap);
        assert_eq!(
            (text.as_str(), pending),
            (" And so my fellow Americans. Ask not what", None)
        );
    }

    #[test]
    fn join_piece_dedupes_two_word_overlap() {
        let prev = texts(&["can", "do"]);
        let kept = texts(&["Can", "do", "for"]);
        let (text, pending) = join_piece(&prev, None, None, &kept, JoinMode::Overlap);
        assert_eq!((text.as_str(), pending), (" for", None));
    }

    #[test]
    fn join_piece_disjoint_keeps_a_deliberate_repeated_word() {
        // A segment-only decode: the speaker really said "can" at the start
        // of the new phrase, so it must not be deduped.
        let prev = texts(&["we", "can"]);
        let kept = texts(&["can", "you", "hear"]);
        let (text, pending) = join_piece(&prev, None, None, &kept, JoinMode::Disjoint);
        assert_eq!((text.as_str(), pending), (" can you hear", None));
    }

    #[test]
    fn join_piece_disjoint_keeps_a_deliberate_repeated_phrase() {
        let prev = texts(&["I", "agree", "with", "you"]);
        let kept = texts(&["I", "agree", "with", "you", "again"]);
        let (text, pending) = join_piece(&prev, None, None, &kept, JoinMode::Disjoint);
        assert_eq!((text.as_str(), pending), (" I agree with you again", None));
    }

    #[test]
    fn join_piece_disjoint_types_the_previous_pending_punctuation() {
        // A segment-only decode has no context decode to replace the previous
        // piece's held period, so it must reach the page here.
        let prev = texts(&["for", "you"]);
        let kept = texts(&["And", "so"]);
        let (text, pending) = join_piece(&prev, Some('.'), None, &kept, JoinMode::Disjoint);
        assert_eq!((text.as_str(), pending), (". And so", None));
    }

    #[test]
    fn join_piece_disjoint_does_not_duplicate_or_lose_punctuation() {
        // A sentence already ended; a fresh decode's leading comma must not
        // replace the period or reach the page as ".,".
        let prev = texts(&["for", "you"]);
        let kept = texts(&[",", "and", "so"]);
        let (text, pending) = join_piece(&prev, Some('.'), None, &kept, JoinMode::Disjoint);
        assert_eq!((text.as_str(), pending), (". and so", None));
        // No previous punctuation: the leading comma is the boundary.
        let (text, pending) = join_piece(&prev, None, None, &kept, JoinMode::Disjoint);
        assert_eq!((text.as_str(), pending), (", and so", None));
        // Same clause mark on both sides is typed once.
        let (text, pending) = join_piece(&prev, Some(','), None, &kept, JoinMode::Disjoint);
        assert_eq!((text.as_str(), pending), (", and so", None));
        // Trailing punctuation stays held for the next boundary or End.
        let kept = texts(&["and", "so."]);
        let (text, pending) = join_piece(&prev, Some('.'), None, &kept, JoinMode::Disjoint);
        assert_eq!((text.as_str(), pending), (". and so", Some('.')));
    }

    #[test]
    fn join_piece_keeps_model_capitalization() {
        // No lowercasing: the context decode already capitalizes correctly
        // (lowercasing turned "Americans" into "americans" mid-sentence).
        let prev = texts(&["my", "fellow"]);
        let (text, _) = join_piece(
            &prev,
            None,
            Some(','),
            &texts(&["Americans", "ask"]),
            JoinMode::Overlap,
        );
        assert_eq!(text, ", Americans ask");
        let (text, _) = join_piece(&prev, None, Some('.'), &texts(&["Ask"]), JoinMode::Overlap);
        assert_eq!(text, ". Ask");
    }

    #[test]
    fn join_piece_leading_punctuation_becomes_boundary() {
        // `for you` + `, ask`: the kept comma sits past the boundary, so it
        // is the boundary instead of being stripped (it used to be lost).
        let prev = texts(&["for", "you"]);
        let (text, pending) =
            join_piece(&prev, None, None, &texts(&[",", "ask"]), JoinMode::Overlap);
        assert_eq!((text.as_str(), pending), (", ask", None));
        // The kept punctuation is the fresher decode, so it wins over the
        // context boundary.
        let (text, _) = join_piece(
            &prev,
            None,
            Some('.'),
            &texts(&[",", "ask"]),
            JoinMode::Overlap,
        );
        assert_eq!(text, ", ask");
        // Prefix form.
        let (text, _) = join_piece(&prev, None, None, &texts(&[",ask"]), JoinMode::Overlap);
        assert_eq!(text, ", ask");
    }

    #[test]
    fn join_piece_dedupe_exposed_punctuation_becomes_boundary() {
        // Dedupe dropping "you" exposes a standalone `,`: it becomes the
        // boundary (`, and`), never a space-separated `you , and`.
        let prev = texts(&["for", "you"]);
        let (text, pending) = join_piece(
            &prev,
            None,
            Some('.'),
            &texts(&["you", ",", "and"]),
            JoinMode::Overlap,
        );
        assert_eq!((text.as_str(), pending), (", and", None));
    }

    #[test]
    fn join_piece_deduped_to_empty_types_boundary_only() {
        let prev = texts(&["for", "you"]);
        let (text, pending) = join_piece(
            &prev,
            Some('.'),
            Some(','),
            &texts(&["you"]),
            JoinMode::Overlap,
        );
        assert_eq!((text.as_str(), pending), (",", None));
    }

    #[test]
    fn append_typed_words_skips_boundary_token() {
        let mut typed = texts(&["hello"]);
        append_typed_words(&mut typed, ", ask what");
        assert_eq!(typed, texts(&["hello", "ask", "what"]));
        append_typed_words(&mut typed, ",");
        assert_eq!(typed, texts(&["hello", "ask", "what"]));
        let mut fresh = Vec::new();
        append_typed_words(&mut fresh, "And so");
        assert_eq!(fresh, texts(&["And", "so"]));
    }
}

#[cfg(all(test, feature = "system-ort"))]
mod system_ort_tests {
    use super::*;
    use std::env::consts::{DLL_PREFIX, DLL_SUFFIX};
    use std::path::PathBuf;

    fn default_lib_name() -> PathBuf {
        PathBuf::from(format!("{DLL_PREFIX}onnxruntime{DLL_SUFFIX}"))
    }

    #[test]
    fn ort_dylib_path_uses_env_when_set() {
        let path = ort_dylib_path(Some("/opt/ort/libonnxruntime.so".into()), None, |_| true);
        assert_eq!(path, PathBuf::from("/opt/ort/libonnxruntime.so"));
    }

    #[test]
    fn ort_dylib_path_env_wins_over_bundled_lib() {
        let path = ort_dylib_path(
            Some("/opt/ort/libonnxruntime.so".into()),
            Some(Path::new("/opt/dictate")),
            |_| true,
        );
        assert_eq!(path, PathBuf::from("/opt/ort/libonnxruntime.so"));
    }

    #[test]
    fn ort_dylib_path_uses_lib_next_to_binary() {
        let dir = Path::new("/opt/dictate");
        let path = ort_dylib_path(None, Some(dir), |_| true);
        assert_eq!(path, dir.join(default_lib_name()));
    }

    #[test]
    fn ort_dylib_path_empty_env_falls_through_to_bundled_lib() {
        let dir = Path::new("/opt/dictate");
        let path = ort_dylib_path(Some("".into()), Some(dir), |_| true);
        assert_eq!(path, dir.join(default_lib_name()));
    }

    #[test]
    fn ort_dylib_path_probes_exe_dir() {
        let dir = Path::new("/opt/dictate");
        let mut probed = Vec::new();
        let path = ort_dylib_path(None, Some(dir), |p| {
            probed.push(p.to_path_buf());
            false
        });
        assert_eq!(probed, vec![dir.join(default_lib_name())]);
        assert_eq!(path, default_lib_name());
    }

    #[test]
    fn ort_dylib_path_falls_back_when_unset() {
        assert_eq!(ort_dylib_path(None, None, |_| true), default_lib_name());
    }

    #[test]
    fn ort_dylib_path_falls_back_on_empty_env() {
        let path = ort_dylib_path(Some("".into()), None, |_| true);
        assert_eq!(path, default_lib_name());
    }
}
