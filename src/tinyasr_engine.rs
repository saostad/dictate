//! Offline Persian speech recognition powered by Telegram's TinyASR
//! (Zapformer INT4, `fa.tzf`) with Silero VAD.
//!
//! One loaded [`TinyAsrModel`] serves both Whole/Pauses transcription
//! (full-context `beam=4` with word timestamps) and Live streaming
//! (`Session`: streaming transducer + pause full-context re-decode +
//! end-of-turn detection paced by a real monotonic clock).

use std::path::Path;
use std::time::Instant;

use anyhow::Context;

use crate::asr::Word;

/// Language code inside `fa.tzf`.
const PERSIAN_LANG: &str = "fa";

/// Loaded TinyASR Persian recognizer + Silero VAD (~40–46 MB weights in RAM).
pub(crate) struct TinyAsrModel {
    models: tinyasr::Models,
}

impl TinyAsrModel {
    /// Load `fa.tzf` from `dir` together with `vad_path` (`silero_vad.onnx`),
    /// using `threads` worker threads.
    pub(crate) fn load_with_threads(
        dir: &Path,
        vad_path: &Path,
        threads: usize,
    ) -> anyhow::Result<Self> {
        let model_path = crate::model::tinyasr_persian_model_path_in(dir);
        let asr_bytes = std::fs::read(&model_path)
            .with_context(|| format!("Could not read {}", model_path.display()))?;
        let vad_bytes = std::fs::read(vad_path)
            .with_context(|| format!("Could not read {}", vad_path.display()))?;
        let mut models = tinyasr::Models::load(tinyasr::Files {
            asr: &asr_bytes,
            vad: &vad_bytes,
        })
        .map_err(|err| anyhow::anyhow!("Could not load TinyASR model: {err}"))
        .with_context(|| {
            format!(
                "Loading TinyASR Persian from {} (VAD {}) failed",
                model_path.display(),
                vad_path.display()
            )
        })?;
        drop(asr_bytes);
        drop(vad_bytes);
        models.set_threads(threads.max(1));
        if !models.langs().contains(&PERSIAN_LANG) {
            anyhow::bail!(
                "TinyASR model {} does not contain language \"{PERSIAN_LANG}\" (found {:?})",
                model_path.display(),
                models.langs()
            );
        }
        Ok(Self { models })
    }

    /// Transcribe 16 kHz mono audio in full-context mode (`beam=4`).
    pub(crate) fn transcribe(&self, samples: &[f32]) -> anyhow::Result<String> {
        let words = self.transcribe_raw_words(samples)?;
        Ok(join_tinyasr_words(&words))
    }

    /// Transcribe 16 kHz mono audio with word-level timestamps (seconds).
    pub(crate) fn transcribe_words(&self, samples: &[f32]) -> anyhow::Result<Vec<Word>> {
        let raw = self.transcribe_raw_words(samples)?;
        Ok(convert_words(&raw))
    }

    fn transcribe_raw_words(&self, samples: &[f32]) -> anyhow::Result<Vec<tinyasr::Word>> {
        if samples.is_empty() {
            return Ok(Vec::new());
        }
        let tr = tinyasr::Transcription::new(
            &self.models,
            samples,
            &[PERSIAN_LANG],
            tinyasr::DEFAULT_BEAM,
        );
        let mut out = Vec::new();
        for piece in tr {
            out.extend(piece);
        }
        Ok(out)
    }

    /// Start one Live streaming session paced by a monotonic clock, so
    /// full-context pause re-decodes never fall behind real time.
    pub(crate) fn start_session(&self) -> anyhow::Result<TinyAsrSession<'_>> {
        let started = Instant::now();
        let opts = tinyasr::Options {
            start_lang: PERSIAN_LANG.to_string(),
            clock: Some(Box::new(move || started.elapsed().as_secs_f64())),
            beam: tinyasr::DEFAULT_BEAM,
            ..tinyasr::Options::default()
        };
        let session = tinyasr::Session::new(&self.models, &[PERSIAN_LANG], opts);
        Ok(TinyAsrSession {
            session,
            had_output: false,
        })
    }
}

/// Incremental update returned by [`TinyAsrSession::push`] / [`TinyAsrSession::finish`].
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct LiveUpdate {
    /// Final text committed by this step (empty when nothing committed yet).
    pub(crate) completed: String,
    /// Current provisional text for diagnostics/logging only (never typed).
    pub(crate) partial: Option<String>,
}

/// Active Live streaming session borrowing a resident [`TinyAsrModel`].
pub(crate) struct TinyAsrSession<'m> {
    session: tinyasr::Session<'m>,
    had_output: bool,
}

impl TinyAsrSession<'_> {
    /// Feed 16 kHz mono audio and collect any newly committed text.
    pub(crate) fn push(&mut self, samples: &[f32]) -> LiveUpdate {
        let events = self.session.push(samples);
        self.apply_events(events)
    }

    /// End the recording, flush any open sentence and return the final text.
    pub(crate) fn finish(mut self) -> LiveUpdate {
        let events = self.session.finish();
        self.apply_events(events)
    }

    fn apply_events(&mut self, events: Vec<tinyasr::Event>) -> LiveUpdate {
        let mut completed = String::new();
        let mut partial = None;
        for event in events {
            match event {
                tinyasr::Event::Commit(words) => {
                    append_commit(&mut completed, &mut self.had_output, &words);
                }
                tinyasr::Event::Partial { open, tail } => {
                    let mut combined = open;
                    combined.extend(tail);
                    let text = join_tinyasr_words(&combined);
                    if !text.is_empty() {
                        partial = Some(text);
                    }
                }
                tinyasr::Event::Replace(_)
                | tinyasr::Event::Eou { .. }
                | tinyasr::Event::Language(_) => {}
            }
        }
        LiveUpdate { completed, partial }
    }
}

/// Join TinyASR words into plain text, honoring `word.join` (no leading space).
pub(crate) fn join_tinyasr_words(words: &[tinyasr::Word]) -> String {
    let mut out = String::new();
    for w in words {
        if w.text.is_empty() {
            continue;
        }
        if !out.is_empty() && !w.join && !is_leading_punct(&w.text) {
            out.push(' ');
        }
        out.push_str(&w.text);
    }
    out
}

/// Append one committed word list onto a streaming output buffer, separating
/// consecutive commits with a single space unless the first word joins onto
/// the preceding token.
fn append_commit(out: &mut String, had_output: &mut bool, words: &[tinyasr::Word]) {
    let chunk = join_tinyasr_words(words);
    if chunk.is_empty() {
        return;
    }
    let first_joins = words
        .iter()
        .find(|w| !w.text.is_empty())
        .is_some_and(|w| w.join || is_leading_punct(&w.text));
    if *had_output && !first_joins {
        out.push(' ');
    }
    out.push_str(&chunk);
    *had_output = true;
}

/// Convert TinyASR words into Dictate's [`Word`] list, merging `join: true`
/// continuations into the previous word so downstream joiners never insert a
/// space inside a single token.
fn convert_words(words: &[tinyasr::Word]) -> Vec<Word> {
    let mut out: Vec<Word> = Vec::with_capacity(words.len());
    for w in words {
        if w.text.is_empty() {
            continue;
        }
        if w.join
            && let Some(prev) = out.last_mut()
        {
            prev.text.push_str(&w.text);
            prev.end = prev.end.max(w.end);
        } else {
            out.push(Word {
                text: w.text.clone(),
                start: w.start,
                end: w.end,
            });
        }
    }
    out
}

fn is_leading_punct(text: &str) -> bool {
    let mut chars = text.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    chars.next().is_none()
        && matches!(
            first,
            '.' | ',' | '!' | '?' | ';' | ':' | ')' | '،' | '؛' | '؟'
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str, start: f32, end: f32, join: bool) -> tinyasr::Word {
        tinyasr::Word {
            text: text.to_string(),
            start,
            end,
            join,
        }
    }

    #[test]
    fn join_tinyasr_words_handles_spaces_joins_and_persian_punctuation() {
        let words = vec![
            word("سلام،", 0.0, 0.4, false),
            word("حالت", 0.4, 0.8, false),
            word("چطوره", 0.8, 1.2, false),
            word("؟", 1.2, 1.3, false),
        ];
        assert_eq!(join_tinyasr_words(&words), "سلام، حالت چطوره؟");

        let joined = vec![
            word("می‌", 0.0, 0.2, false),
            word("روم", 0.2, 0.5, true),
            word(".", 0.5, 0.6, true),
        ];
        assert_eq!(join_tinyasr_words(&joined), "می‌روم.");
    }

    #[test]
    fn append_commit_inserts_space_between_sentences_only_when_needed() {
        let mut out = String::new();
        let mut had = false;
        append_commit(&mut out, &mut had, &[word("سلام.", 0.0, 0.5, false)]);
        append_commit(&mut out, &mut had, &[word("خوبی؟", 0.6, 1.0, false)]);
        assert_eq!(out, "سلام. خوبی؟");

        let mut out2 = String::new();
        let mut had2 = false;
        append_commit(&mut out2, &mut had2, &[word("سلام", 0.0, 0.5, false)]);
        append_commit(&mut out2, &mut had2, &[word("،", 0.5, 0.6, false)]);
        append_commit(&mut out2, &mut had2, &[word("خوبی؟", 0.7, 1.0, false)]);
        assert_eq!(out2, "سلام، خوبی؟");
    }

    #[test]
    fn convert_words_merges_join_tokens_and_extends_end_time() {
        let converted = convert_words(&[
            word("کتاب", 0.1, 0.4, false),
            word("‌ها", 0.4, 0.6, true),
            word("خوبند.", 0.7, 1.1, false),
        ]);
        assert_eq!(converted.len(), 2);
        assert_eq!(converted[0].text, "کتاب‌ها");
        assert!((converted[0].start - 0.1).abs() < 1e-6);
        assert!((converted[0].end - 0.6).abs() < 1e-6);
        assert_eq!(converted[1].text, "خوبند.");
    }
}
