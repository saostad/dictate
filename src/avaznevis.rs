//! Offline AvazNevis and shared Persian vowel analysis. Karaoke owns the local weights and settings.
//! Keep one worker per loaded engine. No temporary recording or network listener.
use crate::asr::Word;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    env,
    io::{BufRead, BufReader, Write},
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::mpsc::{self, Receiver, Sender},
    time::{Duration, SystemTime},
};

const MODEL: &str = "saostad/persian-karaoke-asr";
pub(crate) const SETUP: &str = "Install Karaoke with the local AI runtime and select AvazNevis in Transcription. Process a Persian recording there to cache the models.";

pub(crate) fn paths() -> Result<(PathBuf, PathBuf)> {
    let root = env::var_os("DICTATE_AVAZNEVIS_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/Applications/Karaoke.app/Contents/Resources/app"));
    let python = env::var_os("DICTATE_AVAZNEVIS_PYTHON")
        .map(PathBuf::from)
        .or_else(|| env::home_dir().map(|p| p.join("Karaoke/runtime/ai-apple/bin/python")))
        .context(SETUP)?;
    ensure!(
        root.is_absolute()
            && root.join("karaoke/persian_asr.py").is_file()
            && python.is_absolute()
            && python.is_file(),
        "{SETUP}"
    );
    Ok((root, python))
}

pub(crate) struct Transcript {
    pub text: String,
    pub words: Vec<Word>,
    pub review: Option<Value>,
}

fn decode(value: Value) -> Result<Transcript> {
    ensure!(
        value["model"] == MODEL,
        "Unexpected recognizer. Update Karaoke."
    );
    ensure!(
        value["incomplete"] == false,
        "AvazNevis missed part of the recording. Try a shorter phrase."
    );
    let text = value["text"]
        .as_str()
        .context("Missing AvazNevis text")?
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let mut words = Vec::new();
    for row in value["words"]
        .as_array()
        .context("Missing AvazNevis word times")?
    {
        let start = row["start"].as_f64().context("Missing word start")? as f32;
        let end = row["end"].as_f64().context("Missing word end")? as f32;
        let word = row["text"].as_str().context("Missing word")?;
        ensure!(
            start >= 0.0 && end >= start && end.is_finite() && !word.is_empty(),
            "Invalid AvazNevis word"
        );
        words.push(Word {
            text: word.to_owned(),
            start,
            end,
        });
    }
    ensure!(
        words
            .iter()
            .map(|w| w.text.as_str())
            .eq(text.split_whitespace()),
        "AvazNevis returned inconsistent word timing."
    );
    Ok(Transcript {
        text,
        words,
        review: value.get("review").cloned(),
    })
}

fn frame(samples: &[f32], reference: &str, context_secs: f32) -> Result<Vec<u8>> {
    ensure!(
        !samples.is_empty() && samples.iter().all(|s| s.is_finite()),
        "Invalid AvazNevis audio"
    );
    let count = u32::try_from(samples.len()).context("Recording is too long")?;
    let length = u32::try_from(reference.len()).context("Reference too long")?;
    let mut data = Vec::with_capacity(12 + reference.len() + std::mem::size_of_val(samples));
    data.extend(length.to_le_bytes());
    data.extend(context_secs.to_le_bytes());
    data.extend_from_slice(reference.as_bytes());
    data.extend(count.to_le_bytes());
    for sample in samples {
        data.extend(sample.to_le_bytes());
    }
    Ok(data)
}

struct Worker {
    child: Child,
    requests: Option<Sender<Vec<u8>>>,
    responses: Receiver<Result<Value>>,
    timeout: Duration,
    generation: SystemTime,
}

impl Worker {
    fn start(vowels_only: bool) -> Result<Self> {
        let (root, python) = paths()?;
        let generation = root.join("karaoke").metadata()?.modified()?;
        let timeout = match env::var("DICTATE_AVAZNEVIS_TIMEOUT_SECONDS") {
            Ok(s) => s
                .parse()
                .context("Invalid DICTATE_AVAZNEVIS_TIMEOUT_SECONDS")?,
            Err(env::VarError::NotPresent) => 120u64,
            Err(env::VarError::NotUnicode(_)) => {
                anyhow::bail!("Invalid DICTATE_AVAZNEVIS_TIMEOUT_SECONDS")
            }
        };
        ensure!(
            timeout > 0,
            "DICTATE_AVAZNEVIS_TIMEOUT_SECONDS must be positive"
        );
        let mut command = Command::new(python);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x08000000); // CREATE_NO_WINDOW
        }
        let mut child = command
            .current_dir(&root)
            .args(["-c", include_str!("avaznevis_worker.py")])
            .arg(if vowels_only { "vowels" } else { "recognize" })
            .env("PYTHONPATH", root)
            .env("PYTHONSAFEPATH", "1")
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .env("PYTHONUTF8", "1")
            .env("HF_HUB_OFFLINE", "1")
            .env("TOKENIZERS_PARALLELISM", "false")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .context(SETUP)?;
        let mut input = child.stdin.take().expect("piped stdin");
        let mut output = BufReader::new(child.stdout.take().expect("piped stdout"));
        let (send, requests) = mpsc::channel::<Vec<u8>>();
        let (responses, recv) = mpsc::channel();
        std::thread::spawn(move || {
            // First response is the version handshake. Subsequent replies are one per frame.
            let mut exchange = |data: &[u8]| -> Result<Value> {
                input.write_all(data)?;
                input.flush()?;
                let mut line = String::new();
                ensure!(
                    output.read_line(&mut line)? != 0,
                    "AvazNevis stopped. {SETUP}"
                );
                serde_json::from_str(&line).context("Invalid AvazNevis response. Update Karaoke.")
            };
            for data in std::iter::once(Vec::new()).chain(requests) {
                let result = exchange(&data);
                let failed = result.is_err();
                if responses.send(result).is_err() || failed {
                    return;
                }
            }
        });
        let mut worker = Self {
            child,
            requests: Some(send),
            responses: recv,
            timeout: Duration::from_secs(timeout),
            generation,
        };
        let ready = worker.receive()?;
        ensure!(
            ready["protocol"] == 3
                && if vowels_only {
                    ready["mode"] == "vowels"
                } else {
                    ready["model"] == MODEL
                },
            "Update Karaoke to use AvazNevis."
        );
        Ok(worker)
    }
    fn receive(&mut self) -> Result<Value> {
        match self.responses.recv_timeout(self.timeout) {
            Ok(result) => result,
            Err(err) => {
                if self.child.try_wait()?.is_none() {
                    self.child.kill()?;
                }
                Err(err).context("AvazNevis stopped responding. Check Karaoke's local AI runtime.")
            }
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // Closing the channel sends EOF and lets the Python runtime release its models.
        self.requests.take();
        if let Err(e) = self.child.wait() {
            eprintln!("error: could not reap AvazNevis worker ({})", e.kind());
            crate::notify::show(
                crate::notify::Kind::Error,
                "AvazNevis",
                "Check the local Karaoke worker.",
            );
        }
    }
}

#[derive(Default)]
pub(crate) struct Recognizer(Option<Worker>);

impl Recognizer {
    pub(crate) fn load() -> Result<Self> {
        Ok(Self(Some(Worker::start(false)?)))
    }
    pub(crate) fn transcribe(&mut self, samples: &[f32]) -> Result<Transcript> {
        self.review(samples, "", 0.)
    }
    pub(crate) fn review(
        &mut self,
        samples: &[f32],
        reference: &str,
        context_secs: f32,
    ) -> Result<Transcript> {
        if samples.is_empty() {
            return Ok(Transcript {
                text: String::new(),
                words: Vec::new(),
                review: None,
            });
        }
        decode(self.request(frame(samples, reference, context_secs)?, false)?)
    }

    fn request(&mut self, data: Vec<u8>, vowels_only: bool) -> Result<Value> {
        let generation = paths()?.0.join("karaoke").metadata()?.modified()?;
        let mut worker = match self.0.take() {
            Some(worker) if worker.generation == generation => worker,
            _ => Worker::start(vowels_only)?,
        };
        worker
            .requests
            .as_ref()
            .expect("open worker")
            .send(data)
            .map_err(|_| anyhow::anyhow!("AvazNevis stopped. {SETUP}"))?;
        let reply = worker.receive()?;
        self.0 = Some(worker);
        Ok(reply)
    }
}

pub(crate) const VOWEL_SETUP: &str = "Persian vowel analysis is unavailable. Enable Persian vowels in Karaoke and check the local audio runtime.";

#[derive(Debug)]
pub(crate) struct VowelUnavailable;
impl std::fmt::Display for VowelUnavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(VOWEL_SETUP)
    }
}

/// The native recognizers supply all the words. This worker never runs AvazNevis.
#[derive(Default)]
pub(crate) struct Vowels {
    engine: Recognizer,
    pub(crate) unavailable: bool,
}

fn inserts_marks_only(original: &str, marked: &str) -> bool {
    let mut source = original.chars().peekable();
    for c in marked.chars() {
        if source.peek() == Some(&c) {
            source.next();
        } else if !matches!(c, 'َ' | 'ِ' | 'ُ' | 'ْ') {
            return false;
        }
    }
    source.next().is_none()
}

impl Vowels {
    fn run(
        &mut self,
        samples: &[f32],
        parts: &mut [&mut String],
        times: Option<&[(f32, f32)]>,
        reference: &str,
        context: f32,
    ) -> Result<Option<Value>> {
        let request = json!({"parts":parts,"times":times,"reference":reference});
        let reply = self
            .engine
            .request(frame(samples, &request.to_string(), context)?, true)?;
        let marked = reply["parts"].as_array().context(VOWEL_SETUP)?;
        ensure!(
            marked.len() == parts.len()
                && parts
                    .iter()
                    .zip(marked)
                    .all(|(a, b)| b.as_str().is_some_and(|s| inserts_marks_only(a, s))),
            "Vowel processor changed the original transcript"
        );
        if !reference.is_empty() {
            ensure!(reply["review"]["checks"].is_array(), "{VOWEL_SETUP}");
        }
        for (part, marked) in parts.iter_mut().zip(marked) {
            let text = marked.as_str().expect("validated marked text");
            if part.as_str() != text {
                **part = text.to_owned();
            }
        }
        Ok(reply.get("review").cloned())
    }

    pub(crate) fn warn(&mut self) {
        if !self.unavailable {
            eprintln!(
                "warn: fallback: true, attempted=persian_vowels, reason=analysis_unavailable, taken=original_transcript. {VOWEL_SETUP}"
            );
            crate::notify::show(
                crate::notify::Kind::Error,
                "Dictate · Persian vowels",
                "Showing the original transcription. Check Persian vowels and the local runtime in Karaoke.",
            );
        }
        self.unavailable = true;
    }

    pub(crate) fn apply(
        &mut self,
        samples: &[f32],
        parts: &mut [&mut String],
        times: Option<&[(f32, f32)]>,
        reference: &str,
        context: f32,
    ) -> Result<Option<Value>> {
        if parts.iter().all(|p| p.trim().is_empty()) || samples.is_empty() {
            return Ok(None);
        }
        match self.run(samples, parts, times, reference, context) {
            Ok(review) => {
                self.unavailable = false;
                Ok(review)
            }
            Err(error) => {
                eprintln!("error: Dictate Persian vowel analysis failed. {VOWEL_SETUP}");
                if !reference.is_empty() {
                    return Err(error.context(VowelUnavailable));
                }
                // A missing optional runtime must not lose a dictation on systems
                // that only have the selected native model installed.
                self.warn();
                Ok(None)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn vowel_worker_cannot_replace_or_reorder_native_text() {
        assert!(inserts_marks_only("متا،  اپل!", "مِتا،  اَپِل!"));
        assert!(!inserts_marks_only("متا", "میتا"));
        assert!(!inserts_marks_only("مَتا", "مِتا"));
        assert!(!inserts_marks_only("متا  اپل", "متا اپل"));
    }

    #[test]
    fn pcm_count_and_samples_are_little_endian() {
        assert_eq!(
            frame(&[0.25, -0.25], "ِ", 1.).unwrap(),
            [
                2, 0, 0, 0, 0, 0, 128, 63, 0xd9, 0x90, 2, 0, 0, 0, 0, 0, 128, 62, 0, 0, 128, 190
            ]
        );
        assert!(frame(&[f32::NAN], "", 0.).is_err());
    }

    #[test]
    fn transcript_preserves_vowels_and_rejects_other_models_and_partial_results() {
        let mut reply = json!({"model":MODEL, "text":"بِزَن\nبَریم","incomplete":false,
            "words":[{"text":"بِزَن","start":0.1,"end":0.4},{"text":"بَریم","start":0.4,"end":0.9}]});
        let result = decode(reply.clone()).unwrap();
        assert_eq!(result.text, "بِزَن بَریم");
        assert_eq!(result.words[1].text, "بَریم");
        assert_eq!(result.words[0].end, 0.4);
        reply["model"] = json!("whisper");
        assert!(decode(reply.clone()).is_err());
        reply["model"] = json!(MODEL);
        reply["incomplete"] = json!(true);
        assert!(decode(reply.clone()).is_err());
        reply["incomplete"] = json!(false);
        reply["words"][1]["text"] = json!("بِریم");
        assert!(decode(reply).is_err());
    }
}
