//! User choices are a compatible mode/model pair. The older `Mode` codes
//! remain an internal backend dispatch detail and are accepted for migration.

use crate::config::{Mode, Settings, SpeechModel};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DictationMode {
    Whole,
    Pauses,
    Live,
}
impl DictationMode {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Whole => "whole",
            Self::Pauses => "pauses",
            Self::Live => "live",
        }
    }
    pub(crate) const fn display_name(self) -> &'static str {
        match self {
            Self::Whole => "Whole recording",
            Self::Pauses => "Type at pauses",
            Self::Live => "Live",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ModelChoice {
    Parakeet,
    Fluid,
    Whisper,
    Nemotron,
    Moonshine,
    FluidPro,
    Persian,
    PersianNano,
    BuzzEnglish,
    BuzzPersian,
}
impl ModelChoice {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Parakeet => "standard",
            Self::Fluid => "fluid",
            Self::FluidPro => "fluid-pro",
            Self::Whisper => "whisper",
            Self::Nemotron => "nemotron",
            Self::Moonshine => "moonshine",
            Self::Persian => "persian",
            Self::PersianNano => "persian-nano",
            Self::BuzzEnglish => "buzz-english",
            Self::BuzzPersian => "buzz-persian",
        }
    }
    pub(crate) const fn display_name(self) -> &'static str {
        match self {
            Self::Parakeet => SpeechModel::Standard.display_name(),
            Self::Fluid => SpeechModel::Fluid.display_name(),
            Self::FluidPro => SpeechModel::FluidPro.display_name(),
            Self::Whisper => SpeechModel::Whisper.display_name(),
            Self::Nemotron => "Nemotron Streaming",
            Self::Moonshine => "Moonshine Tiny Streaming",
            Self::Persian => SpeechModel::Persian.display_name(),
            Self::PersianNano => SpeechModel::PersianNano.display_name(),
            Self::BuzzEnglish => SpeechModel::BuzzEnglish.display_name(),
            Self::BuzzPersian => SpeechModel::BuzzPersian.display_name(),
        }
    }
    pub(crate) const fn menu_group(self) -> &'static str {
        match self {
            Self::Persian | Self::PersianNano | Self::BuzzPersian => "Persian models",
            _ => "English models",
        }
    }
    /// Approximate download footprint, not runtime RAM usage.
    pub(crate) const fn download_size(self) -> &'static str {
        match self {
            Self::Parakeet => "660 MB",
            Self::Fluid => "300 MB",
            Self::Whisper => "44 MB",
            Self::Nemotron => "900 MB",
            Self::Moonshine => "62 MB including runtime",
            Self::FluidPro => "801 MB",
            Self::Persian => "2.9 GB",
            Self::PersianNano => "640 MB",
            Self::BuzzEnglish | Self::BuzzPersian => "1.65 GB",
        }
    }
    pub(crate) fn parse(value: &str) -> Option<Self> {
        match value {
            "standard" | "parakeet" => Some(Self::Parakeet),
            "fluid" => Some(Self::Fluid),
            "fluid-pro" => Some(Self::FluidPro),
            "whisper" => Some(Self::Whisper),
            "nemotron" => Some(Self::Nemotron),
            "moonshine" => Some(Self::Moonshine),
            "persian" => Some(Self::Persian),
            "persian-nano" => Some(Self::PersianNano),
            "buzz-english" => Some(Self::BuzzEnglish),
            "buzz-persian" => Some(Self::BuzzPersian),
            _ => None,
        }
    }
    pub(crate) const fn batch_model(self) -> Option<SpeechModel> {
        match self {
            Self::Parakeet => Some(SpeechModel::Standard),
            Self::Fluid => Some(SpeechModel::Fluid),
            Self::FluidPro => Some(SpeechModel::FluidPro),
            Self::Whisper => Some(SpeechModel::Whisper),
            Self::Persian => Some(SpeechModel::Persian),
            Self::PersianNano => Some(SpeechModel::PersianNano),
            Self::BuzzEnglish => Some(SpeechModel::BuzzEnglish),
            Self::BuzzPersian => Some(SpeechModel::BuzzPersian),
            Self::Nemotron | Self::Moonshine => None,
        }
    }
    pub(crate) const fn supports(self, mode: DictationMode) -> bool {
        matches!(
            (self.batch_model().is_some(), mode),
            (true, DictationMode::Whole | DictationMode::Pauses) | (false, DictationMode::Live)
        )
    }
    pub(crate) const fn available(self) -> bool {
        !matches!(self, Self::Moonshine)
            || cfg!(all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Selection {
    pub mode: DictationMode,
    pub model: ModelChoice,
}
impl Selection {
    pub(crate) fn new(mode: DictationMode, model: ModelChoice) -> Result<Self, String> {
        if !model.supports(mode) {
            return Err(format!(
                "{} does not support {}",
                model.display_name(),
                mode.display_name()
            ));
        }
        Ok(Self { mode, model })
    }
    pub(crate) fn with_model(self, model: ModelChoice) -> Self {
        let mode = if model.supports(self.mode) {
            self.mode
        } else if model.batch_model().is_some() {
            DictationMode::Whole
        } else {
            DictationMode::Live
        };
        Self { mode, model }
    }
    pub(crate) fn from_settings(settings: &Settings) -> Self {
        Self::from_runtime(settings.mode, settings.model)
    }
    pub(crate) fn from_runtime(runtime: Mode, batch: SpeechModel) -> Self {
        let mode = match runtime {
            Mode::Whole => DictationMode::Whole,
            Mode::Pauses => DictationMode::Pauses,
            Mode::Live | Mode::Moonshine => DictationMode::Live,
        };
        let model = match runtime {
            Mode::Live => ModelChoice::Nemotron,
            Mode::Moonshine => ModelChoice::Moonshine,
            _ => match batch {
                SpeechModel::Standard => ModelChoice::Parakeet,
                SpeechModel::Fluid => ModelChoice::Fluid,
                SpeechModel::FluidPro => ModelChoice::FluidPro,
                SpeechModel::Whisper => ModelChoice::Whisper,
                SpeechModel::Persian => ModelChoice::Persian,
                SpeechModel::PersianNano => ModelChoice::PersianNano,
                SpeechModel::BuzzEnglish => ModelChoice::BuzzEnglish,
                SpeechModel::BuzzPersian => ModelChoice::BuzzPersian,
            },
        };
        Self { mode, model }
    }
    pub(crate) fn runtime_mode(self) -> Mode {
        match self.mode {
            DictationMode::Whole => Mode::Whole,
            DictationMode::Pauses => Mode::Pauses,
            DictationMode::Live => {
                if self.model == ModelChoice::Moonshine {
                    Mode::Moonshine
                } else {
                    Mode::Live
                }
            }
        }
    }
    /// Apply only after the worker acknowledges its successfully loaded model.
    /// Keep the last batch model for returning from Live and startup fallback.
    pub(crate) fn apply(self, settings: &mut Settings) {
        settings.mode = self.runtime_mode();
        if let Some(model) = self.model.batch_model() {
            settings.model = model;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compatibility_matrix_and_model_changes_never_create_invalid_pairs() {
        for model in [
            ModelChoice::Parakeet,
            ModelChoice::Fluid,
            ModelChoice::FluidPro,
            ModelChoice::Whisper,
            ModelChoice::Nemotron,
            ModelChoice::Moonshine,
            ModelChoice::Persian,
            ModelChoice::PersianNano,
            ModelChoice::BuzzEnglish,
            ModelChoice::BuzzPersian,
        ] {
            for mode in [
                DictationMode::Whole,
                DictationMode::Pauses,
                DictationMode::Live,
            ] {
                assert_eq!(Selection::new(mode, model).is_ok(), model.supports(mode));
                let current = Selection::from_settings(&Settings::default());
                let next = current.with_model(model);
                assert!(next.model.supports(next.mode));
                assert_eq!(next.model, model);
            }
        }
    }
    #[test]
    fn streaming_models_are_both_live_and_preserve_the_batch_preference() {
        let mut settings = Settings {
            mode: Mode::Pauses,
            model: SpeechModel::Whisper,
            ..Settings::default()
        };
        let original = Selection::from_settings(&settings);
        for model in [ModelChoice::Nemotron, ModelChoice::Moonshine] {
            let next = original.with_model(model);
            assert_eq!(next.mode, DictationMode::Live);
            next.apply(&mut settings);
            assert_eq!(settings.model, SpeechModel::Whisper);
            assert_eq!(Selection::from_settings(&settings), next);
        }
        let returned = Selection::from_settings(&settings).with_model(ModelChoice::Fluid);
        assert_eq!(returned.mode, DictationMode::Whole);
        returned.apply(&mut settings);
        assert_eq!(settings.model, SpeechModel::Fluid);
        assert_eq!(settings.mode, Mode::Whole);
    }
    #[test]
    fn batch_model_changes_preserve_pauses() {
        let current = Selection::new(DictationMode::Pauses, ModelChoice::Whisper).unwrap();
        assert_eq!(
            current.with_model(ModelChoice::Parakeet).mode,
            DictationMode::Pauses
        );
    }
}
