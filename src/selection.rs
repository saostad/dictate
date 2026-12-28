//! User choices are a compatible mode/model pair. The older `Mode` codes
//! remain an internal backend dispatch detail and are accepted for migration.
//!
//! Each language has its own profile: a shortcut, a mode and a model. The
//! English profile lives in the top-level settings (`mode`, `model`,
//! `mode_models`, `hotkey`); the Persian one in [`PersianProfile`].

use crate::config::{Mode, Settings, SpeechModel};

/// The language a shortcut dictates in. Each has its own models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub(crate) enum Language {
    #[default]
    English,
    Persian,
}
impl Language {
    /// Every language, in menu order.
    pub(crate) const ALL: [Self; 2] = [Self::English, Self::Persian];
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::English => "english",
            Self::Persian => "persian",
        }
    }
    pub(crate) const fn display_name(self) -> &'static str {
        match self {
            Self::English => "English",
            Self::Persian => "Persian",
        }
    }
    /// Only the Unix control socket parses a language name.
    #[cfg(unix)]
    pub(crate) fn parse(value: &str) -> Option<Self> {
        match value {
            "english" => Some(Self::English),
            "persian" | "farsi" => Some(Self::Persian),
            _ => None,
        }
    }
    /// Whether any model of this language supports `mode`.
    pub(crate) fn supports(self, mode: DictationMode) -> bool {
        ModelChoice::ALL
            .into_iter()
            .any(|model| model.language() == self && model.supports(mode))
    }
    /// The models of this language that support `mode`, in menu order.
    pub(crate) fn models_for(self, mode: DictationMode) -> impl Iterator<Item = ModelChoice> {
        ModelChoice::ALL
            .into_iter()
            .filter(move |model| model.language() == self && model.supports(mode))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DictationMode {
    Whole,
    Pauses,
    Live,
}
impl DictationMode {
    /// Every mode, in menu order.
    pub(crate) const ALL: [Self; 3] = [Self::Whole, Self::Pauses, Self::Live];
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
    pub(crate) fn parse(value: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|mode| mode.as_str() == value)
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
    TinyAsrPersian,
    PersianNano,
    BuzzEnglish,
    BuzzPersian,
    AvazNevis,
}
impl ModelChoice {
    /// Every model, in menu order (grouped by language).
    pub(crate) const ALL: [Self; 11] = [
        Self::Parakeet,
        Self::Fluid,
        Self::Whisper,
        Self::Nemotron,
        Self::Moonshine,
        Self::FluidPro,
        Self::BuzzEnglish,
        Self::TinyAsrPersian,
        Self::PersianNano,
        Self::BuzzPersian,
        Self::AvazNevis,
    ];
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Parakeet => "standard",
            Self::Fluid => "fluid",
            Self::FluidPro => "fluid-pro",
            Self::Whisper => "whisper",
            Self::Nemotron => "nemotron",
            Self::Moonshine => "moonshine",
            Self::TinyAsrPersian => "tinyasr-persian",
            Self::PersianNano => "persian-nano",
            Self::BuzzEnglish => "buzz-english",
            Self::BuzzPersian => "buzz-persian",
            Self::AvazNevis => "avaznevis",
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
            Self::TinyAsrPersian => SpeechModel::TinyAsrPersian.display_name(),
            Self::PersianNano => SpeechModel::PersianNano.display_name(),
            Self::BuzzEnglish => SpeechModel::BuzzEnglish.display_name(),
            Self::BuzzPersian => SpeechModel::BuzzPersian.display_name(),
            Self::AvazNevis => SpeechModel::AvazNevis.display_name(),
        }
    }
    pub(crate) const fn language(self) -> Language {
        match self {
            Self::TinyAsrPersian | Self::PersianNano | Self::BuzzPersian | Self::AvazNevis => {
                Language::Persian
            }
            _ => Language::English,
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
            Self::TinyAsrPersian => "34 MB",
            Self::PersianNano => "660 MB",
            Self::BuzzEnglish | Self::BuzzPersian => "1.65 GB",
            Self::AvazNevis => "Karaoke",
        }
    }
    pub(crate) fn menu_label(self) -> String {
        if self == Self::AvazNevis {
            format!("{} (Karaoke)", self.display_name())
        } else {
            format!("{} (~{})", self.display_name(), self.download_size())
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
            "tinyasr-persian" => Some(Self::TinyAsrPersian),
            "persian-nano" => Some(Self::PersianNano),
            "buzz-english" => Some(Self::BuzzEnglish),
            "buzz-persian" => Some(Self::BuzzPersian),
            "avaznevis" => Some(Self::AvazNevis),
            _ => None,
        }
    }
    pub(crate) const fn batch_model(self) -> Option<SpeechModel> {
        match self {
            Self::Parakeet => Some(SpeechModel::Standard),
            Self::Fluid => Some(SpeechModel::Fluid),
            Self::FluidPro => Some(SpeechModel::FluidPro),
            Self::Whisper => Some(SpeechModel::Whisper),
            Self::TinyAsrPersian => Some(SpeechModel::TinyAsrPersian),
            Self::PersianNano => Some(SpeechModel::PersianNano),
            Self::BuzzEnglish => Some(SpeechModel::BuzzEnglish),
            Self::BuzzPersian => Some(SpeechModel::BuzzPersian),
            Self::AvazNevis => Some(SpeechModel::AvazNevis),
            Self::Nemotron | Self::Moonshine => None,
        }
    }
    pub(crate) const fn supports(self, mode: DictationMode) -> bool {
        if matches!(self, Self::TinyAsrPersian) {
            return true;
        }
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

/// The English model last used in each mode, so choosing a mode brings back
/// its model. Each slot always holds an English model that supports its mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ModeModels {
    pub whole: ModelChoice,
    pub pauses: ModelChoice,
    pub live: ModelChoice,
}
impl Default for ModeModels {
    /// The model a mode uses before you ever pick one for it.
    fn default() -> Self {
        Self {
            whole: ModelChoice::Parakeet,
            pauses: ModelChoice::Parakeet,
            live: ModelChoice::Nemotron,
        }
    }
}
impl ModeModels {
    pub(crate) const fn get(self, mode: DictationMode) -> ModelChoice {
        match mode {
            DictationMode::Whole => self.whole,
            DictationMode::Pauses => self.pauses,
            DictationMode::Live => self.live,
        }
    }
    /// Remember `model` for `mode`; an incompatible pair is an error.
    pub(crate) fn set(&mut self, mode: DictationMode, model: ModelChoice) -> Result<(), String> {
        Selection::for_language(Language::English, mode, model)?;
        match mode {
            DictationMode::Whole => self.whole = model,
            DictationMode::Pauses => self.pauses = model,
            DictationMode::Live => self.live = model,
        }
        Ok(())
    }
}

/// The Persian shortcut's own mode and models. TinyASR Persian supports Whole,
/// Pauses and Live; the other Persian models support Whole and Pauses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PersianProfile {
    pub mode: DictationMode,
    /// The Persian model last used in Whole recording.
    pub whole: ModelChoice,
    /// The Persian model last used in Type at pauses.
    pub pauses: ModelChoice,
    /// The Persian model last used in Live mode.
    pub live: ModelChoice,
    /// The Persian shortcut, or [`crate::hotkey::SHORTCUT_OFF`].
    pub hotkey: String,
}
impl Default for PersianProfile {
    fn default() -> Self {
        Self {
            mode: DictationMode::Whole,
            whole: ModelChoice::TinyAsrPersian,
            pauses: ModelChoice::TinyAsrPersian,
            live: ModelChoice::TinyAsrPersian,
            hotkey: crate::hotkey::default_persian_hotkey().to_string(),
        }
    }
}
impl PersianProfile {
    /// The model remembered for `mode`.
    pub(crate) const fn model_for(&self, mode: DictationMode) -> Option<ModelChoice> {
        match mode {
            DictationMode::Whole => Some(self.whole),
            DictationMode::Pauses => Some(self.pauses),
            DictationMode::Live => Some(self.live),
        }
    }
    /// The current Persian mode and model.
    pub(crate) fn selection(&self) -> Selection {
        let model = self.model_for(self.mode).unwrap_or(self.whole);
        Selection {
            mode: self.mode,
            model,
        }
    }
    /// The selection for switching Persian to `mode`: its remembered model.
    pub(crate) fn for_mode(&self, mode: DictationMode) -> Result<Selection, String> {
        let model = self.model_for(mode).ok_or_else(|| {
            format!(
                "Persian has no {} model; choose Whole recording, Type at pauses or Live",
                mode.display_name()
            )
        })?;
        Selection::for_language(Language::Persian, mode, model)
    }
    /// Make `selection` current and remember it for its mode.
    pub(crate) fn remember(&mut self, selection: Selection) -> Result<(), String> {
        Selection::for_language(Language::Persian, selection.mode, selection.model)?;
        match selection.mode {
            DictationMode::Whole => self.whole = selection.model,
            DictationMode::Pauses => self.pauses = selection.model,
            DictationMode::Live => self.live = selection.model,
        }
        self.mode = selection.mode;
        Ok(())
    }
    /// Whether the Persian shortcut is on.
    pub(crate) fn enabled(&self) -> bool {
        !crate::hotkey::is_off(&self.hotkey)
    }
}

/// Why choosing a mode could not bring back its remembered model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ModeFallback {
    pub remembered: ModelChoice,
    pub used: ModelChoice,
}
impl ModeFallback {
    pub(crate) fn message(self) -> String {
        format!(
            "{} isn't available on this computer; using {} instead",
            self.remembered.display_name(),
            self.used.display_name()
        )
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
    /// A compatible pair whose model is in `language`.
    pub(crate) fn for_language(
        language: Language,
        mode: DictationMode,
        model: ModelChoice,
    ) -> Result<Self, String> {
        if model.language() != language {
            return Err(format!(
                "{} is not a {} model",
                model.display_name(),
                language.display_name()
            ));
        }
        Self::new(mode, model)
    }
    pub(crate) const fn language(self) -> Language {
        self.model.language()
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
    /// The selection for switching to `mode`: the model last used in that
    /// mode. When that model can't run on this platform, the mode's first
    /// available model is used and the fallback is returned so the caller can
    /// tell the user.
    pub(crate) fn for_mode(
        mode: DictationMode,
        remembered: ModeModels,
    ) -> (Self, Option<ModeFallback>) {
        let model = remembered.get(mode);
        if model.supports(mode) && model.available() {
            return (Self { mode, model }, None);
        }
        let used = Language::English
            .models_for(mode)
            .find(|candidate| candidate.available())
            .unwrap_or(ModeModels::default().get(mode));
        (
            Self { mode, model: used },
            Some(ModeFallback {
                remembered: model,
                used,
            }),
        )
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
                SpeechModel::TinyAsrPersian => ModelChoice::TinyAsrPersian,
                SpeechModel::PersianNano => ModelChoice::PersianNano,
                SpeechModel::BuzzEnglish => ModelChoice::BuzzEnglish,
                SpeechModel::BuzzPersian => ModelChoice::BuzzPersian,
                SpeechModel::AvazNevis => ModelChoice::AvazNevis,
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
    /// Also remembers the model as this mode's last-used model. A Persian
    /// selection changes only the Persian profile.
    pub(crate) fn apply(self, settings: &mut Settings) {
        if self.language() == Language::Persian {
            settings
                .persian
                .remember(self)
                .expect("a Persian Selection is always a compatible pair");
            return;
        }
        settings.mode = self.runtime_mode();
        if let Some(model) = self.model.batch_model() {
            settings.model = model;
        }
        settings
            .mode_models
            .set(self.mode, self.model)
            .expect("a Selection is always a compatible pair");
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
            ModelChoice::TinyAsrPersian,
            ModelChoice::PersianNano,
            ModelChoice::BuzzEnglish,
            ModelChoice::BuzzPersian,
            ModelChoice::AvazNevis,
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
    fn each_mode_remembers_its_last_model() {
        let mut settings = Settings::default();
        Selection::new(DictationMode::Whole, ModelChoice::Fluid)
            .unwrap()
            .apply(&mut settings);
        Selection::new(DictationMode::Pauses, ModelChoice::Whisper)
            .unwrap()
            .apply(&mut settings);
        Selection::new(DictationMode::Live, ModelChoice::Nemotron)
            .unwrap()
            .apply(&mut settings);
        let remembered = settings.mode_models;
        assert_eq!(
            Selection::for_mode(DictationMode::Whole, remembered),
            (
                Selection::new(DictationMode::Whole, ModelChoice::Fluid).unwrap(),
                None
            )
        );
        assert_eq!(
            Selection::for_mode(DictationMode::Pauses, remembered)
                .0
                .model,
            ModelChoice::Whisper
        );
        assert_eq!(
            Selection::for_mode(DictationMode::Live, remembered).0.model,
            ModelChoice::Nemotron
        );
    }
    #[test]
    fn mode_memory_rejects_incompatible_models() {
        let mut remembered = ModeModels::default();
        assert!(
            remembered
                .set(DictationMode::Live, ModelChoice::Parakeet)
                .is_err()
        );
        assert!(
            remembered
                .set(DictationMode::Whole, ModelChoice::Moonshine)
                .is_err()
        );
        assert_eq!(remembered, ModeModels::default());
    }
    #[test]
    fn unavailable_remembered_model_falls_back_visibly() {
        let remembered = ModeModels {
            live: ModelChoice::Moonshine,
            ..ModeModels::default()
        };
        let (selection, fallback) = Selection::for_mode(DictationMode::Live, remembered);
        if ModelChoice::Moonshine.available() {
            assert_eq!(selection.model, ModelChoice::Moonshine);
            assert_eq!(fallback, None);
        } else {
            assert_eq!(selection.model, ModelChoice::Nemotron);
            let fallback = fallback.unwrap();
            assert_eq!(fallback.remembered, ModelChoice::Moonshine);
            assert!(fallback.message().contains("Nemotron Streaming"));
        }
    }
    #[test]
    fn batch_model_changes_preserve_pauses() {
        let current = Selection::new(DictationMode::Pauses, ModelChoice::Whisper).unwrap();
        assert_eq!(
            current.with_model(ModelChoice::Parakeet).mode,
            DictationMode::Pauses
        );
    }

    #[test]
    fn tinyasr_persian_supports_whole_pauses_and_live() {
        let mut settings = Settings::default();
        assert_eq!(settings.persian.whole, ModelChoice::TinyAsrPersian);
        assert_eq!(settings.persian.pauses, ModelChoice::TinyAsrPersian);
        assert_eq!(settings.persian.live, ModelChoice::TinyAsrPersian);
        assert!(Language::Persian.supports(DictationMode::Live));
        for mode in DictationMode::ALL {
            let sel = Selection::for_language(Language::Persian, mode, ModelChoice::TinyAsrPersian)
                .unwrap();
            sel.apply(&mut settings);
            assert_eq!(settings.persian.selection(), sel);
        }
        // Switching from Persian Live to Persian Nano falls back to Whole.
        let nano = settings
            .persian
            .selection()
            .with_model(ModelChoice::PersianNano);
        assert_eq!(nano.mode, DictationMode::Whole);
        assert_eq!(nano.model, ModelChoice::PersianNano);
    }
}
