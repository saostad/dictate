//! Tray icon with a short menu for the daemon.
//!
//! The icon is a filled circle, grey when idle, red while recording, amber
//! while transcribing. The menu shows the live state, starts/stops/cancels
//! dictation, opens the Settings window, and quits. Menu clicks arrive as
//! `UserEvent::Menu` via a winit proxy, like hotkeys.

use anyhow::Context;
use tray_icon::menu::{CheckMenuItem, Menu, MenuId, MenuItem, PredefinedMenuItem, Submenu};
use tray_icon::{Icon, TrayIcon, TrayIconBuilder};

use crate::config::{
    DictationMode, InferenceThreads, Language, Mode, ModelChoice, Selection, UnloadAfter,
};
use crate::daemon::State;

/// Icon edge length in pixels.
pub(crate) const ICON_SIZE: u32 = 32;
/// Idle icon color: grey.
const IDLE_GREY: [u8; 4] = [158, 158, 158, 255];
/// Recording icon color: red (#E53935).
const RECORDING_RED: [u8; 4] = [229, 57, 53, 255];
/// Transcribing icon color: amber (#FFB300).
const TRANSCRIBING_AMBER: [u8; 4] = [255, 179, 0, 255];

/// README section explaining the compositor keybinds.
pub(crate) const README_USE_IT_URL: &str = "https://github.com/saostad/dictate#use-it";

/// Stable tray identity (SNI id and title), so bars can pin the icon.
pub(crate) const TRAY_ID: &str = "dictate";

/// Text of the disabled status label while a mode switch loads in the
/// background.
pub(crate) const LOADING_TEXT: &str = "dictate — Loading…";

/// Cells in the text progress bar the tray shows while a model downloads.
const DOWNLOAD_BAR_CELLS: u64 = 10;

/// Background work the tray reflects: a model switch loading, possibly
/// downloading its files first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Busy {
    /// No switch running.
    No,
    /// A switch is loading its model.
    Loading,
    /// A switch is downloading its model's files.
    Downloading(DownloadStatus),
}

/// A model download running as part of a switch: what and how far.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DownloadStatus {
    /// Display name of the model being downloaded.
    pub model: &'static str,
    /// Progress, 0–100.
    pub percent: u64,
}

/// `▰▰▰▰▱▱▱▱▱▱` for 40%: menus can't hold a real progress bar.
pub(crate) fn download_bar(percent: u64) -> String {
    let filled = (percent.min(100) * DOWNLOAD_BAR_CELLS / 100) as usize;
    let empty = DOWNLOAD_BAR_CELLS as usize - filled;
    format!("{}{}", "▰".repeat(filled), "▱".repeat(empty))
}

/// Tray status line while a model downloads, e.g.
/// `dictate — Downloading Persian Nano ▰▰▰▰▱▱▱▱▱▱ 42%`.
pub(crate) fn download_text(download: DownloadStatus) -> String {
    format!(
        "dictate — Downloading {} {} {}%",
        download.model,
        download_bar(download.percent),
        download.percent.min(100)
    )
}

/// Suffix of the Idle status label while the speech model is unloaded.
pub(crate) const UNLOADED_SUFFIX: &str = " · model unloaded";

/// Pixels, width and height of the tray icon for `state`: a filled circle in
/// the state color on a transparent background.
pub(crate) fn icon_rgba(state: State) -> (Vec<u8>, u32, u32) {
    let color = match state {
        State::Idle => IDLE_GREY,
        State::Recording => RECORDING_RED,
        State::Transcribing => TRANSCRIBING_AMBER,
    };
    let size = ICON_SIZE as i32;
    let center = size / 2;
    let radius = 12;
    let mut rgba = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let dx = x - center;
            let dy = y - center;
            if dx * dx + dy * dy <= radius * radius {
                rgba.extend_from_slice(&color);
            } else {
                rgba.extend_from_slice(&[0, 0, 0, 0]);
            }
        }
    }
    (rgba, ICON_SIZE, ICON_SIZE)
}

/// Text of the disabled status label for `state`, with the microphone in
/// use when known.
pub(crate) fn status_text(state: State, mic: Option<&str>) -> String {
    let plain = match state {
        State::Idle => "dictate — Idle",
        State::Recording => "dictate — Recording…",
        State::Transcribing => "dictate — Transcribing…",
    };
    match (state, mic) {
        (State::Idle, Some(mic)) => format!("{plain} · {mic}"),
        (_, Some(mic)) => format!("{plain} ({mic})"),
        (_, None) => plain.to_string(),
    }
}

/// Text of the start/stop item for `state`.
pub(crate) fn toggle_text(state: State) -> &'static str {
    match state {
        State::Idle => "Start dictation",
        State::Recording | State::Transcribing => "Stop dictation",
    }
}

/// Whether the mode/model/thread choices may be clicked. The daemon refuses
/// every switch while a recording runs or a model load/download is in flight.
fn choice_enabled(state: State, loading: bool) -> bool {
    state == State::Idle && !loading
}

/// Tooltip text for `state`, `mode` and the microphone in use: the status
/// (with the mic) plus the mode name, so hovering the icon shows both.
pub(crate) fn tooltip_text(state: State, mode: Mode, mic: Option<&str>) -> String {
    format!("{} ({})", status_text(state, mic), mode.display_name())
}

/// Label of the `System default` microphone menu item: with the current
/// default microphone name when known.
pub(crate) fn system_default_label(default_name: Option<&str>) -> String {
    match default_name {
        Some(name) => format!("System default ({name})"),
        None => "System default".to_string(),
    }
}

/// A settings change made from the Settings window: a checkbox toggle, a
/// mode, microphone or shortcut switch. Pure, so the confirmation text is
/// unit-testable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SettingsChange {
    Sounds(bool),
    Notifications(bool),
    Gpu(bool),
    Mode(DictationMode),
    SpeechModel(ModelChoice),
    Selection(Selection),
    InferenceThreads(crate::config::InferenceThreads),
    UnloadAfter(UnloadAfter),
    Shortcut(Language, String),
    LoadAtStart(bool),
    Microphone { id: String, name: String },
}

impl SettingsChange {
    /// Body of the Info notification confirming the change.
    pub(crate) fn notification_body(&self) -> String {
        match self {
            SettingsChange::Sounds(on) => format!("Sound cues: {}", on_off(*on)),
            SettingsChange::Notifications(on) => {
                format!("Notifications: {}", on_off(*on))
            }
            SettingsChange::Gpu(on) => {
                format!("Use GPU: {} (restart Dictate to apply)", on_off(*on))
            }
            SettingsChange::Mode(mode) => format!("Mode: {}", mode.display_name()),
            SettingsChange::SpeechModel(model) => {
                format!("Speech model: {}", model.display_name())
            }
            SettingsChange::Selection(selection) => format!(
                "{}: {} · Mode: {}",
                selection.language().display_name(),
                selection.model.display_name(),
                selection.mode.display_name()
            ),
            SettingsChange::InferenceThreads(threads) => {
                format!("Inference threads: {}", threads.display_name())
            }
            SettingsChange::LoadAtStart(on) => format!(
                "Load models when Dictate starts: {} (applies at the next start)",
                on_off(*on)
            ),
            SettingsChange::UnloadAfter(choice) => {
                format!("Free model memory: {}", choice.display_name())
            }
            SettingsChange::Shortcut(language, display) => format!(
                "{} shortcut: {}",
                language.display_name(),
                shortcut_menu_text(display)
            ),
            SettingsChange::Microphone { name, .. } => format!("Microphone: {name}"),
        }
    }

    /// Daemon-log line for the change: the key and value.
    pub(crate) fn log_line(&self) -> String {
        match self {
            SettingsChange::Sounds(on) => format!("settings: sounds = {on}"),
            SettingsChange::Notifications(on) => format!("settings: notifications = {on}"),
            SettingsChange::Gpu(on) => format!("settings: gpu = {on}"),
            SettingsChange::Mode(mode) => format!("settings: mode = {}", mode.as_str()),
            SettingsChange::SpeechModel(model) => {
                format!("settings: model = {}", model.as_str())
            }
            SettingsChange::Selection(selection) => format!(
                "settings: mode = {}, model = {}",
                selection.mode.as_str(),
                selection.model.as_str()
            ),
            SettingsChange::InferenceThreads(threads) => {
                format!("settings: inference_threads = {}", threads.as_str())
            }
            SettingsChange::UnloadAfter(choice) => {
                format!("settings: unload_after = {}", choice.as_str())
            }
            SettingsChange::Shortcut(Language::English, display) => {
                format!("settings: hotkey = {display}")
            }
            SettingsChange::Shortcut(Language::Persian, display) => {
                format!("settings: persian_hotkey = {display}")
            }
            SettingsChange::LoadAtStart(on) => format!("settings: load_models_at_start = {on}"),
            SettingsChange::Microphone { id, .. } => {
                if id.is_empty() {
                    "settings: microphone = (system default)".to_string()
                } else {
                    format!("settings: microphone = {id}")
                }
            }
        }
    }
}

/// `on`/`off` word for a toggled switch.
fn on_off(on: bool) -> &'static str {
    if on { "on" } else { "off" }
}

/// One menu click, already matched to its item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TrayAction {
    Toggle,
    Cancel,
    ToggleHttpServer,
    Settings,
    Quit,
    /// A mode together with one of its compatible models.
    Select(Selection),
    SelectInferenceThreads(InferenceThreads),
    SelectUnloadAfter(UnloadAfter),
}

/// Live HTTP server state reflected in the tray menu.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct HttpServerTrayState<'a> {
    pub running_addr: Option<&'a str>,
    pub stopping: bool,
}

/// Label for the tray menu's HTTP server start/stop item.
pub(crate) fn http_server_menu_text(state: HttpServerTrayState<'_>) -> String {
    if state.stopping {
        "Stopping HTTP server…".to_string()
    } else if let Some(addr) = state.running_addr {
        format!("Stop HTTP server ({addr})")
    } else {
        "Start HTTP server".to_string()
    }
}

/// Stable menu id of one mode + model choice.
pub(crate) fn selection_menu_id(selection: Selection) -> String {
    format!(
        "dictate-select-{}-{}",
        selection.mode.as_str(),
        selection.model.as_str()
    )
}

/// A shortcut as menus show it: its OS label, or "shortcut off".
pub(crate) fn shortcut_menu_text(display: &str) -> String {
    if crate::hotkey::is_off(display) {
        "shortcut off".to_string()
    } else {
        crate::hotkey::shortcut_label(display, cfg!(target_os = "macos"))
    }
}

/// Label of a language's submenu, naming its shortcut.
pub(crate) fn language_menu_label(language: Language, shortcut: &str) -> String {
    format!(
        "{} ({})",
        language.display_name(),
        shortcut_menu_text(shortcut)
    )
}

/// Label of a mode heading inside a language's submenu: the language's
/// current mode is marked.
pub(crate) fn mode_heading_label(mode: DictationMode, active: DictationMode) -> String {
    if mode == active {
        format!("✓ {}", mode.display_name())
    } else {
        mode.display_name().to_string()
    }
}

/// Label of one model under a mode heading, with its download size.
pub(crate) fn model_menu_label(model: ModelChoice) -> String {
    format!("    {}", model.menu_label())
}

/// One row of a language's submenu.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MenuEntry {
    Separator,
    /// A disabled mode heading.
    Heading(DictationMode),
    /// A mode + model choice.
    Choice(Selection, String),
}

/// A language's submenu rows, in menu order: each mode the language
/// supports, as a heading followed by its models.
pub(crate) fn language_menu_entries(language: Language) -> Vec<MenuEntry> {
    let mut entries = Vec::new();
    for mode in DictationMode::ALL {
        if !language.supports(mode) {
            continue;
        }
        if !entries.is_empty() {
            entries.push(MenuEntry::Separator);
        }
        entries.push(MenuEntry::Heading(mode));
        for model in language.models_for(mode) {
            let selection = Selection::new(mode, model).expect("models_for filters by mode");
            entries.push(MenuEntry::Choice(selection, model_menu_label(model)));
        }
    }
    entries
}

/// Each language's current mode + model and shortcut, as the tray shows
/// them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TrayChoices {
    /// Indexed by `Language as usize`.
    pub selections: [Selection; 2],
    /// Indexed by `Language as usize`.
    pub shortcuts: [String; 2],
}

/// The inference thread submenu choices, with stable menu ids.
pub(crate) const THREADS_MENU: [(InferenceThreads, &str, &str); 3] = [
    (
        InferenceThreads::Auto,
        "dictate-threads-auto",
        "Auto (1–2 by engine)",
    ),
    (InferenceThreads::One, "dictate-threads-1", "1 thread"),
    (
        InferenceThreads::Two,
        "dictate-threads-2",
        "2 threads (Moonshine: default)",
    ),
];

/// The idle-unload setting and whether the model is unloaded right now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MemoryStatus {
    pub unload_after: UnloadAfter,
    pub unloaded: bool,
}

/// Stable menu id of each "Free model memory" choice.
fn unload_menu_id(choice: UnloadAfter) -> String {
    format!("dictate-unload-{}", choice.as_str())
}

/// The tray icon and every menu item the daemon updates or matches.
pub(crate) struct Tray {
    icon: TrayIcon,
    status: MenuItem,
    toggle: MenuItem,
    cancel: MenuItem,
    http_server: MenuItem,
    settings: MenuItem,
    quit: MenuItem,
    language_menus: Vec<(Language, Submenu)>,
    mode_headings: Vec<(Language, DictationMode, MenuItem)>,
    selection_items: Vec<(Selection, CheckMenuItem)>,
    thread_items: Vec<(InferenceThreads, CheckMenuItem)>,
    unload_items: Vec<(UnloadAfter, CheckMenuItem)>,
}

/// Build the tray icon with its short menu, and forward menu clicks to the
/// event loop. Must run on the main thread after the loop started.
pub(crate) fn build_tray(
    state: State,
    choices: &TrayChoices,
    threads: InferenceThreads,
    unload_after: UnloadAfter,
    mic: Option<&str>,
    http_server_state: HttpServerTrayState<'_>,
    proxy: winit::event_loop::EventLoopProxy<crate::daemon::UserEvent>,
) -> anyhow::Result<Tray> {
    let menu = Menu::new();
    let status = MenuItem::with_id("dictate-status", status_text(state, mic), false, None);
    let toggle = MenuItem::with_id(
        "dictate-toggle",
        toggle_text(state),
        state != State::Transcribing,
        None,
    );
    let cancel = MenuItem::with_id(
        "dictate-cancel",
        "Cancel recording",
        state == State::Recording,
        None,
    );
    let http_server = MenuItem::with_id(
        "dictate-http-server",
        http_server_menu_text(http_server_state),
        !http_server_state.stopping,
        None,
    );
    let settings = MenuItem::with_id("dictate-settings", "Settings…", true, None);
    let quit = MenuItem::with_id("dictate-quit", "Quit dictate", true, None);
    let mut language_menus = Vec::new();
    let mut mode_headings = Vec::new();
    let mut selection_items = Vec::new();
    for language in Language::ALL {
        let selected = choices.selections[language as usize];
        let language_menu = Submenu::new(
            language_menu_label(language, &choices.shortcuts[language as usize]),
            true,
        );
        for entry in language_menu_entries(language) {
            match entry {
                MenuEntry::Separator => language_menu
                    .append(&PredefinedMenuItem::separator())
                    .context("Could not build the tray menu")?,
                MenuEntry::Heading(mode) => {
                    let heading =
                        MenuItem::new(mode_heading_label(mode, selected.mode), false, None);
                    language_menu
                        .append(&heading)
                        .context("Could not build the tray menu")?;
                    mode_headings.push((language, mode, heading));
                }
                MenuEntry::Choice(value, label) => {
                    let item = CheckMenuItem::with_id(
                        selection_menu_id(value),
                        label,
                        value.model.available(),
                        selected == value,
                        None,
                    );
                    language_menu
                        .append(&item)
                        .context("Could not build the tray menu")?;
                    selection_items.push((value, item));
                }
            }
        }
        language_menus.push((language, language_menu));
    }
    let threads_menu = Submenu::new("Inference threads", true);
    let mut thread_items = Vec::new();
    for (value, id, label) in THREADS_MENU {
        let item = CheckMenuItem::with_id(id, label, true, threads == value, None);
        threads_menu
            .append(&item)
            .context("Could not build the tray menu")?;
        thread_items.push((value, item));
    }
    let unload_menu = Submenu::new("Free model memory", true);
    let mut unload_items = Vec::new();
    for value in UnloadAfter::ALL {
        let item = CheckMenuItem::with_id(
            unload_menu_id(value),
            value.display_name(),
            true,
            unload_after == value,
            None,
        );
        unload_menu
            .append(&item)
            .context("Could not build the tray menu")?;
        unload_items.push((value, item));
    }
    menu.append(&status)
        .context("Could not build the tray menu")?;
    menu.append(&toggle)
        .context("Could not build the tray menu")?;
    menu.append(&cancel)
        .context("Could not build the tray menu")?;
    menu.append(&PredefinedMenuItem::separator())
        .context("Could not build the tray menu")?;
    for (_, language_menu) in &language_menus {
        menu.append(language_menu)
            .context("Could not build the tray menu")?;
    }
    menu.append(&PredefinedMenuItem::separator())
        .context("Could not build the tray menu")?;
    menu.append(&threads_menu)
        .context("Could not build the tray menu")?;
    menu.append(&unload_menu)
        .context("Could not build the tray menu")?;
    menu.append(&PredefinedMenuItem::separator())
        .context("Could not build the tray menu")?;
    menu.append(&http_server)
        .context("Could not build the tray menu")?;
    menu.append(&settings)
        .context("Could not build the tray menu")?;
    menu.append(&PredefinedMenuItem::separator())
        .context("Could not build the tray menu")?;
    menu.append(&quit)
        .context("Could not build the tray menu")?;
    let (rgba, width, height) = icon_rgba(state);
    let icon = Icon::from_rgba(rgba, width, height)
        .map_err(|err| anyhow::anyhow!("Internal error: tray icon pixels rejected: {err}"))?;
    let builder = TrayIconBuilder::new().with_id(TRAY_ID);
    // The title renders as text next to the icon in the macOS menu bar (and
    // is unused on Windows); only Linux/BSD show it as the SNI title.
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let builder = builder.with_title(TRAY_ID);
    let icon = builder
        .with_menu(Box::new(menu))
        .with_tooltip(tooltip_text(
            state,
            choices.selections[Language::English as usize].runtime_mode(),
            mic,
        ))
        .with_icon(icon)
        .build()
        .map_err(|err| anyhow::anyhow!("Could not create tray icon: {err}"))?;
    tray_icon::menu::MenuEvent::set_event_handler(Some(move |event| {
        if proxy
            .send_event(crate::daemon::UserEvent::Menu(event))
            .is_err()
        {
            // The event loop is closed; the daemon is shutting down.
        }
    }));
    Ok(Tray {
        icon,
        status,
        toggle,
        cancel,
        http_server,
        settings,
        quit,
        language_menus,
        mode_headings,
        selection_items,
        thread_items,
        unload_items,
    })
}

impl Tray {
    /// Refresh the icon, tooltip, label and item states after a state or
    /// settings change. While a mode switch loads in the background, the label
    /// reads Loading instead of the state. `mic` is the microphone in use,
    /// shown in the label and tooltip when known.
    pub(crate) fn sync_state(
        &self,
        state: State,
        choices: &TrayChoices,
        threads: InferenceThreads,
        memory: MemoryStatus,
        busy: Busy,
        mic: Option<&str>,
    ) -> anyhow::Result<()> {
        let loading = busy != Busy::No;
        let download = match busy {
            Busy::Downloading(download) => Some(download),
            Busy::No | Busy::Loading => None,
        };
        let (rgba, width, height) = icon_rgba(state);
        let icon = Icon::from_rgba(rgba, width, height)
            .map_err(|err| anyhow::anyhow!("Internal error: tray icon pixels rejected: {err}"))?;
        self.icon
            .set_icon(Some(icon))
            .map_err(|err| anyhow::anyhow!("Could not update the tray icon: {err}"))?;
        let tooltip = if let Some(download) = download {
            download_text(download)
        } else if loading {
            LOADING_TEXT.to_string()
        } else {
            tooltip_text(
                state,
                choices.selections[Language::English as usize].runtime_mode(),
                mic,
            )
        };
        self.icon
            .set_tooltip(Some(tooltip))
            .map_err(|err| anyhow::anyhow!("Could not update the tray tooltip: {err}"))?;
        // The macOS menu bar shows the download percentage or "Loading…"
        // beside the icon, so unavailability is visible without the menu.
        #[cfg(target_os = "macos")]
        self.icon.set_title(match busy {
            Busy::Downloading(download) => Some(format!("{}%", download.percent.min(100))),
            Busy::Loading => Some("Loading…".to_string()),
            Busy::No => None,
        });
        if let Some(download) = download {
            self.status.set_text(download_text(download));
        } else if loading {
            self.status.set_text(LOADING_TEXT);
        } else if memory.unloaded && state == State::Idle {
            self.status
                .set_text(format!("{}{UNLOADED_SUFFIX}", status_text(state, mic)));
        } else {
            self.status.set_text(status_text(state, mic));
        }
        self.toggle.set_text(toggle_text(state));
        // A switch is refused while recording/transcribing or while another
        // model load/download is running; mirror that in the menu instead of
        // accepting a click that would only notify "finish first".
        let can_switch = choice_enabled(state, loading);
        self.toggle
            .set_enabled(state != State::Transcribing && !loading);
        self.cancel.set_enabled(state == State::Recording);
        for (language, menu) in &self.language_menus {
            menu.set_text(language_menu_label(
                *language,
                &choices.shortcuts[*language as usize],
            ));
        }
        for (language, mode, heading) in &self.mode_headings {
            let selected = choices.selections[*language as usize];
            heading.set_text(mode_heading_label(*mode, selected.mode));
        }
        for (value, item) in &self.selection_items {
            item.set_checked(*value == choices.selections[value.language() as usize]);
            item.set_enabled(can_switch && value.model.available());
        }
        for (value, item) in &self.thread_items {
            item.set_checked(*value == threads);
            item.set_enabled(can_switch);
        }
        for (value, item) in &self.unload_items {
            item.set_checked(*value == memory.unload_after);
        }
        Ok(())
    }

    /// Update the tray menu's HTTP server start/stop item.
    pub(crate) fn sync_http_server(&self, http_server: HttpServerTrayState<'_>) {
        self.http_server
            .set_text(http_server_menu_text(http_server));
        self.http_server.set_enabled(!http_server.stopping);
    }

    /// Map a menu click to its action, if it came from this menu.
    pub(crate) fn match_event(&self, id: &MenuId) -> Option<TrayAction> {
        if *id == *self.toggle.id() {
            return Some(TrayAction::Toggle);
        }
        if *id == *self.cancel.id() {
            return Some(TrayAction::Cancel);
        }
        if *id == *self.http_server.id() {
            return Some(TrayAction::ToggleHttpServer);
        }
        if *id == *self.settings.id() {
            return Some(TrayAction::Settings);
        }
        if *id == *self.quit.id() {
            return Some(TrayAction::Quit);
        }
        for (selection, item) in &self.selection_items {
            if *id == *item.id() {
                return Some(TrayAction::Select(*selection));
            }
        }
        for (threads, item) in &self.thread_items {
            if *id == *item.id() {
                return Some(TrayAction::SelectInferenceThreads(*threads));
            }
        }
        for (choice, item) in &self.unload_items {
            if *id == *item.id() {
                return Some(TrayAction::SelectUnloadAfter(*choice));
            }
        }
        None
    }
}

/// Program and arguments to open a file or URL with the platform default.
pub(crate) fn open_argv(target: &str) -> (String, Vec<String>) {
    #[cfg(target_os = "windows")]
    return (
        "cmd".to_string(),
        vec![
            "/C".to_string(),
            "start".to_string(),
            String::new(),
            target.to_string(),
        ],
    );
    #[cfg(target_os = "macos")]
    return ("open".to_string(), vec![target.to_string()]);
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    return ("xdg-open".to_string(), vec![target.to_string()]);
}

/// Open a file or URL with the platform default handler (fire and forget).
pub(crate) fn open_target(target: &str) -> anyhow::Result<()> {
    let (program, args) = open_argv(target);
    std::process::Command::new(&program)
        .args(&args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .with_context(|| format!("Could not open {target} with {program}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn download_bar_fills_one_cell_per_ten_percent_and_clamps() {
        assert_eq!(download_bar(0), "▱▱▱▱▱▱▱▱▱▱");
        assert_eq!(download_bar(42), "▰▰▰▰▱▱▱▱▱▱");
        assert_eq!(download_bar(100), "▰▰▰▰▰▰▰▰▰▰");
        assert_eq!(download_bar(250), "▰▰▰▰▰▰▰▰▰▰");
    }

    #[test]
    fn download_text_names_model_bar_and_percent() {
        let text = download_text(DownloadStatus {
            model: "Persian Nano",
            percent: 42,
        });
        assert_eq!(text, "dictate — Downloading Persian Nano ▰▰▰▰▱▱▱▱▱▱ 42%");
    }

    fn center_pixel(state: State) -> [u8; 4] {
        let (rgba, width, height) = icon_rgba(state);
        assert_eq!((width, height), (32, 32));
        assert_eq!(rgba.len(), 32 * 32 * 4);
        let start = (16 * 32 + 16) * 4;
        [
            rgba[start],
            rgba[start + 1],
            rgba[start + 2],
            rgba[start + 3],
        ]
    }

    #[test]
    fn icon_is_32x32_with_state_colored_center() {
        assert_eq!(center_pixel(State::Idle), [158, 158, 158, 255]);
        assert_eq!(center_pixel(State::Recording), [229, 57, 53, 255]);
        assert_eq!(center_pixel(State::Transcribing), [255, 179, 0, 255]);
    }

    #[test]
    fn icon_corners_stay_transparent() {
        let (rgba, _, _) = icon_rgba(State::Recording);
        assert_eq!(&rgba[0..4], &[0, 0, 0, 0]);
        let end = rgba.len();
        assert_eq!(&rgba[end - 4..end], &[0, 0, 0, 0]);
    }

    #[test]
    fn language_submenus_list_their_own_models_by_mode_with_unique_ids() {
        let mut ids = std::collections::HashSet::new();
        for language in Language::ALL {
            let entries = language_menu_entries(language);
            assert!(matches!(
                entries[0],
                MenuEntry::Heading(DictationMode::Whole)
            ));
            let mut mode = None;
            for entry in &entries {
                match entry {
                    MenuEntry::Heading(heading) => mode = Some(*heading),
                    MenuEntry::Choice(selection, _) => {
                        assert_eq!(Some(selection.mode), mode);
                        assert_eq!(selection.language(), language);
                        assert!(ids.insert(selection_menu_id(*selection)));
                    }
                    MenuEntry::Separator => {}
                }
            }
            let listed = entries
                .iter()
                .filter(|entry| matches!(entry, MenuEntry::Choice(..)))
                .count();
            let compatible: usize = DictationMode::ALL
                .iter()
                .map(|mode| language.models_for(*mode).count())
                .sum();
            assert_eq!(listed, compatible, "{language:?} misses a model");
        }
        // A model that works in two modes appears under each of them.
        assert!(ids.contains("dictate-select-whole-fluid"));
        assert!(ids.contains("dictate-select-pauses-fluid"));
        assert!(!ids.contains("dictate-select-live-fluid"));
        // Persian has no Live heading.
        assert_eq!(
            language_menu_entries(Language::Persian),
            vec![
                MenuEntry::Heading(DictationMode::Whole),
                MenuEntry::Choice(
                    Selection::new(DictationMode::Whole, ModelChoice::TinyAsrPersian).unwrap(),
                    "    TinyASR Persian (~34 MB)".to_string()
                ),
                MenuEntry::Choice(
                    Selection::new(DictationMode::Whole, ModelChoice::PersianNano).unwrap(),
                    "    Persian Nano (Cohere Transcribe) (~660 MB)".to_string()
                ),
                MenuEntry::Choice(
                    Selection::new(DictationMode::Whole, ModelChoice::BuzzPersian).unwrap(),
                    "    BuzzASR Persian (~1.65 GB)".to_string()
                ),
                MenuEntry::Choice(
                    Selection::new(DictationMode::Whole, ModelChoice::AvazNevis).unwrap(),
                    "    AvazNevis (Karaoke)".to_string()
                ),
                MenuEntry::Separator,
                MenuEntry::Heading(DictationMode::Pauses),
                MenuEntry::Choice(
                    Selection::new(DictationMode::Pauses, ModelChoice::TinyAsrPersian).unwrap(),
                    "    TinyASR Persian (~34 MB)".to_string()
                ),
                MenuEntry::Choice(
                    Selection::new(DictationMode::Pauses, ModelChoice::PersianNano).unwrap(),
                    "    Persian Nano (Cohere Transcribe) (~660 MB)".to_string()
                ),
                MenuEntry::Choice(
                    Selection::new(DictationMode::Pauses, ModelChoice::BuzzPersian).unwrap(),
                    "    BuzzASR Persian (~1.65 GB)".to_string()
                ),
                MenuEntry::Choice(
                    Selection::new(DictationMode::Pauses, ModelChoice::AvazNevis).unwrap(),
                    "    AvazNevis (Karaoke)".to_string()
                ),
                MenuEntry::Separator,
                MenuEntry::Heading(DictationMode::Live),
                MenuEntry::Choice(
                    Selection::new(DictationMode::Live, ModelChoice::TinyAsrPersian).unwrap(),
                    "    TinyASR Persian (~34 MB)".to_string()
                ),
            ]
        );
    }

    #[test]
    fn menu_labels_name_the_shortcut_and_mark_the_mode() {
        assert_eq!(
            mode_heading_label(DictationMode::Live, DictationMode::Live),
            "✓ Live"
        );
        assert_eq!(
            mode_heading_label(DictationMode::Whole, DictationMode::Live),
            "Whole recording"
        );
        assert_eq!(
            language_menu_label(Language::Persian, "off"),
            "Persian (shortcut off)"
        );
        assert_eq!(language_menu_label(Language::English, "F8"), "English (F8)");
    }

    #[test]
    fn tray_id_stays_stable() {
        assert_eq!(TRAY_ID, "dictate");
    }

    #[test]
    fn status_and_toggle_texts() {
        assert_eq!(status_text(State::Idle, None), "dictate — Idle");
        assert_eq!(status_text(State::Recording, None), "dictate — Recording…");
        assert_eq!(
            status_text(State::Transcribing, None),
            "dictate — Transcribing…"
        );
        assert_eq!(toggle_text(State::Idle), "Start dictation");
        assert_eq!(toggle_text(State::Recording), "Stop dictation");
        assert_eq!(toggle_text(State::Transcribing), "Stop dictation");
    }

    #[test]
    fn status_text_shows_microphone_in_use() {
        assert_eq!(
            status_text(State::Idle, Some("Built-in Audio Analog Stereo")),
            "dictate — Idle · Built-in Audio Analog Stereo"
        );
        assert_eq!(
            status_text(State::Recording, Some("Built-in Audio Analog Stereo")),
            "dictate — Recording… (Built-in Audio Analog Stereo)"
        );
        assert_eq!(
            status_text(State::Transcribing, Some("USB Microphone")),
            "dictate — Transcribing… (USB Microphone)"
        );
    }

    #[test]
    fn system_default_label_includes_default_name() {
        assert_eq!(
            system_default_label(Some("Built-in Audio Analog Stereo")),
            "System default (Built-in Audio Analog Stereo)"
        );
        assert_eq!(system_default_label(None), "System default");
    }

    #[test]
    fn tooltip_shows_state_and_mode_name() {
        assert_eq!(
            tooltip_text(State::Idle, Mode::Whole, None),
            "dictate — Idle (Whole)"
        );
        assert_eq!(
            tooltip_text(State::Idle, Mode::Pauses, None),
            "dictate — Idle (Pauses)"
        );
        assert_eq!(
            tooltip_text(State::Recording, Mode::Live, None),
            "dictate — Recording… (Live)"
        );
        assert_eq!(
            tooltip_text(State::Transcribing, Mode::Whole, None),
            "dictate — Transcribing… (Whole)"
        );
        assert_eq!(
            tooltip_text(
                State::Idle,
                Mode::Pauses,
                Some("Built-in Audio Analog Stereo")
            ),
            "dictate — Idle · Built-in Audio Analog Stereo (Pauses)"
        );
        assert_eq!(
            tooltip_text(State::Recording, Mode::Live, Some("USB Microphone")),
            "dictate — Recording… (USB Microphone) (Live)"
        );
    }

    #[test]
    fn loading_label_text() {
        assert_eq!(LOADING_TEXT, "dictate — Loading…");
    }

    #[test]
    fn choices_are_enabled_only_when_idle_and_not_loading() {
        assert!(choice_enabled(State::Idle, false));
        assert!(!choice_enabled(State::Idle, true));
        assert!(!choice_enabled(State::Recording, false));
        assert!(!choice_enabled(State::Transcribing, false));
    }

    #[test]
    fn settings_change_confirmation_texts() {
        // The confirmation shows the per-OS label; the log keeps the raw value.
        #[cfg(target_os = "macos")]
        let shortcut_body = "English shortcut: Control+Option+D";
        #[cfg(not(target_os = "macos"))]
        let shortcut_body = "English shortcut: Ctrl+Alt+D";
        let cases = [
            (
                SettingsChange::Sounds(true),
                "Sound cues: on",
                "settings: sounds = true",
            ),
            (
                SettingsChange::Sounds(false),
                "Sound cues: off",
                "settings: sounds = false",
            ),
            (
                SettingsChange::Notifications(true),
                "Notifications: on",
                "settings: notifications = true",
            ),
            (
                SettingsChange::Notifications(false),
                "Notifications: off",
                "settings: notifications = false",
            ),
            (
                SettingsChange::Mode(DictationMode::Whole),
                "Mode: Whole recording",
                "settings: mode = whole",
            ),
            (
                SettingsChange::Mode(DictationMode::Pauses),
                "Mode: Type at pauses",
                "settings: mode = pauses",
            ),
            (
                SettingsChange::Mode(DictationMode::Live),
                "Mode: Live",
                "settings: mode = live",
            ),
            (
                SettingsChange::SpeechModel(ModelChoice::Parakeet),
                "Speech model: Parakeet TDT 0.6B v2",
                "settings: model = standard",
            ),
            (
                SettingsChange::SpeechModel(ModelChoice::Fluid),
                "Speech model: Fluid Speech Mini",
                "settings: model = fluid",
            ),
            (
                SettingsChange::Shortcut(Language::English, "Ctrl+Alt+D".to_string()),
                shortcut_body,
                "settings: hotkey = Ctrl+Alt+D",
            ),
            (
                SettingsChange::Shortcut(Language::Persian, "off".to_string()),
                "Persian shortcut: shortcut off",
                "settings: persian_hotkey = off",
            ),
            (
                SettingsChange::LoadAtStart(false),
                "Load models when Dictate starts: off (applies at the next start)",
                "settings: load_models_at_start = false",
            ),
            (
                SettingsChange::Microphone {
                    id: "pulseaudio:alsa_input.pci".to_string(),
                    name: "Built-in Audio Analog Stereo".to_string(),
                },
                "Microphone: Built-in Audio Analog Stereo",
                "settings: microphone = pulseaudio:alsa_input.pci",
            ),
            (
                SettingsChange::Microphone {
                    id: String::new(),
                    name: "System default (Built-in Audio Analog Stereo)".to_string(),
                },
                "Microphone: System default (Built-in Audio Analog Stereo)",
                "settings: microphone = (system default)",
            ),
        ];
        for (change, body, log) in cases {
            assert_eq!(change.notification_body(), body, "{change:?}");
            assert_eq!(change.log_line(), log, "{change:?}");
        }
    }

    #[test]
    fn open_argv_uses_platform_handler() {
        let (program, args) = open_argv("/tmp/settings.toml");
        #[cfg(target_os = "windows")]
        {
            assert_eq!(program, "cmd");
            assert_eq!(args, vec!["/C", "start", "", "/tmp/settings.toml"]);
        }
        #[cfg(target_os = "macos")]
        {
            assert_eq!(program, "open");
            assert_eq!(args, vec!["/tmp/settings.toml"]);
        }
        #[cfg(not(any(target_os = "windows", target_os = "macos")))]
        {
            assert_eq!(program, "xdg-open");
            assert_eq!(args, vec!["/tmp/settings.toml"]);
        }
    }

    #[test]
    fn http_server_menu_text_reflects_state() {
        assert_eq!(
            http_server_menu_text(HttpServerTrayState::default()),
            "Start HTTP server"
        );
        assert_eq!(
            http_server_menu_text(HttpServerTrayState {
                running_addr: Some("0.0.0.0:7342"),
                stopping: false,
            }),
            "Stop HTTP server (0.0.0.0:7342)"
        );
        assert_eq!(
            http_server_menu_text(HttpServerTrayState {
                running_addr: Some("0.0.0.0:7342"),
                stopping: true,
            }),
            "Stopping HTTP server…"
        );
    }
}
