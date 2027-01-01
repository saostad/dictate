//! Long-running dictation daemon, controlled over a Unix socket or hotkey.
//!
//! `dictate daemon` keeps the speech model loaded. On Unix, `dictate
//! toggle|start|stop|cancel|status` sends one line to the socket and prints the
//! one-line reply; everywhere, a global hotkey (tap to toggle, hold to talk)
//! triggers the same commands without a terminal. On Windows there is no
//! socket yet, so the daemon is hotkey-only.
//!
//! The main thread runs a windowless winit event loop. It owns the state, the
//! [`Recorder`](crate::mic::Recorder) and the hotkey manager (cpal streams are
//! not `Send` everywhere, and the manager belongs on the event-loop thread).
//! The socket accept loop runs on a thread and forwards commands as user
//! events; one worker thread owns the [`Asr`](crate::asr::Asr) and transcribes
//! audio sent over an mpsc channel.
//!
//! Every daemon line goes through [`dlog!`]: stderr, plus `<data_dir>/daemon.log`
//! when stderr is not a terminal (compositor or on-demand autostart).

/// Print one daemon line: stderr, and the log file when active (see
/// [`init_file_log`]). Same syntax as `eprintln!`. Exported so the macOS
/// event tap (`crate::modtap`) can log too.
#[macro_export]
macro_rules! dlog {
    ($($arg:tt)*) => {
        $crate::daemon::log_line(format_args!($($arg)*))
    };
}

#[cfg(unix)]
pub(crate) mod socket;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, mpsc};
use std::time::{Duration, Instant};

use anyhow::Context;
use global_hotkey::hotkey::HotKey;
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};
use winit::application::ApplicationHandler;
use winit::event::{StartCause, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::window::WindowId;

/// A control command sent by a client (one line on the socket, or one hotkey
/// press). Some variants are only constructed by the Unix socket parser and
/// the tests, hence the allowance on other systems.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(unix), allow(dead_code))]
pub(crate) enum Command {
    Toggle,
    Start,
    Stop,
    Cancel,
    Status,
}

/// Recording state of the daemon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum State {
    Idle,
    Recording,
    Transcribing,
}

/// What the accept loop must do after a state transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Action {
    None,
    StartRecording,
    StopRecording,
    CancelRecording,
}

/// Pure state machine: the next state, the action to run, and the one-line
/// reply for every (state, command) pair.
pub(crate) fn next(state: State, cmd: Command) -> (State, Action, &'static str) {
    use Action::{CancelRecording, None, StartRecording, StopRecording};
    use Command::{Cancel, Start, Status, Stop, Toggle};
    use State::{Idle, Recording, Transcribing};
    match (state, cmd) {
        (Idle, Start) | (Idle, Toggle) => (Recording, StartRecording, "ok recording"),
        (Idle, Stop) => (Idle, None, "err not recording"),
        (Idle, Cancel) | (Idle, Status) => (Idle, None, "ok idle"),
        (Recording, Start) => (Recording, None, "err already recording"),
        (Recording, Stop) | (Recording, Toggle) => (Transcribing, StopRecording, "ok transcribing"),
        (Recording, Cancel) => (Idle, CancelRecording, "ok cancelled"),
        (Recording, Status) => (Recording, None, "ok recording"),
        (Transcribing, Status) => (Transcribing, None, "ok transcribing"),
        (Transcribing, Start)
        | (Transcribing, Stop)
        | (Transcribing, Toggle)
        | (Transcribing, Cancel) => (Transcribing, None, "err busy transcribing"),
    }
}

/// Display name of the default microphone in a listing, if any. Pure, for
/// the tray labels and tests.
fn default_mic_name(mics: &[crate::mic::Mic]) -> Option<String> {
    mics.iter()
        .find(|mic| mic.is_default)
        .map(|mic| mic.name.clone())
}

/// Display name of the selected microphone: the selection when it is listed,
/// else the default (what the next recording will use). Pure, for the tray
/// labels and tests.
fn selected_mic_name(selected: &str, mics: &[crate::mic::Mic]) -> Option<String> {
    if !selected.is_empty()
        && let Some(mic) = mics.iter().find(|mic| mic.id == selected)
    {
        return Some(mic.name.clone());
    }
    default_mic_name(mics)
}

/// True when a refreshed microphone listing changed (device ids or the
/// default), so the cached recording device must be re-resolved. Pure, for
/// tests. Names are display-only and don't affect the cache.
fn mic_listing_changed(old: &[crate::mic::Mic], new: &[crate::mic::Mic]) -> bool {
    if old.len() != new.len() {
        return true;
    }
    old.iter()
        .zip(new.iter())
        .any(|(before, after)| before.id != after.id || before.is_default != after.is_default)
}

/// Run `hyprctl binds -j` and format the binds mentioning dictate
/// (`Super+Alt+D — Toggle dictate` lines). Only called on Hyprland.
pub(crate) fn query_hyprland_binds() -> anyhow::Result<Vec<String>> {
    let output = std::process::Command::new("hyprctl")
        .args(["binds", "-j"])
        .output()
        .map_err(|err| anyhow::anyhow!("Could not list Hyprland shortcuts: {err}"))?;
    if !output.status.success() {
        let detail = String::from_utf8_lossy(&output.stderr);
        let detail = detail.trim();
        let detail = if detail.is_empty() {
            output.status.to_string()
        } else {
            detail.to_string()
        };
        return Err(anyhow::anyhow!(
            "Could not list Hyprland shortcuts: {detail}"
        ));
    }
    let stdout = String::from_utf8(output.stdout)
        .map_err(|err| anyhow::anyhow!("Could not list Hyprland shortcuts: {err}"))?;
    let binds = crate::settings_ui::page::parse_hyprland_binds(&stdout);
    Ok(crate::settings_ui::page::format_hyprland_binds(&binds))
}

/// One unit of work for the transcription worker.
pub(crate) enum Job {
    /// Whole recording at 16 kHz (whole mode): today's exact path.
    Full(Vec<f32>),
    /// One pause segment at 16 kHz plus its left context (pauses mode).
    Segment(crate::segment::Segment),
    /// End of a pauses recording: whole-recording duration plus the moment
    /// Stop was handled, so the worker can log latency after release.
    End {
        total_seconds: f32,
        stop_time: Instant,
    },
    /// 16 kHz audio for the Live engine (live mode, arbitrary length); the
    /// worker buffers it into model chunks.
    LiveChunk(Vec<f32>),
    /// End of a Live recording: the moment Stop was handled, so the worker
    /// can log latency after release.
    LiveEnd { stop_time: Instant },
    /// Begin a Moonshine recording: discard a stream left open by a failed
    /// or cancelled recording and reset the per-recording cursor/stats. The
    /// first chunk then opens a fresh native stream lazily.
    MoonshineStart,
    /// 16 kHz audio for Live dictation with Moonshine.
    MoonshineChunk(Vec<f32>),
    /// End of a Moonshine recording: duration and the moment Stop was
    /// handled. The worker stops the stream, types the final phrase, then
    /// acks `WorkerDone`.
    MoonshineEnd {
        total_seconds: f32,
        stop_time: Instant,
    },
    /// Begin a Persian Live (TinyASR) recording: opens a streaming `Session`
    /// paced by a real monotonic clock on the resident TinyASR model.
    TinyAsrStart,
    /// 16 kHz audio for Persian Live dictation with TinyASR.
    TinyAsrChunk(Vec<f32>),
    /// End of a Persian Live (TinyASR) recording: flushes the session, types
    /// any final text, then acks `WorkerDone`.
    TinyAsrEnd {
        total_seconds: f32,
        stop_time: Instant,
    },
    /// Discard a pauses/Live/Moonshine recording; already-typed text stays.
    Cancel,
    /// Swap in a freshly loaded Whole/Pauses speech model (a Settings-page
    /// mode or speech-model switch); drops the Live model, then acks
    /// [`UserEvent::ModeSwapped`].
    SwapAsr(crate::asr::Asr),
    /// Swap in a freshly loaded Live model (a Settings-page switch to live);
    /// drops the Whole/Pauses model, then acks [`UserEvent::ModeSwapped`].
    SwapLive(crate::live::Live),
    /// Swap in the Moonshine runtime/model (a switch to moonshine); drops the
    /// other models, then acks [`UserEvent::ModeSwapped`].
    SwapMoonshine(crate::moonshine::Moonshine),
    /// The language of the recording that starts next: its Whole/Pauses
    /// jobs use that language's model. Sent before the recording's audio.
    Use(crate::config::Language),
    /// Free one language's speech model after the idle time set in Settings.
    Unload(crate::config::Language),
    /// Load back the English model freed by [`Job::Unload`] (or not loaded at
    /// startup); sent when a recording starts, so its audio queues behind the
    /// load instead of being lost.
    Reload,
    /// Load this Persian model unless it is already loaded. `announce` shows
    /// "loaded" once it is ready (a recording is waiting for it).
    LoadPersian {
        model: crate::config::SpeechModel,
        announce: bool,
    },
    /// Swap in a freshly loaded Persian model (a Persian model switch), then
    /// ack [`UserEvent::ModeSwapped`].
    SwapPersian(crate::asr::Asr, crate::config::SpeechModel),
}

impl std::fmt::Debug for Job {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The models are not `Debug`; variant names are enough for logs.
        let name = match self {
            Job::Full(_) => "Full",
            Job::Segment(_) => "Segment",
            Job::End { .. } => "End",
            Job::LiveChunk(_) => "LiveChunk",
            Job::LiveEnd { .. } => "LiveEnd",
            Job::MoonshineStart => "MoonshineStart",
            Job::MoonshineChunk(_) => "MoonshineChunk",
            Job::MoonshineEnd { .. } => "MoonshineEnd",
            Job::TinyAsrStart => "TinyAsrStart",
            Job::TinyAsrChunk(_) => "TinyAsrChunk",
            Job::TinyAsrEnd { .. } => "TinyAsrEnd",
            Job::Cancel => "Cancel",
            Job::SwapAsr(_) => "SwapAsr",
            Job::SwapLive(_) => "SwapLive",
            Job::SwapMoonshine(_) => "SwapMoonshine",
            Job::Use(_) => "Use",
            Job::Unload(_) => "Unload",
            Job::Reload => "Reload",
            Job::LoadPersian { .. } => "LoadPersian",
            Job::SwapPersian(..) => "SwapPersian",
        };
        write!(f, "{name}")
    }
}

/// Control message for a feeder thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FeederCmd {
    Stop,
    Cancel,
}

/// A running feeder thread (pauses/live mode, while Recording only). The
/// pauses thread hands the Vad back on exit (`None` when feeder setup
/// consumed it); the daemon reuses one Vad across recordings.
enum FeederSession {
    Pauses {
        control_tx: mpsc::Sender<FeederCmd>,
        thread: Option<std::thread::JoinHandle<Option<crate::vad::Vad>>>,
    },
    Live {
        control_tx: mpsc::Sender<FeederCmd>,
        thread: Option<std::thread::JoinHandle<()>>,
    },
    Moonshine {
        control_tx: mpsc::Sender<FeederCmd>,
        thread: Option<std::thread::JoinHandle<()>>,
    },
    TinyAsr {
        control_tx: mpsc::Sender<FeederCmd>,
        thread: Option<std::thread::JoinHandle<()>>,
    },
}

/// Effective dictation mode (settings file + `DICTATE_MODE`).
fn dictation_mode() -> crate::config::Mode {
    crate::config::mode()
}

/// Events handled on the daemon's event-loop thread.
#[derive(Debug)]
pub(crate) enum UserEvent {
    /// A command from a socket client; the reply goes back on the channel.
    #[cfg(unix)]
    Command(Command, crate::config::Language, mpsc::Sender<String>),
    /// The worker finished one transcription; back to Idle.
    WorkerDone,
    /// A global hotkey press or release.
    HotKey(GlobalHotKeyEvent),
    /// A modifier-chord press, release or interruption (macOS only; never
    /// sent on other systems).
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    Chord(crate::config::Language, crate::hotkey::ChordEvent),
    /// A tray menu click.
    Menu(tray_icon::menu::MenuEvent),
    /// The worker swapped in a pending mode switch's model; the switch can
    /// complete (save, notify).
    ModeSwapped,
    /// A background mode switch failed; already logged + notified, so the
    /// event loop only clears the loading state.
    ModeSwitchFailed,
    /// Open the Settings window (`dictate settings` from the socket, or the
    /// tray `Settings…` item — both go through this event on every OS).
    OpenSettings,
    /// Background mode-switch progress changed; repaint the Settings window
    /// if it is open.
    SettingsRefresh,
    /// Periodic wake-up to free the speech model once it has been idle for
    /// the time set in Settings.
    IdleTick,
    #[cfg(target_os = "linux")]
    WaylandShortcut(u64, crate::wayland_shortcut::Event),
    #[cfg(target_os = "linux")]
    WaylandShortcutInstalled(crate::config::Language, String, Result<PathBuf, String>),
    #[cfg(target_os = "linux")]
    SetShortcut(String, mpsc::Sender<String>),
    #[cfg(unix)]
    SetConfig(crate::settings_ui::page::PageAction, mpsc::Sender<String>),
    /// The embedded HTTP server thread exited (clean stop or runtime error).
    HttpServerStopped(u64, Result<(), String>),
}

/// Progress of a background model switch, shared between the loader thread and
/// the Settings page (which shows it inline; the tray label shows Loading).
#[derive(Debug, Clone, Default)]
pub(crate) struct SwitchProgress {
    /// Model download progress, 0–100.
    pub percent: u64,
    /// The Live speed check is running now.
    pub checking_speed: bool,
    /// The last Live speed-check outcome this session, if one ran.
    pub last_check: Option<LiveSpeedCheck>,
}

/// One Live speed-check outcome: measured ms per 560 ms chunk, and whether
/// the machine is fast enough for Live mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LiveSpeedCheck {
    pub ms: u64,
    pub fast: bool,
}

impl LiveSpeedCheck {
    /// Build from a benchmark median: measured ms plus the speed-gate verdict.
    pub(crate) fn new(median: Duration) -> Self {
        Self {
            ms: median.as_millis().min(u128::from(u64::MAX)) as u64,
            fast: crate::live::is_fast_enough(median),
        }
    }
}

/// Lock the shared switch progress. A poisoned lock yields its value: a
/// panicked loader thread already failed the switch loudly.
fn lock_progress(progress: &Mutex<SwitchProgress>) -> MutexGuard<'_, SwitchProgress> {
    progress
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// A validated mode/model pair, committed only after the worker swaps models.
pub(crate) type SwitchTarget = crate::config::Selection;

/// A model switch running on a background thread (the event loop stays
/// responsive). While one is in flight the tray label reads Loading and start
/// requests are refused.
struct ModelSwitch {
    /// What the switch changes.
    target: SwitchTarget,
    /// The target model's files are downloading first.
    downloading: bool,
    /// Started by the first Persian dictation, to fetch a model that was
    /// never downloaded (nothing was chosen, so the confirmation differs).
    first_use: bool,
}

/// Daemon log file, opened when stderr is not a terminal.
static LOG_FILE: std::sync::Mutex<Option<std::fs::File>> = std::sync::Mutex::new(None);

/// Pure daemon-log path: `<data_dir>/daemon.log`.
pub(crate) fn daemon_log_path_for(data_dir: &Path) -> PathBuf {
    data_dir.join("daemon.log")
}

/// Path of the daemon log file.
pub(crate) fn daemon_log_path() -> anyhow::Result<PathBuf> {
    let dirs = directories::ProjectDirs::from("", "", "dictate")
        .ok_or_else(|| anyhow::anyhow!("Could not find a home/data directory for this user"))?;
    Ok(daemon_log_path_for(dirs.data_dir()))
}

/// Start mirroring daemon lines to the log file when stderr is not a
/// terminal (autostarted daemons). Failures warn on stderr and keep
/// stderr-only logging. Skipped when the on-demand client already redirects
/// stderr to the log file (then every line, including panics, is logged via
/// the file descriptor and mirroring would duplicate it).
pub(crate) fn init_file_log() {
    use std::io::IsTerminal;
    if std::io::stderr().is_terminal()
        || std::env::var("DICTATE_STDERR_IS_LOG").as_deref() == Ok("1")
    {
        return;
    }
    let path = match daemon_log_path() {
        Ok(path) => path,
        Err(err) => {
            eprintln!("warning: could not open the daemon log: {err:#}");
            return;
        }
    };
    if let Some(parent) = path.parent()
        && let Err(err) = std::fs::create_dir_all(parent)
    {
        eprintln!(
            "warning: could not open daemon log {}: {err:#}",
            path.display()
        );
        return;
    }
    match std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        Ok(file) => {
            if let Ok(mut slot) = LOG_FILE.lock() {
                *slot = Some(file);
            }
        }
        Err(err) => eprintln!(
            "warning: could not open daemon log {}: {err:#}",
            path.display()
        ),
    }
}

/// Print one daemon line to stderr, and to the log file when active.
pub(crate) fn log_line(args: std::fmt::Arguments<'_>) {
    eprintln!("{args}");
    mirror_to_log(&args.to_string());
}

/// Append one already-printed line to the log file, when active. A failed
/// lock or write is skipped: stderr already shows the line.
pub(crate) fn mirror_to_log(line: &str) {
    use std::io::Write;
    let Ok(mut slot) = LOG_FILE.lock() else {
        return;
    };
    if let Some(file) = slot.as_mut()
        && writeln!(file, "{line}").is_err()
    {
        // The line is already on stderr; nothing more can be done.
    }
}

/// How long a crash waits for its notification before the process aborts.
const PANIC_NOTICE_WAIT: Duration = Duration::from_secs(2);

/// Record a panic before the process dies. Release builds abort on panic
/// and the menu bar app's stderr goes nowhere, so without this a crash
/// leaves no trace: log what panicked and where to the daemon log, then show
/// a notification (waiting at most [`PANIC_NOTICE_WAIT`] so a stuck
/// notification can't keep a broken process alive).
fn install_panic_report() {
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let payload = info
            .payload()
            .downcast_ref::<&str>()
            .map(|text| (*text).to_string())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "unknown panic".to_string());
        let location = info
            .location()
            .map(|place| format!("{}:{}", place.file(), place.line()))
            .unwrap_or_else(|| "unknown location".to_string());
        let thread = std::thread::current();
        let thread = thread.name().unwrap_or("unnamed");
        let line = format!("error: dictate crashed: {payload} (at {location}, thread {thread})");
        // try_lock: the panicking thread may already hold the log lock.
        if let Ok(mut slot) = LOG_FILE.try_lock()
            && let Some(file) = slot.as_mut()
        {
            use std::io::Write;
            if writeln!(file, "{line}").is_err() {
                // stderr below is the last place left to report it.
            }
        }
        default_hook(info);
        let (done, waited) = mpsc::channel();
        std::thread::spawn(move || {
            crate::notify::show_now(
                crate::notify::Kind::Error,
                "dictate crashed",
                "dictate hit an internal error and has to close. Details are in the daemon log; reopen dictate to keep dictating.",
            );
            if done.send(()).is_err() {
                // The panicking thread stopped waiting; nothing to tell it.
            }
        });
        if waited.recv_timeout(PANIC_NOTICE_WAIT).is_err() {
            // Timed out or the notifier died: abort anyway, the log has it.
        }
    }));
}

/// Run `dictate daemon`. A fatal startup failure is mirrored to the log
/// file too (its stderr twin is printed by `main`).
pub(crate) fn run_daemon(background: bool) -> anyhow::Result<()> {
    detach_console(background);
    init_file_log();
    install_panic_report();
    repair_autostart();
    run_daemon_inner().map_err(|err| {
        mirror_to_log(&format!("error: {err:#}"));
        // A background launch (login, Start menu) or the macOS app has no
        // console to show it.
        if background || !std::io::IsTerminal::is_terminal(&std::io::stderr()) {
            crate::notify::show_now(
                crate::notify::Kind::Error,
                "dictate could not start",
                &format!("{err:#}"),
            );
        }
        err
    })
}

/// Detach from the console for login launches (`daemon --background`); a
/// no-op on other platforms and without the flag.
#[cfg(target_os = "windows")]
fn detach_console(background: bool) {
    if background {
        // SAFETY: FreeConsole only detaches this process from its console; it
        // has no preconditions and its return value needs no handling here.
        unsafe { FreeConsole() };
    }
}

/// Detach from the console for login launches (`daemon --background`); a
/// no-op on other platforms and without the flag.
#[cfg(not(target_os = "windows"))]
fn detach_console(_background: bool) {}

/// Whether this is the only daemon in the session (Windows). Holds a named
/// mutex for the life of the process; a second launch (Start menu while the
/// login launch runs) finds it taken. A failure to check counts as only.
#[cfg(target_os = "windows")]
fn first_daemon_instance() -> bool {
    const ERROR_ALREADY_EXISTS: u32 = 183;
    let name: Vec<u16> = "Local\\dictate-daemon\0".encode_utf16().collect();
    // SAFETY: `name` is a NUL-terminated UTF-16 string that outlives the call;
    // null attributes are allowed. The handle is deliberately never closed, so
    // the mutex lives as long as this process.
    let handle = unsafe { CreateMutexW(std::ptr::null(), 0, name.as_ptr()) };
    // SAFETY: GetLastError has no preconditions.
    !handle.is_null() && unsafe { GetLastError() } != ERROR_ALREADY_EXISTS
}

#[cfg(target_os = "windows")]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn FreeConsole() -> i32;
    fn CreateMutexW(
        attributes: *const std::ffi::c_void,
        initial_owner: i32,
        name: *const u16,
    ) -> *mut std::ffi::c_void;
    fn GetLastError() -> u32;
}

/// Self-repair: when start-at-login is on but the entry points at a different
/// executable (the binary was moved), rewrite it for this one. A check or
/// rewrite failure is logged and never stops the daemon.
fn repair_autostart() {
    match crate::autostart::status() {
        Ok(state) if state.enabled && state.stale => match crate::autostart::enable() {
            Ok(()) => match std::env::current_exe() {
                Ok(exe) => dlog!("autostart: updated entry to {}", exe.display()),
                Err(_) => dlog!("autostart: updated the start-at-login entry"),
            },
            Err(err) => dlog!("error: Could not update the start-at-login entry: {err:#}"),
        },
        Ok(_) => {}
        Err(err) => dlog!("error: Could not check the start-at-login entry: {err:#}"),
    }
}

/// Load the model, bind the socket (Unix), serve commands.
fn run_daemon_inner() -> anyhow::Result<()> {
    // First, before any notification thread can race the event loop.
    crate::notify::init_on_main_thread();
    crate::whisper_device::daemon_started();
    let (file_settings, settings_problem) = crate::config::load();
    // Read before the migration rewrites the file.
    let replaced_persian_2b = settings_problem.is_none() && crate::config::names_persian_2b();
    if settings_problem.is_none() {
        match crate::config::migrate_selection(&file_settings) {
            Ok(Some(backup)) => {
                dlog!(
                    "Migrated mode/model settings; previous config: {}",
                    backup.display()
                );
                if backup
                    .to_string_lossy()
                    .contains(crate::config::PERSIAN_PROFILE_MIGRATION)
                {
                    let (migrated, _) = crate::config::load();
                    crate::notify::show(
                        crate::notify::Kind::Info,
                        "dictate: Persian now has its own shortcut",
                        &format!(
                            "{} moved to the Persian shortcut ({}). English uses {}. Change either in Settings.",
                            migrated.persian.selection().model.display_name(),
                            crate::tray::shortcut_menu_text(&migrated.persian.hotkey),
                            crate::config::Selection::from_settings(&migrated)
                                .model
                                .display_name()
                        ),
                    );
                }
            }
            Ok(None) => {}
            Err(err) => dlog!("Could not migrate mode/model settings: {err:#}"),
        }
    }
    crate::config::init_effective(&file_settings);
    // Must run before the worker or any other thread starts: Moonshine's
    // single-thread flag is read by the native runtime when it creates its
    // ONNX Runtime sessions, and the pinned C API has no per-session knob.
    // Auto uses Moonshine's single-thread mode; Whisper keeps its own exact
    // 1/2 API setting.
    crate::moonshine::configure_threads(crate::moonshine::Threads::for_setting(
        crate::config::inference_threads(),
    ));
    if replaced_persian_2b {
        dlog!(
            "warning: fallback: true; the settings name Persian 2B, which was removed from Dictate; using Persian Nano"
        );
        crate::notify::show(
            crate::notify::Kind::Info,
            "dictate: Persian 2B was replaced by Persian Nano",
            "Persian Nano is smaller, faster and was more accurate in our tests. You don't need to do anything.",
        );
    }
    if let Some(problem) = settings_problem {
        let message = format!("{problem} Using defaults.");
        dlog!("error: {message}");
        crate::notify::show(
            crate::notify::Kind::Error,
            "dictate: settings file has an error",
            &message,
        );
    }
    #[cfg(target_os = "windows")]
    if !first_daemon_instance() {
        dlog!("dictate is already running; exiting");
        crate::notify::show_now(
            crate::notify::Kind::Info,
            "dictate is already running",
            "Use its icon in the system tray.",
        );
        return Ok(());
    }
    // Env wins; an unset or empty DICTATE_HOTKEY falls back to the file.
    let mac = cfg!(target_os = "macos");
    let hotkey = match std::env::var("DICTATE_HOTKEY").ok() {
        Some(value) if !value.is_empty() => crate::hotkey::resolve_hotkey(Some(&value), mac)
            .map_err(|message| anyhow::anyhow!("{message}"))?,
        _ => crate::hotkey::resolve_file_hotkey(&file_settings.hotkey, mac)
            .map_err(|message| anyhow::anyhow!("{message}"))?,
    };
    let persian_hotkey = resolve_persian_hotkey(&file_settings.persian.hotkey, &hotkey.display);
    let load_start = Instant::now();
    let switch_progress = Arc::new(Mutex::new(SwitchProgress::default()));
    let preload = file_settings.load_models_at_start;
    let (models, live_fallback, initially_unloaded) = if preload {
        let loading_notice =
            crate::notify::delayed_status(BUSY_NOTICE_DELAY, "Loading the speech model…");
        let (models, live_fallback) = load_daemon_models(dictation_mode(), &switch_progress)?;
        drop(loading_notice);
        (models, live_fallback, None)
    } else {
        dlog!("Models load on first use (load_models_at_start = false)");
        (
            WorkerModels::empty(),
            false,
            Some(ResidentModel::for_mode(dictation_mode())),
        )
    };
    #[cfg(unix)]
    let socket_file = {
        let path = socket::socket_path()?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!(
                    "Could not create daemon socket directory {}",
                    parent.display()
                )
            })?;
        }
        path
    };
    #[cfg(unix)]
    let listener = socket::bind_listener(&socket_file)?;
    // Ready only once the final model is loaded and the socket is bound, so
    // the line never precedes a fallback load or a missing socket.
    if preload {
        dlog!(
            "model loaded in {} ms. Ready: run \"dictate toggle\" to start/stop recording.",
            load_start.elapsed().as_millis()
        );
    } else {
        dlog!("Ready: run \"dictate toggle\" to start/stop recording.");
    }
    crate::notify::show_status("Ready to dictate.");
    let mut builder = EventLoop::<UserEvent>::with_user_event();
    // Menu bar app: tray icon only, no Dock icon or app menu.
    #[cfg(target_os = "macos")]
    {
        use winit::platform::macos::{ActivationPolicy, EventLoopBuilderExtMacOS};
        builder.with_activation_policy(ActivationPolicy::Accessory);
    }
    let event_loop = builder
        .build()
        .context("Could not start the daemon event loop")?;
    let (to_worker, worker_rx) = mpsc::channel::<Job>();
    let worker_proxy = event_loop.create_proxy();
    let loaded_asr_model = models.asr.as_ref().map(|_| crate::config::speech_model());
    let worker = std::thread::spawn(move || {
        transcribe_worker(worker_rx, worker_proxy, models, initially_unloaded)
    });
    #[cfg(unix)]
    {
        let socket_proxy = event_loop.create_proxy();
        std::thread::spawn(move || socket::serve_socket(listener, socket_proxy));
    }
    #[cfg(not(unix))]
    dlog!(
        "Socket commands (dictate toggle/start/stop) are not available on Windows yet; use the hotkey."
    );
    let mut app = DaemonApp::new(
        to_worker,
        worker,
        file_settings,
        live_fallback,
        loaded_asr_model,
        switch_progress,
        event_loop.create_proxy(),
    );
    app.models_unloaded = !preload;
    if preload && app.settings.persian.enabled() {
        // In the background: Ready (and English) never waits for it.
        app.load_persian(false);
    }
    let mut shortcuts = vec![(crate::config::Language::English, hotkey)];
    match persian_hotkey {
        Some(config) => shortcuts.push((crate::config::Language::Persian, config)),
        None => {
            app.hotkey_display[crate::config::Language::Persian as usize] =
                crate::hotkey::SHORTCUT_OFF.to_string();
        }
    }
    setup_hotkey(&event_loop, shortcuts, &mut app);
    if app.settings.server.enabled {
        app.start_http_server(true);
    }
    delete_replaced_persian_models(app.persian_model_in_use());
    start_persian_nano_update(app.persian_model_in_use());
    spawn_idle_ticker(event_loop.create_proxy());
    let result = event_loop
        .run_app(&mut app)
        .context("The daemon event loop failed");
    app.shutdown_http_server();
    #[cfg(target_os = "linux")]
    if let Some(portal) = app.wayland_portal.take() {
        portal.shutdown();
    }
    #[cfg(unix)]
    socket::remove_socket_file(&socket_file);
    result
}

/// How often the daemon checks whether the speech model has idled long
/// enough to free it (the shortest choice is 5 minutes).
const IDLE_CHECK_INTERVAL: Duration = Duration::from_secs(30);

/// Wake the event loop every [`IDLE_CHECK_INTERVAL`] for the idle unload
/// check; the thread ends with the event loop.
fn spawn_idle_ticker(proxy: EventLoopProxy<UserEvent>) {
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(IDLE_CHECK_INTERVAL);
            if proxy.send_event(UserEvent::IdleTick).is_err() {
                break;
            }
        }
    });
}

/// A Persian Nano update is downloading.
static NANO_UPDATE_RUNNING: AtomicBool = AtomicBool::new(false);
/// A Persian Nano update is downloaded and waits for the next idle moment.
static NANO_UPDATE_READY: AtomicBool = AtomicBool::new(false);
/// When the last Persian Nano update attempt failed.
static NANO_UPDATE_FAILED: Mutex<Option<Instant>> = Mutex::new(None);
/// Wait this long after a failed attempt: at login the network is often not
/// connected yet.
const NANO_UPDATE_RETRY: Duration = Duration::from_secs(10 * 60);

fn nano_update_failed() -> MutexGuard<'static, Option<Instant>> {
    NANO_UPDATE_FAILED
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Delete the first Persian Nano and Persian 2B. Call only right after Persian
/// Nano loaded from disk: the load takes the current version when it is
/// complete, so neither is needed as a fallback any more.
fn delete_replaced_persian_models(loaded: Option<crate::config::SpeechModel>) {
    if loaded != Some(crate::config::SpeechModel::PersianNano) {
        return;
    }
    match crate::model::remove_replaced_persian_models() {
        Ok(removed) => {
            for label in removed {
                dlog!("Deleted {label}; the current Persian Nano is in use");
            }
        }
        Err(err) => dlog!(
            "warning: could not delete a replaced Persian model, which only takes up disk space: {err:#}"
        ),
    }
}

/// When Persian Nano is in use but an older model stands in for it, download
/// the current one in the background while dictation keeps working.
fn start_persian_nano_update(loaded: Option<crate::config::SpeechModel>) {
    if loaded != Some(crate::config::SpeechModel::PersianNano)
        || !crate::model::persian_nano_update_pending()
    {
        return;
    }
    let failed = *nano_update_failed();
    if failed.is_some_and(|at| at.elapsed() < NANO_UPDATE_RETRY)
        || NANO_UPDATE_RUNNING.swap(true, Ordering::AcqRel)
    {
        return;
    }
    let size = crate::config::ModelChoice::PersianNano.download_size();
    dlog!(
        "warning: fallback: true; using an older Persian model while the current Persian Nano ({size}) downloads"
    );
    // A retry says nothing new, so each message is shown once per run.
    let first_attempt = failed.is_none();
    if first_attempt {
        crate::notify::show(
            crate::notify::Kind::Info,
            "dictate: updating Persian Nano",
            &format!(
                "Downloading a more accurate version ({size}). You can keep dictating with the current one."
            ),
        );
    }
    std::thread::spawn(move || {
        match crate::model::download_persian_nano_files_with_progress(|_, _| {}) {
            Ok(()) => NANO_UPDATE_READY.store(true, Ordering::Release),
            Err(err) => {
                dlog!("error: dictate: Persian Nano update failed, retrying later: {err:#}");
                *nano_update_failed() = Some(Instant::now());
                if first_attempt {
                    crate::notify::show(
                        crate::notify::Kind::Error,
                        "dictate: Persian Nano update failed",
                        "Dictation still works with the previous version. Dictate will keep trying to download the new one.",
                    );
                }
            }
        }
        NANO_UPDATE_RUNNING.store(false, Ordering::Release);
    });
}

/// Which English engine the worker freed (or never loaded), so
/// [`Job::Reload`] loads the right one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResidentModel {
    Asr,
    Live,
    Moonshine,
}

impl ResidentModel {
    /// The English engine a runtime mode needs.
    fn for_mode(mode: crate::config::Mode) -> Self {
        match mode {
            crate::config::Mode::Live => Self::Live,
            crate::config::Mode::Moonshine => Self::Moonshine,
            crate::config::Mode::Whole | crate::config::Mode::Pauses => Self::Asr,
        }
    }
}

impl WorkerModels {
    /// No model loaded yet (models load on first use).
    fn empty() -> Self {
        Self {
            asr: None,
            live: None,
            moonshine: None,
            persian: None,
            persian_model: None,
        }
    }

    /// The English engine currently loaded, if any.
    fn resident(&self) -> Option<ResidentModel> {
        if self.asr.is_some() {
            Some(ResidentModel::Asr)
        } else if self.live.is_some() {
            Some(ResidentModel::Live)
        } else if self.moonshine.is_some() {
            Some(ResidentModel::Moonshine)
        } else {
            None
        }
    }

    /// Drop the English model and hand the freed heap back to the OS.
    fn unload_english(&mut self) {
        self.asr = None;
        self.live = None;
        self.moonshine = None;
        release_freed_memory();
    }

    /// Drop the Persian model and hand the freed heap back to the OS.
    fn unload_persian(&mut self) -> bool {
        self.persian_model = None;
        let had = self.persian.take().is_some();
        if had {
            release_freed_memory();
        }
        had
    }
}

/// Load `kind` back after an idle unload. The Live speed gate already passed
/// when it was first loaded, so it is not run again.
fn reload_model(models: &mut WorkerModels, kind: ResidentModel) -> anyhow::Result<()> {
    match kind {
        ResidentModel::Asr => {
            models.asr = Some(crate::asr::Asr::load_configured()?);
        }
        ResidentModel::Live => {
            let dir = crate::model::live_model_dir_checked()?;
            let env = crate::asr::shared_environment()?;
            models.live = Some(crate::live::Live::load(
                &dir,
                &env,
                crate::asr::intra_threads(),
            )?);
        }
        ResidentModel::Moonshine => {
            crate::model::check_moonshine_ready()?;
            let dir = crate::model::moonshine_model_dir_checked()?;
            let threads =
                crate::moonshine::Threads::for_setting(crate::config::inference_threads());
            models.moonshine = Some(crate::moonshine::Session::new(
                crate::moonshine::Moonshine::load(&dir, threads)?,
            ));
        }
    }
    Ok(())
}

/// Return freed heap pages to the OS. glibc keeps a freed model's memory in
/// the process heap otherwise, so the unload would not lower RSS.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn release_freed_memory() {
    unsafe extern "C" {
        fn malloc_trim(pad: usize) -> i32;
    }
    // SAFETY: malloc_trim only releases free heap memory; it has no
    // preconditions and its return value (whether anything was released)
    // needs no handling.
    unsafe { malloc_trim(0) };
}

/// Other allocators return large freed blocks to the OS themselves.
#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn release_freed_memory() {}

/// Models owned by the transcription worker: at most one English engine
/// (`asr`, `live` or `moonshine`) and one Persian model, each loaded, freed
/// and switched on its own.
struct WorkerModels {
    asr: Option<crate::asr::Asr>,
    live: Option<crate::live::Live>,
    moonshine: Option<crate::moonshine::Session<crate::moonshine::Moonshine>>,
    persian: Option<crate::asr::Asr>,
    persian_model: Option<crate::config::SpeechModel>,
}

/// Load the model the startup mode needs. Live mode checks the model files
/// and the speed gate first; either failure logs + notifies and falls back to
/// whole mode for this session. The caller prints Ready once the socket is
/// bound too. A startup speed check records its outcome for the Settings page.
fn load_daemon_models(
    mode: crate::config::Mode,
    progress: &Mutex<SwitchProgress>,
) -> anyhow::Result<(WorkerModels, bool)> {
    if mode == crate::config::Mode::Moonshine {
        if let Err(err) = crate::model::check_moonshine_ready() {
            let body = format!("{err:#} Using Whole recording.");
            dlog!("error: dictate: Moonshine is not ready: {body}");
            crate::notify::show(
                crate::notify::Kind::Error,
                "dictate: Moonshine is not ready",
                &body,
            );
            return load_asr_models(true);
        }
        let dir = crate::model::moonshine_model_dir_checked()?;
        let threads = crate::moonshine::Threads::for_setting(crate::config::inference_threads());
        match crate::moonshine::Moonshine::load(&dir, threads) {
            Ok(moonshine) => {
                return Ok((
                    WorkerModels {
                        moonshine: Some(crate::moonshine::Session::new(moonshine)),
                        ..WorkerModels::empty()
                    },
                    false,
                ));
            }
            Err(err) => {
                let body = format!("{err:#}. Using Whole recording.");
                dlog!("error: dictate: Moonshine failed to load: {body}");
                crate::notify::show(
                    crate::notify::Kind::Error,
                    "dictate: Moonshine failed to load",
                    &body,
                );
                return load_asr_models(true);
            }
        }
    }
    if mode != crate::config::Mode::Live {
        return load_asr_models(false);
    }
    if crate::model::live_model_dir_checked().is_err() {
        let body = "Run \"dictate download --live\" (about 900 MB). Using Whole recording.";
        dlog!("error: dictate: Live model missing: {body}");
        crate::notify::show(
            crate::notify::Kind::Error,
            "dictate: Live model missing",
            body,
        );
        return load_asr_models(true);
    }
    let dir = crate::model::live_model_dir_checked()?;
    let env = crate::asr::shared_environment()?;
    let threads = crate::asr::intra_threads();
    let mut live = crate::live::Live::load(&dir, &env, threads)?;
    let median = check_live_speed(&mut live, progress);
    if !crate::live::is_fast_enough(median) {
        let body = format!(
            "Needs under 392 ms per 560 ms of audio, took {} ms. Using Whole recording.",
            median.as_millis()
        );
        dlog!("error: dictate: this computer is too slow for Live mode: {body}");
        crate::notify::show(
            crate::notify::Kind::Error,
            "dictate: this computer is too slow for Live mode",
            &body,
        );
        drop(live);
        return load_asr_models(true);
    }
    Ok((
        WorkerModels {
            live: Some(live),
            ..WorkerModels::empty()
        },
        false,
    ))
}

/// Load the configured Whole/Pauses model, or the Live fallback. The caller
/// prints Ready once the socket is bound too.
fn load_asr_models(live_fallback: bool) -> anyhow::Result<(WorkerModels, bool)> {
    let asr = crate::asr::Asr::load_configured()?;
    Ok((
        WorkerModels {
            asr: Some(asr),
            ..WorkerModels::empty()
        },
        live_fallback,
    ))
}

/// The Persian shortcut to register at startup, or `None` when it is off or
/// unusable (logged and shown; English keeps working).
fn resolve_persian_hotkey(value: &str, english: &str) -> Option<crate::hotkey::HotkeyConfig> {
    if crate::hotkey::is_off(value) {
        return None;
    }
    let mac = cfg!(target_os = "macos");
    let problem = match crate::hotkey::resolve_file_hotkey(value, mac) {
        Ok(config) if !crate::config_cli::same_shortcut(&config.display, english) => {
            return Some(config);
        }
        Ok(config) => format!(
            "The Persian shortcut {} is the same as the English one. Choose another Persian shortcut in Settings.",
            crate::hotkey::shortcut_label(&config.display, mac)
        ),
        Err(message) => message,
    };
    dlog!("error: Persian shortcut not registered: {problem}");
    crate::notify::show(
        crate::notify::Kind::Error,
        "dictate: Persian shortcut is not working",
        &problem,
    );
    None
}

/// Register each language's trigger and keep its manager/session alive in
/// the app. Never fatal: the socket commands always keep working.
fn setup_hotkey(
    event_loop: &EventLoop<UserEvent>,
    configs: Vec<(crate::config::Language, crate::hotkey::HotkeyConfig)>,
    app: &mut DaemonApp,
) {
    for (language, config) in &configs {
        app.hotkey_display[*language as usize] = config.display.clone();
    }
    if crate::hotkey::wayland_session() {
        #[cfg(target_os = "linux")]
        app.start_wayland_shortcut();
        return;
    }
    // Forward HotKey events now, so a later switch to a key trigger works
    // even when startup uses a chord.
    let proxy = event_loop.create_proxy();
    GlobalHotKeyEvent::set_event_handler(Some(move |event| {
        if proxy.send_event(UserEvent::HotKey(event)).is_err() {
            // The event loop is closed; the daemon is shutting down.
        }
    }));
    let mac = cfg!(target_os = "macos");
    for (language, config) in configs {
        let label = crate::hotkey::shortcut_label(&config.display, mac);
        match app.install_trigger(language, Some(config.trigger)) {
            Ok(()) => dlog!(
                "{} shortcut: {label} (tap to toggle, hold to talk)",
                language.display_name()
            ),
            Err(message) => {
                dlog!(
                    "error: Could not register the {} shortcut {label}: {message}. Socket commands still work.",
                    language.display_name()
                );
                app.last_shortcut_error = Some(message.clone());
                crate::notify::show(
                    crate::notify::Kind::Error,
                    &format!("dictate: shortcut {label} is not working"),
                    &format!(
                        "{message} Choose a different {} shortcut in Settings; the menu bar icon still starts dictation.",
                        language.display_name()
                    ),
                );
            }
        }
    }
}

/// Daemon state, owned by the event-loop thread: the recording state, the
/// `Recorder`, the hotkey manager, the tray icon and the tap-vs-hold tracking.
struct DaemonApp {
    state: State,
    recorder: Option<crate::mic::Recorder>,
    feeder: Option<FeederSession>,
    /// The shared voice detector, reused across streaming recordings. Moved
    /// into the feeder thread while Recording, handed back when it exits.
    vad: Option<crate::vad::Vad>,
    to_worker: mpsc::Sender<Job>,
    worker: std::thread::JoinHandle<()>,
    /// Each language's registered key shortcut (`None`: off, or a chord),
    /// indexed by `Language as usize`.
    hotkeys: [Option<HotKey>; 2],
    /// Each language's shortcut value (`"off"` when the Persian one is off).
    hotkey_display: [String; 2],
    press_started: Option<Instant>,
    tap_armed: bool,
    /// True when the current recording was started by a modifier-chord press
    /// (so `Interrupted` may cancel it; socket-started recordings never are).
    chord_started_recording: bool,
    /// The modifier-only shortcut listener (macOS only, started lazily when
    /// a chord shortcut is used).
    #[cfg(target_os = "macos")]
    modifier_tap: Option<crate::modtap::ModifierTap>,
    worker_gone_notified: bool,
    settings: crate::config::Settings,
    /// Live was requested but failed the startup checks: live recordings run
    /// whole for this session.
    live_fallback: bool,
    /// The speech model the worker currently holds for Whole/Pauses, if any
    /// (whole/pauses need no load then).
    loaded_asr_model: Option<crate::config::SpeechModel>,
    /// A model switch loading on a background thread, if any.
    mode_switch: Option<ModelSwitch>,
    /// When the English speech model was last used (recording,
    /// transcription or a model switch); its idle unload counts from here.
    last_activity: Instant,
    /// The English model is not in memory (freed after idling, or not loaded
    /// at startup); the next English recording loads it.
    models_unloaded: bool,
    /// The Persian model the worker holds or is loading, if any.
    loaded_persian_model: Option<crate::config::SpeechModel>,
    /// When the Persian model was last used; its idle unload counts from here.
    persian_last_activity: Instant,
    /// The language of the current (or last) recording.
    active_language: crate::config::Language,
    /// The language whose shortcut is held down, if any (pairs with
    /// `press_started`).
    press_language: Option<crate::config::Language>,
    /// Pending "Transcribing…" status; dropped when the worker finishes.
    busy_notice: Option<crate::notify::DelayedStatus>,
    tray: Option<crate::tray::Tray>,
    tray_attempted: bool,
    /// The open Settings window, if any. `None` while closed: the window, GL
    /// context and egui state exist only on demand, at zero cost otherwise.
    settings_window: Option<crate::settings_ui::SettingsWindow>,
    /// Audio session: one cpal host plus the cached recording device and
    /// config, so `start` doesn't re-connect to the audio server.
    mic_session: crate::mic::MicSession,
    /// Cached microphone listing for the tray submenu and labels, refreshed
    /// at startup, on `Refresh list`, and when a recording starts.
    mics: Vec<crate::mic::Mic>,
    /// Display name of the microphone the current (or last) recording uses.
    active_mic: Option<String>,
    /// Progress of a background mode switch, shared with the loader thread
    /// and shown inline in the Settings page.
    switch_progress: Arc<Mutex<SwitchProgress>>,
    /// Last shortcut-switch error, shown inline in the Settings page
    /// (cleared on success and when the window opens).
    last_shortcut_error: Option<String>,
    /// Cached start-at-login state for the Settings page (queried when the
    /// window opens and after each toggle, never per frame).
    autostart_cache: Option<bool>,
    /// Last start-at-login error, shown inline in the Settings page.
    autostart_error: Option<String>,
    settings_save_error: Option<String>,
    /// Cached `hyprctl binds` lines mentioning dictate, for the Settings
    /// page (`None` when not on Hyprland, or when the query failed — the
    /// page shows generic text then). Queried when the window opens and on
    /// Refresh, never per frame.
    hyprland_binds: Option<Vec<String>>,
    /// Portal status is distinct from the configured/preferred shortcut.
    wayland_shortcut_status: Option<String>,
    shortcut_busy: bool,
    #[cfg(target_os = "linux")]
    wayland_portal: Option<crate::wayland_shortcut::Portal>,
    #[cfg(target_os = "linux")]
    wayland_generation: u64,
    #[cfg(target_os = "linux")]
    wayland_portal_ready: bool,
    #[cfg(target_os = "linux")]
    pending_wayland_shortcut: Option<(crate::config::Language, String)>,
    /// Hyprland: bind the pending shortcut as soon as the portal has
    /// registered its (newly enabled) action.
    #[cfg(target_os = "linux")]
    hyprland_install_after_ready: bool,
    menu_proxy: EventLoopProxy<UserEvent>,
    /// Held so the registration stays alive; dropping it would unregister.
    /// Never read, hence the underscore.
    _hotkey_manager: Option<GlobalHotKeyManager>,
    /// Embedded HTTP transcription server, when started from Settings/tray or
    /// auto-started via `server.enabled`.
    http_server: Option<crate::server::HttpServerHandle>,
    http_server_generation: u64,
    http_server_stopping: bool,
    http_server_restart_after_stop: bool,
    http_server_error: Option<String>,
}

impl DaemonApp {
    fn new(
        to_worker: mpsc::Sender<Job>,
        worker: std::thread::JoinHandle<()>,
        settings: crate::config::Settings,
        live_fallback: bool,
        loaded_asr_model: Option<crate::config::SpeechModel>,
        switch_progress: Arc<Mutex<SwitchProgress>>,
        menu_proxy: EventLoopProxy<UserEvent>,
    ) -> Self {
        Self {
            state: State::Idle,
            recorder: None,
            feeder: None,
            vad: None,
            to_worker,
            worker,
            hotkeys: [None; 2],
            hotkey_display: [String::new(), crate::hotkey::SHORTCUT_OFF.to_string()],
            press_started: None,
            tap_armed: false,
            chord_started_recording: false,
            #[cfg(target_os = "macos")]
            modifier_tap: None,
            worker_gone_notified: false,
            settings,
            live_fallback,
            loaded_asr_model,
            mode_switch: None,
            last_activity: Instant::now(),
            models_unloaded: false,
            loaded_persian_model: None,
            persian_last_activity: Instant::now(),
            active_language: crate::config::Language::English,
            press_language: None,
            busy_notice: None,
            tray: None,
            tray_attempted: false,
            settings_window: None,
            mic_session: crate::mic::MicSession::new(),
            mics: Vec::new(),
            active_mic: None,
            switch_progress,
            last_shortcut_error: None,
            autostart_cache: None,
            autostart_error: None,
            settings_save_error: None,
            hyprland_binds: None,
            wayland_shortcut_status: None,
            shortcut_busy: false,
            #[cfg(target_os = "linux")]
            wayland_portal: None,
            #[cfg(target_os = "linux")]
            wayland_generation: 0,
            #[cfg(target_os = "linux")]
            wayland_portal_ready: false,
            #[cfg(target_os = "linux")]
            pending_wayland_shortcut: None,
            #[cfg(target_os = "linux")]
            hyprland_install_after_ready: false,
            menu_proxy,
            _hotkey_manager: None,
            http_server: None,
            http_server_generation: 0,
            http_server_stopping: false,
            http_server_restart_after_stop: false,
            http_server_error: None,
        }
    }

    /// Dictation mode for the current recording's language.
    fn current_mode(&self) -> crate::config::Mode {
        match self.active_language {
            crate::config::Language::English => self.english_mode(),
            crate::config::Language::Persian => self.settings.persian.selection().runtime_mode(),
        }
    }

    /// English dictation mode: a streaming mode whose startup checks failed
    /// maps to whole for this session.
    fn english_mode(&self) -> crate::config::Mode {
        let mode = dictation_mode();
        if mode.is_streaming() && self.live_fallback {
            crate::config::Mode::Whole
        } else {
            mode
        }
    }

    /// The current mode and model of `language`'s profile.
    fn profile_selection(&self, language: crate::config::Language) -> SwitchTarget {
        match language {
            crate::config::Language::English => crate::config::effective_selection(&self.settings),
            crate::config::Language::Persian => self.settings.persian.selection(),
        }
    }

    /// The Persian model the Persian shortcut uses, if the shortcut is on.
    fn persian_model_in_use(&self) -> Option<crate::config::SpeechModel> {
        self.settings
            .persian
            .enabled()
            .then(|| self.settings.persian.selection().model.batch_model())
            .flatten()
    }

    /// Have the worker load the Persian model unless it already holds it.
    /// `announce` says "loaded" once it is ready. A model that was never
    /// downloaded is skipped; the first Persian dictation downloads it.
    fn load_persian(&mut self, announce: bool) {
        let Some(model) = self.settings.persian.selection().model.batch_model() else {
            return;
        };
        if !persian_files_ready(model) {
            dlog!(
                "Persian model {} is not downloaded yet; the first Persian dictation downloads it",
                model.as_str()
            );
            return;
        }
        if self
            .to_worker
            .send(Job::LoadPersian { model, announce })
            .is_ok()
        {
            self.loaded_persian_model = Some(model);
        }
        // A dead worker is reported by the command path.
    }

    /// Run a command from `language`'s shortcut or `dictate <cmd> --persian`.
    /// A start picks the language; while one language is recording or
    /// transcribing, the other's start/toggle is refused.
    fn handle_command_for(&mut self, cmd: Command, language: crate::config::Language) -> String {
        if matches!(cmd, Command::Start | Command::Toggle) {
            if self.state == State::Idle {
                let persian = self.settings.persian.selection();
                if language == crate::config::Language::Persian
                    && self.mode_switch.is_none()
                    && !self.worker.is_finished()
                    && switch_needs_download(persian, self.loaded_persian_model)
                {
                    // Never downloaded: fetch it now, like choosing it would.
                    dlog!(
                        "The Persian model {} is not downloaded; downloading it before the first Persian dictation",
                        persian.model.as_str()
                    );
                    self.begin_switch(persian);
                    if let Some(switch) = &mut self.mode_switch {
                        switch.first_use = true;
                    }
                    return "err downloading the Persian model; dictate again when it is ready"
                        .to_string();
                }
                self.active_language = language;
            } else if language != self.active_language {
                let message = format!(
                    "A {} dictation is running; finish it first",
                    self.active_language.display_name()
                );
                dlog!("{message}");
                crate::notify::show(crate::notify::Kind::Info, "dictate", &message);
                return format!("err {message}");
            }
        }
        self.handle_command(cmd)
    }

    /// Run one command through the state machine and return the one-line
    /// reply. A dead worker is logged here and turns every reply into `err`.
    fn handle_command(&mut self, cmd: Command) -> String {
        if self.worker.is_finished() {
            dlog!("error: The transcription worker thread ended unexpectedly");
            if !self.worker_gone_notified {
                self.worker_gone_notified = true;
                crate::notify::show(
                    crate::notify::Kind::Error,
                    "dictate: transcription worker stopped",
                    "Restart \"dictate daemon\".",
                );
            }
            // A dead worker can't ack a pending swap; don't stay Loading.
            if self.mode_switch.take().is_some() {
                self.sync_tray();
            }
            return "err transcription worker stopped; restart \"dictate daemon\"".to_string();
        }
        if cmd == Command::Status
            && let Some(switch) = &self.mode_switch
        {
            let percent = lock_progress(&self.switch_progress).percent;
            return format!(
                "ok switching to {} / {}: {} ({percent}%)",
                switch.target.mode.as_str(),
                switch.target.model.as_str(),
                if switch.downloading {
                    "downloading"
                } else {
                    "loading"
                }
            );
        }
        // A switch only starts from Idle, so every start here is a fresh
        // recording the worker has no model for yet.
        if self.mode_switch.is_some() && matches!(cmd, Command::Start | Command::Toggle) {
            return self.model_loading_refused();
        }
        if cmd == Command::Status
            && !self.models_unloaded
            && self.settings.model == crate::config::SpeechModel::Whisper
            && let Some(device) = crate::whisper_device::last()
        {
            let (_, _, reply) = next(self.state, cmd);
            return format!("{reply}; Whisper: {device}");
        }
        let (new_state, action, ok_reply) = next(self.state, cmd);
        let reply = self.run_action(action, new_state, ok_reply);
        if self.state != State::Recording {
            self.tap_armed = false;
        }
        self.sync_tray();
        self.refresh_settings();
        reply
    }

    /// Map a hotkey press/release to its language's command and run it. A
    /// hotkey has no requester, so the reply is dropped; genuine failures are
    /// already logged by [`DaemonApp::run_action`].
    fn handle_hotkey(&mut self, event: GlobalHotKeyEvent) {
        let Some(language) = crate::config::Language::ALL.into_iter().find(|language| {
            self.hotkeys[*language as usize].map(|hotkey| hotkey.id()) == Some(event.id)
        }) else {
            return;
        };
        self.handle_trigger(event.state, language);
    }

    /// Map a modifier-chord event to a command and run it. Presses and
    /// releases share the hotkey logic; a chord-started recording remembers
    /// its origin so `Interrupted` (another key pressed while held) can
    /// cancel it.
    fn handle_chord(
        &mut self,
        event: crate::hotkey::ChordEvent,
        language: crate::config::Language,
    ) {
        match event {
            crate::hotkey::ChordEvent::Pressed => {
                let before = self.state;
                self.handle_trigger(HotKeyState::Pressed, language);
                if before == State::Idle && self.state == State::Recording {
                    self.chord_started_recording = true;
                }
            }
            crate::hotkey::ChordEvent::Released => {
                if self.press_language == Some(language) {
                    self.chord_started_recording = false;
                }
                self.handle_trigger(HotKeyState::Released, language);
            }
            crate::hotkey::ChordEvent::Interrupted => {
                if self.chord_started_recording
                    && self.state == State::Recording
                    && self.active_language == language
                {
                    drop(self.handle_command(Command::Cancel));
                    self.press_started = None;
                    self.press_language = None;
                    self.tap_armed = false;
                    self.chord_started_recording = false;
                    dlog!(
                        "Recording cancelled: another key was pressed with {}",
                        crate::hotkey::shortcut_label(
                            &self.hotkey_display[language as usize],
                            cfg!(target_os = "macos")
                        )
                    );
                }
            }
        }
    }

    /// Shared press/release logic for both trigger sources. While the
    /// Settings window is recording a shortcut, presses are ignored so
    /// trying the current shortcut doesn't start dictation.
    /// A press of one language's shortcut picks that language when idle;
    /// while the other language is recording or transcribing it is ignored.
    fn handle_trigger(&mut self, state: HotKeyState, language: crate::config::Language) {
        if self.shortcut_busy
            || self
                .settings_window
                .as_ref()
                .is_some_and(|window| window.capture.recording)
        {
            self.press_started = None;
            self.press_language = None;
            return;
        }
        match state {
            HotKeyState::Pressed => {
                if self.press_started.is_some() {
                    return;
                }
                if !accepts_trigger(self.state, self.active_language, language) {
                    dlog!(
                        "Ignored the {} shortcut: a {} dictation is running",
                        language.display_name(),
                        self.active_language.display_name()
                    );
                    return;
                }
                self.press_started = Some(Instant::now());
                self.press_language = Some(language);
                if let Some(cmd) = crate::hotkey::hotkey_action(
                    self.state,
                    HotKeyState::Pressed,
                    0,
                    self.tap_armed,
                ) {
                    self.tap_armed = false;
                    drop(self.handle_command_for(cmd, language));
                }
            }
            HotKeyState::Released => {
                if self.press_language != Some(language) {
                    return;
                }
                self.press_language = None;
                let Some(started) = self.press_started.take() else {
                    return;
                };
                let held_ms = started.elapsed().as_millis() as u64;
                if let Some(cmd) = crate::hotkey::hotkey_action(
                    self.state,
                    HotKeyState::Released,
                    held_ms,
                    self.tap_armed,
                ) {
                    self.tap_armed = false;
                    drop(self.handle_command_for(cmd, language));
                } else if self.state == State::Recording
                    && held_ms < crate::hotkey::HOLD_THRESHOLD_MS
                {
                    // Short tap while recording: keep recording; the next
                    // press stops it.
                    self.tap_armed = true;
                }
            }
        }
    }

    /// Microphone name for the tray label and tooltip: the recording's mic
    /// while busy, else the selected mic (or the default when nothing is
    /// selected or the selection is gone).
    fn tray_mic(&self) -> Option<String> {
        match self.state {
            State::Recording | State::Transcribing => self.active_mic.clone(),
            State::Idle => selected_mic_name(&self.settings.microphone, &self.mics),
        }
    }

    /// Refresh the tray icon and menu after a state or settings change
    /// (no tray: no-op).
    /// What the tray shows for a running switch, with its download progress.
    fn tray_busy(&self) -> crate::tray::Busy {
        let Some(switch) = &self.mode_switch else {
            return crate::tray::Busy::No;
        };
        let percent = lock_progress(&self.switch_progress).percent;
        if switch.downloading && percent < 100 {
            crate::tray::Busy::Downloading(crate::tray::DownloadStatus {
                model: model_download_name(switch.target),
                percent,
            })
        } else {
            crate::tray::Busy::Loading
        }
    }

    /// Each language's mode + model and shortcut for the tray.
    fn tray_choices(&self) -> crate::tray::TrayChoices {
        crate::tray::TrayChoices {
            selections: crate::config::Language::ALL
                .map(|language| self.profile_selection(language)),
            shortcuts: self.hotkey_display.clone(),
        }
    }

    fn http_server_tray_state(&self) -> crate::tray::HttpServerTrayState<'_> {
        crate::tray::HttpServerTrayState {
            running_addr: self.http_server.as_ref().map(|h| h.listen_addr.as_str()),
            stopping: self.http_server_stopping,
        }
    }

    fn http_server_view(&self) -> crate::settings_ui::page::HttpServerView<'_> {
        crate::settings_ui::page::HttpServerView {
            running_addr: self.http_server.as_ref().map(|h| h.listen_addr.as_str()),
            running_auth: self.http_server.as_ref().is_some_and(|h| h.auth_enabled),
            stopping: self.http_server_stopping,
            needs_restart: self
                .http_server
                .as_ref()
                .is_some_and(|h| !h.settings.runtime_eq(&self.settings.server)),
            error: self.http_server_error.as_deref(),
        }
    }

    fn start_http_server(&mut self, notify_error: bool) {
        if self.http_server.is_some() || self.http_server_stopping {
            return;
        }
        self.http_server_error = None;
        self.http_server_generation = self.http_server_generation.wrapping_add(1);
        let generation = self.http_server_generation;
        let proxy = self.menu_proxy.clone();
        match crate::server::start_embedded(
            generation,
            self.settings.clone(),
            move |server_gen, outcome| {
                let _ = proxy.send_event(UserEvent::HttpServerStopped(server_gen, outcome));
            },
        ) {
            Ok(handle) => {
                dlog!(
                    "HTTP server started on {} (auth: {})",
                    handle.listen_addr,
                    if handle.auth_enabled { "token" } else { "none" }
                );
                self.http_server = Some(handle);
            }
            Err(err) => {
                dlog!("error: Could not start HTTP server: {err}");
                self.http_server_error = Some(err.clone());
                if notify_error {
                    crate::notify::show(
                        crate::notify::Kind::Error,
                        "dictate: HTTP server failed to start",
                        &err,
                    );
                }
            }
        }
        self.sync_tray();
    }

    fn stop_http_server(&mut self, restart_after: bool) {
        let Some(handle) = &self.http_server else {
            if restart_after {
                self.start_http_server(false);
            }
            return;
        };
        self.http_server_error = None;
        self.http_server_stopping = true;
        self.http_server_restart_after_stop = restart_after;
        handle.signal_stop();
        self.sync_tray();
    }

    fn shutdown_http_server(&mut self) {
        self.http_server_stopping = false;
        self.http_server_restart_after_stop = false;
        if let Some(handle) = self.http_server.take() {
            dlog!("Stopping HTTP server…");
            handle.stop_and_join();
        }
    }

    fn set_server_setting(&mut self, key: &str, value: &str) {
        match self.settings.server.set(key, value) {
            Ok(()) => {
                self.http_server_error = None;
                self.report_save_error(crate::config::save(&self.settings));
                dlog!("settings: {key} = {value}");
            }
            Err(err) => {
                dlog!("error: Invalid server setting {key}: {err}");
                self.http_server_error = Some(err.clone());
                self.settings_save_error = Some(err);
            }
        }
    }

    fn generate_http_token(&mut self) {
        let path = if self.settings.server.token_file.is_empty() {
            match crate::server::default_token_path() {
                Ok(path) => path,
                Err(err) => {
                    let msg = format!("{err:#}");
                    dlog!("error: Could not determine HTTP token path: {msg}");
                    self.http_server_error = Some(msg.clone());
                    self.settings_save_error = Some(msg);
                    return;
                }
            }
        } else {
            PathBuf::from(&self.settings.server.token_file)
        };
        if let Err(err) = crate::server::generate_token_file(&path) {
            let msg = format!("{err:#}");
            dlog!("error: Could not generate HTTP token file: {msg}");
            self.http_server_error = Some(msg.clone());
            self.settings_save_error = Some(msg);
            return;
        }
        let path_str = path.to_string_lossy().into_owned();
        self.set_server_setting("server.token_file", &path_str);
    }

    fn sync_tray(&self) {
        if let Some(tray) = &self.tray {
            tray.sync_http_server(self.http_server_tray_state());
            if let Err(err) = tray.sync_state(
                self.state,
                &self.tray_choices(),
                self.settings.inference_threads,
                crate::tray::MemoryStatus {
                    unload_after: self.settings.unload_after,
                    // Every model is out of memory.
                    unloaded: self.models_unloaded && self.loaded_persian_model.is_none(),
                },
                self.tray_busy(),
                self.tray_mic().as_deref(),
            ) {
                dlog!("error: {err:#}");
            }
        }
    }

    /// Re-list the microphones into the cache (the Settings page reads it).
    /// A listing failure is logged and keeps the old entries. When the
    /// listing changed, the cached recording device is dropped so the next
    /// `start` re-resolves (a removed mic falls back, a returned one is
    /// used again); an unchanged listing keeps the cache, which is what
    /// keeps `start` fast.
    fn refresh_microphones(&mut self) {
        match self.mic_session.list_microphones() {
            Ok(mics) => {
                if mic_listing_changed(&self.mics, &mics) {
                    self.mic_session.invalidate();
                }
                self.mics = mics;
            }
            Err(err) => dlog!("error: {err:#}"),
        }
        self.sync_tray();
    }

    /// Re-query the Hyprland binds mentioning dictate into the cache (the
    /// Settings page reads it). Only on Hyprland; a query failure is logged
    /// and clears the cache, so the page falls back to generic text.
    fn refresh_hyprland_binds(&mut self) {
        if !crate::hotkey::hyprland_session() {
            self.hyprland_binds = None;
            return;
        }
        match query_hyprland_binds() {
            Ok(binds) => self.hyprland_binds = Some(binds),
            Err(err) => {
                dlog!("error: {err:#}");
                self.hyprland_binds = None;
            }
        }
        #[cfg(target_os = "linux")]
        self.update_wayland_shortcut_status();
    }

    /// Switch the selected microphone from the Settings page: save + confirm.
    /// Refused while recording (the recorder already holds its device).
    fn switch_microphone(&mut self, id: &str) {
        if self.state == State::Recording {
            dlog!("Microphone switch refused: finish the current dictation first");
            crate::notify::show(
                crate::notify::Kind::Info,
                "dictate",
                "Finish the current dictation first",
            );
            return;
        }
        if id == self.settings.microphone {
            return;
        }
        let name = if id.is_empty() {
            crate::tray::system_default_label(default_mic_name(&self.mics).as_deref())
        } else {
            self.mics
                .iter()
                .find(|mic| mic.id == id)
                .map(|mic| mic.name.clone())
                .unwrap_or_else(|| id.to_string())
        };
        self.settings.microphone = id.to_string();
        self.mic_session.invalidate();
        self.report_save_error(crate::config::save(&self.settings));
        Self::confirm_settings_change(
            &crate::tray::SettingsChange::Microphone {
                id: id.to_string(),
                name,
            },
            true,
        );
        self.sync_tray();
    }

    /// Run one tray menu click.
    fn handle_menu(&mut self, event: tray_icon::menu::MenuEvent, event_loop: &ActiveEventLoop) {
        let action = self
            .tray
            .as_ref()
            .and_then(|tray| tray.match_event(event.id()));
        match action {
            None => {}
            Some(crate::tray::TrayAction::Toggle) => {
                // Starts English; stops whichever language is recording.
                let language = if self.state == State::Idle {
                    crate::config::Language::English
                } else {
                    self.active_language
                };
                drop(self.handle_command_for(Command::Toggle, language));
            }
            Some(crate::tray::TrayAction::Cancel) => {
                drop(self.handle_command(Command::Cancel));
            }
            Some(crate::tray::TrayAction::ToggleHttpServer) => {
                if !self.http_server_stopping {
                    if self.http_server.is_some() {
                        self.stop_http_server(false);
                    } else {
                        self.start_http_server(true);
                    }
                    self.refresh_settings();
                }
            }
            Some(crate::tray::TrayAction::Settings) => {
                // Same event as `dictate settings` (unix socket), so the
                // variant is constructed on every OS — Windows has no socket.
                if self.menu_proxy.send_event(UserEvent::OpenSettings).is_err() {
                    // The event loop is closed; the daemon is shutting down.
                }
            }
            Some(crate::tray::TrayAction::Quit) => {
                dlog!("Quit from the tray menu");
                // On this thread: the process exits right after.
                crate::notify::show_now(
                    crate::notify::Kind::Info,
                    "dictate has quit",
                    "Dictation is off until you open Dictate again.",
                );
                event_loop.exit();
            }
            Some(crate::tray::TrayAction::Select(target)) => self.switch_selection(target),
            Some(crate::tray::TrayAction::SelectInferenceThreads(threads)) => {
                self.switch_inference_threads(threads)
            }
            Some(crate::tray::TrayAction::SelectUnloadAfter(choice)) => {
                self.switch_unload_after(choice)
            }
        }
        self.refresh_settings();
    }

    /// Set the `Sound cues` setting, update the effective switch, save.
    fn set_sounds(&mut self, new: bool) {
        self.settings.sounds = new;
        crate::config::refresh_sounds(new);
        self.report_save_error(crate::config::save(&self.settings));
        Self::confirm_settings_change(&crate::tray::SettingsChange::Sounds(new), false);
        self.sync_tray();
    }

    /// Set the `Use GPU` setting and save; models loaded from now on use it.
    /// Turn loading models at start on or off. It takes effect at the next
    /// start; models already in memory stay until they idle out.
    fn set_load_at_start(&mut self, new: bool) {
        self.settings.load_models_at_start = new;
        self.report_save_error(crate::config::save(&self.settings));
        Self::confirm_settings_change(&crate::tray::SettingsChange::LoadAtStart(new), false);
    }

    fn set_gpu(&mut self, new: bool) {
        self.settings.gpu = new;
        crate::config::refresh_gpu(new);
        self.report_save_error(crate::config::save(&self.settings));
        Self::confirm_settings_change(&crate::tray::SettingsChange::Gpu(new), false);
    }

    /// Change the small-engine inference threads. The setting is saved and
    /// applied to the effective config now; loaded Whisper/Moonshine models
    /// pick it up on their next load, so the Settings page asks for a restart.
    fn switch_inference_threads(&mut self, threads: crate::config::InferenceThreads) {
        if threads == self.settings.inference_threads {
            return;
        }
        if let Some(pinned) = std::env::var("DICTATE_INFERENCE_THREADS")
            .ok()
            .as_deref()
            .and_then(crate::config::InferenceThreads::parse)
            && pinned != threads
        {
            let message = format!(
                "DICTATE_INFERENCE_THREADS={} overrides this setting",
                pinned.as_str()
            );
            dlog!(
                "Inference thread switch to {} refused: {message}",
                threads.as_str()
            );
            crate::notify::show(crate::notify::Kind::Info, "dictate", &message);
            return;
        }
        self.settings.inference_threads = threads;
        crate::config::refresh_inference_threads(threads);
        self.report_save_error(crate::config::save(&self.settings));
        Self::confirm_settings_change(
            &crate::tray::SettingsChange::InferenceThreads(threads),
            false,
        );
        self.sync_tray();
    }

    /// Change how long the speech model may sit idle before it is freed. The
    /// idle clock restarts, so a shorter choice never unloads right away.
    fn switch_unload_after(&mut self, choice: crate::config::UnloadAfter) {
        if choice == self.settings.unload_after {
            return;
        }
        self.settings.unload_after = choice;
        self.last_activity = Instant::now();
        self.persian_last_activity = Instant::now();
        self.report_save_error(crate::config::save(&self.settings));
        Self::confirm_settings_change(&crate::tray::SettingsChange::UnloadAfter(choice), false);
        self.sync_tray();
    }

    /// Free each language's speech model when it has been idle for the
    /// chosen time, separately: an unused language is freed while the other
    /// stays loaded. Never while recording, transcribing or switching models.
    fn check_idle_unload(&mut self) {
        let Some(limit) = self.settings.unload_after.duration() else {
            return;
        };
        if self.state != State::Idle || self.mode_switch.is_some() {
            return;
        }
        let idle = idle_languages(
            limit,
            (!self.models_unloaded).then(|| self.last_activity.elapsed()),
            self.loaded_persian_model
                .map(|_| self.persian_last_activity.elapsed()),
        );
        let mut freed = false;
        if idle.contains(&crate::config::Language::English) {
            if self
                .to_worker
                .send(Job::Unload(crate::config::Language::English))
                .is_err()
            {
                // The command path reports a dead worker itself.
                return;
            }
            self.models_unloaded = true;
            freed = true;
            dlog!(
                "English speech model idle for {} min: freeing its memory (unload_after = {})",
                limit.as_secs() / 60,
                self.settings.unload_after.as_str()
            );
        }
        if idle.contains(&crate::config::Language::Persian) {
            if self
                .to_worker
                .send(Job::Unload(crate::config::Language::Persian))
                .is_err()
            {
                return;
            }
            self.loaded_persian_model = None;
            freed = true;
            dlog!(
                "Persian speech model idle for {} min: freeing its memory (unload_after = {})",
                limit.as_secs() / 60,
                self.settings.unload_after.as_str()
            );
        }
        if freed {
            self.sync_tray();
            self.refresh_settings();
        }
    }

    /// Switch to a Persian Nano update that finished downloading, between
    /// recordings. The current model keeps working when it does not load.
    fn install_persian_nano_update(&mut self) {
        if self.state != State::Idle
            || self.mode_switch.is_some()
            || !NANO_UPDATE_READY.swap(false, Ordering::AcqRel)
        {
            return;
        }
        let selection = self.settings.persian.selection();
        if self.loaded_persian_model != Some(crate::config::SpeechModel::PersianNano)
            || selection.model != crate::config::ModelChoice::PersianNano
        {
            // Not in memory now: the next load picks the new files.
            return;
        }
        dlog!("Persian Nano update downloaded; loading it");
        self.begin_switch(selection);
    }

    /// Before a recording: when the model was freed, have the worker load it
    /// back first. The audio queues behind the load, so nothing is lost; the
    /// slower first result is logged and shown.
    fn reload_if_unloaded(&mut self) {
        if self.active_language == crate::config::Language::Persian {
            self.persian_last_activity = Instant::now();
            let unloaded =
                self.loaded_persian_model != self.settings.persian.selection().model.batch_model();
            // Always sent: a no-op when loaded, and a retry after a failed load.
            self.load_persian(unloaded);
            if unloaded {
                dlog!(
                    "warning: fallback: true; the Persian speech model is not in memory (freed after idling or not loaded at start); loading it before transcribing this recording"
                );
                crate::notify::show(
                    crate::notify::Kind::Info,
                    "dictate: loading the Persian speech model",
                    "Keep talking: your words are recorded and typed once it has loaded (a few seconds).",
                );
            }
            return;
        }
        self.last_activity = Instant::now();
        if !self.models_unloaded {
            return;
        }
        if self.to_worker.send(Job::Reload).is_err() {
            // The command path reports a dead worker itself.
            return;
        }
        self.models_unloaded = false;
        dlog!(
            "warning: fallback: true; the English speech model is not in memory (freed after idling or not loaded at start); loading it before transcribing this recording"
        );
        crate::notify::show(
            crate::notify::Kind::Info,
            "dictate: loading the speech model",
            "Keep talking: your words are recorded and typed once it has loaded (a few seconds).",
        );
    }

    /// Set the `Notifications` setting, update the effective switch, save.
    fn set_notifications(&mut self, new: bool) {
        self.settings.notifications = new;
        crate::config::refresh_notifications(new);
        self.report_save_error(crate::config::save(&self.settings));
        // Turning notifications off is confirmed even though they are now
        // off: the notification is the confirmation of that action.
        Self::confirm_settings_change(&crate::tray::SettingsChange::Notifications(new), !new);
        self.sync_tray();
    }

    /// Switch `language` to `mode` with the model last used in it.
    fn switch_mode(
        &mut self,
        language: crate::config::Language,
        mode: crate::config::DictationMode,
    ) {
        if language == crate::config::Language::Persian {
            match self.settings.persian.for_mode(mode) {
                Ok(target) => self.switch_selection(target),
                Err(message) => crate::notify::show(crate::notify::Kind::Info, "dictate", &message),
            }
            return;
        }
        let (target, fallback) =
            crate::config::Selection::for_mode(mode, self.settings.mode_models);
        if let Some(fallback) = fallback {
            dlog!(
                "warning: fallback: true; attempted={} mode={}; fallback={}; reason=unavailable on this platform",
                fallback.remembered.as_str(),
                mode.as_str(),
                fallback.used.as_str()
            );
            crate::notify::show(crate::notify::Kind::Info, "dictate", &fallback.message());
        }
        self.switch_selection(target);
    }

    /// Switch the model's language to `model`, keeping its mode when it can.
    fn switch_speech_model(&mut self, model: crate::config::ModelChoice) {
        let target = self.profile_selection(model.language()).with_model(model);
        self.switch_selection(target);
    }

    /// Switch the complete selection atomically. An incompatible mode is
    /// rejected; choosing a model supplies a compatible mode before loading.
    fn switch_selection(&mut self, target: SwitchTarget) {
        if self.state != State::Idle || self.mode_switch.is_some() {
            crate::notify::show(
                crate::notify::Kind::Info,
                "dictate",
                "Finish the current dictation or model switch first",
            );
            return;
        }
        if let Err(message) =
            crate::config::Selection::for_language(target.language(), target.mode, target.model)
        {
            crate::notify::show(crate::notify::Kind::Error, "dictate", &message);
            return;
        }
        if !target.model.available() {
            crate::notify::show(
                crate::notify::Kind::Error,
                "dictate",
                "Moonshine's runtime is available only on Linux x86_64/arm64",
            );
            return;
        }
        if target.language() == crate::config::Language::Persian {
            self.switch_persian(target);
            return;
        }
        let mut proposed = self.settings.clone();
        target.apply(&mut proposed);
        if crate::config::effective_selection(&proposed) != target {
            crate::notify::show(
                crate::notify::Kind::Info,
                "dictate",
                "DICTATE_MODE or DICTATE_SPEECH_MODEL overrides this selection",
            );
            return;
        }
        if target == crate::config::effective_selection(&self.settings) && !self.live_fallback {
            return;
        }
        if !self.english_mode().is_streaming()
            && target.model.batch_model().is_some()
            && self.loaded_asr_model == target.model.batch_model()
            && !switch_needs_download(target, self.loaded_asr_model)
        {
            self.complete_switch(target);
            return;
        }
        self.begin_switch(target);
    }

    /// Switch the Persian profile. A model that is not in memory needs no
    /// load now (it loads at start or on first use); a mode change keeps the
    /// loaded model; anything else loads off-thread and swaps in.
    fn switch_persian(&mut self, target: SwitchTarget) {
        let current = self.settings.persian.selection();
        if target == current {
            return;
        }
        if target.model == crate::config::ModelChoice::AvazNevis && target.model != current.model {
            // Validate the shared runtime before committing the selection, even on lazy load.
            self.begin_switch(target);
            return;
        }
        if switch_needs_download(target, self.loaded_persian_model) {
            self.begin_switch(target);
            return;
        }
        let resident = self.loaded_persian_model.is_some();
        if !resident || target.model == current.model {
            self.complete_switch(target);
            if !resident && self.settings.load_models_at_start && self.settings.persian.enabled() {
                self.load_persian(false);
            }
            return;
        }
        self.begin_switch(target);
    }

    /// Load the selected engine off-thread, then ask the worker to swap it in.
    fn begin_switch(&mut self, target: SwitchTarget) {
        let loaded = if target.language() == crate::config::Language::Persian {
            self.loaded_persian_model
        } else {
            self.loaded_asr_model
        };
        let download_first = switch_needs_download(target, loaded);
        lock_progress(&self.switch_progress).percent = 0;
        self.mode_switch = Some(ModelSwitch {
            target,
            downloading: download_first,
            first_use: false,
        });
        self.sync_tray();
        let previous = self.settings.mode;
        let to_worker = self.to_worker.clone();
        let proxy = self.menu_proxy.clone();
        let progress = Arc::clone(&self.switch_progress);
        std::thread::spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_model_switch_loader(
                    target,
                    previous,
                    download_first,
                    &to_worker,
                    &proxy,
                    &progress,
                );
            }));
            if outcome.is_err() {
                let message = "the model loader thread panicked";
                dlog!("error: {message}");
                crate::notify::show(
                    crate::notify::Kind::Error,
                    "dictate: could not switch model",
                    message,
                );
                send_switch_failed(&proxy);
            }
        });
    }

    /// Finish a switch once the worker holds the new model: update the
    /// settings, save, and confirm. The previous setting is untouched on
    /// every failure path, so reaching here means the switch landed.
    fn complete_switch(&mut self, target: SwitchTarget) {
        let language = target.language();
        let previous = self.profile_selection(language);
        target.apply(&mut self.settings);
        if language == crate::config::Language::English {
            crate::config::refresh_selection(self.settings.mode, self.settings.model);
            self.loaded_asr_model = target.model.batch_model();
            self.live_fallback = false;
        }
        self.report_save_error(crate::config::save(&self.settings));
        let change = if language == crate::config::Language::Persian
            || (previous.model != target.model && previous.mode != target.mode)
        {
            crate::tray::SettingsChange::Selection(target)
        } else if previous.model != target.model {
            crate::tray::SettingsChange::SpeechModel(target.model)
        } else {
            crate::tray::SettingsChange::Mode(target.mode)
        };
        // The switch made dictation unavailable: say plainly it's back.
        let first_use = self
            .mode_switch
            .as_ref()
            .is_some_and(|switch| switch.first_use);
        let body = if first_use {
            dlog!("{} downloaded and loaded", target.model.as_str());
            format!("{} is ready", target.model.display_name())
        } else if previous == target && target.model == crate::config::ModelChoice::PersianNano {
            // Nothing was chosen: a background update replaced the model.
            dlog!("Persian Nano updated");
            "Persian Nano was updated".to_string()
        } else {
            dlog!("{}", change.log_line());
            change.notification_body()
        };
        crate::notify::show_forced(
            crate::notify::Kind::Info,
            "dictate",
            &format!("{body} · Ready to dictate"),
        );
        self.mode_switch = None;
        self.sync_tray();
        start_persian_nano_update(self.persian_model_in_use());
    }

    /// Log + notify a start request refused while a mode switch loads, and
    /// build its `err` reply.
    fn model_loading_refused(&self) -> String {
        let message = "The speech model is still loading.";
        dlog!("error: {message}");
        crate::notify::show(crate::notify::Kind::Error, "dictate", message);
        "err model loading".to_string()
    }

    /// Log a settings change and confirm it with an Info notification, so
    /// every change gives visible feedback. `force` bypasses the notification
    /// switch: the "Notifications: off" toggle and mode switches
    /// (`Mode: <name>`, always shown) use it.
    fn confirm_settings_change(change: &crate::tray::SettingsChange, force: bool) {
        dlog!("{}", change.log_line());
        let body = change.notification_body();
        if force {
            crate::notify::show_forced(crate::notify::Kind::Info, "dictate", &body);
        } else {
            crate::notify::show(crate::notify::Kind::Info, "dictate", &body);
        }
    }

    /// Log and notify a settings-save failure (the in-memory value stays).
    fn report_save_error(&mut self, result: anyhow::Result<()>) {
        self.settings_save_error = None;
        if let Err(err) = result {
            self.settings_save_error = Some(format!("Could not save settings: {err:#}"));
            dlog!("error: {err:#}");
            crate::notify::show(
                crate::notify::Kind::Error,
                "dictate: could not save settings",
                &format!("{err:#}"),
            );
        }
    }

    /// Start the modifier-key listener if it isn't running yet (macOS only).
    /// The tap reports chord events back as `UserEvent::Chord`.
    #[cfg(target_os = "macos")]
    fn ensure_modifier_tap(&mut self) -> Result<(), String> {
        if self.modifier_tap.is_some() {
            return Ok(());
        }
        let proxy = self.menu_proxy.clone();
        let tap = crate::modtap::ModifierTap::start(move |language, event| {
            if proxy.send_event(UserEvent::Chord(language, event)).is_err() {
                dlog!(
                    "dictate: modifier-key listener: the event loop is closed; dropping a chord event"
                );
            }
        })?;
        self.modifier_tap = Some(tap);
        Ok(())
    }

    /// The keys to request for each language with a shortcut: the current
    /// ones, or the pending choice for the language being changed.
    #[cfg(target_os = "linux")]
    fn wayland_preferred(&self) -> Vec<(crate::config::Language, String)> {
        crate::config::Language::ALL
            .into_iter()
            .filter_map(|language| {
                let display = match &self.pending_wayland_shortcut {
                    Some((pending, display)) if *pending == language => display.clone(),
                    _ => self.hotkey_display[language as usize].clone(),
                };
                (!crate::hotkey::is_off(&display)).then_some((language, display))
            })
            .collect()
    }

    #[cfg(target_os = "linux")]
    fn start_wayland_shortcut(&mut self) {
        self.wayland_generation = self.wayland_generation.wrapping_add(1);
        let generation = self.wayland_generation;
        self.wayland_portal_ready = false;
        self.wayland_shortcut_status = Some("Connecting to the desktop shortcut service…".into());
        self.press_started = None;
        self.press_language = None;
        let proxy = self.menu_proxy.clone();
        // The new worker waits for the old session to close, off the UI thread.
        let previous = self.wayland_portal.take();
        self.wayland_portal = Some(crate::wayland_shortcut::Portal::start(
            self.wayland_preferred(),
            previous,
            move |event| {
                let _ = proxy.send_event(UserEvent::WaylandShortcut(generation, event));
            },
        ));
    }

    #[cfg(target_os = "linux")]
    fn update_wayland_shortcut_status(&mut self) {
        if !self.wayland_portal_ready || !crate::hotkey::hyprland_session() {
            return;
        }
        let lines: Vec<String> = crate::config::Language::ALL
            .into_iter()
            .filter(|language| !crate::hotkey::is_off(&self.hotkey_display[*language as usize]))
            .map(|language| {
                let display = &self.hotkey_display[language as usize];
                let name = language.display_name();
                match crate::wayland_shortcut::hyprland::active(language, display) {
                    Ok(true) => format!("{name}: active, {display} · tap to toggle, hold to talk"),
                    Ok(false) => format!(
                        "{name}: desktop service connected. Choose Enable shortcut to bind the selected keys."
                    ),
                    Err(err) => format!("{name}: desktop service connected. {err:#}"),
                }
            })
            .collect();
        self.wayland_shortcut_status = Some(lines.join("\n"));
    }

    #[cfg(target_os = "linux")]
    fn handle_wayland_shortcut(&mut self, event: crate::wayland_shortcut::Event) {
        use crate::wayland_shortcut::Event;
        match event {
            Event::Ready(triggers) => {
                self.wayland_portal_ready = true;
                if crate::hotkey::hyprland_session()
                    && std::mem::take(&mut self.hyprland_install_after_ready)
                    && let Some((language, display)) = self.pending_wayland_shortcut.take()
                {
                    self.spawn_hyprland_install(language, &display);
                } else if !crate::hotkey::hyprland_session()
                    && let Some((language, display)) = self.pending_wayland_shortcut.take()
                {
                    self.shortcut_busy = false;
                    self.finish_hotkey_switch(language, &display);
                }
                let lines: Vec<String> = triggers
                    .into_iter()
                    .map(|(language, trigger)| match trigger {
                        Some(trigger) => format!(
                            "{} shortcut: {trigger} · tap to toggle, hold to talk",
                            language.display_name()
                        ),
                        None => format!(
                            "{} action registered; assign its keys in your desktop's Keyboard Shortcuts settings.",
                            language.display_name()
                        ),
                    })
                    .collect();
                self.wayland_shortcut_status = Some(lines.join("\n"));
                self.update_wayland_shortcut_status();
                dlog!(
                    "Wayland shortcut: {}",
                    self.wayland_shortcut_status.as_deref().unwrap_or_default()
                );
            }
            Event::Unavailable(message) => {
                self.wayland_portal_ready = false;
                // Losing the release signal must not leave a hold recording
                // running indefinitely. A completed tap remains controllable
                // through the tray or socket.
                if self.press_started.is_some() && !self.tap_armed && self.state == State::Recording
                {
                    drop(self.handle_command(Command::Cancel));
                }
                self.press_started = None;
                self.press_language = None;
                self.tap_armed = false;
                if !crate::hotkey::hyprland_session()
                    || self.pending_wayland_shortcut.is_none()
                    || std::mem::take(&mut self.hyprland_install_after_ready)
                {
                    self.shortcut_busy = false;
                    self.pending_wayland_shortcut = None;
                }
                self.wayland_shortcut_status = Some(message.clone());
                dlog!("Wayland shortcut: {message}");
            }
            Event::Notice(message) => {
                dlog!("Wayland shortcut: {message}");
                self.last_shortcut_error = Some(message);
            }
            Event::Trigger(language, state) => {
                if self.wayland_portal_ready {
                    self.handle_trigger(state, language);
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    fn switch_wayland_shortcut(&mut self, language: crate::config::Language, display: &str) {
        if crate::hotkey::is_off(display) {
            // Re-register without the Persian action; nothing to bind.
            self.hotkey_display[language as usize] = display.to_string();
            self.start_wayland_shortcut();
            self.finish_hotkey_switch(language, display);
            return;
        }
        if let Err(err) = crate::wayland_shortcut::hyprland::shortcut(display) {
            self.shortcut_failed(display, &format!("{err:#}"));
            return;
        }
        self.last_shortcut_error = None;
        // A newly enabled action must be registered before it can be bound.
        let registered = !crate::hotkey::is_off(&self.hotkey_display[language as usize]);
        if crate::hotkey::hyprland_session() && !registered {
            // Register the action, then bind its keys once the portal is ready.
            self.pending_wayland_shortcut = Some((language, display.to_string()));
            self.shortcut_busy = true;
            self.hyprland_install_after_ready = true;
            self.start_wayland_shortcut();
            return;
        }
        if !self.wayland_portal_ready {
            self.pending_wayland_shortcut = Some((language, display.to_string()));
            self.shortcut_busy = true;
            self.start_wayland_shortcut();
            // On Hyprland enabling the physical key is a separate step after
            // the action is registered; do not save an unbound selection.
            if crate::hotkey::hyprland_session() {
                self.pending_wayland_shortcut = None;
                self.shortcut_busy = false;
                self.last_shortcut_error = Some(
                    "Connecting to the shortcut service. Choose Enable shortcut once connected."
                        .into(),
                );
            }
            return;
        }
        if crate::hotkey::hyprland_session() {
            self.spawn_hyprland_install(language, display);
        } else {
            self.pending_wayland_shortcut = Some((language, display.to_string()));
            self.shortcut_busy = true;
            self.start_wayland_shortcut();
        }
    }

    /// Check, bind and verify `language`'s Hyprland shortcut off-thread; the
    /// outcome arrives as [`UserEvent::WaylandShortcutInstalled`].
    #[cfg(target_os = "linux")]
    fn spawn_hyprland_install(&mut self, language: crate::config::Language, display: &str) {
        self.shortcut_busy = true;
        self.pending_wayland_shortcut = Some((language, display.to_string()));
        self.wayland_shortcut_status = Some("Checking and applying the Hyprland shortcut…".into());
        let display = display.to_string();
        let proxy = self.menu_proxy.clone();
        std::thread::spawn(move || {
            let result = crate::wayland_shortcut::hyprland::install(language, &display)
                .map_err(|err| format!("{err:#}"));
            let _ = proxy.send_event(UserEvent::WaylandShortcutInstalled(
                language, display, result,
            ));
        });
    }

    /// Make `language`'s trigger `trigger` (`None`: no shortcut). The new one
    /// is registered first, so a failure keeps the old one; then the old one
    /// is removed.
    fn install_trigger(
        &mut self,
        language: crate::config::Language,
        trigger: Option<crate::hotkey::Trigger>,
    ) -> Result<(), String> {
        let index = language as usize;
        let old_key = self.hotkeys[index];
        let new_key = match trigger {
            Some(crate::hotkey::Trigger::Key(new_key)) => {
                if self._hotkey_manager.is_none() {
                    self._hotkey_manager =
                        Some(GlobalHotKeyManager::new().map_err(|err| format!("{err}"))?);
                }
                let Some(manager) = &self._hotkey_manager else {
                    return Err("the hotkey manager is gone".to_string());
                };
                if old_key != Some(new_key) {
                    manager.register(new_key).map_err(|err| format!("{err}"))?;
                }
                #[cfg(target_os = "macos")]
                if let Some(tap) = &self.modifier_tap {
                    tap.set_chord(language, None);
                }
                Some(new_key)
            }
            Some(crate::hotkey::Trigger::Chord(chord)) => {
                #[cfg(target_os = "macos")]
                {
                    self.ensure_modifier_tap()?;
                    if let Some(tap) = &self.modifier_tap {
                        tap.set_chord(language, Some(chord));
                    }
                    None
                }
                #[cfg(not(target_os = "macos"))]
                {
                    let _ = chord;
                    // Unreachable: resolve rejects chords on other systems.
                    return Err(
                        "Shortcuts with only modifier keys work only on macOS. Add a key, for example Ctrl+Alt+Space."
                            .to_string(),
                    );
                }
            }
            None => {
                #[cfg(target_os = "macos")]
                if let Some(tap) = &self.modifier_tap {
                    tap.set_chord(language, None);
                }
                None
            }
        };
        // The new trigger works: drop the old key, if it changed.
        if let Some(old) = old_key
            && Some(old) != new_key
            && let Some(manager) = &self._hotkey_manager
            && let Err(err) = manager.unregister(old)
        {
            dlog!(
                "error: Could not unregister the {} shortcut {}: {err}",
                language.display_name(),
                self.hotkey_display[index]
            );
        }
        self.hotkeys[index] = new_key;
        Ok(())
    }

    /// Switch `language`'s shortcut to `display` (`"off"` turns the Persian
    /// one off). The two languages can't share keys. Failures notify and keep
    /// the old shortcut.
    fn switch_hotkey(&mut self, language: crate::config::Language, display: &str) {
        if self.state != State::Idle || self.shortcut_busy {
            self.shortcut_failed(
                display,
                "Finish the current recording or shortcut setup before changing shortcuts.",
            );
            return;
        }
        let off = crate::hotkey::is_off(display);
        if off && language == crate::config::Language::English {
            self.shortcut_failed(display, "The English shortcut can't be turned off.");
            return;
        }
        let other = match language {
            crate::config::Language::English => crate::config::Language::Persian,
            crate::config::Language::Persian => crate::config::Language::English,
        };
        let other_display = &self.hotkey_display[other as usize];
        if !off
            && !crate::hotkey::is_off(other_display)
            && crate::config_cli::same_shortcut(display, other_display)
        {
            let message = format!(
                "The {} shortcut already uses these keys; choose another one.",
                other.display_name()
            );
            self.shortcut_failed(display, &message);
            return;
        }
        #[cfg(target_os = "linux")]
        if crate::hotkey::wayland_session() {
            self.switch_wayland_shortcut(language, display);
            return;
        }
        if display == self.hotkey_display[language as usize] {
            self.last_shortcut_error = None;
            return;
        }
        let trigger = if off {
            None
        } else {
            match crate::hotkey::resolve_file_hotkey(display, cfg!(target_os = "macos")) {
                Ok(config) => Some(config.trigger),
                Err(message) => {
                    self.shortcut_failed(display, &message);
                    return;
                }
            }
        };
        match self.install_trigger(language, trigger) {
            Ok(()) => self.finish_hotkey_switch(language, display),
            Err(message) => self.shortcut_failed(display, &message),
        }
    }

    /// Save a successful shortcut switch, clear the press state, log and
    /// confirm it. Turning the Persian shortcut off frees its model; turning
    /// it on loads it when models load at start.
    fn finish_hotkey_switch(&mut self, language: crate::config::Language, display: &str) {
        self.hotkey_display[language as usize] = display.to_string();
        self.press_started = None;
        self.press_language = None;
        self.tap_armed = false;
        self.chord_started_recording = false;
        self.last_shortcut_error = None;
        match language {
            crate::config::Language::English => self.settings.hotkey = display.to_string(),
            crate::config::Language::Persian => {
                self.settings.persian.hotkey = display.to_string();
                if !self.settings.persian.enabled() {
                    if self.loaded_persian_model.take().is_some()
                        && self
                            .to_worker
                            .send(Job::Unload(crate::config::Language::Persian))
                            .is_err()
                    {
                        dlog!("error: Could not ask the worker to free the Persian model");
                    }
                } else if self.settings.load_models_at_start && self.loaded_persian_model.is_none()
                {
                    self.load_persian(false);
                }
            }
        }
        self.report_save_error(crate::config::save(&self.settings));
        dlog!(
            "{} shortcut: {} (tap to toggle, hold to talk)",
            language.display_name(),
            crate::hotkey::shortcut_label(display, cfg!(target_os = "macos"))
        );
        Self::confirm_settings_change(
            &crate::tray::SettingsChange::Shortcut(language, display.to_string()),
            false,
        );
        self.sync_tray();
    }

    /// Record a failed shortcut switch for the Settings page's inline error
    /// and notify it.
    fn shortcut_failed(&mut self, display: &str, err: &str) {
        self.last_shortcut_error = Some(err.to_string());
        crate::notify::show(
            crate::notify::Kind::Error,
            &format!(
                "dictate: could not use shortcut {}",
                crate::hotkey::shortcut_label(display, cfg!(target_os = "macos"))
            ),
            err,
        );
    }

    /// Open the Settings window, or focus it when it is already open. A GL
    /// init failure is logged + notified; the daemon keeps running.
    fn open_settings(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(window) = &self.settings_window {
            window.focus();
            return;
        }
        // Fresh per-open page state: stale errors go, and start-at-login is
        // queried once (never per frame).
        self.last_shortcut_error = None;
        match crate::autostart::status() {
            Ok(status) => {
                self.autostart_cache = Some(status.enabled);
                self.autostart_error = None;
            }
            Err(err) => {
                let message = format!("{err:#}");
                dlog!("error: {message}");
                self.autostart_cache = None;
                self.autostart_error = Some(message);
            }
        }
        self.refresh_hyprland_binds();
        match crate::settings_ui::SettingsWindow::open(event_loop) {
            Ok(window) => {
                // Focus the new window too: on macOS the app is Accessory and
                // would otherwise stay behind other windows.
                window.focus();
                window.request_redraw();
                self.settings_window = Some(window);
            }
            Err(err) => {
                let message = format!("{err:#}");
                dlog!("error: dictate: could not open Settings: {message}");
                crate::notify::show(
                    crate::notify::Kind::Error,
                    "dictate: could not open Settings",
                    &message,
                );
            }
        }
    }

    /// Paint one Settings frame. The window is taken out while egui runs so
    /// the page can read daemon state; the page's intents apply after the
    /// frame through the daemon's settings code paths. A frame failure drops
    /// the window (already out), and the daemon keeps running.
    fn redraw_settings(&mut self, event_loop: &ActiveEventLoop) {
        let Some(mut window) = self.settings_window.take() else {
            return;
        };
        let progress = lock_progress(&self.switch_progress).clone();
        let dictionary = crate::dictionary::current();
        let view = crate::settings_ui::page::PageView {
            settings: &self.settings,
            mics: &self.mics,
            active_mic: self.active_mic.as_deref(),
            switch_target: self.mode_switch.as_ref().map(|switch| switch.target),
            downloading: self
                .mode_switch
                .as_ref()
                .is_some_and(|switch| switch.downloading && progress.percent < 100),
            download_percent: progress.percent,
            checking_speed: progress.checking_speed,
            last_speed_check: progress.last_check,
            wayland: crate::hotkey::wayland_session(),
            hyprland: crate::hotkey::hyprland_session(),
            dictate_binds: self.hyprland_binds.as_deref(),
            shortcut_status: self.wayland_shortcut_status.as_deref(),
            shortcut_busy: self.shortcut_busy || self.state != State::Idle,
            autostart_on: self.autostart_cache,
            autostart_error: self.autostart_error.as_deref(),
            shortcut_error: self.last_shortcut_error.as_deref(),
            dictionary: &dictionary,
            http_server: self.http_server_view(),
            version: env!("CARGO_PKG_VERSION"),
        };
        let mut actions = Vec::new();
        // The recording state lives with the window but is borrowed by the
        // page for the frame, so it is taken out and put back around `redraw`
        // (a failed frame drops the window, and the state with it).
        let mut capture = std::mem::take(&mut window.capture);
        let mut server_form = std::mem::take(&mut window.server_form);
        let outcome = window.redraw(event_loop, |ui| {
            actions =
                crate::settings_ui::page::show_page(ui, &view, &mut capture, &mut server_form);
        });
        match outcome {
            Ok(delay) => {
                let changed = !actions.is_empty();
                for action in actions {
                    if let Err(err) = self.apply_page_action(action) {
                        dlog!("error: Settings change failed: {err:#}");
                        crate::notify::show(
                            crate::notify::Kind::Error,
                            "dictate",
                            &err.to_string(),
                        );
                    }
                }
                window.capture = capture;
                window.server_form = server_form;
                // egui-winit turns keys into clipboard events when it receives
                // them, so the flag follows the recording state after every
                // frame: keys pressed after the Record click arrive as plain
                // `Event::Key`.
                window.set_clipboard_shortcuts(!window.capture.recording);
                if changed || delay.is_zero() {
                    // Changed settings repaint at once; an animation or a
                    // follow-up layout repaints without leaving Wait.
                    window.request_redraw();
                } else if delay != Duration::MAX {
                    // A delayed repaint (a tooltip or blink): sleep until then.
                    event_loop.set_control_flow(ControlFlow::WaitUntil(Instant::now() + delay));
                }
                self.settings_window = Some(window);
            }
            Err(err) => {
                let message = format!("{err:#}");
                dlog!("error: dictate: Settings window failed: {message}");
                crate::notify::show(
                    crate::notify::Kind::Error,
                    "dictate: Settings window failed",
                    &message,
                );
                event_loop.set_control_flow(ControlFlow::Wait);
            }
        }
    }

    /// Repaint the Settings window if it is open (daemon state changed under
    /// it). Closed: no-op.
    fn refresh_settings(&self) {
        // Download progress arrives here too: keep the tray's percentage live.
        if self.mode_switch.is_some() {
            self.sync_tray();
        }
        if let Some(window) = &self.settings_window {
            window.request_redraw();
        }
    }

    /// Apply one Settings-page intent through the daemon's settings code
    /// paths (save, notify, the background model-switch threads).
    fn apply_page_action(
        &mut self,
        action: crate::settings_ui::page::PageAction,
    ) -> anyhow::Result<String> {
        use crate::settings_ui::page::PageAction::*;
        let mut proposed = self.settings.clone();
        match &action {
            ConfigureShortcut => {
                #[cfg(target_os = "linux")]
                anyhow::ensure!(
                    self.wayland_portal.is_some(),
                    "Desktop shortcut service is unavailable"
                );
                #[cfg(not(target_os = "linux"))]
                anyhow::bail!("Desktop shortcut configuration is Linux only");
            }
            SelectMic(id) => {
                anyhow::ensure!(
                    self.state != State::Recording,
                    "Finish the current dictation first"
                );
                if !id.is_empty() {
                    crate::config_cli::validate_mic(id, &self.mic_session.list_microphones()?)?;
                }
            }
            SelectMode(..) | SelectSpeechModel(_) => {
                anyhow::ensure!(
                    !self.worker.is_finished(),
                    "Transcription worker stopped; restart the daemon"
                );
                anyhow::ensure!(
                    self.state == State::Idle && self.mode_switch.is_none(),
                    "Finish the current dictation or model switch first"
                );
                crate::config_cli::edit(&mut proposed, &action)?;
                anyhow::ensure!(
                    crate::config::effective_selection(&proposed)
                        == crate::config::Selection::from_settings(&proposed),
                    "Environment overrides this selection"
                );
            }
            SelectInferenceThreads(value) => {
                if let Some(pinned) = std::env::var("DICTATE_INFERENCE_THREADS")
                    .ok()
                    .and_then(|v| crate::config::InferenceThreads::parse(&v))
                {
                    anyhow::ensure!(
                        pinned == *value,
                        "DICTATE_INFERENCE_THREADS overrides this setting"
                    );
                }
            }
            SelectShortcut(language, value) => {
                let key = match language {
                    crate::config::Language::English => "shortcut",
                    crate::config::Language::Persian => "persian-shortcut",
                };
                crate::config_cli::parse(key, value)?;
            }
            _ => {}
        }
        let selection = matches!(action, SelectMode(..) | SelectSpeechModel(_));
        let configure = matches!(action, ConfigureShortcut);
        let shortcut = matches!(action, SelectShortcut(..));
        let autostart = matches!(action, SetAutostart(_));
        let server_start = matches!(action, StartHttpServer | RestartHttpServer);
        self.settings_save_error = None;
        self.apply_page_action_inner(action);
        self.refresh_settings();
        if let Some(error) = &self.settings_save_error {
            anyhow::bail!("{error}");
        }
        if server_start && let Some(error) = &self.http_server_error {
            anyhow::bail!("{error}");
        }
        if shortcut {
            if let Some(error) = &self.last_shortcut_error {
                anyhow::bail!("{error}");
            }
            if self.shortcut_busy {
                return Ok("ok shortcut setup started; see Settings for progress".into());
            }
        }
        if autostart && let Some(error) = &self.autostart_error {
            anyhow::bail!("{error}");
        }
        if configure {
            return Ok("ok desktop shortcut configuration requested".into());
        }
        if selection && self.mode_switch.is_some() {
            return Ok("ok switch started; dictate status / Settings shows progress; failures are reported via notifications and the daemon log".into());
        }
        Ok("ok saved; environment overrides still apply; loaded inference engines use new threads on their next load".into())
    }

    fn apply_page_action_inner(&mut self, action: crate::settings_ui::page::PageAction) {
        use crate::settings_ui::page::PageAction;
        match action {
            PageAction::SelectMic(id) => self.switch_microphone(&id),
            PageAction::RefreshMics => self.refresh_microphones(),
            PageAction::RefreshBinds => self.refresh_hyprland_binds(),
            PageAction::SelectMode(language, mode) => self.switch_mode(language, mode),
            PageAction::SelectSpeechModel(model) => self.switch_speech_model(model),
            PageAction::SelectInferenceThreads(threads) => self.switch_inference_threads(threads),
            PageAction::SelectUnloadAfter(choice) => self.switch_unload_after(choice),
            PageAction::SelectShortcut(language, display) => self.switch_hotkey(language, &display),
            PageAction::ConfigureShortcut =>
            {
                #[cfg(target_os = "linux")]
                if let Some(portal) = &self.wayland_portal {
                    portal.configure();
                }
            }
            PageAction::SetSounds(on) => self.set_sounds(on),
            PageAction::SetNotifications(on) => self.set_notifications(on),
            PageAction::SetGpu(on) => self.set_gpu(on),
            PageAction::SetLoadAtStart(on) => self.set_load_at_start(on),
            PageAction::SetAutostart(on) => self.apply_autostart(on),
            PageAction::StartHttpServer => self.start_http_server(false),
            PageAction::StopHttpServer => self.stop_http_server(false),
            PageAction::RestartHttpServer => self.stop_http_server(true),
            PageAction::GenerateHttpToken => self.generate_http_token(),
            PageAction::SetServerSetting(key, value) => self.set_server_setting(&key, &value),
            PageAction::OpenLog => self.open_daemon_log(),
            PageAction::OpenReleases => self.open_releases(),
            PageAction::EditDictionary => self.edit_dictionary(),
        }
    }

    /// Turn start-at-login on or off from the Settings page, caching the
    /// outcome for the checkbox and the inline error.
    fn apply_autostart(&mut self, on: bool) {
        let outcome = if on {
            crate::autostart::enable()
        } else {
            crate::autostart::disable()
        }
        .and_then(|()| crate::autostart::status());
        match outcome {
            Ok(status) => {
                self.autostart_cache = Some(status.enabled);
                self.autostart_error = None;
                dlog!(
                    "Start at login: {}",
                    if status.enabled { "on" } else { "off" }
                );
            }
            Err(err) => {
                let message = format!("{err:#}");
                dlog!("error: {message}");
                self.autostart_error = Some(message);
                // Show the truth, whatever the toggle achieved.
                self.autostart_cache = crate::autostart::status().ok().map(|status| status.enabled);
            }
        }
    }

    /// Open the daemon log file in the default app.
    fn open_daemon_log(&self) {
        let result =
            daemon_log_path().and_then(|path| crate::tray::open_target(&path.to_string_lossy()));
        if let Err(err) = result {
            let message = format!("{err:#}");
            dlog!("error: {message}");
            crate::notify::show(crate::notify::Kind::Error, "dictate", &message);
        }
    }

    /// Open `dictionary.txt` in the default app, creating it first.
    fn edit_dictionary(&self) {
        let result = crate::dictionary::path().and_then(|path| {
            crate::dictionary::ensure_file(&path)?;
            crate::tray::open_target(&path.to_string_lossy())
        });
        if let Err(err) = result {
            let message = format!("{err:#}");
            dlog!("error: {message}");
            crate::notify::show(crate::notify::Kind::Error, "dictate", &message);
        }
    }

    /// Open the GitHub releases page in the default browser.
    fn open_releases(&self) {
        if let Err(err) = crate::tray::open_target(crate::settings_ui::page::RELEASES_URL) {
            let message = format!("{err:#}");
            dlog!("error: {message}");
            crate::notify::show(crate::notify::Kind::Error, "dictate", &message);
        }
    }

    /// Run the state-machine action, updating `state`, and return the reply.
    /// I/O failures are logged and turn the reply into `err ...`.
    fn run_action(&mut self, action: Action, new_state: State, ok_reply: &str) -> String {
        let reply = match action {
            Action::None => {
                self.state = new_state;
                ok_reply.to_string()
            }
            Action::StartRecording => self.start_recording(new_state, ok_reply),
            Action::StopRecording => self.stop_recording(new_state, ok_reply),
            Action::CancelRecording => self.cancel_recording(new_state, ok_reply),
        };
        if self.state == State::Transcribing {
            self.busy_notice = Some(crate::notify::delayed_status(
                BUSY_NOTICE_DELAY,
                "Transcribing your recording…",
            ));
        }
        reply
    }

    /// Start the mic, plus a feeder thread in pauses/live mode. Pauses mode
    /// without a voice detector falls back to whole for the recording (logged
    /// + notified, not silent).
    fn start_recording(&mut self, new_state: State, ok_reply: &str) -> String {
        self.refresh_microphones();
        let mic = crate::config::resolve_microphone(
            &self.settings.microphone,
            std::env::var("DICTATE_MICROPHONE").ok().as_deref(),
        );
        match self.mic_session.start(mic.as_deref()) {
            Ok(started) => {
                self.active_mic = Some(started.mic_name().to_string());
                if self.to_worker.send(Job::Use(self.active_language)).is_err() {
                    dlog!("error: Could not tell the worker which language is recording");
                }
                self.reload_if_unloaded();
                match (self.active_language, self.current_mode()) {
                    (_, crate::config::Mode::Pauses) => self.start_pauses_feeder(&started),
                    (crate::config::Language::Persian, crate::config::Mode::Live) => {
                        self.begin_tinyasr_recording();
                        self.start_tinyasr_feeder(&started);
                    }
                    (_, crate::config::Mode::Live) => self.start_live_feeder(&started),
                    (_, crate::config::Mode::Moonshine) => {
                        self.begin_moonshine_recording();
                        self.start_moonshine_feeder(&started);
                    }
                    (_, crate::config::Mode::Whole) => {}
                }
                self.recorder = Some(started);
                self.state = new_state;
                crate::cue::play_start();
                ok_reply.to_string()
            }
            Err(err) => {
                dlog!("error: {err:#}");
                crate::notify::show(
                    crate::notify::Kind::Error,
                    "dictate: recording failed",
                    &format!("{err:#}"),
                );
                format!("err {err:#}")
            }
        }
    }

    /// Spawn the pauses feeder (VAD segmentation) for a recording. Without a
    /// voice detector this recording runs whole (already logged + notified).
    fn start_pauses_feeder(&mut self, started: &crate::mic::Recorder) {
        let Some(mut vad) = self.take_streaming_vad() else {
            return;
        };
        vad.reset();
        let buffer = started.buffer_handle();
        let sample_rate = started.sample_rate();
        let (control_tx, control_rx) = mpsc::channel::<FeederCmd>();
        let to_worker = self.to_worker.clone();
        let thread = std::thread::spawn(move || {
            feeder_loop(vad, buffer, sample_rate, control_rx, to_worker)
        });
        self.feeder = Some(FeederSession::Pauses {
            control_tx,
            thread: Some(thread),
        });
    }

    /// Spawn the live feeder (16 kHz audio, no VAD) for a recording.
    fn start_live_feeder(&mut self, started: &crate::mic::Recorder) {
        let buffer = started.buffer_handle();
        let sample_rate = started.sample_rate();
        let (control_tx, control_rx) = mpsc::channel::<FeederCmd>();
        let to_worker = self.to_worker.clone();
        let thread = std::thread::spawn(move || {
            live_feeder_loop(buffer, sample_rate, control_rx, to_worker)
        });
        self.feeder = Some(FeederSession::Live {
            control_tx,
            thread: Some(thread),
        });
    }

    /// Tell the worker a new Moonshine recording is starting, so it discards
    /// any stale stream/cursor before the feeder's first chunk arrives.
    fn begin_moonshine_recording(&self) {
        if self.to_worker.send(Job::MoonshineStart).is_err() {
            // The command path reports a dead worker itself.
            dlog!("error: Could not tell the worker that a Moonshine recording started");
        }
    }

    /// Spawn the Moonshine feeder (16 kHz audio, no VAD). The worker owns the
    /// stateful native stream; this thread only resamples and forwards audio.
    fn start_moonshine_feeder(&mut self, started: &crate::mic::Recorder) {
        let buffer = started.buffer_handle();
        let sample_rate = started.sample_rate();
        let (control_tx, control_rx) = mpsc::channel::<FeederCmd>();
        let to_worker = self.to_worker.clone();
        let thread = std::thread::spawn(move || {
            moonshine_feeder_loop(buffer, sample_rate, control_rx, to_worker)
        });
        self.feeder = Some(FeederSession::Moonshine {
            control_tx,
            thread: Some(thread),
        });
    }

    /// Tell the worker a new TinyASR Persian Live recording is starting.
    fn begin_tinyasr_recording(&self) {
        if self.to_worker.send(Job::TinyAsrStart).is_err() {
            dlog!("error: Could not tell the worker that a TinyASR live recording started");
        }
    }

    /// Spawn the TinyASR Persian Live feeder (16 kHz audio; TinyASR runs its
    /// own internal Silero VAD and end-of-turn head).
    fn start_tinyasr_feeder(&mut self, started: &crate::mic::Recorder) {
        let buffer = started.buffer_handle();
        let sample_rate = started.sample_rate();
        let (control_tx, control_rx) = mpsc::channel::<FeederCmd>();
        let to_worker = self.to_worker.clone();
        let thread = std::thread::spawn(move || {
            tinyasr_feeder_loop(buffer, sample_rate, control_rx, to_worker)
        });
        self.feeder = Some(FeederSession::TinyAsr {
            control_tx,
            thread: Some(thread),
        });
    }

    /// A voice detector for a streaming recording, reusing the daemon's Vad
    /// across recordings (loaded lazily on the first one). `None` means
    /// whole-recording mode for this recording: the missing or broken file
    /// was already logged + notified, so the fallback is explicit.
    fn take_streaming_vad(&mut self) -> Option<crate::vad::Vad> {
        if let Some(vad) = self.vad.take() {
            return Some(vad);
        }
        if crate::model::vad_model_path_checked().is_err() {
            let body = "Run \"dictate download\" to enable Type while speaking. Using whole-recording mode.";
            dlog!("error: dictate: voice detector missing: {body}");
            crate::notify::show(
                crate::notify::Kind::Error,
                "dictate: voice detector missing",
                body,
            );
            return None;
        }
        match crate::vad::Vad::load_default() {
            Ok(vad) => Some(vad),
            Err(err) => {
                let body = format!("{err:#}. Using whole-recording mode.");
                dlog!("error: dictate: voice detector failed: {body}");
                crate::notify::show(
                    crate::notify::Kind::Error,
                    "dictate: voice detector failed",
                    &body,
                );
                None
            }
        }
    }

    /// Stop the mic. With a feeder (pauses/live): it sends the tail plus
    /// `End`/`LiveEnd` and the state stays Transcribing until the worker is
    /// done. Whole mode: today's exact path (one `Full` job at stop).
    fn stop_recording(&mut self, new_state: State, ok_reply: &str) -> String {
        if self.feeder.is_some() {
            return self.stop_streaming(new_state, ok_reply);
        }
        match self.recorder.take() {
            Some(started) => match started.stop() {
                Ok(samples) => match self.to_worker.send(Job::Full(samples)) {
                    Ok(()) => {
                        self.state = new_state;
                        crate::cue::play_stop();
                        ok_reply.to_string()
                    }
                    Err(err) => {
                        self.state = State::Idle;
                        self.recording_failed(format!(
                            "Could not queue audio for transcription: {err}"
                        ))
                    }
                },
                Err(err) => {
                    self.state = State::Idle;
                    self.recording_failed(format!("{err:#}"))
                }
            },
            None => {
                self.state = State::Idle;
                self.recording_failed(
                    "the daemon was recording but its recorder is gone".to_string(),
                );
                "err not recording".to_string()
            }
        }
    }

    /// Stop a pauses/live recording via the feeder thread.
    fn stop_streaming(&mut self, new_state: State, ok_reply: &str) -> String {
        // A mic failure discards the recording instead of finishing it.
        if let Some(recorder) = &self.recorder
            && let Some(text) = recorder.stream_error()
        {
            self.finish_feeder(FeederCmd::Cancel);
            self.recorder = None;
            self.state = State::Idle;
            return self.recording_failed(format!("Microphone stream error: {text}"));
        }
        let Some(recorder) = self.recorder.take() else {
            self.finish_feeder(FeederCmd::Cancel);
            self.state = State::Idle;
            self.recording_failed("the daemon was recording but its recorder is gone".to_string());
            return "err not recording".to_string();
        };
        // Let the device deliver its buffered tail before the stream is
        // dropped (the feeder drains the shared buffer next).
        recorder.drain();
        recorder.warn_about_glitch();
        drop(recorder);
        self.finish_feeder(FeederCmd::Stop);
        self.state = new_state;
        crate::cue::play_stop();
        ok_reply.to_string()
    }

    /// Cancel the recording. Streaming on: the feeder sends `Cancel` and the
    /// worker discards queued segments (already-typed text stays).
    fn cancel_recording(&mut self, new_state: State, ok_reply: &str) -> String {
        self.finish_feeder(FeederCmd::Cancel);
        self.recorder = None;
        self.state = new_state;
        ok_reply.to_string()
    }

    /// Signal the feeder thread (`Stop`/`Cancel`) and wait for it to exit,
    /// taking the Vad back for the next pauses recording. No feeder: no-op.
    /// A dead feeder unblocks the worker with `Cancel`.
    fn finish_feeder(&mut self, cmd: FeederCmd) {
        let Some(session) = self.feeder.take() else {
            return;
        };
        match session {
            FeederSession::Pauses {
                control_tx,
                mut thread,
            } => {
                let signalled = control_tx.send(cmd).is_ok();
                if let Some(handle) = thread.take() {
                    match handle.join() {
                        Ok(vad) => self.vad = vad,
                        Err(_) => dlog!("error: the streaming feeder thread panicked"),
                    }
                }
                if !signalled && self.to_worker.send(Job::Cancel).is_err() {
                    // The worker is gone; `handle_command` reports that itself.
                }
            }
            FeederSession::Live {
                control_tx,
                mut thread,
            } => {
                let signalled = control_tx.send(cmd).is_ok();
                if let Some(handle) = thread.take()
                    && handle.join().is_err()
                {
                    dlog!("error: the live feeder thread panicked");
                }
                if !signalled && self.to_worker.send(Job::Cancel).is_err() {
                    // The worker is gone; `handle_command` reports that itself.
                }
            }
            FeederSession::Moonshine {
                control_tx,
                mut thread,
            } => {
                let signalled = control_tx.send(cmd).is_ok();
                if let Some(handle) = thread.take()
                    && handle.join().is_err()
                {
                    dlog!("error: the Moonshine feeder thread panicked");
                }
                if !signalled && self.to_worker.send(Job::Cancel).is_err() {
                    // The worker is gone; `handle_command` reports that itself.
                }
            }
            FeederSession::TinyAsr {
                control_tx,
                mut thread,
            } => {
                let signalled = control_tx.send(cmd).is_ok();
                if let Some(handle) = thread.take()
                    && handle.join().is_err()
                {
                    dlog!("error: the TinyASR live feeder thread panicked");
                }
                if !signalled && self.to_worker.send(Job::Cancel).is_err() {
                    // The worker is gone; `handle_command` reports that itself.
                }
            }
        }
    }

    /// Log + notify a recording failure and build its `err` reply.
    /// The caller sets the state; the message is returned for the reply.
    fn recording_failed(&self, message: String) -> String {
        dlog!("error: {message}");
        crate::notify::show(
            crate::notify::Kind::Error,
            "dictate: recording failed",
            &message,
        );
        format!("err {message}")
    }
}

impl ApplicationHandler<UserEvent> for DaemonApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        // No windows, no polling: sleep until a socket, worker, hotkey or
        // menu event arrives.
        event_loop.set_control_flow(ControlFlow::Wait);
        // The tray must be created on the main thread after the loop
        // started; without a tray host the daemon keeps running headless.
        if !self.tray_attempted {
            self.tray_attempted = true;
            self.refresh_microphones();
            match crate::tray::build_tray(
                self.state,
                &self.tray_choices(),
                self.settings.inference_threads,
                self.settings.unload_after,
                self.tray_mic().as_deref(),
                self.http_server_tray_state(),
                self.menu_proxy.clone(),
            ) {
                Ok(tray) => {
                    self.tray = Some(tray);
                    self.sync_tray();
                }
                Err(err) => {
                    dlog!("error: {err:#}");
                    crate::notify::show(
                        crate::notify::Kind::Error,
                        "dictate: no tray icon",
                        &format!("{err:#}"),
                    );
                }
            }
        }
    }

    fn new_events(&mut self, event_loop: &ActiveEventLoop, cause: StartCause) {
        // An egui delayed repaint came due: repaint once, back on plain Wait
        // (the frame re-arms a deadline only while egui still asks for one).
        if matches!(cause, StartCause::ResumeTimeReached { .. })
            && let Some(window) = &self.settings_window
        {
            event_loop.set_control_flow(ControlFlow::Wait);
            window.request_redraw();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        // The Settings window is the daemon's only window; anything else is
        // not ours.
        if self
            .settings_window
            .as_ref()
            .is_none_or(|window| window.window_id() != window_id)
        {
            return;
        }
        match event {
            WindowEvent::CloseRequested | WindowEvent::Destroyed => {
                // Drop everything: window, GL context and egui state.
                self.settings_window = None;
                event_loop.set_control_flow(ControlFlow::Wait);
            }
            WindowEvent::Resized(size) => {
                if let Some(window) = self.settings_window.as_mut() {
                    window.resize(size);
                    window.request_redraw();
                }
            }
            WindowEvent::RedrawRequested => self.redraw_settings(event_loop),
            _ => {
                if let Some(window) = self.settings_window.as_mut()
                    && window.on_window_event(&event)
                {
                    window.request_redraw();
                }
            }
        }
    }

    fn user_event(&mut self, event_loop: &ActiveEventLoop, event: UserEvent) {
        match event {
            #[cfg(unix)]
            UserEvent::Command(cmd, language, reply_tx) => {
                let reply = self.handle_command_for(cmd, language);
                if reply_tx.send(reply).is_err() {
                    dlog!("error: Could not reply to a daemon client: the connection closed");
                }
            }
            UserEvent::WorkerDone => {
                self.busy_notice = None;
                match self.active_language {
                    crate::config::Language::English => self.last_activity = Instant::now(),
                    crate::config::Language::Persian => self.persian_last_activity = Instant::now(),
                }
                self.state = State::Idle;
                self.tap_armed = false;
                self.sync_tray();
                self.refresh_settings();
            }
            UserEvent::ModeSwapped => {
                // One switch at a time; a stale ack with nothing pending is
                // ignored.
                if let Some(target) = self.mode_switch.as_ref().map(|switch| switch.target) {
                    // The swap put a freshly loaded model in the worker.
                    if target.language() == crate::config::Language::Persian {
                        self.loaded_persian_model = target.model.batch_model();
                        self.persian_last_activity = Instant::now();
                    } else {
                        self.models_unloaded = false;
                        self.last_activity = Instant::now();
                    }
                    self.complete_switch(target);
                    delete_replaced_persian_models(self.loaded_persian_model);
                }
                self.refresh_settings();
            }
            UserEvent::ModeSwitchFailed => {
                if self.mode_switch.take().is_some() {
                    self.sync_tray();
                }
                self.refresh_settings();
            }
            UserEvent::HotKey(event) => self.handle_hotkey(event),
            UserEvent::Chord(language, event) => self.handle_chord(event, language),
            UserEvent::Menu(event) => self.handle_menu(event, event_loop),
            UserEvent::OpenSettings => self.open_settings(event_loop),
            UserEvent::SettingsRefresh => self.refresh_settings(),
            UserEvent::IdleTick => {
                self.install_persian_nano_update();
                if nano_update_failed().is_some() {
                    start_persian_nano_update(self.persian_model_in_use());
                }
                self.check_idle_unload();
            }
            #[cfg(target_os = "linux")]
            UserEvent::WaylandShortcut(generation, event) => {
                if generation == self.wayland_generation {
                    self.handle_wayland_shortcut(event);
                    self.refresh_settings();
                }
            }
            #[cfg(target_os = "linux")]
            UserEvent::WaylandShortcutInstalled(language, display, result) => {
                self.shortcut_busy = false;
                self.pending_wayland_shortcut = None;
                match result {
                    Ok(backup) => {
                        dlog!(
                            "Hyprland shortcut configured; previous config backed up to {}",
                            backup.display()
                        );
                        self.finish_hotkey_switch(language, &display);
                    }
                    Err(err) => self.shortcut_failed(&display, &err),
                }
                self.refresh_hyprland_binds();
                self.refresh_settings();
            }
            #[cfg(unix)]
            UserEvent::SetConfig(action, reply) => {
                let message = self.apply_page_action(action).unwrap_or_else(|error| {
                    dlog!("error: Config change failed: {error:#}");
                    format!("err {error:#}")
                });
                if reply.send(message).is_err() {
                    dlog!("error: Config client disconnected before reply");
                }
            }
            #[cfg(target_os = "linux")]
            UserEvent::SetShortcut(display, reply) => {
                let message = self
                    .apply_page_action(crate::settings_ui::page::PageAction::SelectShortcut(
                        crate::config::Language::English,
                        display,
                    ))
                    .unwrap_or_else(|error| {
                        dlog!("error: Shortcut change failed: {error:#}");
                        format!("err {error:#}")
                    });
                let _ = reply.send(message);
                self.refresh_settings();
            }
            UserEvent::HttpServerStopped(generation, outcome) => {
                if self
                    .http_server
                    .as_ref()
                    .is_some_and(|handle| handle.generation == generation)
                {
                    if let Some(handle) = self.http_server.take() {
                        handle.stop_and_join();
                    }
                    let restart = self.http_server_restart_after_stop;
                    self.http_server_stopping = false;
                    self.http_server_restart_after_stop = false;
                    match outcome {
                        Ok(()) => {
                            dlog!("HTTP server stopped");
                            if restart {
                                self.start_http_server(true);
                            }
                        }
                        Err(err) => {
                            dlog!("error: HTTP server stopped with error: {err}");
                            self.http_server_error = Some(err.clone());
                            crate::notify::show(
                                crate::notify::Kind::Error,
                                "dictate: HTTP server stopped",
                                &err,
                            );
                        }
                    }
                    self.sync_tray();
                    self.refresh_settings();
                }
            }
        }
    }
}

/// The languages whose models have been idle for at least `limit`, each
/// on its own clock. `None`: that language's model is not in memory.
fn idle_languages(
    limit: Duration,
    english_idle: Option<Duration>,
    persian_idle: Option<Duration>,
) -> Vec<crate::config::Language> {
    [
        (crate::config::Language::English, english_idle),
        (crate::config::Language::Persian, persian_idle),
    ]
    .into_iter()
    .filter(|(_, idle)| idle.is_some_and(|idle| idle >= limit))
    .map(|(language, _)| language)
    .collect()
}

/// Whether `language`'s shortcut may act now: any language when idle, only
/// the active one while a dictation records or transcribes.
fn accepts_trigger(
    state: State,
    active: crate::config::Language,
    language: crate::config::Language,
) -> bool {
    state == State::Idle || language == active
}

/// Milestone percentages notified during a background model download.
const DOWNLOAD_MILESTONES: [u64; 3] = [25, 50, 75];

/// How long background work may run before a status notification explains
/// the wait; quicker work stays silent.
const BUSY_NOTICE_DELAY: std::time::Duration = std::time::Duration::from_millis(1_500);

/// How many of the 25/50/75 milestones `percent` has reached.
fn milestones_reached(percent: u64) -> usize {
    DOWNLOAD_MILESTONES
        .iter()
        .filter(|milestone| percent >= **milestone)
        .count()
}

/// Body of a model-download progress notification, e.g.
/// `Downloading Nemotron Streaming… 50%` or `Downloading Fluid Speech Mini… 50%`.
fn download_progress_body(target: SwitchTarget, percent: u64) -> String {
    format!("Downloading {}… {percent}%", model_download_name(target))
}

/// Human name of the selected engine whose assets a switch downloads.
fn model_download_name(target: SwitchTarget) -> &'static str {
    target.model.display_name()
}

/// Whether the Persian model's files are on disk (an older Persian Nano that
/// stands in while its update downloads counts).
fn persian_files_ready(model: crate::config::SpeechModel) -> bool {
    match model {
        crate::config::SpeechModel::TinyAsrPersian => {
            crate::model::tinyasr_persian_model_dir_checked().is_ok()
        }
        crate::config::SpeechModel::PersianNano => {
            crate::model::persian_nano_model_dir_checked().is_ok()
                || crate::model::persian_nano_update_pending()
        }
        crate::config::SpeechModel::BuzzPersian => {
            crate::model::buzz_persian_model_dir_checked().is_ok()
        }
        _ => true,
    }
}

/// Whether a switch must download first. A model that stands in for Persian
/// Nano while its update downloads is enough for a mode change.
fn switch_needs_download(target: SwitchTarget, loaded: Option<crate::config::SpeechModel>) -> bool {
    use crate::config::{DictationMode, ModelChoice, SpeechModel};
    let model_missing = match target.model {
        ModelChoice::Parakeet => crate::model::model_dir_checked().is_err(),
        ModelChoice::Fluid => crate::model::fluid_model_dir_checked().is_err(),
        ModelChoice::FluidPro => crate::model::fluid_pro_model_dir_checked().is_err(),
        ModelChoice::Whisper => crate::model::whisper_model_dir_checked().is_err(),
        ModelChoice::Nemotron => crate::model::live_model_dir_checked().is_err(),
        ModelChoice::Moonshine => crate::model::check_moonshine_ready().is_err(),
        ModelChoice::TinyAsrPersian => crate::model::tinyasr_persian_model_dir_checked().is_err(),
        ModelChoice::PersianNano => {
            crate::model::persian_nano_model_dir_checked().is_err()
                && !(loaded == Some(SpeechModel::PersianNano)
                    && crate::model::persian_nano_update_pending())
        }
        ModelChoice::BuzzEnglish => crate::model::buzz_english_model_dir_checked().is_err(),
        ModelChoice::AvazNevis => false, // installed and updated by Karaoke
        ModelChoice::BuzzPersian => crate::model::buzz_persian_model_dir_checked().is_err(),
    };
    model_missing
        || (target.mode == DictationMode::Pauses && crate::model::vad_model_path_checked().is_err())
}

/// Load a validated selection off-thread. Failed downloads, loads and speed
/// checks preserve the old settings. Only a successful worker swap is acked.
fn run_model_switch_loader(
    target: SwitchTarget,
    previous: crate::config::Mode,
    download_first: bool,
    to_worker: &mpsc::Sender<Job>,
    proxy: &EventLoopProxy<UserEvent>,
    progress: &Mutex<SwitchProgress>,
) {
    let name = model_download_name(target);
    if download_first {
        crate::notify::show_progress(&format!(
            "Downloading {name}… Dictation is paused until it is ready."
        ));
        if download_for_switch(target, proxy, progress).is_err() {
            return;
        }
    }
    // Shown at once: the menu is disabled and recordings are refused until
    // the switch lands, however quick the load is.
    crate::notify::show_progress(&format!(
        "Loading {name}… Dictation is paused until it is ready."
    ));
    let loaded = load_switch_model(target, previous, proxy, progress);
    let swap = match loaded {
        Ok(swap) => swap,
        Err(()) => {
            send_switch_failed(proxy);
            return;
        }
    };
    if to_worker.send(swap).is_err() {
        // The worker is gone; `handle_command` reports that itself. Fail the
        // switch so the next command's report isn't stuck behind Loading.
        switch_load_failed(anyhow::anyhow!("the transcription worker stopped"));
        send_switch_failed(proxy);
    }
    // Else the worker acks `ModeSwapped` once the swap lands.
}

/// Download the target's missing model files for a Settings-page switch,
/// notifying at 25/50/75% (each milestone replaces the previous one).
/// Milestones already passed by present files don't notify: only this
/// download's progress does. A failure is logged + notified with the real
/// error and fails the switch.
fn download_for_switch(
    target: SwitchTarget,
    proxy: &EventLoopProxy<UserEvent>,
    progress: &Mutex<SwitchProgress>,
) -> Result<(), ()> {
    lock_progress(progress).percent = 0;
    let mut sent: Option<usize> = None;
    let mut on_progress = |downloaded: u64, total: u64| {
        let percent = (downloaded * 100 / total.max(1)).min(100);
        let changed = {
            let mut shared = lock_progress(progress);
            let changed = shared.percent != percent;
            shared.percent = percent;
            changed
        };
        let reached = milestones_reached(percent);
        // Seed from the first report, so bytes already on disk (present
        // files count up front) don't fire stale milestones.
        let sent = sent.get_or_insert(reached);
        let before = *sent;
        while *sent < reached {
            let milestone = DOWNLOAD_MILESTONES[*sent];
            *sent += 1;
            crate::notify::show_progress(&download_progress_body(target, milestone));
        }
        // Every whole percent repaints the tray and Settings progress.
        if changed || *sent != before {
            send_settings_refresh(proxy);
        }
    };
    use crate::config::ModelChoice;
    let result = match target.model {
        ModelChoice::Nemotron => crate::model::download_live_files_with_progress(&mut on_progress),
        ModelChoice::Moonshine => {
            crate::model::download_moonshine_files_with_progress(&mut on_progress)
        }
        ModelChoice::Fluid => crate::model::download_fluid_files_with_progress(&mut on_progress)
            .and_then(|()| crate::model::download_vad()),
        ModelChoice::FluidPro => {
            crate::model::download_fluid_pro_files_with_progress(&mut on_progress)
        }
        ModelChoice::Whisper => {
            crate::model::download_whisper_files_with_progress(&mut on_progress)
        }
        ModelChoice::TinyAsrPersian => {
            crate::model::download_tinyasr_persian_files_with_progress(&mut on_progress)
        }
        ModelChoice::PersianNano => {
            crate::model::download_persian_nano_files_with_progress(&mut on_progress)
        }
        ModelChoice::BuzzEnglish => {
            crate::model::download_buzz_english_files_with_progress(&mut on_progress)
        }
        ModelChoice::AvazNevis => {
            crate::avaznevis::paths().and_then(|_| crate::model::download_vad())
        }
        ModelChoice::BuzzPersian => {
            crate::model::download_buzz_persian_files_with_progress(&mut on_progress)
        }
        ModelChoice::Parakeet => crate::model::download(),
    };
    match result {
        Ok(()) => {
            lock_progress(progress).percent = 100;
            send_settings_refresh(proxy);
            Ok(())
        }
        Err(err) => {
            let name = model_download_name(target);
            let message = format!("{err:#}");
            dlog!("error: dictate: {name} download failed: {message}");
            crate::notify::show(
                crate::notify::Kind::Error,
                &format!("dictate: {name} download failed"),
                &message,
            );
            send_switch_failed(proxy);
            Err(())
        }
    }
}

/// Load the target's model for a switch, as the swap job to send. Nemotron
/// runs the speed gate; failures are already logged + notified.
fn load_switch_model(
    target: SwitchTarget,
    previous: crate::config::Mode,
    proxy: &EventLoopProxy<UserEvent>,
    progress: &Mutex<SwitchProgress>,
) -> Result<Job, ()> {
    if target.language() == crate::config::Language::Persian {
        let model = target
            .model
            .batch_model()
            .expect("Persian models are batch models");
        return load_asr_for_switch(model).map(|asr| Job::SwapPersian(asr, model));
    }
    match target.model {
        crate::config::ModelChoice::Nemotron => {
            load_live_for_switch(previous, proxy, progress).map(Job::SwapLive)
        }
        crate::config::ModelChoice::Moonshine => {
            load_moonshine_for_switch().map(Job::SwapMoonshine)
        }
        _ => load_asr_for_switch(
            target
                .model
                .batch_model()
                .expect("validated batch selection"),
        )
        .map(Job::SwapAsr),
    }
}

/// Load one Whole/Pauses speech model. Failures are logged + notified with
/// the real error (a missing model names its `dictate download` command).
fn load_asr_for_switch(model: crate::config::SpeechModel) -> Result<crate::asr::Asr, ()> {
    let loaded = crate::asr::Asr::load_model(model);
    match loaded {
        Ok(asr) => Ok(asr),
        Err(err) => {
            switch_load_failed(err);
            Err(())
        }
    }
}

/// Load Moonshine for Live dictation.
fn load_moonshine_for_switch() -> Result<crate::moonshine::Moonshine, ()> {
    let loaded = crate::model::check_moonshine_ready().and_then(|()| {
        let dir = crate::model::moonshine_model_dir_checked()?;
        let threads = crate::moonshine::Threads::for_setting(crate::config::inference_threads());
        crate::moonshine::Moonshine::load(&dir, threads)
    });
    match loaded {
        Ok(model) => Ok(model),
        Err(err) => {
            switch_load_failed(err);
            Err(())
        }
    }
}

/// Load Nemotron for Live dictation and run its speed gate. Too slow: show
/// the too-slow notification and keep the previous selection.
fn load_live_for_switch(
    previous: crate::config::Mode,
    proxy: &EventLoopProxy<UserEvent>,
    progress: &Mutex<SwitchProgress>,
) -> Result<crate::live::Live, ()> {
    let loaded = (|| -> anyhow::Result<crate::live::Live> {
        let dir = crate::model::live_model_dir_checked()?;
        let env = crate::asr::shared_environment()?;
        let threads = crate::asr::intra_threads();
        crate::live::Live::load(&dir, &env, threads)
    })();
    let mut live = match loaded {
        Ok(live) => live,
        Err(err) => {
            switch_load_failed(err);
            return Err(());
        }
    };
    lock_progress(progress).checking_speed = true;
    send_settings_refresh(proxy);
    crate::notify::show_progress("Checking whether this computer is fast enough for Live mode…");
    let median = check_live_speed(&mut live, progress);
    lock_progress(progress).checking_speed = false;
    send_settings_refresh(proxy);
    if crate::live::is_fast_enough(median) {
        return Ok(live);
    }
    let body = format!(
        "Needs under 392 ms per 560 ms of audio, took {} ms. Staying on {}.",
        median.as_millis(),
        previous.display_name()
    );
    dlog!("error: dictate: this computer is too slow for Live mode: {body}");
    crate::notify::show(
        crate::notify::Kind::Error,
        "dictate: this computer is too slow for Live mode",
        &body,
    );
    Err(())
}

/// Log + notify a model-switch load failure with the real error. The previous
/// setting is kept and nothing is saved.
fn switch_load_failed(err: anyhow::Error) {
    let message = format!("{err:#}");
    dlog!("error: dictate: could not switch model: {message}");
    crate::notify::show(
        crate::notify::Kind::Error,
        "dictate: could not switch model",
        &message,
    );
}

/// Benchmark the Live model for the speed gate, logging the check first and
/// recording the outcome for the Settings page. Shared by the startup check
/// and Settings-page switches.
fn check_live_speed(
    live: &mut crate::live::Live,
    progress: &Mutex<SwitchProgress>,
) -> std::time::Duration {
    dlog!("checking Live speed…");
    let median = live.benchmark();
    lock_progress(progress).last_check = Some(LiveSpeedCheck::new(median));
    median
}

/// Tell the event loop a background mode switch failed (already logged +
/// notified). A closed event loop means the daemon is shutting down.
fn send_switch_failed(proxy: &EventLoopProxy<UserEvent>) {
    if proxy.send_event(UserEvent::ModeSwitchFailed).is_err() {
        // The event loop is closed; the daemon is shutting down.
    }
}

/// Tell the event loop to repaint the Settings window (background progress
/// changed; a closed window ignores it). A closed loop means shutdown.
fn send_settings_refresh(proxy: &EventLoopProxy<UserEvent>) {
    if proxy.send_event(UserEvent::SettingsRefresh).is_err() {
        // The event loop is closed; the daemon is shutting down.
    }
}

/// Streaming feeder thread: while Recording, wake every 100 ms, drain new
/// device-rate samples and push them through the shared [`Feeder`](crate::segment::Feeder)
/// (continuous resample to 16 kHz, then VAD pause segmentation), sending each
/// finished segment to the worker. On `Stop` the tail plus `End` go out; on
/// `Cancel` a single `Cancel` goes out. Only the `Arc` buffer crosses
/// threads; the `Recorder` stays on the event-loop thread. Hands the Vad back
/// on exit (`None` when feeder setup consumed it).
fn feeder_loop(
    vad: crate::vad::Vad,
    buffer: std::sync::Arc<std::sync::Mutex<Vec<f32>>>,
    sample_rate: u32,
    control_rx: mpsc::Receiver<FeederCmd>,
    to_worker: mpsc::Sender<Job>,
) -> Option<crate::vad::Vad> {
    let mut feeder = match crate::segment::Feeder::new(sample_rate, vad) {
        Ok(feeder) => feeder,
        Err(err) => {
            feeder_failed(&to_worker, err);
            return None;
        }
    };
    let mut total_device_samples: u64 = 0;
    let mut dump = SegmentDump::new();
    let mut full_device: Vec<f32> = Vec::new();
    loop {
        match control_rx.recv_timeout(std::time::Duration::from_millis(100)) {
            Ok(FeederCmd::Stop) => {
                let new = crate::mic::take_buffer(&buffer);
                total_device_samples += new.len() as u64;
                if dump.is_some() {
                    full_device.extend_from_slice(&new);
                }
                let pushed = match feeder.push(&new) {
                    Ok(segments) => segments,
                    Err(err) => {
                        feeder_failed(&to_worker, err);
                        break;
                    }
                };
                for segment in pushed {
                    if let Some(dump) = dump.as_mut() {
                        dump.dump_segment(&segment);
                    }
                    send_segment(&to_worker, segment);
                }
                let total_seconds = total_device_samples as f32 / sample_rate.max(1) as f32;
                // Recordings under 0.3 s keep today's too-short message: drop
                // the tail so the worker sees only `End`.
                let too_short = total_device_samples * 1000 < u64::from(sample_rate.max(1)) * 300;
                if !too_short {
                    match feeder.finish() {
                        Ok(segments) => {
                            for segment in segments {
                                if let Some(dump) = dump.as_mut() {
                                    dump.dump_segment(&segment);
                                }
                                send_segment(&to_worker, segment);
                            }
                        }
                        Err(err) => {
                            feeder_failed(&to_worker, err);
                            break;
                        }
                    }
                }
                if to_worker
                    .send(Job::End {
                        total_seconds,
                        stop_time: Instant::now(),
                    })
                    .is_err()
                {
                    // The worker is gone; the event loop reports that itself.
                }
                if let Some(dump) = dump.as_mut() {
                    dump.dump_full(&full_device, sample_rate);
                }
                break;
            }
            Ok(FeederCmd::Cancel) => {
                if to_worker.send(Job::Cancel).is_err() {
                    // The worker is gone; the event loop reports that itself.
                }
                break;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let new = crate::mic::take_buffer(&buffer);
                if new.is_empty() {
                    continue;
                }
                total_device_samples += new.len() as u64;
                if dump.is_some() {
                    full_device.extend_from_slice(&new);
                }
                let pushed = match feeder.push(&new) {
                    Ok(segments) => segments,
                    Err(err) => {
                        feeder_failed(&to_worker, err);
                        break;
                    }
                };
                for segment in pushed {
                    if let Some(dump) = dump.as_mut() {
                        dump.dump_segment(&segment);
                    }
                    send_segment(&to_worker, segment);
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                // The event loop went away without Stop/Cancel; unblock the
                // worker rather than leave it Transcribing forever.
                if to_worker.send(Job::Cancel).is_err() {
                    // The worker is gone too.
                }
                break;
            }
        }
    }
    Some(feeder.into_scorer())
}

/// Live feeder thread: while Recording, wake every 100 ms, drain new
/// device-rate samples, resample to 16 kHz (stateful, so the stream is
/// continuous) and send the audio to the worker, which buffers it into model
/// chunks. On `Stop` the tail plus `LiveEnd` go out; on `Cancel` a single
/// `Cancel` goes out. Only the `Arc` buffer crosses threads; the `Recorder`
/// stays on the event-loop thread.
fn live_feeder_loop(
    buffer: std::sync::Arc<std::sync::Mutex<Vec<f32>>>,
    sample_rate: u32,
    control_rx: mpsc::Receiver<FeederCmd>,
    to_worker: mpsc::Sender<Job>,
) {
    let mut resampler = if sample_rate == crate::audio::TARGET_SAMPLE_RATE {
        None
    } else {
        match crate::audio::StreamResampler::new(sample_rate) {
            Ok(resampler) => Some(resampler),
            Err(err) => {
                feeder_failed(&to_worker, err);
                return;
            }
        }
    };
    loop {
        match control_rx.recv_timeout(std::time::Duration::from_millis(100)) {
            Ok(FeederCmd::Stop) => {
                let new = crate::mic::take_buffer(&buffer);
                let tail = match push_live_audio(&mut resampler, &new) {
                    Ok(tail) => tail,
                    Err(err) => {
                        feeder_failed(&to_worker, err);
                        break;
                    }
                };
                send_live_chunk(&to_worker, tail);
                if let Some(resampler) = resampler.as_mut() {
                    match resampler.finish() {
                        Ok(flushed) => send_live_chunk(&to_worker, flushed),
                        Err(err) => {
                            feeder_failed(&to_worker, err);
                            break;
                        }
                    }
                }
                if to_worker
                    .send(Job::LiveEnd {
                        stop_time: Instant::now(),
                    })
                    .is_err()
                {
                    // The worker is gone; the event loop reports that itself.
                }
                break;
            }
            Ok(FeederCmd::Cancel) => {
                if to_worker.send(Job::Cancel).is_err() {
                    // The worker is gone; the event loop reports that itself.
                }
                break;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let new = crate::mic::take_buffer(&buffer);
                if new.is_empty() {
                    continue;
                }
                match push_live_audio(&mut resampler, &new) {
                    Ok(ready) => send_live_chunk(&to_worker, ready),
                    Err(err) => {
                        feeder_failed(&to_worker, err);
                        break;
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                // The event loop went away without Stop/Cancel; unblock the
                // worker rather than leave it Transcribing forever.
                if to_worker.send(Job::Cancel).is_err() {
                    // The worker is gone too.
                }
                break;
            }
        }
    }
}

/// Moonshine feeder thread: while Recording, wake every 100 ms, drain new
/// device-rate samples, resample to 16 kHz with one stateful resampler and
/// send each piece to the worker's stream. On `Stop` the tail plus
/// `MoonshineEnd` go out; on `Cancel` a single `Cancel` goes out, so the
/// worker drops the provisional line instead of finalizing it.
fn moonshine_feeder_loop(
    buffer: std::sync::Arc<std::sync::Mutex<Vec<f32>>>,
    sample_rate: u32,
    control_rx: mpsc::Receiver<FeederCmd>,
    to_worker: mpsc::Sender<Job>,
) {
    let mut resampler = if sample_rate == crate::audio::TARGET_SAMPLE_RATE {
        None
    } else {
        match crate::audio::StreamResampler::new(sample_rate) {
            Ok(resampler) => Some(resampler),
            Err(err) => {
                feeder_failed(&to_worker, err);
                return;
            }
        }
    };
    let mut total_device_samples: u64 = 0;
    loop {
        match control_rx.recv_timeout(Duration::from_millis(100)) {
            Ok(FeederCmd::Stop) => {
                let new = crate::mic::take_buffer(&buffer);
                total_device_samples += new.len() as u64;
                let tail = match push_live_audio(&mut resampler, &new) {
                    Ok(tail) => tail,
                    Err(err) => {
                        feeder_failed(&to_worker, err);
                        break;
                    }
                };
                send_moonshine_chunk(&to_worker, tail);
                if let Some(resampler) = resampler.as_mut() {
                    match resampler.finish() {
                        Ok(flushed) => send_moonshine_chunk(&to_worker, flushed),
                        Err(err) => {
                            feeder_failed(&to_worker, err);
                            break;
                        }
                    }
                }
                let total_seconds = total_device_samples as f32 / sample_rate.max(1) as f32;
                if to_worker
                    .send(Job::MoonshineEnd {
                        total_seconds,
                        stop_time: Instant::now(),
                    })
                    .is_err()
                {
                    // The worker is gone; the event loop reports that itself.
                }
                break;
            }
            Ok(FeederCmd::Cancel) => {
                if to_worker.send(Job::Cancel).is_err() {
                    // The worker is gone; the event loop reports that itself.
                }
                break;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let new = crate::mic::take_buffer(&buffer);
                if new.is_empty() {
                    continue;
                }
                total_device_samples += new.len() as u64;
                match push_live_audio(&mut resampler, &new) {
                    Ok(ready) => send_moonshine_chunk(&to_worker, ready),
                    Err(err) => {
                        feeder_failed(&to_worker, err);
                        break;
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                // The event loop went away without Stop/Cancel; unblock the
                // worker rather than leave it Transcribing forever.
                if to_worker.send(Job::Cancel).is_err() {
                    // The worker is gone too.
                }
                break;
            }
        }
    }
}

/// Queue 16 kHz audio for the Moonshine stream (empty pieces are skipped).
fn send_moonshine_chunk(to_worker: &mpsc::Sender<Job>, samples_16k: Vec<f32>) {
    if samples_16k.is_empty() {
        return;
    }
    if to_worker.send(Job::MoonshineChunk(samples_16k)).is_err() {
        // The worker is gone; the event loop reports that itself.
    }
}

/// TinyASR Persian Live feeder thread: wakes every 100 ms, resamples new
/// device-rate audio to 16 kHz and forwards chunks to the worker's live
/// `tinyasr::Session`. On `Stop` sends the tail + `TinyAsrEnd`; on `Cancel`
/// sends `Cancel`.
fn tinyasr_feeder_loop(
    buffer: std::sync::Arc<std::sync::Mutex<Vec<f32>>>,
    sample_rate: u32,
    control_rx: mpsc::Receiver<FeederCmd>,
    to_worker: mpsc::Sender<Job>,
) {
    let mut resampler = if sample_rate == crate::audio::TARGET_SAMPLE_RATE {
        None
    } else {
        match crate::audio::StreamResampler::new(sample_rate) {
            Ok(resampler) => Some(resampler),
            Err(err) => {
                feeder_failed(&to_worker, err);
                return;
            }
        }
    };
    let mut total_device_samples: u64 = 0;
    loop {
        match control_rx.recv_timeout(Duration::from_millis(100)) {
            Ok(FeederCmd::Stop) => {
                let new = crate::mic::take_buffer(&buffer);
                total_device_samples += new.len() as u64;
                let tail = match push_live_audio(&mut resampler, &new) {
                    Ok(tail) => tail,
                    Err(err) => {
                        feeder_failed(&to_worker, err);
                        break;
                    }
                };
                send_tinyasr_chunk(&to_worker, tail);
                if let Some(resampler) = resampler.as_mut() {
                    match resampler.finish() {
                        Ok(flushed) => send_tinyasr_chunk(&to_worker, flushed),
                        Err(err) => {
                            feeder_failed(&to_worker, err);
                            break;
                        }
                    }
                }
                let total_seconds = total_device_samples as f32 / sample_rate.max(1) as f32;
                if to_worker
                    .send(Job::TinyAsrEnd {
                        total_seconds,
                        stop_time: Instant::now(),
                    })
                    .is_err()
                {
                    // The worker is gone; the event loop reports that itself.
                }
                break;
            }
            Ok(FeederCmd::Cancel) => {
                if to_worker.send(Job::Cancel).is_err() {
                    // The worker is gone; the event loop reports that itself.
                }
                break;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let new = crate::mic::take_buffer(&buffer);
                if new.is_empty() {
                    continue;
                }
                total_device_samples += new.len() as u64;
                match push_live_audio(&mut resampler, &new) {
                    Ok(ready) => send_tinyasr_chunk(&to_worker, ready),
                    Err(err) => {
                        feeder_failed(&to_worker, err);
                        break;
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                if to_worker.send(Job::Cancel).is_err() {
                    // The worker is gone too.
                }
                break;
            }
        }
    }
}

/// Queue 16 kHz audio for the TinyASR Persian Live session.
fn send_tinyasr_chunk(to_worker: &mpsc::Sender<Job>, samples_16k: Vec<f32>) {
    if samples_16k.is_empty() {
        return;
    }
    if to_worker.send(Job::TinyAsrChunk(samples_16k)).is_err() {
        // The worker is gone; the event loop reports that itself.
    }
}

/// Resample device-rate audio to 16 kHz (`None` resampler: already 16 kHz).
fn push_live_audio(
    resampler: &mut Option<crate::audio::StreamResampler>,
    device_samples: &[f32],
) -> anyhow::Result<Vec<f32>> {
    match resampler {
        Some(resampler) => resampler.push(device_samples),
        None => Ok(device_samples.to_vec()),
    }
}

/// Queue 16 kHz audio for Live transcription (empty pieces are skipped).
fn send_live_chunk(to_worker: &mpsc::Sender<Job>, samples_16k: Vec<f32>) {
    if samples_16k.is_empty() {
        return;
    }
    if to_worker.send(Job::LiveChunk(samples_16k)).is_err() {
        // The worker is gone; the event loop reports that itself.
    }
}

/// Queue one 16 kHz segment for transcription.
fn send_segment(to_worker: &mpsc::Sender<Job>, segment: crate::segment::Segment) {
    if segment.audio.is_empty() {
        return;
    }
    if to_worker.send(Job::Segment(segment)).is_err() {
        // The worker is gone; the event loop reports that itself.
    }
}

/// Per-recording segment dump for streaming diagnosis. When
/// `DICTATE_DEBUG_SEGMENTS` holds a non-empty directory, every emitted
/// segment is written as `<id>-<N>.wav` (16 kHz mono f32, exactly the samples
/// sent to the model) plus `<id>-<N>-ctx.wav` for its context prefix, and the
/// whole recording as `<id>-full.wav`. A write failure is logged once and
/// disables the rest of the recording; dictation itself never fails.
struct SegmentDump {
    dir: PathBuf,
    recording_ms: u128,
    next_n: usize,
    failed: bool,
}

impl SegmentDump {
    /// Enable dumping for one recording when the env var holds a non-empty
    /// directory. Creates the directory; on failure logs once and stays off.
    fn new() -> Option<Self> {
        let dir = std::env::var_os("DICTATE_DEBUG_SEGMENTS")?;
        if dir.is_empty() {
            return None;
        }
        let dir = PathBuf::from(dir);
        if let Err(err) = std::fs::create_dir_all(&dir) {
            dlog!(
                "warning: could not create segment dump dir {}: {err:#}",
                dir.display()
            );
            return None;
        }
        let recording_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|elapsed| elapsed.as_millis())
            .unwrap_or(0);
        Some(Self {
            dir,
            recording_ms,
            next_n: 1,
            failed: false,
        })
    }

    /// Dump one emitted segment (empty audio is skipped, like the send path,
    /// so N matches the worker's per-segment log).
    fn dump_segment(&mut self, segment: &crate::segment::Segment) {
        if self.failed || segment.audio.is_empty() {
            return;
        }
        let n = self.next_n;
        self.next_n += 1;
        let (path, ctx_path) = segment_dump_paths(&self.dir, self.recording_ms, n);
        if let Err(err) = write_dump_wav(&path, &segment.audio) {
            self.fail_once(err);
            return;
        }
        if !segment.context.is_empty()
            && let Err(err) = write_dump_wav(&ctx_path, &segment.context)
        {
            self.fail_once(err);
        }
    }

    /// Dump the whole device-rate recording, resampled to 16 kHz.
    fn dump_full(&mut self, device_samples: &[f32], sample_rate: u32) {
        if self.failed {
            return;
        }
        let samples_16k =
            if device_samples.is_empty() || sample_rate == crate::audio::TARGET_SAMPLE_RATE {
                device_samples.to_vec()
            } else {
                match crate::audio::resample(device_samples, sample_rate) {
                    Ok(samples) => samples,
                    Err(err) => {
                        self.fail_once(err);
                        return;
                    }
                }
            };
        let path = full_dump_path(&self.dir, self.recording_ms);
        if let Err(err) = write_dump_wav(&path, &samples_16k) {
            self.fail_once(err);
        }
    }

    /// Log the first dump failure of this recording and skip the rest.
    fn fail_once(&mut self, err: anyhow::Error) {
        if !self.failed {
            self.failed = true;
            dlog!("warning: could not write segment dump: {err:#}");
        }
    }
}

/// Pure dump file names for segment N (1-based): the segment plus its
/// context prefix.
fn segment_dump_paths(dir: &Path, recording_ms: u128, n: usize) -> (PathBuf, PathBuf) {
    (
        dir.join(format!("{recording_ms}-{n}.wav")),
        dir.join(format!("{recording_ms}-{n}-ctx.wav")),
    )
}

/// Pure dump file name for the whole recording.
fn full_dump_path(dir: &Path, recording_ms: u128) -> PathBuf {
    dir.join(format!("{recording_ms}-full.wav"))
}

/// Write 16 kHz mono f32 samples as a WAV file.
fn write_dump_wav(path: &Path, samples: &[f32]) -> anyhow::Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: crate::audio::TARGET_SAMPLE_RATE,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(path, spec)
        .with_context(|| format!("Could not write {}", path.display()))?;
    for sample in samples {
        writer
            .write_sample(*sample)
            .with_context(|| format!("Could not write {}", path.display()))?;
    }
    writer
        .finalize()
        .with_context(|| format!("Could not write {}", path.display()))?;
    Ok(())
}

/// Abort a streaming recording after a feeder failure: log + notify, and send
/// `Cancel` so the worker discards queued segments and returns to Idle
/// (already-typed text stays).
fn feeder_failed(to_worker: &mpsc::Sender<Job>, err: anyhow::Error) {
    let message = format!("{err:#}");
    dlog!("error: {message}");
    crate::notify::show(
        crate::notify::Kind::Error,
        "dictate: recording failed",
        &message,
    );
    if to_worker.send(Job::Cancel).is_err() {
        // The worker is gone; the event loop reports that itself.
    }
}

/// Per-recording Live state in the worker.
#[derive(Default)]
struct LiveRun {
    /// Buffered 16 kHz audio awaiting full model chunks.
    buffer: Vec<f32>,
    /// Transcribed chunks (successful only).
    chunks: usize,
    /// Total chunk transcription time in ms.
    total_ms: u128,
    /// Typed characters.
    typed_chars: usize,
    /// The next non-empty output is the recording's first (trim its space).
    first: bool,
}

impl LiveRun {
    fn new() -> Self {
        Self {
            first: true,
            ..Self::default()
        }
    }

    fn reset(&mut self) {
        *self = Self::new();
    }
}

/// Per-recording Moonshine timing/statistics in the worker. The native stream,
/// transcriber and append-only line cursor live in the session held by
/// [`WorkerModels::moonshine`]; this only tracks the summary and the
/// one-notification-per-recording failure flag.
#[derive(Default)]
struct MoonshineRun {
    chunks: usize,
    total_ms: u128,
    typed_chars: usize,
    last_partial: Option<String>,
    failed: bool,
}

impl MoonshineRun {
    fn reset(&mut self) {
        self.chunks = 0;
        self.total_ms = 0;
        self.typed_chars = 0;
        self.last_partial = None;
        self.failed = false;
    }

    /// Mark the recording failed and notify once. Later chunks of the same
    /// recording are ignored, so a persistent native error cannot produce a
    /// notification every 100 ms; the next `MoonshineStart` clears the flag.
    fn fail(&mut self, err: anyhow::Error) {
        if !self.mark_failed() {
            dlog!("moonshine: ignoring further audio after the first error");
            return;
        }
        report_moonshine_failure(err);
    }

    /// Enter the failed state, returning true only for the first failure of a
    /// recording. Kept separate so the one-notification rule is testable.
    fn mark_failed(&mut self) -> bool {
        if self.failed {
            return false;
        }
        self.failed = true;
        true
    }
}

/// The Whole/Pauses speech model, loading it on first need (the tray can
/// switch a live daemon to pauses without a restart).
fn ensure_asr(
    models: &mut WorkerModels,
    language: crate::config::Language,
) -> anyhow::Result<&mut crate::asr::Asr> {
    if language == crate::config::Language::Persian {
        return models.persian.as_mut().ok_or_else(|| {
            anyhow::anyhow!(
                "The Persian speech model is not loaded; see the earlier error, or choose a Persian model in Settings"
            )
        });
    }
    if models.asr.is_none() {
        let start = Instant::now();
        let asr = crate::asr::Asr::load_configured()?;
        dlog!("model loaded in {} ms", start.elapsed().as_millis());
        models.asr = Some(asr);
    }
    models
        .asr
        .as_mut()
        .ok_or_else(|| anyhow::anyhow!("Internal error: speech model missing after load"))
}

/// Drain newly arrived jobs into the local queue; when a `Cancel` is queued,
/// discard everything up to and including it and report true.
fn pop_cancel(queue: &mut std::collections::VecDeque<Job>, rx: &mpsc::Receiver<Job>) -> bool {
    while let Ok(pending) = rx.try_recv() {
        queue.push_back(pending);
    }
    if let Some(position) = queue.iter().position(|job| matches!(job, Job::Cancel)) {
        for _ in 0..=position {
            queue.pop_front();
        }
        return true;
    }
    false
}

/// Owns the models: transcribes queued recordings and signals completion.
/// Never exits while the daemon runs; every failure is logged.
///
/// `Full` is the whole-mode path (today's exact behavior).
/// `Segment`/`End` are the pauses path: each segment is typed as it finishes,
/// and at `End` the pending punctuation plus the latency line go out.
/// `LiveChunk`/`LiveEnd` are the live path: chunk outputs are typed as they
/// arrive, and at `LiveEnd` the remainder is padded, the model is flushed and
/// the summary line goes out. `Cancel` resets both streaming states.
fn transcribe_worker(
    rx: mpsc::Receiver<Job>,
    proxy: EventLoopProxy<UserEvent>,
    mut models: WorkerModels,
    initially_unloaded: Option<ResidentModel>,
) {
    let mut typer = crate::typer::Typer::new(true);
    if let Err(err) = &typer {
        dlog!("error: {err:#}");
    }
    // Local queue: segments drained while a transcription was running wait
    // here, in order, so a `Cancel` spotted mid-transcription can discard
    // them before anything more is typed.
    let mut queue: std::collections::VecDeque<Job> = std::collections::VecDeque::new();
    // Per-recording pauses state.
    let mut typed_words: Vec<String> = Vec::new();
    let mut pending_punct: Option<char> = None;
    let mut segments: usize = 0;
    let mut failures: usize = 0;
    // Per-recording live and Moonshine state.
    let mut live = LiveRun::new();
    let mut moonshine = MoonshineRun::default();
    // The English engine freed by an idle unload (or not loaded at
    // startup), until a reload or swap replaces it.
    let mut unloaded: Option<ResidentModel> = initially_unloaded;
    // Nemotron passed its speed check (at startup or on a switch). A Live
    // model first loaded on first use skips it, which is logged and shown.
    let mut live_speed_checked = models.live.is_some() || initially_unloaded.is_none();
    // The language of the current recording's Whole/Pauses jobs.
    let mut active = crate::config::Language::English;
    let worker_done =
        |proxy: &EventLoopProxy<UserEvent>| proxy.send_event(UserEvent::WorkerDone).is_err();
    'worker: loop {
        let job = if let Some(job) = queue.pop_front() {
            job
        } else {
            match rx.recv() {
                Ok(job) => job,
                Err(_) => break,
            }
        };
        // Retry a typer that failed at startup (e.g. macOS Accessibility
        // granted while the daemon runs), so no restart is needed.
        if typer.is_err() {
            typer = crate::typer::Typer::new(false);
        }
        match job {
            Job::Full(samples) => {
                match ensure_asr(&mut models, active) {
                    Ok(asr) => transcribe_full(&samples, asr, typer.as_mut()),
                    Err(err) => {
                        dlog!("error: {err:#}");
                        crate::notify::show(
                            crate::notify::Kind::Error,
                            "dictate: transcription failed",
                            &format!("{err:#}"),
                        );
                    }
                }
                if worker_done(&proxy) {
                    break;
                }
            }
            Job::Segment(segment) => {
                segments += 1;
                let seq = segments;
                let seconds = segment.audio.len() as f32 / 16_000.0;
                let context_s = segment.context.len() as f32 / 16_000.0;
                let asr = match ensure_asr(&mut models, active) {
                    Ok(asr) => asr,
                    Err(err) => {
                        dlog!("error: {err:#}");
                        crate::notify::show(
                            crate::notify::Kind::Error,
                            "dictate: transcription failed",
                            &format!("{err:#}"),
                        );
                        failures += 1;
                        continue;
                    }
                };
                let start = Instant::now();
                let piece = match asr.transcribe_segment_pieces(
                    &segment.context,
                    &segment.audio,
                    segment.start,
                ) {
                    Ok(piece) => piece,
                    Err(err) => {
                        dlog!("error: {err:#}");
                        crate::notify::show(
                            crate::notify::Kind::Error,
                            "dictate: transcription failed",
                            &format!("{err:#}"),
                        );
                        failures += 1;
                        continue;
                    }
                };
                let transcribe_ms = start.elapsed().as_millis();
                if piece.words.is_empty() {
                    continue;
                }
                // A `Cancel` that arrived mid-transcription discards this
                // segment's text and every queued job up to it.
                while let Ok(pending) = rx.try_recv() {
                    queue.push_back(pending);
                }
                if let Some(position) = queue.iter().position(|job| matches!(job, Job::Cancel)) {
                    for _ in 0..=position {
                        queue.pop_front();
                    }
                    typed_words.clear();
                    pending_punct = None;
                    segments = 0;
                    failures = 0;
                    if worker_done(&proxy) {
                        break;
                    }
                    continue;
                }
                let tail_start = typed_words.len().saturating_sub(8);
                let (to_type, new_pending) = crate::asr::join_piece(
                    &typed_words[tail_start..],
                    pending_punct,
                    piece.boundary,
                    &piece.words,
                    crate::asr::JoinMode::from_disjoint(piece.disjoint),
                );
                if to_type.is_empty() {
                    // Deduped to nothing with no boundary: drop the old
                    // pending without typing.
                    pending_punct = new_pending;
                    continue;
                }
                let type_start = Instant::now();
                let typed = match typer.as_mut() {
                    Ok(typer) => typer.type_text(&to_type),
                    Err(err) => Err(anyhow::anyhow!("{err:#}")),
                };
                let type_ms = type_start.elapsed().as_millis();
                match typed {
                    Ok(()) => {
                        crate::asr::append_typed_words(&mut typed_words, &to_type);
                        pending_punct = new_pending;
                        dlog!(
                            "segment {seq}: {seconds:.1} s audio (context {context_s:.1} s, {}, {}), transcribed in {transcribe_ms} ms, typed {} chars in {type_ms} ms",
                            segment.start.label(),
                            if piece.disjoint {
                                "disjoint decode"
                            } else {
                                "context decode"
                            },
                            to_type.chars().count()
                        );
                    }
                    Err(err) => {
                        failures += 1;
                        dlog!("error: {err:#}");
                        dlog!("Text that was not typed: {to_type}");
                        crate::notify::show(
                            crate::notify::Kind::Error,
                            "dictate: could not type the text",
                            &crate::notify::typing_failure_body(&format!("{err:#}"), &to_type),
                        );
                    }
                }
            }
            Job::MoonshineStart => {
                // A new recording must never inherit a stale stream, cursor or
                // failure state from a cancelled/failed predecessor.
                moonshine.reset();
                if let Some(session) = models.moonshine.as_mut() {
                    session.cancel();
                }
            }
            Job::MoonshineChunk(samples) => {
                // After the first error in a recording, drain the remaining
                // chunks without calling the native API again: otherwise a
                // persistent error would notify every 100 ms.
                if moonshine.failed {
                    continue;
                }
                let Some(session) = models.moonshine.as_mut() else {
                    moonshine.fail(anyhow::anyhow!(
                        "Internal error: Moonshine audio arrived without a Moonshine model"
                    ));
                    continue;
                };
                let start = Instant::now();
                let update = match session.feed(&samples) {
                    Ok(update) => update,
                    Err(err) => {
                        // Session already discarded the stream and cursor.
                        moonshine.fail(err);
                        continue;
                    }
                };
                moonshine.chunks += 1;
                moonshine.total_ms += start.elapsed().as_millis();
                // A Cancel that arrived during feed wins over text returned by
                // this chunk: drop it before anything reaches the page.
                if pop_cancel(&mut queue, &rx) {
                    moonshine.reset();
                    session.cancel();
                    if worker_done(&proxy) {
                        break 'worker;
                    }
                    continue 'worker;
                }
                if update.partial != moonshine.last_partial {
                    if let Some(partial) = update.partial.as_deref() {
                        dlog!("moonshine partial: {partial}");
                    }
                    moonshine.last_partial = update.partial;
                }
                if !update.completed.is_empty() {
                    type_moonshine_text(&update.completed, &mut moonshine, typer.as_mut());
                }
            }
            Job::MoonshineEnd {
                total_seconds,
                stop_time,
            } => {
                let Some(session) = models.moonshine.as_mut() else {
                    dlog!("error: Internal error: Moonshine recording ended without a model");
                    moonshine.reset();
                    if worker_done(&proxy) {
                        break;
                    }
                    continue;
                };
                let start = Instant::now();
                let finished = session.finish();
                moonshine.total_ms += start.elapsed().as_millis();
                let update = match finished {
                    Ok(update) => update,
                    Err(err) => {
                        // Session already discarded the stream and cursor.
                        moonshine.fail(err);
                        moonshine.reset();
                        if worker_done(&proxy) {
                            break;
                        }
                        continue;
                    }
                };
                // Finalization can be slow on an old CPU; a Cancel that
                // arrived meanwhile must discard this final text too.
                if pop_cancel(&mut queue, &rx) {
                    moonshine.reset();
                    if worker_done(&proxy) {
                        break 'worker;
                    }
                    continue 'worker;
                }
                // After any failure (transcription or typing) this recording is
                // already reported once; do not attempt to type its tail or
                // notify again at stop.
                if !moonshine.failed && !update.completed.is_empty() {
                    type_moonshine_text(&update.completed, &mut moonshine, typer.as_mut());
                }
                let avg_ms = if moonshine.chunks > 0 {
                    moonshine.total_ms / moonshine.chunks as u128
                } else {
                    0
                };
                if moonshine.typed_chars > 0 {
                    dlog!(
                        "moonshine: {} chunks, avg {} ms/chunk, typed {} chars, done {} ms after stop",
                        moonshine.chunks,
                        avg_ms,
                        moonshine.typed_chars,
                        stop_time.elapsed().as_millis()
                    );
                } else if !moonshine.failed {
                    report_empty_recording(total_seconds);
                }
                moonshine.reset();
                if worker_done(&proxy) {
                    break;
                }
            }
            Job::TinyAsrStart => {
                if run_tinyasr_live_session(&mut models, &mut queue, &rx, &mut typer, &proxy) {
                    break;
                }
            }
            Job::TinyAsrChunk(_) => {
                // Stray audio after a failed or cancelled session start.
            }
            Job::TinyAsrEnd { .. } => {
                if worker_done(&proxy) {
                    break;
                }
            }
            Job::End {
                total_seconds,
                stop_time,
            } => {
                if !typed_words.is_empty() {
                    if let Some(punct) = pending_punct {
                        let text = punct.to_string();
                        let typed = match typer.as_mut() {
                            Ok(typer) => typer.type_text(&text),
                            Err(err) => Err(anyhow::anyhow!("{err:#}")),
                        };
                        if let Err(err) = typed {
                            dlog!("error: {err:#}");
                            dlog!("Text that was not typed: {text}");
                            crate::notify::show(
                                crate::notify::Kind::Error,
                                "dictate: could not type the text",
                                &crate::notify::typing_failure_body(&format!("{err:#}"), &text),
                            );
                        }
                    }
                    dlog!(
                        "done {} ms after stop (total {total_seconds:.1} s audio, {segments} segments)",
                        stop_time.elapsed().as_millis()
                    );
                } else if failures == 0 {
                    if total_seconds * 1000.0
                        < crate::mic::MIN_RECORDING_SAMPLES as f32 / 16_000.0 * 1000.0
                    {
                        let ms = (total_seconds * 1000.0) as u64;
                        let message =
                            format!("Recording too short ({ms} ms); nothing to transcribe.");
                        dlog!("{message}");
                        crate::notify::show(crate::notify::Kind::Info, "dictate", &message);
                    } else {
                        let message = crate::asr::no_speech_message(total_seconds);
                        dlog!("{message}");
                        crate::notify::show(crate::notify::Kind::Info, "dictate", &message);
                    }
                }
                typed_words.clear();
                pending_punct = None;
                segments = 0;
                failures = 0;
                if worker_done(&proxy) {
                    break;
                }
            }
            Job::LiveChunk(samples) => {
                let Some(live_model) = models.live.as_mut() else {
                    dlog!("error: Internal error: live audio arrived without a live model");
                    continue;
                };
                live.buffer.extend_from_slice(&samples);
                let chunk = live_model.chunk_samples().max(1);
                while live.buffer.len() >= chunk {
                    let piece: Vec<f32> = live.buffer.drain(..chunk).collect();
                    let start = Instant::now();
                    let out = match live_model.transcribe_chunk(&piece) {
                        Ok(out) => out,
                        Err(err) => {
                            dlog!("error: {err:#}");
                            crate::notify::show(
                                crate::notify::Kind::Error,
                                "dictate: transcription failed",
                                &format!("{err:#}"),
                            );
                            continue;
                        }
                    };
                    live.chunks += 1;
                    live.total_ms += start.elapsed().as_millis();
                    if out.is_empty() {
                        continue;
                    }
                    // A `Cancel` that arrived mid-transcription discards this
                    // output and the rest of the recording.
                    if pop_cancel(&mut queue, &rx) {
                        live.reset();
                        live_model.reset();
                        if worker_done(&proxy) {
                            break 'worker;
                        }
                        continue 'worker;
                    }
                    let to_type = if live.first {
                        live.first = false;
                        out.trim_start().to_string()
                    } else {
                        out
                    };
                    if to_type.is_empty() {
                        continue;
                    }
                    match typer.as_mut() {
                        Ok(typer) => match typer.type_text(&to_type) {
                            Ok(()) => live.typed_chars += to_type.chars().count(),
                            Err(err) => {
                                live_type_failed(&to_type, err);
                            }
                        },
                        Err(err) => {
                            live_type_failed(&to_type, anyhow::anyhow!("{err:#}"));
                        }
                    }
                }
            }
            Job::LiveEnd { stop_time } => {
                let Some(live_model) = models.live.as_mut() else {
                    dlog!("error: Internal error: live recording ended without a live model");
                    live.reset();
                    if worker_done(&proxy) {
                        break;
                    }
                    continue;
                };
                let chunk = live_model.chunk_samples().max(1);
                if !live.buffer.is_empty() {
                    let mut last = std::mem::take(&mut live.buffer);
                    last.resize(chunk, 0.0);
                    transcribe_live_piece(live_model, &mut live, typer.as_mut(), &last);
                }
                let zeros = vec![0.0; chunk];
                for _ in 0..crate::live::FLUSH_CHUNKS {
                    transcribe_live_piece(live_model, &mut live, typer.as_mut(), &zeros);
                }
                live_model.reset();
                let avg = if live.chunks > 0 {
                    live.total_ms / live.chunks as u128
                } else {
                    0
                };
                dlog!(
                    "live: {} chunks, avg {} ms/chunk, typed {} chars, done {} ms after stop",
                    live.chunks,
                    avg,
                    live.typed_chars,
                    stop_time.elapsed().as_millis()
                );
                live.reset();
                if worker_done(&proxy) {
                    break;
                }
            }
            Job::Cancel => {
                typed_words.clear();
                pending_punct = None;
                segments = 0;
                failures = 0;
                live.reset();
                if let Some(live_model) = models.live.as_mut() {
                    live_model.reset();
                }
                moonshine.reset();
                if let Some(session) = models.moonshine.as_mut() {
                    session.cancel();
                }
                if worker_done(&proxy) {
                    break;
                }
            }
            Job::Use(language) => active = language,
            Job::Unload(crate::config::Language::English) => {
                if let Some(kind) = models.resident() {
                    live.reset();
                    moonshine.reset();
                    models.unload_english();
                    unloaded = Some(kind);
                    dlog!(
                        "English speech model unloaded ({kind:?}); the next English recording reloads it"
                    );
                }
            }
            Job::Unload(crate::config::Language::Persian) => {
                if models.unload_persian() {
                    dlog!("Persian speech model unloaded; the next Persian recording reloads it");
                }
            }
            Job::LoadPersian { model, announce } => {
                if models.persian.is_some() && models.persian_model == Some(model) {
                    continue;
                }
                models.unload_persian();
                let start = Instant::now();
                match crate::asr::Asr::load_model(model) {
                    Ok(asr) => {
                        models.persian = Some(asr);
                        models.persian_model = Some(model);
                        dlog!(
                            "Persian model {} loaded in {} ms",
                            model.as_str(),
                            start.elapsed().as_millis()
                        );
                        if announce {
                            crate::notify::show_status(
                                "Persian speech model loaded. Ready to dictate.",
                            );
                        }
                    }
                    Err(err) => {
                        let message = format!("{err:#}");
                        dlog!("error: dictate: could not load the Persian speech model: {message}");
                        crate::notify::show(
                            crate::notify::Kind::Error,
                            "dictate: could not load the Persian speech model",
                            &message,
                        );
                    }
                }
            }
            Job::SwapPersian(model, name) => {
                models.persian = Some(model);
                models.persian_model = Some(name);
                if proxy.send_event(UserEvent::ModeSwapped).is_err() {
                    break;
                }
            }
            Job::Reload => {
                let Some(kind) = unloaded.take() else {
                    continue;
                };
                if models.resident().is_some() {
                    continue;
                }
                let start = Instant::now();
                match reload_model(&mut models, kind) {
                    Ok(()) => {
                        dlog!(
                            "English model loaded on demand in {} ms",
                            start.elapsed().as_millis()
                        );
                        crate::notify::show_status("Speech model loaded. Ready to dictate.");
                        if kind == ResidentModel::Live && !live_speed_checked {
                            live_speed_checked = true;
                            dlog!(
                                "warning: fallback: true; attempted=Live speed check; reason=the model loaded on first use; skipped the check"
                            );
                            crate::notify::show(
                                crate::notify::Kind::Info,
                                "dictate: Live speed check skipped",
                                "The Live model loaded on first use, so Dictate did not check whether this computer is fast enough. If text lags behind your voice, turn on \"Load models when Dictate starts\" in Settings or choose another mode.",
                            );
                        }
                    }
                    Err(err) => {
                        let message = format!("{err:#}");
                        dlog!("error: dictate: could not reload the speech model: {message}");
                        crate::notify::show(
                            crate::notify::Kind::Error,
                            "dictate: could not reload the speech model",
                            &message,
                        );
                    }
                }
            }
            Job::SwapAsr(model) => {
                unloaded = None;
                models.asr = Some(model);
                models.live = None;
                models.moonshine = None;
                moonshine.reset();
                if proxy.send_event(UserEvent::ModeSwapped).is_err() {
                    break;
                }
            }
            Job::SwapLive(model) => {
                unloaded = None;
                live_speed_checked = true;
                models.live = Some(model);
                models.asr = None;
                models.moonshine = None;
                moonshine.reset();
                if proxy.send_event(UserEvent::ModeSwapped).is_err() {
                    break;
                }
            }
            Job::SwapMoonshine(model) => {
                unloaded = None;
                // Dropping the old session closes any stream it still holds.
                models.moonshine = Some(crate::moonshine::Session::new(model));
                models.asr = None;
                models.live = None;
                moonshine.reset();
                if proxy.send_event(UserEvent::ModeSwapped).is_err() {
                    break;
                }
            }
        }
    }
}

/// Type text committed by Moonshine and count it. A typing failure keeps the
/// text on stderr and counts nothing, like the other modes.
fn type_moonshine_text(
    text: &str,
    run: &mut MoonshineRun,
    typer: Result<&mut crate::typer::Typer, &mut anyhow::Error>,
) {
    if run.failed {
        // The recording already reported its one failure.
        return;
    }
    let typed = match typer {
        Ok(typer) => typer.type_text(text),
        Err(err) => Err(anyhow::anyhow!("{err:#}")),
    };
    match typed {
        Ok(()) => run.typed_chars += text.chars().count(),
        Err(err) => {
            run.failed = true;
            live_type_failed(text, err);
        }
    }
}

/// Drive one TinyASR Persian Live streaming recording on the worker thread,
/// borrowing the resident `models.persian` TinyASR model without copying or
/// reloading it. Returns `true` if the event loop proxy closed and the worker
/// should exit.
fn run_tinyasr_live_session(
    models: &mut WorkerModels,
    queue: &mut std::collections::VecDeque<Job>,
    rx: &mpsc::Receiver<Job>,
    typer: &mut Result<crate::typer::Typer, anyhow::Error>,
    proxy: &EventLoopProxy<UserEvent>,
) -> bool {
    let mut session = match models.persian.as_mut().and_then(|asr| asr.tinyasr()) {
        Some((model, vowels)) => match model.start_session(vowels) {
            Ok(session) => Some(session),
            Err(err) => {
                report_moonshine_failure(err);
                None
            }
        },
        None => {
            report_moonshine_failure(anyhow::anyhow!(
                "The TinyASR Persian speech model is not loaded; see the earlier error, or choose TinyASR Persian in Settings"
            ));
            None
        }
    };
    let mut run = MoonshineRun::default();
    if session.is_none() {
        run.failed = true;
    }
    let mut deferred: Vec<Job> = Vec::new();
    let should_exit = loop {
        let job = if let Some(job) = queue.pop_front() {
            job
        } else {
            match rx.recv() {
                Ok(job) => job,
                Err(_) => break true,
            }
        };
        match job {
            Job::TinyAsrChunk(samples) => {
                if run.failed {
                    continue;
                }
                let Some(active_session) = session.as_mut() else {
                    continue;
                };
                let start = Instant::now();
                let update = active_session.push(&samples);
                run.chunks += 1;
                run.total_ms += start.elapsed().as_millis();
                if pop_cancel(queue, rx) {
                    break proxy.send_event(UserEvent::WorkerDone).is_err();
                }
                if update.partial != run.last_partial {
                    if let Some(partial) = update.partial.as_deref() {
                        dlog!("tinyasr partial: {} chars", partial.chars().count());
                    }
                    run.last_partial = update.partial;
                }
                if !update.completed.is_empty() {
                    type_moonshine_text(&update.completed, &mut run, typer.as_mut());
                }
            }
            Job::TinyAsrEnd {
                total_seconds,
                stop_time,
            } => {
                if let Some(active_session) = session.take() {
                    let start = Instant::now();
                    let update = active_session.finish();
                    run.total_ms += start.elapsed().as_millis();
                    if pop_cancel(queue, rx) {
                        break proxy.send_event(UserEvent::WorkerDone).is_err();
                    }
                    if !run.failed && !update.completed.is_empty() {
                        type_moonshine_text(&update.completed, &mut run, typer.as_mut());
                    }
                }
                let avg_ms = if run.chunks > 0 {
                    run.total_ms / run.chunks as u128
                } else {
                    0
                };
                if run.typed_chars > 0 {
                    dlog!(
                        "tinyasr live: {} chunks, avg {} ms/chunk, typed {} chars, done {} ms after stop",
                        run.chunks,
                        avg_ms,
                        run.typed_chars,
                        stop_time.elapsed().as_millis()
                    );
                } else if !run.failed {
                    report_empty_recording(total_seconds);
                }
                break proxy.send_event(UserEvent::WorkerDone).is_err();
            }
            Job::Cancel => {
                break proxy.send_event(UserEvent::WorkerDone).is_err();
            }
            other => {
                deferred.push(other);
            }
        }
    };
    for job in deferred.into_iter().rev() {
        queue.push_front(job);
    }
    should_exit
}

/// Log + notify one Moonshine failure (never a silent loss).
fn report_moonshine_failure(err: anyhow::Error) {
    dlog!("error: {err:#}");
    crate::notify::show(
        crate::notify::Kind::Error,
        "dictate: transcription failed",
        &format!("{err:#}"),
    );
}

/// Log + notify an empty/too-short recording for a streaming mode.
fn report_empty_recording(total_seconds: f32) {
    if total_seconds * 1000.0 < crate::mic::MIN_RECORDING_SAMPLES as f32 / 16_000.0 * 1000.0 {
        let ms = (total_seconds * 1000.0) as u64;
        let message = format!("Recording too short ({ms} ms); nothing to transcribe.");
        dlog!("{message}");
        crate::notify::show(crate::notify::Kind::Info, "dictate", &message);
    } else {
        let message = crate::asr::no_speech_message(total_seconds);
        dlog!("{message}");
        crate::notify::show(crate::notify::Kind::Info, "dictate", &message);
    }
}

/// Transcribe one full Live chunk (remainder or flush) and type its output.
/// Failures are logged + notified; the chunk is skipped.
fn transcribe_live_piece(
    live_model: &mut crate::live::Live,
    run: &mut LiveRun,
    typer: Result<&mut crate::typer::Typer, &mut anyhow::Error>,
    piece: &[f32],
) {
    let start = Instant::now();
    let out = match live_model.transcribe_chunk(piece) {
        Ok(out) => out,
        Err(err) => {
            dlog!("error: {err:#}");
            crate::notify::show(
                crate::notify::Kind::Error,
                "dictate: transcription failed",
                &format!("{err:#}"),
            );
            return;
        }
    };
    run.chunks += 1;
    run.total_ms += start.elapsed().as_millis();
    if out.is_empty() {
        return;
    }
    let to_type = if run.first {
        run.first = false;
        out.trim_start().to_string()
    } else {
        out
    };
    if to_type.is_empty() {
        return;
    }
    match typer {
        Ok(typer) => match typer.type_text(&to_type) {
            Ok(()) => run.typed_chars += to_type.chars().count(),
            Err(err) => live_type_failed(&to_type, err),
        },
        Err(err) => live_type_failed(&to_type, anyhow::anyhow!("{err:#}")),
    }
}

/// Log + notify a Live typing failure; the text stays on stderr, never lost.
fn live_type_failed(to_type: &str, err: anyhow::Error) {
    dlog!("error: {err:#}");
    dlog!("Text that was not typed: {to_type}");
    crate::notify::show(
        crate::notify::Kind::Error,
        "dictate: could not type the text",
        &crate::notify::typing_failure_body(&format!("{err:#}"), to_type),
    );
}

/// Transcribe one whole recording (whole mode): today's exact behavior.
fn transcribe_full(
    samples: &[f32],
    asr: &mut crate::asr::Asr,
    typer: Result<&mut crate::typer::Typer, &mut anyhow::Error>,
) {
    let seconds = samples.len() as f32 / 16_000.0;
    if crate::mic::recording_too_short(samples) {
        let ms = samples.len() as u64 * 1000 / 16_000;
        let message = format!("Recording too short ({ms} ms); nothing to transcribe.");
        dlog!("{message}");
        crate::notify::show(crate::notify::Kind::Info, "dictate", &message);
    } else {
        let start = Instant::now();
        match asr.transcribe(samples) {
            Ok(text) => {
                if crate::asr::is_empty_transcript(&text) {
                    let message = crate::asr::no_speech_message(seconds);
                    dlog!("{message}");
                    crate::notify::show(crate::notify::Kind::Info, "dictate", &message);
                } else {
                    type_and_log(&text, seconds, start, typer);
                }
            }
            Err(err) => {
                dlog!("error: {err:#}");
                crate::notify::show(
                    crate::notify::Kind::Error,
                    "dictate: transcription failed",
                    &format!("{err:#}"),
                );
            }
        }
    }
}

/// Type one transcript and log the outcome. A failed setup or a failed
/// keystroke keeps the text on stderr so it is never lost.
fn type_and_log(
    text: &str,
    seconds: f32,
    start: Instant,
    typer: Result<&mut crate::typer::Typer, &mut anyhow::Error>,
) {
    let typed = match typer {
        Ok(typer) => typer.type_text(text),
        Err(err) => Err(anyhow::anyhow!("{err:#}")),
    };
    match typed {
        Ok(()) => dlog!(
            "recorded {seconds:.1} s, transcribed in {} ms, typed {} chars",
            start.elapsed().as_millis(),
            text.chars().count()
        ),
        Err(err) => {
            dlog!("error: {err:#}");
            dlog!("Text that was not typed: {text}");
            crate::notify::show(
                crate::notify::Kind::Error,
                "dictate: could not type the text",
                &crate::notify::typing_failure_body(&format!("{err:#}"), text),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_machine_covers_every_pair() {
        use Action::{CancelRecording, None, StartRecording, StopRecording};
        use Command::{Cancel, Start, Status, Stop, Toggle};
        use State::{Idle, Recording, Transcribing};
        let cases = [
            (Idle, Start, (Recording, StartRecording, "ok recording")),
            (Idle, Toggle, (Recording, StartRecording, "ok recording")),
            (Idle, Stop, (Idle, None, "err not recording")),
            (Idle, Cancel, (Idle, None, "ok idle")),
            (Idle, Status, (Idle, None, "ok idle")),
            (Recording, Start, (Recording, None, "err already recording")),
            (
                Recording,
                Stop,
                (Transcribing, StopRecording, "ok transcribing"),
            ),
            (
                Recording,
                Toggle,
                (Transcribing, StopRecording, "ok transcribing"),
            ),
            (Recording, Cancel, (Idle, CancelRecording, "ok cancelled")),
            (Recording, Status, (Recording, None, "ok recording")),
            (
                Transcribing,
                Start,
                (Transcribing, None, "err busy transcribing"),
            ),
            (
                Transcribing,
                Stop,
                (Transcribing, None, "err busy transcribing"),
            ),
            (
                Transcribing,
                Toggle,
                (Transcribing, None, "err busy transcribing"),
            ),
            (
                Transcribing,
                Cancel,
                (Transcribing, None, "err busy transcribing"),
            ),
            (
                Transcribing,
                Status,
                (Transcribing, None, "ok transcribing"),
            ),
        ];
        assert_eq!(cases.len(), 15);
        for (state, cmd, expected) in cases {
            assert_eq!(next(state, cmd), expected, "next({state:?}, {cmd:?})");
        }
    }

    fn test_mics() -> Vec<crate::mic::Mic> {
        vec![
            crate::mic::Mic {
                id: "pulseaudio:alsa_input.usb".to_string(),
                name: "USB Microphone".to_string(),
                is_default: false,
            },
            crate::mic::Mic {
                id: "pulseaudio:alsa_input.pci".to_string(),
                name: "Built-in Audio Analog Stereo".to_string(),
                is_default: true,
            },
        ]
    }

    #[test]
    fn default_mic_name_finds_default() {
        assert_eq!(
            default_mic_name(&test_mics()),
            Some("Built-in Audio Analog Stereo".to_string())
        );
        assert_eq!(default_mic_name(&[]), None);
    }

    #[test]
    fn selected_mic_name_prefers_selection_then_default() {
        let mics = test_mics();
        assert_eq!(
            selected_mic_name("pulseaudio:alsa_input.usb", &mics),
            Some("USB Microphone".to_string())
        );
        // Nothing selected: the default.
        assert_eq!(
            selected_mic_name("", &mics),
            Some("Built-in Audio Analog Stereo".to_string())
        );
        // A selection that is gone: the default (what records next).
        assert_eq!(
            selected_mic_name("pulseaudio:gone", &mics),
            Some("Built-in Audio Analog Stereo".to_string())
        );
        assert_eq!(selected_mic_name("", &[]), None);
    }

    #[test]
    fn mic_listing_change_tracks_ids_and_default() {
        let mics = test_mics();
        assert!(!mic_listing_changed(&mics, &test_mics()));
        assert!(!mic_listing_changed(&[], &[]));
        // A renamed mic is display-only: the cache stays.
        let mut renamed = test_mics();
        renamed[0].name = "USB Mic Renamed".to_string();
        assert!(!mic_listing_changed(&mics, &renamed));
        // A removed or added mic invalidates.
        assert!(mic_listing_changed(&mics, &mics[1..]));
        let mut added = test_mics();
        added.push(crate::mic::Mic {
            id: "pulseaudio:alsa_input.hdmi".to_string(),
            name: "HDMI".to_string(),
            is_default: false,
        });
        assert!(mic_listing_changed(&mics, &added));
        // A moved default invalidates.
        let mut moved = test_mics();
        moved[0].is_default = true;
        moved[1].is_default = false;
        assert!(mic_listing_changed(&mics, &moved));
    }

    #[test]
    fn moonshine_reports_only_the_first_failure_until_reset() {
        let mut run = MoonshineRun {
            chunks: 3,
            typed_chars: 7,
            ..MoonshineRun::default()
        };
        assert!(run.mark_failed());
        assert!(!run.mark_failed());
        assert!(run.failed);
        run.reset();
        assert!(!run.failed);
        assert_eq!(run.chunks, 0);
        assert_eq!(run.typed_chars, 0);
        assert!(run.mark_failed(), "a new recording reports again");
    }

    #[test]
    fn each_language_idles_out_on_its_own_clock() {
        use crate::config::Language::{English, Persian};
        let limit = Duration::from_secs(5 * 60);
        let six = Some(Duration::from_secs(6 * 60));
        let two = Some(Duration::from_secs(2 * 60));
        assert_eq!(idle_languages(limit, six, two), vec![English]);
        assert_eq!(idle_languages(limit, two, six), vec![Persian]);
        assert_eq!(idle_languages(limit, six, six), vec![English, Persian]);
        // A model that is not in memory is never freed again.
        assert_eq!(idle_languages(limit, None, six), vec![Persian]);
        assert!(idle_languages(limit, two, None).is_empty());
    }

    #[test]
    fn the_other_language_cannot_interrupt_a_dictation() {
        use crate::config::Language::{English, Persian};
        assert!(accepts_trigger(State::Idle, English, Persian));
        assert!(accepts_trigger(State::Recording, Persian, Persian));
        assert!(!accepts_trigger(State::Recording, English, Persian));
        assert!(!accepts_trigger(State::Transcribing, Persian, English));
    }

    #[test]
    fn persian_jobs_never_use_the_english_model() {
        let mut models = WorkerModels::empty();
        let Err(err) = ensure_asr(&mut models, crate::config::Language::Persian) else {
            panic!("a Persian job ran without a Persian model");
        };
        assert!(format!("{err:#}").contains("Persian speech model is not loaded"));
        assert!(
            models.asr.is_none(),
            "the English model must not load for Persian"
        );
        assert!(!models.unload_persian());
    }

    #[test]
    fn resident_model_follows_the_english_mode() {
        use crate::config::Mode;
        assert_eq!(ResidentModel::for_mode(Mode::Whole), ResidentModel::Asr);
        assert_eq!(ResidentModel::for_mode(Mode::Pauses), ResidentModel::Asr);
        assert_eq!(ResidentModel::for_mode(Mode::Live), ResidentModel::Live);
        assert_eq!(
            ResidentModel::for_mode(Mode::Moonshine),
            ResidentModel::Moonshine
        );
    }

    #[test]
    fn daemon_log_path_appends_file_name() {
        assert_eq!(
            daemon_log_path_for(Path::new("/data")),
            PathBuf::from("/data/daemon.log")
        );
    }

    #[test]
    fn download_milestones_fire_at_25_50_75() {
        assert_eq!(milestones_reached(0), 0);
        assert_eq!(milestones_reached(24), 0);
        assert_eq!(milestones_reached(25), 1);
        assert_eq!(milestones_reached(49), 1);
        assert_eq!(milestones_reached(50), 2);
        assert_eq!(milestones_reached(74), 2);
        assert_eq!(milestones_reached(75), 3);
        assert_eq!(milestones_reached(100), 3);
        assert_eq!(DOWNLOAD_MILESTONES, [25, 50, 75]);
    }

    #[test]
    fn speed_check_records_ms_and_verdict() {
        assert_eq!(
            LiveSpeedCheck::new(Duration::from_millis(120)),
            LiveSpeedCheck {
                ms: 120,
                fast: true
            }
        );
        assert_eq!(
            LiveSpeedCheck::new(Duration::from_millis(905)),
            LiveSpeedCheck {
                ms: 905,
                fast: false
            }
        );
        // The gate is 392 ms per 560 ms chunk, inclusive.
        assert!(LiveSpeedCheck::new(Duration::from_millis(392)).fast);
        assert!(!LiveSpeedCheck::new(Duration::from_millis(393)).fast);
    }

    #[test]
    fn download_progress_body_names_the_milestone() {
        let live = crate::config::Selection::new(
            crate::config::DictationMode::Live,
            crate::config::ModelChoice::Nemotron,
        )
        .unwrap();
        assert_eq!(
            download_progress_body(live, 25),
            "Downloading Nemotron Streaming… 25%"
        );
        assert_eq!(
            download_progress_body(live, 50),
            "Downloading Nemotron Streaming… 50%"
        );
        assert_eq!(
            download_progress_body(live, 75),
            "Downloading Nemotron Streaming… 75%"
        );
        let fluid = crate::config::Selection::new(
            crate::config::DictationMode::Whole,
            crate::config::ModelChoice::Fluid,
        )
        .unwrap();
        assert_eq!(
            download_progress_body(fluid, 50),
            "Downloading Fluid Speech Mini… 50%"
        );
    }

    #[test]
    fn segment_dump_paths_name_segment_context_and_full() {
        let dir = Path::new("/tmp/seg");
        let (segment, ctx) = segment_dump_paths(dir, 123, 2);
        assert_eq!(segment, PathBuf::from("/tmp/seg/123-2.wav"));
        assert_eq!(ctx, PathBuf::from("/tmp/seg/123-2-ctx.wav"));
        assert_eq!(
            full_dump_path(dir, 123),
            PathBuf::from("/tmp/seg/123-full.wav")
        );
    }
}
