# dictate

Superwhisper-like voice typing in Rust: press a hotkey, speak, release,
and the text is typed into the focused input. No Tauri, webview or Electron.

Choose from local speech models for English and Persian: **Parakeet TDT 0.6B v2**,
**Fluid Speech Mini**, **Fluid Speech Pro**, **Whisper Tiny English**,
**TinyASR Persian** (Telegram Zapformer INT4, ~34 MB, supports Whole, Pauses
and Live), **Persian Nano** (Cohere Transcribe 2.0 Nano fine-tuned for
Persian/Farsi), **BuzzASR English** and **BuzzASR Persian** (Whisper-large-v3
fine-tunes), **AvazNevis** (shared local Karaoke model), **Nemotron** for
English Live mode, and **Moonshine Tiny Streaming** for phrase-by-phrase
English dictation (Linux only).
Settings explains which to choose for speed, accuracy, or a weaker computer.
After the models are downloaded, transcription runs entirely on your machine;
audio and text are not sent to a remote inference service.

## Install

Releases ship a Windows installer only. On Linux and macOS, build from
source (see [Build](#build)).

| OS | How |
|---|---|
| Windows x86_64 | `dictate-windows-x86_64-setup.exe` from [the latest release](https://github.com/saostad/dictate/releases/latest) |
| Linux | `cargo build --release`, then link `target/release/dictate` into `~/.local/bin` |
| macOS (Apple Silicon) | `scripts/macos-app.sh` builds and installs `Dictate.app` (see [macOS notes](#macos-notes)) |

On Windows, run the installer. It downloads the speech model (~660 MB),
adds Dictate to the Start menu, optionally starts it when you sign in, and
starts it in the system tray. Uninstall it from Settings → Apps.

On Linux and macOS (terminal use):

1. Build and link the binary:

   ```sh
   cargo build --release
   ln -sf "$PWD/target/release/dictate" ~/.local/bin/dictate
   ```

2. Download the speech model (~660 MB):

   ```sh
   dictate download
   ```

3. Start the daemon (it keeps the model loaded):

   ```sh
   dictate daemon
   ```

   Then dictate — see [Use it](#use-it) and
   [Global hotkey](#global-hotkey).

   To start with a small engine instead, skip the default download and run
   one of these pairs of commands:

   ```sh
   dictate download --whisper     # about 42 MB, Whole/Pauses
   DICTATE_SPEECH_MODEL=whisper dictate daemon
   ```

   ```sh
   dictate download --moonshine   # about 62 MB, Linux x86_64/arm64 only
   DICTATE_MODE=live DICTATE_SPEECH_MODEL=moonshine dictate daemon
   ```

   Run only one daemon at a time. The environment variable selects the small
   engine for that launch; see [stored settings](#advanced-where-settings-are-stored)
   to save your selection for future launches.

The Windows installer downloads only the default speech model. Run
`dictate download --whisper` later if you want the English Whisper model.

### macOS notes

Grant Microphone and Accessibility to the terminal (or app) that runs
`dictate daemon` (System Settings → Privacy & Security).

To run dictate as a regular menu bar app instead (its own "Dictate" entries
in Privacy & Security, no terminal):

```sh
scripts/macos-app.sh   # builds Dictate.app and installs it to /Applications
open /Applications/Dictate.app
```

The script signs the app with a self-signed certificate it creates in its own
keychain (`dictate-signing.keychain-db`), so no Apple Developer account is
needed and macOS keeps the permissions across rebuilds. Add Dictate under
System Settings → General → Login Items to start it at login. With
start-at-login on (`dictate autostart on`), the script restarts the new build
through that login item, so launchd owns it rather than the terminal that ran
the script.

### Windows notes

The installer is not code-signed, so SmartScreen may warn about it: click
"More info → Run anyway". Socket control commands (`dictate toggle`,
`start`/`stop`) are not available on Windows yet — dictate with the
global hotkey (Ctrl+Shift+Space by default).

### Linux notes

On Wayland, Dictate uses the local Global Shortcuts desktop portal. On
Hyprland, open Settings → Shortcut → **Enable shortcut / apply again** to
bind the default **Ctrl+Shift+Space**, or choose a preset. Other desktops
confirm the binding in their shortcut dialog. Manual compositor bindings
remain available; see [Use it](#use-it).

The default build bundles ONNX Runtime, so a separate install is not
needed. Its Parakeet, Fluid, Persian, and Nemotron paths require an
AVX2-capable CPU. Whisper has a separate CPU baseline; see
[CPUs without AVX2](#cpus-without-avx2--system-onnx-runtime).

## Build

The build compiles whisper.cpp through `whisper-rs`, so it needs **CMake** and
a C++ compiler (C++17) in addition to the Rust toolchain. By default
`whisper-rs-sys` generates its bindings with bindgen, which needs libclang
(install clang, or LLVM on Windows). On macOS you can skip libclang by
exporting `WHISPER_DONT_GENERATE_BINDINGS=1` to use the crate's checked-in
bindings. Do not do this on Linux, where the Vulkan build needs declarations
those bindings lack, or on Windows, where they do not match the MSVC ABI. If you
switch a Linux checkout away from that variable, run
`cargo clean -p whisper-rs-sys` once so the bindings are regenerated. `.cargo/config.toml` builds ggml for the x86_64 baseline (AVX/AVX2/FMA/F16C off, no
`-march=native`); override the `GGML_*`/`WHISPER_*` variables in your shell
when targeting a different CPU class.

On Windows, Whisper runs on the GPU through Vulkan and supported ONNX
encoders use DirectML, so the build still needs the
[Vulkan SDK](https://vulkan.lunarg.com/) (`VULKAN_SDK` set by its installer).
From PowerShell:

```powershell
winget install -e --id LLVM.LLVM
winget install -e --id Kitware.CMake
winget install -e --id KhronosGroup.VulkanSDK
[Environment]::SetEnvironmentVariable('LIBCLANG_PATH', 'C:\Program Files\LLVM\bin', 'User')
```

Then open a new terminal so the new variables apply.

```sh
cargo build --release
```

Linux builds also need ALSA and libxkbcommon development packages plus
`pkg-config`. On Ubuntu, install the build dependencies with:

```sh
sudo apt-get install build-essential cmake pkg-config libasound2-dev libxkbcommon-dev libvulkan-dev glslc libclang-dev
```

## Usage

```sh
dictate --version                # also -V; version includes the releases URL
dictate --help                   # also -h or help
dictate transcribe --help         # every command accepts --help or -h
dictate download                  # default NVIDIA Parakeet model
dictate download --fluid          # Parakeet + optional Fluid Speech Mini
dictate download --fluid-pro        # Fluid Speech Pro INT8 + pause detector
dictate download --tinyasr-persian  # TinyASR Persian (~34 MB, Whole/Pauses/Live) + pause detector
dictate download --persian-nano     # Persian Nano (Cohere Transcribe) + pause detector
dictate download --buzz-english     # BuzzASR English (Whisper-large-v3) + pause detector
dictate download --buzz-persian     # BuzzASR Persian (Whisper-large-v3) + pause detector
dictate download --live             # Parakeet + optional Nemotron streaming model
dictate download --whisper          # optional Whisper Tiny English
dictate download --moonshine        # optional Moonshine streaming runtime/model
dictate transcribe x.wav
dictate transcribe --fluid x.wav
dictate transcribe --fluid-pro x.wav
dictate transcribe --tinyasr-persian x.wav
dictate transcribe --persian-nano x.wav
dictate transcribe --buzz-english x.wav
dictate transcribe --buzz-persian x.wav
dictate transcribe --avaznevis x.wav    # uses the local Karaoke installation
dictate transcribe --whisper x.wav
dictate transcribe --live x.wav
dictate transcribe --moonshine x.wav
dictate transcribe --segmented x.wav  # also use pause segmentation for short clips
dictate listen
dictate mics
```

Help and version output go to stdout. Transcripts and command results go to
stdout; progress, timings, and errors go to stderr, so `dictate transcribe x.wav > out.txt`
and `dictate listen | xclip` produce clean text. Exit codes are 0 for success,
2 for usage errors, and 1 for runtime failures. With no arguments, terminal
launches print usage to stderr and exit 2 (launching the macOS app runs the daemon).

`download --whisper` fetches Whisper and the pause detector without Parakeet;
`download --moonshine` fetches its own model and runtime without Parakeet.
Like Whisper, `download --fluid-pro`, `--tinyasr-persian`, `--persian-nano`,
`--buzz-english` and `--buzz-persian` fetch their model and the pause detector.
The `--fluid` and `--live` download commands also fetch the default Parakeet
model and pause detector if missing. Downloads need a network connection;
transcription uses the local files.

### Transcribe audio files

`dictate transcribe <path>` accepts WAV, MP3, AAC-LC (raw AAC or M4A),
FLAC and OGG/Vorbis, plus a supported audio track from MP4, MOV, MKV or WebM.
Decoding is pure Rust; no ffmpeg installation is needed. Opus is not supported
by the bundled Symphonia 0.5 decoder (including Opus tracks in OGG/WebM).
Unsupported codecs and corrupt input report the filename and reason.
`-` reads stdin, spooling compressed input to a temporary file for seeking.

```sh
dictate transcribe interview.mp3
dictate transcribe meeting.m4a --format json -o meeting.json
dictate transcribe --whisper movie.mp4 --format srt --output movie.srt
dictate transcribe --format vtt lecture.flac > lecture.vtt
cat interview.mp3 | dictate transcribe -
```

Flags can appear before or after the path. `--format txt|json|srt|vtt` defaults
to plain text. `-o` / `--output` saves atomically after successful transcription;
the input file cannot be overwritten. Without it, results stream to stdout.
Progress appears only on a terminal stderr. Empty speech exits successfully,
prints “No speech recognized” on stderr and emits an empty result (JSON still
has its document fields; VTT still has its header).

Clips up to the existing 15-second segment limit use whole-clip decoding to
preserve short-clip text. Longer files stream through the same resampler and
pause detector as Pauses mode, with bounded audio buffers and per-segment
output. `--segmented` also applies this pipeline to short clips. Long files
need the local Silero pause detector; no model is downloaded automatically.
Nemotron and Moonshine also finish/reset at these boundaries to bound their
session state. JSON retains transcript text and segment metadata in memory;
decoded audio is bounded regardless of recording length.

JSON contains `file`, `engine`, `duration_s`, `segments` and combined `text`.
Segments have `start`, `end`, `text`, and `words` when available (each word has
`start`, `end`, `text`). All times are seconds relative to the input file.
Parakeet and both Fluid models provide word timestamps. Whisper, Nemotron and
Moonshine use audio segment boundaries and report that timestamp fallback on stderr.
SRT/VTT contain one cue per recognized segment. Engine flags override the
configured model for that invocation only.

## Use it

Start the daemon once (it keeps the model loaded). On Linux and macOS, use
the local control commands to trigger recordings; on Windows, use the tray
or global hotkey:

```sh
dictate daemon
dictate toggle            # start/stop English dictation
dictate toggle --persian  # start/stop Persian dictation
dictate status            # idle, recording or transcribing
dictate settings          # open the Settings window
```

### English and Persian shortcuts

English and Persian each have their own shortcut, mode and speech model.
Press the English shortcut (default Ctrl+Shift+Space) to dictate English,
and the Persian one to dictate Persian (Farsi): Command+Shift+Space on
macOS, Ctrl+Alt+Space on Windows and Linux. Set the Persian shortcut to
**Off** in Settings if you don't dictate Persian. While one language is
recording or transcribing, the other's shortcut is ignored. `dictate stop`
and `dictate cancel` act on whichever language is recording.

Both models can stay in memory at the same time, so switching languages
needs no wait. Each is freed on its own after the **Free model memory**
time, so a language you are not using doesn't hold memory. The first Persian
dictation downloads the Persian model if it was never downloaded.

On Linux and macOS, control commands other than `status` start the daemon
automatically if needed (its output goes to the log below) and wait up to
30 s for it.

The daemon plays a short tone when recording starts and stops; set `DICTATE_SOUNDS=0` to silence it.

Failures (and empty recordings) also pop a desktop notification; set `DICTATE_NOTIFY=0` to disable them.

When the daemon's stderr is not a terminal (autostart), it also writes every
line to `daemon.log` in the platform data directory:
`~/.local/share/dictate/daemon.log` on Linux,
`~/Library/Application Support/dictate/daemon.log` on macOS,
`%APPDATA%\dictate\data\daemon.log` on Windows.

Settings can configure a portal shortcut directly. On Hyprland, it checks
for conflicts, saves a backup, updates only its marked config block, reloads
the compositor, and verifies the binding. Failed changes restore the previous
config. Omarchy Lua configs (`hyprland.lua` loading `hypr.bindings`) and
legacy `hyprland.conf` configs are supported. The action receives both press
and release events, so tap-to-toggle and hold-to-talk work without spawning
a process on each key event.

For manual setup, Hyprland Lua uses (the Persian action is
`dictation-persian`):

```lua
hl.bind("CTRL + SHIFT + space", hl.dsp.global("io.github.saostad.Dictate:dictation"))
hl.bind("CTRL + ALT + space", hl.dsp.global("io.github.saostad.Dictate:dictation-persian"))
```

Keep the daemon running for the portal action to exist. Settings reports
the desktop connection separately from the actual key binding.

Alternatively, bind the control commands yourself. Legacy Hyprland
(`~/.config/hypr/hyprland.conf`):

```conf
bind = SUPER, D, exec, dictate toggle
bind = SUPER, F, exec, dictate toggle --persian
```

Push-to-talk:

```conf
bind = SUPER, D, exec, dictate start
bindr = SUPER, D, exec, dictate stop
```

On GNOME or KDE, bind the same commands in Settings → Keyboard → Custom
Shortcuts.

## Tray menu

`dictate daemon` shows a tray icon: grey when idle, red while recording,
amber while transcribing. Its menu shows the live state (with the microphone
and mode in the tooltip), starts (English) or stops/cancels dictation,
switches each language's mode and speech model, inference threads and model
memory, opens the Settings window, and quits the daemon.

Mode and model are chosen together, per language: the **English** and
**Persian** submenus (each labelled with its shortcut) list every mode that
language supports, with the models for that mode under it and their
approximate download sizes. The language's current mode is marked with ✓ and
its model is checked. A model that works in several modes appears under each
of them. Persian offers Whole recording, Type at pauses, and Live (via TinyASR
Persian).
Without a tray host the daemon logs `dictate: no tray icon` once and keeps
running headless.

## Settings window

Pick `Settings…` in the tray menu, or run `dictate settings` on Linux/macOS.
Most changes apply immediately; inference-thread changes take effect after
restarting the daemon:

- **Microphone**: pick the microphone (or the system default) and see which
  one the last recording used.
- **English** and **Persian**: each has its own
  - **Shortcut**: choose a preset or record your own keys, including on
    Wayland. The Persian shortcut can also be **Off**; the two can't share
    keys. Hyprland setup checks conflicts and backs up the user config; other
    Wayland desktops confirm the actual binding through their portal.
  - **Dictation mode**: Whole recording, Type at pauses, or Live (English
    only). Each mode remembers the speech model you last used in it, so
    choosing a mode switches back to that model.
  - **Speech model for <mode>**: only that language's models that support
    the chosen mode. English: Parakeet TDT 0.6B v2, Fluid Speech Mini, Fluid
    Speech Pro, Whisper Tiny English and BuzzASR English for Whole and Pauses;
    Nemotron Streaming and Moonshine Tiny Streaming for Live. Persian: Persian
    Nano and BuzzASR Persian. Each has a short explanation of its speed,
    accuracy, and memory trade-offs, with its approximate download size.
- **Speech models**:
  - **Load models when Dictate starts** (on by default): both languages'
    models are ready when Dictate starts, so the first dictation needs no
    wait. Off: each loads on its first use; your speech is recorded meanwhile.
    Applies at the next start.
  - **Free model memory**: frees each language's model separately after it
    has been unused this long.
  - **Inference threads**: Auto, 1, or 2 threads for Whisper and Moonshine.
    Auto uses up to two threads for Whisper and single-thread for Moonshine.
    Moonshine's explicit 2 means its default threading, not exactly two.
    Restart the daemon after changing this setting.
- **General**: start at login, sound cues, notifications, and GPU acceleration
  for Whisper and supported Windows ONNX models.
- **Dictionary**: shows how many word replacements are active and opens
  `dictionary.txt` for editing (see [Custom dictionary](#custom-dictionary)).
- **About**: version, open the log, check for updates.

### Settings from the command line

`dictate settings` opens the Settings window. All its controls also have CLI commands:

| Settings control | CLI command |
| --- | --- |
| Microphone | `dictate config set microphone <id>` (`default` or `""` restores system default) |
| Refresh microphones | `dictate mics` |
| English mode | `dictate config set mode <value>` |
| English speech model | `dictate config set model <value>` |
| Persian mode | `dictate config set persian-mode whole` / `pauses` |
| Persian speech model | `dictate config set persian-model persian-nano` / `buzz-persian` / `avaznevis` |
| Persian shortcut | `dictate config set persian-shortcut Ctrl+Alt+Space` (or `off`) |
| Load models when Dictate starts | `dictate config set load-at-start on` / `off` |
| Inference threads | `dictate config set inference-threads <value>` |
| Unload after idle | `dictate config set unload-after <value>` |
| Shortcut / enable shortcut | `dictate config set shortcut Ctrl+Shift+Space` |
| Refresh Hyprland binds | `dictate shortcut` (Linux; shows shortcut and current Hyprland binds) |
| Desktop shortcut settings | `dictate shortcut --configure` (Linux desktop shortcut service) |
| Sound cues | `dictate config set sounds on` / `off` |
| Notifications | `dictate config set notifications on` / `off` |
| Use GPU | `dictate config set gpu on` / `off` (applies the next time a model loads) |
| Start at login | `dictate config set autostart on` / `off` (also `dictate autostart on\|off\|status`) |
| Open log | `dictate log --open` (`dictate log` prints its path) |
| Dictionary | `dictate dictionary add "heard" "written"`, `remove "heard"`, `list`, `edit`, `path` |
| Check for updates | `dictate version` prints the version and releases URL; `dictate --version` prints only the version |

`dictate config` (or `config list`) prints every setting, with file values and
any environment overrides. `dictate config --json` provides the same information
as JSON. `dictate config get <key>` prints just the effective value resolved from
the file and this process's environment; a daemon started with a different
environment can have different effective values. `dictate config path` prints
the config file path. `dictate config values` lists supported values, as does
`dictate config --help`.

Changes apply through the running daemon and refresh an open Settings window.
Model changes can download and load in the background: the acknowledgement means
the switch started, not that loading succeeded. Check `dictate status`, Settings,
notifications and `dictate log` for progress or errors. Mode/model compatibility
matches the UI: Live requires Nemotron or Moonshine; selecting a model chooses a
compatible mode. Loaded inference engines use new thread settings on their next
load. Environment overrides retain precedence.

Without a daemon, changes are saved for its next start; this command never starts
one. A connected daemon error or timeout fails without writing the file. Windows
has no control socket: settings are saved and a running daemon must be restarted.
Autostart changes apply directly even without a daemon. Invalid arguments exit 2;
runtime errors exit 1. Boolean settings accept `on/off/true/false`; autostart
accepts `on/off`. Microphone ids come from `dictate mics`.

## Start at login

```sh
dictate autostart on      # start dictate when you log in
dictate autostart status  # show whether it is on
dictate autostart off     # turn it off
```

If you move the dictate binary, the daemon updates the login entry itself
on its next start. The Settings window has a checkbox for this too
(General → Start at login).

## Modes

| Mode | Setting | Compatible models | What happens |
|---|---|---|---|
| Whole recording (default) | `mode = "whole"` | Parakeet, Fluid Mini, Fluid Pro, Whisper | types once at stop; useful for accuracy and slower computers |
| Type at pauses | `mode = "pauses"` | Parakeet, Fluid Mini, Fluid Pro, Whisper | types completed pause segments; Whisper's extra context decoding adds delay |
| Live | `mode = "live"` | Nemotron, Moonshine | types while speaking; Nemotron commits text sooner in our test, Moonshine commits completed phrases with less memory |

For each language, choose the **dictation mode** first, then one of the
models that supports it: in the tray's language submenu the models are listed
under each mode, and in Settings the model list shows only the chosen mode's
models. Each mode remembers the model you last used in it (`whole_model`,
`pauses_model` and `live_model` for English, defaults Parakeet, Parakeet and
Nemotron; `persian_whole_model` and `persian_pauses_model` for Persian,
default Persian Nano). Switching between compatible Whole
and Pauses modes reuses the loaded model. Switching engines loads on a
background thread, downloading missing files first. Changes are refused
while recording, transcribing, or loading another model.

`dictate config set mode <value>` also switches to that mode's remembered
model. `dictate config set model nemotron` (or `moonshine`) switches to Live;
setting a Whole/Pauses model from Live switches to Whole recording, and
switching among these batch models preserves Whole or Pauses. A failed download, model load,
or Nemotron speed check keeps the previous complete selection.

Pauses mode finds pauses with the Silero voice detector, which
`dictate download` fetches (2.3 MB). Cancel can't un-type pieces already
typed. Parakeet, both Fluid models and Whisper decode each piece after the
first with up to 1.5 s of the audio before it, so a word at a cut is occasionally misheard.
Whisper removes the repeated context with whisper.cpp's token timestamps.
Decoding a natural-pause piece alone is cheaper but changed real words on the
reference clip, so that shortcut is not used. The first piece has no context
and decodes alone.

Live with Nemotron needs a fast machine and its own model:

```sh
dictate download --live   # about 900 MB, NVIDIA Nemotron streaming 0.6B (English)
```

At startup the daemon benchmarks Nemotron (3 chunks): it stays in Live only
when the median chunk takes at most 392 ms per 560 ms of audio. Otherwise it
logs and notifies (`dictate: this computer is too slow for Live mode`) and
tries Whole mode for that session. Without the model it does the same
(`dictate: Live model missing`). This fallback needs the configured
Whole/Pauses model to be downloaded too.

### Moonshine for Live dictation

```sh
dictate download --moonshine   # about 62 MB of model + native runtime
```

Moonshine Tiny Streaming is a 34M-parameter English model with a true
stateful stream: audio is fed while you speak, the model stays resident, and
only lines the model marks complete are typed. A still-changing line is
logged as `moonshine partial:` and is never sent to the focused application.
Stopping drains the last audio and types the final phrase; cancel does not
type it. Moonshine and Nemotron are separate model choices within Live
mode: use `mode = "live"` and `model = "moonshine"` for Moonshine.

The pinned native runtime is downloaded as a Linux x86_64 or arm64 release
archive, checked by size and SHA-256, and stored in
`moonshine-runtime-0.1.5` next to the models. `libmoonshine.so` loads the
`libonnxruntime.so.1` beside it. On macOS and Windows the upstream release has
no usable dynamic runtime yet, so `download --moonshine` reports that clearly
and the other models remain available. Set `DICTATE_MOONSHINE_RUNTIME_DIR` to point
at an existing runtime directory.

Moonshine's **Auto** setting (the default) and explicit **1** use its faster
single-thread mode. Explicit **2** uses Moonshine's own default threading,
which is not exactly two threads and is logged as such. Whisper honors the
exact 1/2 setting. Changing the setting takes effect after the daemon
restarts.

## Speech model

Pick one of nine speech models in Settings or under a mode's submenu in the
tray. English models appear first, followed by a divider and Persian
models. Each name includes its approximate download size in parentheses
(not RAM usage); Moonshine's size includes its native runtime. Fluid Speech
Pro is in the English group and also supports other European languages.
The compatible modes and trade-offs are:

| Speech model | Modes | Download | When to choose it |
|---|---|---|---|
| Parakeet TDT 0.6B v2 (default) | Whole / Pauses | about 660 MB | fastest transcription and best measured accuracy; higher memory use and an AVX2 CPU required with the bundled runtime |
| Fluid Speech Mini | Whole / Pauses | about 300 MB extra | good measured accuracy with less RAM than Parakeet; slower in our test |
| Fluid Speech Pro | Whole / Pauses | about 801 MB | automatic detection across 25 European languages, including English |
| Persian Nano (Cohere Transcribe) | Whole / Pauses | about 660 MB | recommended for Persian (Farsi); see the check below |
| BuzzASR English | Whole / Pauses | about 1.6 GB | Whisper-large-v3 fine-tuned for English; less accurate than Parakeet in our check (4.1% vs 1.4% WER on 13 LibriSpeech clips), often lowercase without punctuation, and about 9–10 s per recording on a 4-core i7-6700HQ (every recording encodes a full 30 s window) |
| BuzzASR Persian | Whole / Pauses | about 1.65 GB | Whisper-large-v3 fine-tuned for Persian (Farsi); 9.9% WER / 2.6% CER on 20 Common Voice 26 test clips (the first Persian Nano 14.1% on the same clips), no punctuation, about 8 s per recording on a 4-core i7-6700HQ |
| Whisper Tiny English | Whole / Pauses | about 44 MB | older CPUs or low RAM; fastest loading, with lower accuracy; Whole avoids its Pauses delay |
| Nemotron Streaming | Live | about 900 MB extra | accurate streaming text on a fast computer with more RAM |
| Moonshine Tiny Streaming | Live | about 62 MB including runtime | low-memory streaming and short finalization delay, with lower measured accuracy; Linux only |

Settings gives a quick choice guide based on our [local CPU benchmark](docs/benchmarks/2026-10-22/README.md):

- **Parakeet TDT 0.6B v2**: fastest transcription and best measured accuracy;
  choose it when you have enough RAM and an AVX2-capable CPU.
- **Fluid Speech Mini**: a balance of good accuracy and lower memory use than
  Parakeet, with slower transcription in our test.
- **Whisper Tiny English**: for older CPUs without AVX2 or a small memory
  budget; loads fastest, but makes more recognition errors. Prefer Whole
  recording because its Pauses context decoding adds substantial delay.
- **Nemotron Streaming**: accurate text as you speak on a fast computer with
  more available RAM; committed words appeared earlier than with Moonshine.
- **Moonshine Tiny Streaming**: streaming dictation with low memory use and less delay
  after stopping, at the cost of lower measured accuracy. Linux only.

These rankings come from a small read-speech sample on an i7-6700HQ. Actual
speed and accuracy depend on your computer and voice; they are not universal
accuracy or minimum-memory guarantees.

`dictate transcribe --fluid x.wav` (or `--whisper`) transcribes one file with
that model without changing the setting. Whisper uses the Q8_0 Tiny English
weights through whisper.cpp 1.8.3 and `whisper-rs` 0.16.0, with explicit
English, greedy decoding, no previous-text conditioning, and bounded
segments. In Pauses mode the first piece decodes alone; every later piece
decodes up to 1.5 s of left context plus the new audio, and whisper.cpp's
real token timestamps remove the repeated context. No word timestamps are
invented. The context decode is the main cost of Whisper Pauses and is not
skipped after pauses; a segment-only shortcut was measured and rejected
because it changed words on the reference clip. Measured timings and limits
are in
[docs/stt-implementation-2026-10-22.md](docs/stt-implementation-2026-10-22.md).

To compare engines on the same local audio, see the reproducible
[model benchmark guide](docs/model-benchmarks.md). It measures transcription
errors, speed, memory, and streaming latency, and saves the raw transcripts.
The [2026-10-22 comparison on an i7-6700HQ](docs/benchmarks/2026-10-22/README.md)
includes the original five engines and 14 thread configurations.

## Custom dictionary

Fix names, acronyms and project terms that the speech model keeps getting
wrong. Every model uses the same rules, and they apply just before the text is
typed, so no extra model runs. Add a rule from the command line:

```bash
dictate dictionary add "cooper netties" Kubernetes
dictate dictionary add "post gress" PostgreSQL
dictate dictionary                 # list the rules
dictate dictionary remove "post gress"
```

Or press **Edit dictionary** in Settings (or run `dictate dictionary edit`) to
open `dictionary.txt`, next to `config.toml`. It has one rule per line,
`heard -> written`, and lines starting with `#` are comments:

```text
cooper netties -> Kubernetes
jason -> JSON
um ->
```

- Matching ignores case and replaces whole words only: `jason` does not change
  "jasonette". Phrases match across any spacing.
- The replacement is typed exactly as written. An empty replacement deletes
  the phrase.
- When rules overlap, the longest one wins.
- Changes apply to the next dictation after you save the file; the daemon does
  not need a restart.
- Invalid lines are skipped. A notification and the Settings page name the
  first one, and `dictate dictionary` lists them all and exits with status 1.
- In Type at pauses and Live modes, each piece is replaced as it is typed, so
  a phrase split across two pieces is not replaced.
- `dictate transcribe` and the HTTP API return the model's text unchanged.

## Advanced: where settings are stored

The Settings window manages settings for you (sound cues, notifications,
mode, speech model, inference threads, free model memory, microphone,
shortcut). They live in
`config.toml` in the platform config directory:

- Linux: `~/.config/dictate/config.toml`
- macOS: `~/Library/Application Support/dictate/config.toml`
- Windows: `%APPDATA%\dictate\config\config.toml`

Saved `mode` values describe behavior: `"whole"`, `"pauses"`, or `"live"`.
Saved `model` values select the English engine: `"standard"` (Parakeet;
retained for compatibility), `"fluid"`, `"fluid-pro"`, `"whisper"`,
`"buzz-english"`, `"nemotron"`, or `"moonshine"`. The Persian shortcut has its
own keys: `persian_mode` (`"whole"` or `"pauses"`), `persian_whole_model` and
`persian_pauses_model` (`"persian-nano"`, `"buzz-persian"` or `"avaznevis"`), and
`persian_hotkey` (a shortcut, or `"off"`). A settings file from before
per-language shortcuts that used a Persian model is moved to the Persian
profile once, with a backup, and English gets Parakeet.
For example:

```toml
mode = "whole"
model = "whisper"
inference_threads = "auto"
```

For low-memory streaming:

```toml
mode = "live"
model = "moonshine"
inference_threads = "auto"
```

Each language's speech model loads when the daemon starts
(`load_models_at_start = true`, the default; `false` loads each on its first
use) and is freed after 20 idle minutes on its own clock (about 700 MB for
Parakeet), so dictate uses almost no memory for a language you are not
using. Change this under **Free model memory** in the tray icon's menu or the
Settings window, or set `unload_after` to `"never"`, `"5"`, `"20"`, `"30"` or
`"60"` idle minutes (default `"20"`). The next dictation in that language
reloads its model in a few seconds; your speech is recorded meanwhile and
typed once it has loaded. With `load_models_at_start = false`, a Live
(Nemotron) model that loads on first use skips the startup speed check;
Dictate says so when it happens.

Nemotron uses `mode = "live"` and `model = "nemotron"`. Streaming selections
also retain `batch_model` (standard, fluid, fluid-pro, whisper, persian-nano, buzz-english, buzz-persian, or avaznevis), the last Whole/Pauses
model used for startup fallback and the batch-only `listen` / unflagged
`transcribe` commands. Use `transcribe --live` or `--moonshine` to explicitly
transcribe a file with a streaming model.

Existing `mode = "moonshine"` files are read as Live + Moonshine. Legacy
`mode = "live"` files that stored a batch model are read as Live + Nemotron.
The daemon saves the new format with a timestamped backup beside
`config.toml`; the previous batch-model preference is preserved. Existing
Whole/Pauses selections already have a compatible format.

The environment wins: `DICTATE_SOUNDS=0`, `DICTATE_NOTIFY=0`,
`DICTATE_MODE=...`, `DICTATE_SPEECH_MODEL=...`,
`DICTATE_INFERENCE_THREADS=...`, `DICTATE_HOTKEY=...` and
`DICTATE_MICROPHONE=...` override the file. The old `DICTATE_STREAMING`
variable still works (it maps to whole/pauses). Model overrides also select
a compatible mode; the legacy `DICTATE_MODE=moonshine` spelling remains
accepted. Canonical streaming examples use `DICTATE_MODE=live` together with
`DICTATE_SPEECH_MODEL=nemotron` or `moonshine`.

## Global hotkey

`dictate daemon` registers a global hotkey, using the local desktop portal
on Wayland: **Ctrl+Shift+Space** by default, or whatever `DICTATE_HOTKEY` holds:

```sh
DICTATE_HOTKEY=Alt+F9 dictate daemon
```

On macOS the modifiers are named `Cmd`, `Option`, `Ctrl` and `Shift`:

```sh
DICTATE_HOTKEY=Cmd+Option+Space dictate daemon
```

You can also pick a preset or capture your own with the `Record shortcut…`
button in the Settings window (on macOS you can also press just modifier
keys, like Command+Option).

Shortcuts with only modifier keys (at least two modifiers, e.g. `Cmd+Option`)
work on macOS: pressing another key while holding them cancels that recording.
They need Input Monitoring permission for Dictate (or the terminal that runs
it) in System Settings → Privacy & Security. They are not available on
Windows/Linux; add a key there, for example Ctrl+Alt+Space.

- Tap (press and release quickly): toggles recording on and off.
- Hold (keep it pressed): records while held and transcribes on release
  (push-to-talk).

Wayland requires a desktop that implements the Global Shortcuts portal.
On Hyprland, enable the compositor binding once in Settings; choosing another
preset applies it immediately. The app never replaces a conflicting shortcut.
An unavailable portal is reported in Settings, and the daemon retries after
portal restarts. On other Wayland desktops the chosen preset is a preference:
the desktop controls the actual binding shown in Settings. If the portal is
unavailable, bind `dictate toggle` or `dictate start`/`dictate stop` manually.

On Linux, `dictate shortcut Ctrl+Shift+Space` requests the same setup as the
Settings picker. The command acknowledges the request; Settings and the
daemon log report whether applying it succeeded. If the daemon is not running,
the command starts it in the same way as the other socket control commands.

On macOS, grant Accessibility (for typing) and Microphone to the terminal or
app that runs `dictate daemon`. Modifier-only shortcuts (like Command+Option)
also need Input Monitoring for the same terminal or app.

## Model

Speech recognition uses NVIDIA Parakeet TDT 0.6B v2 (English), released under
CC-BY-4.0, using the int8 ONNX export by istupakov. The optional Fluid Speech
Mini model is by FluidVoice, released under CC BY 4.0, built on NVIDIA
Parakeet TDT 0.6B v3 and Moondream Parakeet Ultra; `dictate download --fluid`
fetches its ONNX export (about 300 MB). Fluid Speech Pro is also from
FluidVoice and licensed under CC BY 4.0. It uses the INT8 ONNX export.
Persian check (2026-12-09): `dictate benchmark` on a 4-core i7-6700HQ, Whole
recording, test sentences none of the models was trained on. WER counts spelling
variants such as `می زد` and `میزد` as equal. The 2B run shared the CPU with
another test, so its times are upper bounds.

| Recordings | Persian Nano | First Persian Nano | Persian 2B (removed) |
|---|---|---|---|
| 40 single sentences (Neyshekar) | 4.6% WER, 0.8 s | 6.5% WER, 1.0 s | 6.2% WER, 2.2 s |
| 23 with several sentences, about 16 s (stitched Neyshekar clips) | 6.1% WER, 2.3 s | 44.9% WER, 3.0 s | 46.5% WER, 6.6 s |
| 15 with several sentences, about 44 s (stitched Neyshekar clips) | 7.7% WER, 6.3 s | 54.0% WER, 8.6 s | 57.6% WER, 24.4 s |
| 40 of continuous reading, about 20 s (FLEURS) | 9.5% WER, 2.9 s | 23.8% WER, 7.4 s | 17.3% WER, 15.2 s |
| Peak memory | 1.8 GB | 1.8 GB | 3.5 GB |

**Persian short vowels** are available with AvazNevis, TinyASR Persian,
Persian Nano and BuzzASR Persian. Enable **Mark Persian short vowels from
audio** in Karaoke's Transcription settings and use the local runtime with
the AvaSanj weights cached. All four models use the same confidence setting.
The first request can take longer while the vowel model loads.

Dictate keeps each recognizer's spelling, spacing and punctuation. AvazNevis
reuses its existing acoustic pass. With the other models, Dictate sends the
audio and the selected model's words over a private pipe for vowel analysis
only. TinyASR keeps its word times, including in Live mode where marks are
added when words become final. Persian Nano and BuzzASR use sound alignment
for the marks and keep segment-level timestamps. Ambiguous sounds can leave
words partially marked. English models skip this step.

To use AvazNevis itself for transcription, also choose AvazNevis and the
transformers engine in Karaoke and cache its speech weights. This selection
is independent of vowel analysis for the other Persian models.

On macOS, Dictate uses `/Applications/Karaoke.app/Contents/Resources/app`
and `~/Karaoke/runtime/ai-apple/bin/python`. Custom installations can set
`DICTATE_AVAZNEVIS_ROOT` to the absolute folder containing the karaoke package
and `DICTATE_AVAZNEVIS_PYTHON` to its AI Python executable.
`DICTATE_AVAZNEVIS_TIMEOUT_SECONDS` accepts a positive whole number (default 120).
Settings are read for each request. A missing recognizer or failed transcription
returns an error. If the optional vowel runtime is unavailable to a native
model, ordinary dictation reports a warning and preserves the original text.
The HTTP response then includes `vowels.fallback` and a message. An explicit
pronunciation review that requires the missing runtime returns HTTP 503.

[Persian Nano](https://huggingface.co/saostad/cohere-transcribe-2.0-nano-fa) is Cohere Transcribe 2.0 Nano fine-tuned for Persian (Farsi) on
about 235 hours of openly licensed speech, released under Apache 2.0; `dictate
download --persian-nano` fetches its ONNX export (INT8 encoder + greedy decoder,
no word timestamps, so Pauses types each segment as decoded on its own). It skips
sentences when it hears several at once and invents text for silence, so Dictate
cuts its recordings at pauses found by the voice detector and decodes only
pieces with speech. If the first Persian Nano is installed, the daemon keeps
using it while it downloads the current version in the background, then switches
between recordings and deletes the first one.

Dictate uses the speech weights. The optional
[Nano](https://huggingface.co/saostad/cohere-transcribe-2.0-nano-fa#persian-singing-adapter)
and [2B](https://huggingface.co/saostad/cohere-transcribe-2.0-fa#persian-singing-adapter)
singing adapters are for transcribing isolated vocals in Python.

Persian 2B was removed because Persian Nano beat it in every check above.
Settings that still name it (`model = "persian"`) move to Persian Nano the same
way: the daemon says so, keeps a backup of the settings file, and uses the
installed 2B until Persian Nano is ready, then deletes it. If you downloaded 2B
but use another model, delete the folder `cohere-transcribe-2.0-fa-int8` next to
the other models to free 2.9 GB.

BuzzASR English and BuzzASR Persian are Lemn Lab and EleutherAI's full
fine-tunes of OpenAI Whisper-large-v3, released under MIT. BuzzASR replaces
Whisper's tokenizer, so whisper.cpp cannot run them; `dictate download
--buzz-english` / `--buzz-persian` fetch INT8 ONNX exports made with
`scripts/export-buzzasr-onnx.py` (encoder + KV-cached greedy decoder, no word
timestamps, so Pauses types each segment as decoded on its own). Whisper
fine-tunes invent text for silence and noise, so Dictate decodes a window only
when the voice detector hears speech in it.
Pause segmentation (pauses mode) uses Silero VAD v6, released under MIT; `dictate download` fetches it too (2.3 MB,
next to the speech model). Live can use NVIDIA Nemotron streaming 0.6B
(English), int8 ONNX, fetched by `dictate download --live` (about 900 MB, next
to the speech model).

The optional Whisper model is `ggml-tiny.en-q8_0.bin` (Q8_0, about 42 MB)
from the official whisper.cpp model repository, pinned to revision
`5359861c739e955e79d9a303bcbc70fb988958b1` and verified by exact size and
SHA-256. Whisper.cpp is MIT; the OpenAI Whisper weights are MIT. The
Moonshine model is the quantized `tiny-streaming-en` set from
`download.moonshine.ai`, and the runtime is the pinned Moonshine v0.1.5 Linux
release; both are MIT. Exact URLs, sizes and hashes are in
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

The models live in the platform data directory
(`~/.local/share/dictate/models/parakeet-tdt-0.6b-v2-int8` and its siblings
such as `whisper-tiny-en`, `moonshine-tiny-streaming-en` and
`moonshine-runtime-0.1.5` on Linux). Set `DICTATE_MODEL_DIR` to keep them
elsewhere; `download` and every command that loads a model honor it. The
override names the Parakeet directory itself; the other engines are siblings
next to it. `DICTATE_MOONSHINE_RUNTIME_DIR` overrides only the runtime
directory.

## CPUs without AVX2 / system ONNX Runtime

The default build bundles an ONNX Runtime that needs AVX2 (x86_64). On older
CPUs, install ONNX Runtime from your package manager and build against the
system library instead:

```sh
sudo pacman -S onnxruntime-cpu
cargo build --release --no-default-features --features system-ort
```

If the library is not on the default search path, point at it with
`ORT_DYLIB_PATH=/full/path/to/libonnxruntime.so`.

Whisper Tiny English is built independently of that ONNX Runtime for the
generic x86_64 baseline: the build disables AVX, AVX2, AVX-512, FMA, F16C and
SSE4.2, so Whisper itself does not require those instruction sets. That makes
it the intended small engine on older x86_64 CPUs. The baseline build was
exercised on an AVX2-capable i7-6700HQ, not on a no-AVX2 machine. Moonshine
uses its own prebuilt ONNX Runtime; its CPU requirements come from that
upstream runtime and Dictate has not validated it on Sandy Bridge-era
hardware. The prebuilt Moonshine runtime is currently Linux-only; Whisper
builds on Linux, macOS and Windows. Whisper Whole mode is the simpler choice
on a slow CPU; Pauses mode adds a left-context decode per segment and
therefore costs more. Exact speed depends on the CPU, threads and clip
length, so Dictate makes no model-wide real-time guarantee. Use
`dictate transcribe --whisper x.wav` to measure a specific machine.

## Troubleshooting

If a model is missing, use the matching download command, such as
`dictate download --whisper` or `dictate download --moonshine`. A failed model
switch in a running daemon keeps its previous working selection. At startup,
Moonshine failures try the configured Whole/Pauses model instead; if that
fallback is also missing, startup fails until a usable model is downloaded.
A Whisper model with the wrong size is deleted and fetched again on the next
download.

If a Wayland shortcut is unavailable, check its status in Settings. Hyprland
requires both a running portal session and a compositor binding; choose a
preset or **Enable shortcut / apply again** to set it up. Conflicting bindings
are kept, and the previous config is backed up next to the user bindings file.
The portal lifecycle and desktop verification are documented in
[the Wayland shortcut notes](docs/wayland-shortcuts-2026-10-22.md).

Open Settings after unlocking the desktop. On the tested Hyprland system,
opening its renderer while locked could stall the daemon event loop; the tray
daemon runs normally with Settings closed.

Streaming diagnosis for `dictate daemon`: set `DICTATE_DEBUG_SEGMENTS=<dir>` to save every emitted segment (`<recording>-<N>.wav` plus its `<recording>-<N>-ctx.wav` context prefix) and the whole recording (`<recording>-full.wav`) as 16 kHz WAVs.

## License

Code: MIT (see LICENSE). Speech model: NVIDIA Parakeet TDT 0.6B v2,
CC-BY-4.0, downloaded at runtime by `dictate download` — not bundled. Fluid
Speech Mini by FluidVoice, CC BY 4.0, built on NVIDIA Parakeet TDT 0.6B v3
and Moondream Parakeet Ultra, downloaded at runtime by `dictate download
--fluid` — not bundled. Nemotron Streaming: NVIDIA Nemotron streaming 0.6B,
downloaded at runtime by `dictate download --live` — not bundled. Whisper
Tiny English (`ggml-tiny.en-q8_0.bin`) and whisper.cpp are MIT,
downloaded/built at runtime or build time — the model is not bundled. Moonshine Tiny Streaming
weights and the Moonshine v0.1.5 runtime are MIT, downloaded at runtime by
`dictate download --moonshine` — not bundled. See
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for exact pins and notices.

### GPU acceleration (Linux and Windows)

Linux x86_64 and aarch64 builds support Vulkan, alongside Windows Vulkan support.
macOS is unchanged. Linux and Windows releases include the Vulkan loader beside
the executable, so they start without a system Vulkan installation. Keep the
bundled libraries with the binary. The pinned loader takes precedence over the
system loader; it remains compatible with older GPU drivers. GPU acceleration
still needs a Vulkan ICD driver for your GPU. Without one, Whisper runs on the
CPU and reports the fallback reason. Source builds still need the Vulkan loader,
headers, `glslc`, and libclang (Ubuntu: `libvulkan-dev glslc libclang-dev`;
Arch: `vulkan-headers vulkan-icd-loader shaderc clang`).

`dictate transcribe --whisper file.wav` prints the actual Whisper device on stderr.
The daemon logs every load; Settings > General shows “Whisper last ran on” next
to Use GPU, and `dictate status` includes the device while Whisper is loaded.
Benchmark JSON includes `device`. If GPU initialization falls back to CPU, a
warning explains why; the daemon also sends one notification per run.

With several GPUs, Whisper uses the first discrete GPU (for example the NVIDIA
card in a hybrid laptop), else the integrated one. To choose a device yourself,
set ggml's `GGML_VK_VISIBLE_DEVICES` to its Vulkan index (e.g. `0`). On a
laptop with an Intel HD 530 and a GTX 960M, an 11 s clip took 1.8 s on the CPU,
0.8 s on the Intel GPU and 0.43 s on the NVIDIA GPU (the first GPU run also
compiles shaders and takes a few seconds longer).

Use `dictate config set gpu on|off` (default on), or override it for a process
with `DICTATE_GPU=0` / `DICTATE_GPU=1`. Changes apply at the next model load.
The bundled Vulkan loader satisfies a hard runtime dependency: whisper-rs-sys statically
links ggml backends; its dynamic backend mode requires shared ggml libraries
and a different build/packaging arrangement.

Windows ONNX inference also uses DirectML for compatible large encoders.
Parakeet's encoder uses it in Whole mode, while Fluid Speech Pro uses it in
Whole and Pauses; Fluid Speech Mini and Nemotron stay on CPU because their
graphs either do not support the provider or do not benefit from it. Tiny
per-token decoder/joint graphs stay on CPU to avoid a GPU round trip for every
token. DirectML selects the high-performance DX12 adapter and falls back to a
CPU reload/retry if inference fails on a particular driver. Whisper enables
Vulkan flash attention for Whole mode; short Pauses segments retain the faster
ordinary kernel path.

## HTTP API

`dictate serve` runs a headless, offline HTTP/1.1 transcription API (contract 1).
It never starts the dictation daemon or touches the microphone, tray, clipboard,
notifications, hotkeys or audio devices. Download models explicitly first:

```sh
dictate download --whisper
dictate config set model whisper
dictate serve                       # 127.0.0.1:7342
curl http://127.0.0.1:7342/v1/health
curl http://127.0.0.1:7342/v1/capabilities
curl -F file=@clip.wav -F language=en http://127.0.0.1:7342/v1/transcribe
curl -F file=@clip.wav -F segments=true -F model=whisper-tiny-en \
  http://127.0.0.1:7342/v1/transcribe
```

The configured default model determines readiness. Capabilities list stable model
IDs, installation status, disk/download sizes and limits. Use `model=avaznevis`
with `language=fa` for Persian. Auto uses the selected model's language. An
incompatible language returns 422/code 7. Shared Karaoke models use no extra
download space and report `device=karaoke` because Karaoke selects the device.
`languageProbability` is `null` because these single-language engines do not
expose a language detector. Segments, when requested, use audio segment bounds
rather than estimated word timestamps. Text is transcribed without translation
or summarization. Requests never download missing models.

The `vowelReference` field in capabilities lists the supported model IDs
(`avaznevis`, `tinyasr-persian`, `cohere-transcribe-2.0-nano-fa` and
`buzzasr-persian`). `vowelRuntimeInstalled` checks the local runtime paths.
It does not load the weights. With Persian vowels enabled, each Persian
model adds short vowels and medial sukun when supported by the audio.
To audit pronunciation, supply a space-separated list of marked words.
The reference never guides recognition or fills in missing marks.

```sh
curl -F file=@clip.wav -F model=avaznevis -F language=fa \
  -F 'vowelReference=مِتا اَپِل گَلَکْسی' http://127.0.0.1:7342/v1/transcribe
```

The optional `vowelReview` array contains a start time in seconds per segment
and a `review` with the acoustic model, confidence threshold, decoded phones
and `checks`. Occurrence times are relative to the segment. They can be
`null` when no audio span could be aligned to an untimed word. Checks compare
only the requested fatha, kasra, damma and sukun. `differences` and `unknown`
are zero-based letter positions. A `match` requires evidence for every
requested mark. A `mismatch` identifies a different sound. `uncertain`
means insufficient evidence. `not_found` means the spelling was absent
in that segment, including possible transcription errors. A check with
`alignment: "phones"` uses a full acoustic alignment when the recognizer
spelled a vowel differently (for example, میتا for مِتا). This never rewrites
the transcript to agree with the expected spelling. When `enabled`
is false, enable Persian vowels in Karaoke before assessing pronunciation.
The reference is limited to the configured maximum header size.

WAV (PCM/float, mono/stereo, resampled), MP3, FLAC, Ogg/Vorbis, AAC/M4A and
supported audio tracks in MP4/MKV/WebM are accepted. Opus is unsupported (415/code
4); browser clients should convert WebM/Opus to WAV before uploading.

An optional token file enables bearer authentication on every route except health.
The file is read once at startup, trimmed, and must not be empty. For example:

```sh
dictate serve --token-file "$HOME/.config/dictate/http-token"
curl -H "Authorization: Bearer $TOKEN" http://127.0.0.1:7342/v1/capabilities
curl -H "Authorization: Bearer $TOKEN" -F file=@clip.wav -F language=en \
  http://127.0.0.1:7342/v1/transcribe
```

Without a token **anything that can reach the port can use it**. Prefer localhost
or a trusted network such as Tailscale; use TLS termination for untrusted networks.
A same-machine Docker client needs the service listening on `0.0.0.0` or the
bridge address (`dictate serve --listen 0.0.0.0:7342`), plus a host firewall rule
such as `sudo ufw allow from 172.16.0.0/12 to any port 7342 proto tcp`.

All flags are persisted `server.*` settings; use `dictate config set
server.max_upload_bytes 52428800` or override for one run with
`--max-upload-bytes 52428800`. `dictate serve --help` lists flags; `dictate config
list` lists values. Dotted keys are stored in Dictate's small TOML config format.

You can also start, stop, and configure the HTTP server directly from the
desktop app's **Settings → HTTP server** section (or start/stop it from the
tray menu). Set `server.enabled` (`true`) to start the HTTP server automatically
whenever the desktop app launches.

| Setting / flag (underscores become hyphens) | Default |
|---|---|
| `enabled` (desktop app auto-start) | `false` |
| `listen` | `127.0.0.1:7342` |
| `token_file` | empty (auth disabled) |
| `max_concurrency` / `max_queue` / `max_handlers` | 1 / 4 / 16 |
| `linger_drain_bytes` / `--linger-drain-bytes` | 1048576 (positive integer) |
| `linger_secs` / `--linger-secs` | 2 (positive seconds, at most u32::MAX) |
| `max_lingering_rejections` / `--max-lingering-rejections` | 4 (positive integer) |
| `read_timeout_secs` / `max_header_bytes` | 60 / 16384 |
| `max_upload_bytes` / `max_body_bytes` | 52428800 / 52559872 |
| `max_duration_secs` | 600 |
| `idle_unload_secs` | 1200 (20 minutes; 0 never unloads) |
| `accept_poll_ms` / `retry_after_secs` | 10 / 1 |

Workers keep models warm until idle unload. At capacity the server immediately
returns 429 with `Retry-After`. Intake has an absolute read deadline and bounded
handlers so stalled uploads cannot block accepting other clients. Each connection
serves one request and closes; bodies require Content-Length (no chunked upload).
SIGINT/SIGTERM stop accepting and drain accepted worker jobs.

Every error is JSON: `{"contract":1,"error":{"code":3,"kind":"model_missing",
"message":"…run dictate download…"}}`. Messages are safe for users; logs omit
request audio, transcripts and bearer tokens.

| HTTP | Code | Meaning |
|---|---|---|
| 400 | 2 | Invalid multipart, unknown/duplicate part, model or value, missing Content-Length |
| 401 | null | Bearer token missing/wrong (`WWW-Authenticate: Bearer`) |
| 404 / 405 | null | Unknown route / wrong method |
| 413 | 5 | Body, upload or audio duration exceeds limit |
| 415 | 4 | Unsupported request type or Opus codec |
| 422 | 4 | Empty, silent or unreadable audio |
| 422 | 7 | Language unsupported by model |
| 429 | null | Busy; retry after the header's seconds |
| 500 | 6 | Processing failed; check service logs |
| 503 | 3 / null | Model missing (download command included) / shutting down |

Linux user service: copy `packaging/linux/dictate-serve.service` to
`~/.config/systemd/user/`, adjust `ExecStart` if needed, then run
`systemctl --user daemon-reload && systemctl --user enable --now dictate-serve`.
Configure settings/token before starting; inspect with
`journalctl --user -u dictate-serve`.

Early HTTP rejections send the full response and FIN, then discard incoming bytes
until EOF, `server.linger_drain_bytes`, or `server.linger_secs`. Overflow
rejections run outside the accept loop, bounded by `server.max_lingering_rejections`.
If both handler and rejection capacity are exhausted, new sockets are closed
without a response and a warning is logged. Fully consumed requests close immediately.
