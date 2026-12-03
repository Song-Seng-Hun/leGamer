# Game folders and ROM-safe names

Tray → **저장 폴더** selects automatic executable naming, a session-only manual
name, or one of up to8 recent names. `--game-name "포켓몬 에메랄드"` supplies the
initial manual choice. The dialog previews the actual sanitized folder component.
Korean/jamo and other Unicode letters/numbers are retained; unsafe punctuation,
control characters and spaces become separators. Existing executable basename and
lowercase English handling is retained. Names are NFC-normalized, limited to64
characters and Windows device names receive a stable `_game` suffix.

Resolution at recording start:

1. --no-auto-game-dir: use the output root directly (folder submenu disabled).
2. Current tray session's manual name, if any.
3. Explicit saved alias for the detected sanitized executable key.
4. Automatic executable name; monitor_capture/unknown_game when unavailable.

Folder changes during recording affect the **next recording start**; they do not
move a live segment. The tooltip shows the actual current folder and any pending
next-folder change, including returning from manual to automatic naming. No old
recordings or directories are renamed/moved. Existing schema/config checks still
refuse incompatible datasets; choose a fresh folder instead of editing metadata.

## Emulators and ROMs

**Entering a game name never automatically remembers its executable.** RetroArch,
mGBA, Dolphin and similar apps can run different games under the same executable.
Use recent names to switch ROM folders in one click, then stop/start recording.

The dialog's **이 exe에 항상 기억** checkbox is always unchecked when opened.
It is enabled only with a known selected/last-detected executable key and a
nonempty game name. The target key is shown in the dialog. Checking it is an
explicit opt-in and may mix ROMs if the emulator changes games: keep it off for
that workflow. Manual names always override even a saved executable alias.
Saved aliases can be removed from **저장된 exe 별명 지우기**.

Preferences keep version1 and old files load with empty recent names/aliases.
Only recent names and explicitly chosen aliases are persisted. The current
manual override is never saved; restarting the tray returns to automatic mode
unless --game-name was explicitly supplied again. Recent entries do not activate
themselves. A known executable may remain as the last detected context after stop;
this is displayed for explicit opt-in, never automatically associated with a ROM.

## Ownership and verification

GUI requests are sent to the existing single I/O worker via set_game_name and
set_exe_aliases commands; alias dictionaries are copied. Snapshot fields include
requested override, actual active folder and detected executable key. The manual
folder does not change when a background executable alias changes mid-recording.
Sanitized names are idempotent; resolve_game_folder retains its resolved-parent
containment check, including existing filesystem links.

CPU/offscreen tests cover Unicode/device/path cases, storage priority, live-vs-next
folder behavior, old preferences/recents/explicit aliases, menu clicks and the
unchecked dialog. Real Windows desktop popup entry and switching live emulator
ROMs remain unverified. No OS input injection, GPU run, H-nets/checkpoint change
or automatic exe-learning was added. Restart an already-running tray to load the
updated code.
