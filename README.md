# Lyric-MPVmerger for mpv

All-in-one realtime anime OP/ED lyric alignment and subtitle overlay engine for **mpv**, including apps that launch or embed mpv such as **Stremio** and **Seanime**.

Lyric-MPVmerger detects opening and ending themes in the background while playback continues, aligns Japanese lyrics with word-level karaoke timing and automatic furigana, optionally translates them to English, and loads them onto mpv's secondary subtitle track without disturbing your primary dialogue or signs track.

<p align="center">
  <img src="demo.webp" alt="Lyric-MPVmerger in action: OP lyrics time-aligned and overlaid during mpv playback" width="640">
</p>

## Quick start (Windows)

Download and extract the latest **Lyric-MPVmerger** Windows release archive, keeping the extracted folder together:

1. **Direct launch:** Open **Lyric-MPVmerger.exe** and pick a local episode (or drag a video file onto the executable). For HTTP/torrent streams, paste the playable URL into **Stream URL** (and enter the series title / episode number if the URL only contains an opaque ID).

##

<br>

<img width="1909" height="1105" alt="image" src="https://github.com/user-attachments/assets/4b971be2-ea93-40be-abe1-2e93bd592aa4" />

##
<br>

2. **Automatic mpv / Stremio / Seanime integration:** Keep the extracted folder in a permanent location and install the mpv Lua script once:
```powershell
.\Lyric-MPVmerger.exe install-mpv
```

For an mpv portable profile (such as Stremio or Seanime's bundled mpv `portable_config`), pass `--directory`:

```powershell
.\Lyric-MPVmerger.exe install-mpv --directory "C:\path\to\portable_config"
```

To uninstall, delete the two files printed by `install-mpv` (`scripts/lyric_mpvmerger.lua` and `script-opts/lyric_mpvmerger.conf`).

## Keyboard shortcuts while watching

| Shortcut | Action |
| --- | --- |
| **Ctrl+Alt+K** | Cycle display mode (`JP + EN` → `Japanese only` → `English only` → `Off`) |
| **Ctrl+Alt+L** | Show opening and ending lookup status |
| **Ctrl+Alt+J** | Open the local HTML timing review for the current theme |
| **Ctrl+Alt+R** | Retry lookup once more of a stream has buffered |
| **Alt+V** | Toggle mpv's secondary subtitle visibility |

Lyrics attach to mpv's `secondary-sid` slot so existing dialogue and signs stay on the primary track. If you manually choose a different secondary subtitle track, Lyric-MPVmerger respects your selection and leaves the generated tracks available in the subtitle menu.

## Configuration (`config.json`)

| Key | Default | Description |
| --- | --- | --- |
| `japanese` / `english` | `true` / `true` | Toggle Japanese karaoke + furigana (top) and English translation (bottom). |
| `japanese_font_size` / `english_font_size` | `40` / `38` | Subtitle font sizes (`12`–`96`). |
| `english_position` | `"bottom"` | `"bottom"` or `"top"` (below Japanese). |
| `furigana` / `karaoke` | `true` / `true` | Render morphological furigana (kanji-only, acoustically disambiguated) and `\kf` karaoke sweeps. |
| `osd_notifications` | `true` | Show mpv OSD notifications when tracks finish loading. |
| `translator` | `"google"` | `"google"` (free, cached in SQLite), `"lmstudio"` (local OpenAI-compatible server), or `"llm"` (custom `translator_url`, `translator_model`, `translator_api_key`). |
| `inference_device` | `"auto"` | `"auto"`, `"gpu"` (DirectML / CUDA), or `"cpu"`. |
| `inference_precision` | `"auto"` | `"auto"` (`fp16` on GPU, `int8`/`fp32` on CPU), `"fp16"`, `"fp32"`, or `"int8"`. |
| `daemon_idle_seconds` | `300` | Automatically unload ONNX model weights after idle timeout (`0` keeps loaded). |
| `preload_model` | `true` | Warm up the shared local inference daemon in the background when mpv starts. |
| `mpv` / `ffmpeg` / `ffprobe` / `python` | `""` | Optional explicit executable paths if not on `PATH`. |
| `series` | `{...}` | Optional per-series `mal_id` and `uta_net_id` song overrides. |

## Translation during playback

To use LM Studio, load a model, start the local API server, and edit these values in `config.json`. Use the model identifier exposed by your server.

```json
{
  "translator": "lmstudio",
  "translator_url": "http://127.0.0.1:1234/v1/chat/completions",
  "translator_model": "your-loaded-model-id",
  "translator_api_key": ""
}
```

For another OpenAI-compatible provider, set `translator` to `llm` and use its full chat completions URL, model ID, and API key if required. Keep your API key in your local configuration.

The bundled mpv script shows cached or Google-translated lyrics first, then requests model refinements after looking for both themes. If the model request fails, the preview remains available and a later retry can still request the refinement. Press **Ctrl+Alt+R** to retry after changing settings. With `"online": false`, loopback models can still translate available lyrics, while online lyric lookup and Google Translate are disabled.

Player integrations can set `progressive: true` on single-slot `resolve` requests and show the tracks as they arrive. When the response includes a `refinement` token, repeat the same request with that token in the `refinement` field after both preview requests finish. Tokens expire after one hour and are scoped to the source, session, and slot. A returned ASS file with a different path replaces the previous track for that slot. CLI exports wait for translation to finish.

## How it works

- **Theme detection:** Identifies the series from filenames, loopback stream headers (`Content-Disposition` / Stremio `stats.json`), or manual overrides; looks up OP/ED metadata and compares audio fingerprints against the episode, with labeled chapter and [AniSkip](https://github.com/aniskip/aniskip-api) support.
- **Early endings:** If a seekable stream’s initial ED fingerprint search misses, the resolver can scan up to the final eight minutes before falling back to chapter timing. This helps when the labeled Credits chapter comes after the song.
- **Lyric sources:** Searches [LiriQo](https://github.com/AlFarrizi-Studio/LiriQo), [LRCLIB](https://lrclib.net/docs), and Uta-Net using alternate titles and artist credits where available. A configured Uta-Net song ID can point directly to an entry.
- **Acoustic alignment & furigana:** Uses embedded Japanese captions, the local [Japanese karaoke forced-alignment model](https://huggingface.co/NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn) (via native ONNX Runtime DirectML GPU/CPU daemon or legacy PyTorch worker), or locally cached Whisper weights. Furigana combines morphological analysis (`fugashi` + `unidic-lite` with okurigana stripping), preserved explicit `<ruby>`/`漢字(かな)` annotations, Wav2Vec2 CTC acoustic reading disambiguation (e.g., `明日` `あした` vs `あす`, `行く` `いく` vs `ゆく`), and optional LLM gikun refinement when `translator` is set to `lmstudio`/`llm`.
- **Persistent inference daemon:** A shared loopback daemon keeps ONNX model weights resident across OP/ED lookups, episode changes, and multiple mpv windows without duplicating VRAM, then unloads cleanly when idle.

> **Note:** Automatically generated tracks are drafts. Open the timing review (**Ctrl+Alt+J**) to inspect episode-time placements, unmatched vocal spans, and unplaced full-song lines.

## Singing alignment model setup

Run `doctor` to inspect detected `mpv`/`ffmpeg`/`ffprobe` binaries, ONNX execution providers, cached model files, and daemon status:

```powershell
.\Lyric-MPVmerger.exe doctor
```

### Native ONNX Runtime (recommended, bundled in the Windows release)

Place `vocab.json` alongside `model_fp16.onnx` (recommended for DirectML/CUDA GPUs), `model_fp32.onnx`, or `model_int8.onnx` in either:
- `<app-folder>\models\2ab2b5f46539ee284703c281f286b01d2410ee12\` (portable), or
- `%LOCALAPPDATA%\Lyric-MPVmerger\models\2ab2b5f46539ee284703c281f286b01d2410ee12\`

You can also point `LYRIC_MPVMERGER_MODEL_HOME` to a shared model directory.

### Standard PyTorch model download

To download and checksum-verify the upstream `model.safetensors` (~1.26 GB, licensed [CC BY-NC-SA 4.0](https://huggingface.co/NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn)) and configure a private PyTorch fallback runtime:

```powershell
py -3.11 -m venv "$env:LOCALAPPDATA\Lyric-MPVmerger\runtime"
& "$env:LOCALAPPDATA\Lyric-MPVmerger\runtime\Scripts\python.exe" -m pip install torch==2.11.0 transformers==5.2.0 safetensors
.\Lyric-MPVmerger.exe setup-model
```

Data, SQLite cache, timing reports, and generated tracks are stored under `%LOCALAPPDATA%\Lyric-MPVmerger` (or `~/.local/share/Lyric-MPVmerger` on Linux/macOS). Pass `--offline` to disable all provider and reference downloads.

## Custom lyrics, reviewed edits, and sidecars

Generate tracks offline from your own UTF-8 `.txt` or `.lrc` file:

```powershell
.\Lyric-MPVmerger.exe --offline generate ".\Show - 08.mkv" --slot OP --lyrics ".\opening.txt" --start 1:35 --end 3:05 --out-dir ".\review"
```

Enroll a hand-reviewed **episode-absolute** ASS file into the reusable fingerprint library so future episodes using the same recording apply it automatically:

```powershell
.\Lyric-MPVmerger.exe learn ".\Show - 08.mkv" --slot OP --start 1:35 --end 3:05 --ass ".\reviewed.oped.ass" --title "Opening 1"
```

- Merger exports using styles prefixed with `OPED_` are detected automatically. For other ASS editors, repeat `--style` for lyric/ruby styles or pass `--lyrics-only`.
- For a single episode without enrolling it in the library, place `Show - 08.lyric-mpvmerger.ass` (or `.oped.ass`, `.op.ass`, `.ed.ass`) beside `Show - 08.mkv`.

## CLI & local HTTP API

```powershell
.\Lyric-MPVmerger.exe generate ".\Show - 08.mkv" --slot OP --out-dir ".\review"
.\Lyric-MPVmerger.exe search --title "Ghost Sequence" --artist "East Of Eden"
.\Lyric-MPVmerger.exe warmup
.\Lyric-MPVmerger.exe daemon-status
.\Lyric-MPVmerger.exe daemon-stop
.\Lyric-MPVmerger.exe serve --port 8765
```

`serve` binds to `127.0.0.1` and prints a bearer token (`LYRIC_MPVMERGER_TOKEN` overrides it):
- `GET /health` — readiness check
- `POST /v1/resolve` — body: `{"path": "...", "series": "", "episode": 0, "mal_id": null, "slot": null}`
- `POST /v1/search` — body: `{"title": "...", "artist": ""}`

Both `POST` endpoints require `Authorization: Bearer <token>`.

## Building from source (Windows)

In a Python 3.11 virtual environment:

```powershell
python -m pip install -r requirements.txt pyinstaller
##
<br>
<img width="1909" height="1105" alt="image" src="https://github.com/user-attachments/assets/f95d103e-e0f9-45e7-b3d1-ef642259b503" />
python -m unittest discover -s tests -v
python build_windows.py
```

The standalone Windows folder (including editable sources and bundled third-party license notices in `licenses/`) is written to `dist\Lyric-MPVmerger`.
##
<br>
<img width="1909" height="1105" alt="image" src="https://github.com/user-attachments/assets/f95d103e-e0f9-45e7-b3d1-ef642259b503" />
