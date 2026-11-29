from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import time
from pathlib import Path


ROOT = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]


class Problem(ValueError):
    """An actionable media, configuration or provider error."""


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        temporary.write_bytes(data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def config(path=None):
    defaults = dict(online=True, providers=["liriqo", "lrclib"], alignment="auto",
                    whisper_model="medium", furigana=True, karaoke=True,
                    japanese=True, japanese_font_size=40,
                    english=True, english_position="bottom", english_font_size=38,
                    osd_notifications=True,
                    inference_device="auto", inference_precision="auto",
                    daemon_idle_seconds=300, preload_model=True,
                    translator="google", translator_url="", translator_model="", translator_api_key="",
                    mpv="", ffmpeg="", ffprobe="", python="", series={})
    config_path = Path(path or os.environ.get("LYRIC_MPVMERGER_CONFIG") or ROOT / "config.json")
    if path or os.environ.get("LYRIC_MPVMERGER_CONFIG") or config_path.exists():
        with config_path.open(encoding="utf-8-sig") as f:
            custom = json.load(f)
        if not isinstance(custom, dict) or custom.keys() - defaults.keys():
            raise Problem("Unknown configuration field or invalid JSON object.")
        for key, value in custom.items():
            if type(value) is not type(defaults[key]):
                raise Problem(f"Invalid configuration value for {key}.")
        defaults.update(custom)
    if defaults["alignment"] not in ("auto", "cached-whisper", "captions-only"):
        raise Problem("alignment must be auto, cached-whisper or captions-only.")
    if not all(p in ("liriqo", "lrclib") for p in defaults["providers"]):
        raise Problem("Supported lyric providers are liriqo and lrclib.")
    if defaults["whisper_model"] not in ("tiny", "base", "small", "medium", "large-v2", "large-v3", "turbo"):
        raise Problem("Choose a supported multilingual Whisper model.")
    if defaults["english_position"] not in ("bottom", "top"):
        raise Problem("english_position must be bottom or top.")
    if not 12 <= defaults["japanese_font_size"] <= 96:
        raise Problem("japanese_font_size must be between 12 and 96.")
    if not 12 <= defaults["english_font_size"] <= 96:
        raise Problem("english_font_size must be between 12 and 96.")
    if defaults["inference_device"] not in ("auto", "gpu", "cpu"):
        raise Problem("inference_device must be auto, gpu or cpu.")
    if defaults["inference_precision"] not in ("auto", "fp16", "fp32", "int8"):
        raise Problem("inference_precision must be auto, fp16, fp32 or int8.")
    if not 0 <= defaults["daemon_idle_seconds"] <= 86400:
        raise Problem("daemon_idle_seconds must be between 0 and 86400.")
    if defaults["translator"] not in ("google", "llm", "lmstudio"):
        raise Problem("translator must be google, llm or lmstudio.")
    return defaults


def executable(name: str, settings: dict) -> str:
    if settings.get(name):
        path = shutil.which(settings[name]) or settings[name]
        if Path(path).is_file():
            return str(Path(path).resolve())
        raise Problem(f"Check the {name} path in config.json.")
    local = Path(os.environ.get("LOCALAPPDATA", "."))
    programs = local / "Programs"
    stremio = programs / "Stremio Kai"
    choices = [ROOT / "bin" / (name + (".exe" if os.name == "nt" else "")), shutil.which(name)]
    if os.name == "nt":
        choices += {
            "mpv": [Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "mpv/mpv.exe",
                    stremio / "portable_config/mpv/mpv.exe",
                    local / "Microsoft/WinGet/Links/mpv.exe"],
            "ffprobe": [Path("C:/ffmpeg/bin/ffprobe.exe"), stremio / "ffprobe.exe",
                        local / "Migaku/MigakuShared/ffprobe.exe"],
            "ffmpeg": [Path("C:/ffmpeg/bin/ffmpeg.exe"), stremio / "ffmpeg.exe"],
        }.get(name, [])
    for choice in choices:
        if choice and Path(choice).is_file():
            return str(Path(choice).resolve())
    raise Problem(f"Set the {name} executable in config.json or put it on PATH.")


def worker_python(settings, folder):
    private = Path(folder) / "runtime" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if settings["python"]:
        return executable("python", settings)
    if private.is_file():
        return str(private)
    return shutil.which("python") or (sys.executable if not getattr(sys, "frozen", False) else None)


class Store:
    def __init__(self, folder=None):
        default = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local/share") / "Lyric-MPVmerger"
        self.folder = Path(folder or os.environ.get("LYRIC_MPVMERGER_HOME") or default).resolve()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.folder / "library.sqlite3", timeout=15)
        self.db.row_factory = sqlite3.Row
        for attempt in range(10):
            try:
                self.db.execute("PRAGMA journal_mode=WAL")
                break
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc) or attempt == 9:
                    raise
                time.sleep(.05 * (attempt + 1))
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS cache(key TEXT PRIMARY KEY, expires REAL, value TEXT);
            CREATE INDEX IF NOT EXISTS cache_expiry ON cache(expires);
            CREATE TABLE IF NOT EXISTS themes(
                key TEXT PRIMARY KEY, series TEXT, slot TEXT, title TEXT, origin TEXT,
                length REAL, signature BLOB, script TEXT
            );
            CREATE INDEX IF NOT EXISTS theme_series ON themes(series,slot);
        """)
        with self.db:
            self.db.execute("DELETE FROM cache WHERE expires<=?", (time.time(),))

    def get(self, key):
        row = self.db.execute("SELECT value FROM cache WHERE key=? AND expires>?", (key, time.time())).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key, value, seconds=7 * 86400):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO cache VALUES(?,?,?)",
                            (key, time.time() + seconds, json.dumps(value, ensure_ascii=False)))

    def add_theme(self, key, series, slot, title, origin, length, signature, script):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO themes VALUES(?,?,?,?,?,?,?,?)",
                            (key, series, slot, title, origin, length, signature, script))

    def tracks(self, series):
        return self.db.execute("SELECT * FROM themes WHERE series=? ORDER BY key", (series,)).fetchall()

    def write_ass(self, content):
        data = content.encode("utf-8-sig")
        path = self.folder / "tracks" / (digest(data) + ".ass")
        if not path.is_file():
            atomic_write(path, data)
        return str(path)
