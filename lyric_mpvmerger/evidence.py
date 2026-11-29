import json
import os
import re
from pathlib import Path

from .media import executable, extract, input_options, proc
from .state import ROOT, Problem, digest, worker_python


def caption_tokens(media, settings, start, duration):
    result = []
    for idx in media.captions[:3]:
        # Seeking before the input rebases decoded subtitle events to the same clip clock as the audio.
        args = [executable("ffmpeg", settings), "-v", "error", "-nostdin", *input_options(media.path),
                "-ss", f"{start:.3f}", "-i", media.path, "-t", f"{duration:.3f}",
                "-map", f"0:{idx}", "-f", "srt", "pipe:1"]
        try:
            text = proc(args, 22).decode("utf-8-sig")
        except (Problem, UnicodeError):
            continue
        tokens = []
        for block in re.split(r"\r?\n\s*\r?\n", text.strip()):
            m = re.search(r"(\d+):(\d\d):(\d\d),(\d{3})\s*-->\s*(\d+):(\d\d):(\d\d),(\d{3})[^\n]*\n(.*)", block, re.S)
            if not m:
                continue
            def time(fields):
                h, minute, s, ms = map(int, fields)
                return h * 3600 + minute * 60 + s + ms / 1000
            a, b = time(m.groups()[:4]), time(m.groups()[4:8])
            words = re.sub(r"<[^>]+>|\{[^}]*\}", "", m[9]).strip()
            if words and b > a and a >= 0 and a < duration:
                tokens.append(dict(start=a, end=min(duration, b), text=words))
        if tokens:
            result.append(("Japanese captions", tokens))
    return result


def whisper_tokens(media, settings, store, start, duration, audio_key):
    model = settings["whisper_model"]
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    weights = base / "whisper" / (model + ".pt")
    cached_key = "whisper-words-v1:" + digest(f"{audio_key}|{model}".encode())
    cached = store.get(cached_key)
    if cached is not None:
        return cached
    if not weights.is_file():
        raise Problem(f"Whisper {model} is not cached. Set whisper_model to an installed model or supply timed captions.")
    python = worker_python(settings, store.folder)
    if not python:
        raise Problem("Set python in config.json to the interpreter with openai-whisper installed.")
    clip = extract(media, settings, start, duration, 16000)
    try:
        result = json.loads(proc([python, "-X", "utf8", str(ROOT / "lyric_mpvmerger/asr_worker.py"), str(weights)], 210, clip))
    except (OSError, Problem, ValueError) as exc:
        raise Problem(f"Whisper {model} did not finish. Check the Python interpreter and its openai-whisper installation.") from exc
    if result:
        store.put(cached_key, result, 90 * 86400)
    return result
