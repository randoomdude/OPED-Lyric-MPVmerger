from __future__ import annotations

import json
import math
import os
import re
import subprocess
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit
from urllib.request import Request, urlopen

from .state import Problem, executable
from .lifetime import own_process


def key(text):
    return "".join(c for c in unicodedata.normalize("NFKC", str(text)).casefold() if c.isalnum())


def remote(source):
    return str(source).lower().startswith(("http://", "https://"))


def source_path(source):
    if remote(source):
        return source
    path = Path(source)
    if not path.is_file():
        raise Problem("Open a local episode file or its playable HTTP(S) stream URL.")
    return str(path.resolve())


def episode_name(name):
    name = unicodedata.normalize("NFKC", name)
    name = re.sub(r"\.(mkv|mp4|webm|avi|mov|m4v|ts)$", "", name, flags=re.I)
    name = re.sub(r"^(?:\s*\[[^\]]+\]\s*)+", "", name)
    for pattern in (r"^(.+?)[ ._-]+S(\d{1,2})E(\d{1,4})(?!\d)",
                    r"^(.+?)\s+-\s+(\d{1,4})(?:v\d+)?(?=\s|\[|\(|$)",
                    r"^(.+?)[ _]+(\d{1,3})(?:v\d+)?(?=\s*(?:\[|\(|$))"):
        match = re.match(pattern, name, re.I)
        if match:
            show = match[1].strip(" ._-").replace("_", " ")
            if len(match.groups()) == 3:
                show = show.replace(".", " ")
                if int(match[2]) > 1:
                    show += " Season " + str(int(match[2]))
            return show, int(match.groups()[-1])
    return "", 0


def stremio_stream_id(source):
    url = urlsplit(source)
    if url.scheme not in ("http", "https") or url.hostname not in ("127.0.0.1", "localhost"):
        return None
    if re.fullmatch(r"/[0-9a-fA-F]{40}/\d+", url.path):
        return url.path.lower()
    return None


def stremio_stream_name(source):
    if not stremio_stream_id(source):
        return ""
    url = urlsplit(source)
    try:
        with urlopen(f"{url.scheme}://{url.netloc}{url.path}/stats.json", timeout=1.5) as resp:
            data = json.loads(resp.read(262144))
        name = data.get("streamName")
        return Path(name).name if isinstance(name, str) and name.strip() else ""
    except (OSError, ValueError):
        return ""


def loopback_header_name(source):
    """Read Content-Disposition filename from loopback stream servers (e.g. Seanime / Stremio)."""
    url = urlsplit(source)
    if url.scheme not in ("http", "https") or url.hostname not in ("127.0.0.1", "localhost"):
        return ""
    try:
        req = Request(source, method="HEAD", headers={"User-Agent": "Lyric-MPVmerger/0.1"})
        with urlopen(req, timeout=1.5) as resp:
            cd = resp.headers.get("Content-Disposition") or ""
    except (OSError, ValueError):
        return ""
    m = re.search(r"filename\*\s*=\s*(?:UTF-8''|utf-8'')([^;]+)", cd)
    if m:
        return Path(unquote(m[1].strip().strip('"'))).name
    m = re.search(r'filename\s*=\s*"([^"]+)"|filename\s*=\s*([^;]+)', cd)
    if m:
        return Path(unquote((m[1] or m[2]).strip())).name
    return ""


def identify(source, title):
    names = []
    if remote(source):
        url = urlsplit(source)
        names.append(Path(unquote(url.path)).name)
        args = parse_qs(url.query)
        names.extend(Path(v).name for field in ("filename", "file", "name", "title") for v in args.get(field, []) if len(v) <= 320)
    else:
        names.append(Path(source).name)
    for item in [*names, title or ""]:
        show, episode = episode_name(item)
        if show:
            return show, episode
    if remote(source):
        for probe in (stremio_stream_name, loopback_header_name):
            name = probe(source)
            if name:
                show, episode = episode_name(name)
                if show:
                    return show, episode
    return "", 0


def sec(value):
    try:
        number = float(value)
        return number if math.isfinite(number) and number >= 0 else 0.0
    except (TypeError, ValueError):
        return 0.0


def hidden():
    return subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def proc(args, timeout=45, input_bytes=None):
    with subprocess.Popen(args, stdin=subprocess.PIPE if input_bytes is not None else subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=hidden()) as p:
        own_process(p)
        try:
            stdout, _ = p.communicate(input_bytes, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            p.kill()
            p.communicate()
            raise Problem(f"{Path(args[0]).stem} timed out reading this media.") from exc
        if p.returncode:
            raise Problem(f"{Path(args[0]).stem} could not read the requested track or time range.")
        return stdout


def input_options(source, *, read_timeout=8):
    return ["-rw_timeout", str(read_timeout * 1_000_000), "-protocol_whitelist", "http,https,tcp,tls,crypto"] if remote(source) else []


@dataclass
class Media:
    path: str
    duration: float
    audio: str
    captions: list[int]
    chapters: dict
    seekable: bool = True


def chapter_windows(raw, duration):
    explicit = {}
    fallback = {}
    for idx, chapter in enumerate(raw):
        title = chapter.get("title") or (chapter.get("tags") or {}).get("title", "")
        match = re.fullmatch(r"\s*(?:\d+\s*[-.:]\s*)?(op(?:ening)?|ed|ending|オープニング|エンディング)"
                             r"(?:\s*(?:\d+|theme|credits|テーマ))?(?:\s*[-:–]\s*.+)?\s*", title, re.I)
        target = explicit
        if match:
            kind = "OP" if match[1].lower().startswith(("op", "オ")) else "ED"
        else:
            fb_match = re.fullmatch(
                r"\s*(?:\d+\s*[-.:]\s*)?(intro(?:duction)?|outro|(?:end\s+|closing\s+)?credits|closing)"
                r"(?:\s*(?:\d+|theme))?(?:\s*[-:–]\s*.+)?\s*",
                title, re.I,
            )
            if not fb_match:
                continue
            target = fallback
            kind = "OP" if fb_match[1].lower().startswith("intro") else "ED"
        start = sec(chapter.get("time", chapter.get("start_time")))
        next_ch = raw[idx + 1] if idx + 1 < len(raw) else {}
        end = sec(chapter.get("end_time", next_ch.get("time", next_ch.get("start_time", duration))))
        if 8 <= end - start <= 240 and (not duration or end <= duration + 1):
            target.setdefault(kind, (start, end))
    result = dict(fallback)
    result.update(explicit)
    return result


def inspect(source, settings, hint=None):
    source = source_path(source)
    hint = hint or {}
    if "tracks" in hint:
        tracks = hint["tracks"]
        duration = sec(hint.get("duration"))
        chapters = hint.get("chapters") or []
    else:
        info = json.loads(proc([executable("ffprobe", settings), "-v", "error", *input_options(source),
                                "-show_format", "-show_chapters", "-show_streams", "-of", "json", source], 18))
        chapters = info.get("chapters", [])
        duration = sec(info.get("format", {}).get("duration"))
        tracks = [dict(type=t["codec_type"], index=t["index"], codec=t.get("codec_name"),
                       lang=t.get("tags", {}).get("language", ""), title=t.get("tags", {}).get("title", ""),
                       selected=t.get("disposition", {}).get("default")) for t in info.get("streams", [])]
    tracks = [t for t in tracks if isinstance(t.get("index"), int) and t["index"] >= 0 and not t.get("external")]
    audio = [t for t in tracks if t.get("type") == "audio"]
    def preference(t):
        return (not re.search("commentary|解説", t.get("title") or "", re.I),
                t.get("lang") in ("ja", "jpn"), bool(t.get("selected")))
    best = max(audio, key=preference) if audio else None
    captions = [t["index"] for t in tracks if t.get("type") in ("sub", "subtitle")
                and t.get("lang") in ("ja", "jpn") and t.get("codec") in ("ass", "ssa", "srt", "subrip", "webvtt", "mov_text")]
    return Media(source, duration, f"0:{best['index']}" if best else "0:a:0", captions,
                 chapter_windows(chapters, duration), bool(hint.get("seekable", True)))


def extract(media, settings, start, length, rate):
    if not math.isfinite(start + length) or start < 0 or not 0 < length <= 3600:
        raise Problem("Audio extraction needs a bounded time window.")
    # A local torrent server may need to fetch pieces before satisfying a seek.
    loopback = remote(media.path) and urlsplit(media.path).hostname in ("127.0.0.1", "localhost", "::1")
    timeout = max(22, min(110, length / 12 + 15))
    if loopback:
        timeout = max(60, timeout)
    args = [executable("ffmpeg", settings), "-nostdin", "-v", "error", *input_options(media.path, read_timeout=30 if loopback else 8),
            "-ss", f"{start:.3f}", "-i", media.path, "-map", media.audio, "-t", f"{length:.3f}",
            "-vn", "-sn", "-dn", "-ac", "1", "-ar", str(rate), "-f", "s16le", "pipe:1"]
    return proc(args, timeout)


def search_ranges(media):
    if media.duration and media.duration <= 3600 and not remote(media.path):
        return [(0, media.duration)]
    if not media.seekable or not media.duration:
        return [(0, min(media.duration or 240, 240))]
    ranges = [(0, min(media.duration, 330)), (max(0, media.duration - 300), media.duration)]
    ranges.extend((max(0, a - 12), min(media.duration, b + 12)) for a, b in media.chapters.values())
    combined = []
    for start, end in sorted(ranges):
        if combined and start <= combined[-1][1]:
            combined[-1] = (combined[-1][0], max(combined[-1][1], end))
        else:
            combined.append((start, end))
    return [(a, b - a) for a, b in combined]
