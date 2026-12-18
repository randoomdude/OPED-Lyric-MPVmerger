from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from .readings import INLINE_RUBY_RE, KANJI_RE, _pykakasi, analyze_line, reading_text
from .state import Problem


def stamp(seconds):
    cs = max(0, round(seconds * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02}:{cs // 100 % 60:02}.{cs % 100:02}"


def seconds(value):
    h, m, s = value.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def shift_script(script, shift=0, bounds=None, styles=None):
    """Keep the ASS canvas, styles, event positions, layering and karaoke tags intact."""
    out = []
    events = False
    fields = []
    count = 0
    for line in script.splitlines():
        if line.startswith("["):
            events = line.strip().casefold() == "[events]"
        kind, _, body = line.partition(":")
        if events and kind.casefold() == "format":
            fields = [f.strip().casefold() for f in body.split(",")]
            if not all(f in fields for f in ("start", "end", "style")) or fields[-1] != "text":
                raise Problem("Unsupported ASS event format.")
        if events and kind.casefold() == "comment":
            continue
        if events and kind.casefold() == "dialogue":
            values = body.lstrip().split(",", len(fields) - 1)
            if not fields or len(values) != len(fields):
                raise Problem("Malformed ASS dialogue.")
            a, b, style = (fields.index(x) for x in ("start", "end", "style"))
            name = values[style].strip()
            if (styles == "merger" and not name.casefold().startswith("oped_")) or (
                    isinstance(styles, set) and name not in styles):
                continue
            start, end = seconds(values[a]), seconds(values[b])
            if bounds and (start < bounds[0] - .011 or end > bounds[1] + .011):
                continue
            if end + shift <= 0 or end <= start:
                continue
            values[a], values[b] = stamp(start + shift), stamp(end + shift)
            line = "Dialogue: " + ",".join(values)
            count += 1
        out.append(line)
    if not count:
        raise Problem("No lyric events matched the ASS styles and time window.")
    return "\n".join(out) + "\n", count


def plain(text):
    return text.replace("\\", "\\\u2060").replace("{", "\\{").replace("}", "\\}").replace("\r", "").replace("\n", r"\N")


HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 720
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Lyrics,MS Gothic,40,&H00FFFFFF,&H00AAEDFF,&H00171116,&H90000000,0,0,0,0,100,100,0,0,1,2,1,8,24,24,30,1
Style: Reading,MS Gothic,19,&H00FFFFFF,&H00FFFFFF,&H00171116,&H90000000,0,0,0,0,100,100,0,0,1,1.4,0,8,24,24,8,1
Style: English,Segoe UI,38,&H00FFFFFF,&H00FFFFFF,&H00171116,&H90000000,0,1,0,0,100,100,0,0,1,2,1,2,20,20,26,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def converter():
    return _pykakasi()


@lru_cache(maxsize=4096)
def reading(text):
    return reading_text(text)


def width(text):
    return sum(0 if unicodedata.combining(c) else 1 if unicodedata.east_asian_width(c) in "WF" else .5 for c in text)


def english_width(text):
    """Estimate proportional Segoe UI Italic line width in em units."""
    total = 0.0
    for c in text:
        if unicodedata.combining(c):
            continue
        if unicodedata.east_asian_width(c) in "WF":
            total += 1.0
        elif c == " ":
            total += 0.26
        elif c in "ilI|.,:;!'`":
            total += 0.24
        elif c in "jftr()[]/\\-\"":
            total += 0.33
        elif c in "mw":
            total += 0.74
        elif c in "MW":
            total += 0.82
        elif c in "ceszvkxy":
            total += 0.45
        elif "A" <= c <= "Z":
            total += 0.58
        else:
            total += 0.49
    return total


def _clean_ruby_display(text):
    return INLINE_RUBY_RE.sub(r"\1", text)


def karaoke_text(cue, display_text=None):
    line = cue["line"]
    raw_text = line["text"]
    shown = raw_text if display_text is None else display_text
    words = line.get("words") or []
    duration = cue["end"] - cue["start"]
    fallback = r"{\kt0\kf%d}" % max(1, round(100 * duration)) + plain(shown) if duration > 0 else plain(shown)
    if not words:
        return fallback
    cleaned_words = [dict(w, text=_clean_ruby_display(w["text"])) for w in words] if shown != raw_text else words
    if "".join(w["text"] for w in cleaned_words) != shown:
        return fallback
    original = line.get("end", 0) - line.get("start", 0)
    if original <= 0 or abs(original - duration) > max(.3, .10 * duration):
        return fallback
    out = []
    previous = line["start"]
    for w in cleaned_words:
        if not previous <= w["start"] < w["end"] <= line["end"] + .01:
            return fallback
        a = round(100 * (w["start"] - line["start"]) * duration / original)
        b = round(100 * (w["end"] - line["start"]) * duration / original)
        out.append(r"{\kt%d\kf%d}" % (a, max(0, b - a)) + plain(w["text"]))
        previous = w["end"]
    return "".join(out)


def render(cues, settings):
    rows = [HEADER]
    show_jp = settings.get("japanese", True)
    show_en = settings.get("english", True)
    jp_max = int(settings.get("japanese_font_size", 40))
    ruby_max = max(10, round(jp_max * 0.475))
    top_y = max(36, ruby_max + 21)
    for cue in cues:
        a, b = stamp(cue["start"]), stamp(cue["end"])
        source = cue["line"]["text"]
        explicit_ruby = cue["line"].get("ruby")
        overrides = cue.get("reading_overrides")
        display, segments = analyze_line(source, explicit_ruby=explicit_ruby, overrides=overrides)
        jp_size = jp_max
        if show_jp:
            jp_size = min(jp_max, int(1210 / max(1, width(display))))
            lyric = karaoke_text(cue, display_text=display) if settings["karaoke"] else plain(display)
            rows.append(f"Dialogue: 0,{a},{b},Lyrics,,0,0,0,," + r"{\an8\pos(640,%d)\fs%d}" % (top_y, jp_size) + lyric + "\n")
            if settings["furigana"] and KANJI_RE.search(display):
                left = (1280 - jp_size * width(display)) / 2
                for seg in segments:
                    original, kana = seg["text"], seg["reading"]
                    span = width(original) * jp_size
                    if kana and KANJI_RE.search(original) and re.fullmatch(r"[ぁ-ゖー]+", kana):
                        font = max(9, min(ruby_max, int((span + 2) / max(1, width(kana)))))
                        x = round(left + span / 2)
                        rows.append(f"Dialogue: 1,{a},{b},Reading,,0,0,0,," + r"{\an2\pos(%d,%d)\fs%d}" % (x, top_y, font) + plain(kana) + "\n")
                    left += span
        if show_en:
            eng = cue.get("english") or (display if not show_jp and not re.search(r"[ぁ-ゖァ-ヺ一-龯々]", display) else "")
            if eng:
                esize = min(int(settings.get("english_font_size", 38)), int(1240 / max(1.0, english_width(eng))))
                en_top_y = top_y + jp_size + 12
                pos = r"{\an8\pos(640,%d)\fs%d}" % (en_top_y, esize) if settings.get("english_position") == "top" else r"{\an2\pos(640,694)\fs%d}" % esize
                rows.append(f"Dialogue: 0,{a},{b},English,,0,0,0,," + pos + plain(eng) + "\n")
    return "".join(rows)
