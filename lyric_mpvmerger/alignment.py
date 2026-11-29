from __future__ import annotations

import re
from bisect import bisect_right
from functools import lru_cache

from rapidfuzz.fuzz import ratio

from .media import key
from .readings import analyze_line, romaji_for_segments
from .subtitles import reading


RUBY_RE = re.compile(r"[一-龯々ヶ]+[\(（]([ぁ-ゖァ-ヺー]+)[\)）]")
KIMI_COMPOUND = re.compile(r"(?<![諸暴名主細貴])君(?![主臨子])")


@lru_cache(maxsize=4096)
def sung_text(text):
    """Normalize lyrics into the spoken/sung Japanese form for acoustic alignment only."""
    text = RUBY_RE.sub(r"\1", text)
    # Remove decorative stretch marks attached to kanji/hiragana (e.g. 聞ーいーてー -> 聞いて).
    text = re.sub(r"([一-龯々])ー+", r"\1", text)
    text = re.sub(r"([ぁ-ゖ])ー+(?=[ぁ-ゖ])", r"\1", text)
    # Fix common fallback reading errors in song lyrics.
    text = text.replace("日向ぼっこ", "ひなたぼっこ")
    text = re.sub(r"古(?=(?:の|より))", "いにしえ", text)
    text = KIMI_COMPOUND.sub("きみ", text)
    return text


@lru_cache(maxsize=4096)
def forms(text):
    return key(text), key(reading(text))


@lru_cache(maxsize=4096)
def _roman_cached(text):
    _, segs = analyze_line(text)
    rom, _ = romaji_for_segments(segs, sung_particles=True)
    return rom


def roman(text, explicit_ruby=None, overrides=None):
    if explicit_ruby is None and overrides is None:
        return _roman_cached(text)
    _, segs = analyze_line(text, explicit_ruby=explicit_ruby, overrides=overrides)
    rom, _ = romaji_for_segments(segs, sung_particles=True)
    return rom


def align(lines, tokens, duration, latin=False):
    """Choose nonoverlapping audible phrases. Source lines can be skipped, repeated or reordered."""
    tokens = sorted((t for t in tokens if t.get("text", "").strip() and 0 <= t["start"] < t["end"] <= duration + .5),
                    key=lambda t: t["start"])
    by_text = {}
    for idx, line in enumerate(lines):
        if key(line["text"]):
            by_text.setdefault(line["text"], []).append(idx)
    normalized = [(text, roman(text), roman(text)) if latin else (text, *forms(text)) for text in by_text]
    token_forms = [(t["text"], t["text"]) if latin else forms(t["text"]) for t in tokens]
    longest = max((len(phon) for _, _, phon in normalized), default=0)
    proposals = []
    for i, first in enumerate(tokens):
        raw, phon = "", ""
        for j in range(i, min(len(tokens), i + max(56, min(120, longest + 8)))):
            last = tokens[j]
            if j > i and (last["start"] - tokens[j - 1]["end"] > 1.7 or last["start"] < tokens[j - 1]["end"] - .25):
                break
            if last["end"] - first["start"] > 15:
                break
            raw += token_forms[j][0]
            phon += token_forms[j][1]
            if len(phon) > longest * 1.55 + 2:
                break
            possible = []
            for text, ref, pron in normalized:
                if min(len(pron), len(phon)) < .72 * max(len(phon), len(pron)) or not ref:
                    continue
                score = max(ratio(raw, ref), ratio(phon, pron)) / 100
                minimum = .96 if len(ref) <= 4 else .84 if len(ref) <= 7 else .78
                if latin and len(ref) >= 12:
                    minimum = .72
                if score >= minimum and (len(ref) >= 3 or (j == i and raw == ref and len(raw) >= 2)):
                    possible.append((score, text))
            if not possible:
                continue
            possible.sort(reverse=True)
            score, text = possible[0]
            if len(possible) > 1 and score - possible[1][0] < .055:
                continue
            weight = (len(roman(text)) if latin else len(forms(text)[1])) * (score - .63) ** 2
            proposals.append((last["end"], first["start"], weight, score, text, i, j))
    proposals.sort()
    ends = [p[0] for p in proposals]
    values = [0.]
    parent = []
    for n, (end, start, weight, *_) in enumerate(proposals):
        prev = bisect_right(ends, start + .00001, 0, n)
        take = values[prev] + weight
        parent.append(prev if take > values[-1] else None)
        values.append(max(values[-1], take))
    selected = []
    n = len(proposals)
    while n:
        prev = parent[n - 1]
        if prev is None:
            n -= 1
        else:
            selected.append(proposals[n - 1])
            n = prev
    used, covered, cues = set(), set(), []
    last_index = -1
    for end, start, _, score, text, first, last in reversed(selected):
        indices = by_text[text]
        idx = next((x for x in indices if x > last_index), indices[0])
        last_index = idx
        used.add(idx)
        covered.update(range(first, last + 1))
        cues.append(dict(start=round(start, 3), end=round(min(end, duration), 3), score=round(score, 3),
                         source_line=idx + 1, line=lines[idx]))
    gaps = []
    for index, t in enumerate(tokens):
        if index in covered or not re.search(r"[\wぁ-ヿ]", t["text"]):
            continue
        if gaps and t["start"] - gaps[-1][1] < .65:
            gaps[-1][1] = max(gaps[-1][1], t["end"])
        else:
            gaps.append([t["start"], t["end"]])
    return cues, {"matched_events": len(cues), "source_lines": len(lines),
                  "unplaced_source_lines": [{"line": i + 1, "text": l["text"]} for i, l in enumerate(lines) if i not in used],
                  "unmatched_audio_ranges": [[round(a, 3), round(b, 3)] for a, b in gaps],
                  "matches": [{"line": c["source_line"], "start": c["start"], "end": c["end"], "similarity": c["score"]} for c in cues]}
