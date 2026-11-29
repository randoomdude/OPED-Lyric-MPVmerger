"""Japanese morphological furigana, okurigana splitting, ruby preservation, and acoustic reading candidates."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re


KANJI_RE = re.compile(r"[\u3400-\u9fff々]")
KANJI_RUN_RE = re.compile(r"([\u3400-\u9fff々ヶヵ]+)")
INLINE_RUBY_RE = re.compile(r"([一-龯々ヶヵ]+)[\(（]([ぁ-ゖァ-ヺー]+)[\)）]")
HIRA_ONLY_RE = re.compile(r"[ぁ-ゖー]+")

# Particles whose sung pronunciation differs from kana orthography.
SUNG_PARTICLES = {"は": "わ", "へ": "え", "を": "お"}

# Context rules for 何 (UniDic defaults to ナン even before を/が/に/も).
NAN_NEXT_PREFIXES = ("だ", "で", "と", "の", "な", "て", "っ", "じゃ", "や")
NAN_COUNTERS = {
    "人", "回", "度", "時", "分", "秒", "年", "月", "日", "週", "個", "本", "枚",
    "倍", "百", "千", "万", "億", "歳", "才", "番", "色", "重", "周", "目", "冊",
    "台", "匹", "頭", "羽", "杯", "足", "着", "軒", "件", "階", "割", "種類",
}

# Curated table of genuinely sung-ambiguous readings in Japanese anime songs.
# Maps standalone kanji token surface -> candidate hiragana readings for acoustic CTC disambiguation.
AMBIGUOUS_TOKENS: dict[str, tuple[str, ...]] = {
    "明日": ("あした", "あす"),
    "今日": ("きょう", "いま"),
    "昨日": ("きのう", "さくじつ"),
    "今": ("いま", "こん"),
    "君": ("きみ", "くん"),
    "私": ("わたし", "あたし", "わたくし"),
    "僕": ("ぼく", "しもべ"),
    "何": ("なに", "なん"),
    "永遠": ("えいえん", "とわ"),
    "運命": ("うんめい", "さだめ"),
    "未来": ("みらい", "あした"),
    "時間": ("じかん", "とき"),
    "瞬間": ("しゅんかん", "とき"),
    "世界": ("せかい", "よ"),
    "宇宙": ("うちゅう", "そら"),
    "地球": ("ちきゅう", "ほし"),
    "理由": ("りゆう", "わけ"),
    "本当": ("ほんとう", "ほんと"),
    "一人": ("ひとり", "いちにん"),
    "二人": ("ふたり", "ににん"),
    "空": ("そら", "から"),
    "風": ("かぜ", "ふう"),
    "夜": ("よる", "よ"),
    "星": ("ほし", "せい"),
    "時": ("とき", "じ"),
    "方": ("ほう", "かた"),
    "誰": ("だれ", "た"),
    "音": ("おと", "ね"),
    "声": ("こえ", "せい"),
    "夢": ("ゆめ", "む"),
    "涙": ("なみだ", "るい"),
    "心": ("こころ", "しん"),
    "光": ("ひかり", "こう"),
    "言葉": ("ことば", "こえ"),
    "身体": ("からだ", "しんたい"),
    "体": ("からだ", "たい"),
    "翼": ("つばさ", "よく"),
}

# Verb/adjective stem ambiguities keyed by (kanji_stem, next_char_set) -> candidate stem readings.
AMBIGUOUS_STEMS: list[tuple[str, str, tuple[str, ...]]] = [
    ("行", "くきけこっか", ("い", "ゆ")),
    ("開", "くきけいか", ("ひら", "あ")),
    ("抱", "くきけいか", ("だ", "いだ")),
    ("解", "くけいか", ("と", "ほど")),
    ("翔", "ぶべんば", ("と", "かけ")),
    ("愛", "し", ("いと", "あい")),
    ("瞬", "きく", ("まばた", "またた")),
    ("描", "きくけいか", ("えが", "か")),
    ("穿", "いつっ", ("は", "うが")),
]

# Common 一 + counter geminations that UniDic splits into 一(いち) + counter.
ICHI_COUNTERS: dict[str, str] = {
    "回": "いっかい",
    "歩": "いっぽ",
    "瞬": "いっしゅん",
    "個": "いっこ",
    "本": "いっぽん",
    "冊": "いっさつ",
    "杯": "いっぱい",
    "匹": "いっぴき",
    "歳": "いっさい",
    "才": "いっさい",
    "分": "いっぷん",
    "発": "いっぱつ",
    "拍": "いっぱく",
    "曲": "いっきょく",
    "切": "いっさい",
    "閃": "いっせん",
}


def kata_to_hira(text: str) -> str:
    """Convert fullwidth katakana (ァ-ヶ) to hiragana while preserving ー and other characters."""
    out = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        else:
            out.append(ch)
    return "".join(out)


@lru_cache(maxsize=1)
def _pykakasi():
    from pykakasi import kakasi
    return kakasi()


@lru_cache(maxsize=1)
def _tagger():
    try:
        import fugashi
    except ImportError:
        return None
    try:
        return fugashi.Tagger()
    except Exception:
        try:
            import unidic_lite
            dic = Path(unidic_lite.DICDIR)
            rc = dic / "mecabrc"
            return fugashi.Tagger(f'-r "{rc}" -d "{dic}"')
        except Exception:
            return None


def has_mecab() -> bool:
    return _tagger() is not None


def _pykakasi_hira(text: str) -> str:
    return kata_to_hira("".join(t["hira"] for t in _pykakasi().convert(text)))


@lru_cache(maxsize=8192)
def kana_to_romaji(text: str) -> str:
    """Convert kana/ASCII text to lowercase Hepburn letters [a-z]+ for Wav2Vec2 CTC alignment."""
    if not text:
        return ""
    raw = "".join(t["hepburn"] for t in _pykakasi().convert(text)).lower()
    return "".join(re.findall("[a-z]", raw))


def extract_inline_ruby(text: str) -> tuple[str, list[dict]]:
    """Extract inline 漢字(かな) / 漢字（かな） annotations into clean display text and offset spans."""
    if not text or not ("(" in text or "（" in text):
        return text, []
    out: list[str] = []
    spans: list[dict] = []
    last = 0
    cursor = 0
    for m in INLINE_RUBY_RE.finditer(text):
        prefix = text[last:m.start()]
        out.append(prefix)
        cursor += len(prefix)
        base = m.group(1)
        ruby = kata_to_hira(m.group(2))
        out.append(base)
        if KANJI_RE.search(base) and HIRA_ONLY_RE.fullmatch(ruby):
            spans.append({"start": cursor, "end": cursor + len(base), "base": base, "reading": ruby})
        cursor += len(base)
        last = m.end()
    if not spans:
        return text, []
    out.append(text[last:])
    return "".join(out), spans


def prepare_display(text: str, explicit_ruby: list[dict] | None = None) -> tuple[str, list[dict]]:
    """Return (clean_display_text, valid_explicit_ruby_spans) combining inline and structured ruby."""
    clean, inline_spans = extract_inline_ruby(text or "")
    combined: list[dict] = list(inline_spans)
    if explicit_ruby and clean == (text or ""):
        # Structured ruby offsets apply directly when no inline parens shifted positions.
        for item in explicit_ruby:
            if not isinstance(item, dict):
                continue
            s, e = item.get("start"), item.get("end")
            r = kata_to_hira(str(item.get("reading") or ""))
            if (isinstance(s, int) and isinstance(e, int) and 0 <= s < e <= len(clean)
                    and KANJI_RE.search(clean[s:e]) and HIRA_ONLY_RE.fullmatch(r)):
                if item.get("base") and clean[s:e] != item["base"]:
                    continue
                combined.append({"start": s, "end": e, "base": clean[s:e], "reading": r})
    combined.sort(key=lambda x: (x["start"], x["end"]))
    # Remove overlaps, keeping earlier spans.
    dedup: list[dict] = []
    end_pos = 0
    for span in combined:
        if span["start"] >= end_pos:
            dedup.append(span)
            end_pos = span["end"]
    return clean, dedup


def split_okurigana(surface: str, hira: str, base_offset: int = 0,
                    source: str = "mecab", pos1: str = "") -> list[dict]:
    """Split a mixed kanji+kana token so furigana attaches only to kanji runs, never okurigana."""
    if not surface:
        return []
    if not KANJI_RE.search(surface):
        return [{"text": surface, "reading": None, "start": base_offset,
                 "end": base_offset + len(surface), "source": source, "pos1": pos1}]
    hira = kata_to_hira(hira or "")
    if not HIRA_ONLY_RE.fullmatch(hira):
        return [{"text": surface, "reading": None, "start": base_offset,
                 "end": base_offset + len(surface), "source": source, "pos1": pos1}]
    parts = [p for p in KANJI_RUN_RE.split(surface) if p]
    if len(parts) == 1:
        return [{"text": surface, "reading": hira, "start": base_offset,
                 "end": base_offset + len(surface), "source": source, "pos1": pos1}]

    # Only attempt okurigana alignment when all non-kanji pieces are pure kana.
    kanji_indices = [i for i, p in enumerate(parts) if KANJI_RE.search(p)]
    if not kanji_indices or any(not HIRA_ONLY_RE.fullmatch(kata_to_hira(p)) for i, p in enumerate(parts) if i not in kanji_indices):
        return [{"text": surface, "reading": hira, "start": base_offset,
                 "end": base_offset + len(surface), "source": source, "pos1": pos1}]

    pattern_bits = ["^"]
    last_kanji = kanji_indices[-1]
    for i, part in enumerate(parts):
        if i in kanji_indices:
            # Non-greedy internal kanji spans cleanly handle repeated kana (e.g. 生き抜く / 効き目).
            quant = "+" if i == last_kanji and i == len(parts) - 1 else "+?"
            pattern_bits.append(f"([ぁ-ゖー]{quant})")
        else:
            pattern_bits.append(re.escape(kata_to_hira(part)))
    pattern_bits.append("$")
    m = re.match("".join(pattern_bits), hira)
    if not m:
        return [{"text": surface, "reading": hira, "start": base_offset,
                 "end": base_offset + len(surface), "source": source, "pos1": pos1}]

    groups = iter(m.groups())
    segments: list[dict] = []
    pos = base_offset
    for i, part in enumerate(parts):
        if i in kanji_indices:
            r = next(groups)
            segments.append({"text": part, "reading": r, "start": pos,
                             "end": pos + len(part), "source": source, "pos1": pos1})
        else:
            segments.append({"text": part, "reading": None, "start": pos,
                             "end": pos + len(part), "source": source, "pos1": pos1})
        pos += len(part)
    return segments


def _normalize_mecab_reading(words: list, index: int) -> tuple[str, str, int]:
    """Return (surface, hiragana_reading, consumed_count) applying lyric-natural normalizations."""
    w = words[index]
    surf = w.surface
    pos1 = getattr(w.feature, "pos1", "") or ""
    kana = getattr(w.feature, "kana", None)
    if kana in (None, "", "*"):
        kana = None

    # Merge standalone ASCII 1人 / 2人 -> ひとり / ふたり when not part of a larger number.
    if surf in ("1", "2") and index + 1 < len(words):
        nxt = words[index + 1]
        prev_surf = words[index - 1].surface if index > 0 and not w.white_space else ""
        if (not nxt.white_space and nxt.surface == "人"
                and (getattr(nxt.feature, "pos1", "") == "接尾辞")
                and not (prev_surf and prev_surf[-1].isdigit())):
            return surf + "人", ("ひとり" if surf == "1" else "ふたり"), 2

    # Merge 一 + counter geminations (一回 -> いっかい, 一歩 -> いっぽ, etc.).
    if surf == "一" and index + 1 < len(words):
        nxt = words[index + 1]
        if not nxt.white_space and nxt.surface in ICHI_COUNTERS:
            prev_pos1 = getattr(words[index - 1].feature, "pos1", "") if index > 0 and not w.white_space else ""
            if prev_pos1 != "名詞" or words[index - 1].surface not in ("十", "二", "三", "四", "五", "六", "七", "八", "九", "百", "千"):
                return surf + nxt.surface, ICHI_COUNTERS[nxt.surface], 2

    # Formal UniDic defaults normalized to natural anime-lyric Japanese.
    if surf == "私" and pos1 == "代名詞" and kana == "ワタクシ":
        return surf, "わたし", 1
    if surf == "明日" and pos1 == "名詞" and kana == "アス":
        return surf, "あした", 1
    if surf == "何に" and pos1 == "代名詞" and kana == "ナンニ":
        return surf, "なにに", 1
    if surf == "何" and pos1 == "代名詞" and kana in ("ナン", "ナニ"):
        nxt = words[index + 1] if index + 1 < len(words) else None
        use_nan = False
        if nxt is not None and not nxt.white_space:
            ns = nxt.surface
            npos1 = getattr(nxt.feature, "pos1", "") or ""
            npos2 = getattr(nxt.feature, "pos2", "") or ""
            if ns.startswith(NAN_NEXT_PREFIXES) or npos1 == "接尾辞" or npos2 == "助数詞" or ns in NAN_COUNTERS:
                use_nan = True
        return surf, ("なん" if use_nan else "なに"), 1
    if surf == "古" and index + 1 < len(words):
        nxt = words[index + 1]
        if not nxt.white_space and nxt.surface in ("の", "より"):
            return surf, "いにしえ", 1

    if kana is not None:
        return surf, kata_to_hira(kana), 1

    # OOV kanji fallback to pykakasi for this single token.
    if KANJI_RE.search(surf):
        return surf, _pykakasi_hira(surf), 1
    return surf, "", 1


STRETCH_MARK_RE = re.compile(r"[一-龯々ぁ-ゖ]ー+")


def _strip_decorative_stretches(text: str) -> tuple[str, list[int]]:
    """Remove decorative ー after kanji or between hiragana, returning (stripped, orig_indices)."""
    chars: list[str] = []
    indices: list[int] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        chars.append(ch)
        indices.append(i)
        if re.match(r"[一-龯々]", ch):
            j = i + 1
            while j < n and text[j] == "ー":
                j += 1
            i = j
        elif re.match(r"[ぁ-ゖ]", ch):
            j = i + 1
            while j < n and text[j] == "ー":
                j += 1
            if j > i + 1 and j < n and re.match(r"[ぁ-ゖ]", text[j]):
                i = j
            else:
                i += 1
        else:
            i += 1
    return "".join(chars), indices


def _mecab_segments(text: str) -> list[dict]:
    tagger = _tagger()
    if tagger is None:
        return _pykakasi_segments(text)
    if STRETCH_MARK_RE.search(text):
        stripped, orig_idx = _strip_decorative_stretches(text)
        if stripped != text and stripped:
            base_segs = _mecab_segments_direct(tagger, stripped)
            out: list[dict] = []
            cursor = 0
            for seg in base_segs:
                os_start = orig_idx[seg["start"]]
                os_end = orig_idx[seg["end"] - 1] + 1
                if os_start > cursor:
                    out.append({"text": text[cursor:os_start], "reading": None,
                                "start": cursor, "end": os_start, "source": "mecab", "pos1": ""})
                out.append({"text": text[os_start:os_end], "reading": seg["reading"],
                            "start": os_start, "end": os_end, "source": seg["source"], "pos1": seg.get("pos1", "")})
                cursor = os_end
            if cursor < len(text):
                out.append({"text": text[cursor:], "reading": None,
                            "start": cursor, "end": len(text), "source": "mecab", "pos1": ""})
            return out
    return _mecab_segments_direct(tagger, text)


def _mecab_segments_direct(tagger, text: str) -> list[dict]:
    words = list(tagger(text))
    segments: list[dict] = []
    pos = 0
    i = 0
    while i < len(words):
        w = words[i]
        ws = w.white_space
        if ws:
            segments.append({"text": ws, "reading": None, "start": pos,
                             "end": pos + len(ws), "source": "mecab", "pos1": ""})
            pos += len(ws)
        surf, hira, consumed = _normalize_mecab_reading(words, i)
        pos1 = getattr(w.feature, "pos1", "") or ""
        src = "mecab" if getattr(w.feature, "kana", None) not in (None, "", "*") else "pykakasi"
        segments.extend(split_okurigana(surf, hira, base_offset=pos, source=src, pos1=pos1))
        pos += len(surf)
        i += consumed
    if pos < len(text):
        tail = text[pos:]
        segments.append({"text": tail, "reading": None, "start": pos,
                         "end": len(text), "source": "mecab", "pos1": ""})
    return segments


def _pykakasi_segments(text: str) -> list[dict]:
    segments: list[dict] = []
    pos = 0
    for token in _pykakasi().convert(text):
        orig = token["orig"]
        hira = kata_to_hira(token["hira"])
        if orig == "君" and pos + 1 <= len(text):
            hira = "きみ"
        segments.extend(split_okurigana(orig, hira, base_offset=pos, source="pykakasi", pos1=""))
        pos += len(orig)
    if pos < len(text):
        segments.append({"text": text[pos:], "reading": None, "start": pos,
                         "end": len(text), "source": "pykakasi", "pos1": ""})
    return segments


def _apply_span_overrides(text: str, segments: list[dict], spans: list[dict], source: str) -> list[dict]:
    """Overlay explicit or acoustically/LLM-chosen reading spans onto base segments cleanly."""
    if not spans:
        return segments
    # Validate and sort non-overlapping spans.
    valid = []
    for sp in sorted(spans, key=lambda x: (x["start"], x["end"])):
        s, e = sp["start"], sp["end"]
        r = kata_to_hira(str(sp.get("reading") or ""))
        if not (0 <= s < e <= len(text)) or not HIRA_ONLY_RE.fullmatch(r):
            continue
        if valid and s < valid[-1]["end"]:
            continue
        valid.append({"start": s, "end": e, "reading": r, "source": sp.get("source", source)})
    if not valid:
        return segments

    out: list[dict] = []
    idx = 0
    for seg in segments:
        s, e = seg["start"], seg["end"]
        while idx < len(valid) and valid[idx]["end"] <= s:
            idx += 1
        cur = s
        j = idx
        while j < len(valid) and valid[j]["start"] < e:
            ov = valid[j]
            if ov["start"] > cur:
                piece = text[cur:ov["start"]]
                out.append({"text": piece,
                            "reading": _pykakasi_hira(piece) if KANJI_RE.search(piece) else None,
                            "start": cur, "end": ov["start"],
                            "source": seg["source"], "pos1": seg.get("pos1", "")})
            if ov["start"] >= cur:
                ov_end = ov["end"]
                out.append({"text": text[ov["start"]:ov_end], "reading": ov["reading"],
                            "start": ov["start"], "end": ov_end,
                            "source": ov["source"], "pos1": seg.get("pos1", "")})
                cur = ov_end
            else:
                # Current segment is strictly covered by an already-emitted multi-segment override.
                cur = max(cur, min(e, ov["end"]))
            j += 1
        if cur < e:
            if cur == s:
                out.append(seg)
            else:
                piece = text[cur:e]
                out.append({"text": piece,
                            "reading": _pykakasi_hira(piece) if KANJI_RE.search(piece) else None,
                            "start": cur, "end": e,
                            "source": seg["source"], "pos1": seg.get("pos1", "")})
    return out


def analyze_text(text: str, explicit_ruby: list[dict] | None = None,
                 overrides: list[dict] | None = None) -> list[dict]:
    """Analyze clean Japanese lyric text into character-exact segments with furigana readings."""
    if not text:
        return []
    segments = _mecab_segments(text)
    if overrides:
        segments = _apply_span_overrides(text, segments, overrides, source="override")
    if explicit_ruby:
        # Explicit ruby from source (<ruby> or inline 漢字(かな)) always takes highest precedence.
        segments = _apply_span_overrides(text, segments, explicit_ruby, source="explicit")
    return segments


def analyze_line(text: str, explicit_ruby: list[dict] | None = None,
                 overrides: list[dict] | None = None) -> tuple[str, list[dict]]:
    """Prepare display text (stripping inline ruby parens) and return (display_text, segments)."""
    clean, explicit = prepare_display(text, explicit_ruby)
    return clean, analyze_text(clean, explicit_ruby=explicit, overrides=overrides)


def reading_text(text: str, explicit_ruby: list[dict] | None = None,
                 overrides: list[dict] | None = None) -> str:
    """Return the full hiragana/kana reading string for a lyric line."""
    _, segments = analyze_line(text, explicit_ruby=explicit_ruby, overrides=overrides)
    return "".join(seg["reading"] if seg["reading"] is not None else kata_to_hira(seg["text"]) for seg in segments)


def romaji_for_segments(segments: list[dict], sung_particles: bool = True) -> tuple[str, list[tuple[int, int]]]:
    """Convert segments to lowercase [a-z]+ romaji and return per-segment (start, end) letter indices."""
    kana_list: list[str] = []
    for seg in segments:
        txt = seg["text"]
        if seg["reading"] is not None:
            kana = seg["reading"]
        elif sung_particles and seg.get("pos1") == "助詞" and txt in SUNG_PARTICLES:
            kana = SUNG_PARTICLES[txt]
        else:
            kana = txt
        # Strip decorative stretch marks attached to hiragana so alignment matches sung vowels.
        if re.search(r"[ぁ-ゖ]", kana):
            kana = re.sub(r"([ぁ-ゖ])ー+(?=[ぁ-ゖ])", r"\1", kana)
            kana = re.sub(r"([ぁ-ゖ])ー+$", r"\1", kana)
        kana_list.append(kana)

    # First pass converts each segment; second pass resolves cross-boundary sokuon (っ/ッ) properly
    # so e.g. 笑(わら) + っ + た -> waratta instead of waratsuta.
    raw_roms = [kana_to_romaji(k) for k in kana_list]
    pieces: list[str] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    for i, kana in enumerate(kana_list):
        rom = raw_roms[i]
        if kana.endswith(("っ", "ッ")):
            stem_rom = kana_to_romaji(kana[:-1])
            nxt = ""
            for j in range(i + 1, len(raw_roms)):
                if raw_roms[j]:
                    nxt = raw_roms[j]
                    break
            if nxt and nxt[0] not in "aeiou":
                gem = "t" if nxt.startswith("ch") else nxt[0]
                rom = stem_rom + gem
            else:
                rom = stem_rom
        pieces.append(rom)
        spans.append((cursor, cursor + len(rom)))
        cursor += len(rom)
    return "".join(pieces), spans


def candidate_readings(text: str, segments: list[dict]) -> list[tuple[int, tuple[str, ...]]]:
    """Return [(segment_index, (alt_reading, ...))] for ambiguous non-explicit kanji segments."""
    results: list[tuple[int, tuple[str, ...]]] = []
    for i, seg in enumerate(segments):
        if seg.get("source") == "explicit" or not seg.get("reading"):
            continue
        surf = seg["text"]
        default = seg["reading"]
        alts: list[str] = []

        if surf in AMBIGUOUS_TOKENS:
            for cand in AMBIGUOUS_TOKENS[surf]:
                if cand != default and cand not in alts:
                    alts.append(cand)

        next_char = text[seg["end"]:seg["end"] + 1]
        if next_char:
            for stem, followers, cands in AMBIGUOUS_STEMS:
                if surf == stem and next_char in followers:
                    for cand in cands:
                        if cand != default and cand not in alts:
                            alts.append(cand)

        if alts:
            results.append((i, tuple(alts)))
    return results
