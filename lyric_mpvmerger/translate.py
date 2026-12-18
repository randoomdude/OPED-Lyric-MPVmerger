from __future__ import annotations

import json
import re
from urllib.parse import urlsplit

import requests

from .readings import HIRA_ONLY_RE, KANJI_RE, kata_to_hira, prepare_display
from .state import Problem, digest


JP_RE = re.compile(r"[ぁ-ゖァ-ヺ一-龯々]")
RUBY_MEANING_RE = re.compile(r"([一-龯々ヶ]+)[\(（][ぁ-ゖァ-ヺー]+[\)）]")


def has_japanese(text: str) -> bool:
    return bool(JP_RE.search(text or ""))


def clean_for_translation(text: str) -> str:
    """Clean decorative lyric formatting for cleaner machine/LLM translation."""
    s = RUBY_MEANING_RE.sub(r"\1", text)
    s = re.sub(r"([一-龯々ぁ-ゖ])ー+", r"\1", s)
    s = s.replace("\u3000", " ").strip()
    return re.sub(r"\s+", " ", s)


def _google_translate_batch(lines: list[str], timeout: float = 12) -> list[str]:
    if not lines:
        return []
    # Primary: multi-q POST returns an exact 1:1 JSON array in a single request (avoids per-line 429s).
    try:
        r = requests.post(
            "https://clients5.google.com/translate_a/t",
            params={"client": "dict-chrome-ex", "sl": "ja", "tl": "en"},
            data=[("q", s) for s in lines],
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=(5, timeout),
        )
        if r.ok:
            data = r.json()
            if isinstance(data, str) and len(lines) == 1:
                return [data.strip()]
            if isinstance(data, list) and len(data) == len(lines):
                return [_translation_text(item[0] if isinstance(item, list) and item else item) for item in data]
    except (requests.RequestException, ValueError, TypeError):
        pass
    # Fallback: single newline-joined request to translate.googleapis.com.
    r = requests.post(
        "https://translate.googleapis.com/translate_a/single",
        params={"client": "gtx", "sl": "ja", "tl": "en", "dt": "t"},
        data={"q": "\n".join(lines)},
        headers={"User-Agent": "Lyric-MPVmerger/0.1"},
        timeout=(5, timeout),
    )
    if not r.ok:
        raise Problem(f"Google Translate returned HTTP {r.status_code}.")
    data = r.json()
    text = "".join(part[0] for part in (data[0] or []) if isinstance(part, list) and part and isinstance(part[0], str))
    parts = [p.strip() for p in text.splitlines()]
    if len(parts) != len(lines):
        raise Problem("Google Translate returned a mismatched number of lines.")
    return parts


def _llm_translate_batch(lines: list[str], settings: dict, timeout: float = 180) -> list[str]:
    url = settings.get("translator_url") or ("http://127.0.0.1:1234/v1/chat/completions" if settings.get("translator") == "lmstudio" else "")
    if not url:
        raise Problem("Set translator_url in config.json for LLM lyric translation.")
    model = settings.get("translator_model") or "local-model"
    headers = {"Content-Type": "application/json", "User-Agent": "Lyric-MPVmerger/0.1"}
    if settings.get("translator_api_key"):
        headers["Authorization"] = "Bearer " + settings["translator_api_key"]
    prompt = (
        "Translate these Japanese anime song lyric lines into natural, concise English subtitles. "
        "Return ONLY a JSON array of strings with the exact same number of items in the exact same order.\n"
        + json.dumps(lines, ensure_ascii=False)
    )
    body = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": "You translate Japanese anime song lyrics into natural English subtitle lines. Output valid JSON array only."},
            {"role": "user", "content": prompt},
        ],
    }
    r = requests.post(url, json=body, headers=headers, timeout=(5, timeout))
    if not r.ok:
        raise Problem(f"LLM translator returned HTTP {r.status_code}.")
    content = r.json()["choices"][0]["message"]["content"].strip()
    m = re.search(r"\[.*\]", content.rsplit("</think>", 1)[-1], re.S)
    if not m:
        raise Problem("LLM translator did not return a JSON array.")
    parsed = json.loads(m.group(0))
    if not isinstance(parsed, list) or len(parsed) != len(lines):
        raise Problem("LLM translator returned a mismatched number of lines.")
    return [_translation_text(item) for item in parsed]


LLM_MODES = ("llm", "lmstudio")
TRANSLATION_ERRORS = (Problem, requests.RequestException, OSError, IndexError, KeyError, ValueError, TypeError, AttributeError)


def _translation_text(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def _valid_translation(original: str, value) -> str:
    english = _translation_text(value)
    if english.casefold() in {original.strip().casefold(), clean_for_translation(original).casefold()}:
        return ""
    return english


def _llm_available(settings: dict) -> bool:
    mode = settings.get("translator", "google")
    if mode not in LLM_MODES:
        return False
    if settings.get("online", True):
        return True
    url = settings.get("translator_url") or ("http://127.0.0.1:1234" if mode == "lmstudio" else "")
    try:
        parsed = urlsplit(url)
        return parsed.scheme in ("http", "https") and parsed.hostname in ("localhost", "127.0.0.1", "::1")
    except ValueError:
        return False


def _cache_key(version: str, *parts) -> str:
    return version + ":" + digest(json.dumps(parts, ensure_ascii=False).encode())


def _legacy_translations(store, mode: str, model: str, lines: list[str]) -> dict:
    cached = store.get(_cache_key("trans-v1", mode, model, lines))
    return cached if isinstance(cached, dict) else {}


def _line_cache_key(mode: str, settings: dict, original: str) -> str:
    model = (settings.get("translator_model") or "") if mode in LLM_MODES else ""
    url = (settings.get("translator_url") or "") if mode in LLM_MODES else ""
    return _cache_key("trans-v2", mode, model, url, original)


def _request_translations(lines: list[str], mode: str, settings: dict, store, notes) -> dict[str, str]:
    if not lines:
        return {}
    cleaned = [clean_for_translation(line) for line in lines]
    try:
        translated = _google_translate_batch(cleaned) if mode == "google" else _llm_translate_batch(cleaned, settings)
    except TRANSLATION_ERRORS as exc:
        if notes is not None:
            provider = "Google" if mode == "google" else "LLM"
            notes.append(f"{provider} translation unavailable ({exc}).")
        return {}
    if len(translated) != len(lines):
        return {}
    mapping = {}
    for original, value in zip(lines, translated):
        if english := _valid_translation(original, value):
            mapping[original] = english
            store.put(_line_cache_key(mode, settings, original), english, 90 * 86400)
    return mapping


def translate_lines(raw_lines: list[str], settings: dict, store, notes: list[str] | None = None) -> dict[str, str]:
    """Return a mapping of original Japanese lyric text to English."""
    cues = [{"line": {"text": text}} for text in raw_lines]
    settings = {**settings, "english": True}
    for stage in ("cached", "google", "llm"):
        _translate_english(cues, settings, store, notes, stage)
    return {cue["line"]["text"]: cue["english"] for cue in cues if cue.get("english")}


def _llm_readings_batch(lines: list[str], settings: dict, timeout: float = 45) -> list[dict[str, str]]:
    """Ask a configured LLM translator for song-specific poetic/ateji kanji readings (gikun)."""
    url = settings.get("translator_url") or ("http://127.0.0.1:1234/v1/chat/completions" if settings.get("translator") == "lmstudio" else "")
    if not url:
        raise Problem("Set translator_url in config.json for LLM lyric readings.")
    model = settings.get("translator_model") or "local-model"
    headers = {"Content-Type": "application/json", "User-Agent": "Lyric-MPVmerger/0.1"}
    if settings.get("translator_api_key"):
        headers["Authorization"] = "Bearer " + settings["translator_api_key"]
    prompt = (
        "For each Japanese anime song lyric line below, return a JSON object mapping ONLY kanji words "
        "that have context-specific or poetic/gikun readings (e.g. {\"運命\": \"さだめ\"}) to their hiragana reading. "
        "Return {} for lines where standard dictionary readings are fine. "
        "Return ONLY a JSON array of objects with the exact same length and order.\n"
        + json.dumps(lines, ensure_ascii=False)
    )
    body = {
        "model": model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": "You provide Japanese hiragana furigana overrides for anime song lyrics. Output a valid JSON array of objects only."},
            {"role": "user", "content": prompt},
        ],
    }
    r = requests.post(url, json=body, headers=headers, timeout=(5, timeout))
    if not r.ok:
        raise Problem(f"LLM reading helper returned HTTP {r.status_code}.")
    content = r.json()["choices"][0]["message"]["content"].strip()
    m = re.search(r"\[.*\]", content.rsplit("</think>", 1)[-1], re.S)
    if not m:
        raise Problem("LLM reading helper did not return a JSON array.")
    parsed = json.loads(m.group(0))
    if not isinstance(parsed, list) or len(parsed) != len(lines):
        raise Problem("LLM reading helper returned a mismatched number of lines.")
    out: list[dict[str, str]] = []
    for item in parsed:
        if isinstance(item, dict):
            out.append({str(k): str(v) for k, v in item.items() if isinstance(k, str) and isinstance(v, str)})
        else:
            out.append({})
    return out


def refine_readings_llm(cues: list[dict], settings: dict, store, notes: list[str] | None = None,
                        *, cache_only=False) -> bool:
    """Apply cached readings and signal a deferred request when cache_only is set."""
    mode = settings.get("translator", "google")
    if not settings.get("japanese", True) or not settings.get("furigana", True) or not _llm_available(settings):
        return False
    unique = list(dict.fromkeys(
        prepare_display(c["line"]["text"], c["line"].get("ruby"))[0]
        for c in cues if KANJI_RE.search(c["line"]["text"])
    ))
    if not unique:
        return False
    model = settings.get("translator_model", "")
    ck = "llm-ruby-v1:" + digest(json.dumps([mode, model, unique], ensure_ascii=False).encode())
    mapping = store.get(ck)
    if not isinstance(mapping, dict):
        if cache_only:
            return True
        try:
            raw_list = _llm_readings_batch(unique, settings)
        except TRANSLATION_ERRORS as exc:
            if notes is not None:
                notes.append(f"LLM furigana refinement skipped ({exc}).")
            return False
        mapping = {}
        for line_text, overrides_map in zip(unique, raw_list):
            cleaned_map = {}
            for base, r in overrides_map.items():
                hira = kata_to_hira(r.strip())
                if base and KANJI_RE.search(base) and base in line_text and HIRA_ONLY_RE.fullmatch(hira) and len(hira) <= 24:
                    cleaned_map[base] = hira
            if cleaned_map:
                mapping[line_text] = cleaned_map
        store.put(ck, mapping, 90 * 86400)

    for cue in cues:
        display, explicit = prepare_display(cue["line"]["text"], cue["line"].get("ruby"))
        ov_map = mapping.get(display)
        if not ov_map:
            continue
        existing = list(cue.get("reading_overrides") or [])
        occupied = [(o["start"], o["end"]) for o in existing] + [(e["start"], e["end"]) for e in explicit]
        added = False
        for base, hira in ov_map.items():
            pos = 0
            while True:
                idx = display.find(base, pos)
                if idx < 0:
                    break
                end = idx + len(base)
                pos = end
                if any(not (end <= s or idx >= e) for s, e in occupied):
                    continue
                existing.append({"start": idx, "end": end, "base": base, "reading": hira, "source": "llm"})
                occupied.append((idx, end))
                added = True
        if added:
            cue["reading_overrides"] = existing
    return False


def _translate_english(cues: list[dict], settings: dict, store, notes, stage: str) -> bool:
    mode = settings.get("translator", "google")
    if not settings.get("english", True) or mode not in ("google", *LLM_MODES):
        return False
    lines = list(dict.fromkeys(cue["line"]["text"] for cue in cues if has_japanese(cue["line"]["text"])))
    if not lines:
        return False

    llm = {}
    if mode in LLM_MODES and stage in ("cached", "llm"):
        for line in lines:
            if english := _valid_translation(line, store.get(_line_cache_key(mode, settings, line))):
                llm[line] = english

    if stage == "llm":
        if mode not in LLM_MODES:
            return False
        if _llm_available(settings):
            missing = [line for line in lines if line not in llm]
            updated = _request_translations(missing, mode, settings, store, notes)
            llm.update(updated)
            if updated:
                # Keep the previous song usable after a model change or cache expiry.
                previous = {c["line"]["text"]: c["english"] for c in cues if c.get("english")}
                store.put(_cache_key("trans-last", lines), {**previous, **llm}, 365 * 86400)
        mapping = llm
    else:
        google = _legacy_translations(store, "google", "", lines).copy()
        for line in lines:
            if english := _valid_translation(line, store.get(_line_cache_key("google", settings, line))):
                google[line] = english
        if stage == "google":
            google.update({
                cue["line"]["text"]: cue["english"]
                for cue in cues if _valid_translation(cue["line"]["text"], cue.get("english"))
            })
            missing = [line for line in lines if not _valid_translation(line, google.get(line))]
            if settings.get("online", True):
                google.update(_request_translations(missing, "google", settings, store, notes))
            mapping = google
        else:
            # The old LLM cache may contain Google fallback. Keep it visible while retrying the LLM.
            legacy = {}
            if mode in LLM_MODES:
                model = settings.get("translator_model", "")
                legacy = _legacy_translations(store, mode, model, lines).copy()
                legacy.update(store.get(_cache_key("trans-last", lines)) or {})
            mapping = {line: value for line, value in google.items() if _valid_translation(line, value)}
            mapping.update({line: value for line, value in legacy.items() if _valid_translation(line, value)})
            mapping.update(llm)

    for cue in cues:
        original = cue["line"]["text"]
        if stage == "google" and _valid_translation(original, cue.get("english")):
            continue
        if english := _valid_translation(original, mapping.get(original)):
            cue["english"] = english
    return stage == "cached" and _llm_available(settings) and len(llm) < len(lines)


def translate_cues(
    cues: list[dict], settings: dict, store, notes: list[str] | None = None, *, stage: str = "all"
) -> bool | None:
    """Update cues in place. The cached stage signals pending translation or reading work."""
    if stage == "all":
        for step in ("cached", "google", "llm"):
            translate_cues(cues, settings, store, notes, stage=step)
        return None
    if stage not in ("cached", "google", "llm"):
        raise ValueError(f"Unknown translation stage: {stage}")
    needs_llm = _translate_english(cues, settings, store, notes, stage)
    if stage == "llm":
        refine_readings_llm(cues, settings, store, notes)
    if stage == "cached":
        needs_readings = refine_readings_llm(cues, settings, store, notes, cache_only=True)
        return needs_llm or needs_readings
    return None
