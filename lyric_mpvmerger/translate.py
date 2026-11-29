from __future__ import annotations

import json
import re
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
                return [(item[0] if isinstance(item, list) and item else str(item)).strip() for item in data]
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


def _llm_translate_batch(lines: list[str], settings: dict, timeout: float = 45) -> list[str]:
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
    m = re.search(r"\[.*\]", content, re.S)
    if not m:
        raise Problem("LLM translator did not return a JSON array.")
    parsed = json.loads(m.group(0))
    if not isinstance(parsed, list) or len(parsed) != len(lines) or not all(isinstance(x, str) for x in parsed):
        raise Problem("LLM translator returned a mismatched number of lines.")
    return [x.strip() for x in parsed]


def translate_lines(raw_lines: list[str], settings: dict, store, notes: list[str] | None = None) -> dict[str, str]:
    """Return a mapping of original Japanese lyric text -> English translation (cached in SQLite)."""
    unique = list(dict.fromkeys(t for t in raw_lines if has_japanese(t)))
    if not unique:
        return {}
    mode = settings.get("translator", "google")
    model = settings.get("translator_model", "") if mode in ("llm", "lmstudio") else ""
    ck = "trans-v1:" + digest(json.dumps([mode, model, unique], ensure_ascii=False).encode())
    cached = store.get(ck)
    if isinstance(cached, dict):
        return cached
    # Allow local LM Studio even in offline mode; block external HTTP calls when offline.
    is_local_llm = mode == "lmstudio" or (mode == "llm" and str(settings.get("translator_url", "")).startswith(("http://127.0.0.1", "http://localhost")))
    if not settings.get("online", True) and not is_local_llm:
        return {}
    cleaned = [clean_for_translation(t) for t in unique]
    translated = None
    if mode in ("llm", "lmstudio"):
        try:
            translated = _llm_translate_batch(cleaned, settings)
        except (Problem, requests.RequestException, OSError, KeyError, ValueError, TypeError) as exc:
            if notes is not None:
                notes.append(f"LLM translation unavailable ({exc}); falling back to Google Translate.")
            if settings.get("online", True):
                mode = "google"
    if translated is None and mode == "google" and settings.get("online", True):
        try:
            translated = _google_translate_batch(cleaned)
        except (Problem, requests.RequestException, OSError, KeyError, ValueError, TypeError) as exc:
            if notes is not None:
                notes.append(f"English translation unavailable ({exc}).")
            return {}
    if not translated or len(translated) != len(unique):
        return {}
    mapping = {orig: eng for orig, eng in zip(unique, translated) if eng and eng.strip().casefold() != orig.strip().casefold()}
    if mapping:
        store.put(ck, mapping, 90 * 86400)
    return mapping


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
    m = re.search(r"\[.*\]", content, re.S)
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


def refine_readings_llm(cues: list[dict], settings: dict, store, notes: list[str] | None = None) -> None:
    """Optionally refine poetic/gikun readings using the user's configured LLM translator (cached)."""
    mode = settings.get("translator", "google")
    if mode not in ("llm", "lmstudio") or not settings.get("furigana", True):
        return
    is_local_llm = mode == "lmstudio" or (mode == "llm" and str(settings.get("translator_url", "")).startswith(("http://127.0.0.1", "http://localhost")))
    if not settings.get("online", True) and not is_local_llm:
        return
    unique = list(dict.fromkeys(
        prepare_display(c["line"]["text"], c["line"].get("ruby"))[0]
        for c in cues if KANJI_RE.search(c["line"]["text"])
    ))
    if not unique:
        return
    model = settings.get("translator_model", "")
    ck = "llm-ruby-v1:" + digest(json.dumps([mode, model, unique], ensure_ascii=False).encode())
    mapping = store.get(ck)
    if not isinstance(mapping, dict):
        try:
            raw_list = _llm_readings_batch(unique, settings)
        except (Problem, requests.RequestException, OSError, KeyError, ValueError, TypeError) as exc:
            if notes is not None:
                notes.append(f"LLM furigana refinement skipped ({exc}).")
            return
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


def translate_cues(cues: list[dict], settings: dict, store, notes: list[str] | None = None) -> None:
    refine_readings_llm(cues, settings, store, notes)
    if not settings.get("english", True):
        return
    mapping = translate_lines([c["line"]["text"] for c in cues], settings, store, notes)
    for cue in cues:
        eng = mapping.get(cue["line"]["text"])
        if eng:
            cue["english"] = eng
