import base64
import json
import os
import re
import zlib
from pathlib import Path

import numpy as np
from rapidfuzz.fuzz import partial_ratio, ratio

from .alignment import align, roman, sung_text
from .daemon import infer_via_daemon
from .media import extract, proc
from .model_files import REVISION
from .onnx_inference import OnnxSingingEngine, find_onnx_model, find_vocab, model_search_dirs
from .readings import analyze_line, candidate_readings, romaji_for_segments
from .state import ROOT, Problem, digest, worker_python
from .subtitles import converter


def compute_emissions_raw(media, settings, store_folder, start, duration):
    """Thread-safe audio extraction + neural inference (no SQLite access).

    Prefers the persistent native ONNX Runtime (DirectML GPU / CPU) daemon so no external
    Python/PyTorch runtime is required and weights stay resident across songs.
    """
    onnx_located = find_onnx_model(store_folder, settings)
    if onnx_located:
        model_path, _ = onnx_located
        clip = extract(media, settings, start, duration, 16000)
        try:
            raw = infer_via_daemon(clip, settings, store_folder)
        except Problem:
            # Direct in-process fallback if the loopback daemon could not be reached.
            engine = OnnxSingingEngine(model_path, settings)
            try:
                raw = engine.infer(clip)
            finally:
                engine.unload()
        if not raw or len(raw) % 64:
            raise Problem("ONNX singing inference returned malformed acoustic scores.")
        return raw

    # Legacy PyTorch worker fallback if ONNX weights are not installed yet.
    safetensors_dir = next((d for d in model_search_dirs(store_folder) if (d / "model.safetensors").is_file()), None)
    if not safetensors_dir:
        raise Problem("Japanese singing model is unavailable. Place model_fp16.onnx in models/ or run setup-model.")
    python = worker_python(settings, store_folder)
    if not python:
        raise Problem("ONNX model not found and no legacy Python/PyTorch environment is configured.")
    clip = extract(media, settings, start, duration, 16000)
    try:
        raw = proc([python, "-X", "utf8", str(ROOT / "lyric_mpvmerger/singing_worker.py"), str(safetensors_dir)], 240, clip)
    except (OSError, Problem) as exc:
        raise Problem("Singing inference failed. Check the model files or ONNX Runtime installation.") from exc
    if not raw or len(raw) % 64:
        raise Problem("Singing inference returned malformed acoustic scores.")
    return raw


def emissions(media, settings, store, start, duration, audio_key, precomputed_raw=None):
    ck = "ctc-v1:" + REVISION + ":" + digest(audio_key.encode())
    vocab_path = find_vocab(store.folder)
    if not vocab_path:
        raise Problem("Japanese singing model vocabulary (vocab.json) is unavailable. Run setup-model to enable it.")
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    cached = store.get(ck)
    if cached:
        raw = zlib.decompress(base64.b64decode(cached))
    else:
        raw = precomputed_raw if precomputed_raw is not None else compute_emissions_raw(
            media, settings, store.folder, start, duration
        )
        store.put(ck, base64.b64encode(zlib.compress(raw)).decode(), 90 * 86400)
    return np.frombuffer(raw, dtype="<f2").reshape(-1, 32).astype("f"), vocab


def greedy(scores, vocab):
    letters = {v: k for k, v in vocab.items() if len(k) == 1 and k.isalpha()}
    best = scores.argmax(axis=1)
    changes = np.flatnonzero(np.r_[True, best[1:] != best[:-1], True])
    return [{"text": letters[int(best[a])], "start": int(a) * .02, "end": int(b) * .02}
            for a, b in zip(changes, changes[1:]) if int(best[a]) in letters]


def _force_spelling(scores, vocab, spelling, lo, hi, min_support=.38):
    """CTC Viterbi forced alignment on a lowercase romaji string; returns (spans, support, path_score)."""
    if not spelling:
        return None
    try:
        ids = [vocab[c] for c in spelling]
    except KeyError:
        return None
    a, b = max(0, int(lo / .02)), min(len(scores), int(hi / .02))
    block = scores[a:b]
    blank = vocab["[PAD]"]
    states = np.full(len(ids) * 2 + 1, blank, dtype=int)
    states[1::2] = ids
    if len(block) <= len(ids):
        return None
    allowed = np.zeros(len(states), dtype=bool)
    allowed[3::2] = np.array(ids[1:]) != np.array(ids[:-1])
    prev = np.full(len(states), -np.inf, dtype="f")
    prev[0] = 0
    back = np.zeros((len(block), len(states)), dtype="uint8")
    # Subtract the frame winner. Matching near-silence carries no reward for forcing a letter.
    # Free starts are penalized by skipped evidence only inside the preselected phrase window.
    last_scores = []
    for i, frame in enumerate(block):
        choices = np.stack((prev, np.r_[-np.inf, prev[:-1]], np.where(allowed, np.r_[[-np.inf] * 2, prev[:-2]], -np.inf)))
        best = choices.argmax(axis=0)
        back[i] = best
        prev = choices[best, np.arange(len(states))] + frame[states] - frame.max()
        prev[0] = 0
        last_scores.append(prev[-2])
    t = int(np.argmax(last_scores))
    path_score = float(last_scores[t])
    if not np.isfinite(path_score):
        return None
    state = len(states) - 2
    spans = [[None, None, -np.inf] for _ in ids]
    while state > 0 and t >= 0:
        if state % 2:
            idx = state // 2
            spans[idx][0] = (a + t) * .02
            if spans[idx][1] is None:
                spans[idx][1] = (a + t + 1) * .02
            spans[idx][2] = max(spans[idx][2], float(block[t, ids[idx]]))
        state -= int(back[t, state])
        t -= 1
    if any(w[0] is None for w in spans):
        return None
    support = float(np.mean([np.exp(w[2]) for w in spans]))
    if support < min_support:
        return None
    return spans, round(support, 3), path_score


def force(scores, vocab, text, lo, hi, min_support=.38, explicit_ruby=None):
    """CTC Viterbi alignment with free leading/trailing audio and mandatory repeated-letter blanks."""
    res = _force_spelling(scores, vocab, roman(text, explicit_ruby=explicit_ruby), lo, hi, min_support=min_support)
    if res is None:
        return None
    return res[0], res[1]


def disambiguate_cue_readings(cue, scores, vocab, duration):
    """Use already-computed Wav2Vec2 CTC emissions to disambiguate sung readings (e.g. 明日 あした/あす, 行く いく/ゆく)."""
    line = cue.get("line") or {}
    text = line.get("text") or ""
    if not text:
        return []
    clean, segments = analyze_line(text, explicit_ruby=line.get("ruby"))
    ambiguous = candidate_readings(clean, segments)
    if not ambiguous:
        return []
    lo = max(0.0, float(cue["start"]) - .18)
    hi = min(float(duration), float(cue["end"]) + .18)
    base_rom, base_rspans = romaji_for_segments(segments, sung_particles=True)
    base_res = _force_spelling(scores, vocab, base_rom, lo, hi, min_support=0.0)
    if not base_res:
        return []
    base_spans, base_sup, base_path = base_res
    anchor_start, anchor_end = base_spans[0][0], base_spans[-1][1]
    overrides = []

    for seg_idx, alts in ambiguous[:4]:
        r0, r1 = base_rspans[seg_idx]
        if r1 <= r0 or r1 > len(base_spans):
            continue
        base_word_sup = float(np.mean([np.exp(base_spans[k][2]) for k in range(r0, r1)]))
        best_choice = None
        for alt in alts:
            trial = [dict(s) for s in segments]
            trial[seg_idx]["reading"] = alt
            alt_rom, alt_rspans = romaji_for_segments(trial, sung_particles=True)
            ar0, ar1 = alt_rspans[seg_idx]
            if ar1 <= ar0:
                continue
            alt_res = _force_spelling(scores, vocab, alt_rom, lo, hi, min_support=0.0)
            if not alt_res:
                continue
            alt_spans, alt_sup, alt_path = alt_res
            if ar1 > len(alt_spans):
                continue
            # Prevent free-start/end shortcuts from chopping >0.22s off boundary words to score higher.
            if abs(alt_spans[0][0] - anchor_start) > .22 or abs(alt_spans[-1][1] - anchor_end) > .22:
                continue
            alt_word_sup = float(np.mean([np.exp(alt_spans[k][2]) for k in range(ar0, ar1)]))
            # Require both a clear local phoneme win and a meaningful full-line Viterbi score gain.
            if alt_word_sup >= .45 and alt_word_sup >= base_word_sup + .08 and alt_path >= base_path + 1.5:
                gain = (alt_word_sup - base_word_sup) + min(0.5, (alt_path - base_path) / 40.0)
                if best_choice is None or gain > best_choice[0]:
                    best_choice = (gain, alt, trial, alt_spans, alt_sup, alt_path, alt_rspans)
        if best_choice is not None:
            _, alt, segments, base_spans, base_sup, base_path, base_rspans = best_choice
            segments[seg_idx]["source"] = "acoustic"
            seg = segments[seg_idx]
            overrides.append({"start": seg["start"], "end": seg["end"], "base": seg["text"],
                              "reading": alt, "source": "acoustic"})

    if overrides:
        cue["reading_overrides"] = overrides
        cue["acoustic_support"] = max(float(cue.get("acoustic_support") or 0.0), base_sup)
    return overrides


def _display_chunks(text):
    """Split text into display tokens while keeping inline ruby and stretched words intact."""
    pattern = re.compile(r"[一-龯々ヶ]+[\(（][ぁ-ゖァ-ヺー]+[\)）]|古(?=[のより])|[一-龯々]ー+[ぁ-ゖァ-ヺー]*")
    chunks, last = [], 0
    for m in pattern.finditer(text):
        if m.start() > last:
            chunks.extend(t["orig"] for t in converter().convert(text[last:m.start()]))
        chunks.append(m.group(0))
        last = m.end()
    if last < len(text):
        chunks.extend(t["orig"] for t in converter().convert(text[last:]))
    return chunks if "".join(chunks) == text else [text]


def _attach_words(line, spans):
    if not spans:
        return
    chunks = _display_chunks(line["text"])
    counts = [len(roman(c)) for c in chunks]
    total = sum(counts)
    words, prefix = [], ""
    if total == len(spans):
        pos = 0
        for chunk, count in zip(chunks, counts):
            if count:
                words.append(dict(text=prefix + chunk, start=spans[pos][0], end=spans[pos + count - 1][1]))
                prefix = ""
                pos += count
            elif words:
                words[-1]["text"] += chunk
            else:
                prefix += chunk
        if prefix and words:
            words[-1]["text"] += prefix
    elif total > 0:
        # Proportionally distribute CTC spans when chunk-level romanization differs from whole-line length.
        acc = 0
        n = len(spans)
        for chunk, count in zip(chunks, counts):
            if count:
                i0 = min(n - 1, int(acc * n / total))
                acc += count
                i1 = min(n - 1, max(i0, int(round(acc * n / total)) - 1))
                words.append(dict(text=prefix + chunk, start=spans[i0][0], end=spans[i1][1]))
                prefix = ""
            elif words:
                words[-1]["text"] += chunk
            else:
                prefix += chunk
        if prefix and words:
            words[-1]["text"] += prefix
    if words and "".join(w["text"] for w in words) == line["text"]:
        line["words"] = words


def _make_cue(idx, src_line, start, end, score, support, spans=None):
    start, end = round(start, 3), round(end, 3)
    line = dict(src_line, start=start, end=end)
    line.pop("words", None)
    if spans is not None:
        _attach_words(line, spans)
    return dict(start=start, end=end, score=round(score, 3), source_line=idx + 1, line=line, acoustic_support=support)


def _vocal_blocks(tokens, lo, hi, merge_gap=.55):
    blocks = []
    for t in tokens:
        mid = (t["start"] + t["end"]) / 2
        if not (lo <= mid <= hi):
            continue
        a, b = max(lo, t["start"]), min(hi, t["end"])
        if b <= a:
            continue
        if blocks and a - blocks[-1][1] <= merge_gap:
            blocks[-1][1] = max(blocks[-1][1], b)
            blocks[-1][2] += t["text"]
            blocks[-1][3].append((a, b, t["text"]))
        else:
            blocks.append([a, b, t["text"], [(a, b, t["text"])]])
    return [blk for blk in blocks if blk[1] - blk[0] >= .35 and len(blk[2]) >= 3]


def _ascii_fraction(text):
    alpha = re.findall(r"[A-Za-zぁ-ゖァ-ヺ一-龯々]", text)
    if not alpha:
        return 0.0
    return sum(c.isascii() for c in alpha) / len(alpha)


def _jp_prefix_score(text, decoded):
    """Score the Japanese portion of a mixed JP/EN line against decoded romaji."""
    jp = "".join(re.findall(r"[ぁ-ゖァ-ヺ一-龯々ー]+", sung_text(text)))
    jp_rom = roman(jp)
    if len(jp_rom) < 5 or len(decoded) < 5:
        return 0.0
    return partial_ratio(jp_rom, decoded) / 100


def _try_place_line(idx, src_line, scores, vocab, lo, hi, decoded, va, vb, duration, relaxed_english=False):
    target = roman(src_line["text"])
    if not target:
        return None
    sim = ratio(decoded, target) / 100
    jp_sim = _jp_prefix_score(src_line["text"], decoded)
    eng = _ascii_fraction(src_line["text"]) >= .45
    found = force(scores, vocab, src_line["text"], max(lo, va - .35), min(hi, vb + .35), min_support=.22 if not eng else .18)
    if found and (sim >= .45 or jp_sim >= .72 or (eng and len(decoded) >= max(4, .35 * len(target)))):
        spans, support = found
        f_start, f_end = spans[0][0], min(hi, spans[-1][1] + .1)
        if support >= .35 or (f_end - f_start) >= .68 * max(.5, vb - va):
            return _make_cue(idx, src_line, f_start, f_end, max(sim, jp_sim), support, spans)
    if sim >= .48 or jp_sim >= .75 or (relaxed_english and (eng or len(decoded) >= .42 * len(target))):
        span_dur = vb - va
        if .55 <= span_dur <= 14 and .30 * len(target) <= len(decoded) <= 2.4 * len(target):
            return _make_cue(idx, src_line, va, min(hi, min(duration, vb + .08)), max(sim, jp_sim), 0.0)
    return None


def _recover_gaps(lines, finished, tokens, scores, vocab, duration):
    if not finished:
        return finished
    recovered = list(finished)
    used = {c["source_line"] - 1 for c in recovered}

    # 1. Bracketed gaps between consecutive high-confidence anchors.
    anchors = sorted(recovered, key=lambda c: c["start"])
    for prev, nxt in zip(anchors, anchors[1:]):
        a_idx, b_idx = prev["source_line"] - 1, nxt["source_line"] - 1
        gap_lines = b_idx - a_idx - 1
        lo, hi = prev["end"], nxt["start"]
        if gap_lines < 1 or hi - lo < .6:
            continue
        blocks = _vocal_blocks(tokens, lo, hi)
        if not blocks:
            continue
        if gap_lines > 6:
            # Large TV-cut verse jump: only recover a clear adjacent line right after prev or before nxt.
            for blk in blocks:
                va, vb, decoded = blk[0], blk[1], blk[2]
                if vb - va < 1.0 or len(decoded) < 6:
                    continue
                for idx in (a_idx + 1, b_idx - 1):
                    if idx in used or not (a_idx < idx < b_idx):
                        continue
                    target = roman(lines[idx]["text"])
                    if not target:
                        continue
                    sim = ratio(decoded, target) / 100
                    jp_sim = _jp_prefix_score(lines[idx]["text"], decoded)
                    if sim >= .55 or jp_sim >= .75:
                        cue = _try_place_line(idx, lines[idx], scores, vocab, lo, hi, decoded, va, vb, duration, relaxed_english=False)
                        if cue:
                            recovered.append(cue)
                            used.add(idx)
                            break
            continue
        va, vb = blocks[0][0], blocks[-1][1]
        decoded = "".join(b[2] for b in blocks)
        missing = [i for i in range(a_idx + 1, b_idx) if i not in used and roman(lines[i]["text"])]
        if not missing:
            continue
        if len(missing) == 1:
            idx = missing[0]
            cue = _try_place_line(idx, lines[idx], scores, vocab, lo, hi, decoded, va, vb, duration, relaxed_english=True)
            if cue:
                recovered.append(cue)
                used.add(idx)
        else:
            # Multi-line bracketed gap (e.g. consecutive English narration lines).
            # Guard against TV-cut skipped verses: require enough vocal duration and token density.
            total_voc = sum(b[1] - b[0] for b in blocks)
            target_len = sum(len(roman(lines[i]["text"])) for i in missing)
            if total_voc < len(missing) * 1.1 or not (.42 * target_len <= len(decoded) <= 2.3 * target_len):
                continue
            tok_list = [tok for blk in blocks for tok in blk[3]]
            weights = [max(4, len(roman(lines[i]["text"]))) for i in missing]
            total_w = sum(weights)
            cursor = 0
            for k, (idx, w) in enumerate(zip(missing, weights)):
                share = max(1, round(len(tok_list) * w / total_w))
                end_pos = len(tok_list) if k == len(missing) - 1 else min(len(tok_list) - (len(missing) - 1 - k), cursor + share)
                if end_pos <= cursor:
                    continue
                seg_a = tok_list[cursor][0]
                seg_b = tok_list[end_pos - 1][1]
                seg_txt = "".join(t[2] for t in tok_list[cursor:end_pos])
                cursor = end_pos
                sim = ratio(seg_txt, roman(lines[idx]["text"])) / 100
                recovered.append(_make_cue(idx, lines[idx], seg_a, min(hi, seg_b + .06), sim, 0.0))
                used.add(idx)

    # 2. Leading line immediately before the first anchor (only if line > 1).
    recovered.sort(key=lambda c: c["start"])
    first = recovered[0]
    first_idx = first["source_line"] - 1
    if first_idx > 0 and (first_idx - 1) not in used:
        blocks = _vocal_blocks(tokens, max(0.0, first["start"] - 12.0), first["start"])
        if blocks and first["start"] - blocks[-1][1] <= 3.5:
            va, vb, decoded = blocks[-1][0], blocks[-1][1], blocks[-1][2]
            idx = first_idx - 1
            target = roman(lines[idx]["text"])
            sim = ratio(decoded, target) / 100 if target else 0.0
            jp_sim = _jp_prefix_score(lines[idx]["text"], decoded)
            eng = _ascii_fraction(lines[idx]["text"]) >= .45
            if sim >= .48 or jp_sim >= .75 or (eng and sim >= .30 and .40 * len(target) <= len(decoded) <= 1.8 * len(target)):
                cue = _try_place_line(idx, lines[idx], scores, vocab, max(0.0, va - .3), first["start"], decoded, va, vb, duration, relaxed_english=eng)
                if cue:
                    recovered.append(cue)
                    used.add(idx)

    # 3. Trailing lines in vocal blocks after the last anchor.
    recovered.sort(key=lambda c: c["start"])
    last = recovered[-1]
    last_idx = last["source_line"] - 1
    tail_blocks = _vocal_blocks(tokens, last["end"], duration, merge_gap=.65)
    for blk in tail_blocks:
        va, vb, decoded = blk[0], blk[1], blk[2]
        if vb - va < 1.0 or len(decoded) < 6:
            continue
        if va - last["end"] > 7.5:
            break
        best_cand = None
        for idx in range(last_idx + 1, len(lines)):
            if idx in used:
                continue
            src = lines[idx]
            target = roman(src["text"])
            if not target:
                continue
            sim = ratio(decoded, target) / 100
            jp_sim = _jp_prefix_score(src["text"], decoded)
            eng = _ascii_fraction(src["text"]) >= .45
            is_next = idx == last_idx + 1
            qualifies = (sim >= .55 or jp_sim >= .75 or
                         (is_next and eng and va - last["end"] <= 3.0 and (sim >= .32 or partial_ratio(target[:10], decoded) >= 60)
                          and .35 * len(target) <= len(decoded) <= 1.9 * len(target)))
            if qualifies:
                score = max(sim, jp_sim) + (.05 if is_next else 0)
                if best_cand is None or score > best_cand[0]:
                    best_cand = (score, idx)
        if best_cand:
            idx = best_cand[1]
            cue = _try_place_line(idx, lines[idx], scores, vocab, last["end"], min(duration, vb + .3), decoded, va, vb, duration, relaxed_english=True)
            if cue:
                recovered.append(cue)
                used.add(idx)
                last = cue
                last_idx = idx

    recovered.sort(key=lambda c: c["start"])
    return recovered


def align_singing(lines, evidence, duration):
    scores, vocab = evidence
    tokens = greedy(scores, vocab)
    rough, report = align(lines, tokens, duration, latin=True)
    finished = []
    for i, cue in enumerate(rough):
        lo = max(0, cue["start"] - .65)
        hi = min(duration, cue["end"] + .65)
        if i:
            lo = max(lo, (rough[i - 1]["end"] + cue["start"]) / 2)
        if i + 1 < len(rough):
            hi = min(hi, (rough[i + 1]["start"] + cue["end"]) / 2)
        found = force(scores, vocab, cue["line"]["text"], lo, hi, min_support=.32,
                      explicit_ruby=cue["line"].get("ruby"))
        if not found:
            continue
        spans, support = found
        cue = dict(cue, start=round(spans[0][0], 3), end=round(min(hi, spans[-1][1] + .1), 3))
        line = dict(cue["line"], start=cue["start"], end=cue["end"])
        line.pop("words", None)
        _attach_words(line, spans)
        cue.update(line=line, acoustic_support=support)
        finished.append(cue)
    finished = _recover_gaps(lines, finished, tokens, scores, vocab, duration)
    for cue in finished:
        disambiguate_cue_readings(cue, scores, vocab, duration)
    used = {c["source_line"] for c in finished}
    report["matched_events"] = len(finished)
    report["unplaced_source_lines"] = [dict(line=i + 1, text=l["text"]) for i, l in enumerate(lines) if i + 1 not in used]
    report["matches"] = [
        dict(line=c["source_line"], start=c["start"], end=c["end"], similarity=c["score"],
             acoustic_support=c["acoustic_support"],
             **({"acoustic_readings": [f"{o['base']}→{o['reading']}" for o in c["reading_overrides"]]}
                if c.get("reading_overrides") else {}))
        for c in finished
    ]
    gaps = []
    for token in tokens:
        if any(c["start"] <= (token["start"] + token["end"]) / 2 <= c["end"] for c in finished):
            continue
        if gaps and token["start"] - gaps[-1][1] <= .65:
            gaps[-1][1] = token["end"]
        else:
            gaps.append([token["start"], token["end"]])
    report["unmatched_audio_ranges"] = [[round(a, 3), round(b, 3)] for a, b in gaps]
    return finished, report
