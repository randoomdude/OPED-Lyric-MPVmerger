from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import json
import uuid
from pathlib import Path

from . import __version__
from .alignment import align
from .daemon import warmup_daemon
from .evidence import caption_tokens, whisper_tokens
from .fingerprint import decode, encode, find_across, sample
from .media import Media, identify, inspect, key, remote, search_ranges, sec, stremio_stream_id
from .model_files import REVISION
from .onnx_inference import find_onnx_model
from .providers import Network, candidates, episode_in_ranges, mal_id, skip_windows, themes, uta_net_song
from .singing import align_singing, compute_emissions_raw, emissions
from .state import Problem, atomic_write, digest
from .subtitles import render, shift_script
from .translate import translate_cues


def request_id(media, hint):
    if remote(media.path):
        stremio_id = stremio_stream_id(media.path)
        if stremio_id:
            identity = ["stremio", stremio_id]
        else:
            # Local torrent servers can recycle a URL for the next episode, even at the same duration.
            if not hint.get("session"):
                return None
            identity = [media.path, hint["session"], hint.get("title", "")]
    else:
        stat = Path(media.path).stat()
        identity = [media.path, stat.st_size, stat.st_mtime_ns]
    return digest(json.dumps([*identity, media.audio, media.duration], ensure_ascii=False).encode())


def sidecar(path, slot, store, duration):
    if remote(path):
        return None
    source = Path(path)
    for extension, kind, styles in [(".lyric-mpvmerger.ass", "OP/ED", None), (".oped.ass", "OP/ED", "merger"),
                                     (f".{slot.lower()}.ass", slot, "merger")]:
        side = source.with_suffix(extension)
        if side.is_file():
            script, count = shift_script(side.read_text(encoding="utf-8-sig"), styles=styles)
            return {"slot": kind, "path": store.write_ass(script), "input_path": str(side), "start": 0, "end": duration or 86400,
                    "origin": "episode sidecar", "title": "Episode lyric sidecar",
                    "events": count, "review": "Existing episode-specific text; completeness unverified."}
    return None


def learn(store, settings, source, script_path, slot, start, end, title, series="", styles="merger"):
    if not 7 <= end - start <= 240 or start < 0:
        raise Problem("Choose a song window between 7 and 240 seconds.")
    media = inspect(source, settings)
    if media.duration and end > media.duration + .05:
        raise Problem("The end time is outside the episode.")
    series = series or identify(media.path, "")[0]
    if not key(series):
        raise Problem("Supply the series title with --series.")
    script, count = shift_script(Path(script_path).read_text(encoding="utf-8-sig"), -start, (start, end), styles)
    sig, length = sample(media, settings, start, end - start)
    if length < end - start - .15:
        raise Problem("The recording stopped before the requested end time.")
    blob = encode(sig)
    # Re-importing corrected text for the same recording replaces that recording's previous version.
    ident = digest(key(series).encode() + slot.encode() + blob)
    store.add_theme(ident, key(series), slot, title, "user library", length, blob, script)
    return {"status": "saved", "slot": slot, "series": series, "events": count, "id": ident}


class Resolver:
    def __init__(self, store, settings, hint):
        self.store, self.hint = store, hint
        self.settings = dict(settings)
        display = hint.get("display")
        if display == "both":
            self.settings.update(japanese=True, english=True)
        elif display == "japanese":
            self.settings.update(japanese=True, english=False)
        elif display == "english":
            self.settings.update(japanese=False, english=True)
        elif display == "none":
            self.settings.update(japanese=False, english=False)
        self.net = Network(store, self.settings["online"])
        self.media = inspect(hint["path"], settings, hint if "tracks" in hint else None)
        self.series, self.episode = identify(self.media.path, hint.get("title"))
        self.series = hint.get("series") or self.series
        self.episode = int(hint.get("episode") or self.episode)
        self.release = request_id(self.media, hint)
        self.sections = {}
        self.notes = []
        self.report = {}
        self.catalog = None
        self.mal_id = None
        self.windows = dict(self.media.chapters)
        self.placements = {}
        self.retry_stream = False

    def sections_for(self, slot):
        ranges = search_ranges(self.media)
        if remote(self.media.path) and self.media.seekable and slot in self.windows:
            a, b = self.windows[slot]
            lo = max(0, a - 6)
            ranges = [(lo, min(self.media.duration or b + 6, b + 6) - lo)]
        elif remote(self.media.path) and len(ranges) > 1:
            ranges = [ranges[0] if slot == "OP" else ranges[-1]]
        return self._sample_ranges(ranges)

    def _sample_ranges(self, ranges):
        result = []
        for start, length in ranges:
            block = (start, length)
            if block not in self.sections:
                ck = f"audio-v1:{self.release}:{start:.3f}:{length:.3f}"
                stored = self.store.get(ck) if self.release else None
                if stored:
                    sig = decode(base64.b64decode(stored))
                else:
                    try:
                        sig, decoded = sample(self.media, self.settings, start, length)
                    except Problem:
                        self.retry_stream |= remote(self.media.path)
                        raise
                    if remote(self.media.path) and self.media.duration and decoded < length - 1:
                        self.retry_stream = True
                    if self.release and decoded >= length - .5:
                        self.store.put(ck, base64.b64encode(encode(sig)).decode(), 7 * 86400)
                self.sections[block] = sig
            result.append((start, self.sections[block]))
        return result

    def reference(self, url):
        ck = "ref-v1:" + url
        saved = self.store.get(ck)
        if saved:
            return decode(base64.b64decode(saved[0])), saved[1]
        if not self.settings["online"]:
            raise Problem("Reference audio is not cached for offline use.")
        sig, length = sample(Media(url, 0, "0:a:0", [], {}), self.settings, 0, 215)
        if not 7 <= length < 214.8:
            raise Problem("Reference recording is outside the supported TV-cut duration.")
        self.store.put(ck, [base64.b64encode(encode(sig)).decode(), length], 30 * 86400)
        return sig, length

    def get_catalog(self):
        if self.catalog is not None:
            return self.catalog
        override = next((v for k, v in self.settings["series"].items() if key(k) == key(self.series)), {})
        mal = self.hint.get("mal_id") or override.get("mal_id") or mal_id(self.net, self.series)
        if not mal:
            raise Problem("Series identity is ambiguous or unavailable. Supply --mal-id or a series alias in config.json.")
        self.mal_id = int(mal)
        self.catalog = themes(self.net, self.mal_id)
        for song in self.catalog:
            alias = override.get("songs", {}).get(song["title"], {})
            song["query_title"] = alias.get("title", song["title"])
            song["query_artist"] = alias.get("artist", song["artist"])
            song["uta_net_id"] = alias.get("uta_net_id")
        if self.episode and len(self.windows) < 2:
            try:
                for slot, window in skip_windows(self.net, mal, self.episode, self.media.duration).items():
                    self.windows.setdefault(slot, window)
            except Problem as exc:
                self.notes.append(str(exc))
        return self.catalog

    def placement(self, slot, songs):
        matches = []
        references = []
        sections = None
        for song in songs:
            if not song["audio"]:
                continue
            if sections is None:
                try:
                    sections = self.sections_for(slot)
                except Problem as exc:
                    self.notes.append(str(exc))
                    break
            try:
                ref, length = self.reference(song["audio"])
                references.append((song, ref, length))
                hit = find_across(ref, sections)
            except Problem as exc:
                self.notes.append(str(exc))
                continue
            if hit:
                matches.append((song, hit[0], length, hit[1], "audio fingerprint"))
        # Some releases label the last scene as Credits even when the ED plays
        # before a long epilogue. Widen only after the cheap stream probe misses.
        if (not matches and references and slot == "ED" and remote(self.media.path)
                and self.media.seekable and self.media.duration and not self.retry_stream):
            length = min(self.media.duration, 480)
            try:
                tail = self._sample_ranges([(self.media.duration - length, length)])
            except Problem as exc:
                self.notes.append(str(exc))
            else:
                for song, ref, song_length in references:
                    hit = find_across(ref, tail)
                    if hit:
                        matches.append((song, hit[0], song_length, hit[1], "audio fingerprint"))
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise Problem(f"Several {slot} recordings matched; selection needs review.")
        if len(songs) > 1 and self.episode:
            ep_matched = [s for s in songs if episode_in_ranges(self.episode, s.get("episodes"))]
            if len(ep_matched) == 1:
                songs = ep_matched
        if len(songs) == 1 and slot in self.windows:
            a, b = self.windows[slot]
            return songs[0], a, b - a, None, "chapter" if slot in self.media.chapters else "AniSkip"
        raise Problem(f"No identifiable {slot} recording in the available audio.")

    def library(self, slot):
        library = [row for row in self.store.tracks(key(self.series)) if row["slot"] == slot]
        matches = []
        for row in library:
            hit = find_across(decode(row["signature"]), self.sections_for(slot))
            if hit:
                matches.append((row, hit))
        if len(matches) > 1:
            raise Problem(f"Multiple saved {slot} versions matched. Review the library before selecting one.")
        if matches:
            row, (start, score) = matches[0]
            script, count = shift_script(row["script"], start)
            return {"slot": slot, "path": self.store.write_ass(script), "title": row["title"], "origin": "user library",
                    "start": start, "end": start + row["length"], "score": score, "events": count}
        return None

    def resolve_slot(self, slot):
        supplied = self.hint.get("lyrics")  # Set by the local CLI, never read a user file from player metadata.
        if supplied is None:
            exact = sidecar(self.media.path, slot, self.store, self.media.duration)
            if exact:
                return exact
            saved = self.library(slot)
            if saved:
                return saved
        manual = self.hint.get("window") if supplied is not None else None
        if not self.series and not self.hint.get("mal_id") and manual is None:
            raise Problem("No episode title in the filename or stream metadata. Supply a series and episode or --mal-id.")
        if manual is None:
            songs = [s for s in self.get_catalog() if s["slot"] == slot]
            if not songs:
                raise Problem(f"No {slot} is listed for this series.")
            song, start, length, score, method = self.placement(slot, songs)
        else:
            start, end = map(float, manual)
            if start < 0 or not 7 <= end - start <= 240 or (self.media.duration and end > self.media.duration + .05):
                raise Problem("The supplied song window must be 7 to 240 seconds and inside the episode.")
            song = {"title": supplied["title"], "query_title": supplied["title"], "query_artist": "", "audio": ""}
            length, score, method = end - start, None, "user-specified window"
        label = song["title"]
        self.placements[slot] = {"title": label, "start": round(start, 3), "end": round(start + length, 3),
                                  "method": method, "audio_similarity": score}
        # Only an actual reference match permits reusing an automatic alignment across episodes.
        audio_key = song["audio"] if score is not None else f"{self.release}:{slot}:{start:.3f}:{length:.3f}"
        align_options = [__version__, audio_key, song["query_title"], song["query_artist"], song.get("uta_net_id"),
                         digest(json.dumps(supplied, ensure_ascii=False).encode()) if supplied else None,
                         self.settings["alignment"], self.settings["whisper_model"], self.settings["providers"]]
        cacheable = bool(score is not None or (self.release and not self.retry_stream))
        ck = "align-v1:" + digest(json.dumps(align_options).encode())
        aligned = self.store.get(ck) if cacheable else None
        if not aligned:
            evidence_key = audio_key if cacheable else uuid.uuid4().hex
            ctc_ck = "ctc-v1:" + REVISION + ":" + digest(evidence_key.encode())
            need_ctc = (
                self.settings["alignment"] == "auto"
                and self.store.get(ctc_ck) is None
                and find_onnx_model(self.store.folder, self.settings) is not None
            )
            with ThreadPoolExecutor(max_workers=2) as pool:
                # Overlap 16 kHz audio extraction + GPU ONNX inference with lyric retrieval & caption extraction.
                ctc_future = (
                    pool.submit(compute_emissions_raw, self.media, self.settings, self.store.folder, start, length)
                    if need_ctc else None
                )
                cap_future = pool.submit(caption_tokens, self.media, self.settings, start, length)
                if supplied:
                    lyrics = [supplied]
                else:
                    queries = candidates(
                        self.net,
                        song["query_title"],
                        song["query_artist"],
                        self.settings["providers"],
                        self.notes,
                        alt_titles=song.get("alt_titles"),
                        alt_artists=song.get("alt_artists"),
                        mal_id=self.mal_id,
                        slot=slot,
                    )
                    lyrics = list(queries)[:8]
                    if song.get("uta_net_id"):
                        try:
                            lyrics.append(uta_net_song(self.net, song["uta_net_id"], song["query_title"], song["query_artist"]))
                        except Problem as exc:
                            self.notes.append(str(exc))
                if not lyrics:
                    if ctc_future:
                        ctc_future.cancel()
                    cap_future.cancel()
                    raise Problem(f"Identified {label}; no source lyrics were available for this recording.")
                evidence = cap_future.result()
                precomputed_ctc = None
                ctc_error = None
                if ctc_future is not None:
                    try:
                        precomputed_ctc = ctc_future.result()
                    except Problem as exc:
                        ctc_error = exc
            def choose(sources):
                best = None
                for name, tokens in sources:
                    for candidate in lyrics:
                        cues, report = align(candidate["lines"], tokens, length)
                        if len(cues) < 2:
                            continue
                        rank = sum(len(key(c["line"]["text"])) * c["score"] for c in cues)
                        if best is None or rank > best[0]:
                            best = (rank, cues, report, candidate["source"], name)
                return best
            best = choose(evidence)
            if self.settings["alignment"] == "auto":
                try:
                    if ctc_error is not None:
                        raise ctc_error
                    acoustic = emissions(self.media, self.settings, self.store, start, length, evidence_key,
                                         precomputed_raw=precomputed_ctc)
                    for candidate in lyrics:
                        cues, report = align_singing(candidate["lines"], acoustic, length)
                        rank = sum(len(key(c["line"]["text"])) * c["score"] for c in cues)
                        if len(cues) >= 2 and (not best or rank > best[0]):
                            best = (rank, cues, report, candidate["source"], "Japanese karaoke CTC forced alignment")
                except Problem as exc:
                    self.notes.append(str(exc))
            if self.settings["alignment"] in ("auto", "cached-whisper") and not best:
                try:
                    words = whisper_tokens(self.media, self.settings, self.store, start, length,
                                           evidence_key)
                    asr = choose([("Whisper word timestamps", words)])
                    if asr and (not best or asr[0] > best[0]):
                        best = asr
                except Problem as exc:
                    self.notes.append(str(exc))
            if not best:
                self.report[slot] = {"title": label, "status": "needs review", "sources": [c["source"] for c in lyrics],
                                     "unplaced_source_lines": [dict(line=i + 1, text=l["text"]) for i, l in enumerate(lyrics[0]["lines"])],
                                     "matches": [], "matched_events": 0}
                raise Problem(f"Identified {label}; too few lyric lines matched this performance.")
            _, cues, report, provider, evidence_name = best
            for match, cue in zip(report["matches"], cues):
                match["text"] = cue["line"]["text"]
            report.update(title=label, provider=provider, evidence=evidence_name, status="automatic draft",
                          time_base="seconds from the matched recording start")
            aligned = {"cues": cues, "report": report}
            if cacheable:
                self.store.put(ck, aligned, 30 * 86400)
        self.report[slot] = aligned["report"]
        return {"slot": slot, "cues": aligned["cues"], "title": label, "origin": "automatic draft",
                "start": round(start, 3), "end": round(start + length, 3), "score": score,
                "matched_lines": aligned["report"]["matched_events"]}

    def _render_track(self, draft):
        slot = draft["slot"]
        cues = draft["cues"]
        for match, cue in zip(self.report[slot]["matches"], cues):
            if cue.get("english"):
                match["english"] = cue["english"]
        script, count = shift_script(render(cues, self.settings), draft["start"])
        track = {k: v for k, v in draft.items() if k != "cues"}
        return {**track, "path": self.store.write_ass(script), "events": count}

    def _refinement_key(self, slot, token):
        identity = [self.hint["path"], self.hint.get("session"), slot, token]
        return "refine-v1:" + digest(json.dumps(identity).encode())

    def _defer(self, draft):
        # A second player request can reuse the exact aligned cues even for an
        # uncacheable stream. Never re-probe the audio or overwrite a playing ASS.
        slot = draft["slot"]
        token = uuid.uuid4().hex
        self.store.put(self._refinement_key(slot, token), {
            "draft": draft, "report": self.report[slot], "placement": self.placements[slot],
            "notes": self.notes, "retry_stream": self.retry_stream,
        }, 3600)
        return token

    def _resume(self, slot, token):
        saved = self.store.get(self._refinement_key(slot, token))
        if not saved:
            raise Problem("Translation preview expired or belongs to a different episode.")
        self.report[slot] = saved["report"]
        self.placements[slot] = saved["placement"]
        self.notes.extend(saved["notes"])
        self.retry_stream = saved.get("retry_stream", False)
        return saved["draft"]

    def _safe_warmup(self):
        try:
            warmup_daemon(self.settings, self.store.folder)
        except Exception:
            pass

    def run(self):
        tracks = []
        slots = [self.hint["slot"]] if self.hint.get("slot") in ("OP", "ED") else ["OP", "ED"]
        if not self.settings.get("japanese", True) and not self.settings.get("english", True):
            self.notes.append("Lyrics display is disabled (japanese and english are both false).")
            slots = []
        token = self.hint.get("refinement")
        progressive = self.hint.get("progressive") and len(slots) == 1 and not token
        if slots and not token and self.settings.get("alignment") == "auto" and self.settings.get("preload_model", True):
            if find_onnx_model(self.store.folder, self.settings) is not None:
                import threading
                threading.Thread(
                    target=lambda: self._safe_warmup(),
                    name="lyric-mpvmerger-bg-warmup",
                    daemon=True,
                ).start()
        drafts = []
        refinement = None
        for slot in slots:
            try:
                draft = self._resume(slot, token) if token else self.resolve_slot(slot)
                if "cues" in draft and not token:
                    cues = draft["cues"]
                    pending = translate_cues(cues, self.settings, self.store, self.notes, stage="cached")
                    translate_cues(cues, self.settings, self.store, self.notes, stage="google")
                    if progressive and pending:
                        refinement = self._defer(draft)
                drafts.append(draft)
                if draft["slot"] == "OP/ED":
                    break
            except Problem as exc:
                self.notes.append(f"{slot}: {exc}")
                self.report.setdefault(slot, {"status": "needs review", "reason": str(exc), "matched_events": 0})
        # Finish both Google passes before any model work, including furigana.
        for draft in drafts:
            if "cues" not in draft:
                tracks.append(draft)
                continue
            if not progressive:
                translate_cues(draft["cues"], self.settings, self.store, self.notes, stage="llm")
            try:
                tracks.append(self._render_track(draft))
            except Problem as exc:
                # English-only playback may have nothing to show until Qwen succeeds.
                if not refinement:
                    self.notes.append(f"{draft['slot']}: {exc}")
        result = {"status": "ready" if tracks else "no_match", "series": self.series, "episode": self.episode,
                  "tracks": tracks, "placements": self.placements, "notes": list(dict.fromkeys(self.notes)),
                  "retry_when_buffered": self.retry_stream and (
                      len(tracks) < len(slots) or any(
                          p.get("method") in ("chapter", "AniSkip") for p in self.placements.values()
                      )
                  ),
                  "osd_notifications": self.settings.get("osd_notifications", True)}
        if refinement:
            result["refinement"] = refinement
            if not tracks:
                result["status"] = "translating"
        data = json.dumps({**result, "alignment": self.report}, ensure_ascii=False, indent=2).encode("utf-8")
        path = self.store.folder / "reports" / (digest(data) + ".json")
        if not path.exists():
            atomic_write(path, data)
        return {**result, "report": str(path)}
