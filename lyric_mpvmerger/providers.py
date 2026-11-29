from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from urllib.parse import urlencode, urlsplit

import requests

from .media import key, sec
from .state import Problem, digest


class Network:
    def __init__(self, store, online=True):
        self.store = store
        self.online = online

    def get(self, url, params=None, body=None, ttl=7 * 86400, timeout=12):
        if params:
            url += "?" + urlencode(params, doseq=True)
        data = json.dumps(body).encode() if body is not None else None
        ident = "http:" + digest(url.encode() + (data or b""))
        saved = self.store.get(ident)
        if saved is not None:
            return saved
        host = urlsplit(url).hostname
        if not self.online:
            raise Problem(f"{host} has no cached result in offline mode.")
        try:
            with requests.request("POST" if data else "GET", url, data=data, timeout=(5, timeout), stream=True,
                                  headers={"Accept": "application/json", "User-Agent": "Lyric-MPVmerger/0.1",
                                           "Content-Type": "application/json"}) as response:
                if response.status_code == 404:
                    self.store.put(ident, {}, 600)
                    return {}
                if not response.ok:
                    raise Problem(f"{host} returned HTTP {response.status_code}.")
                raw = bytearray()
                for block in response.iter_content(65536):
                    raw.extend(block)
                    if len(raw) > 5_000_000:
                        raise Problem(f"{host} sent an oversized response.")
                result = json.loads(raw)
        except (requests.RequestException, OSError, json.JSONDecodeError) as exc:
            raise Problem(f"{host} could not supply a usable response.") from exc
        if not (isinstance(result, dict) and result.get("error")):
            positive = bool(result) and not (host == "api.liriqo-alfarrizi.my.id" and not result.get("tracks") and not result.get("primary"))
            self.store.put(ident, result, ttl if positive else 300)
        return result


def mal_id(net, series):
    year = re.search(r"\s+\(((?:19|20)\d\d)\)$", series)
    name = series[:year.start()] if year else series
    query = """query($s:String!){Page(perPage:12){media(type:ANIME,search:$s){
      idMal seasonYear title{romaji english native} synonyms}}}"""
    data = net.get("https://graphql.anilist.co", body={"query": query, "variables": {"s": name}})
    matches = set()
    for row in (data.get("data") or {}).get("Page", {}).get("media", []):
        aliases = [*(row.get("title") or {}).values(), *(row.get("synonyms") or [])]
        if any(a and key(a) == key(name) for a in aliases) and (not year or row.get("seasonYear") == int(year[1])):
            if row.get("idMal"):
                matches.add(row["idMal"])
    return matches.pop() if len(matches) == 1 else None


def themes(net, mal):
    rows = net.get("https://anisongdb.com/api/mal_ids_request", body={"mal_ids": [mal]})
    if not isinstance(rows, list):
        raise Problem("AniSongDB has no usable song list for this series.")
    result = []
    for row in rows:
        match = re.fullmatch(r"(Opening|Ending)(?:\s+\d+)?", row.get("songType") or "", re.I)
        if not match or row.get("isDub") or (row.get("linked_ids") or {}).get("myanimelist") != mal:
            continue
        audio = row.get("audio") or ""
        song = {"slot": "OP" if match[1].lower() == "opening" else "ED",
                "title": row.get("songName") or "", "artist": row.get("songArtist") or "",
                "audio": "https://naedist.animemusicquiz.com/" + audio if re.fullmatch(r"[\w-]+\.mp3", audio) else ""}
        if song["title"] and song not in result:
            result.append(song)
    return result


def skip_windows(net, mal, episode, duration):
    data = net.get(f"https://api.aniskip.com/v2/skip-times/{mal}/{episode}",
                   {"types[]": ["op", "ed"], "episodeLength": round(duration, 3)}, ttl=86400)
    found = {}
    for row in data.get("results", []):
        slot = str(row.get("skipType", "")).upper()
        interval = row.get("interval") or {}
        a, b = sec(interval.get("startTime")), sec(interval.get("endTime"))
        runtime = sec(row.get("episodeLength"))
        if slot in ("OP", "ED") and 8 <= b - a <= 240 and (not duration or
                (b <= duration + 1 and (not runtime or abs(runtime - duration) <= 5))):
            found.setdefault(slot, (a, min(duration or b, b)))
    return found


def lrc_lines(text):
    lines = []
    offset = re.search(r"\[offset:([+-]?\d+)\]", text, re.I)
    adjustment = int(offset[1]) / 1000 if offset else 0
    for row in text.splitlines():
        tags = list(re.finditer(r"\[(\d+):(\d\d(?:[.:]\d{1,3})?)\]", row))
        if not tags:
            continue
        words = row[tags[-1].end():].strip()
        if not words:
            continue
        for tag in tags:
            stamp = int(tag[1]) * 60 + float(tag[2].replace(":", ".")) - adjustment
            lines.append({"text": words, "start": max(0, stamp)})
    lines.sort(key=lambda x: x["start"])
    return lines


def liriqo(net, title, artist):
    args = {"title": title, "artist": artist, "fast": 1} if artist else {"q": title, "fast": 1}
    data = net.get("https://api.liriqo-alfarrizi.my.id/v1/lyrics", args, timeout=24)
    if not isinstance(data, dict) or data.get("error"):
        raise Problem("LiriQo could not resolve this recording.")
    out = []
    for track in [data.get("primary"), *(data.get("tracks") or [])]:
        if not isinstance(track, dict):
            continue
        rows = []
        for line in track.get("timed") or []:
            if not isinstance(line.get("text"), str) or not line["text"].strip() or line.get("isInstrumental"):
                continue
            record = {"text": line["text"]}
            if isinstance(line.get("start"), (int, float)) and isinstance(line.get("end"), (int, float)):
                record.update(start=sec(line["start"]) / 1000, end=sec(line["end"]) / 1000)
                if track.get("nativeWordTiming") and isinstance(line.get("words"), list):
                    record["words"] = [{"text": w["text"], "start": sec(w["start"]) / 1000, "end": sec(w["end"]) / 1000}
                                       for w in line["words"] if isinstance(w, dict) and isinstance(w.get("text"), str)
                                       and all(isinstance(w.get(k), (int, float)) for k in ("start", "end"))]
            rows.append(record)
        if not rows:
            rows = lrc_lines(track.get("lrc") or "") or [{"text": t} for t in (track.get("plain") or "").splitlines() if t.strip()]
        if rows:
            out.append({"source": "LiriQo / " + str(track.get("upstreamProvider") or track.get("provider") or "unknown"),
                        "title": title, "artist": artist, "lines": rows})
    return out


def lrclib(net, title, artist, strict_artist=True):
    args = {"track_name": title}
    if artist and strict_artist:
        args["artist_name"] = artist
    data = net.get("https://lrclib.net/api/search", args)
    out = []
    title_k = key(title)
    artist_k = key(artist)
    for row in data if isinstance(data, list) else []:
        row_t = key(row.get("trackName", ""))
        row_a = key(row.get("artistName", ""))
        if row_t != title_k and not (not strict_artist and title_k and len(title_k) >= 6 and row_t.startswith(title_k)):
            continue
        if strict_artist and artist_k and row_a != artist_k:
            continue
        raw_lyrics = (row.get("syncedLyrics") or "") + "\n" + (row.get("plainLyrics") or "")
        if not strict_artist and not re.search(r"[ぁ-ゖァ-ヺ一-龯々]", raw_lyrics):
            continue
        lines = lrc_lines(row.get("syncedLyrics") or "") or [{"text": s} for s in (row.get("plainLyrics") or "").splitlines() if s.strip()]
        if lines:
            out.append({"source": f"LRCLIB #{row['id']}", "title": row["trackName"],
                        "artist": row.get("artistName"), "lines": lines})
    return out


def jp_aliases(net, title, artist):
    """Look up canonical Japanese track/artist names via iTunes JP for romaji AniSongDB metadata."""
    term = f"{title} {artist}".strip()
    if not term:
        return []
    try:
        data = net.get("https://itunes.apple.com/search", {"term": term, "country": "jp", "entity": "song", "limit": 6}, timeout=10)
    except Problem:
        return []
    out, seen = [], set()
    title_k = key(title)
    for row in (data.get("results") or []) if isinstance(data, dict) else []:
        t = str(row.get("trackName") or "").strip()
        a = str(row.get("artistName") or "").strip()
        if not t:
            continue
        tk = key(t)
        if title_k and tk != title_k and not tk.startswith(title_k) and not title_k.startswith(tk):
            continue
        pair = (t, a)
        if pair not in seen and (t != title or a != artist):
            seen.add(pair)
            out.append(pair)
    return out[:4]


def uta_net_search(net, title, artist):
    """Search Uta-Net by song title and return matching song IDs."""
    if not title or not net.online:
        return []
    url = "https://www.uta-net.com/search/?" + urlencode({"Keyword": title, "Aselect": 2, "Bselect": 1})
    ck = "uta-net-search:" + digest(url.encode())
    saved = net.store.get(ck)
    if isinstance(saved, list):
        return saved
    try:
        with requests.get(url, timeout=(5, 10), stream=True, headers={"User-Agent": "Lyric-MPVmerger/0.1"}) as r:
            if not r.ok:
                return []
            raw = bytearray()
            for chunk in r.iter_content(16384):
                raw.extend(chunk)
                if len(raw) > 1_500_000:
                    break
        html = raw.decode("utf-8-sig", "replace")
    except requests.RequestException:
        return []
    tbody = re.search(r"<tbody[^>]*>(.*?)</tbody>", html, re.S)
    if not tbody:
        net.store.put(ck, [], 3600)
        return []
    title_k = key(title)
    artist_k = key(artist)
    hits = []
    for sid, stitle, sartist in re.findall(
        r'href="/song/(\d+)/"[^>]*>.*?<span[^>]*>([^<]+)</span>.*?href="/artist/\d+/"[^>]*>([^<]+)</a>',
        tbody.group(1), re.S,
    ):
        tk = key(stitle)
        if tk != title_k and not tk.startswith(title_k):
            continue
        rank = (2 if tk == title_k else 1) + (2 if artist_k and key(sartist) == artist_k else 0) + (1 if "tv" in stitle.lower() else 0)
        hits.append((rank, int(sid), stitle.strip(), sartist.strip()))
    hits.sort(reverse=True)
    ids = [h[1] for h in hits[:3]]
    net.store.put(ck, ids, 7 * 86400 if ids else 3600)
    return ids


def candidates(net, title, artist, providers, notes):
    seen = set()
    def emit(rows):
        for row in rows:
            lines = row["lines"]
            if not 1 <= len(lines) <= 600:
                continue
            ident = digest("\n".join(x["text"] for x in lines).encode())
            if ident in seen:
                continue
            seen.add(ident)
            yield row

    found = 0
    for provider in providers:
        try:
            results = {"liriqo": liriqo, "lrclib": lrclib}[provider](net, title, artist)
        except (Problem, TypeError, KeyError, AttributeError) as exc:
            notes.append(str(exc))
            continue
        for row in emit(results):
            found += 1
            yield row

    # Fallback 1: If strict artist lookup missed (e.g. romaji AniSongDB artist vs Japanese tags),
    # try Japanese title/artist aliases via iTunes JP and title-only Japanese LRCLIB lookup.
    if not found:
        for alt_title, alt_artist in jp_aliases(net, title, artist):
            for provider in providers:
                try:
                    results = {"liriqo": liriqo, "lrclib": lrclib}[provider](net, alt_title, alt_artist)
                except (Problem, TypeError, KeyError, AttributeError):
                    continue
                for row in emit(results):
                    found += 1
                    yield row
            if found:
                break
        if "lrclib" in providers:
            try:
                for row in emit(lrclib(net, title, artist, strict_artist=False)):
                    found += 1
                    yield row
            except (Problem, TypeError, KeyError, AttributeError):
                pass

    # Fallback 2: Automatic Uta-Net search when primary lyric APIs have no match.
    if not found:
        for sid in uta_net_search(net, title, artist):
            try:
                for row in emit([uta_net_song(net, sid, title, artist)]):
                    found += 1
                    yield row
            except Problem:
                continue


class UtaNetLines(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.depth = self.reading = self.in_ruby = self.in_rt = 0
        self.content = []
        self._ruby_base = []
        self._ruby_rt = []
        self._line_buf = []
        self._line_rubies = []
        self._all_lines = []

    def _flush_line(self):
        raw = "".join(self._line_buf)
        stripped = raw.strip()
        if stripped:
            lead = len(raw) - len(raw.lstrip())
            rubies = []
            for item in self._line_rubies:
                s = item["start"] - lead
                e = item["end"] - lead
                if 0 <= s < e <= len(stripped) and stripped[s:e] == item["base"] and item["reading"]:
                    rubies.append({"start": s, "end": e, "base": item["base"], "reading": item["reading"]})
            entry = {"text": stripped}
            if rubies:
                entry["ruby"] = rubies
            self._all_lines.append(entry)
        self._line_buf = []
        self._line_rubies = []

    def parsed_lines(self):
        if self._line_buf:
            self._flush_line()
        return list(self._all_lines)

    def handle_starttag(self, tag, attrs):
        if tag == "div":
            if self.depth or dict(attrs).get("id") == "kashi_area":
                self.depth += 1
        elif self.depth and tag == "br":
            self.content.append("\n")
            self._flush_line()
        elif self.depth and tag == "ruby":
            self.in_ruby += 1
            self._ruby_base = []
            self._ruby_rt = []
        elif self.depth and tag == "rt":
            self.reading += 1
            self.in_rt += 1
        elif self.depth and tag == "rp":
            self.reading += 1

    def handle_endtag(self, tag):
        if self.depth and tag == "div":
            self.depth -= 1
            if not self.depth:
                self._flush_line()
        elif tag == "rt" and self.in_rt:
            self.in_rt -= 1
            if self.reading:
                self.reading -= 1
        elif tag == "rp" and self.reading:
            self.reading -= 1
        elif tag == "ruby" and self.in_ruby:
            self.in_ruby -= 1
            base = "".join(self._ruby_base)
            rt = "".join(self._ruby_rt).strip()
            if base and rt:
                cur_len = sum(len(x) for x in self._line_buf)
                start = cur_len - len(base)
                if start >= 0:
                    self._line_rubies.append({"start": start, "end": cur_len, "base": base, "reading": rt})
            self._ruby_base = []
            self._ruby_rt = []

    def handle_data(self, data):
        if not self.depth:
            return
        if self.in_rt:
            self._ruby_rt.append(data)
            return
        if self.reading:
            return
        self.content.append(data)
        if "\n" in data:
            parts = data.split("\n")
            for idx, part in enumerate(parts):
                if part:
                    self._line_buf.append(part)
                    if self.in_ruby:
                        self._ruby_base.append(part)
                if idx < len(parts) - 1:
                    self._flush_line()
        else:
            self._line_buf.append(data)
            if self.in_ruby:
                self._ruby_base.append(data)


def uta_net_song(net, ident, title, artist):
    if not re.fullmatch(r"[1-9]\d{0,8}", str(ident)):
        raise Problem("Invalid Uta-Net song ID in the series configuration.")
    url = f"https://www.uta-net.com/song/{ident}/"
    saved = net.store.get("uta-net-v2:" + url)
    if saved:
        return saved
    if not net.online:
        raise Problem("The configured Uta-Net song is unavailable offline.")
    try:
        with requests.get(url, timeout=(5, 10), stream=True, headers={"User-Agent": "Lyric-MPVmerger/0.1"}) as r:
            r.raise_for_status()
            raw = bytearray()
            for chunk in r.iter_content(16384):
                raw.extend(chunk)
                if len(raw) > 1_500_000:
                    raise Problem("Uta-Net response exceeded the song-page size limit.")
        parser = UtaNetLines()
        parser.feed(raw.decode("utf-8-sig"))
        lines = parser.parsed_lines()
    except (requests.RequestException, UnicodeError) as exc:
        raise Problem("The configured Uta-Net song page is unavailable.") from exc
    if not 1 <= len(lines) <= 600:
        raise Problem("Uta-Net did not return readable lyric lines.")
    result = {"source": f"Uta-Net #{ident}", "url": url, "title": title, "artist": artist, "lines": lines}
    net.store.put("uta-net-v2:" + url, result)
    return result
