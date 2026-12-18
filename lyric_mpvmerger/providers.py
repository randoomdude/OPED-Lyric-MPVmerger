from __future__ import annotations

import html as html_lib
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


def split_compound_title(text):
    parts = [text.strip()]
    for chunk in re.split(r"\s+[-–—/]\s+|\s*[()（）「」『』【】]\s*", text):
        cleaned = chunk.strip()
        if cleaned and cleaned not in parts:
            parts.append(cleaned)
    return parts


def split_title_variants(raw_title):
    cleaned = re.sub(r"\s+", " ", str(raw_title or "")).strip().strip('"“”')
    if not cleaned:
        return "", []
    match = re.fullmatch(r"(.+?)\s*\(([^()]+)\)", cleaned)
    if not match:
        return cleaned, []
    outer = match.group(1).strip()
    inner = match.group(2).strip()
    # Ignore edition/version suffixes like "(TV Size)" or "(ver. 2)" as alternate titles
    if not inner or re.fullmatch(r"(?:tv\s*(?:size|ver\.?|edit)|ver\.?\s*\d*|eps?\.?\s*[\d,-]+|dub|japanese|english)", inner, re.I):
        return cleaned, []
    alts = [x for x in (inner, cleaned) if x and key(x) != key(outer)]
    return outer or cleaned, alts


def split_artist_variants(raw_artist):
    cleaned = re.sub(r"\s+", " ", str(raw_artist or "")).strip()
    if not cleaned:
        return "", []
    alts = []
    for inner in re.findall(r"\(([^()]+)\)", cleaned):
        item = inner.strip()
        if not item or re.match(r"^(?:cv\s*[:.]|feat\.?|ft\.?|eps?\.?\s*[\d,-]+)", item, re.I):
            continue
        if item not in alts:
            alts.append(item)
    primary = re.sub(r"\s*\([^()]+\)", "", cleaned).strip() or cleaned
    alts = [a for a in alts if key(a) != key(primary)]
    return primary, alts


def parse_episode_ranges(text):
    if not text:
        return []
    m = re.search(r"\beps?\.?\s*([0-9,\s-]+)", text, re.I)
    if not m:
        return []
    ranges = []
    for part in m.group(1).split(","):
        part = part.strip()
        if not part:
            continue
        rm = re.fullmatch(r"(\d+)\s*-\s*(\d*)", part)
        if rm:
            start = int(rm.group(1))
            end = int(rm.group(2)) if rm.group(2) else None
            ranges.append((start, end))
        elif part.isdigit():
            ep = int(part)
            ranges.append((ep, ep))
    return ranges


def episode_in_ranges(episode, ranges):
    if not episode or not ranges:
        return False
    for start, end in ranges:
        if episode >= start and (end is None or episode <= end):
            return True
    return False


def parse_mal_themes_html(page_html):
    """Parse OP and ED song metadata from a MyAnimeList anime page."""
    result = []
    op_match = re.search(r'<div[^>]+class="[^"]*js-theme-songs\s+(?:opnening|opening)[^"]*"[^>]*>', page_html, re.I)
    ed_match = re.search(r'<div[^>]+class="[^"]*js-theme-songs\s+ending[^"]*"[^>]*>', page_html, re.I)
    sections = []
    if op_match:
        # MAL embeds a streaming-links popup <table> before the opening songs <table>, so slice up to the ending section.
        end_pos = ed_match.start() if ed_match and ed_match.start() > op_match.end() else len(page_html)
        sections.append(("OP", page_html[op_match.end():end_pos]))
    if ed_match:
        tail = page_html[ed_match.end():]
        table_end = tail.find("</table>")
        sections.append(("ED", tail[:table_end + 8] if table_end >= 0 else tail[:12000]))

    for slot, block in sections:
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", block, re.S | re.I):
            if "theme-song-artist" not in tr and "theme-song-title" not in tr:
                continue
            artist_m = re.search(r'<span[^>]+class="[^"]*theme-song-artist[^"]*"[^>]*>(.*?)</span>', tr, re.S | re.I)
            if not artist_m:
                continue
            artist = html_lib.unescape(re.sub(r"<[^>]+>", "", artist_m.group(1)))
            artist = re.sub(r"^\s*by\s+", "", artist, flags=re.I)
            artist = re.sub(r"\s+", " ", artist).strip()
            artist, alt_artists = split_artist_variants(artist)
            ep_m = re.search(r'<span[^>]+class="[^"]*theme-song-episode[^"]*"[^>]*>(.*?)</span>', tr, re.S | re.I)
            ep_text = html_lib.unescape(re.sub(r"<[^>]+>", "", ep_m.group(1))) if ep_m else ""

            title_m = re.search(r'<span[^>]+class="[^"]*theme-song-title[^"]*"[^>]*>(.*?)</span>', tr, re.S | re.I)
            if title_m:
                raw_title = html_lib.unescape(re.sub(r"<[^>]+>", "", title_m.group(1)))
            else:
                before_artist = tr[:artist_m.start()]
                before_artist = re.sub(r'<span[^>]+class="[^"]*theme-song-index[^"]*"[^>]*>.*?</span>', "", before_artist, flags=re.S | re.I)
                before_artist = html_lib.unescape(re.sub(r"<[^>]+>", " ", before_artist))
                quoted = re.search(r'"([^"]+)"', before_artist)
                raw_title = quoted.group(1) if quoted else before_artist
            raw_title = re.sub(r"^\s*\d+\s*:\s*", "", raw_title).strip()
            title, alt_titles = split_title_variants(raw_title)
            if not title:
                continue
            song = {
                "slot": slot,
                "title": title,
                "artist": artist,
                "audio": "",
                "source": "MyAnimeList",
            }
            if alt_titles:
                song["alt_titles"] = alt_titles
            if alt_artists:
                song["alt_artists"] = alt_artists
            ep_ranges = parse_episode_ranges(ep_text)
            if ep_ranges:
                song["episodes"] = ep_ranges
            if not any(s["slot"] == slot and key(s["title"]) == key(title) and key(s["artist"]) == key(artist) for s in result):
                result.append(song)
    return result


def mal_themes(net, mal):
    ck = f"mal-themes-v1:{int(mal)}"
    saved = net.store.get(ck)
    if isinstance(saved, list):
        return saved
    if not net.online:
        return []
    url = f"https://myanimelist.net/anime/{int(mal)}"
    try:
        with requests.get(url, timeout=(5, 12), stream=True,
                          headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Lyric-MPVmerger/0.1"}) as r:
            if not r.ok:
                return []
            raw = bytearray()
            for chunk in r.iter_content(32768):
                raw.extend(chunk)
                if len(raw) > 2_500_000:
                    break
        page_html = raw.decode("utf-8-sig", "replace")
    except requests.RequestException:
        return []
    parsed = parse_mal_themes_html(page_html)
    net.store.put(ck, parsed, 86400 if parsed else 1800)
    return parsed


def themes(net, mal):
    result = []
    anisong_err = None
    try:
        rows = net.get("https://anisongdb.com/api/mal_ids_request", body={"mal_ids": [mal]})
        if isinstance(rows, list):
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
        else:
            anisong_err = Problem("AniSongDB has no usable song list for this series.")
    except Problem as exc:
        anisong_err = exc

    present_slots = {s["slot"] for s in result}
    if len(present_slots) < 2:
        fallback = mal_themes(net, mal)
        for song in fallback:
            if song["slot"] not in present_slots:
                result.append(dict(song))

    if not result and anisong_err is not None:
        raise anisong_err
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
        raw_track = row.get("trackName", "")
        row_t = key(raw_track)
        row_a = key(row.get("artistName", ""))
        if strict_artist and artist_k and row_a != artist_k:
            continue
        exact_artist = bool(artist_k and row_a == artist_k)
        title_matched = (
            row_t == title_k
            or (exact_artist and any(key(part) == title_k for part in split_compound_title(raw_track)))
            or (not strict_artist and title_k and len(title_k) >= 6 and row_t.startswith(title_k))
        )
        if not title_matched:
            continue
        raw_lyrics = (row.get("syncedLyrics") or "") + "\n" + (row.get("plainLyrics") or "")
        if not strict_artist and not re.search(r"[ぁ-ゖァ-ヺ一-龯々]", raw_lyrics):
            continue
        lines = lrc_lines(row.get("syncedLyrics") or "") or [{"text": s} for s in (row.get("plainLyrics") or "").splitlines() if s.strip()]
        if lines:
            out.append({"source": f"LRCLIB #{row['id']}", "title": row["trackName"],
                        "artist": row.get("artistName"), "lines": lines})
    return out


_JP_RE = re.compile(r"[ぁ-ゖァ-ヺ一-龯々]")
_NOISE_TRACK_RE = re.compile(r"(?:カラオケ|カバー|オルゴール|\bcover\b|\binstrumental\b|\boff\s*vocal\b)", re.I)


def mal_song_aliases(net, mal, slot, title, artist):
    """Lazily fetch Japanese title/artist aliases from MyAnimeList for a song."""
    if not mal or not getattr(net, "online", False):
        return [], []
    rows = mal_themes(net, mal)
    if slot:
        slot_rows = [r for r in rows if r.get("slot") == slot]
    else:
        slot_rows = list(rows)
    if not slot_rows:
        return [], []
    title_k = key(title)
    artist_k = key(artist)
    matched = []
    for row in slot_rows:
        row_titles = [row.get("title", ""), *(row.get("alt_titles") or [])]
        row_artists = [row.get("artist", ""), *(row.get("alt_artists") or [])]
        if title_k and any(key(t) == title_k for t in row_titles if t):
            matched.append(row)
        elif artist_k and any(key(a) == artist_k for a in row_artists if a):
            matched.append(row)
    if not matched and len(slot_rows) == 1:
        matched = slot_rows
    extra_titles, extra_artists = [], []
    for row in matched:
        for t in [row.get("title", ""), *(row.get("alt_titles") or [])]:
            if t and all(key(t) != key(x) for x in [title, *extra_titles]):
                extra_titles.append(t)
        for a in [row.get("artist", ""), *(row.get("alt_artists") or [])]:
            if a and all(key(a) != key(x) for x in [artist, *extra_artists]):
                extra_artists.append(a)
    return extra_titles, extra_artists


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
        if not t or _NOISE_TRACK_RE.search(t):
            continue
        tk = key(t)
        is_jp = bool(_JP_RE.search(t))
        if not is_jp and title_k and tk != title_k and not tk.startswith(title_k) and not title_k.startswith(tk):
            continue
        pair = (t, a)
        if pair not in seen and (t != title or a != artist):
            seen.add(pair)
            out.append(pair)
    return out[:4]


def _uta_net_query(net, keyword, bselect):
    url = "https://www.uta-net.com/search/?" + urlencode({"Keyword": keyword, "Aselect": 2, "Bselect": bselect})
    ck = "uta-net-search-v2:" + digest(url.encode())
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
    rows = []
    if tbody:
        for sid, stitle, sartist in re.findall(
            r'href="/song/(\d+)/"[^>]*>.*?<span[^>]*>([^<]+)</span>.*?href="/artist/\d+/"[^>]*>([^<]+)</a>',
            tbody.group(1), re.S,
        ):
            rows.append((int(sid), stitle.strip(), sartist.strip()))
    net.store.put(ck, rows, 7 * 86400 if rows else 3600)
    return rows


def uta_net_search(net, title, artist, alt_artists=None):
    """Search Uta-Net by song title (with symbol-stripped fallback) and return ranked song IDs."""
    if not title or not getattr(net, "online", False):
        return []
    keywords = [title]
    stripped = re.sub(r"[♡♥☆★♪♫!！?？。、・〜～]", "", title).strip()
    if stripped and stripped != title:
        keywords.append(stripped)
    artist_keys = {key(a) for a in [artist, *(alt_artists or [])] if a}
    hits = []
    seen_ids = set()
    for kw in keywords:
        title_k = key(kw)
        if not title_k:
            continue
        bselects = [3, 1] if len(title_k) <= 2 else [1, 3]
        for bselect in bselects:
            rows = _uta_net_query(net, kw, bselect)
            for sid, stitle, sartist in rows:
                if sid in seen_ids:
                    continue
                tk = key(stitle)
                exact_title = tk == title_k
                prefix_title = len(title_k) >= 2 and tk.startswith(title_k)
                if not exact_title and not prefix_title:
                    continue
                exact_artist = bool(artist_keys and key(sartist) in artist_keys)
                rank = (3 if exact_title else 1) + (4 if exact_artist else 0) + (1 if "tv" in stitle.lower() else 0)
                seen_ids.add(sid)
                hits.append((rank, sid, stitle, sartist))
            if hits:
                break
        if hits:
            break
    hits.sort(reverse=True)
    return [h[1] for h in hits[:3]]


def candidates(net, title, artist, providers, notes, alt_titles=None, alt_artists=None, mal_id=None, slot=None):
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

    search_titles = [title]
    for alt in (alt_titles or []):
        if alt and all(key(alt) != key(existing) for existing in search_titles):
            search_titles.append(alt)

    search_artists = [a for a in [artist, *(alt_artists or [])] if a]

    found = 0
    for q_title in search_titles:
        for provider in providers:
            try:
                results = {"liriqo": liriqo, "lrclib": lrclib}[provider](net, q_title, artist)
            except (Problem, TypeError, KeyError, AttributeError) as exc:
                notes.append(str(exc))
                continue
            for row in emit(results):
                found += 1
                yield row
        if found:
            break

    # Fallback 1: Pull Japanese title/artist aliases from MyAnimeList (when mal_id is known)
    # and iTunes JP, then retry LRCLIB / providers before falling back to Uta-Net.
    if not found:
        mal_titles, mal_artists = mal_song_aliases(net, mal_id, slot, title, artist)
        for mt in mal_titles:
            if all(key(mt) != key(existing) for existing in search_titles):
                search_titles.append(mt)
        for ma in mal_artists:
            if all(key(ma) != key(existing) for existing in search_artists):
                search_artists.append(ma)

        alias_pairs = []
        for mt in mal_titles:
            for ma in (mal_artists or [artist]):
                alias_pairs.append((mt, ma))
        for alt_title, alt_artist in jp_aliases(net, title, artist):
            alias_pairs.append((alt_title, alt_artist))
            if all(key(alt_title) != key(existing) for existing in search_titles):
                search_titles.append(alt_title)
            if alt_artist and all(key(alt_artist) != key(existing) for existing in search_artists):
                search_artists.append(alt_artist)

        for alt_title, alt_artist in alias_pairs:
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
        if not found and "lrclib" in providers:
            for q_title in search_titles:
                try:
                    for row in emit(lrclib(net, q_title, artist, strict_artist=False)):
                        found += 1
                        yield row
                except (Problem, TypeError, KeyError, AttributeError):
                    pass
                if found:
                    break

    # Fallback 2: Automatic Uta-Net search (prioritizing Japanese-script titles first).
    if not found:
        ordered_titles = sorted(search_titles, key=lambda t: (0 if _JP_RE.search(t) else 1))
        for q_title in ordered_titles:
            for sid in uta_net_search(net, q_title, artist, alt_artists=search_artists):
                try:
                    for row in emit([uta_net_song(net, sid, q_title, artist)]):
                        found += 1
                        yield row
                except Problem:
                    continue
            if found:
                break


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
