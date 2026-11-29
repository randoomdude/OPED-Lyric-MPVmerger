"""Render the saved JSON audit into a local, readable timing report."""

from html import escape
from pathlib import Path

from .state import atomic_write


def clock(seconds):
    cs = round(float(seconds) * 100)
    return f"{cs // 6000}:{cs // 100 % 60:02}.{cs % 100:02}"


def review_html(result):
    title = (result.get("series") or "Episode") + (f" · Episode {result['episode']}" if result.get("episode") else "")
    html = ["""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<style>body{font:16px/1.5 system-ui,sans-serif;background:#faf9f5;color:#192b30;max-width:60rem;margin:2rem auto;padding:0 1rem 3rem}
h1,h2{line-height:1.15}h2{margin-top:2.3rem}table{border-collapse:collapse;width:100%;background:white}
th,td{padding:.47rem .7rem;text-align:left;border-bottom:1px solid #dedfd7}th{background:#e5eee8}
td:first-child{white-space:nowrap;font-variant-numeric:tabular-nums}summary{cursor:pointer;font-weight:600}
details{margin:1rem 0}p{max-width:74ch}small{color:#476064}</style><title>""",
            escape(title), "</title><h1>", escape(title), "</h1><p>OP/ED timing review</p>"]
    placements = result.get("placements", {})
    for slot, row in result.get("alignment", {}).items():
        placement = placements.get(slot, {})
        offset = placement.get("start", 0)
        html.extend(["<h2>", escape(slot), " · ", escape(row.get("title") or placement.get("title") or "Theme"), "</h2>"])
        if placement:
            html.append(f"<p>Recording at {clock(offset)}–{clock(placement['end'])} in the episode "
                        f"({escape(placement['method'])}).</p>")
        if row.get("provider"):
            html.append(f"<p>{escape(row['provider'])} · {escape(row.get('evidence',''))}. "
                        f"{row.get('matched_events',0)} lyric placements. Listen at the listed times to check them.</p>")
        if row.get("reason"):
            html.append("<p>" + escape(row["reason"]) + "</p>")
        if row.get("matches"):
            has_eng = any(cue.get("english") for cue in row["matches"])
            head = "<th>English</th>" if has_eng else ""
            html.append(f"<table><thead><tr><th>Episode time</th><th>Source line</th><th>Lyric</th>{head}</tr></thead><tbody>")
            for cue in row["matches"]:
                eng_td = f"<td>{escape(cue.get('english',''))}</td>" if has_eng else ""
                html.append(f"<tr><td>{clock(offset+cue['start'])}–{clock(offset+cue['end'])}</td>"
                            f"<td>{int(cue['line'])}</td><td>{escape(cue.get('text',''))}</td>{eng_td}</tr>")
            html.append("</tbody></table>")
        gaps = row.get("unmatched_audio_ranges", [])
        if gaps:
            html.append(f"<details open><summary>Vocal evidence without a matched line ({len(gaps)})</summary><p>")
            html.append(" · ".join(f"{clock(offset+a)}–{clock(offset+b)}" for a, b in gaps))
            html.append("</p><small>Listen for missing lyrics. The detector can also respond to dialogue or accompaniment, "
                        "and can miss singing entirely.</small></details>")
        unused = row.get("unplaced_source_lines", [])
        if unused:
            html.append(f"<details><summary>Source lines left unplaced ({len(unused)})</summary>"
                        "<p>The TV edit can omit full-song verses or repeat a chorus.</p><ol>")
            for line in unused:
                html.append(f"<li value=\"{int(line['line'])}\">{escape(line['text'])}</li>")
            html.append("</ol></details>")
    for track in result.get("tracks", []):
        if track["origin"] != "automatic draft":
            html.append(f"<p>{escape(track['slot'])} · {escape(track['title'])} · {escape(track['origin'])}.</p>")
    if result.get("notes"):
        html.append("<details><summary>Lookup details</summary><ul>")
        html.extend("<li>" + escape(note) + "</li>" for note in result["notes"])
        html.append("</ul></details>")
    html.append("</html>")
    return "".join(html)


def write_review(path, data):
    target = Path(path).with_suffix(".html")
    atomic_write(target, review_html(data).encode("utf-8"))
    return target
