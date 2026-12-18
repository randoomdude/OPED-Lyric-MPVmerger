import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import Mock
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from lyric_mpvmerger.alignment import align, roman
from lyric_mpvmerger.engine import Resolver, request_id
from lyric_mpvmerger.evidence import caption_tokens
from lyric_mpvmerger.fingerprint import RATE, locate, signature
from lyric_mpvmerger.media import Media, chapter_windows, episode_name, identify
from lyric_mpvmerger.providers import UtaNetLines, candidates, liriqo, lrc_lines
from lyric_mpvmerger.review import review_html
from lyric_mpvmerger.singing import _attach_words, force
from lyric_mpvmerger.state import Problem, Store
from lyric_mpvmerger.subtitles import HEADER, karaoke_text, render, shift_script
from lyric_mpvmerger.translate import clean_for_translation, translate_cues


class EngineTests(unittest.TestCase):
    def test_stream_ed_before_mislabeled_credits(self):
        resolver = Resolver.__new__(Resolver)
        resolver.media = Media("http://localhost/episode", 1420, "0:1", [], {"ED": (1325, 1413)})
        resolver.windows = resolver.media.chapters
        resolver.retry_stream = False
        resolver.notes = []
        rng = np.random.default_rng(10)
        ref = rng.normal(size=(1780, 24)).astype("f")
        ref /= np.linalg.norm(ref, axis=1, keepdims=True)
        tail = np.zeros((9600, 24), dtype="f")
        tail[1892:1892 + len(ref)] = ref
        resolver.reference = Mock(return_value=(ref, 89))
        resolver._sample_ranges = Mock(side_effect=[[(1319, tail[-2000:])], [(940, tail)]])
        result = resolver.placement("ED", [{"audio": "reference"}])
        self.assertEqual(result[4], "audio fingerprint")
        self.assertAlmostEqual(result[1], 1034.6)
        self.assertEqual(resolver._sample_ranges.call_args.args[0], [(940, 480)])

    def test_release_and_season(self):
        self.assertEqual(episode_name("[Group] Some Show - 08v2 (1080p) [abc].mkv"), ("Some Show", 8))
        self.assertEqual(episode_name("Some.Show.S02E08.name.mkv"), ("Some Show Season 2", 8))
        self.assertEqual(episode_name("opaque.webm"), ("", 0))

    def test_chapter_bounds(self):
        self.assertEqual(chapter_windows([dict(title="Opening", time=10), dict(title="Part A", time=100)], 200), {"OP": (10, 100)})
        self.assertEqual(chapter_windows([dict(title="Episode", time=0)], 1430), {})

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is required for the Matroska timestamp regression")
    def test_japanese_captions_use_song_relative_times(self):
        with tempfile.TemporaryDirectory() as folder:
            subtitles = Path(folder) / "ja.srt"
            media = Path(folder) / "test.mkv"
            subtitles.write_text("1\n00:00:09,000 --> 00:00:10,500\n窓辺の夜\n\n"
                                 "2\n00:00:13,000 --> 00:00:14,500\n緑の扉\n", encoding="utf-8")
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=32x32:r=1:d=16",
                            "-i", str(subtitles), "-c:v", "ffv1", "-c:s", "srt", str(media)], check=True, capture_output=True)
            _, events = caption_tokens(Media(str(media), 16, "", [1], {}), {}, 8, 7)[0]
            self.assertEqual([(c["start"], c["end"]) for c in events], [(1, 2.5), (5, 6.5)])

    def test_opaque_stream_isolation(self):
        m = Media("http://127.0.0.1/stream", 100, "0:1", [], {})
        self.assertIsNone(request_id(m, {}))
        self.assertNotEqual(request_id(m, {"session": "1"}), request_id(m, {"session": "2"}))
        self.assertEqual(identify("http://localhost/file/11?filename=Test%20show%20-%2003.mkv&token=private", ""), ("Test show", 3))
        st1 = Media(f"http://127.0.0.1:11470/{'a'*40}/0?tr=one", 1420, "0:1", [], {})
        st2 = Media(f"http://127.0.0.1:11470/{'A'*40}/0?tr=two", 1420, "0:1", [], {})
        self.assertIsNotNone(request_id(st1, {}))
        self.assertEqual(request_id(st1, {"session": "s1"}), request_id(st2, {"session": "s2"}))

    def test_hint_filename_never_includes_stream_query_token(self):
        self.assertEqual(identify("http://localhost/api/stream/batch%2F%5Bx%5D%20Blue%20Night%20-%2008v2.mkv?token=secret", ""), ("Blue Night", 8))

    def test_stremio_loopback_stats_name(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import json, threading
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass
            def do_GET(self):
                body = json.dumps({"streamName": "Batch/[SubsPlease] Reiwa no Dara-san - 05 (1080p).mkv"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        with HTTPServer(("127.0.0.1", 0), Handler) as srv:
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                url = f"http://127.0.0.1:{srv.server_port}/{'a'*40}/0?tr=udp%3A%2F%2Fexample"
                self.assertEqual(identify(url, "Stremio"), ("Reiwa no Dara-san", 5))
            finally:
                srv.shutdown()

    def test_loopback_content_disposition_name(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass
            def do_HEAD(self):
                self.send_response(200)
                self.send_header("Content-Disposition", 'inline; filename="[SubsPlease] Magical Explorer - 08 (1080p).mkv"')
                self.end_headers()
        with HTTPServer(("127.0.0.1", 0), Handler) as srv:
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                url = f"http://127.0.0.1:{srv.server_port}/api/v1/directstream/stream?id=abc123&token=xyz"
                self.assertEqual(identify(url, ""), ("Magical Explorer", 8))
            finally:
                srv.shutdown()

    def test_provider_fallback_after_unavailable_service(self):
        class Net:
            online = False
            def get(self, url, *args, **kwargs):
                if "liriqo" in url:
                    raise Problem("temporarily unavailable")
                return [dict(id=99, trackName="A", artistName="B", syncedLyrics="[00:03.20]夜空", plainLyrics=None)]
        notes = []
        found = list(candidates(Net(), "A", "B", ["liriqo","lrclib"], notes))
        self.assertEqual(found[0]["lines"][0], {"text": "夜空", "start": 3.2})
        self.assertEqual(notes, ["temporarily unavailable"])

    def test_lrclib_title_fallback_matches_japanese_artist_tags(self):
        class Net:
            online = False
            def get(self, url, params=None, *args, **kwargs):
                if "itunes" in url:
                    return {"results": [{"trackName": "Suffer", "artistName": "岡崎体育"}]}
                if "lrclib" in url:
                    if (params or {}).get("artist_name") == "岡崎体育":
                        return [dict(id=77, trackName="Suffer", artistName="岡崎体育", plainLyrics="夜明けまで\n走るだけ")]
                    if "artist_name" not in (params or {}):
                        return [dict(id=88, trackName="GORI", artistName="真白(CV.花澤香菜)", plainLyrics="ゴリゴリ\nダンス")]
                return []
        found1 = list(candidates(Net(), "Suffer", "Taiiku Okazaki", ["lrclib"], []))
        self.assertEqual(found1[0]["source"], "LRCLIB #77")
        found2 = list(candidates(Net(), "GORI", "Kana Hanazawa", ["lrclib"], []))
        self.assertEqual(found2[0]["source"], "LRCLIB #88")

    def test_public_page_reads_only_lyric_element(self):
        parser = UtaNetLines()
        parser.feed('<title>No</title><div id="kashi_area">青<ruby>空<rt>そら</rt></ruby><br/>星</div><p>No</p>')
        self.assertEqual("".join(parser.content), "青空\n星")

    def test_report_escapes_lyrics_and_shows_episode_time(self):
        page = review_html({"series":"Test","episode":1,"placements":{"OP":{"start":50,"end":140,"title":"Song","method":"chapter"}},
                            "alignment":{"OP":{"matches":[dict(start=1.2,end=4,line=1,text="<tag>")]}}})
        self.assertIn("0:51.20", page)
        self.assertIn("&lt;tag&gt;", page)
        self.assertNotIn("<tag>", page)

    def test_timed_units_and_attribution(self):
        class MockNet:
            def get(self, *args, **kwargs):
                return {"tracks": [dict(provider="test", nativeWordTiming=True, timed=[
                    {"text": "夕空", "start": 1250, "end": 2060,
                     "words": [{"text": "夕空", "start": 1250, "end": 2060}]}])]}
        c = liriqo(MockNet(), "A", "B")[0]
        self.assertEqual(c["source"], "LiriQo / test")
        self.assertEqual(c["lines"][0]["words"][0]["start"], 1.25)
        self.assertEqual(lrc_lines("[offset:100]\n[00:01.10][00:02.10]星"), [dict(text="星", start=1), dict(text="星", start=2)])

    def test_karaoke_preserves_real_gaps(self):
        line = dict(text="AB", start=5, end=8, words=[dict(text="A", start=5, end=5.5), dict(text="B", start=6, end=8)])
        self.assertEqual(karaoke_text(dict(line=line, start=10, end=13)), r"{\kt0\kf50}A{\kt100\kf200}B")
        # Leading punctuation keeps exact word timings, and wordless lines get a smooth line sweep.
        quoted = dict(text="「特別だよ」って", start=0.0, end=2.0)
        spans = [[i * .1, (i + 1) * .1, 0.0] for i in range(len(roman(quoted["text"])))]
        _attach_words(quoted, spans)
        self.assertTrue(quoted.get("words") and quoted["words"][0]["text"].startswith("「"))
        self.assertIn(r"\kf", karaoke_text(dict(line=quoted, start=0.0, end=2.0)))
        plain_line = dict(text="Under the broken sky", start=1.0, end=4.0)
        self.assertEqual(karaoke_text(dict(line=plain_line, start=1.0, end=4.0)), r"{\kt0\kf300}Under the broken sky")

    def test_draft_source_can_skip_repeat_and_reorder(self):
        source = [dict(text=t) for t in ("眠っている白い時計", "青い風が吹いている", "窓辺に夜が降りてくる", "古い地図をたたむ")]
        evidence = [dict(start=i*3, end=i*3+2, text=t) for i, t in enumerate(
            ("窓辺に夜が降りてくる", "青い風が吹いている", "まったく別の言葉だよ", "青い風が吹いている"))]
        cues, report = align(source, evidence, 14)
        self.assertEqual([c["source_line"] for c in cues], [3, 2, 2])
        self.assertEqual([x["line"] for x in report["unplaced_source_lines"]], [1, 4])
        self.assertEqual(report["unmatched_audio_ranges"], [[6, 8]])
        self.assertEqual([c["line"]["text"] for c in cues], [source[i]["text"] for i in (2, 1, 1)])

    def test_filter_and_shift_retains_ruby_layout(self):
        script = HEADER + "Dialogue: 0,0:00:05.00,0:00:07.01,Default,,0,0,0,,ordinary dialogue\n"
        script += "Dialogue: 1,0:00:05.00,0:00:07.01,OPED_Lyrics_,,0,0,0,," + r"{\pos(200,30)}テスト, lyrics" + "\n"
        result, count = shift_script(script, 10.2, (5, 8), "merger")
        self.assertEqual(count, 1)
        self.assertNotIn("ordinary dialogue", result)
        self.assertIn(r"{\pos(200,30)}テスト, lyrics", result)
        self.assertIn("0:00:15.20,0:00:17.21", result)

    def test_fingerprint_shift_ambiguity_and_changed_cut(self):
        rng = np.random.default_rng(125)
        def music():
            f = np.repeat(rng.integers(110, 1700, 100), RATE // 10)
            return (16000 * np.sin(2 * np.pi * np.cumsum(f) / RATE)).astype("<i2")
        a, b = music(), music()
        ref = signature(a.tobytes())
        self.assertAlmostEqual(locate(ref, signature(np.r_[b, a, b].tobytes()))[0], 10, delta=.06)
        self.assertIsNone(locate(ref, signature(np.r_[a, b, a].tobytes())))
        self.assertIsNone(locate(ref, signature(np.r_[b, a[:32000], b[32000:]].tobytes())))

    def test_ctc_allows_blank_between_repeated_letters(self):
        vocab = {"a": 1, "[PAD]": 3}
        scores = np.full((50, 4), -10.)
        scores[:, 3] = 0
        for t in (10, 28):
            scores[t:t+3, 3] = -10
            scores[t:t+3, 1] = 0
        spans, support = force(scores, vocab, "aa", 0, 1)
        self.assertLess(spans[0][1], spans[1][0])
        self.assertGreater(support, .9)

    def test_sung_romanization_handles_ruby_and_song_readings(self):
        self.assertEqual(roman("閃光、宇宙(そら)を穿いて"), roman("閃光、そらを穿いて"))
        self.assertTrue(roman("聞ーいーてーナーイー").startswith("kiite"))
        self.assertEqual(roman("日向ぼっこ"), "hinatabokko")
        self.assertEqual(roman("古の禁足地"), "inishienokinsokuchi")
        self.assertIn("kimi", roman("傷だらけの君癒せるRemedy"))

    def test_concurrent_store_creation_and_atomic_tracks(self):
        with tempfile.TemporaryDirectory() as temp:
            def use(i):
                s = Store(temp)
                try:
                    s.put(str(i), i)
                    return s.write_ass("日本語")
                finally:
                    s.db.close()
            with ThreadPoolExecutor(6) as ex:
                paths = list(ex.map(use, range(12)))
            self.assertEqual(len(set(paths)), 1)
            self.assertEqual(Path(paths[0]).read_text(encoding="utf-8-sig"), "日本語")

    def test_english_translation_rendering_and_caching(self):
        from unittest.mock import patch
        self.assertEqual(clean_for_translation("異界現世(あちこち) 聞ーいーてー"), "異界現世 聞いて")
        with tempfile.TemporaryDirectory() as temp:
            store = Store(temp)
            try:
                settings = dict(online=True, english=True, english_position="bottom", translator="google",
                                translator_url="", translator_model="", translator_api_key="",
                                karaoke=True, furigana=True)
                cues = [
                    dict(start=1.0, end=4.0, line=dict(text="青い風が吹いている")),
                    dict(start=4.5, end=7.0, line=dict(text="Under the broken sky")),
                ]
                with patch("lyric_mpvmerger.translate._google_translate_batch", return_value=["A blue wind is blowing"]) as mocked:
                    translate_cues(cues, settings, store)
                    self.assertEqual(cues[0].get("english"), "A blue wind is blowing")
                    self.assertNotIn("english", cues[1])
                    mocked.assert_called_once()
                    # Second call hits SQLite cache without calling Google again.
                    cues2 = [dict(start=1.0, end=4.0, line=dict(text="青い風が吹いている"))]
                    translate_cues(cues2, settings, store)
                    self.assertEqual(cues2[0].get("english"), "A blue wind is blowing")
                    mocked.assert_called_once()
                ass = render(cues, settings)
                self.assertIn("Style: English,", ass)
                self.assertIn(r"{\an2\pos(640,694)", ass)
                self.assertIn("A blue wind is blowing", ass)
                # Japanese-only mode omits English lines.
                jp_only = render(cues, {**settings, "japanese": True, "english": False})
                self.assertIn(",Lyrics,", jp_only)
                self.assertNotIn(",English,", jp_only)
                # English-only mode omits Japanese/furigana and still shows already-English lyrics.
                en_only = render(cues, {**settings, "japanese": False, "english": True})
                self.assertNotIn(",Lyrics,", en_only)
                self.assertNotIn(",Reading,", en_only)
                self.assertIn("A blue wind is blowing", en_only)
                self.assertIn("Under the broken sky", en_only)
                # Neither mode produces no Dialogue events.
                none_ass = render(cues, {**settings, "japanese": False, "english": False})
                self.assertNotIn("Dialogue:", none_ass)
                # Font size settings take effect immediately during render.
                big_ass = render(cues, {**settings, "japanese_font_size": 52, "english_font_size": 46})
                self.assertIn(r"\fs52}", big_ass)
                self.assertIn(r"\fs46}", big_ass)
            finally:
                store.db.close()

    def test_onnx_model_discovery_and_config_validation(self):
        import json
        from unittest.mock import patch
        from lyric_mpvmerger.model_files import REVISION
        from lyric_mpvmerger.onnx_inference import find_onnx_model
        from lyric_mpvmerger.state import config

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "portable"
            store_dir = Path(tmp) / "appdata"
            p_dir = root / "models" / REVISION
            s_dir = store_dir / "models" / REVISION
            p_dir.mkdir(parents=True)
            s_dir.mkdir(parents=True)
            (p_dir / "vocab.json").write_text("{}", encoding="utf-8")
            (s_dir / "vocab.json").write_text("{}", encoding="utf-8")
            # Write > 1MB stub files so size guard passes
            (p_dir / "model_fp16.onnx").write_bytes(b"0" * 1_100_000)
            (s_dir / "model_fp32.onnx").write_bytes(b"0" * 1_100_000)
            with patch("lyric_mpvmerger.onnx_inference.ROOT", root), \
                 patch("lyric_mpvmerger.onnx_inference.available_providers", return_value=["DmlExecutionProvider", "CPUExecutionProvider"]):
                found = find_onnx_model(store_dir, {"inference_device": "auto", "inference_precision": "auto"})
                self.assertIsNotNone(found)
                self.assertEqual(found[0], p_dir / "model_fp16.onnx")
                # Explicit fp32 resolves model_fp32.onnx from store_dir even when portable root has fp16
                found32 = find_onnx_model(store_dir, {"inference_device": "auto", "inference_precision": "fp32"})
                self.assertEqual(found32[0], s_dir / "model_fp32.onnx")
            cfg_file = Path(tmp) / "cfg.json"
            cfg_file.write_text(json.dumps({
                "inference_device": "gpu",
                "inference_precision": "fp16",
                "daemon_idle_seconds": 120,
                "preload_model": False,
            }), encoding="utf-8")
            loaded = config(cfg_file)
            self.assertEqual(loaded["inference_device"], "gpu")
            self.assertEqual(loaded["daemon_idle_seconds"], 120)
            self.assertFalse(loaded["preload_model"])

    def test_persistent_daemon_residency_and_shutdown(self):
        import threading
        import time
        from unittest.mock import patch
        from lyric_mpvmerger import daemon as dmod

        class FakeEngine:
            def __init__(self, model_path, settings):
                self.model_path = model_path
                self.loaded = False
                self.provider = "DmlExecutionProvider"
                self.load_seconds = 0.05
                self.requests = 0

            def ensure_loaded(self):
                self.loaded = True

            def unload(self):
                self.loaded = False

            def infer(self, pcm_bytes):
                self.ensure_loaded()
                self.requests += 1
                return b"\x00" * 128

        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp)
            fake_model = store_dir / "model_fp16.onnx"
            fake_model.write_bytes(b"0" * 1_100_000)
            settings = {"inference_device": "auto", "inference_precision": "auto",
                        "daemon_idle_seconds": 60, "preload_model": True}
            with patch.object(dmod, "find_onnx_model", return_value=(fake_model, store_dir / "vocab.json")), \
                 patch.object(dmod, "OnnxSingingEngine", FakeEngine):
                t = threading.Thread(target=dmod.run_daemon, args=(settings, store_dir), daemon=True)
                t.start()
                try:
                    for _ in range(40):
                        st = dmod.daemon_status(store_dir)
                        if st and st.get("loaded"):
                            break
                        time.sleep(0.05)
                    st = dmod.daemon_status(store_dir)
                    self.assertIsNotNone(st)
                    self.assertTrue(st["loaded"])
                    self.assertEqual(st["provider"], "DmlExecutionProvider")
                    out1 = dmod.infer_via_daemon(b"\x00" * 2000, settings, store_dir)
                    out2 = dmod.infer_via_daemon(b"\x00" * 2000, settings, store_dir)
                    self.assertEqual(len(out1), 128)
                    self.assertEqual(len(out2), 128)
                    st2 = dmod.daemon_status(store_dir)
                    self.assertEqual(st2["requests"], 2)
                finally:
                    dmod.stop_daemon(store_dir)
                    t.join(timeout=3)
                self.assertIsNone(dmod.daemon_status(store_dir))

    def test_morphological_furigana_and_okurigana_stripping(self):
        from lyric_mpvmerger.readings import analyze_line, has_mecab
        self.assertTrue(has_mecab())

        def ruby_map(text, explicit=None):
            clean, segs = analyze_line(text, explicit_ruby=explicit)
            self.assertEqual("".join(s["text"] for s in segs), clean)
            return clean, [(s["text"], s["reading"]) for s in segs if s["reading"]]

        # Standalone 君 is きみ, while name suffix 田中君 is くん.
        self.assertEqual(ruby_map("傷だらけの君癒せるRemedy")[1], [("傷", "きず"), ("君", "きみ"), ("癒", "いや")])
        self.assertEqual(ruby_map("田中君が笑った")[1], [("田中", "たなか"), ("君", "くん"), ("笑", "わら")])
        # Okurigana is excluded from ruby spans.
        self.assertEqual(ruby_map("青い風が吹いている")[1], [("青", "あお"), ("風", "かぜ"), ("吹", "ふ")])
        self.assertEqual(ruby_map("思い出が溢れ出す")[1], [("思", "おも"), ("出", "で"), ("溢", "あふ"), ("出", "だ")])
        # Natural anime-lyric defaults for 私 / 何 / 一回 / 1人 / 日向ぼっこ / 古の.
        self.assertEqual(ruby_map("私が何を思う何だこれ")[1], [("私", "わたし"), ("何", "なに"), ("思", "おも"), ("何", "なん")])
        self.assertEqual(ruby_map("もう一回1人で日向ぼっこ")[1], [("一回", "いっかい"), ("1人", "ひとり"), ("日向", "ひなた")])

    def test_explicit_ruby_preserved_in_utanet_and_render(self):
        parser = UtaNetLines()
        parser.feed('<div id="kashi_area">青<ruby>空<rt>そら</rt></ruby>の下<br/>星</div>')
        parsed = parser.parsed_lines()
        self.assertEqual(parsed[0]["text"], "青空の下")
        self.assertEqual(parsed[0]["ruby"], [{"start": 1, "end": 2, "base": "空", "reading": "そら"}])
        # Inline ruby strips (そら) from base text and renders そら above 宇宙 while keeping karaoke aligned.
        cue = dict(
            start=1.0, end=4.0,
            line=dict(
                text="閃光、宇宙(そら)を", start=1.0, end=4.0,
                words=[
                    dict(text="閃光、", start=1.0, end=2.0),
                    dict(text="宇宙(そら)", start=2.0, end=3.5),
                    dict(text="を", start=3.5, end=4.0),
                ],
            ),
        )
        ass = render([cue], dict(japanese=True, english=False, furigana=True, karaoke=True))
        self.assertNotIn("(そら)", ass)
        self.assertIn("宇宙", ass)
        self.assertIn(",Reading,,0,0,0,,", ass)
        self.assertIn("}そら\n", ass)
        self.assertIn(r"\kf150}宇宙", ass)

    def test_acoustic_ctc_reading_disambiguation(self):
        from lyric_mpvmerger.singing import disambiguate_cue_readings

        letters = "abcdefghijklmnopqrstuvwxyz"
        vocab = {c: i + 1 for i, c in enumerate(letters)}
        vocab["[PAD]"] = 0

        def synth_scores(romaji_str):
            # 6 frames per letter with blank padding between letters.
            total = (len(romaji_str) + 4) * 6
            scores = np.full((total, len(vocab)), -12.0, dtype="f")
            scores[:, 0] = -0.05  # blank default
            for i, ch in enumerate(romaji_str):
                t0 = (i + 1) * 6
                scores[t0:t0 + 4, 0] = -10.0
                scores[t0:t0 + 4, vocab[ch]] = -0.05
            return scores

        # Case 1: Singer sings "asumowaraou" -> 明日 flips from default あした to あす.
        scores_asu = synth_scores("asumowaraou")
        dur_asu = len(scores_asu) * 0.02
        cue_asu = dict(start=0.0, end=dur_asu, acoustic_support=0.5, line=dict(text="明日も笑おう"))
        ov_asu = disambiguate_cue_readings(cue_asu, scores_asu, vocab, dur_asu)
        self.assertEqual([(o["base"], o["reading"], o["source"]) for o in ov_asu], [("明日", "あす", "acoustic")])
        ass_asu = render([cue_asu], dict(japanese=True, english=False, furigana=True, karaoke=False))
        self.assertIn("}あす\n", ass_asu)
        self.assertNotIn("}あした\n", ass_asu)

        # Case 2: Singer sings "ashitamowaraou" -> 明日 stays あした (no false flip).
        scores_ashita = synth_scores("ashitamowaraou")
        dur_ashita = len(scores_ashita) * 0.02
        cue_ashita = dict(start=0.0, end=dur_ashita, acoustic_support=0.8, line=dict(text="明日も笑おう"))
        ov_ashita = disambiguate_cue_readings(cue_ashita, scores_ashita, vocab, dur_ashita)
        self.assertEqual(ov_ashita, [])

        # Case 3: Explicit ruby from source is never overwritten by acoustic disambiguation.
        cue_explicit = dict(
            start=0.0, end=dur_asu, acoustic_support=0.5,
            line=dict(text="明日も笑おう", ruby=[{"start": 0, "end": 2, "base": "明日", "reading": "みらい"}]),
        )
        self.assertEqual(disambiguate_cue_readings(cue_explicit, scores_asu, vocab, dur_asu), [])

    def test_optional_llm_reading_refinement(self):
        from unittest.mock import patch
        from lyric_mpvmerger.translate import refine_readings_llm

        with tempfile.TemporaryDirectory() as tmp:
            store = Store(tmp)
            try:
                settings = dict(online=True, furigana=True, translator="lmstudio",
                                translator_url="", translator_model="test-llm", translator_api_key="")
                cues = [dict(
                    start=1.0, end=4.0,
                    line=dict(text="永遠の運命を信じて"),
                    reading_overrides=[{"start": 0, "end": 2, "base": "永遠", "reading": "とわ", "source": "acoustic"}],
                )]
                # LLM tries to override 永遠 (already acoustic-verified -> must be ignored),
                # adds valid poetic 運命 -> さだめ, and includes invalid romaji -> must be rejected.
                mock_out = [{"永遠": "えいえん", "運命": "さだめ", "信": "bad_romaji", "存在しない": "なし"}]
                with patch("lyric_mpvmerger.translate._llm_readings_batch", return_value=mock_out) as mocked:
                    refine_readings_llm(cues, settings, store)
                    mocked.assert_called_once()
                    by_base = {o["base"]: (o["reading"], o["source"]) for o in cues[0]["reading_overrides"]}
                    self.assertEqual(by_base["永遠"], ("とわ", "acoustic"))
                    self.assertEqual(by_base["運命"], ("さだめ", "llm"))
                    self.assertNotIn("信", by_base)
                    self.assertNotIn("存在しない", by_base)
                    ass = render(cues, dict(japanese=True, english=False, furigana=True, karaoke=False))
                    self.assertIn("}とわ\n", ass)
                    self.assertIn("}さだめ\n", ass)
            finally:
                store.db.close()

    def test_mal_themes_fallback_lrclib_compound_and_netflix_chapters(self):
        from unittest.mock import patch
        from lyric_mpvmerger.media import chapter_windows
        from lyric_mpvmerger.providers import episode_in_ranges, lrclib, parse_mal_themes_html, themes

        mal_html = """
        <div class="theme-songs js-theme-songs opnening">
          <div class="popup"><table><tr><td>Spotify popup</td></tr></table></div>
          <table><tr><td>
            "Shake! spit out"<span class="theme-song-artist"> by Tempalay</span>
            <span class="theme-song-episode">(eps 2-3,5-6,8-12)</span>
          </td></tr><tr><td>
            <span class="theme-song-index">1:</span>&nbsp;"Yuusha (勇者)"
            <span class="theme-song-artist"> by YOASOBI</span>
            <span class="theme-song-episode">(eps 1-16)</span>
          </td></tr></table>
        </div>
        <div class="theme-songs js-theme-songs ending">
          <table><tr><td>
            "Iki (息)"<span class="theme-song-artist"> by Nowlu</span>
            <span class="theme-song-episode">(eps 1-3,5-12)</span>
          </td></tr></table>
        </div>
        """
        parsed = parse_mal_themes_html(mal_html)
        self.assertEqual(len(parsed), 3)
        self.assertEqual(parsed[0]["slot"], "OP")
        self.assertEqual(parsed[0]["title"], "Shake! spit out")
        self.assertEqual(parsed[0]["artist"], "Tempalay")
        self.assertTrue(episode_in_ranges(6, parsed[0]["episodes"]))
        self.assertFalse(episode_in_ranges(4, parsed[0]["episodes"]))
        self.assertEqual(parsed[1]["title"], "Yuusha")
        self.assertIn("勇者", parsed[1]["alt_titles"])
        self.assertEqual(parsed[2]["slot"], "ED")
        self.assertEqual(parsed[2]["title"], "Iki")
        self.assertIn("息", parsed[2]["alt_titles"])

        with tempfile.TemporaryDirectory() as tmp:
            store = Store(tmp)
            try:
                class EmptyAniSongNet:
                    def __init__(self, st):
                        self.store = st
                        self.online = True
                    def get(self, url, params=None, body=None, ttl=0, timeout=12):
                        if "anisongdb.com" in url:
                            return []
                        if "lrclib.net" in url:
                            return [{
                                "id": 123,
                                "trackName": "息 - Iki",
                                "artistName": "Nowlu",
                                "syncedLyrics": "[00:05.00] 青い風\n[00:10.00] 息をする",
                                "plainLyrics": "",
                            }]
                        return []

                net = EmptyAniSongNet(store)
                with patch("lyric_mpvmerger.providers.mal_themes", return_value=[parsed[0], parsed[2]]):
                    got = themes(net, 64459)
                    self.assertEqual([(g["slot"], g["title"], g["artist"]) for g in got], [
                        ("OP", "Shake! spit out", "Tempalay"),
                        ("ED", "Iki", "Nowlu"),
                    ])

                # AniSongDB takes priority when already populated for both slots.
                class PopulatedAniSongNet(EmptyAniSongNet):
                    def get(self, url, params=None, body=None, ttl=0, timeout=12):
                        if "anisongdb.com" in url:
                            return [
                                {"songType": "Opening 1", "songName": "AniSong OP", "songArtist": "Artist A", "audio": "op.mp3", "linked_ids": {"myanimelist": 1}},
                                {"songType": "Ending 1", "songName": "AniSong ED", "songArtist": "Artist B", "audio": "ed.mp3", "linked_ids": {"myanimelist": 1}},
                            ]
                        return super().get(url, params, body, ttl, timeout)

                with patch("lyric_mpvmerger.providers.mal_themes") as mock_mal:
                    got_asdb = themes(PopulatedAniSongNet(store), 1)
                    mock_mal.assert_not_called()
                    self.assertEqual(len(got_asdb), 2)
                    self.assertTrue(got_asdb[0]["audio"].endswith("op.mp3"))

                # Compound LRCLIB title "息 - Iki" matches query "Iki" or "息" with strict_artist=True.
                self.assertEqual(len(lrclib(net, "Iki", "Nowlu", strict_artist=True)), 1)
                self.assertEqual(len(lrclib(net, "息", "Nowlu", strict_artist=True)), 1)
            finally:
                store.db.close()

        # Netflix Intro/Credits chapters map to OP/ED when explicit Opening/Ending chapters are absent,
        # and explicit Opening/Ending override Intro/Credits when both exist.
        nf_chapters = [
            {"start_time": "0", "end_time": "94.5", "tags": {"title": "Intro"}},
            {"start_time": "94.5", "end_time": "1344.45", "tags": {"title": "Scene 2"}},
            {"start_time": "1344.45", "end_time": "1528.256", "tags": {"title": "Credits"}},
        ]
        self.assertEqual(chapter_windows(nf_chapters, 1528.256), {
            "OP": (0.0, 94.5),
            "ED": (1344.45, 1528.256),
        })
        mixed_chapters = [
            {"start_time": "0", "end_time": "30", "tags": {"title": "Intro"}},
            {"start_time": "30", "end_time": "120", "tags": {"title": "Opening"}},
            {"start_time": "1320", "end_time": "1410", "tags": {"title": "Ending"}},
            {"start_time": "1410", "end_time": "1440", "tags": {"title": "Credits"}},
        ]
        self.assertEqual(chapter_windows(mixed_chapters, 1440), {
            "OP": (30.0, 120.0),
            "ED": (1320.0, 1410.0),
        })

    def test_automatic_uta_net_failsafe_uses_mal_japanese_aliases_and_symbol_stripping(self):
        from unittest.mock import patch
        from lyric_mpvmerger.providers import split_artist_variants, uta_net_search

        self.assertEqual(
            split_artist_variants("Sangatsu no Phantasia (三月のパンタシア)"),
            ("Sangatsu no Phantasia", ["三月のパンタシア"]),
        )
        self.assertEqual(
            split_artist_variants("Dara-san (CV: Mutsumi Tamura)"),
            ("Dara-san", []),
        )

        class DummyNet:
            online = True
            def __init__(self, store):
                self.store = store
            def get(self, url, *args, **kwargs):
                if "liriqo" in url:
                    raise Problem("api.liriqo-alfarrizi.my.id returned HTTP 530.")
                return []

        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder))
            try:
                net = DummyNet(store)
                # Symbol-stripped Uta-Net search + Japanese alt_artists ranking
                def fake_query(_net, kw, bselect):
                    if kw == "ダラダラダンシング":
                        return [(396251, "ダラダラダンシング", "ダラさん")]
                    if kw == "ひなたぼっこ":
                        return [
                            (134203, "ひなたぼっこ", "カサリンチュ"),
                            (395635, "ひなたぼっこ", "REIRIE"),
                        ]
                    if kw == "風の中は走るっきゃないっ！":
                        return [(400252, "風の中は走るっきゃないっ！", "三月のパンタシア")]
                    return []

                with patch("lyric_mpvmerger.providers._uta_net_query", side_effect=fake_query):
                    self.assertEqual(uta_net_search(net, "ダラダラ♡ダンシング", ""), [396251])
                    self.assertEqual(uta_net_search(net, "ひなたぼっこ", "REIRIE")[0], 395635)

                    mal_rows = [
                        {
                            "slot": "OP",
                            "title": "Kaze no Naka wa Hashiru kkya Nai!",
                            "alt_titles": ["風の中は走るっきゃないっ！"],
                            "artist": "Sangatsu no Phantasia",
                            "alt_artists": ["三月のパンタシア"],
                        }
                    ]
                    fake_song = {
                        "source": "Uta-Net #400252",
                        "title": "風の中は走るっきゃないっ！",
                        "artist": "Sangatsu no Phantasia",
                        "lines": [{"text": "風の中は走るっきゃないっ！"}],
                    }
                    with patch("lyric_mpvmerger.providers.mal_themes", return_value=mal_rows), \
                         patch("lyric_mpvmerger.providers.uta_net_song", return_value=fake_song) as mock_song:
                        notes = []
                        found = list(candidates(
                            net,
                            "Kaze no Naka wa Hashirukkyanai!",
                            "Sangatsu no Phantasia",
                            ["liriqo", "lrclib"],
                            notes,
                            mal_id=61578,
                            slot="OP",
                        ))
                        self.assertEqual(len(found), 1)
                        self.assertEqual(found[0]["source"], "Uta-Net #400252")
                        mock_song.assert_called_once_with(net, 400252, "風の中は走るっきゃないっ！", "Sangatsu no Phantasia")
            finally:
                store.db.close()

    def test_english_proportional_width_scaling(self):
        from lyric_mpvmerger.subtitles import english_width

        medium_eng = "I will keep running toward the light even if the night feels endless"
        long_eng = (
            "I will keep running toward the light until the very end of the world no matter how many storms stand in my way"
        )
        jp_text = "夜がどれほど長くても光へ向かって走り続けるから"
        settings = dict(
            japanese=True,
            english=True,
            furigana=True,
            karaoke=False,
            japanese_font_size=37,
            english_font_size=40,
            english_position="bottom",
        )

        # ~67 chars stays full size (40) under proportional Segoe UI width.
        ass_med = render([dict(start=0.0, end=3.0, line=dict(text=jp_text), english=medium_eng)], settings)
        self.assertIn(r"\fs40}" + medium_eng, ass_med)
        self.assertIn("MarginL, MarginR", ass_med)
        self.assertIn(",20,20,26,1\n", ass_med)

        # Very long English line (> ~97% width) shrinks smoothly so width * font <= 1240.
        ass_long = render([dict(start=0.0, end=3.0, line=dict(text=jp_text), english=long_eng)], settings)
        import re
        m = re.search(r"English,,0,0,0,,\{\\an2\\pos\(640,694\)\\fs(\d+)\}", ass_long)
        self.assertIsNotNone(m)
        shrunk_fs = int(m.group(1))
        self.assertLess(shrunk_fs, 40)
        self.assertLessEqual(english_width(long_eng) * shrunk_fs, 1240)


if __name__ == "__main__":
    unittest.main()
