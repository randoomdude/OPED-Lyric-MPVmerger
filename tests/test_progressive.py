import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lyric_mpvmerger.engine import Resolver
from lyric_mpvmerger.state import Problem, Store, config, digest


TRANSLATE = "lyric_mpvmerger.translate."


class ProgressiveTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(tmp.name)
        self.addCleanup(self.store.db.close)
        self.settings = dict(config(), translator="lmstudio", translator_model="qwen",
                             furigana=False, preload_model=False)
        path = Path(tmp.name) / "Series - 01.mkv"
        path.touch()
        self.hint = dict(path=str(path), slot="OP", tracks=[], session="first", progressive=True)
        self.lines = {"OP": "青い空", "ED": "白い雲"}

    def draft(self, resolver, slot):
        resolver.report[slot] = {"matches": [{}]}
        resolver.placements[slot] = {"start": 12, "end": 25}
        return dict(slot=slot, start=12, end=25, title=slot, origin="automatic draft",
                    cues=[dict(start=1, end=3, line={"text": self.lines[slot]})])

    def resolve(self, **changes):
        resolver = Resolver(self.store, self.settings, {**self.hint, **changes})
        with patch.object(Resolver, "resolve_slot", autospec=True, side_effect=self.draft) as lookup:
            result = resolver.run()
            if changes.get("refinement"):
                lookup.assert_not_called()
            return result

    @staticmethod
    def ass(result):
        return Path(result["tracks"][0]["path"]).read_text(encoding="utf-8-sig")

    def test_buffering_retry_survives_partial_track_and_refinement(self):
        def partial(resolver, slot):
            draft = self.draft(resolver, slot)
            resolver.retry_stream = True
            resolver.placements[slot]["method"] = "chapter"
            return draft

        with patch.object(Resolver, "resolve_slot", autospec=True, side_effect=partial), \
                patch(TRANSLATE + "_google_translate_batch", return_value=["Blue sky"]):
            preview = Resolver(self.store, self.settings, self.hint).run()
        self.assertTrue(preview["tracks"])
        self.assertTrue(preview["retry_when_buffered"])
        with patch(TRANSLATE + "_llm_translate_batch", return_value=["Azure sky"]):
            final = self.resolve(refinement=preview["refinement"])
        self.assertTrue(final["retry_when_buffered"])

    def test_legacy_google_then_qwen_and_warm_resume(self):
        line = self.lines["OP"]
        key = "trans-v1:" + digest(json.dumps(["google", "", [line]], ensure_ascii=False).encode())
        self.store.put(key, {line: "Cached sky"})
        with (patch(TRANSLATE + "_google_translate_batch") as google,
              patch(TRANSLATE + "_llm_translate_batch", return_value=["Azure sky"]) as llm):
            first = self.resolve()
            self.assertIn("Cached sky", self.ass(first))
            llm.assert_not_called()
            token = first["refinement"]
            self.assertFalse(self.resolve(refinement=token, session="other")["tracks"])
            self.assertFalse(self.resolve(refinement=token, slot="ED")["tracks"])
            final = self.resolve(refinement=token)
            self.assertIn("Azure sky", self.ass(final))
            self.assertIn("Cached sky", self.ass(first))
            self.assertEqual(first["placements"], final["placements"])
            report = json.loads(Path(final["report"]).read_text("utf8"))
            self.assertEqual(report["alignment"]["OP"]["matches"][0]["english"], "Azure sky")
            warm = self.resolve()
            self.assertNotIn("refinement", warm)
            self.assertEqual(warm["tracks"], final["tracks"])
            self.settings["translator_model"] = "another-qwen"
            retry = self.resolve()
            self.assertIn("refinement", retry)
            self.assertEqual(retry["tracks"], final["tracks"])
            llm.assert_called_once()
            google.assert_not_called()

    def test_failed_upgrade_keeps_google_and_remains_retryable(self):
        with (patch(TRANSLATE + "_google_translate_batch", return_value=["Blue sky"]) as google,
              patch(TRANSLATE + "_llm_translate_batch", side_effect=Problem("timeout"))):
            first = self.resolve()
            failed = self.resolve(refinement=first["refinement"])
            self.assertEqual(failed["tracks"], first["tracks"])
            self.assertIn("Blue sky", self.ass(failed))
            self.assertIn("refinement", self.resolve())
            google.assert_called_once()

    def test_english_only_after_google_failure(self):
        with (patch(TRANSLATE + "_google_translate_batch", side_effect=Problem("unavailable")),
              patch(TRANSLATE + "_llm_translate_batch", return_value=["Azure sky"])):
            first = self.resolve(display="english")
            self.assertEqual(first["status"], "translating")
            self.assertFalse(first["tracks"])
            final = self.resolve(display="english", refinement=first["refinement"])
            self.assertIn("Azure sky", self.ass(final))

    def test_deferred_readings_do_not_block_playback(self):
        self.settings["furigana"] = True
        with patch(TRANSLATE + "_llm_readings_batch", return_value=[{}]) as readings:
            first = self.resolve(display="japanese")
            self.assertTrue(first["tracks"])
            readings.assert_not_called()
            self.resolve(display="japanese", refinement=first["refinement"])
            self.assertNotIn("refinement", self.resolve(display="japanese"))
            readings.assert_called_once()

    def test_synchronous_export_finishes_both_google_passes_first(self):
        calls = []
        with (patch(TRANSLATE + "_google_translate_batch", side_effect=lambda lines: calls.append("Google") or ["Quick"]),
              patch(TRANSLATE + "_llm_translate_batch", side_effect=lambda *args: calls.append("Qwen") or ["Final"])):
            result = self.resolve(slot=None, progressive=False)
        self.assertEqual(calls, ["Google", "Google", "Qwen", "Qwen"])
        self.assertEqual(len(result["tracks"]), 2)
        self.assertIn("Final", self.ass(result))
