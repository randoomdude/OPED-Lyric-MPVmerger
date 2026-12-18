import json
import unittest
from unittest.mock import patch

from lyric_mpvmerger.state import Problem, digest
from lyric_mpvmerger.translate import translate_cues


LINES = ["\u9752\u3044\u7a7a", "\u767d\u3044\u96f2"]
TRANSLATE = "lyric_mpvmerger.translate."


class MemoryStore(dict):
    def put(self, key, value, seconds):
        self[key] = value


class TranslationStagesTest(unittest.TestCase):
    def setUp(self):
        self.store = MemoryStore()
        self.settings = dict(translator="lmstudio", translator_model="qwen", furigana=False)

    def cues(self):
        return [{"line": {"text": line}} for line in LINES]

    def english(self, cues):
        return [cue.get("english") for cue in cues]

    def test_google_then_partial_llm_then_retry_only_missing_line(self):
        cues = self.cues()
        with (
            patch(TRANSLATE + "_google_translate_batch", return_value=["Blue sky", "White clouds"]) as google,
            patch(TRANSLATE + "_llm_translate_batch", return_value=["Azure sky", None]) as llm,
        ):
            self.assertTrue(translate_cues(cues, self.settings, self.store, stage="cached"))
            google.assert_not_called()
            llm.assert_not_called()
            translate_cues(cues, self.settings, self.store, stage="google")
            self.assertEqual(self.english(cues), ["Blue sky", "White clouds"])
            llm.assert_not_called()
            translate_cues(cues, self.settings, self.store, stage="llm")
            self.assertEqual(self.english(cues), ["Azure sky", "White clouds"])
            google.assert_called_once_with(LINES)

            fresh = self.cues()
            self.assertTrue(translate_cues(fresh, self.settings, self.store, stage="cached"))
            self.assertEqual(self.english(fresh), ["Azure sky", "White clouds"])
            llm.reset_mock()
            llm.return_value = ["Pale clouds"]
            translate_cues(fresh, self.settings, self.store, stage="llm")
            llm.assert_called_once_with([LINES[1]], self.settings)
            self.assertEqual(self.english(fresh), ["Azure sky", "Pale clouds"])
            self.assertFalse(translate_cues(self.cues(), self.settings, self.store, stage="cached"))

    def test_legacy_llm_cache_stays_visible_when_llm_attempt_fails(self):
        key = "trans-v1:" + digest(json.dumps(["lmstudio", "qwen", LINES], ensure_ascii=False).encode())
        self.store[key] = dict(zip(LINES, ["Old sky", "Old clouds"]))
        with (
            patch(TRANSLATE + "_google_translate_batch") as google,
            patch(TRANSLATE + "_llm_translate_batch", side_effect=Problem("offline")) as llm,
        ):
            cues = self.cues()
            self.assertTrue(translate_cues(cues, self.settings, self.store, stage="cached"))
            self.assertEqual(self.english(cues), ["Old sky", "Old clouds"])
            notes = []
            translate_cues(cues, self.settings, self.store, notes)
            google.assert_not_called()
            llm.assert_called_once()
            self.assertEqual(self.english(cues), ["Old sky", "Old clouds"])
            self.assertIn("offline", notes[0])
            self.assertTrue(translate_cues(self.cues(), self.settings, self.store, stage="cached"))
            self.assertEqual(set(self.store), {key})

    def test_default_stage_orders_requests_and_refines_readings_last(self):
        cues = self.cues()
        stages = []

        def google(lines):
            stages.append("google")
            return ["Blue sky", "White clouds"]

        def llm(lines, settings):
            self.assertEqual(self.english(cues), ["Blue sky", "White clouds"])
            stages.append("llm")
            return ["Azure sky", "Pale clouds"]

        def readings(lines, settings):
            self.assertEqual(self.english(cues), ["Azure sky", "Pale clouds"])
            stages.append("readings")
            return [{}, {}]

        with (
            patch(TRANSLATE + "_google_translate_batch", side_effect=google),
            patch(TRANSLATE + "_llm_translate_batch", side_effect=llm),
            patch(TRANSLATE + "_llm_readings_batch", side_effect=readings),
        ):
            translate_cues(cues, {**self.settings, "furigana": True}, self.store)
        self.assertEqual(stages, ["google", "llm", "readings"])

    def test_offline_blocks_remote_endpoints_and_allows_local_llm(self):
        with (
            patch(TRANSLATE + "_google_translate_batch") as google,
            patch(TRANSLATE + "_llm_translate_batch", return_value=["Azure sky", "Pale clouds"]) as llm,
        ):
            remote = {**self.settings, "online": False, "translator_url": "http://localhost.example/v1"}
            cues = self.cues()
            self.assertFalse(translate_cues(cues, remote, self.store, stage="cached"))
            translate_cues(cues, remote, self.store)
            self.assertEqual(self.english(cues), [None, None])
            llm.assert_not_called()
            local = {**self.settings, "online": False}
            self.assertTrue(translate_cues(cues, local, self.store, stage="cached"))
            translate_cues(cues, local, self.store)
            llm.assert_called_once_with(LINES, local)
            google.assert_not_called()

    def test_disabled_english_preserves_existing_text(self):
        cues = self.cues()
        cues[0]["english"] = "Existing sky"
        settings = {**self.settings, "english": False}
        with (
            patch(TRANSLATE + "_google_translate_batch") as google,
            patch(TRANSLATE + "_llm_translate_batch") as llm,
        ):
            self.assertFalse(translate_cues(cues, settings, self.store, stage="cached"))
            translate_cues(cues, settings, self.store)
            google.assert_not_called()
            llm.assert_not_called()
            self.assertEqual(self.english(cues), ["Existing sky", None])
