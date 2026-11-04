"""Replay real word attempts without touching personal audio, config, or Azure."""

import ast
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

from flask import Flask, request, redirect, session
import english_coach as ec


# Load the actual route functions without importing the web module's startup
# code (which bootstraps login credentials and streaming models).
SOURCE = Path(__file__).with_name("english_coach_web.py").read_text()
TREE = ast.parse(SOURCE)
FUNCTIONS = {"_require_login", "_practice_audio_path", "_save_practice_audio",
             "practice_audio", "practice"}


def wav_bytes(value=100):
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        f.writeframes(value.to_bytes(2, "little", signed=True) * 16000)
    return out.getvalue()


class PracticeAudioTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.app = Flask(__name__)
        self.app.secret_key = "test-only"
        self.app.config["TESTING"] = True
        import uuid
        from urllib.parse import quote
        self.ns = dict(app=self.app, request=request, redirect=redirect,
                       session=session, quote=quote, ec=ec, os=os, uuid=uuid,
                       LIBRARY=self.tmp.name, _PUBLIC_PATHS=("/login",),
                       _PUBLIC_PREFIXES=("/static/",), load_config=lambda: {},
                       _alias_for=lambda word: None)
        nodes = [n for n in TREE.body if isinstance(n, ast.FunctionDef)
                 and n.name in FUNCTIONS]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "web-routes", "exec"), self.ns)
        self.client = self.app.test_client()
        with self.client.session_transaction() as s:
            s["authed"] = True
        self.accounts = patch.object(ec, "azure_accounts", return_value=[{}])
        self.accounts.start()
        self.addCleanup(self.accounts.stop)
        self.assess = patch.object(ec, "azure_pronunciation", return_value={
            "accuracy": 90, "pron_score": 90,
            "words": [{"word": "depth", "accuracy": 90, "error": "None",
                       "phones": ["d", "ɛ", "p", "θ"], "pacc": [90]*4}]})
        self.score = self.assess.start()
        self.addCleanup(self.assess.stop)

    def post(self, word="depth", data=None):
        return self.client.post("/practice", data={
            "word": word, "audio": (io.BytesIO(data or wav_bytes()), "clip.webm")}).get_json()

    def test_actual_conversion_saved_and_replayed_with_range_support(self):
        result = self.post()
        self.assertEqual(result["score"], 90)
        self.assertEqual(result["audio_warning"], "")
        self.assertEqual(len(result["phones"]), 4)
        response = self.client.get("/practice_audio?word=DEPTH")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, "audio/wav")
        self.assertIn("no-store", response.headers["Cache-Control"])
        with wave.open(io.BytesIO(response.data)) as audio:
            self.assertEqual(audio.getnframes(), 16000)
            self.assertEqual(audio.getframerate(), 16000)
        response.close()
        partial = self.client.get("/practice_audio?word=depth", headers={"Range": "bytes=0-15"})
        self.assertEqual(partial.status_code, 206)
        self.assertEqual(len(partial.data), 16)
        partial.close()
        self.assertFalse(os.path.exists(self.score.call_args.args[0]))  # upload cleaned up

    def test_latest_replaces_same_word_and_other_words_survive(self):
        self.post(data=wav_bytes(100))
        self.post("rail", wav_bytes(200))
        self.post(" Depth ", wav_bytes(300))
        for word, sample in [("depth", 300), ("rail", 200)]:
            r = self.client.get("/practice_audio", query_string={"word": word})
            with wave.open(io.BytesIO(r.data)) as clip:
                self.assertEqual(int.from_bytes(clip.readframes(1), "little", signed=True), sample)
            r.close()
        self.assertEqual(len(list(Path(self.tmp.name, "practice_audio").iterdir())), 2)

    def test_legacy_missing_and_unknown_word(self):
        self.assertEqual(self.client.get("/practice_audio?word=depth").status_code, 404)
        self.assertEqual(self.client.get("/practice_audio").status_code, 400)

    def test_playback_requires_login(self):
        self.post()
        outsider = self.app.test_client()
        response = outsider.get("/practice_audio?word=depth")
        self.assertEqual(response.status_code, 302)
        self.assertTrue(response.location.startswith("/login?"))

    def test_spelling_cannot_escape_audio_folder(self):
        for word in ("../../outside", "/tmp/escape", "don't", "<script>"):
            target = Path(self.ns["_practice_audio_path"](word))
            self.assertEqual(target.parent, Path(self.tmp.name, "practice_audio"))
            self.assertEqual(len(target.stem), 64)

    def test_refused_scoring_still_keeps_actual_attempt(self):
        self.score.return_value = {"azure_fault": {"code": "QuotaExceeded"}}
        self.assertIn("Azure refused", self.post()["error"])
        r = self.client.get("/practice_audio?word=depth")
        self.assertEqual(r.status_code, 200)
        r.close()

    def test_failed_save_keeps_previous_clip_and_does_not_break_scoring(self):
        self.post()
        target = Path(self.ns["_practice_audio_path"]("depth"))
        previous = target.read_bytes()
        with patch("shutil.copyfile", side_effect=OSError("disk full")):
            result = self.post(data=wav_bytes(300))
        self.assertEqual(result["score"], 90)
        self.assertIn("could not be saved", result["audio_warning"])
        self.assertEqual(target.read_bytes(), previous)
        self.assertEqual(list(target.parent.glob("*.tmp")), [])

    def test_tiny_upload_never_replaces_saved_clip_or_calls_azure(self):
        self.post()
        target = Path(self.ns["_practice_audio_path"]("depth"))
        previous = target.read_bytes()
        self.score.reset_mock()
        self.assertIn("too short", self.post(data=b"tiny")["error"])
        self.score.assert_not_called()
        self.assertEqual(target.read_bytes(), previous)


if __name__ == "__main__":
    unittest.main()
