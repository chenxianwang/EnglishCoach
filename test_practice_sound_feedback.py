"""Sound boundaries, exact-clip caching, and acoustic clues without Azure calls."""
import ast
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from flask import Flask, request, redirect, session
import english_coach as ec
import practice_comparison as pc

ROOT = Path(__file__).parent


def assessment():
    return {"accuracy": 72, "words": [{"pdetail": [
        {"p": "d", "s": 85, "start": .1, "end": .2},
        {"p": "ɛ", "s": 70, "start": .2, "end": .4},
        {"p": "θ", "s": 45, "start": .4, "end": .6}]}]}


class FeedbackCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_pair_reuses_reference_and_existing_practice_assessment(self):
        pc.cache_assessment(self.tmp.name, "depth", "depth", pc.digest(b"own"), assessment())
        with patch.object(ec, "azure_pronunciation", return_value=assessment()) as call:
            pair = pc.analyze_pair(self.tmp.name, "depth", "depth", b"own", b"reference")
            self.assertEqual(call.call_count, 1)  # reference only
            pc.analyze_pair(self.tmp.name, "depth", "depth", b"own", b"reference")
            self.assertEqual(call.call_count, 1)
            pc.analyze_pair(self.tmp.name, "depth", "depth", b"new-own", b"reference")
            self.assertEqual(call.call_count, 2)  # new user clip only
            pc.analyze_pair(self.tmp.name, "depth", "depth", b"new-own", b"new-voice")
            self.assertEqual(call.call_count, 3)  # new voice only
            self.assertFalse(os.path.exists(call.call_args.args[0]))
        self.assertEqual(pair["own_sha256"], pc.digest(b"own"))
        self.assertEqual(pair["own"]["phones"][2]["p"], "θ")

    def test_failed_assessment_is_not_cached_and_temp_audio_is_removed(self):
        with patch.object(ec, "azure_pronunciation", return_value={"azure_fault": {}}) as call:
            with self.assertRaises(ValueError):
                pc.analyze_pair(self.tmp.name, "depth", "depth", b"own", b"ref")
            self.assertFalse(os.path.exists(call.call_args.args[0]))
        self.assertEqual(list(Path(self.tmp.name).rglob("*.json")), [])

    def test_invalid_timestamps_are_not_replayed(self):
        data = assessment()
        data["words"][0]["pdetail"].extend([
            {"p": "x", "start": -1, "end": .3},
            {"p": "x", "start": .5, "end": .4},
            {"p": "x", "start": float("nan"), "end": 1}])
        self.assertEqual(len(pc._summary(data)["phones"]), 3)


class FeedbackRouteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.app = Flask(__name__)
        self.app.secret_key = "test-only"
        from urllib.parse import quote
        self.ns = dict(app=self.app, request=request, redirect=redirect, session=session,
                       quote=quote, os=os, ec=ec, LIBRARY=self.tmp.name,
                       _alias_for=lambda w: "", _PUBLIC_PATHS=("/login",),
                       _PUBLIC_PREFIXES=("/static/",))
        tree = ast.parse((ROOT / "english_coach_web.py").read_text())
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in
                 ("_require_login", "_practice_audio_path", "practice_compare")]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "routes", "exec"), self.ns)
        path = Path(self.ns["_practice_audio_path"]("depth"))
        path.parent.mkdir(parents=True)
        path.write_bytes(b"own")
        self.payload = dict(word="depth", voice=ec.DEFAULT_TTS_VOICE,
                            own_sha256=pc.digest(b"own"), reference_sha256=pc.digest(b"ref"))
        self.client = self.app.test_client()
        with self.client.session_transaction() as s:
            s["authed"] = True

    def test_login_validation_and_stale_audio_guard(self):
        self.assertEqual(self.app.test_client().post("/practice_compare", json=self.payload).status_code, 302)
        self.assertEqual(self.client.post("/practice_compare", json={}).status_code, 400)
        with patch.object(ec, "azure_tts", return_value=b"changed"), \
                patch.object(pc, "analyze_pair") as analyze:
            self.assertEqual(self.client.post("/practice_compare", json=self.payload).status_code, 409)
            analyze.assert_not_called()

    def test_exact_clips_return_boundaries_without_exposing_service_errors(self):
        with patch.object(ec, "azure_tts", return_value=b"ref"), \
                patch.object(ec, "azure_pronunciation", return_value=assessment()):
            response = self.client.post("/practice_compare", json=self.payload)
            self.assertEqual(response.status_code, 200)
            self.assertIn("no-store", response.headers["Cache-Control"])
            self.assertEqual(response.json["own"]["phones"][0]["start"], .1)
        with patch.object(ec, "azure_tts", side_effect=RuntimeError("secret credential")):
            response = self.client.post("/practice_compare", json=self.payload)
            self.assertEqual(response.status_code, 503)
            self.assertNotIn("secret", response.get_data(as_text=True))


class AzureBoundaryTests(unittest.TestCase):
    def test_raw_azure_ticks_are_preserved_as_absolute_seconds(self):
        tree = ast.parse((ROOT / "english_coach.py").read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "azure_pronunciation")
        nodes = [n for n in function.body if isinstance(n, ast.FunctionDef) and n.name in ("_num", "on_recognized")]
        raw = {"NBest": [{"Words": [{"Offset": 1000000, "Duration": 4000000,
            "Phonemes": [{"Phoneme": "d", "Offset": 1000000, "Duration": 1000000,
                           "PronunciationAssessment": {"AccuracyScore": 83}},
                          {"Phoneme": "eh", "Offset": 2000000, "Duration": 3000000,
                           "PronunciationAssessment": {"AccuracyScore": 75}}]}]}]}
        pr = NS(words=[NS(word="depth", accuracy_score=75, error_type="None")], accuracy_score=75)
        ns = dict(json=json, phone_ipa=ec.phone_ipa, progress=lambda s: None, words=[],
                  timings=[], nomatch=[], prosody_errs={}, skipped=[],
                  acc={k: [0., 0.] for k in ("accuracy", "fluency", "completeness", "pron", "prosody")},
                  speechsdk=NS(ResultReason=NS(RecognizedSpeech=1),
                               PropertyId=NS(SpeechServiceResponse_JsonResult="json"),
                               PronunciationAssessmentResult=lambda res: pr))
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "callback", "exec"), ns)
        ns["on_recognized"](NS(result=NS(reason=1, properties={"json": json.dumps(raw)})))
        self.assertEqual(ns["skipped"], [])
        phones = ns["words"][0]["pdetail"]
        self.assertEqual([(p["start"], p["end"]) for p in phones], [(.1, .2), (.2, .5)])
        self.assertEqual(phones[1]["p"], "ɛ")


class AcousticClueTests(unittest.TestCase):
    def test_duration_relative_level_and_unassigned_voice_without_false_certainty(self):
        script = r"""
const assert=require('node:assert/strict');
const {compareSounds,pairPhones}=require('./static/practice_compare.js');
const rate=16000;
function samples(segments){const out=new Float32Array(rate*2);for(const [a,b,amplitude] of segments)
 for(let i=Math.round(a*rate);i<Math.round(b*rate);i++)out[i]=amplitude*Math.sin(2*Math.PI*250*i/rate);return out;}
const phones=[{p:'d',s:90,start:.1,end:.2},{p:'ɛ',s:90,start:.2,end:.4},{p:'θ',s:45,start:.4,end:.6}];
const reference=samples([[.1,.2,.4],[.2,.4,.5],[.4,.6,.3]]);
const own=samples([[.1,.2,.4],[.2,.4,.5],[.4,.6,.05],[.8,1,.2]]);
let result=compareSounds(own,reference,phones,phones);
assert(result.rows[2].flags.includes('Focus sound'));
assert(result.rows[2].flags.includes('Quieter within the word'));
assert(result.extras.length===1 && result.extras[0].start>=.7);
const quiet=reference.map(v=>v*.1);
result=compareSounds(quiet,reference,phones,phones);
assert(result.rows.every(r=>Math.abs(r.relativeDb)<.01)); // microphone gain cancels
assert.equal(result.extras.length,0);
const stretched=phones.map(p=>({...p,start:p.start*2,end:p.end*2}));
result=compareSounds(samples([[.2,.4,.4],[.4,.8,.5],[.8,1.2,.3]]),reference,stretched,phones);
assert.equal(result.pace,2);
assert(result.rows.every(r=>!r.flags.some(f=>/Longer|Shorter/.test(f)))); // overall pace alone is not a local error
const uneven=[{p:'d',s:90,start:.1,end:.2},{p:'ɛ',s:90,start:.2,end:.26},{p:'θ',s:45,start:.26,end:.6}];
result=compareSounds(own,reference,uneven,phones);
assert(result.rows[1].flags.some(f=>f.startsWith('Shorter')));
assert(result.rows[2].flags.some(f=>f.startsWith('Longer')));
const pair=pairPhones([{p:'d'},{p:'ə'},{p:'θ'}],[{p:'d'},{p:'θ'}]);
assert.equal(pair.filter(p=>p.own&&p.reference).length,2);
result=compareSounds(new Float32Array(1000),new Float32Array(1000),[],[]);
assert.equal(result.rows.length,0);assert.equal(result.extras.length,0);
console.log('Acoustic clue checks passed.');
"""
        result = subprocess.run(["node", "-e", script], cwd=ROOT, capture_output=True,
                                text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
