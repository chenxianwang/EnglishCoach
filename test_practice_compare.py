"""Signal and Microsoft-reference regression tests, with no external speech calls."""
import ast
from pathlib import Path
import subprocess
import unittest
from unittest.mock import Mock

from flask import Flask, request, redirect, session
import english_coach as ec


ROOT = Path(__file__).parent


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.app = Flask(__name__)
        self.app.secret_key = "test-only"
        self.config = {"tts_voice": "en-US-AndrewMultilingualNeural"}
        self.synth = Mock(return_value=b"test-mp3")
        engine = Mock(DEFAULT_TTS_VOICE=ec.DEFAULT_TTS_VOICE,
                      tts_voice_ok=ec.tts_voice_ok, azure_tts=self.synth)
        from urllib.parse import quote
        ns = dict(app=self.app, request=request, redirect=redirect,
                  session=session, quote=quote, ec=engine, LIBRARY="test-library",
                  load_config=lambda: self.config,
                  _PUBLIC_PATHS=("/login",), _PUBLIC_PREFIXES=("/static/",))
        tree = ast.parse((ROOT / "english_coach_web.py").read_text())
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in ("_require_login", "practice_reference")]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "routes", "exec"), ns)
        self.client = self.app.test_client()
        with self.client.session_transaction() as s:
            s["authed"] = True

    def test_reference_uses_selected_microsoft_voice_and_listen_speed(self):
        response = self.client.get("/practice_reference?word=depth")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, "audio/mpeg")
        self.assertEqual(response.headers["X-Speech-Voice"], self.config["tts_voice"])
        self.assertIn("no-store", response.headers["Cache-Control"])
        self.synth.assert_called_once_with("depth", self.config["tts_voice"], -5,
                                          library="test-library")

    def test_system_or_invalid_setting_still_uses_microsoft(self):
        for voice in ("", "invalid"):
            self.config["tts_voice"] = voice
            response = self.client.get("/practice_reference?word=depth")
            self.assertEqual(response.headers["X-Speech-Voice"], ec.DEFAULT_TTS_VOICE)

    def test_failure_is_explicit_without_system_fallback_or_secret_details(self):
        self.synth.side_effect = RuntimeError("secret credential details")
        response = self.client.get("/practice_reference?word=depth")
        self.assertEqual(response.status_code, 503)
        self.assertIn("Microsoft reference unavailable", response.get_json()["error"])
        self.assertNotIn("secret", response.get_data(as_text=True))

    def test_login_and_input_validation_before_synthesis(self):
        self.assertEqual(self.app.test_client().get("/practice_reference?word=depth").status_code, 302)
        for word in ("", "x" * 201):
            self.assertEqual(self.client.get("/practice_reference", query_string={"word": word}).status_code, 400)
        self.synth.assert_not_called()


class SignalTests(unittest.TestCase):
    def test_spectral_peaks_trimming_padding_resampling_and_silence(self):
        js = r"""
const assert=require('node:assert/strict');
const {bounds,fftPower,spectrum,mono}=require('./static/practice_compare.js');
const tone=(n,hz,rate=16000)=>Float32Array.from({length:n},(_,i)=>0.5*Math.sin(2*Math.PI*hz*i/rate));
for(const hz of [250,1000,4000,7000]){
  const p=fftPower(tone(512,hz),0);
  assert.equal(p.indexOf(Math.max(...p)),hz/16000*512);
}
const clip=new Float32Array(16000);clip.set(tone(3200,1000),6400);
assert.deepEqual(bounds(clip,true),[5440,10560]);
assert.deepEqual(bounds(clip,false),[0,16000]);
assert.deepEqual(bounds(new Float32Array(1200),true),[0,1200]);
const short=spectrum(tone(80,1000));assert.equal(short.frames.length,1);
assert(short.frames[0].some(v=>v>0));
const tail=new Float32Array(1000);tail.set(tone(40,4000),960);
assert(spectrum(tail).frames.at(-1).some(v=>v>0));
assert(spectrum(tone(16000*30,1000)).frames.length<=600);
const input=tone(4800,1000,48000);
const output=mono({duration:0.1,sampleRate:48000,numberOfChannels:2,getChannelData:()=>input});
assert.equal(output.length,1600);
assert(Math.abs(output[4]-0.5)<1e-6);
const silent=spectrum(new Float32Array(512));assert(Number.isFinite(silent.peak));
console.log('Signal comparisons passed.');
"""
        result = subprocess.run(["node", "-e", js], cwd=ROOT, capture_output=True,
                                text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
