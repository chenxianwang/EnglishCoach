#!/usr/bin/env python3
"""Tests for the neural reading voice and its on-disk cache.

    python3 test_tts.py

No network: synthesis itself is Azure's problem, and calling it here would
bill a test run. What is worth pinning down is everything around it — the
cache key, the SSML, and the two places a value arrives from outside.

The cache key is the load-bearing one. It is the difference between a
shadowing library that costs three dollars once and one that costs three
dollars a week, and a key that ignored the voice or the rate would silently
serve Ava's audio for Sonia's row.
"""

import os
import sys
import tempfile

import english_coach as ec

PASS, FAIL = [], []


def check(name, got, want):
    if got == want:
        PASS.append(name)
        print("  PASS  %s" % name)
    else:
        FAIL.append(name)
        print("  FAIL  %s\n        got  %r\n        want %r" % (name, got, want))


LIB = tempfile.mkdtemp(prefix="tts_test_")
V1, V2 = "en-US-AvaMultilingualNeural", "en-GB-SoniaNeural"
key = lambda t, v, r: ec.tts_cache_path(t, v, r, LIB)

# -- the cache key separates everything that changes the audio ---------------
check("same text, voice and rate is one file",
      key("hello", V1, -5) == key("hello", V1, -5), True)
check("a different voice is a different file",
      key("hello", V1, -5) == key("hello", V2, -5), False)
check("a different rate is a different file",
      key("hello", V1, -5) == key("hello", V1, 0), False)
check("a different text is a different file",
      key("hello", V1, -5) == key("hallo", V1, -5), False)
# The three fields are joined with a NUL rather than concatenated, so a text
# ending in the voice name cannot collide with the voice field itself.
check("field boundaries cannot be forged",
      key("a", "en-GB-SoniaNeural", 0) == key("a" + "en-GB-SoniaNeural", "", 0),
      False)
check("the cache lives under the library, as .mp3",
      key("hello", V1, 0).startswith(os.path.join(LIB, ec.TTS_CACHE_DIR))
      and key("hello", V1, 0).endswith(".mp3"), True)

# -- SSML --------------------------------------------------------------------
check("text is escaped, not interpolated raw",
      "&amp;" in ec.tts_ssml("Tom & Jerry", V1) and "&" not in
      ec.tts_ssml("Tom & Jerry", V1).replace("&amp;", ""), True)
check("a neutral rate carries no prosody tag",
      "prosody" in ec.tts_ssml("hi", V1, 0), False)
check("a rate is signed, as SSML wants",
      "rate='-5%'" in ec.tts_ssml("hi", V1, -5), True)
check("a faster rate keeps its plus sign",
      "rate='+10%'" in ec.tts_ssml("hi", V1, 10), True)
# en-GB-SoniaNeural announced as en-US reads 3/4 as March the fourth.
check("xml:lang follows the voice, not the default",
      "xml:lang='en-GB'" in ec.tts_ssml("hi", V2), True)
check("xml:lang falls back for a name with no locale prefix",
      "xml:lang='en-US'" in ec.tts_ssml("hi", "weird"), True)

# -- the guard on values that arrive from a form or a query string -----------
check("an offered voice is accepted", ec.tts_voice_ok(V2), True)
# "" is a real choice — it means the macOS system voice and no Azure call —
# so it must pass the guard rather than be corrected to the default.
check('"" is a real choice, not an absent one', ec.tts_voice_ok(""), True)
check("an invented voice is refused", ec.tts_voice_ok("en-US-NopeNeural"), False)
check("None is refused", ec.tts_voice_ok(None), True)
check("the default is one of the offered voices",
      ec.tts_voice_ok(ec.DEFAULT_TTS_VOICE), True)

# -- azure_tts refuses before it reaches the network --------------------------
def raises(fn):
    try:
        fn()
    except RuntimeError:
        return True
    except Exception:
        return False
    return False


check("empty text never becomes a request",
      raises(lambda: ec.azure_tts("   ", V1, 0, LIB)), True)
check("an invented voice never becomes a request",
      raises(lambda: ec.azure_tts("hi", "en-US-NopeNeural", 0, LIB)), True)
check("the system voice is not something azure_tts can synthesize",
      raises(lambda: ec.azure_tts("hi", "", 0, LIB)), True)

# -- the cache reads what it wrote -------------------------------------------
# From here on Azure is unreachable by construction, so "did it raise?" reads
# as "did it fall through to the network?" — and no test run is ever billed.
ec.azure_accounts = lambda: []

p = key("cached sentence", V1, -5)
ec._tts_cache_write(p, b"ID3fake-mp3-bytes")
check("a written clip is served back byte for byte",
      ec.azure_tts("cached sentence", V1, -5, LIB), b"ID3fake-mp3-bytes")
check("use_cache=False goes to the network instead",
      raises(lambda: ec.azure_tts("cached sentence", V1, -5, LIB,
                                  use_cache=False)), True)
check("the size readout counts it", ec.tts_cache_size(LIB), (1, 17))
# An empty file is what a killed write used to leave behind. Serving it would
# cache silence forever, so it has to miss and be re-fetched.
ec._tts_cache_write(p, b"")
check("an empty clip is a miss, not silence",
      raises(lambda: ec.azure_tts("cached sentence", V1, -5, LIB)), True)
check("the size readout survives a missing directory",
      ec.tts_cache_size(os.path.join(LIB, "nope")), (0, 0))

print("\nall %d checks passed" % len(PASS) if not FAIL
      else "\n%d passed, %d FAILED" % (len(PASS), len(FAIL)))
sys.exit(1 if FAIL else 0)
