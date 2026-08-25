#!/usr/bin/env python3
"""Tests for Azure account failover.

    python3 test_azure_accounts.py

One Speech resource is one monthly allowance, and Azure publishes no
"remaining quota" endpoint — a spent free tier is only ever discovered by
being turned away in the middle of a recording you have already made. A second
resource turns that into a pause instead of a lost session, but only if three
things hold: the accounts are found and ordered, a refusal is read for what it
actually is, and a refused account is stood down without being written off.

Nothing here talks to Azure. The parts that matter are the ones that decide
*which* key to hand it, and those are pure.
"""

import json
import os
import sys
import tempfile
from datetime import datetime, timedelta

import english_coach as ec

PASS, FAIL = [], []


def check(name, got, want):
    if got == want:
        PASS.append(name)
        print("  PASS  %s" % name)
    else:
        FAIL.append(name)
        print("  FAIL  %s\n          got:  %r\n          want: %r" % (name, got, want))


AZURE_ENV = ["AZURE_SPEECH_KEY", "AZURE_SPEECH_REGION",
             "AZURE_SPEECH_KEY_2", "AZURE_SPEECH_REGION_2",
             "AZURE_SPEECH_KEY_3", "AZURE_SPEECH_REGION_3"]


def with_env(**kw):
    """Set exactly these Azure env vars, clearing every other one."""
    for k in AZURE_ENV:
        os.environ.pop(k, None)
    for k, v in kw.items():
        os.environ[k] = v


def with_config(d):
    """Point the account reader at a throwaway settings file."""
    p = os.path.join(tempfile.mkdtemp(), "cfg.json")
    if d is not None:
        with open(p, "w", encoding="utf-8") as f:
            json.dump(d, f)
    ec.AZURE_CONFIG_PATH = p
    return p


def lib():
    return tempfile.mkdtemp()


#: 32 chars, so the last four are a real handle. Not a key; nothing dials out.
K1 = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAaaaa"
K2 = "BBBBBBBBBBBBBBBBBBBBBBBBBBBBbbbb"
K3 = "CCCCCCCCCCCCCCCCCCCCCCCCCCCCcccc"


print("\n-- finding the accounts --")

with_config(None)
with_env(AZURE_SPEECH_KEY=K1, AZURE_SPEECH_REGION="eastus")
check("one key in the environment is one account",
      [(a["label"], a["region"], a["id"]) for a in ec.azure_accounts()],
      [("primary", "eastus", "aaaa")])

with_env(AZURE_SPEECH_KEY=K1, AZURE_SPEECH_REGION="eastus",
         AZURE_SPEECH_KEY_2=K2, AZURE_SPEECH_REGION_2="westus")
check("the backup comes second, with its own region",
      [(a["label"], a["region"]) for a in ec.azure_accounts()],
      [("primary", "eastus"), ("backup 1", "westus")])

# The web app copies the saved key into the environment before every call, so
# the same account arrives twice. Counting it twice would double every retry.
with_config({"azure_key": K1, "azure_region": "eastus"})
with_env(AZURE_SPEECH_KEY=K1, AZURE_SPEECH_REGION="eastus")
check("the same key in env and config is one account, not two",
      len(ec.azure_accounts()), 1)

with_config({"azure_key": K1, "azure_region": "eastus",
             "azure_key_2": K2, "azure_region_2": "eastus"})
with_env()
check("both saved keys are found with no environment at all",
      [a["id"] for a in ec.azure_accounts()], ["aaaa", "bbbb"])

with_config({"azure_key": K1,
             "azure_accounts": [{"key": K3, "region": "westus",
                                 "label": "Neo's resource"}]})
with_env()
check("a named account keeps its name",
      [(a["label"], a["id"]) for a in ec.azure_accounts()],
      [("primary", "aaaa"), ("Neo's resource", "cccc")])

with_config({"azure_key": "   ", "azure_key_2": K2})
with_env()
check("a blank key is not an account", [a["id"] for a in ec.azure_accounts()],
      ["bbbb"])

with_config({"azure_key": K1})
with_env()
check("a key with no region gets the default one",
      ec.azure_accounts()[0]["region"], "eastus")

with_config({})
with_env()
check("no keys anywhere is no accounts", ec.azure_accounts(), [])

check("the account id is the last four of the key, never the key",
      ec.azure_account_id(K1), "aaaa")
check("a key too short to have a handle gets a placeholder",
      ec.azure_account_id("ab"), "?")


print("\n-- reading the refusal --")

# The one that matters: a spent free tier is refused with 403 Forbidden AND
# the words "Quota exceeded". Read as auth, it would stand a perfectly good
# account down for a day and tell him his key was wrong.
check("a spent allowance is quota, even though Azure says Forbidden",
      ec.azure_fault_kind({"code": "CancellationErrorCode.Forbidden",
                           "detail": "Quota exceeded for this resource. "
                                     "SessionId: 401f03a9"}),
      "quota")
check("throttling is quota",
      ec.azure_fault_kind({"code": "CancellationErrorCode.TooManyRequests",
                           "detail": "Too many requests"}), "quota")
check("a bad key is auth",
      ec.azure_fault_kind({"code": "CancellationErrorCode.AuthenticationFailure",
                           "detail": "WebSocket upgrade failed: Authentication "
                                     "error (401). SessionId: 9fa2"}), "auth")
check("a bare Forbidden with no quota wording is auth",
      ec.azure_fault_kind({"code": "CancellationErrorCode.Forbidden",
                           "detail": "Forbidden. SessionId: 12ab"}), "auth")
check("a network drop is neither",
      ec.azure_fault_kind({"code": "CancellationErrorCode.ConnectionFailure",
                           "detail": "Connection was closed by the remote host. "
                                     "Error code: 1000. SessionId: 403bd1"}),
      "other")
# Azure appends a hex SessionId to every detail string, and 401/403/429 turn up
# in it by chance. Matching digits rather than words misread those as refusals.
check("digits in a SessionId are not a verdict",
      ec.azure_fault_kind({"code": "", "detail": "SessionId: 403429401ff"}),
      "other")
check("nothing at all is not a refusal we can name",
      ec.azure_fault_kind(None), "other")


print("\n-- standing an account down --")

L = lib()
A = {"id": "aaaa", "label": "primary", "region": "eastus"}
B = {"id": "bbbb", "label": "backup 1", "region": "eastus"}

check("an account nobody has refused is ready", ec.azure_standing_down(A, library=L), 0)

kind = ec.note_azure_refusal(A, {"code": "", "detail": "Quota exceeded"}, library=L)
check("a quota refusal is recorded as quota", kind, "quota")
left = ec.azure_standing_down(A, library=L)
check("a spent account sits out for about three hours",
      3 * 3600 - 5 <= left <= 3 * 3600, True)
check("the other account is untouched by it",
      ec.azure_standing_down(B, library=L), 0)

# The stand-down file gets read by people. A key must never reach it.
raw = open(ec.standdown_path(L), encoding="utf-8").read()
check("the stand-down file names the account, never the key",
      ("aaaa" in raw, K1 in raw, "quota" in raw), (True, False, True))

ec.note_azure_refusal(B, {"code": "CancellationErrorCode.AuthenticationFailure",
                          "detail": "Authentication error (401)"}, library=L)
check("a wrong key sits out for a day, not three hours",
      24 * 3600 - 5 <= ec.azure_standing_down(B, library=L) <= 24 * 3600, True)

ec.clear_azure_standdown(A, library=L)
check("an account that works again is ready again",
      ec.azure_standing_down(A, library=L), 0)
check("clearing one leaves the other standing down",
      ec.azure_standing_down(B, library=L) > 0, True)

# A stand-down is an optimisation. Anything unreadable in it must mean "ready",
# never "refuse to try" — that would turn a corrupt cache into an outage.
check("a stand-down that has expired is ready",
      ec.azure_standing_down(A, state={"aaaa": {
          "until": (datetime.now() - timedelta(minutes=1)).isoformat()}}), 0)
check("a stand-down with a nonsense timestamp is ready",
      ec.azure_standing_down(A, state={"aaaa": {"until": "soon-ish"}}), 0)
check("a stand-down file that is not a dict is ignored",
      ec.azure_standing_down(A, state={}), 0)
check("a missing stand-down file reads as empty",
      ec.read_azure_standdown(library=os.path.join(lib(), "nope")), {})


print("\n-- the usage ledger, per account --")

L2 = lib()
ec.log_azure_usage(600, kind="analysis", library=L2, account="aaaa")
ec.log_azure_usage(300, kind="practice", library=L2, account="bbbb")
ec.log_azure_usage(120, kind="analysis", library=L2)          # pre-failover row
s = ec.azure_usage_summary(library=L2, month=datetime.now().strftime("%Y-%m"))
check("audio is split by the account that did the work",
      s["by_account"], {"aaaa": 600.0, "bbbb": 300.0, "": 120.0})
check("the kind breakdown still answers the old question",
      s["by_kind"], {"analysis": 720.0, "practice": 300.0})
check("a row with no account still counts toward the total",
      s["seconds"], 1020.0)

rows = json.load(open(ec.usage_path(L2), encoding="utf-8"))
check("a row written without an account carries no empty acct field",
      "acct" in rows[2], False)


# ---------------------------------------------------------------------------
# The failover itself, against a stand-in for the Speech SDK.
#
# The order attempts are made in is the whole feature, and it is the one thing
# no amount of testing the pure helpers can show. `azure_pronunciation` imports
# the SDK inside the function, so a module planted in sys.modules is enough to
# watch every key it hands over and script what Azure says back.
# ---------------------------------------------------------------------------

import types

TRIED = []          # (key, region) in the order they were attempted
SCRIPT = {}         # key -> "ok" | a cancellation detail string


class _Sig:
    def __init__(self): self.fn = None
    def connect(self, fn): self.fn = fn


class _Word:
    word, accuracy_score, error_type = "hello", 95, "None"


class _PAResult:
    accuracy_score = fluency_score = completeness_score = 95
    pronunciation_score = prosody_score = 95
    words = [_Word()]


class _Props:
    def get(self, _pid): return json.dumps(
        {"NBest": [{"Words": [{"Offset": 0, "Duration": 5000000,
                               "Phonemes": []}]}]})


class _Recognizer:
    def __init__(self, speech_config=None, audio_config=None, language=None):
        self.key = speech_config.key
        TRIED.append((speech_config.key, speech_config.region))
        self.recognized, self.session_stopped, self.canceled = _Sig(), _Sig(), _Sig()

    def start_continuous_recognition(self):
        outcome = SCRIPT.get(self.key, "ok")
        if outcome == "ok":
            res = types.SimpleNamespace(
                reason=_SDK.ResultReason.RecognizedSpeech, properties=_Props())
            self.recognized.fn(types.SimpleNamespace(result=res))
            self.session_stopped.fn(None)
        else:
            self.canceled.fn(types.SimpleNamespace(
                cancellation_details=types.SimpleNamespace(
                    reason="CancellationReason.Error", error_code="Forbidden",
                    error_details=outcome)))

    def stop_continuous_recognition(self): pass


class _SpeechConfig:
    def __init__(self, subscription=None, region=None):
        self.key, self.region = subscription, region


class _PAConfig:
    def __init__(self, **kw): pass
    def enable_prosody_assessment(self): pass
    def apply_to(self, _r): pass


_SDK = types.SimpleNamespace(
    SpeechConfig=_SpeechConfig,
    SpeechRecognizer=_Recognizer,
    PronunciationAssessmentConfig=_PAConfig,
    PronunciationAssessmentResult=lambda _res: _PAResult(),
    PronunciationAssessmentGradingSystem=types.SimpleNamespace(HundredMark=1),
    PronunciationAssessmentGranularity=types.SimpleNamespace(Phoneme=1),
    ResultReason=types.SimpleNamespace(RecognizedSpeech="RecognizedSpeech"),
    PropertyId=types.SimpleNamespace(SpeechServiceResponse_JsonResult=1),
    audio=types.SimpleNamespace(AudioConfig=lambda filename=None: None),
)
# `import azure.cognitiveservices.speech as speechsdk` walks the package chain,
# so each level has to exist as a module AND as an attribute of its parent.
_pkg = types.ModuleType("azure")
_sub = types.ModuleType("azure.cognitiveservices")
_pkg.cognitiveservices = _sub
_sub.speech = _SDK
sys.modules["azure"] = _pkg
sys.modules["azure.cognitiveservices"] = _sub
sys.modules["azure.cognitiveservices.speech"] = _SDK

# The backoff between patient retries is real seconds, and `azure_pronunciation`
# imports `time` itself, so the only place to reach it is the module both share.
# Nothing below depends on a clock; put it back at the end of the file.
_REAL_SLEEP = __import__("time").sleep
__import__("time").sleep = lambda _s: None

QUOTA = "Quota exceeded for this resource. SessionId: 401f03a9"
BADKEY = "WebSocket upgrade failed: Authentication error (401). SessionId: 9f"

ec._to_wav_16k_mono = lambda p: p
ec._wav_seconds = lambda p: 12.0


def score(script, accounts, library):
    """Run one scoring call against the stand-in. Returns (result, tried)."""
    global SCRIPT
    SCRIPT, TRIED[:] = script, []
    ec.library_dir = lambda: library
    with_config({"azure_accounts": accounts})
    with_env()
    return ec.azure_pronunciation("nope.wav", "hello", locale="en-US"), list(TRIED)


TWO = [{"key": K1, "region": "eastus", "label": "primary"},
       {"key": K2, "region": "westus", "label": "backup"}]

print("\n-- failing over --")

L3 = lib()
out, tried = score({K1: QUOTA}, TWO, L3)
check("a spent primary falls straight through to the backup",
      [t[0][-4:] for t in tried], ["aaaa", "bbbb"])
check("the backup is dialled in its own region", tried[1][1], "westus")
check("the score comes back scored, not refused",
      (out["pron_score"], out["azure_fault"]), (95, None))
check("the report says which account produced the number",
      (out["account"], out["account_id"]), ("backup", "bbbb"))
check("and says out loud that the first choice refused",
      bool([w for w in out.get("warnings", []) if "Quota exceeded" in w
            and "backup" in w]), True)
check("the spent account is now standing down",
      ec.azure_standing_down({"id": "aaaa"}, library=L3) > 0, True)
check("the one that worked is not", ec.azure_standing_down({"id": "bbbb"},
                                                           library=L3), 0)
check("the audio is billed to the account that did the work",
      ec.azure_usage_summary(library=L3)["by_account"], {"bbbb": 12.0})

# Second call, same session: the primary is already known to be spent, so it
# must not cost another refusal. This is the difference between a backup that
# works and one that doubles the wait on every recording for three hours.
out, tried = score({K1: QUOTA}, TWO, L3)
check("a standing-down account is skipped entirely next time",
      [t[0][-4:] for t in tried], ["bbbb"])

L4 = lib()
out, tried = score({}, TWO, L4)
check("nothing is tried after the first account works",
      [t[0][-4:] for t in tried], ["aaaa"])
check("no warning when the primary was fine", out.get("warnings"), None)

# The 50/50 tier-propagation blip: both keys refuse the first pass, and the
# patient retries are what get through. Failing over must not have cost the
# retry that made this work in the first place.
L5 = lib()
FLAKY = {"n": 0}


class _Flaky(_Recognizer):
    def start_continuous_recognition(self):
        FLAKY["n"] += 1
        if FLAKY["n"] <= 2:
            self.canceled.fn(types.SimpleNamespace(
                cancellation_details=types.SimpleNamespace(
                    reason="CancellationReason.Error", error_code="Forbidden",
                    error_details=QUOTA)))
        else:
            _Recognizer.start_continuous_recognition(self)


_SDK.SpeechRecognizer = _Flaky
out, tried = score({}, TWO, L5)
check("when both refuse once, the patient retries still happen",
      [t[0][-4:] for t in tried], ["aaaa", "bbbb", "aaaa"])
check("and the third attempt's score is the one returned",
      out["pron_score"], 95)
_SDK.SpeechRecognizer = _Recognizer

# A single account must behave exactly as it did before any of this existed:
# three attempts, then the real reason.
L6 = lib()
out, tried = score({K1: QUOTA}, [TWO[0]], L6)
check("one account still gets its three attempts", len(tried), 3)
check("and still reports the reason Azure gave",
      bool(out["azure_fault"]) and "Quota" in out["azure_fault"]["detail"], True)

# A wrong key is not worth a second attempt — but it must not stop the good
# account behind it from being tried.
L7 = lib()
out, tried = score({K1: BADKEY}, TWO, L7)
check("a bad key is tried once, then dropped for the rest of the call",
      [t[0][-4:] for t in tried], ["aaaa", "bbbb"])
check("a bad key sits out for a day, not three hours",
      ec.azure_standing_down({"id": "aaaa"}, library=L7) > 12 * 3600, True)

# Silence is not a refusal. Handing the same silent recording to a second
# resource cannot make Azure hear it, and would bill for the privilege.
L8 = lib()


class _Silent(_Recognizer):
    def start_continuous_recognition(self):
        self.canceled.fn(types.SimpleNamespace(
            cancellation_details=types.SimpleNamespace(
                reason="CancellationReason.EndOfStream", error_code="",
                error_details="")))


_SDK.SpeechRecognizer = _Silent
out, tried = score({}, TWO, L8)
check("a recording Azure hears nothing in is not retried on another key",
      len(tried), 1)
check("and no account is blamed for it", ec.read_azure_standdown(library=L8), {})
_SDK.SpeechRecognizer = _Recognizer

# Every account spent. The point here is that he is told, rather than being
# left with a silent zero and no idea which resource to go and top up.
L9 = lib()
out, tried = score({K1: QUOTA, K2: QUOTA}, TWO, L9)
check("with both spent, both are named in the warning",
      bool([w for w in out.get("warnings", [])
            if w.startswith("All 2 Azure accounts refused")
            and "…aaaa" in w and "…bbbb" in w]), True)
check("and no score is invented", out["pron_score"], None)

# Every account standing down is not a reason to stop working: the stand-down
# is a guess about the future, and this is the moment it can be checked.
L10 = lib()
ec.note_azure_refusal({"id": "aaaa", "label": "p", "region": "eastus"},
                      {"detail": QUOTA}, library=L10)
ec.note_azure_refusal({"id": "bbbb", "label": "b", "region": "westus"},
                      {"detail": QUOTA}, library=L10)
out, tried = score({}, TWO, L10)
check("when every account is standing down, they are all tried anyway",
      [t[0][-4:] for t in tried], ["aaaa"])

__import__("time").sleep = _REAL_SLEEP

print("\n%d passed, %d failed" % (len(PASS), len(FAIL)))
sys.exit(1 if FAIL else 0)
