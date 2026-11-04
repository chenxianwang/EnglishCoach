"""Cache sound boundaries for the exact bytes played by the comparison panel."""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import threading

import english_coach as ec

_LOCK = threading.Lock()
VERSION = 1


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _cache_path(library, word, reference, audio_digest):
    key = digest(json.dumps([VERSION, word.strip().lower(), reference.strip().lower(),
                             audio_digest], ensure_ascii=False).encode())
    return Path(library, "practice_feedback", key + ".json")


def _summary(assessment, note=""):
    phones = []
    for word in assessment.get("words") or []:
        for phone in word.get("pdetail") or []:
            start, end = phone.get("start"), phone.get("end")
            if (isinstance(start, (float, int)) and isinstance(end, (float, int))
                    and math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
                phones.append(dict(p=str(phone.get("p") or ""), s=phone.get("s", -1),
                                   start=start, end=end))
    phones.sort(key=lambda p: p["start"])
    return dict(phones=phones, score=assessment.get("accuracy"), note=note)


def cache_assessment(library, word, reference, audio_digest, assessment, note=""):
    result = _summary(assessment, note)
    if not result["phones"]:
        return result
    path = _cache_path(library, word, reference, audio_digest)
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         suffix=".tmp", delete=False) as f:
            staging = f.name
            json.dump(result, f, ensure_ascii=False, allow_nan=False)
        os.replace(staging, path)
    finally:
        if staging and os.path.exists(staging):
            os.remove(staging)
    return result


def _assess(library, word, reference, data, suffix):
    key = digest(data)
    path = _cache_path(library, word, reference, key)
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("phones"):
            return result
    except (OSError, ValueError, AttributeError):
        pass
    filename = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            filename = f.name
            f.write(data)
        assessment = ec.azure_pronunciation(filename, reference, enable_prosody=False,
                                            enable_miscue=False, locale="en-US",
                                            usage_kind="practice")
        result = cache_assessment(library, word, reference, key, assessment)
        if not result["phones"]:
            raise ValueError("Azure could not locate the sounds in this clip. "
                             "Check your Azure settings, or try a clearer recording.")
        return result
    finally:
        if filename and os.path.exists(filename):
            os.remove(filename)


def analyze_pair(library, word, reference, own_bytes, reference_bytes):
    # A retry or another tab reuses the same result; a new recording or voice
    # receives a different content key. The reference is reused across attempts.
    with _LOCK:
        own = _assess(library, word, reference, own_bytes, ".wav")
        standard = _assess(library, word, reference, reference_bytes, ".mp3")
    return dict(own=own, reference=standard,
                own_sha256=digest(own_bytes), reference_sha256=digest(reference_bytes))
