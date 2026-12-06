#!/usr/bin/env python3
"""
English Speaking Coach — web version
====================================

Runs the whole thing in your browser: the upload form AND the dashboard live
on one page, so there's no separate desktop window.

    pip install flask
    python english_coach_web.py
    # then open http://localhost:8000

Click "➕ New analysis" in the sidebar to upload a recording + transcript and
run it. Results drop straight into the dashboard with all your recordings and
the progress summary.
"""

import html
import json
import os
import re
import secrets
import sys
import threading
import time
import traceback
import uuid
import webbrowser
from datetime import timedelta
from urllib.parse import quote

try:
    from flask import Flask, request, redirect, session
    from werkzeug.security import generate_password_hash, check_password_hash
    from werkzeug.utils import secure_filename
except ImportError:
    raise SystemExit(
        "This needs Flask. Install it once with:\n\n    pip install flask\n")

import english_coach as ec

HERE = os.path.dirname(os.path.abspath(__file__))
LIBRARY = ec.library_dir()            # <project>/VideoAudioFiles
CONFIG_PATH = os.path.join(os.path.expanduser("~"), ".english_coach.json")
AUDIO_EXTS = (".m4a", ".mp3", ".wav", ".mp4", ".mov", ".aac", ".flac", ".ogg")


def safe_folder(raw):
    """Sanitise a user-typed save folder into a relative path under LIBRARY.

    Anything that could escape the library is dropped rather than rejected, so
    a stray slash or a pasted absolute path degrades to a sensible folder name
    instead of an error: "..", "." and empty segments go, drive letters and
    leading slashes go with them. Returns "" for "save at the top level".
    """
    parts = []
    for seg in (raw or "").replace("\\", "/").split("/"):
        seg = seg.strip().strip(".").strip()
        if not seg or seg in (".", "..") or ":" in seg:
            continue
        parts.append(os.path.basename(seg))
    return os.path.join(*parts) if parts else ""


def rec_dir(stem, create=True, folder=""):
    """Where one recording's files live: LIBRARY/<folder>/<stem>/."""
    lib = os.path.join(LIBRARY, safe_folder(folder)) if folder else LIBRARY
    return ec.rec_dir_for(stem, library=lib, create=create)


def existing_folders():
    """Save folders already in use — the ones holding recording folders.

    Offered as autocomplete so the same month or topic doesn't end up spelled
    three different ways.
    """
    found = set()
    for dirpath, _dirs, files in os.walk(LIBRARY):
        is_recording = (any(f.endswith(".result.json") for f in files)
                        or any(f.lower().endswith(ec._AV) for f in files))
        if not is_recording:
            continue
        rel = os.path.relpath(os.path.dirname(dirpath), LIBRARY)
        if rel not in (".", os.pardir) and not rel.startswith(os.pardir):
            found.add(rel)
    return sorted(found)


word_ipa = ec.word_ipa   # single CMUdict-backed IPA lookup, shared with the engine


def safe_name(filename):
    """Keep the original filename (spaces and all) but strip any path parts /
    traversal, so folder names match what the desktop app makes."""
    n = os.path.basename((filename or "").replace("\\", "/").split("/")[-1])
    n = n.replace("..", "").strip()
    return n or "recording"

app = Flask(__name__)

# Real-time transcription (sherpa-onnx) mounted directly on this app, so live
# transcribe works in ONE process — no separate service needed. Requires
# `pip install flask-sock sherpa-onnx` and a downloaded streaming model
# (SHERPA_MODEL_DIR). If those aren't present the route still exists and the
# session just reports "model not loaded" instead of failing to connect.
LIVE_WS_AVAILABLE = False
try:
    from flask_sock import Sock as _Sock
    import transcribe_service as _tsvc
    _live_sock = _Sock(app)

    @_live_sock.route("/v1/stream")
    def _live_stream(ws):
        # belt-and-suspenders: @app.before_request already gates this route,
        # but the sock upgrade lifecycle is different enough from a normal
        # request/response that it's worth checking again right here.
        if not session.get("authed"):
            ws.close()
            return
        try:
            sr = int(request.args.get("sample_rate", 16000))
        except (TypeError, ValueError):
            sr = 16000
        _tsvc.stream_session(ws, sr)
    LIVE_WS_AVAILABLE = True
except Exception:
    LIVE_WS_AVAILABLE = False   # flask-sock not installed — live transcribe off

# in-memory progress for running analyses: job_id -> dict
JOBS = {}


def load_config():
    try:
        with open(CONFIG_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_config(cfg):
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f)
    except Exception:
        pass


# The prompts the Setting Panel exposes for editing. `needs` is a substring the
# saved text must keep — the placeholder or field name the rest of the pipeline
# depends on, so a well-meaning edit can't silently break analysis.
EDITABLE_PROMPTS = {
    "analysis": {
        "cfg": "analysis_prompt",
        "attr": "ANALYSIS_PROMPT_OVERRIDE",
        "default": "ANALYSIS_PROMPT",
        "needs": "{transcript}",
        "why": "that placeholder is where your recording's text gets inserted, so "
               "without it the model would be asked to analyze nothing",
        "title": "Grammar analysis prompt",
        "blurb": "Sent to DeepSeek/Anthropic for every recording you analyze, "
                 "alongside the transcript. It must keep asking for the same JSON "
                 "shape, or the report can't be rendered.",
    },
    "vocab_photo": {
        "cfg": "vocab_photo_prompt",
        "attr": "VOCAB_PHOTO_PROMPT_OVERRIDE",
        "default": "VOCAB_PHOTO_PROMPT",
        "needs": '"items"',
        "why": "the Vocabulary panel reads the word list out of that JSON field",
        "title": "Photo vocabulary prompt",
        "blurb": "Sent to Kimi/Anthropic with the picture behind Vocabulary &amp; "
                 "chunks &rarr; From photo &rarr; Find vocabulary in this photo. "
                 "Keep the <code>scenario</code> and <code>description</code> "
                 "fields too, or the topic tag and the photo description go blank.",
    },
}


def _apply_prompts(cfg=None):
    """Push the Setting Panel's prompts into the engine. Analysis runs in a
    background thread of this same process, so a module attribute is enough."""
    cfg = load_config() if cfg is None else cfg
    for spec in EDITABLE_PROMPTS.values():
        setattr(ec, spec["attr"], (cfg.get(spec["cfg"]) or "").strip())


_apply_prompts()


# Practice scores, vocabulary, grammar log, listening SRS, ear-training and
# Mandarin-contrast stats — everything the client used to keep only in
# localStorage (device-only, invisible from a second browser/device). Stored
# next to history.json so it rides along with the recordings it's about.
PROGRESS_PATH = os.path.join(LIBRARY, "progress.json")
# Guards the read-modify-write below. The Flask dev server runs threaded, so
# two near-simultaneous saves (e.g. two tabs/devices) could otherwise both
# read the same old state and the second write silently discards the first's
# keys — this serializes them so every write starts from the latest commit.
_progress_lock = threading.Lock()


def load_progress():
    try:
        with open(PROGRESS_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_progress(data):
    """Atomic write (temp file + rename) — a plain open(...,'w') truncates the
    file before writing the new content, so a GET landing in that window would
    see an empty/partial file and load_progress() would report "no data yet".
    A client seeing that false-empty signal would then treat itself as the
    first-ever sync and push its own (possibly smaller) local snapshot up,
    silently wiping out whatever richer data was mid-write. This is exactly
    what happened once already — os.replace() is atomic, so a reader always
    sees either the fully-old or fully-new file, never a truncated one."""
    try:
        os.makedirs(os.path.dirname(PROGRESS_PATH), exist_ok=True)
        tmp = PROGRESS_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, PROGRESS_PATH)
    except Exception:
        pass


def _is_score_history(d):
    """True if every value in dict `d` is a list — the shape of ec_scores
    (word -> [{s, d}, ...]). Used to decide whether a key's sub-entries can be
    unioned instead of the whole value being replaced."""
    return isinstance(d, dict) and all(isinstance(v, list) for v in d.values())


def _entry_key(e):
    return json.dumps(e, sort_keys=True) if isinstance(e, (dict, list)) else e


def _merge_entry_lists(old_list, new_list):
    """Merge two snapshots of one word's attempt list without losing attempts.

    The client always POSTs its whole list, so `new_list` normally repeats
    everything already in `old_list` plus whatever it just logged. Naive
    concatenation would double every shared entry; set-style dedup (what this
    used to do) goes wrong in the other direction and is much worse: two
    genuinely separate attempts at the same word, on the same day, that happen
    to score the same number are byte-identical `{s, d}` dicts, so one of them
    was silently thrown away. With integer scores and repeat drilling that
    collides constantly — it had already eaten ~9% of the recorded attempts in
    this library before this fix.

    So: match on identity where we can, and on multiplicity where we can't.
      * entries carrying an `i` (a client-minted unique id, see logScore) are
        matched by that id — exact, order-independent, no false collisions;
      * legacy entries without one are matched by count: if `old` holds two
        copies of an identical entry and `new` holds three, the result holds
        three. A resent snapshot adds nothing; a real third attempt is kept.

    Everything in `old` survives — the only thing a POST can do to a word's
    history here is grow it. Order is preserved (old first, genuinely-new
    entries appended), which is also chronological, since attempts are only
    ever appended.
    """
    if not isinstance(old_list, list):
        return new_list
    if not isinstance(new_list, list):
        return old_list

    old_ids = {e["i"] for e in old_list if isinstance(e, dict) and e.get("i")}
    old_counts = {}
    for e in old_list:
        if not (isinstance(e, dict) and e.get("i")):
            k = _entry_key(e)
            old_counts[k] = old_counts.get(k, 0) + 1

    out = list(old_list)
    seen_counts = {}
    for e in new_list:
        if isinstance(e, dict) and e.get("i"):
            if e["i"] not in old_ids:
                old_ids.add(e["i"])
                out.append(e)
            continue
        k = _entry_key(e)
        seen_counts[k] = seen_counts.get(k, 0) + 1
        if seen_counts[k] > old_counts.get(k, 0):
            out.append(e)
    return out


def _merge_progress(old, new, replace_keys=()):
    """Per-key last-write-wins, with one exception: for a key shaped like
    ec_scores (a dict of word -> list of score entries), merge each word's
    list instead of replacing the whole dict.

    Plain last-write-wins works fine for a single device, but two devices (or
    two tabs) syncing minutes apart both send their own full ec_scores
    snapshot — whichever POSTs second would otherwise silently discard scores
    the first one just logged. That's exactly what happened once already, so
    this key gets the safer treatment; everything else keeps simple replace.

    Because merging can only ever grow a list, a client that genuinely wants to
    drop history (the "Reset history" button) can't express that as a snapshot —
    it has to name the key in `replace_keys`, which forces a plain overwrite.
    """
    merged = dict(old)
    for key, new_val in new.items():
        old_val = old.get(key)
        if key in replace_keys:
            merged[key] = new_val
        elif _is_score_history(new_val) and _is_score_history(old_val):
            combined = dict(old_val)
            for word, new_list in new_val.items():
                combined[word] = _merge_entry_lists(combined.get(word, []), new_list)
            merged[key] = combined
        else:
            merged[key] = new_val
    return merged


@app.route("/api/azure_usage")
def api_azure_usage():
    """How much audio this app has sent to Azure this month.

    Deliberately not "your Azure quota": there is no endpoint that reports
    that. Azure exposes consumption only as an Azure Monitor metric on the
    Cognitive Services account, which needs Azure AD credentials this app does
    not hold. So this is a self-meter — exact for this app, blind to anything
    else using the same key — and the UI says so.
    """
    from flask import jsonify
    cfg = load_config()
    try:
        allowance = float(cfg.get("azure_allowance_hours", 5) or 0)
    except (TypeError, ValueError):
        allowance = 0.0
    try:
        return jsonify(ec.azure_usage_summary(
            LIBRARY, allowance_hours=allowance,
            billing_since=cfg.get("azure_billing_since", "")))
    except Exception as e:                             # noqa: BLE001
        return jsonify(error=str(e)[:150], hours=0, allowance_hours=allowance)


@app.route("/api/progress", methods=["GET", "POST"])
def api_progress():
    """The server-side replacement for localStorage: GET returns everything,
    POST merges in whichever keys the client is updating. Most keys are
    per-key last-write-wins (fine for one person on at most a couple of
    devices); ec_scores is unioned instead — see _merge_progress."""
    from flask import jsonify
    if request.method == "GET":
        return jsonify(load_progress())
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="expected a JSON object"), 400
    payload = dict(payload)
    # opt-in overwrite, for the rare client action that means "delete", not
    # "here's my latest snapshot" — see _merge_progress
    replace = payload.pop("__replace", None)
    replace = tuple(replace) if isinstance(replace, list) else ()
    with _progress_lock:
        data = _merge_progress(load_progress(), payload, replace)
        save_progress(data)
    return jsonify(ok=True)


def _get_or_create_secret_key():
    """Flask session-signing key. Generated once and persisted, so restarting
    the server (or the launchd service) doesn't invalidate every session."""
    cfg = load_config()
    key = cfg.get("secret_key")
    if not key:
        key = secrets.token_hex(32)
        save_config({**cfg, "secret_key": key})
    return key


def _ensure_web_password():
    """First boot only: generate a random login password rather than exposing
    a public "choose your password" form — with the app now reachable on the
    open internet, the first stranger to hit that form before the owner does
    would get to set (and lock in) the password instead. Printed once, here,
    never sent over the network."""
    cfg = load_config()
    if cfg.get("web_password_hash"):
        return
    pw = secrets.token_urlsafe(9)
    save_config({**cfg, "web_password_hash": generate_password_hash(pw)})
    print("=" * 60)
    print("No login password was set for the web app — generated one:")
    print("    %s" % pw)
    print("Log in with it at /login, then set your own from the Setting Panel.")
    print("=" * 60)


app.secret_key = _get_or_create_secret_key()
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=30)
_ensure_web_password()

_PUBLIC_PATHS = ("/login",)
_PUBLIC_PREFIXES = ("/static/",)


@app.before_request
def _require_login():
    p = request.path
    if p in _PUBLIC_PATHS or any(p.startswith(pre) for pre in _PUBLIC_PREFIXES):
        return
    if not session.get("authed"):
        nxt = quote(request.full_path if request.query_string else request.path, safe="")
        return redirect("/login?next=" + nxt)


@app.route("/login", methods=["GET", "POST"])
def login():
    error = ""
    if request.method == "POST":
        cfg = load_config()
        if check_password_hash(cfg.get("web_password_hash", ""), request.form.get("password", "")):
            session.permanent = True
            session["authed"] = True
            return redirect(request.args.get("next") or "/")
        error = "Wrong password."
    return ("""
    <!doctype html><html><head><title>English Coach — Login</title>
    <meta name='viewport' content='width=device-width,initial-scale=1'>
    <style>
      body{background:#0b0f16;color:#e7ecf3;font-family:system-ui,sans-serif;
           display:flex;align-items:center;justify-content:center;height:100vh;margin:0}
      form{background:#151b26;padding:32px 36px;border-radius:14px;width:280px;
           border:1px solid #22343f}
      h1{font-size:20px;margin:0 0 18px}
      input{width:100%%;box-sizing:border-box;padding:9px 11px;border-radius:8px;
            border:1px solid #22343f;background:#0b0f16;color:#e7ecf3;font-size:15px}
      button{margin-top:12px;width:100%%;padding:10px;border-radius:8px;border:0;
             background:#46b3c9;color:#08222b;font-weight:700;cursor:pointer;font-size:15px}
      p.err{color:#ff6b6b;margin:0 0 12px}
    </style></head><body>
    <form method='post'>
      <h1>English Coach</h1>
      %s
      <input type='password' name='password' placeholder='Password' autofocus required>
      <button type='submit'>Log in</button>
    </form></body></html>
    """ % (("<p class='err'>%s</p>" % error) if error else ""))


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")


@app.route("/change_password", methods=["POST"])
def change_password():
    new_pw = request.form.get("new_password", "").strip()
    if not new_pw:
        return redirect("/?p=settings&msg=" + quote("Password cannot be empty."))
    save_config({**load_config(), "web_password_hash": generate_password_hash(new_pw)})
    return redirect("/?p=settings&msg=" + quote("✓ Password updated."))


def _persist_keys_from_form(form):
    """Read Azure/DeepSeek/Anthropic/Kimi keys off a submitted form (falling
    back to whatever's already set), push them into the process environment,
    and persist them to disk. Shared by /settings and /analyze, since a key
    can be saved from either the Setting Panel or the analysis form."""
    cfg = load_config()
    azure_key = form.get("azure_key", "").strip() or os.environ.get("AZURE_SPEECH_KEY") or cfg.get("azure_key", "")
    azure_region = form.get("azure_region", "").strip() or cfg.get("azure_region", "eastus")
    # A second Speech resource, used automatically when the first is refused.
    # Azure has no quota-remaining API, so a spent free tier is only ever
    # discovered by being turned away mid-recording; this is what turns that
    # into a pause instead of a lost session.
    azure_key_2 = form.get("azure_key_2", "").strip() or os.environ.get("AZURE_SPEECH_KEY_2") or cfg.get("azure_key_2", "")
    azure_region_2 = form.get("azure_region_2", "").strip() or cfg.get("azure_region_2", "eastus")
    anthropic_key = form.get("anthropic_key", "").strip() or os.environ.get("ANTHROPIC_API_KEY") or cfg.get("anthropic_key", "")
    deepseek_key = form.get("deepseek_key", "").strip() or os.environ.get("DEEPSEEK_API_KEY") or cfg.get("deepseek_key", "")
    kimi_key = form.get("kimi_key", "").strip() or os.environ.get("KIMI_API_KEY") or cfg.get("kimi_key", "")
    if azure_key:
        os.environ["AZURE_SPEECH_KEY"] = azure_key
    if azure_region:
        os.environ["AZURE_SPEECH_REGION"] = azure_region
    if azure_key_2:
        os.environ["AZURE_SPEECH_KEY_2"] = azure_key_2
    if azure_region_2:
        os.environ["AZURE_SPEECH_REGION_2"] = azure_region_2
    if anthropic_key:
        os.environ["ANTHROPIC_API_KEY"] = anthropic_key
    if deepseek_key:
        os.environ["DEEPSEEK_API_KEY"] = deepseek_key
    if kimi_key:
        os.environ["KIMI_API_KEY"] = kimi_key
    # a DeepSeek key present means "use DeepSeek"; llm_analyze auto-detects
    os.environ["LLM_PROVIDER"] = "deepseek" if deepseek_key else "anthropic"
    keys = {"azure_key": azure_key, "azure_region": azure_region,
            "azure_key_2": azure_key_2, "azure_region_2": azure_region_2,
            "anthropic_key": anthropic_key, "deepseek_key": deepseek_key,
            "kimi_key": kimi_key}
    # Not a key, but it lives with them: the monthly Azure allowance the usage
    # meter measures against. Blank means "leave as is"; 0 is a real choice
    # (pay-as-you-go), so it must not be treated as absent.
    raw = form.get("azure_allowance_hours", "")
    if str(raw).strip() != "":
        try:
            keys["azure_allowance_hours"] = max(0.0, float(raw))
        except (TypeError, ValueError):
            pass
    # The day the resource stopped being free. Blank is meaningful here — it
    # means "bill everything" — so unlike the keys above, an empty box is
    # stored rather than ignored. A date input only ever posts ISO or "".
    since = str(form.get("azure_billing_since", "")).strip()
    if "azure_billing_since" in form:
        keys["azure_billing_since"] = since
    # Which voice reads the app aloud. "" is a real choice here — it means the
    # macOS system voice and no Azure call at all — so this is validated
    # against the offered list rather than tested for truthiness.
    if "tts_voice" in form:
        v = str(form.get("tts_voice", "")).strip()
        keys["tts_voice"] = v if ec.tts_voice_ok(v) else ec.DEFAULT_TTS_VOICE
    save_config({**cfg, **keys})
    return keys


def _protected_media():
    """Media with no result.json beside it — never analyzed, never prunable."""
    files, size = 0, 0
    for dirpath, _dirs, names in os.walk(LIBRARY):
        if any(f.endswith(".result.json") for f in names):
            continue
        for fn in names:
            if fn.lower().endswith(ec._AV):
                try:
                    size += os.path.getsize(os.path.join(dirpath, fn))
                    files += 1
                except OSError:
                    pass
    return files, size


def _storage_card():
    """Reclaim the space recordings take, without losing any report."""
    rows, total = ec.prunable_media()
    pfiles, psize = _protected_media()
    folders = len({r[3] for r in rows})
    oldest = ""
    if rows:
        import datetime
        oldest = datetime.datetime.fromtimestamp(rows[0][2]).strftime("%b %-d, %Y")

    if not rows:
        body = ("<p class='hint' style='margin:0'>Nothing to reclaim — every "
                "analyzed recording has already had its audio removed.</p>")
    else:
        opts = "".join(
            "<option value='%d'%s>%s</option>"
            % (d, " selected" if d == 0 else "", label)
            for d, label in ((0, "all analyzed recordings"),
                             (30, "older than 30 days"),
                             (60, "older than 60 days"),
                             (90, "older than 90 days")))
        body = ("<p style='margin:0 0 10px'><b>%s</b> in <b>%d</b> audio file(s) "
                "across %d analyzed recording(s), oldest from %s.</p>"
                "<form method='post' action='/prune_media' style='margin:0' "
                "onsubmit=\"return confirm('Delete the audio for these recordings? "
                "Scores and transcripts are kept, but playback is gone for good.')\">"
                "<label class='hint'>Delete audio for "
                "<select name='older_than'>%s</select></label>"
                "<div style='margin-top:12px'>"
                "<button type='submit' class='btn'>&#128451; Free up space</button>"
                "</div></form>"
                % (ec._fmt_bytes(total), len(rows), folders, ec._esc(oldest), opts))

    protected = ""
    if pfiles:
        protected = ("<p class='hint' style='margin:12px 0 0;border-top:1px solid "
                     "var(--line);padding-top:10px'>🔒 <b>%s</b> in %d file(s) is "
                     "left alone: audio with no analysis beside it has never been "
                     "scored, so deleting it would lose the only copy. Analyze a "
                     "recording first and it becomes reclaimable.</p>"
                     % (ec._fmt_bytes(psize), pfiles))

    return ("""
      <div class='card'>
        <h2 style='margin-top:0'>Recording storage</h2>
        <p class='hint' style='margin:0 0 12px'>Deletes only the audio/video.
          Each recording keeps its <code>result.json</code>, transcript and
          polished text, so every score, the word-level detail and all the
          vocabulary panels stay exactly as they are — you just lose playback
          for those recordings. This cannot be undone.</p>
        %s%s
      </div>
    """ % (body, protected))


def _prompt_form(name, cfg):
    """One editable-prompt card: the live text, plus Save and Restore default."""
    spec = EDITABLE_PROMPTS[name]
    custom = (cfg.get(spec["cfg"]) or "").strip()
    state = ("<b style='color:var(--accent)'>Customised.</b> Restore the default "
             "to go back to the built-in one."
             if custom else "Currently the built-in default.")
    return ("""
      <form method='post' action='/prompt'>
        <input type='hidden' name='which' value='%s'>
        <div class='card'>
          <h2 style='margin-top:0'>%s</h2>
          <p class='hint' style='margin:0 0 10px'>%s %s</p>
          <textarea name='text' rows='22' spellcheck='false'
            style='width:100%%;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
                   font-size:12.5px;line-height:1.5;background:#0d1b22;color:#dbe6ea;
                   border:1px solid var(--line);border-radius:8px;padding:10px'>%s</textarea>
        </div>
        <button type='submit' style='font-size:16px;padding:10px 20px;border-radius:10px;
           border:0;background:var(--accent);color:#08222b;font-weight:700;cursor:pointer'>
           💾 Save prompt</button>
        <button type='submit' name='reset' value='1' class='btn small'
           style='margin-left:10px'
           onclick="return confirm('Discard your edits and restore the built-in prompt?')"
           >&#8635; Restore default</button>
      </form>
    """ % (name, spec["title"], spec["blurb"], state,
           html.escape(custom or getattr(ec, spec["default"]))))


def _azure_accounts_note():
    """One line per Speech resource: is it ready, or sitting out and why.

    The stand-down is invisible otherwise, and an invisible one looks exactly
    like a key that stopped working — this is the panel where he would come to
    find out which.
    """
    try:
        accts = ec.azure_accounts()
        state = ec.read_azure_standdown()
    except Exception:                                  # noqa: BLE001
        return ""
    if not accts:
        return ("<p class='hint' style='margin:6px 0 0'>No Azure account set "
                "yet — pronunciation scoring is off.</p>")
    rows = []
    for a in accts:
        left = ec.azure_standing_down(a, state)
        if not left:
            rows.append("✓ %s (…%s, %s) — ready"
                        % (html.escape(a["label"]), html.escape(a["id"]),
                           html.escape(a["region"])))
            continue
        r = state.get(a["id"], {})
        mins = max(1, int(round(left / 60.0)))
        rows.append("⏸ %s (…%s, %s) — standing down for %s (%s)"
                    % (html.escape(a["label"]), html.escape(a["id"]),
                       html.escape(a["region"]),
                       "%d min" % mins if mins < 90 else "%.1f h" % (left / 3600.0),
                       html.escape(str(r.get("kind") or "refused"))))
    return ("<p class='hint' style='margin:6px 0 0'>%s<br><span "
            "style='opacity:.75'>Tried in this order; a refused account is "
            "skipped for a while and put back the moment it works "
            "again.</span></p>" % "<br>".join(rows))


def _voice_card(cfg):
    """The Reading voice picker, with an audition button per voice.

    The preview deliberately goes straight to /tts with `v=`, bypassing the
    saved setting: choosing a voice you have not heard is the thing this card
    exists to prevent, and hearing one should not require saving it first. The
    sample sentence is not decorative — it ends on a /d/ and carries two more,
    which is the sound the concatenative system voice swallows and the reason
    to change voice at all.
    """
    cur = str(cfg.get("tts_voice", ec.DEFAULT_TTS_VOICE) or "")
    if not ec.tts_voice_ok(cur):
        cur = ec.DEFAULT_TTS_VOICE
    sample = "The red light turned green, and the crowd moved ahead."
    opts, buttons = [], []
    for value, label in ec.TTS_VOICES:
        opts.append("<option value='%s'%s>%s</option>"
                    % (html.escape(value, quote=True),
                       " selected" if value == cur else "",
                       html.escape(label)))
        buttons.append(
            "<button type='button' class='btn small' "
            "onclick=\"window.ttsPreview(this,'%s')\">&#128266; %s</button>"
            % (html.escape(value or "-", quote=True),
               html.escape(label.split(" \u00b7 ")[0])))
    n, total = ec.tts_cache_size(LIBRARY)
    cached = ("%d clip%s cached &middot; %.1f MB" % (n, "" if n == 1 else "s",
                                                     total / 1048576.0)
              if n else "nothing cached yet")
    return ("""
        <div class='card'>
          <h2 style='margin-top:0'>Reading voice</h2>
          <p class='hint' style='margin:0 0 10px'>Every &#128266; button in the
            app &mdash; Reading, dictation, flashcards, the vocabulary lists
            &mdash; plays through this. The neural voices bill about
            <b>$16 per million characters</b> off the Azure Speech resource you
            already use for scoring, and each clip is cached on disk the first
            time it is played, so replaying a passage costs nothing and starts
            instantly. Your whole reading library is roughly 181,000 characters
            &mdash; under $3 even if you play every passage.</p>
          <label>Voice
            <select name='tts_voice' style='margin-left:6px;padding:4px'>%s</select></label>
          <p class='hint' style='margin:10px 0 4px'>Audition without saving
            &mdash; &ldquo;%s&rdquo;</p>
          <div style='display:flex;flex-wrap:wrap;gap:6px'>%s</div>
          <p class='hint' id='tts-cache' style='margin:10px 0 0'>%s</p>
        </div>
        <script>
        // Kept out of SkillStore on purpose: SkillStore.speak plays the SAVED
        // voice, and this button's whole job is to play one that is not saved.
        window.ttsPreview=function(btn,v){
          try{ if(window.__ttsAu) window.__ttsAu.pause(); }catch(e){}
          var old=btn.innerHTML; btn.innerHTML='\u266b \u2026';
          var a=new Audio('/tts?v='+encodeURIComponent(v)+'&r=166&text='+
                          encodeURIComponent(%s));
          window.__ttsAu=a;
          var done=function(){ btn.innerHTML=old; };
          a.onended=done; a.onerror=done;
          a.play().catch(done);
        };
        </script>
    """ % ("".join(opts), html.escape(sample), " ".join(buttons), cached,
           json.dumps(sample)))


def _settings_panel(msg="", active=""):
    """The Setting Panel — API keys and related config, split out of the
    analysis form so a key can be saved without uploading a recording.

    Backup/restore lives here too. `_backup_card` was written for the Summary
    tab, never wired into one, and sat unreachable: it is housekeeping rather
    than progress, and this is the panel you already open when you move the app
    to a new machine."""
    cfg = load_config()
    akey = os.environ.get("AZURE_SPEECH_KEY") or cfg.get("azure_key", "")
    aregion = os.environ.get("AZURE_SPEECH_REGION") or cfg.get("azure_region", "eastus")
    akey2 = os.environ.get("AZURE_SPEECH_KEY_2") or cfg.get("azure_key_2", "")
    aregion2 = os.environ.get("AZURE_SPEECH_REGION_2") or cfg.get("azure_region_2", "eastus")
    ankey = os.environ.get("ANTHROPIC_API_KEY") or cfg.get("anthropic_key", "")
    dkey = os.environ.get("DEEPSEEK_API_KEY") or cfg.get("deepseek_key", "")
    kkey = os.environ.get("KIMI_API_KEY") or cfg.get("kimi_key", "")
    ph = lambda k: "•••••• (saved — leave blank to keep)" if k else ""
    note = (("<p id='flash-msg' class='summary' style='border-left:4px solid var(--%s)'>%s</p>"
             % ("good" if msg.startswith("✓") else "bad", msg))
            if msg and active == "settings" else "")
    prompt_forms = "".join(_prompt_form(name, cfg) for name in EDITABLE_PROMPTS)
    storage = _storage_card()
    voice_card = _voice_card(cfg)
    return ("""
    <section id='settings' class='tabpanel hidden'>
      <h1>Setting Panel</h1>
      <p class='sub'>API keys and configuration shared across the app. Saved to
      <code>~/.english_coach.json</code>, outside the project directory — nothing
      here is committed.</p>
      %s
      <form method='post' action='/settings'>
        <div class='card'>
          <label>Azure key <span class='hint'>· pronunciation scoring</span>
            <input type='password' name='azure_key' placeholder="%s" style='width:100%%'></label><br>
          <label style='display:block;margin-top:6px'>Azure region
            <input type='text' name='azure_region' value='%s'></label>
          <label style='display:block;margin-top:6px'>Backup Azure key
            <span class='hint'>· optional · used automatically when the first
              one is refused</span>
            <input type='password' name='azure_key_2' placeholder="%s" style='width:100%%'></label>
          <label style='display:block;margin-top:6px'>Backup Azure region
            <input type='text' name='azure_region_2' value='%s'></label>
          %s
          <br>
          <label style='display:block;margin-top:6px'>Monthly audio allowance
            <input type='number' name='azure_allowance_hours' value='%s' min='0' step='0.5'
              style='width:90px'> hours</label>
          <label style='display:block;margin-top:6px'>Billing started
            <input type='date' name='azure_billing_since' value='%s'>
            <span class='hint'>· the day you left the free tier; blank = always
              billed</span></label>
          <p class='hint' style='margin:4px 0 0'>Azure has no API that reports
            remaining quota, so the meter on the analysis page counts what
            <b>this app</b> sends and subtracts it from this number. Set it to
            your tier's monthly allowance — the free F0 tier is commonly 5
            audio hours; check the
            <a href='https://azure.microsoft.com/pricing/details/speech-services/'
               target='_blank' rel='noopener' style='color:var(--accent)'>pricing
            page</a> for your tier.</p>
          <p class='hint' style='margin:4px 0 0'><b>0</b> = Standard (S0) /
            pay-as-you-go. There is no free block on that tier — you are billed
            from the first second — so the meter switches from hours remaining
            to <b>estimated spend</b>, at this deployment's rates. It is an
            estimate of what this app costs you, not a reading of your invoice,
            and it cannot see anything else using the same key. Azure's own
            Cost Management is the authority; set a budget alert there.</p>
          <p class='hint' style='margin:10px 0 4px'>Grammar analysis — provide ONE key. If both are set, DeepSeek is used.</p>
          <label style='display:block;margin-top:6px'>DeepSeek key <span class='hint'>· recommended — cheaper &amp; reachable from China (used by default)</span>
            <input type='password' name='deepseek_key' placeholder="%s" style='width:100%%'></label>
          <label style='display:block;margin-top:6px'>Anthropic key <span class='hint'>· optional</span>
            <input type='password' name='anthropic_key' placeholder="%s" style='width:100%%'></label>
          <p class='hint' style='margin:10px 0 4px'>Vocabulary — photo capture (Vocabulary &amp; chunks &rarr; From photo)
            needs a vision-capable model; DeepSeek's API is text-only. Kimi is used if set, else Anthropic.</p>
          <label style='display:block;margin-top:6px'>Kimi key <span class='hint'>· for photo vocabulary capture</span>
            <input type='password' name='kimi_key' placeholder="%s" style='width:100%%'></label>
        </div>
        %s
        <button type='submit' style='font-size:16px;padding:10px 20px;border-radius:10px;
           border:0;background:var(--accent);color:#08222b;font-weight:700;cursor:pointer'>
           💾 Save settings</button>
      </form>
      %s
      <form method='post' action='/change_password'>
        <div class='card'>
          <h2 style='margin-top:0'>Login password</h2>
          <p class='hint' style='margin:0 0 10px'>Guards every page on this
            server, including over the public tunnel. Changing it here signs
            out any other logged-in browser next time it loads a page.</p>
          <label>New password<br>
            <input type='password' name='new_password' required style='width:100%%'></label>
        </div>
        <button type='submit' style='font-size:16px;padding:10px 20px;border-radius:10px;
           border:0;background:var(--accent);color:#08222b;font-weight:700;cursor:pointer'>
           🔒 Update password</button>
      </form>
      %s
      %s
      <p class='hint' style='margin-top:16px'><a href='/logout' style='color:var(--accent)'>Log out</a></p>
    </section>
    """ % (note, ph(akey), aregion, ph(akey2), aregion2,
           _azure_accounts_note(), cfg.get("azure_allowance_hours", 5),
           html.escape(str(cfg.get("azure_billing_since", "")), quote=True),
           ph(dkey), ph(ankey), ph(kkey), voice_card, prompt_forms, storage,
           ec._backup_card()))


def _load_items_and_history():
    items, history = [], None
    av = (".m4a", ".mp3", ".wav", ".mp4", ".mov", ".aac", ".flac", ".ogg", ".webm")
    if os.path.isdir(LIBRARY):
        for root, _d, files in os.walk(LIBRARY):
            for fn in sorted(files):
                if fn.endswith(".result.json"):
                    try:
                        with open(os.path.join(root, fn), encoding="utf-8") as f:
                            item = json.load(f)
                    except Exception:
                        continue
                    # attach this recording's audio path (served by /VideoAudioFiles/…)
                    item["has_audio"] = False
                    for af in sorted(os.listdir(root)):
                        if af.lower().endswith(av):
                            item["audio_rel"] = os.path.relpath(
                                os.path.join(root, af), HERE)
                            item["audio_abs"] = os.path.join(root, af)
                            item["has_audio"] = True
                            try:
                                # fallback ordering signal for recordings whose
                                # filename carries no timestamp
                                item["_mtime"] = os.path.getmtime(item["audio_abs"])
                            except OSError:
                                pass
                            break
                    # stamp recorded_at/duration while the media is still here,
                    # so pruning it later can't scramble the ordering
                    ec._stamp_recording_meta(item, os.path.join(root, fn))
                    ec._backfill_prosody(item, os.path.join(root, fn))
                    items.append(item)
        hp = os.path.join(LIBRARY, "history.json")
        if os.path.exists(hp):
            try:
                with open(hp, encoding="utf-8") as f:
                    history = json.load(f)
            except Exception:
                history = None
    return items, history


def _form_panel(msg="", active=""):
    note = (("<p id='flash-msg' class='summary' style='border-left:4px solid var(--good)'>%s</p>" % msg)
            if msg and active == "newrec" else "")
    # live-transcribe WebSocket URL. Default: SAME origin (mounted on this app —
    # one process). Set TRANSCRIBE_SERVICE_URL to point at a separate service.
    _svc = os.environ.get("TRANSCRIBE_SERVICE_URL", "")
    _ws_url = ((_svc.replace("https://", "wss://").replace("http://", "ws://")
                .rstrip("/") + "/v1/stream") if _svc else "")
    # Prefill: a pinned default wins, else whatever was used last, so a month
    # folder is typed once. Two keys on purpose — `last_save_folder` is rewritten
    # by every analysis, so without a pin the field drifts to wherever the last
    # recording happened to go. Presence, not truthiness: pinning the top level
    # ("") is a real choice and must not read as "no default set".
    _cfg = load_config()
    has_pin = "default_save_folder" in _cfg
    pinned = safe_folder(_cfg.get("default_save_folder", ""))
    last_folder = pinned if has_pin else safe_folder(_cfg.get("last_save_folder", ""))
    pin_txt = ("Default: <b>%s</b> &middot; <a href='#' "
               "onclick='return clearFolderDefault()'>clear</a>"
               % (ec._esc(pinned) if pinned else "the top level")) if has_pin else ""
    folder_opts = "".join("<option value='%s'></option>" % ec._esc(f)
                          for f in existing_folders())
    return ("""
    <section id='newrec' class='tabpanel hidden'>
      <h1>New Speaking Analysis</h1>
      <p class='sub'>Upload your audio and the script you read aloud, then run.</p>
      %s
      <form method='post' action='/analyze' enctype='multipart/form-data'>
        <div class='card'>
          <label>Audio / video file<br><input type='file' id='audio-input' name='audio'
             accept='audio/*,video/*' onchange='lookupFiles()' required></label>
          <div style='margin-top:8px'>
            <button type='button' id='mic-btn' onclick='recordMic()'
               style='padding:6px 12px;border-radius:8px;border:0;background:#2c4a58;
               color:#fff;cursor:pointer'>● Record in browser</button>
            <span id='mic-status' class='hint' style='margin-left:8px'></span>
            <button type='button' class='btn small' id='pp-roll' style='margin-left:8px'
               onclick='pickPhoto()'>🎲 Describe a random photo</button>
            <span id='pp-status' class='hint' style='margin-left:8px'></span>
          </div>
          <div id='pp-box'></div>
          <div style='margin-top:10px;border-top:1px solid var(--line);padding-top:10px'>
            <label>Save to folder
              <input type='text' name='save_folder' id='save-folder' list='folder-list'
                 value="%s" placeholder='e.g. 2026-08 or Interviews'
                 style='min-width:240px' onchange='lookupFiles()'></label>
            <datalist id='folder-list'>%s</datalist>
            <button type='button' class='btn small' style='margin-left:8px'
               onclick="var f=document.getElementById('save-folder');
                        f.value=new Date().toISOString().slice(0,7); lookupFiles();"
               >📅 This month</button>
            <button type='button' class='btn small' style='margin-left:6px'
               onclick='pinFolder()'
               title='Start here every time, instead of following the last recording'
               >📌 Set as default</button>
            <span id='sf-status' class='hint' style='margin-left:8px'>%s</span>
            <p class='hint' style='margin:6px 0 0'>Created inside
              <code>VideoAudioFiles/</code> if it doesn't exist. Leave blank to save at
              the top level. Nesting works — <code>2026/August</code> is fine. Reports
              read every folder, so grouping never hides a recording. This field follows
              your last recording unless you pin one with <b>Set as default</b>.</p>
          </div>
          <div id='lookup-status' class='hint' style='margin-top:6px'></div>
        </div>
        <div class='card'>
          <label>Transcript — what you actually said<br>
          <textarea name='transcript' id='transcript' rows='6' style='width:100%%'></textarea></label>
          <p class='hint' style='margin:6px 0 0;border-left:3px solid var(--warn);padding-left:8px'>
            ⚠️ The grammar analysis grades <b>this text</b>. Fix any mis-heard words so it matches
            what you really said — otherwise a transcription slip looks like your mistake.
            (Pronunciation is scored separately from your audio by Azure.)</p>
          <div id='tx-check' class='hint' style='margin-top:6px'></div>
          <div style='margin-top:8px'>📖 Load a polished reading
            <select id='reading-sel' onchange='loadReading(this.value)'>
              <option value=''>choose…</option></select></div>
          <button type='button' id='tx-btn' onclick='transcribeAudio()'
             style='margin-top:8px;padding:6px 12px;border-radius:8px;border:0;
             background:#2c4a58;color:#fff;cursor:pointer'>Transcribe audio ⮯</button>
          <label style='margin-left:10px'>model
            <select id='tx-model'>
              <option value='base'>base · fastest, least accurate</option>
              <option value='small'>small · good balance</option>
              <option value='medium' selected>medium · more accurate, slower</option>
              <option value='large-v3'>large-v3 · best accuracy, big &amp; slow on CPU</option>
            </select></label>
          <label style='margin-left:10px'>language
            <select id='tx-lang'>
              <option value='en' selected>English</option>
              <option value=''>Auto-detect</option>
              <option value='zh'>中文 (Chinese)</option>
            </select></label>
          <span id='tx-status' class='hint' style='margin-left:8px'></span>
          <div style='margin-top:10px'>
            <button type='button' id='live-btn' onclick='liveTranscribe()'
               style='padding:6px 12px;border-radius:8px;border:0;background:#2c4a58;
               color:#fff;cursor:pointer'>🔴 Live transcribe</button>
            <span class='hint' style='margin-left:8px'>real-time captions as you speak (offline, on-device)</span>
            <span id='live-status' class='hint' style='margin-left:6px'></span>
            <div id='live-caption' style='margin-top:6px;min-height:20px;padding:8px 10px;
               border-radius:8px;background:var(--panel);border:1px solid var(--line);
               color:var(--ink);font-size:14px'></div>
          </div>
        </div>
        <div class='card'>
          <div style='display:flex;justify-content:space-between;align-items:flex-start;
             gap:16px;flex-wrap:wrap'>
            <div>
              <label><input type='checkbox' name='do_azure' checked> Pronunciation scoring (Azure)</label><br>
              <label style='display:block;margin-top:8px'>Scoring strictness
                <select name='strictness'>
                  <option value='standard'>Standard (Azure default)</option>
                  <option value='strict' selected>Strict</option>
                  <option value='very_strict'>Very strict</option>
                </select></label>
            </div>
            <div id='az-usage' class='hint' style='min-width:210px;text-align:right'></div>
          </div>
        </div>
        <script>
        // Azure publishes no "remaining quota" endpoint, so this counts what
        // this app has sent. Failing silently is right: an unreachable meter
        // must not imply you are out of quota.
        // Two modes, decided by the allowance in Settings: a free tier has a
        // block to run down, a Standard one has a bill to watch. Showing hours
        // remaining on Standard would be worse than showing nothing -- it
        // counts toward a limit that does not exist.
        (function(){
          var box=document.getElementById('az-usage'); if(!box) return;
          fetch('/api/azure_usage',{cache:'no-store'}).then(function(r){return r.json();})
          .then(function(d){
            if(!d || d.error) return;
            var used=(d.hours||0).toFixed(2)+' h';
            var line='<b>'+used+'</b> sent to Azure in '+(d.month||'')+
                     ' <span style="opacity:.7">('+(d.calls||0)+' calls)</span>';
            if(d.allowance_hours){
              var pct=Math.min(100, d.pct||0);
              var col = pct>=90 ? 'var(--bad)' : (pct>=70 ? 'var(--warn)' : 'var(--good)');
              line += '<div style="margin-top:5px">'+d.remaining_hours.toFixed(2)+
                ' h left of '+d.allowance_hours+' h</div>'+
                '<div style="height:7px;border-radius:5px;background:var(--line);margin-top:4px">'+
                  '<div style="height:100%%;width:'+pct.toFixed(0)+'%%;border-radius:5px;background:'+col+'"></div>'+
                '</div>';
            } else {
              // Standard (S0): no balance to run down, so the number that
              // means anything is money. The pace line is only drawn when the
              // API sends one -- it omits it early in the month, where one
              // long session projects to noise.
              var tip=(d.billed_hours||0).toFixed(2)+' billable h at $'+
                      (d.rate_usd_per_hour||0).toFixed(2)+'/h, plus $'+
                      (d.prosody_usd_per_hour||0).toFixed(2)+
                      '/h on analyses. An estimate, not your invoice.';
              // Only worth saying in the month you switched tiers, where it
              // explains a gap between the audio above and the money below.
              // Every month after, it excludes nothing and is just noise.
              if(d.billing_since && d.cost_usd < d.full_cost_usd)
                tip+=' Audio before '+d.billing_since+
                     ' was on the free tier and is not counted.';
              line += '<div style="margin-top:5px" title="'+tip+'">est. <b>$'+
                      (d.cost_usd||0).toFixed(2)+'</b> billed this month</div>';
              // Pace comes from the whole month's audio, not just the billed
              // part -- the question it answers is "what does this habit
              // cost", which the tier you were on last week doesn't change.
              if(d.pace_usd) line += '<div style="opacity:.75;margin-top:2px">~$'+
                      d.pace_usd.toFixed(2)+'/mo at this pace</div>';
            }
            line += "<div style='margin-top:5px;font-size:11.5px;opacity:.6'>counted by this app"+
                    (d.seeded?" · history estimated":"")+"</div>";
            box.innerHTML=line;
          }).catch(function(){});
        })();
        </script>
        <button type='submit' style='font-size:16px;padding:10px 20px;border-radius:10px;
           border:0;background:var(--accent);color:#08222b;font-weight:700;cursor:pointer'>
           Analyze ▶</button>
      </form>
      <script>
        // when a file is picked, ask the server if we already have its
        // transcript / analysis JSON and auto-fill them.
        // the save folder is part of a recording's identity — /lookup and
        // /transcribe must look in the same place /analyze will write to
        function saveFolder(){
          var f=document.getElementById('save-folder');
          return f ? f.value : '';
        }
        function _hesc(s){ return String(s).replace(/&/g,'&amp;')
          .replace(/</g,'&lt;').replace(/>/g,'&gt;'); }
        // Pin the folder the form opens in. Without one the field follows the
        // last recording, which is the right default right up until it isn't.
        function pinFolder(){
          var st=document.getElementById('sf-status');
          var fd=new FormData(); fd.append('folder', saveFolder());
          fetch('/save_folder_default',{method:'POST',body:fd})
            .then(function(r){return r.json();})
            .then(function(j){
              if(j.error){ st.textContent='Could not save: '+j.error; return; }
              // show what was actually stored — the server sanitises the path,
              // so a pasted '/Users/me/x' comes back as plain 'x'
              var el=document.getElementById('save-folder');
              if(el) el.value=j.folder;
              st.innerHTML='Default: <b>'+_hesc(j.folder||'the top level')+
                '</b> \u00b7 <a href="#" onclick="return clearFolderDefault()">clear</a>';
            })
            .catch(function(e){ st.textContent='Could not save: '+e; });
        }
        function clearFolderDefault(){
          var st=document.getElementById('sf-status');
          var fd=new FormData(); fd.append('clear','1');
          fetch('/save_folder_default',{method:'POST',body:fd})
            .then(function(r){return r.json();})
            .then(function(j){
              st.textContent=j.error ? ('Could not clear: '+j.error)
                : 'No default — the field follows your last recording again.';
            })
            .catch(function(e){ st.textContent='Could not clear: '+e; });
          return false;
        }
        function lookupFiles(){
          var inp=document.getElementById('audio-input');
          var st=document.getElementById('lookup-status');
          if(!inp.files || !inp.files[0]){ st.textContent=''; return; }
          fetch('/lookup?name='+encodeURIComponent(inp.files[0].name)
                +'&folder='+encodeURIComponent(saveFolder()))
            .then(function(r){return r.json();})
            .then(function(j){
              if(j.transcript){
                document.getElementById('transcript').value=j.transcript;
                st.textContent='Auto-loaded: saved transcript for this recording.';
              } else {
                st.textContent='No saved transcript for this recording yet.';
              }
            }).catch(function(){ st.textContent=''; });
        }
        function transcribeAudio(){
          var inp=document.getElementById('audio-input');
          var st=document.getElementById('tx-status');
          var btn=document.getElementById('tx-btn');
          if(!inp.files || !inp.files[0]){ st.textContent='Choose an audio/video file first.'; return; }
          var fd=new FormData(); fd.append('audio', inp.files[0]);
          fd.append('model', document.getElementById('tx-model').value);
          fd.append('lang', document.getElementById('tx-lang').value);
          fd.append('save_folder', saveFolder());
          btn.disabled=true;
          st.innerHTML='<span style=\"color:#43c59e\">●</span> Uploading…';
          fetch('/transcribe',{method:'POST',body:fd})
            .then(function(r){return r.json();})
            .then(function(j){
              if(j.error){ btn.disabled=false; st.textContent='Failed: '+j.error; return; }
              pollTx(j.job, Date.now());
            })
            .catch(function(e){ btn.disabled=false; st.textContent='Failed: '+e; });
        }
        function pollTx(job, t0){
          var st=document.getElementById('tx-status');
          var btn=document.getElementById('tx-btn');
          fetch('/tprogress/'+job).then(function(r){return r.json();}).then(function(j){
            var secs=Math.round((Date.now()-t0)/1000);
            if(j.error){ btn.disabled=false; st.textContent='Failed: '+j.error; return; }
            if(j.done){
              btn.disabled=false;
              document.getElementById('transcript').value=j.text||'';
              st.innerHTML='<span style=\"color:#43c59e\">✓</span> Done in '+secs+'s — review/fix it, then Analyze.';
              var chk=document.getElementById('tx-check');
              if(chk){
                if(j.uncertain && j.uncertain.length){
                  var words=j.uncertain.map(function(w){
                    return '<span style=\"background:rgba(255,180,84,.18);color:var(--warn);'+
                      'padding:1px 6px;border-radius:5px;margin:0 3px 3px 0;display:inline-block\">'+
                      w.replace(/</g,'&lt;')+'</span>';
                  }).join('');
                  chk.innerHTML='🔎 <b>Whisper was unsure about:</b> '+words+
                    '<br><span class=\"hint\">Check these against what you actually said and fix any wrong ones before Analyze.</span>';
                } else { chk.innerHTML='<span class=\"hint\">✓ No low-confidence words flagged.</span>'; }
              }
              return;
            }
            st.innerHTML='<span style=\"color:#43c59e\">●</span> '+(j.status||'Working…')+
              ' <span style=\"opacity:.7\">· '+secs+'s</span>';
            setTimeout(function(){pollTx(job,t0);}, 800);
          }).catch(function(){ setTimeout(function(){pollTx(job,t0);}, 1200); });
        }
        // ---- real-time captions via the sherpa-onnx transcribe service ----
        var _live={ws:null,ctx:null,node:null,stream:null,on:false,opened:false,finishing:false,committed:'',finTimer:null};
        function _dsp(buf,inRate){ if(16000>=inRate) return buf;
          var ratio=inRate/16000, n=Math.floor(buf.length/ratio), out=new Float32Array(n);
          for(var i=0;i<n;i++){ var a=Math.floor(i*ratio),b=Math.floor((i+1)*ratio),s=0,c=0;
            for(var j=a;j<b&&j<buf.length;j++){s+=buf[j];c++;} out[i]=c?s/c:0; } return out; }
        function liveTranscribe(){
          var btn=document.getElementById('live-btn'), st=document.getElementById('live-status');
          if(_live.on || _live.finishing){ stopLive(); return; }
          if(!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia){ st.textContent='Mic not supported here.'; return; }
          var base=window.LIVE_WS; if(!base){ base=(location.protocol==='https:'?'wss://':'ws://')+location.host+'/v1/stream'; }
          var url=base+'?sample_rate=16000';
          var ws; try{ ws=new WebSocket(url); }catch(e){ st.textContent='Cannot open live transcribe.'; return; }
          ws.binaryType='arraybuffer'; _live.ws=ws; _live.committed=''; _live.opened=false;
          document.getElementById('live-caption').textContent='';
          st.textContent='Connecting…';
          ws.onopen=function(){ _live.opened=true; _live.on=true; btn.textContent='■ Stop live'; btn.style.background='#ff6b6b'; st.textContent='Listening…'; _startMic(); };
          ws.onerror=function(){
            // only blame the connection if it never opened; otherwise keep the
            // server's real message (e.g. "model not loaded")
            if(!_live.opened){ st.textContent='Could not open live transcribe. Is flask-sock installed and the app restarted?'; }
            _teardown(); btn.textContent='🔴 Live transcribe'; btn.style.background='#2c4a58'; };
          ws.onclose=function(){ _live.on=false; btn.textContent='🔴 Live transcribe'; btn.style.background='#2c4a58'; };
          ws.onmessage=function(ev){ var m; try{m=JSON.parse(ev.data);}catch(_){return;}
            var cap=document.getElementById('live-caption');
            if(m.type==='error'){ document.getElementById('live-status').textContent='Service error: '+m.error; return; }
            if(m.type==='final'){ _live.committed=(_live.committed+' '+(m.text||'')).replace(/\s+/g,' ').trim(); cap.textContent=_live.committed;
              if(_live.finishing) _finalize(); }
            else if(m.type==='partial'){ cap.textContent=(_live.committed+' '+(m.text||'')).replace(/\s+/g,' ').trim(); }
          };
        }
        function _startMic(){
          navigator.mediaDevices.getUserMedia({audio:true}).then(function(stream){
            _live.stream=stream; var Ctx=window.AudioContext||window.webkitAudioContext; var ctx=new Ctx(); _live.ctx=ctx;
            var src=ctx.createMediaStreamSource(stream), node=ctx.createScriptProcessor(4096,1,1); _live.node=node;
            var inRate=ctx.sampleRate;
            node.onaudioprocess=function(e){ if(!_live.ws||_live.ws.readyState!==1) return;
              var ds=_dsp(e.inputBuffer.getChannelData(0),inRate), i16=new Int16Array(ds.length);
              for(var i=0;i<ds.length;i++){ var v=Math.max(-1,Math.min(1,ds[i])); i16[i]=v<0?v*0x8000:v*0x7fff; }
              _live.ws.send(i16.buffer); };
            src.connect(node); node.connect(ctx.destination);
          }).catch(function(){ document.getElementById('live-status').textContent='Mic permission denied.'; stopLive(); });
        }
        function _teardown(){
          try{ if(_live.node) _live.node.disconnect(); }catch(_){}
          try{ if(_live.ctx) _live.ctx.close(); }catch(_){}
          try{ if(_live.stream) _live.stream.getTracks().forEach(function(t){t.stop();}); }catch(_){}
          _live.on=false;
        }
        function _finalize(){
          if(!_live.finishing) return; _live.finishing=false; if(_live.finTimer){clearTimeout(_live.finTimer);}
          if(_live.committed){ var ta=document.getElementById('transcript'); if(ta){ ta.value=(ta.value?ta.value.trim()+' ':'')+_live.committed; } }
          var btn=document.getElementById('live-btn'); if(btn){ btn.textContent='🔴 Live transcribe'; btn.style.background='#2c4a58'; }
          var st=document.getElementById('live-status'); if(st) st.textContent=_live.committed?'Stopped — captions added to the transcript.':'Stopped.';
          try{ if(_live.ws) _live.ws.close(); }catch(_){} _live.ws=null;
        }
        function stopLive(){
          _teardown(); _live.finishing=true;
          try{ if(_live.ws && _live.ws.readyState===1) _live.ws.send('{"type":"stop"}'); }catch(_){}
          _live.finTimer=setTimeout(_finalize, 900);
        }
        // ---- record audio directly in the browser, use it as the upload ----
        var _mic={};
        function recordMic(){
          var btn=document.getElementById('mic-btn');
          var st=document.getElementById('mic-status');
          if(btn.classList.contains('on')){ if(_mic.mr) _mic.mr.stop(); return; }
          if(!navigator.mediaDevices){ st.textContent='Recording not supported here.'; return; }
          navigator.mediaDevices.getUserMedia({audio:true}).then(function(stream){
            var mr=new MediaRecorder(stream); var chunks=[]; _mic.mr=mr;
            mr.ondataavailable=function(e){chunks.push(e.data);};
            mr.onstop=function(){
              stream.getTracks().forEach(function(t){t.stop();});
              var blob=new Blob(chunks,{type:'audio/webm'});
              var d=new Date(); var pad=function(n){return (n<10?'0':'')+n;};
              var name='Recording '+d.getFullYear()+pad(d.getMonth()+1)+pad(d.getDate())+
                       '-'+pad(d.getHours())+pad(d.getMinutes())+pad(d.getSeconds())+'.webm';
              var file=new File([blob],name,{type:'audio/webm'});
              try{ var dt=new DataTransfer(); dt.items.add(file);
                   document.getElementById('audio-input').files=dt.files; }catch(_){}
              btn.classList.remove('on'); btn.style.background='#2c4a58'; btn.textContent='● Record in browser';
              st.textContent='Captured '+name+' — fill the transcript, then Analyze.';
              lookupFiles();
            };
            mr.start(); btn.classList.add('on'); btn.style.background='#ff6b6b'; btn.textContent='■ Stop';
            st.textContent='Recording…';
          }).catch(function(){ st.textContent='Microphone permission denied.'; });
        }
        // ---- practice: record one word and re-score it via Azure ----
        var _pr={};
        function practiceRecord(btn){
          var card=btn.closest('.drill');
          var word=card.getAttribute('data-word');
          var out=card.querySelector('.presult');
          if(btn.classList.contains('on')){ if(_pr.mr) _pr.mr.stop(); return; }
          if(!navigator.mediaDevices){ out.textContent='Recording not supported.'; return; }
          navigator.mediaDevices.getUserMedia({audio:true}).then(function(stream){
            var mr=new MediaRecorder(stream); var chunks=[]; _pr.mr=mr;
            mr.ondataavailable=function(e){chunks.push(e.data);};
            mr.onstop=function(){
              stream.getTracks().forEach(function(t){t.stop();});
              btn.classList.remove('on'); btn.textContent='● Record';
              out.textContent='Scoring…';
              var blob=new Blob(chunks,{type:'audio/webm'});
              var fd=new FormData(); fd.append('word',word); fd.append('audio',blob,'w.webm');
              fetch('/practice',{method:'POST',body:fd}).then(function(r){return r.json();})
                .then(function(j){
                  if(j.error){ out.textContent='Failed: '+j.error; return; }
                  var col=j.score>=85?'#43c59e':(j.score>=70?'#ffb454':'#ff6b6b');
                  out.innerHTML='<b style=\"color:'+col+'\">'+j.score+'/100</b> · accuracy '+j.accuracy;
                }).catch(function(e){ out.textContent='Failed: '+e; });
            };
            mr.start(); btn.classList.add('on'); btn.textContent='■ Stop';
            out.textContent='Recording… say \"'+word+'\"';
          }).catch(function(){ out.textContent='Mic permission denied.'; });
        }
        // A random photo of your own to talk about, so a session never stalls
        // on "what should I even say?".
        //
        // Kimi's description is deliberately NOT shown. This panel exists to
        // make you produce language; a description on screen turns the exercise
        // into reading aloud, and the score would then measure your eyes. You
        // check yourself afterwards in Describe a photo, which is what its
        // Review mode already does — word for word against the same text.
        var PP_LAST='';
        // One button, one job. Rolling again and putting the photo away were
        // both spelled "another photo" before, which left the exercise with two
        // ways to re-roll and no way at all to end it. So the button up by the
        // file input owns the dice -- it just changes what it promises once a
        // photo is on screen -- and the one under the photo owns the exit.
        function setRollLabel(showing){
          var b=document.getElementById('pp-roll');
          if(b) b.textContent = showing ? '🎲 Another photo'
                                        : '🎲 Describe a random photo';
        }
        // PP_LAST is deliberately kept across a close: rolling again after you
        // finish with a photo should not hand you straight back the same one.
        function closePhoto(){
          var box=document.getElementById('pp-box'); if(box) box.innerHTML='';
          var st=document.getElementById('pp-status'); if(st) st.textContent='';
          setRollLabel(false);
        }
        function pickPhoto(){
          var st=document.getElementById('pp-status');
          var box=document.getElementById('pp-box');
          var S=window.SkillStore;
          var all=(S ? S.get('ec_photos',[]) : []) || [];
          // `imgGone` entries kept their words but had the image file reclaimed
          // to save space, so there is nothing left to look at.
          var pool=all.filter(function(p){ return p && p.img && !p.imgGone && p.desc; });
          if(!pool.length){
            box.innerHTML=''; setRollLabel(false);
            st.innerHTML = all.length
              ? "Your saved photos have no image left to show — take a new one in "+
                "<b>Describe a photo</b>."
              : "No described photos yet — take one in <b>Describe a photo</b> first.";
            return;
          }
          var pick=pool[Math.floor(Math.random()*pool.length)];
          // Two in a row is the one outcome that reads as "the button is broken".
          if(pool.length>1){
            for(var i=0; i<20 && pick.id===PP_LAST; i++)
              pick=pool[Math.floor(Math.random()*pool.length)];
          }
          PP_LAST=pick.id;
          setRollLabel(true);
          st.textContent = pool.length>1 ? ('picked from '+pool.length+' photos') : '';
          box.innerHTML=
            "<div class='card' style='margin:10px 0 0'>"+
              "<img src='"+pick.img+"' alt='Photo to describe' "+
                "style='max-width:100%%;max-height:440px;border-radius:10px;display:block' "+
                "onerror=\\\"this.style.display='none';"+
                "document.getElementById('pp-status').textContent="+
                "'That image file is missing — try another.';\\\">"+
              "<p class='hint' style='margin:8px 0 0'>Say what you see, out loud, then record it "+
                "above. What the model wrote stays hidden on purpose — check yourself against it "+
                "afterwards.</p>"+
              "<div style='margin-top:8px'>"+
                "<button type='button' class='btn small' onclick='closePhoto()' "+
                  "title='Put the photo away. The button above brings up another.'>"+
                  "✕ Close</button> "+
                "<button type='button' class='btn small' onclick=\\\"openSavedPhoto('"+pick.id+"')\\\">"+
                  "🧠 Open it in Describe a photo</button>"+
                "<span class='hint' style='margin-left:8px'>saved "+
                  (pick.d||'').replace(/</g,'')+"</span>"+
              "</div>"+
            "</div>";
        }
        // Both of these are defined by the dashboard shell; guard anyway, since
        // this panel also renders in builds where the photo panel is absent.
        function openSavedPhoto(id){
          if(window.PD && window.PD.open) window.PD.open(id);
          if(window.showPanel) window.showPanel('photodesc');
        }
        window.pickPhoto=pickPhoto; window.closePhoto=closePhoto;
        window.openSavedPhoto=openSavedPhoto;
        window.recordMic=recordMic; window.practiceRecord=practiceRecord;
        // polished texts from past recordings can be reused as the script for a reread
        window.loadReading=function(i){ if(i===''||i==null)return; var s=(window.READING_ITEMS||[])[i];
          if(s){ document.getElementById('transcript').value=s.text; } };
        window.addEventListener('load',function(){ var sel=document.getElementById('reading-sel');
          if(!sel)return; (window.READING_ITEMS||[]).forEach(function(s,i){ var o=document.createElement('option');
            o.value=i; o.textContent=s.name; sel.appendChild(o); }); });
      </script>
    </section>
    """ % (note, ec._esc(last_folder), folder_opts, pin_txt)) + (
        "<script>window.LIVE_WS=%r;"
        # flash banner: strip msg from the URL (so a refresh won't repeat it)
        # and auto-dismiss after a few seconds
        "(function(){var m=document.getElementById('flash-msg');if(!m)return;"
        "try{var u=new URL(location.href);u.searchParams.delete('msg');"
        "history.replaceState(null,'',u.pathname+(u.search||''));}catch(e){}"
        "setTimeout(function(){m.style.transition='opacity .5s';m.style.opacity='0';"
        "setTimeout(function(){m.style.display='none';},500);},6000);})();</script>"
        % _ws_url)


_PRACTICE_JS = r"""
(function(){
 var S; var SORT={key:'avg',dir:'asc'}; var IPA={}; var _ipaBusy=false;
 // Which row has its How-to-improve card open, lower-cased. One at a time:
 // the card is a paragraph and a voice, and two of those at once is noise.
 // It lives out here so a re-render (a new score, a sort, a filter) rebuilds
 // the open card instead of closing it.
 var OPEN=null;
 // Which sound the table is filtered to, or null. Deliberately NOT persisted:
 // it is a drill you are in the middle of, not a preference, and coming back
 // tomorrow to a table silently showing 23 of your 957 words would read as
 // data loss.
 var SNDF=null;
 var OWN_URL=null, OWN_REQUEST=0, COMPARE=null;
 function closeCompare(){
   COMPARE=null;
   if(window.PracticeCompare) window.PracticeCompare.close();
 }
 function mountCompare(){
   var slot=document.getElementById('pw-compare-slot');
   if(slot && window.PracticeCompare) window.PracticeCompare.mount(slot);
   else if(COMPARE) closeCompare();
 }
 function stopOwn(){
   OWN_REQUEST++;
   var box=document.getElementById('pw-playback'); if(box) box.hidden=true;
   var a=document.getElementById('pw-own-audio');
   if(a){ a.pause(); a.removeAttribute('src'); a.load(); }
   if(OWN_URL){ URL.revokeObjectURL(OWN_URL); OWN_URL=null; }
 }
 function playOwn(word){
   stopOwn(); stopSay();
   if(window.PracticeCompare) window.PracticeCompare.pause();
   var token=OWN_REQUEST, box=document.getElementById('pw-playback');
   var label=document.getElementById('pw-own-label'), note=document.getElementById('pw-own-note');
   var audio=document.getElementById('pw-own-audio');
   box.hidden=false; audio.hidden=true;
   label.textContent='Your latest recording of “'+word+'”';
   note.textContent='Loading…';
   fetch('/practice_audio?word='+encodeURIComponent(word),{cache:'no-store'})
     .then(function(r){
       if(r.status===404) throw new Error('No saved recording yet. Earlier attempts kept scores only. Record this word again, then click My sound.');
       if(!r.ok || r.redirected) throw new Error('Could not load your recording. Refresh the page and try again.');
       return r.blob();
     }).then(function(blob){
       if(token!==OWN_REQUEST) return;
       OWN_URL=URL.createObjectURL(blob); audio.src=OWN_URL; audio.hidden=false;
       note.textContent='';
       audio.onerror=function(){ if(token===OWN_REQUEST) note.textContent='Could not play this recording. Please record the word again.'; };
       var p=audio.play();
       if(p&&p.catch) p.catch(function(){
         if(token===OWN_REQUEST) note.textContent='Press Play below to hear your recording.';
       });
     }).catch(function(e){ if(token===OWN_REQUEST) note.textContent=e.message; });
 }
 function base(){ return window.PRACTICE_WORDS||[]; }
 function st(){ return window.SkillStore; }
 function custom(){ return st().get('pw_custom',[]); }
 function hidden(){ return st().get('pw_hidden',[]); }
 // "Mastered" = the last N attempts all scored X or better. Both halves are
 // yours to set: N is how much consistency you want to prove (1 is a lucky
 // take, 5 is a habit) and X is the bar. They live in SkillStore, so the
 // definition follows you between devices instead of being a constant only the
 // source knows about.
 //
 // Clamp on read, never only on write: these values are server-backed and can
 // arrive from an older build, a half-finished edit, or a hand-edited store.
 // N below 1 is the dangerous one -- a.slice(-0) returns the WHOLE array in
 // JavaScript, so N=0 would silently test every attempt you have ever made and
 // un-master almost everything.
 var MASTER_N_MAX=10;
 function _int(v,d){ v=parseInt(v,10); return isNaN(v)?d:v; }
 function mN(){ return Math.max(1, Math.min(MASTER_N_MAX, _int(st().get('pw_master_n',3),3))); }
 function mX(){ return Math.max(1, Math.min(100, _int(st().get('pw_master_min',85),85))); }
 function isMastered(m){
   var a=m.arr||[], n=mN(), x=mX();
   if(a.length<n) return false;
   return a.slice(-n).every(function(o){ return o.s>=x; });
 }
 // Any word you have ever recorded an attempt for. base() is the CURRENT top-20
 // mispronunciations, so it churns as you add recordings — without this, a word
 // you had drilled for weeks silently vanished from the table (with its whole
 // score history) the moment it dropped out of that top 20. The scores were
 // never actually deleted; there was just nothing left rendering them.
 function practised(){ var sc=st().get('ec_scores',{}),out=[];
   Object.keys(sc).forEach(function(k){ if(k.indexOf('word:')===0 && (sc[k]||[]).length) out.push(k.slice(5)); });
   return out; }
 function words(){ var h=hidden().map(function(x){return (''+x).toLowerCase();}),seen={},out=[];
   base().concat(custom()).concat(practised()).forEach(function(w){ w=(''+w).trim(); var lw=w.toLowerCase();
     if(w&&st().practiceAllowed(lw)&&!seen[lw]&&h.indexOf(lw)<0){seen[lw]=1;out.push(w);} }); return out; }
 function body(){ return document.getElementById('pw-body'); }
 // The last ten attempts, in 88px. It was fourteen in 120, which is a longer
 // memory than the table is asked for -- what you want off a sparkline is the
 // shape of the recent run -- and those extra 32px were the ones that pushed
 // the row past the panel and put the delete button under a scrollbar.
 function curve(a){ if(!a.length) return "<span class='hint'>—</span>";
   var pts=a.slice(-10),n=pts.length,W=88,H=30,p=3;
   function xs(i){return n===1?W/2:p+(W-2*p)*i/(n-1);}
   function ys(s){return H-p-(H-2*p)*(s/100);}
   var d=pts.map(function(o,i){return (i?'L':'M')+xs(i).toFixed(1)+' '+ys(o.s).toFixed(1);}).join(' ');
   // Green is "at your bar", so it tracks X rather than a fixed 85; the amber
   // band keeps its 10-point width below it.
   var goal=mX();
   function pc(s){ return s>=goal?'#43c59e':s>=goal-10?'#ffb454':'#ff6b6b'; }
   var last=pts[n-1].s,col=pc(last);
   var dots=pts.map(function(o,i){return "<circle cx='"+xs(i).toFixed(1)+"' cy='"+ys(o.s).toFixed(1)+"' r='2.1' fill='"+pc(o.s)+"'/>";}).join('');
   return "<svg width='"+W+"' height='"+H+"' style='vertical-align:middle'>"+
     "<line x1='0' y1='"+ys(goal).toFixed(1)+"' x2='"+W+"' y2='"+ys(goal).toFixed(1)+"' stroke='#43c59e' stroke-opacity='.35' stroke-dasharray='3 3'/>"+
     "<path d='"+d+"' fill='none' stroke='"+col+"' stroke-width='1.7'/>"+dots+"</svg>";
 }
 function num(v){ if(v==null)return "<span class='hint'>—</span>";
   var g=mX(), col=v>=g?'#43c59e':v>=g-15?'#ffb454':'#ff6b6b'; return "<b style='color:"+col+"'>"+v+"</b>"; }
 // Per-phoneme scores for one word, so the table answers "which sound?" without
 // having to record again. The chip shows the LATEST reading of each sound and
 // keeps the running mean beside it for the tooltip: the question this row is
 // asked is "I drilled that sound, did it move?", and a mean over a dozen
 // attempts answers it a fortnight late. Both are taken only over the attempts
 // that share the most recent breakdown's phone sequence -- Azure sometimes
 // returns a different reading for the same spelling, and /r e d/ against /r e/
 // would quietly mix two different questions. -1 means Azure declined to score
 // that phoneme, so it is skipped rather than counted as a zero, and where the
 // last attempt declined, the most recent one that did score it stands in
 // rather than the chip blanking out.
 function phoneStats(a){
   var withPh=a.filter(function(x){ return x&&x.ph&&x.ph.length; });
   if(!withPh.length) return null;
   var last=withPh[withPh.length-1].ph;
   var seq=last.map(function(p){ return p[0]; }).join(' ');
   var sum=last.map(function(){ return [0,0]; });
   var cur=last.map(function(){ return null; });
   withPh.forEach(function(x){
     if(x.ph.map(function(p){ return p[0]; }).join(' ')!==seq) return;
     x.ph.forEach(function(p,i){ if(p[1]>=0){ sum[i][0]+=p[1]; sum[i][1]++; cur[i]=p[1]; } });
   });
   return last.map(function(p,i){
     return {p:p[0], s:cur[i], n:sum[i][1],
             avg:sum[i][1]?Math.round(sum[i][0]/sum[i][1]):null}; });
 }
 // One narrow stack per sound -- the glyph over its latest score -- in a strip that
 // wraps inside its column. As inline pills on a nowrap cell these let a long
 // word set the width of the whole table, and the Rec buttons ended up off the
 // right of the screen; see .pws in the stylesheet.
 //
 // The weakest sound carries a ring. Eight coloured cells rank the sounds but
 // do not point at one, and pointing at one is what this row is for: which
 // sound do I drill next. Only a sound actually below your bar gets it -- a
 // ring on the lowest of eight greens would invent a problem.
 function phoneChips(pm){
   if(!pm) return '';
   var g=mX(), worst=-1;
   pm.forEach(function(o,i){
     if(o.s!=null && o.s<g && (worst<0 || o.s<pm[worst].s)) worst=i; });
   return "<div class='pws'>"+pm.map(function(o,i){
     // --muted is not a variable this app defines (it is --mut), so the
     // unscored case used to fall back to inherited colour.
     var c=(o.s==null)?'#8fa6ad':(o.s>=g?'#43c59e':(o.s>=g-15?'#ffb454':'#ff6b6b'));
     var t=(o.s==null)?'not scored yet':(o.s+" on your last attempt"+
       (o.n>1?" \u00b7 "+o.avg+" average over "+o.n+" attempts":""));
     return "<b title='"+t+"' "+
       "style='background:"+c+"1f;border-bottom-color:"+c+
       (i===worst?(";box-shadow:0 0 0 1px "+c):'')+"'>"+
       "<i>"+st().esc(o.p)+"</i><u style='color:"+c+"'>"+
       ((o.s==null)?'\u2014':o.s)+"</u></b>"; }).join('')+"</div>";
 }

 // ---- Weakest sounds: the same data, asked the other way round ----
 //
 // The chips on a row say which sound is weak in THAT word. This rolls them up
 // across every word you have attempted, which is the question the table could
 // not answer: not "what is wrong with depth" but "what is wrong with me". It
 // is the difference between 957 separate problems and about four.
 //
 // One vote per word, not per attempt. A word drilled a hundred times must not
 // outweigh twenty words tried twice -- otherwise this just ranks whatever you
 // happened to practise most. Where a sound occurs twice in one word its
 // occurrences are averaged first, so "thirtieth" still votes once on the th.
 function soundStats(ms){
   var goal=mX(), agg={};
   ms.forEach(function(m){
     if(!m.pm) return;
     var per={};
     m.pm.forEach(function(o){ if(o.avg!=null) (per[o.p]||(per[o.p]=[])).push(o.avg); });
     Object.keys(per).forEach(function(p){
       var v=per[p], mean=v.reduce(function(a,b){return a+b;},0)/v.length;
       var a=agg[p]||(agg[p]={p:p,sum:0,n:0,weak:0});
       a.sum+=mean; a.n++; if(mean<goal) a.weak++; });
   });
   return Object.keys(agg).map(function(k){
       var a=agg[k]; a.mean=Math.round(a.sum/a.n); return a; })
     // A sound needs some evidence AND somewhere to go: one weak word is an
     // anecdote, and a sound already at your bar everywhere is not a drill.
     .filter(function(a){ return a.n>=3 && a.weak>=2; })
     .sort(function(x,y){ return x.mean-y.mean || y.weak-x.weak; });
 }
 // Does this word carry that sound below the bar? Averaged over its occurrences
 // and over every attempt, so one bad take does not pull a word into the drill.
 function hasWeak(m,p){
   if(!m.pm) return false;
   var v=m.pm.filter(function(o){ return o.p===p && o.avg!=null; });
   if(!v.length) return false;
   return v.reduce(function(a,o){ return a+o.avg; },0)/v.length < mX();
 }
 function soundBar(ss){
   if(!ss.length) return '';
   var goal=mX();
   var chips=ss.slice(0,8).map(function(a){
     var on=(SNDF===a.p);
     var c=a.mean>=goal?'#43c59e':(a.mean>=goal-15?'#ffb454':'#ff6b6b');
     return "<button class='btn small pwsndf' data-snd=\""+st().esc(a.p)+"\" title='"+
       a.weak+" of the "+a.n+" words carrying this sound average under "+goal+
       "' style='"+(on?"background:var(--accent);color:#08222b;border-color:var(--accent)":"")+"'>"+
       "<span style='font-family:ui-monospace,SFMono-Regular,Menlo,monospace'>"+st().esc(a.p)+"</span> "+
       "<b style='color:"+(on?'#08222b':c)+"'>"+a.mean+"</b> "+
       "<span style='opacity:.75'>"+a.weak+"</span></button>"; }).join(' ');
   return "<div style='display:flex;gap:7px;align-items:center;margin:8px 2px 2px;flex-wrap:wrap'>"+
     "<span class='hint' title='Your average on each sound across every word you have attempted, worst first. The second number is how many words it is still costing you.'>"+
     "Weakest sounds \u2193</span>"+chips+
     (SNDF?(" <button class='btn small pwsndf' data-snd='' style='background:#1f3542'>\u2715 clear</button>"):"")+
     "</div>";
 }

 // ---- How to improve: one spoken paragraph per word ----
 //
 // The table already says WHICH sound is weak. This says what to do about it,
 // in the form you can act on with your mouth, and it is meant to be heard
 // rather than read -- so everything here is built out of _PHONE_TIPS, whose
 // strings are written to survive a text-to-speech engine. Never put IPA, a
 // slash or an arrow into this text: the voice reads them out literally.
 var TIPS=window.PRACTICE_TIPS||{};
 // Longest first, so a two-character symbol is matched before its first half:
 // scanning for the vowel in "go" must not stop at the schwa inside it.
 var TIPKEYS=Object.keys(TIPS).sort(function(a,b){ return b.length-a.length; });
 function tipName(p){ return (TIPS[p]&&TIPS[p][0])||('the '+p+' sound'); }
 function tipHow(p){ return (TIPS[p]&&TIPS[p][1])||''; }
 function tipHard(p){ return !!(TIPS[p]&&TIPS[p][2]); }
 function howText(){ return st().get('pw_howtext',true)!==false; }
 function stopSay(){ try{ var S2=st(); if(S2&&S2.stopSpeak) S2.stopSpeak(); }catch(_){} }
 // A word with no attempts has no per-sound scores, but it does have an IPA
 // string, and that is enough to name the traps in advance. Unknown symbols
 // (stress marks, a length mark on its own, anything Azure spells differently)
 // are skipped rather than guessed at.
 function ipaPhones(ipa){
   var t=(''+(ipa||'')).replace(/[\/\u02c8\u02cc\.\s]/g,''), out=[], i=0;
   while(i<t.length){
     var hit=null;
     for(var k=0;k<TIPKEYS.length;k++){
       if(t.substr(i,TIPKEYS[k].length)===TIPKEYS[k]){ hit=TIPKEYS[k]; break; } }
     if(hit){ out.push(hit); i+=hit.length; } else { i++; }
   }
   return out;
 }
 function narrative(m){
   var w=m.word, g=mX(), cap=w.charAt(0).toUpperCase()+w.slice(1), out=[];
   out.push(cap+'.');
   if(m.tries) out.push(m.tries+(m.tries===1?' try':' tries')+' so far, averaging '+
     m.avg+', best '+m.best+', against your bar of '+g+'.');
   else out.push('You have not recorded this one yet.');
   var pm=m.pm;
   if(pm){
     var scored=pm.filter(function(o){ return o.s!=null; });
     var weak=scored.filter(function(o){ return o.s<g; })
                    .sort(function(a,b){ return a.s-b.s; });
     if(weak.length){
       out.push('The sound costing you the most is '+tipName(weak[0].p)+', '+weak[0].s+
         ' last time'+(weak[0].n>1?', '+weak[0].avg+' on average':'')+'. '+tipHow(weak[0].p));
       if(weak[1]) out.push('Next after that, '+tipName(weak[1].p)+', at '+weak[1].s+'. '+
         tipHow(weak[1].p));
       out.push('Say '+w+' three times slowly with that sound stretched out, then once at '+
         'normal speed, then record it.');
     } else {
       out.push('Every sound in it is at or above your bar now, so this one is holding.');
       var lowest=scored.slice().sort(function(a,b){ return a.s-b.s; })[0];
       if(lowest) out.push('The lowest is still '+tipName(lowest.p)+' at '+lowest.s+
         ', if you want somewhere to push.');
     }
   } else {
     // No per-sound scores: either nothing recorded yet, or Azure returned the
     // attempt without a breakdown. The IPA still names the traps in advance --
     // but it arrives from /ipa after the first render, so an empty phone list
     // means "not known yet", never "nothing to worry about".
     var seen={}, hard=[];
     var ph=ipaPhones(IPA[w.toLowerCase()]||'');
     ph.forEach(function(p){ if(tipHard(p)&&!seen[p]){ seen[p]=1; hard.push(p); } });
     hard=hard.slice(0,2);
     if(m.tries) out.push('No per-sound breakdown has come back for it yet.');
     if(!ph.length){
       out.push('The sounds of it are still loading, so there is nothing to point at here.');
     } else if(hard.length){
       out.push('What a Mandarin speaker usually loses marks on in this one: '+
         hard.map(tipName).join(', and ')+'.');
       hard.forEach(function(p,i){ out.push((i?'Then ':'Start with ')+tipName(p)+'. '+tipHow(p)); });
     } else {
       out.push('Nothing in it is one of the classic traps.');
     }
     out.push(m.tries
       ? 'Record it again and the breakdown will tell you which sound is actually costing you the marks.'
       : 'Record it once and this will tell you which sound is actually costing you the marks.');
   }
   return out.join(' ');
 }
 // The card under the row. The text is a transcript of what you just heard,
 // and it is optional on purpose: reading along teaches you the instruction,
 // hiding it makes you take it in by ear, which is the harder half. The choice
 // is stored, so it holds for every word and every session.
 function howCard(m){
   var show=howText(), w=st().esc(m.word);
   return "<div class='card' style='margin:4px 2px 10px'>"+
     "<div style='display:flex;gap:8px;align-items:center;flex-wrap:wrap"+(show?';margin-bottom:8px':'')+"'>"+
       "<b style='font-size:15px'>How to improve \u201c"+w+"\u201d</b>"+
       "<button class='btn small pwhowsay' data-word=\""+w+"\">\ud83d\udd0a Play again</button>"+
       "<button class='btn small pwhowtext'>"+(show?'\u2611':'\u2610')+" Show text</button>"+
       "<span style='flex:1'></span>"+
       "<button class='btn small pwhowclose' style='background:#1f3542'>\u2715 Close</button></div>"+
     (show ? ("<p style='margin:0;line-height:1.6'>"+st().esc(narrative(m))+"</p>")
           : ("<p class='hint' style='margin:0'>Text hidden \u2014 take it in by ear. "+
              "Tick \u201cShow text\u201d to read along.</p>"))+
     "</div>";
 }
 function metrics(word){ var a=(st().get('ec_scores',{}))['word:'+word.toLowerCase()]||[];
   var last=a.length?a[a.length-1].s:null;
   var best=a.length?Math.max.apply(null,a.map(function(x){return x.s;})):null;
   var avg=a.length?Math.round(a.reduce(function(x,y){return x+y.s;},0)/a.length):null;
   return {word:word,arr:a,last:last,best:best,avg:avg,tries:a.length,
           pm:phoneStats(a)}; }
 function sortVal(m){ var k=SORT.key; if(k==='word')return m.word.toLowerCase();
   var v=(k==='avg'?m.avg:k==='last'?m.last:k==='best'?m.best:m.tries); return v==null?-1:v; }
 function render(){
   S=st(); var el=body(); if(!el)return;
   var ms=words().map(metrics);
   ms.sort(function(a,b){
     var at=a.tries>0, bt=b.tries>0; if(at!==bt) return at?-1:1;   // tried words first
     var va=sortVal(a),vb=sortVal(b);
     if(SORT.key==='word'){ return SORT.dir==='asc'?(va<vb?-1:va>vb?1:0):(va<vb?1:va>vb?-1:0); }
     return SORT.dir==='asc'? va-vb : vb-va; });
   if(COMPARE && !ms.some(function(m){return m.word.toLowerCase()===COMPARE;})) closeCompare();
   var mastered=ms.filter(isMastered).length;
   var left=ms.length-mastered;
   var pct=ms.length?Math.round(mastered/ms.length*100):0;
   // The headline answers "how far through the list am I?". Attempt count and
   // average-last-score were noise: both drift as words are added and neither
   // says how much work is left.
   var summary="<div class='card' style='display:flex;gap:22px;flex-wrap:wrap;align-items:center'>"+
     "<span><b style='font-size:22px'>"+ms.length+"</b> <span class='hint'>words</span></span>"+
     "<span><b style='font-size:22px;color:var(--good)'>"+mastered+"</b> <span class='hint'>mastered ("+pct+"%)</span></span>"+
     "<span><b style='font-size:22px'>"+left+"</b> <span class='hint'>still to go</span></span>"+
     "<span style='flex:1'></span>"+
     "<input id='pw-new' placeholder='add a word…' style='max-width:180px' onkeydown='if(event.key===\"Enter\")PW.add()'> "+
     "<button class='btn small' onclick='PW.add()'>➕ Add</button></div>"+
     "<div class='sb-t' style='height:8px;margin:0 2px 4px'><div class='sb-f' style='width:"+pct+"%'></div></div>";
   var status="<div id='pw-status' class='hint' style='margin:8px 2px;min-height:18px'></div>";
   var mask=st().get('pw_hidemastered',false);
   var ss=soundStats(ms);
   // A sound filter survives a re-render, but not the sound leaving the list --
   // drill the th until it clears your bar everywhere and the filter it was
   // holding would otherwise show an empty table with no way back.
   if(SNDF && !ss.some(function(a){ return a.p===SNDF; })) SNDF=null;
   // Picking a sound IS the selection, so it overrides Hide mastered rather
   // than intersecting with it: a word can sit at 90 overall on the strength of
   // its other sounds while the one you came here for is still at 50, and that
   // word is the whole point of the filter.
   var shown = SNDF ? ms.filter(function(m){ return hasWeak(m,SNDF); })
                    : (mask?ms.filter(function(m){return !isMastered(m);}):ms);
   var fbtn="<button class='btn small' onclick='PW.toggleMask()' style='"+(mask?'background:var(--accent);color:#08222b;border-color:var(--accent)':'')+"'>"+(mask?'☑':'☐')+" Hide mastered</button>";
   // The rule sits outside the button and stays visible whether the filter is
   // on or off, because it defines the "mastered" count in the summary above
   // too -- hiding it inside the toggle made the headline number unexplained.
   var nsty="width:52px;padding:3px 6px;font-size:13px;text-align:center";
   var frule="<span class='hint' style='display:inline-flex;align-items:center;gap:5px'>mastered = last "+
     "<input id='pw-mn' type='number' min='1' max='"+MASTER_N_MAX+"' step='1' value='"+mN()+
     "' style='"+nsty+"' onchange='PW.setMaster()' onkeydown='if(event.key===\"Enter\")PW.setMaster()'>"+
     " tries ≥ "+
     "<input id='pw-mx' type='number' min='1' max='100' step='1' value='"+mX()+
     "' style='"+nsty+"' onchange='PW.setMaster()' onkeydown='if(event.key===\"Enter\")PW.setMaster()'></span>";
   var fbar="<div style='display:flex;gap:12px;align-items:center;margin:10px 2px 4px;flex-wrap:wrap'>"+fbtn+frule+
     "<span class='hint'>showing "+shown.length+" of "+ms.length+"</span>"+
     "<span style='flex:1'></span>"+
     "<button class='btn small' onclick='PW.reset()' style='background:#3a2030;border-color:#5a2a3a;color:#ff9db0'>🗑 Reset history</button></div>"+
     soundBar(ss)+
     (SNDF?("<div class='hint' style='margin:6px 2px 0'>Showing every word whose <b style='font-family:ui-monospace,SFMono-Regular,Menlo,monospace'>"+
            st().esc(SNDF)+"</b> averages under "+mX()+", mastered or not \u2014 "+
            shown.length+" word"+(shown.length===1?'':'s')+".</div>"):"");
   if(!ms.length){ el.innerHTML=summary+fbar+status+"<div class='card'>No words yet — add one above, or analyze a recording to auto-fill your blind spots.</div>"; return; }
   function hd(k,label,center){ var ar=SORT.key===k?(SORT.dir==='asc'?' ▲':' ▼'):'';
     return "<th onclick='PW.sort(\""+k+"\")' style='cursor:pointer"+(center?';text-align:center':'')+"'>"+label+ar+"</th>"; }
   if(!shown.length){ closeCompare(); el.innerHTML=summary+fbar+status+"<div class='card'>"+
     (SNDF?("\ud83c\udf89 No word has <b>"+st().esc(SNDF)+"</b> under "+mX()+" any more. Clear the sound filter to see them all.")
          :("\ud83c\udf89 Every word is mastered (last "+mN()+" tries \u2265 "+mX()+"). Untick the filter to see them all."))+
     "</div>"; return; }
   var rows=shown.map(function(m){
     var open=(OPEN===m.word.toLowerCase());
     return "<tr>"+
       "<td><b style='font-size:16px'>"+S.esc(m.word)+"</b></td>"+
       "<td class='pwsnd'><span class='hint' style='font-family:ui-monospace,SFMono-Regular,Menlo,monospace;white-space:nowrap'>"+
         S.esc(IPA[m.word.toLowerCase()]||'')+"</span>"+phoneChips(m.pm)+"</td>"+
       "<td>"+curve(m.arr)+"</td>"+
       "<td style='text-align:center'>"+num(m.last)+"</td>"+
       "<td style='text-align:center'>"+num(m.best)+"</td>"+
       "<td style='text-align:center' class='hint'>"+m.tries+"</td>"+
       "<td style='text-align:right'><div class='pw-actions'>"+
         "<button class='btn small pwhow' data-word=\""+S.esc(m.word)+"\""+
           (open?" style='background:var(--accent);color:#08222b;border-color:var(--accent)'":"")+
           " title='How to improve this word — hear it'>💡</button> "+
         "<button class='btn small' data-say=\""+S.esc(m.word)+"\" title='Hear the word itself'>🔊</button> "+
         "<button class='btn small pwmy' data-word=\""+S.esc(m.word)+"\" title='Hear your latest saved recording'>▶ My sound</button> "+
         "<button class='btn small pwcompare' data-word=\""+S.esc(m.word)+"\" aria-expanded='"+(COMPARE===m.word.toLowerCase())+"' title='Compare your recording with Microsoft speech'>▥ Compare</button> "+
         "<button class='btn small rec pwrec' data-word=\""+S.esc(m.word)+"\">● Rec</button> "+
         "<button class='btn small pwdel' style='background:#1f3542' data-word=\""+S.esc(m.word)+"\">✕</button></div></td></tr>"+
       (COMPARE===m.word.toLowerCase()?"<tr><td colspan='7' style='padding:0;white-space:normal'><div id='pw-compare-slot'></div></td></tr>":"")+
       (open?("<tr class='pwhowrow'><td colspan='7' style='padding:0'>"+howCard(m)+"</td></tr>"):"");
   }).join('');
   el.innerHTML=summary+fbar+status+"<div class='pwtwrap'><table class='pwt'><tr>"+
     hd('word','Word')+"<th>IPA &middot; per-sound (last)</th>"+hd('avg',"Trend (avg · goal "+mX()+")")+hd('last','Last',1)+
     hd('best','Best',1)+hd('tries','Tries',1)+"<th></th></tr>"+rows+"</table></div>";
   mountCompare();
   fetchIPA(ms.map(function(m){return m.word;}));
 }
 function fetchIPA(list){
   if(_ipaBusy) return;
   var miss=[]; list.forEach(function(w){ if(IPA[w.toLowerCase()]===undefined) miss.push(w); });
   if(!miss.length) return;
   _ipaBusy=true;
   // One batch per render, not the whole table. /ipa takes its words in the
   // query string and this list can be a thousand words long, which overruns
   // the server's URL limit -- and a 414 left every IPA cell blank with no way
   // to recover, because a word that failed to arrive is still "missing" and
   // the next attempt rebuilt exactly the same oversized request. render() is
   // called on success, so the remaining batches follow on their own.
   var batch=miss.slice(0,120);
   fetch('/ipa?words='+encodeURIComponent(batch.join(','))).then(function(r){return r.json();}).then(function(j){
     batch.forEach(function(w){ var k=w.toLowerCase(); IPA[k]=(j[k]||''); });
     st().set('pw_ipa',IPA); _ipaBusy=false; render();
   }).catch(function(){ batch.forEach(function(w){ IPA[w.toLowerCase()]=''; }); _ipaBusy=false; });
 }
 // Delete carries the word in a data- attribute rather than an inline
 // onclick argument. JSON.stringify escapes " and \\ but not ', so a word like
 // "don't" or "let's" closed the single-quoted onclick attribute early and the
 // browser silently dropped the handler -- those rows could never be removed.
 document.addEventListener('click',function(e){
   var b=e.target.closest && e.target.closest('.pwdel'); if(!b)return;
   window.PW.del(b.getAttribute('data-word'));
 });
 document.addEventListener('click',function(e){
   var b=e.target.closest && e.target.closest('.pwhow'); if(!b)return;
   window.PW.how(b.getAttribute('data-word'));
 });
 document.addEventListener('click',function(e){
   var b=e.target.closest && e.target.closest('.pwsndf'); if(!b)return;
   window.PW.filterSound(b.getAttribute('data-snd')||'');
 });
 // Inside the open card. Play again re-derives the text rather than caching it,
 // so a score recorded since it opened is already in what you hear.
 document.addEventListener('click',function(e){
   var t=e.target.closest && e.target.closest('.pwhowsay,.pwhowtext,.pwhowclose'); if(!t)return;
   if(t.classList.contains('pwhowsay')){
     var m=metrics(t.getAttribute('data-word')); stopSay(); st().speak(narrative(m),0.95); return; }
   if(t.classList.contains('pwhowtext')){ st().set('pw_howtext', !howText()); render(); return; }
   OPEN=null; stopSay(); render();
 });
 document.addEventListener('click',function(e){
   var b=e.target.closest && e.target.closest('.pwmy'); if(!b)return;
   playOwn(b.getAttribute('data-word'));
 });
 document.addEventListener('click',function(e){
   var b=e.target.closest && e.target.closest('.pwcompare'); if(!b)return;
   window.PW.compare(b.getAttribute('data-word'));
 });
 document.addEventListener('click',function(e){
   if(e.target.closest && e.target.closest('#practice [data-say],.pwhow,.pwhowsay')){
     stopOwn(); if(window.PracticeCompare) window.PracticeCompare.pause();
   }
 });
 document.addEventListener('click',function(e){
   var b=e.target.closest && e.target.closest('.pwrec'); if(!b)return;
   var word=b.getAttribute('data-word'); var key='word:'+word.toLowerCase(); var status=document.getElementById('pw-status');
   if(b.__mr){ b.__mr.stop(); return; }
   if(!navigator.mediaDevices){ if(status)status.textContent='Recording not supported.'; return; }
   stopOwn(); stopSay(); document.getElementById('pw-playback').hidden=true;
   if(window.PracticeCompare) window.PracticeCompare.pause();
   navigator.mediaDevices.getUserMedia({audio:true}).then(function(s){
     var mr=new MediaRecorder(s),ch=[]; b.__mr=mr; b.__t0=Date.now(); b.textContent='■ Stop'; b.classList.add('on');
     if(status)status.textContent='Recording… say "'+word+'", then tap Stop.';
     mr.ondataavailable=function(ev){ if(ev.data&&ev.data.size)ch.push(ev.data); };
     mr.onstop=function(){ s.getTracks().forEach(function(t){t.stop();}); b.__mr=null; b.textContent='● Rec'; b.classList.remove('on');
       var blob=new Blob(ch,{type:mr.mimeType || (ch[0]&&ch[0].type) || 'audio/webm'});
       if(blob.size<1200 || (Date.now()-b.__t0)<500){ if(status)status.innerHTML='<span style="color:var(--warn)">Too short — hold Rec, say "'+word+'", then Stop.</span>'; return; }
       if(status)status.textContent='Scoring "'+word+'"…';
       var fd=new FormData(); fd.append('word',word); fd.append('audio',blob,'w.webm');
       fetch('/practice',{method:'POST',body:fd}).then(function(r){return r.json();}).then(function(j){
         if(COMPARE===word.toLowerCase() && window.PracticeCompare){
           window.PracticeCompare.open(word); mountCompare();
         }
         if(j.error){ if(status)status.textContent=j.error; return; }
         // belt and braces: Math.round(null) is 0, so an unscored attempt would
         // otherwise be logged as a genuine zero
         if(typeof j.score!=='number' || isNaN(j.score)){
           if(status)status.textContent='That attempt could not be scored — nothing logged.'; return; }
         var sc=Math.max(0,Math.min(100,Math.round(j.score)));
         window.SkillStore.logScore(key,sc,
           (j.phones||[]).map(function(o){ return [o.p,o.s]; }));
         var msg='<b>'+st().esc(word)+'</b> → '+sc+'/100 logged';
         // Which sound sank it. A three-phoneme word has nowhere to hide -- one
         // phoneme at 45 costs the whole word about 18 points -- and without this
         // the drill can only tell you the number was low again. A phoneme Azure
         // declined to score comes back as -1, and prints as a dash, not a zero.
         var ph=j.phones||[];
         if(ph.length){
           msg+="<div style='margin-top:6px'>"+ph.map(function(o){
             var c=(o.s<0)?'var(--muted)':(o.s>=85?'#43c59e':(o.s>=70?'#ffb454':'#ff6b6b'));
             return "<span style='display:inline-block;margin:3px 5px 0 0;padding:1px 9px;"+
               "border:1px solid "+c+";border-radius:999px;color:"+c+";font-size:13px;"+
               "font-variant-numeric:tabular-nums'>/"+st().esc(o.p)+"/ "+
               ((o.s<0)?'\u2014':o.s)+"</span>";
           }).join('')+"</div>";
         }
         // why the number is what it is, when Azure's own dictionary is at fault
         if(j.note) msg+="<div class='hint' style='margin-top:4px'>"+st().esc(j.note)+"</div>";
         if(j.audio_warning) msg+="<div class='hint'>"+st().esc(j.audio_warning)+"</div>";
         render();
         var currentStatus=document.getElementById('pw-status');
         if(currentStatus)currentStatus.innerHTML=msg;
       }).catch(function(){ if(status)status.textContent='No server / offline.'; });
     };
     mr.start(200);
   }).catch(function(){ if(status)status.textContent='Mic permission denied.'; });
 });
 window.PW={
   compare:function(word){
     if(COMPARE===word.toLowerCase()){ closeCompare(); render(); return; }
     if(!window.PracticeCompare) return;
     stopOwn(); stopSay(); COMPARE=word.toLowerCase();
     window.PracticeCompare.open(word); render();
   },
   closeCompare:function(){ closeCompare(); render(); },
   closeOwn:function(){ stopOwn(); document.getElementById('pw-playback').hidden=true; },
   how:function(word){
     var lw=(''+word).toLowerCase();
     // Same button again closes it, and silences it -- otherwise the only way
     // to stop a paragraph you did not want is to wait it out.
     if(OPEN===lw){ OPEN=null; stopSay(); render(); return; }
     OPEN=lw; render();
     stopSay(); st().speak(narrative(metrics(word)),0.95);
   },
   add:function(){ var i=document.getElementById('pw-new'); var v=(i.value||'').trim(); if(!v)return;
     var lw=v.toLowerCase();
     if(!st().practiceAllowed(lw)){
       var status=document.getElementById('pw-status');
       if(status) status.textContent='This word is excluded from practice.';
       i.focus(); i.select(); return;
     }
     if(words().some(function(x){return x.toLowerCase()===lw;})){
       var s=document.getElementById('pw-status'); if(s) s.innerHTML="⚠️ <b>"+st().esc(v)+"</b> is already in your list.";
       var inp=document.getElementById('pw-new'); if(inp){inp.focus(); inp.select();} return; }
     // update() (not set()) so a tab that has been open a while doesn't POST a
     // stale list and wipe words added since it loaded
     st().update('pw_hidden',[],function(h){ return h.filter(function(x){return (''+x).toLowerCase()!==lw;}); });
     st().update('pw_custom',[],function(c){ c=c.slice(); c.push(v); return c; });
     render();
     var s2=document.getElementById('pw-status'); if(s2) s2.textContent='Added “'+v+'”.';
     var ni=document.getElementById('pw-new'); if(ni)ni.focus(); },
   del:function(word){ var lw=(''+word).toLowerCase();
     st().update('pw_custom',[],function(c){ return c.filter(function(x){return (''+x).toLowerCase()!==lw;}); });
     st().update('pw_hidden',[],function(h){
       return h.some(function(x){return (''+x).toLowerCase()===lw;}) ? h : h.concat([word]); });
     render(); },
   sort:function(k){ if(SORT.key===k){ SORT.dir=SORT.dir==='asc'?'desc':'asc'; } else { SORT.key=k; SORT.dir=(k==='word')?'asc':'desc'; } render(); },
   toggleMask:function(){ st().set('pw_hidemastered', !st().get('pw_hidemastered',false)); render(); },
   // Same chip again clears it, so the filter never needs a second control to
   // undo it.
   filterSound:function(p){
     SNDF=(p && SNDF!==p)?p:null;
     render();
     var s=document.getElementById('pw-status');
     if(!s) return;
     s.innerHTML = SNDF
       ? ('Drilling <b style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace">'+st().esc(SNDF)+
          '</b>. These are the words it is actually costing you \u2014 the same sound, in every mouth position you have evidence for.')
       : 'Sound filter cleared.'; },
   setMaster:function(){
     // Read both boxes together: they are one rule, and saving them separately
     // makes a two-field edit re-render (and re-sort) halfway through.
     var ni=document.getElementById('pw-mn'), xi=document.getElementById('pw-mx');
     if(!ni||!xi) return;
     // min/max on a number input is advisory -- typing 999 or clearing the box
     // both get past it -- so clamp here rather than trusting the widget.
     var n=Math.max(1, Math.min(MASTER_N_MAX, _int(ni.value, mN())));
     var x=Math.max(1, Math.min(100, _int(xi.value, mX())));
     st().set('pw_master_n', n); st().set('pw_master_min', x);
     render();
     var s=document.getElementById('pw-status');
     if(s) s.innerHTML='Mastered now means <b>the last '+n+' tr'+(n===1?'y':'ies')+
       ' ≥ '+x+'</b>. Nothing was re-scored — only which words count as done.';
   },
   reset:function(){
     var all=st().get('ec_scores',{}); var n=0;
     Object.keys(all).forEach(function(k){ if(k.indexOf('word:')===0) n++; });
     if(!n){ var s=document.getElementById('pw-status'); if(s)s.textContent='No single-word history to reset.'; return; }
     if(!confirm('Reset ALL single-word score history?\n\nThis permanently clears every recorded attempt for all '+n+' words (story scores are kept). This cannot be undone.')) return;
     var kept={}; Object.keys(all).forEach(function(k){ if(k.indexOf('word:')!==0) kept[k]=all[k]; });
     // replace, not merge — the server-side merge can only grow a score list,
     // so a plain set() here left every "cleared" attempt sitting on disk and
     // the table came straight back on the next reload
     st().set('ec_scores',kept,true); render();
     var s2=document.getElementById('pw-status'); if(s2)s2.textContent='Single-word score history cleared.'; } };
 window.addEventListener('load', function(){
   IPA=Object.assign({}, st().get('pw_ipa',{}), window.PRACTICE_IPA||{});
   // heal any legacy out-of-range scores (e.g. a stray 150) already in storage
   var all=st().get('ec_scores',{}),ch=false;
   Object.keys(all).forEach(function(k){ (all[k]||[]).forEach(function(x){
     if(x&&typeof x.s==='number'){ var c=Math.max(0,Math.min(100,Math.round(x.s))); if(c!==x.s){x.s=c;ch=true;} } }); });
   if(ch) st().set('ec_scores',all);
   if(document.getElementById('pw-body')) render(); });
})();
"""


# Minimal-pair words collected from handwritten practice notes — always
# available to drill, on top of whatever an analysis surfaces.
_PRACTICE_SEED = [
    "dress", "quilt", "fold", "bed", "bad", "bird", "bedspread", "bedpad",
    "wrong", "long", "wring", "ring", "comb", "towel", "tower", "mouth", "mouse",
    "wash", "what's", "dinner", "dessert", "desert", "dream",
    "show", "shoe", "advert", "edward", "word", "world", "turn", "ten", "red",
    "led", "lad", "celery", "salary", "are", "ah", "lamb", "lamp", "them", "then",
    "dyed", "tied", "brown", "belong", "perm", "pan", "live", "leave", "all", "or",
]


# One sound -> what to call it out loud, and the one thing to change about it.
# The How-to-improve button reads these through TTS, so every string has to
# survive being spoken: no slashes, no IPA letters, no arrows, no brackets.
# The third field marks a sound Mandarin does not have at all, or does not have
# in that position -- that is what the button leans on for a word with no
# attempts logged yet, where there are no per-sound scores to point at.
#
# Keys are Azure's phoneme symbols, which is what arrives in each attempt's
# breakdown and what the chips under the IPA already show.
_PHONE_TIPS = {
    # --- consonants ---
    "p": ("the p in pen", "Lips shut, then let it go with a real puff of air, and finish it at the end of a word.", 0),
    "b": ("the b in bed", "Lips together with the voice already on; softer than p, and it still has to be heard at the end.", 0),
    "t": ("the t in top", "Tongue tip on the ridge behind your top teeth, then release with a puff.", 0),
    "d": ("the d in day", "Tongue tip on the ridge behind your top teeth with the voice on, and land it at the end of the word instead of letting it disappear.", 0),
    "k": ("the k in cat", "Back of the tongue against the soft palate, then a clean puff.", 0),
    "\u0261": ("the g in go", "Same place as k, but with the voice on and no puff.", 0),
    "f": ("the f in fun", "Top teeth resting on your lower lip, and blow.", 0),
    "v": ("the v in very", "Top teeth on your lower lip and buzz. Mandarin has no v, so it drifts towards w.", 1),
    "\u03b8": ("the th in think", "Tongue tip touching your top teeth and blow, with no voice at all. Not s, not t.", 1),
    "\u00f0": ("the th in this", "Same tongue position as think, but with the voice buzzing. Not z, not d.", 1),
    "s": ("the s in see", "Tongue behind the teeth, a thin steady hiss, and hold it long enough to be heard.", 0),
    "z": ("the z in zoo", "The s position with the voice buzzing. Mandarin has no z at the end of a word, so it collapses into s.", 1),
    "\u0283": ("the sh in she", "Lips a little rounded, tongue pulled back from where s sits.", 0),
    "\u0292": ("the s in measure", "Like sh, but with the voice on.", 1),
    "t\u0283": ("the ch in chair", "t and sh joined into one sound, lips pushed forward.", 0),
    "d\u0292": ("the j in job", "d and the s in measure joined, with the voice on the whole way through.", 1),
    "m": ("the m in me", "Lips closed, sound through the nose, and hold it a beat at the end of a word.", 0),
    "n": ("the n in no", "Tongue tip on the ridge, sound through the nose, tongue staying there.", 0),
    "\u014b": ("the ng in sing", "Back of the tongue up, nothing touching at the front, and no g on the end.", 0),
    "l": ("the l in leg", "Tongue tip touches the ridge and the air goes round the sides. At the end of a word the tongue still has to land.", 1),
    "r": ("the r in red", "Tongue pulls back and floats, touching nothing, lips slightly rounded. It is not the Mandarin r.", 1),
    "w": ("the w in we", "Round the lips tight first, then open into the vowel.", 0),
    "j": ("the y in yes", "Tongue high and forward, gliding straight into the vowel.", 0),
    "h": ("the h in hat", "Just breath through an open throat, with no scrape.", 0),
    # --- vowels ---
    "i\u02d0": ("the ee in seat", "Long and smiling, tongue high. The trap is cutting it short into sit.", 1),
    "i": ("the y in happy", "A short ee, relaxed and unstressed.", 0),
    "\u026a": ("the i in sit", "Short and relaxed, jaw a little lower than ee, and never as long.", 1),
    "e": ("the e in bed", "Short and mid, mouth barely open.", 0),
    "\u025b": ("the e in bed", "Short and mid, mouth barely open.", 0),
    "\u00e6": ("the a in bad", "Drop the jaw and spread the lips. Wider and longer than bed.", 1),
    "\u028c": ("the u in cup", "Central and short, mouth relaxed and open.", 1),
    "\u0251": ("the a in father", "Mouth open, tongue low and back, and long.", 0),
    "\u0251\u02d0": ("the a in father", "Mouth open, tongue low and back, and long.", 0),
    "\u0252": ("the o in hot", "Short, rounded and back.", 0),
    "\u0254": ("the aw in thought", "Round the lips and hold it.", 0),
    "\u0254\u02d0": ("the aw in thought", "Round the lips and hold it.", 0),
    "\u028a": ("the oo in book", "Short, with the lips loosely rounded.", 0),
    "u\u02d0": ("the oo in food", "Long, with the lips pushed forward.", 0),
    "u": ("the oo in food", "Long, with the lips pushed forward.", 0),
    "\u0259": ("the a in about", "The weak one. Keep it small and quick. The mistake is giving it a full clear vowel.", 1),
    "\u025c\u02d0": ("the ir in bird", "Tongue central, lips not rounded, and let the r colour the whole vowel.", 1),
    "\u025cr": ("the ir in bird", "Tongue central, lips not rounded, and let the r colour the whole vowel.", 1),
    "\u025d": ("the ir in bird", "Tongue central, lips not rounded, and let the r colour the whole vowel.", 1),
    "\u025a": ("the er in teacher", "A weak r-coloured ending, short, never stressed.", 1),
    "\u0259r": ("the er in teacher", "A weak r-coloured ending, short, never stressed.", 1),
    "e\u026a": ("the ay in day", "It moves: start at e and glide up towards ee.", 0),
    "a\u026a": ("the i in my", "It moves: start at ah and glide up towards ee.", 0),
    "\u0254\u026a": ("the oy in boy", "It moves: start at aw and glide towards ee.", 0),
    "\u0259\u028a": ("the o in go", "It moves: start in the middle of the mouth and glide to oo. Not one flat o.", 1),
    "o\u028a": ("the o in go", "It moves: start in the middle of the mouth and glide to oo. Not one flat o.", 1),
    "a\u028a": ("the ow in now", "It moves: start at ah and glide to oo.", 0),
    "\u026a\u0259": ("the ear in here", "ee gliding into the weak vowel.", 0),
    "e\u0259": ("the air in there", "e gliding into the weak vowel.", 0),
    "\u028a\u0259": ("the ure in tour", "oo gliding into the weak vowel.", 0),
}

def _practice_panel(items):
    from collections import Counter
    words = Counter()
    for d in items or []:
        az = d.get("azure") or {}
        for w in az.get("words", []):
            if w.get("error") == "Mispronunciation":
                tok = (w.get("word", "") or "").strip().strip(".,!?;:").lower()
                if tok and tok not in ec.PRACTICE_EXCLUDED_WORDS:
                    words[tok] += 1
    top = [w for w, _ in words.most_common(20)]
    # append the notebook seed words, de-duplicated, preserving order
    top = list(dict.fromkeys(top + _PRACTICE_SEED))
    ipa_map = {w.lower(): word_ipa(w) for w in top}
    payload = json.dumps(top).replace("</", "<\\/")
    ipa_payload = json.dumps(ipa_map, ensure_ascii=False).replace("</", "<\\/")
    tips_payload = json.dumps(_PHONE_TIPS, ensure_ascii=False).replace("</", "<\\/")
    return ("<section id='practice' class='tabpanel hidden'>"
            "<h1>Practice your blind spots</h1>"
            "<p class='sub'>Say each word, record it, get an instant Azure score — and every "
            "attempt is logged so you can watch each word improve. Add your own words too.</p>"
            "<div id='pw-playback' class='card' hidden>"
            "<div style='display:flex;align-items:center;gap:8px'>"
            "<b id='pw-own-label' style='flex:1'></b>"
            "<button class='btn small' onclick='PW.closeOwn()' aria-label='Close recording player'>✕</button></div>"
            "<p id='pw-own-note' class='hint' role='status' aria-live='polite'></p>"
            "<audio id='pw-own-audio' controls preload='none' style='width:100%%' hidden></audio></div>"
            "<div id='pw-body'></div></section>"
            "<link rel='stylesheet' href='/static/practice_compare.css'>"
            "<script src='/static/practice_compare.js'></script>"
            "<script>window.PRACTICE_WORDS=%s;window.PRACTICE_IPA=%s;"
            "window.PRACTICE_TIPS=%s;%s</script>"
            % (payload, ipa_payload, tips_payload, _PRACTICE_JS))


_WORDSTORY_JS = r"""
(function(){
 var EDIT=null;        // lower-cased word whose form is open, or null
 var SORT='tries';     // 'tries' | 'gain' -- most said, or most improved
 var SHOWALL=false;
 var MSG='';
 function st(){ return window.SkillStore; }
 function E(s){ return st().esc(s); }
 function body(){ return document.getElementById('ws-body'); }
 function tips(){ return window.PRACTICE_TIPS||{}; }
 function all(){ return st().get('ec_wordstories',{})||{}; }
 function minTries(){ var n=parseInt(st().get('ws_min',5),10);
   if(isNaN(n)) n=5; return Math.max(1,Math.min(50,n)); }
 // Written enough to stand on its own. Anything short of that stays a draft and
 // keeps its place at the top of the list -- a half-answered card that looked
 // finished is how a story quietly becomes three words and a date.
 function done(s){ return !!(s&&(s.found||'').trim()&&(s.fix||'').trim()&&(s.cue||'').trim()); }

 // ---- the half the app already knows --------------------------------------
 function attempts(w){
   var a=(st().get('ec_scores',{}))['word:'+(''+w).toLowerCase()]||[];
   // logTime rows carry no `s` -- they are timed reads, not scored attempts
   return a.filter(function(x){ return x && typeof x.s==='number'; });
 }
 function mean(a){ if(!a.length) return null;
   return Math.round(a.reduce(function(x,y){ return x+y.s; },0)/a.length); }
 function seqOf(ph){ return ph.map(function(p){ return p[0]; }).join(' '); }
 // Per-sound movement: the earliest breakdown against the latest, over the
 // attempts that share the LATEST phone sequence. Azure sometimes reads the
 // same spelling a different way, and lining up /n əʊ d ɪ s t/ against
 // /n əʊ t ɪ s/ position by position would report a change that never happened.
 // -1 is Azure declining to score a sound, not a zero, so it is skipped.
 function moved(a){
   var wp=a.filter(function(x){ return x.ph && x.ph.length; });
   if(wp.length<2) return null;
   var seq=seqOf(wp[wp.length-1].ph);
   var same=wp.filter(function(x){ return seqOf(x.ph)===seq; });
   if(same.length<2) return null;
   var f=same[0], l=same[same.length-1], out=[];
   l.ph.forEach(function(p,i){
     var was=f.ph[i][1], now=p[1];
     if(was<0||now<0) return;
     out.push({p:p[0], was:was, now:now, d:now-was});
   });
   out.sort(function(x,y){ return y.d-x.d; });
   return out.length?{list:out,from:f.d,to:l.d,n:same.length}:null;
 }
 // The biggest step between two consecutive attempts: the take where it
 // clicked. Worth naming on its own, because it is nearly always the day the
 // story is actually about -- "noticed" spent three weeks in the low 80s and
 // then went 81 to 99 in one afternoon.
 function clicked(a){
   var best=null;
   for(var i=1;i<a.length;i++){ var d=a[i].s-a[i-1].s;
     if(!best||d>best.d) best={d:d,was:a[i-1].s,now:a[i].s,on:a[i].d}; }
   return (best&&best.d>=8)?best:null;
 }
 function stat(w){
   var a=attempts(w), o={word:w,tries:a.length};
   if(!a.length) return o;
   o.first=a[0].s; o.last=a[a.length-1].s;
   o.best=Math.max.apply(null,a.map(function(x){ return x.s; }));
   o.from=a[0].d||''; o.to=a[a.length-1].d||'';
   // Three at each end rather than the single first and last attempt: one take
   // is a mood, and a story should not be built on the day you had a cold.
   o.early=mean(a.slice(0,3)); o.now=mean(a.slice(-3)); o.gain=o.now-o.early;
   o.mv=moved(a); o.jump=clicked(a);
   return o;
 }
 // The practice table's own definition, read-only, so the jump can tell the
 // truth about where a word went. Both halves live in the store and are clamped
 // on read there for a reason: N below 1 makes slice(-N) return the whole array.
 function mastered(w){
   var a=attempts(w);
   var n=parseInt(st().get('pw_master_n',3),10); if(isNaN(n)) n=3;
   n=Math.max(1,Math.min(10,n));
   var x=parseInt(st().get('pw_master_min',85),10); if(isNaN(x)) x=85;
   x=Math.max(1,Math.min(100,x));
   if(a.length<n) return false;
   return a.slice(-n).every(function(o){ return o.s>=x; });
 }
 function snapOf(o){
   var t=(o.mv&&o.mv.list.length)?o.mv.list[0]:null;
   return {tries:o.tries,first:o.first,last:o.last,best:o.best,
           from:o.from,to:o.to,gain:o.gain,
           mv:t?{p:t.p,was:t.was,now:t.now}:null};
 }

 // ---- printing ------------------------------------------------------------
 var MON=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
 function dshort(d){ var m=/^(\d{4})-(\d{2})-(\d{2})$/.exec(''+(d||''));
   return m ? ((+m[3])+' '+MON[(+m[2])-1]) : ''+(d||''); }
 function col(v){ return v>=85?'var(--good)':v>=70?'var(--warn)':'var(--bad)'; }
 function sc(v){ return v==null?"<span class='hint'>—</span>"
   :"<b style='color:"+col(v)+"'>"+v+"</b>"; }
 function pname(p){ var t=tips()[p]; return t?t[0]:('the sound /'+p+'/'); }
 function para(t){ return E(t||'').replace(/\n+/g,'<br>'); }
 function mvchips(mv,max){
   if(!mv) return '';
   // Only sounds that actually moved. A row of ±2s is noise, and the point of
   // this strip is to hand you the sentence "the /d/ was 30 and it is 100 now".
   var list=mv.list.filter(function(x){ return Math.abs(x.d)>=5; }).slice(0,max||3);
   if(!list.length) return '';
   return list.map(function(x){
     return "<span class='wsmv' title=\""+E(pname(x.p))+", "+x.was+" then, "+x.now+" now\">"+
       "<i>/"+E(x.p)+"/</i> <u>"+x.was+"</u> → <b style='color:"+col(x.now)+"'>"+x.now+"</b></span>";
   }).join('');
 }
 function line(o){
   var b=[o.tries+(o.tries===1?' try':' tries')];
   if(o.from) b.push(dshort(o.from)+' → '+dshort(o.to));
   if(o.gain>0) b.push('+'+o.gain+' overall');
   return b.join(' · ');
 }
 // The sentence the ✍️ button drops into the box, so the boring half is never
 // the reason a story does not get written.
 // Written to survive being read aloud as well as read: this sentence ends up
 // inside the answer, and Read it back speaks the answer. No arrows and no
 // slashed phonemes -- the same rule the How-to-improve tips follow -- so a
 // sound is named the way the app names it out loud.
 function numbers(o){
   var s=o.tries+' tries between '+dshort(o.from)+' and '+dshort(o.to)+
     '; the word went from '+o.first+' to '+o.last+', best '+o.best+'.';
   if(o.mv&&o.mv.list.length&&o.mv.list[0].d>=5){ var t=o.mv.list[0];
     s+=' '+cap(pname(t.p))+' went from '+t.was+' to '+t.now+'.'; }
   if(o.jump) s+=' It jumped on '+dshort(o.jump.on)+', from '+o.jump.was+' to '+o.jump.now+'.';
   return s;
 }
 function cap(t){ return (''+t).charAt(0).toUpperCase()+(''+t).slice(1); }
 function narr(o,s){
   var out=[o.word+'.'];
   if(s.found) out.push('What was going wrong. '+s.found);
   if(s.fix) out.push('What I changed. '+s.fix);
   if(s.cue) out.push('The line to remember. '+s.cue);
   if(s.snap&&o.last!=null&&s.snap.first!=null)
     out.push('It was '+s.snap.first+' the first time and it is '+o.last+' now.');
   return out.join(' ');
 }

 // ---- the form ------------------------------------------------------------
 var Q=[
  ['ws-found','1 · What was going wrong — and what gave it away?',
   'The discovery. What you were saying instead, and how you found out: a per-sound breakdown, someone repeating it back, your own ear on the playback.',
   'e.g. I was saying it as if it ended at "notice" — the ‑ed just was not there. The breakdown showed /d/ at 30 with every other sound near 100, so it was one missing sound, not a bad word.'],
  ['ws-fix','2 · What did you change?',
   'The fix, in physical terms — where the tongue goes, what you hold longer, what you stop doing. Specific enough to repeat tomorrow.',
   'e.g. Said it "no-TIST": the middle t tapped almost like a d, the ‑ed as a clean /t/ on the end, and I stopped putting a vowel after it.'],
  ['ws-cue','3 · One line to remember it by',
   'What you would say to yourself two seconds before saying the word. Short — this is the one you will actually re-read.',
   'e.g. noticed = no-TIST. Tap the middle, land the t.']
 ];
 function form(o){
   var s=all()[o.word.toLowerCase()]||{}, w=E(o.word), has=!!s.d;
   var h="<div class='card wsf' id='ws-form' style='border-left:3px solid var(--accent)'>"+
     "<div style='display:flex;gap:8px;align-items:center;flex-wrap:wrap'>"+
       "<b style='font-size:19px'>"+w+"</b>"+
       "<button class='btn small' data-say=\""+w+"\" title='Hear it'>🔊</button>"+
       "<span class='hint'>"+line(o)+"</span></div>"+
     (o.mv?"<div style='margin-top:7px'>"+mvchips(o.mv,4)+"</div>":"");
   Q.forEach(function(q,i){
     var v=E(i===0?(s.found||''):i===1?(s.fix||''):(s.cue||''));
     h+="<label for='"+q[0]+"'>"+E(q[1])+"<small>"+E(q[2])+"</small></label>"+
       (i===2 ? "<input id='"+q[0]+"' type='text' value=\""+v+"\" placeholder=\""+E(q[3])+"\">"
              : "<textarea id='"+q[0]+"' rows='3' placeholder=\""+E(q[3])+"\">"+v+"</textarea>");
     if(i===0) h+="<div style='margin-top:6px'>"+
       "<button class='btn small' onclick='WS.fillNumbers()'>✍️ Add the numbers</button>"+
       "<span class='hint' style='margin-left:8px'>drops the dates and the per-sound scores into the box</span></div>";
   });
   h+="<div style='margin-top:14px;display:flex;gap:8px;align-items:center;flex-wrap:wrap'>"+
       "<button class='btn' onclick='WS.save()'>Save the story</button>"+
       "<button class='btn small' onclick='WS.cancel()'>Cancel</button>"+
       "<span class='hint'>Fill all three and it counts as written; leave one and it is kept as a draft.</span>"+
       (has?"<span style='flex:1'></span><button class='btn small' style='background:#3a2029;color:#ff9db0' "+
            "onclick=\"WS.del('"+encodeURIComponent(o.word)+"')\">✕ Delete</button>":"")+
     "</div></div>";
   return h;
 }

 // ---- the two lists -------------------------------------------------------
 function candidate(o){
   return "<div class='card'>"+
     "<div style='display:flex;gap:8px;align-items:center;flex-wrap:wrap'>"+
       "<b style='font-size:17px'>"+E(o.word)+"</b>"+
       "<button class='btn small' data-say=\""+E(o.word)+"\" title='Hear it'>🔊</button>"+
       "<span class='hint'>"+line(o)+"</span>"+
       "<span style='flex:1'></span>"+
       "<button class='btn small' onclick=\"WS.write('"+encodeURIComponent(o.word)+"')\">✍️ Write the story</button>"+
     "</div>"+
     "<div style='margin-top:6px;font-variant-numeric:tabular-nums'>"+
       "<span class='hint'>first</span> "+sc(o.first)+
       " <span class='hint'>→ latest</span> "+sc(o.last)+
       " <span class='hint'>· best</span> "+sc(o.best)+
       (o.jump?" <span class='hint'>· jumped "+o.jump.was+" → "+o.jump.now+" on "+dshort(o.jump.on)+"</span>":"")+
     "</div>"+
     (o.mv?"<div style='margin-top:6px'>"+mvchips(o.mv,3)+"</div>":"")+
     "</div>";
 }
 function story(o,s){
   var ok=done(s), snap=s.snap||{}, w=E(o.word);
   var since='';
   if(snap.tries!=null&&o.tries>snap.tries){
     var d=(o.last!=null&&snap.last!=null)?(o.last-snap.last):null;
     since=" <span class='hint'>· "+(o.tries-snap.tries)+" more since"+
       (d!=null?(", "+(d>0?'+':'')+d+" on the last score"):'')+"</span>";
   }
   var h="<div class='card"+(ok?'':' wsdraft')+"'>"+
     "<div style='display:flex;gap:8px;align-items:center;flex-wrap:wrap'>"+
       "<b style='font-size:17px'>"+w+"</b>"+
       "<button class='btn small' data-say=\""+w+"\" title='Hear it'>🔊</button>"+
       (ok?"":"<span class='wstag'>draft</span>")+
       "<span class='hint'>written "+dshort(s.d)+(s.u&&s.u!==s.d?", edited "+dshort(s.u):'')+"</span>"+
       "<span style='flex:1'></span>"+
       "<button class='btn small' onclick=\"WS.say('"+encodeURIComponent(o.word)+"')\" title='Read it back'>🔊 Read it back</button>"+
       "<button class='btn small' onclick=\"WS.practice('"+encodeURIComponent(o.word)+"')\" title='Say it again and score it'>🎯</button>"+
       "<button class='btn small' onclick=\"WS.write('"+encodeURIComponent(o.word)+"')\">"+(ok?'✍️ Edit':'✍️ Finish it')+"</button>"+
     "</div>"+
     "<div style='margin-top:6px;font-variant-numeric:tabular-nums'>"+
       "<span class='hint'>when you wrote this:</span> "+(snap.tries!=null?snap.tries+' tries, ':'')+
       sc(snap.first)+" <span class='hint'>→</span> "+sc(snap.last)+since+
     "</div>"+
     (snap.mv?"<div style='margin-top:6px'><span class='wsmv'><i>/"+E(snap.mv.p)+"/</i> <u>"+
        snap.mv.was+"</u> → <b style='color:"+col(snap.mv.now)+"'>"+snap.mv.now+"</b></span></div>":"");
   if(s.cue) h+="<p class='wscue'>“"+para(s.cue)+"”</p>";
   if(s.found) h+="<p class='wsq'><b>What was going wrong.</b> "+para(s.found)+"</p>";
   if(s.fix) h+="<p class='wsq'><b>What I changed.</b> "+para(s.fix)+"</p>";
   return h+"</div>";
 }

 // ---- render --------------------------------------------------------------
 function render(){
   var el=body(); if(!el) return;
   var S=all(), min=minTries();
   var sc_=st().get('ec_scores',{})||{};
   // Every word with an attempt, plus every word with a story. The second half
   // matters: a story written for a word you have never recorded would
   // otherwise save fine and then be invisible, which reads as data loss.
   var keys={};
   Object.keys(sc_).forEach(function(k){
     if(k.indexOf('word:')===0 && (sc_[k]||[]).length) keys[k.slice(5).toLowerCase()]=k.slice(5); });
   Object.keys(S).forEach(function(k){ if(!keys[k]) keys[k]=(S[k].w||k); });
   var stats=Object.keys(keys).map(function(k){ return stat(keys[k]); });
   var written=[], cand=[];
   stats.forEach(function(o){
     if(S[o.word.toLowerCase()]) written.push(o);
     else if(o.tries>=min) cand.push(o); });
   cand.sort(function(a,b){ return SORT==='gain' ? ((b.gain||0)-(a.gain||0))||(b.tries-a.tries)
                                                 : (b.tries-a.tries)||((b.gain||0)-(a.gain||0)); });
   written.sort(function(a,b){
     var x=S[a.word.toLowerCase()], y=S[b.word.toLowerCase()];
     var dx=done(x), dy=done(y); if(dx!==dy) return dx?1:-1;   // drafts first
     return (y.u||y.d||'')<(x.u||x.d||'') ? -1 : 1; });
   var drafts=written.filter(function(o){ return !done(S[o.word.toLowerCase()]); }).length;

   var h="";
   if(MSG){ h+="<p class='card' style='border-left:3px solid var(--accent);margin-bottom:14px'>"+MSG+"</p>"; MSG=''; }
   h+="<div class='card' style='display:flex;gap:10px;align-items:center;flex-wrap:wrap'>"+
     "<span>Worth a story: at least <select onchange='WS.setMin(this.value)' "+
       "style='background:var(--panel);color:var(--ink);border:1px solid var(--line);"+
       "border-radius:7px;padding:3px 6px'>"+
       [3,5,10,15,20,30].map(function(n){
         return "<option value='"+n+"'"+(n===min?" selected":"")+">"+n+"</option>"; }).join('')+
       "</select> tries</span>"+
     "<span class='hint'>"+cand.length+" waiting · "+written.length+" written"+
       (drafts?" · "+drafts+" draft"+(drafts>1?'s':''):'')+"</span>"+
     "<span style='flex:1'></span>"+
     "<button class='btn small"+(SORT==='tries'?' active':'')+"' onclick=\"WS.sort('tries')\">most said</button>"+
     "<button class='btn small"+(SORT==='gain'?' active':'')+"' onclick=\"WS.sort('gain')\">most improved</button>"+
     "</div>";

   if(EDIT){
     var eo=stat(EDIT); eo.word=(S[EDIT]&&S[EDIT].w)||EDIT;
     h+=form(eo);
   }

   h+="<h2 class='plain'>Worth a story</h2>";
   if(!cand.length){
     h+="<p class='hint'>Nothing over "+min+" tries without a story. Lower the bar, or drill a word "+
       "in <b>Practice single word</b> and come back.</p>";
   } else {
     var show=SHOWALL?cand:cand.slice(0,6);
     h+=show.map(candidate).join('');
     if(cand.length>show.length)
       h+="<p><button class='btn small' onclick='WS.showAll()'>Show the other "+
         (cand.length-show.length)+"</button></p>";
     else if(SHOWALL&&cand.length>6)
       h+="<p><button class='btn small' onclick='WS.showAll()'>Show fewer</button></p>";
   }

   h+="<div class='card' style='display:flex;gap:8px;align-items:center;flex-wrap:wrap'>"+
     "<b>Any other word</b>"+
     "<input id='ws-pick' list='ws-words' placeholder='a word you have drilled' "+
       "style='flex:1;min-width:170px;background:var(--panel);color:var(--ink);"+
       "border:1px solid var(--line);border-radius:8px;padding:6px 10px'>"+
     "<datalist id='ws-words'>"+
       stats.filter(function(o){ return o.tries>0; })
         .sort(function(a,b){ return b.tries-a.tries; }).slice(0,300)
         .map(function(o){ return "<option value=\""+E(o.word)+"\">"; }).join('')+
     "</datalist>"+
     "<button class='btn small' onclick='WS.pick()'>Write one</button></div>";

   h+="<h2 class='plain'>Your stories</h2>";
   h+= written.length
     ? written.map(function(o){ return story(o,S[o.word.toLowerCase()]); }).join('')
     : "<p class='hint'>None yet. Pick a word above — the numbers are already filled in, "+
       "you write what changed.</p>";
   el.innerHTML=h;
 }

 window.WS={
   setMin:function(v){ st().set('ws_min',parseInt(v,10)||5); SHOWALL=false; render(); },
   sort:function(k){ SORT=k; render(); },
   showAll:function(){ SHOWALL=!SHOWALL; render(); },
   write:function(w){ EDIT=decodeURIComponent(w).toLowerCase(); render();
     var f=document.getElementById('ws-form');
     if(f){ f.scrollIntoView({block:'center'}); var a=document.getElementById('ws-found'); if(a)a.focus(); } },
   pick:function(){ var i=document.getElementById('ws-pick'); var v=((i&&i.value)||'').trim();
     if(!v) return; window.WS.write(encodeURIComponent(v)); },
   cancel:function(){ EDIT=null; render(); },
   fillNumbers:function(){ if(!EDIT) return;
     var t=document.getElementById('ws-found'); if(!t) return;
     var s=numbers(stat(EDIT)), v=t.value||'';
     if(v.indexOf(s)>=0) return;                      // already there
     t.value=(v.trim()?v.replace(/\s*$/,'')+'\n':'')+s; t.focus(); },
   save:function(){
     var w=EDIT; if(!w) return;
     function val(id){ var e=document.getElementById(id); return e?(e.value||'').trim():''; }
     var f=val('ws-found'), x=val('ws-fix'), c=val('ws-cue');
     if(!f&&!x&&!c){ EDIT=null; MSG='Nothing written, so nothing saved.'; render(); return; }
     var o=stat(w);
     // update() rather than set(): this store is server-backed and a tab that
     // has been open a while must not post an old set of stories over one
     // written on the phone since.
     st().update('ec_wordstories',{},function(m){
       m=Object.assign({},m||{});
       var prev=m[w]||{};
       m[w]={w:w, found:f, fix:x, cue:c,
             // The snapshot is frozen at the FIRST save on purpose: it is where
             // the word stood when you understood it, and the card reads it
             // against today's numbers to show what has happened since. Editing
             // the words later must not quietly move that line.
             snap:prev.snap||snapOf(o),
             d:prev.d||st().today(), u:st().today()};
       return m; });
     var okNow=!!(f&&x&&c);
     EDIT=null;
     MSG=okNow ? ('Saved the story for <b>'+E(w)+'</b>.')
               : ('Kept <b>'+E(w)+'</b> as a draft — it needs all three answers to count as written.');
     render();
   },
   del:function(w){ w=decodeURIComponent(w).toLowerCase();
     if(!window.confirm('Delete the story for “'+w+'”? The scores and attempts stay.')) return;
     st().update('ec_wordstories',{},function(m){
       m=Object.assign({},m||{}); delete m[w]; return m; });
     EDIT=null; MSG='Deleted the story for <b>'+E(w)+'</b>. Its attempts are untouched.'; render(); },
   say:function(w){ w=decodeURIComponent(w).toLowerCase();
     var s=all()[w]; if(!s) return; st().stopSpeak(); st().speak(narr(stat(w),s),0.95); },
   practice:function(w){ w=decodeURIComponent(w);
     if(!st().practiceAllowed(w)){ alert('This word is excluded from practice.'); return; }
     var lw=w.toLowerCase();
     // It has attempts, so the practice table already lists it -- unless it was
     // removed from there once. Lift it back out rather than sending him to a
     // panel the word is not on.
     st().update('pw_hidden',[],function(h){
       return (h||[]).filter(function(x){ return (''+x).toLowerCase()!==lw; }); });
     var a=document.querySelector("a[data-panel=practice]"); if(a) a.click();
     window.scrollTo(0,0);
     // A word with a story written about it is usually a word you have since
     // beaten, and Hide mastered is on by default -- so the jump can land on a
     // table the word is deliberately not in. Say which word you came for, and
     // say where it went, rather than either flipping his filter for him or
     // letting him hunt down a row that is not there.
     var s=document.getElementById('pw-status');
     if(s) s.innerHTML=mastered(lw)&&st().get('pw_hidemastered',false)
       ? ('\u201c'+E(w)+'\u201d counts as mastered, so it is hidden in this table \u2014 '+
          'untick <b>Hide mastered</b> to record it again.')
       : ('From Word stories: <b>'+E(w)+'</b>. Record it and the story keeps score.'); }
 };
 window.addEventListener('load',function(){ if(document.getElementById('ws-body')) render(); });
})();
"""


def _wordstory_panel():
    """The write-up beside the drill: one short piece per word you have fought.

    Everything it reads is already in the store -- ec_scores carries every
    attempt, and since Azure started returning per-phoneme breakdowns it also
    carries which sound moved -- so the panel fills in the numbers and asks
    only for the part no log can hold: what you changed.
    """
    return ("<section id='wordstory' class='tabpanel hidden'>"
            "<h1>Word stories</h1>"
            "<p class='sub'>The words you have said the most times, and what actually fixed "
            "them. Three questions per word — what was going wrong, what you changed, and the "
            "one line to remember it by. The tries, the dates and the per-sound scores are "
            "filled in for you.</p>"
            "<div id='ws-body'></div></section>"
            "<script>%s</script>" % _WORDSTORY_JS)


def _h_attr(s):
    import html as _h
    return _h.escape(str(s), quote=True)


def _page(active="summary", msg=""):
    items, history = _load_items_and_history()
    _sum_cls = " class='active'" if active == "summary" else ""
    extra_nav = ("<a data-panel='settings'>⚙️ Setting Panel</a>"
                 "<a data-panel='summary'%s>📈 Summary &amp; progress</a>"
                 "<a data-panel='newrec'>➕ New Speaking Analysis</a>"
                 % _sum_cls)
    # These two belong to the daily loop, not to the setup links they used to
    # sit beside: you look at Speaking vocabulary, you drill what is weak, and
    # then you write down what fixed it. Kept in that order, directly under it.
    nav_after = {"vocabspeak":
                 "<a data-panel='practice'>🎯 Practice single word</a>"
                 "<a data-panel='wordstory'>📓 Word stories"
                 "<small>what fixed each one</small></a>"}
    extra_panels = (_settings_panel(msg, active) + _form_panel(msg, active)
                    + _practice_panel(items) + _wordstory_panel())
    return ec.generate_dashboard_html(
        items, history, extra_nav=extra_nav, nav_after=nav_after,
        extra_panels=extra_panels, active=active)


@app.route("/")
def index():
    return _page(active=request.args.get("p", "summary"),
                 msg=request.args.get("msg", ""))


@app.route("/VideoAudioFiles/<path:p>")
def media(p):
    from flask import send_from_directory
    return send_from_directory(LIBRARY, p)


IJOBS = {}   # listening-import jobs: id -> {log, done, error}
IMPORT_SOURCES = ("tatoeba",)   # only sources that need no extra arguments


def _run_import(job, source, count):
    """Shell out to listening_import.py and stream its output into the job log.

    Fixed argv with a validated source and an integer count — nothing from the
    request is ever interpolated into a shell string.
    """
    import subprocess
    cmd = [sys.executable, os.path.join(HERE, "listening_import.py"),
           source, "--count", str(count)]
    try:
        p = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            line = line.rstrip()
            if line:
                IJOBS[job]["log"].append(line)
                del IJOBS[job]["log"][:-40]
        p.wait()
        if p.returncode != 0:
            IJOBS[job]["error"] = "importer exited with code %d" % p.returncode
    except Exception as e:
        IJOBS[job]["error"] = str(e)[:200]
    finally:
        IJOBS[job]["done"] = True


@app.route("/import_listening", methods=["POST"])
def import_listening():
    from flask import jsonify
    source = (request.form.get("source") or "tatoeba").strip().lower()
    if source not in IMPORT_SOURCES:
        return jsonify(error="Only %s can be imported from the panel; the other "
                             "sources need a --dir on the command line."
                             % ", ".join(IMPORT_SOURCES))
    try:
        count = max(1, min(1000, int(request.form.get("count", "200"))))
    except (TypeError, ValueError):
        count = 200
    job = uuid.uuid4().hex[:8]
    IJOBS[job] = {"log": [], "done": False, "error": None}
    threading.Thread(target=_run_import, args=(job, source, count),
                     daemon=True).start()
    return jsonify(job=job)


@app.route("/import_progress/<job>")
def import_progress(job):
    from flask import jsonify
    j = IJOBS.get(job)
    if not j:
        return jsonify(error="unknown job", done=True, log=[])
    return jsonify(log=j["log"], done=j["done"], error=j["error"])


@app.route("/backup", methods=["GET", "POST"])
def backup():
    """Send a zip of the project — source, data and notes, no media.

    Built in memory and streamed as a download, so the backup lands somewhere
    other than the folder it is backing up. Scores/schedules/error logs live in
    progress.json now (server-side, next to history.json), so they're already
    picked up by _backup_members() like any other project file — nothing to
    collect from the browser.
    """
    from flask import Response
    data, name, count = ec.build_project_backup()
    return Response(data, mimetype="application/zip", headers={
        "Content-Disposition": 'attachment; filename="%s"' % name,
        "Content-Length": str(len(data)),
        "X-Backup-Name": name,
        "X-Backup-Files": str(count),
    })


@app.route("/listening/<path:p>")
def listening_media(p):
    """Serve the imported listening clips."""
    from flask import send_from_directory
    return send_from_directory(ec.listening_dir(), p)


@app.route("/dictation", methods=["POST"])
def dictation():
    """Grade a dictation attempt against the clip's reference transcript.

    The reference stays server-side and is looked up by clip id, so the answer
    can't be read out of the page before you've attempted it.
    """
    from flask import jsonify
    cid = (request.form.get("id") or "").strip()
    typed = (request.form.get("typed") or "").strip()
    if not cid or not typed:
        return jsonify(error="missing clip id or text")
    clip = next((c for c in ec.load_listening_library() if c["id"] == cid), None)
    if not clip:
        return jsonify(error="unknown clip — re-run the importer and reload the page")
    # Transcription: a word you typed that was never said is wrong, not free.
    res = ec.dictation_check(clip["text"], typed, strict=True)
    res["text"] = clip["text"]
    return jsonify(res)


@app.route("/dictation_word", methods=["POST"])
def dictation_word():
    """Grade a dictation attempt against one field of a review card.

    Surrounding vocabulary arrives through the eyes — a photo caption, a line
    of an essay — so that deck has only ever tested the half you already had.
    The Review card can now play a part instead of printing it, and this is
    what grades what you type back. Same aligner as the clip panel, because
    transcribing a recording and transcribing a flashcard are the same
    comparison: case and punctuation ignored, everything else strict.

    `part` is the headword or the example sentence, which are two different
    listening problems — a phrase in isolation, then the same words inside
    connected speech — so they are scored as two attempts rather than one.

    The reference is looked up in `lex_items` rather than read off the form,
    so you are graded against the string the card is actually about instead of
    whatever the page happened to be holding. That is not secrecy: the store is
    hydrated into the page, so keeping the word off the screen until you have
    typed it is a discipline the card keeps, not something the server enforces.
    """
    from flask import jsonify
    wid = (request.form.get("id") or "").strip()
    part = (request.form.get("part") or "").strip()
    typed = (request.form.get("typed") or "").strip()
    if part not in ("headword", "example"):
        return jsonify(error="unknown part")
    if not wid or not typed:
        return jsonify(error="missing word id or text")
    deck = load_progress().get("lex_items") or []
    it = next((x for x in deck
               if isinstance(x, dict) and x.get("id") == wid), None)
    if it is None:
        return jsonify(error="that word is no longer in the deck — reload the page")
    ref = str(it.get(part) or "").strip()
    if not ref:
        return jsonify(error="this card has no %s to dictate" %
                             ("example sentence" if part == "example" else "headword"))
    res = ec.dictation_check(ref, typed, strict=True)
    res["text"] = ref
    return jsonify(res)


@app.route("/tts")
def tts():
    """Server-side text-to-speech, so playback doesn't depend on the browser's
    flaky Web Speech engine.

    Three tiers, each falling through to the next: an Azure neural voice
    (cached on disk, so a replay costs nothing and starts instantly), then
    macOS `say`, then a 404 that sends the browser to Web Speech. The fall-
    through is the point — a Listen button that does nothing is worse than one
    that sounds dated, so no failure here is allowed to be fatal.
    """
    from flask import Response
    import shutil, subprocess, tempfile
    text = (request.args.get("text") or "").strip()[:2000]
    try:
        rate = max(80, min(300, int(request.args.get("r", "175"))))
    except Exception:
        rate = 175

    # `v` is for the Setting Panel's preview buttons, which have to be able to
    # audition a voice without saving it. "-" means "the system voice", because
    # an empty query param is indistinguishable from an absent one and absent
    # has to keep meaning "whatever is configured".
    voice = (request.args.get("v") or "").strip()
    if voice == "-":
        voice = ""
    elif not voice:
        voice = str(load_config().get("tts_voice", ec.DEFAULT_TTS_VOICE) or "")
    if not ec.tts_voice_ok(voice):
        voice = ec.DEFAULT_TTS_VOICE

    if text and voice:
        # The client sends words-per-minute, which is what `say` takes. SSML
        # wants a percentage off the voice's own natural pace, and 175 is the
        # neutral the client multiplies against — so the app's usual 0.95
        # arrives as 166 and leaves as -5%.
        pct = max(-50, min(100, int(round((rate / 175.0 - 1) * 100))))
        try:
            data = ec.azure_tts(text, voice, pct, library=LIBRARY)
            # Immutable by construction: the URL carries the text, the voice
            # and the rate, so the same URL can only ever mean the same audio.
            return Response(data, mimetype="audio/mpeg",
                            headers={"Cache-Control": "public, max-age=31536000, immutable"})
        except Exception as e:
            app.logger.info("azure tts unavailable, falling back to say: %s", e)

    say = shutil.which("say")
    if not text or not say:
        return ("", 404)  # browser will fall back to Web Speech
    out = os.path.join(tempfile.gettempdir(), "tts_" + uuid.uuid4().hex[:8] + ".wav")
    try:
        subprocess.run([say, "-o", out, "--file-format=WAVE",
                        "--data-format=LEI16@22050", "-r", str(rate), text],
                       check=True, timeout=25,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with open(out, "rb") as f:
            data = f.read()
        return Response(data, mimetype="audio/wav")
    except Exception:
        return ("", 500)
    finally:
        try:
            os.remove(out)
        except Exception:
            pass


@app.route("/ipa")
def ipa_lookup():
    from flask import jsonify
    words = (request.args.get("words") or "").split(",")
    out = {}
    for w in words:
        w = w.strip()
        if w:
            out[w.lower()] = word_ipa(w)
    return jsonify(out)


# Words whose Azure lexicon entry is wrong, mapped to a homophone Azure spells
# correctly ({"tied": "tide"}). Discovered on first use and remembered, so the
# extra verification call is paid once per word rather than on every attempt.
_ALIAS_PATH = os.path.join(LIBRARY, "azure_aliases.json")
_alias_lock = threading.Lock()


def _alias_for(word):
    try:
        with open(_ALIAS_PATH, encoding="utf-8") as f:
            return (json.load(f) or {}).get((word or "").lower(), "")
    except Exception:
        return ""


def _remember_alias(word, alias):
    try:
        with _alias_lock:
            try:
                with open(_ALIAS_PATH, encoding="utf-8") as f:
                    data = json.load(f) or {}
            except Exception:
                data = {}
            data[(word or "").lower()] = alias
            os.makedirs(os.path.dirname(_ALIAS_PATH), exist_ok=True)
            tmp = _ALIAS_PATH + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=1)
            os.replace(tmp, _ALIAS_PATH)
    except Exception:
        pass


def _practice_audio_path(word):
    """One private, replaceable clip per word; spelling never becomes a path."""
    import hashlib
    token = hashlib.sha256(word.strip().lower().encode("utf-8")).hexdigest()
    return os.path.join(LIBRARY, "practice_audio", token + ".wav")


def _save_practice_audio(word, source):
    """Keep a playable WAV atomically, without discarding the previous good clip."""
    import shutil
    import tempfile
    import wave
    wav = ec._to_wav_16k_mono(source)
    staging = None
    try:
        with wave.open(wav, "rb") as clip:
            if clip.getnframes() == 0:
                raise ValueError("No audio frames")
        target = _practice_audio_path(word)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        # Stage on the same filesystem so replace is atomic even if /tmp isn't.
        with tempfile.NamedTemporaryFile(dir=os.path.dirname(target), suffix=".tmp",
                                         delete=False) as f:
            staging = f.name
        shutil.copyfile(wav, staging)
        import hashlib
        with open(staging, "rb") as saved:
            fingerprint = hashlib.sha256(saved.read()).hexdigest()
        os.replace(staging, target)
        return fingerprint
    finally:
        for path in (wav, staging):
            if path and os.path.exists(path):
                os.remove(path)


@app.route("/practice_audio")
def practice_audio():
    """Replay the latest word attempt. Protected by the normal login gate."""
    from flask import jsonify, send_file
    word = (request.args.get("word") or "").strip()
    if not word:
        return jsonify(error="missing word"), 400
    path = _practice_audio_path(word)
    if not os.path.isfile(path):
        return jsonify(error="No saved recording for this word yet."), 404
    response = send_file(path, mimetype="audio/wav", conditional=True)
    response.headers["Cache-Control"] = "private, no-store"
    return response


@app.route("/practice_reference")
def practice_reference():
    """An actual Microsoft reference; analysis must never use a silent fallback."""
    from flask import Response, jsonify
    word = (request.args.get("word") or "").strip()
    if not word or len(word) > 200:
        return jsonify(error="Enter a word or short phrase (up to 200 characters)."), 400
    voice = str(load_config().get("tts_voice", ec.DEFAULT_TTS_VOICE) or "")
    if not voice or not ec.tts_voice_ok(voice):
        voice = ec.DEFAULT_TTS_VOICE
    try:
        # Matches SkillStore.speak(word, 0.95), the word's normal Listen button.
        data = ec.azure_tts(word, voice, -5, library=LIBRARY)
    except Exception:
        return jsonify(error="Microsoft reference unavailable. Check your Azure speech "
                             "settings and connection, then retry."), 503
    return Response(data, mimetype="audio/mpeg", headers={
        "Cache-Control": "private, no-store",
        "X-Speech-Voice": voice,
    })


@app.route("/practice", methods=["POST"])
def practice():
    """Score a short re-recording of a single word against itself (Azure)."""
    from flask import jsonify
    import tempfile
    word = (request.form.get("word") or "").strip()
    f = request.files.get("audio")
    if not word or not f:
        return jsonify(error="missing word or audio")
    cfg = load_config()
    key = os.environ.get("AZURE_SPEECH_KEY") or cfg.get("azure_key", "")
    region = os.environ.get("AZURE_SPEECH_REGION") or cfg.get("azure_region", "eastus")
    if key:
        os.environ["AZURE_SPEECH_KEY"] = key
        os.environ["AZURE_SPEECH_REGION"] = region
    # Asked of english_coach rather than of `key`, because a backup resource
    # alone is enough to score with and this is the only gate in front of it.
    if not ec.azure_accounts():
        return jsonify(error="No Azure key set — run an analysis once to save it.")
    tmp = os.path.join(tempfile.gettempdir(), "practice_" + uuid.uuid4().hex + ".webm")
    f.save(tmp)
    if os.path.getsize(tmp) < 1200:
        try:
            os.remove(tmp)
        except OSError:
            pass
        return jsonify(error="The recording was empty or too short — hold the button, "
                             "say the word clearly, then Stop.")
    try:
        # Keep the actual attempt even if Azure refuses to score it. A failed
        # save must not prevent scoring or replace the previous playable clip.
        audio_warning = ""
        audio_digest = None
        try:
            audio_digest = _save_practice_audio(word, tmp)
        except Exception:
            audio_warning = "Your recording could not be saved for playback. Try recording again."

        def assess(ref):
            # Single-word drill: prosody/fluency are meaningless for one word and
            # only drag the number down, so skip prosody and grade on Accuracy —
            # the phoneme-level quality that actually reflects the pronunciation.
            # Miscue OFF too, or homophones (tied/tide, dyed/died) get docked for a
            # spelling mismatch the recogniser invents even when the sound is right.
            return ec.azure_pronunciation(tmp, ref, enable_prosody=False,
                                          enable_miscue=False, locale="en-US",
                                          usage_kind="practice")

        def expected(az):
            ws = az.get("words") or []
            return ws[0].get("phones") or [] if ws else []

        def scored(az):
            a = az.get("accuracy")
            return a if a is not None else az.get("pron_score")

        SUSPECT_BELOW = 85          # a good score is already right; leave it alone

        alias, note = _alias_for(word), ""
        az = assess(alias or word)
        if alias:
            note = ("Scored as “%s” — Azure's dictionary has the wrong vowel for "
                    "the spelling “%s”. Same sound, honest score." % (alias, word))
        elif (scored(az) is not None and scored(az) < SUSPECT_BELOW
                and ec.azure_lexicon_disagrees(word, expected(az))):
            # A low score AND a target that matches no reading of the word. Either
            # Azure's dictionary is wrong or the attempt was, and re-scoring
            # against a homophone Azure does know tells us which: if the same
            # audio suddenly scores well, the dictionary was at fault.
            #
            # Gating on a low score matters. Where Azure holds several readings it
            # returns whichever fits the audio, so an unconditional check would
            # flag a perfectly good "live" /lɪv/ (CMUdict lists /laɪv/ first) and
            # replace a 100 with a re-score against the wrong vowel.
            alt = ec.cmu_homophone(word)
            alt_az = assess(alt) if alt else None
            if (alt_az and not ec.azure_lexicon_disagrees(word, expected(alt_az))
                    and scored(alt_az) is not None and scored(alt_az) > scored(az)):
                az, alias = alt_az, alt
                _remember_alias(word, alt)
                note = ("Scored as “%s” — Azure's dictionary has the wrong vowel for "
                        "the spelling “%s”. Same sound, honest score." % (alt, word))
            else:
                note = ("⚠️ Azure graded this against /%s/, but “%s” is /%s/ — the "
                        "score may say more about its dictionary than your "
                        "pronunciation." % (" ".join(expected(az)), word,
                                            " ".join(ec.cmu_arpabet(word))))
        score = scored(az)
        acc = az.get("accuracy")
        if score is None:
            # Nothing to grade. Two very different causes look identical here,
            # and telling them apart is the whole point: Azure refusing the
            # request (expired key, exhausted free tier, a tier change still
            # propagating) is not something the user can fix by re-recording,
            # and sending them to check their microphone for it wastes their
            # time. Only claim the recording is at fault when Azure said so.
            fault = az.get("azure_fault")
            if fault:
                bits = [b for b in (fault.get("code"), fault.get("detail")) if b]
                return jsonify(error="Azure refused the request — this is a service or "
                                     "subscription problem, not your recording. %s"
                                     % (" ".join(bits) or fault.get("reason", ""))[:180])
            return jsonify(error="Azure couldn't score that recording — it may be "
                                 "silent, cut off, or a different word. Try again.")
        # The per-phoneme scores — the only part of a single-word drill that is
        # actionable. "red" is three sounds, so one of them at 45 costs the word
        # ~18 points, and the word score on its own cannot say which one; over a
        # long drill that is the difference between "low again" and a target.
        # Azure returns -1 for a phoneme it declined to score, never 0, and the
        # browser prints those as "—" rather than as a failure.
        w0 = (az.get("words") or [{}])[0]
        pho, pac = w0.get("phones") or [], w0.get("pacc") or []
        breakdown = ([{"p": ec.phone_ipa(p), "s": s} for p, s in zip(pho, pac)]
                     if len(pho) == len(pac) else [])
        if audio_digest:
            try:
                from practice_comparison import cache_assessment
                cache_assessment(LIBRARY, word, alias or word, audio_digest, az, note)
            except Exception:
                pass  # Scoring and saved audio remain available if caching fails.
        return jsonify(score=score, accuracy=acc, pron=az.get("pron_score"),
                       note=note, alias=alias or "", phones=breakdown,
                       audio_warning=audio_warning,
                       words=[{"w": w["word"], "a": w["accuracy"], "e": w["error"]}
                              for w in az.get("words", [])])
    except Exception as e:
        msg = str(e)
        low = msg.lower()
        if "end of file" in low or "invalid data" in low or "541478725" in msg:
            msg = ("Couldn't read the recording — it looks empty or cut off. "
                   "Hold the button, speak for about a second, then Stop.")
        return jsonify(error=msg[:200])
    finally:
        try:
            os.remove(tmp)
        except Exception:
            pass


@app.route("/practice_compare", methods=["POST"])
def practice_compare():
    """Locate sounds in the exact two clips the browser has decoded."""
    from flask import jsonify
    from practice_comparison import analyze_pair, digest
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify(error="Choose a word and a Microsoft reference voice."), 400
    word = str(payload.get("word") or "").strip()
    voice = str(payload.get("voice") or "")
    if not word or len(word) > 200 or not voice or not ec.tts_voice_ok(voice):
        return jsonify(error="Choose a word and a Microsoft reference voice."), 400
    try:
        with open(_practice_audio_path(word), "rb") as f:
            own = f.read()
    except OSError:
        return jsonify(error="No saved recording yet. Record the word, then retry."), 404
    try:
        standard = ec.azure_tts(word, voice, -5, library=LIBRARY)
        if (payload.get("own_sha256") != digest(own)
                or payload.get("reference_sha256") != digest(standard)):
            return jsonify(error="The recording or reference changed. Click Retry to load the latest audio."), 409
        result = analyze_pair(LIBRARY, word, _alias_for(word) or word, own, standard)
        result["target_warning"] = (
            "Azure used a dictionary correction for this word. Check the IPA targets before comparing."
            if _alias_for(word) else "")
        response = jsonify(result)
        response.headers["Cache-Control"] = "private, no-store"
        return response
    except ValueError as e:
        return jsonify(error=str(e)), 422
    except Exception:
        return jsonify(error="Sound-by-sound analysis unavailable. Check Azure speech settings and retry. "
                             "The audio charts are still available."), 503


@app.route("/vocab_photo", methods=["POST"])
def vocab_photo():
    """Turn an uploaded photo into candidate vocabulary items (vision LLM).

    ec.vision_vocab_from_image() picks Kimi if a key is set, else Anthropic —
    both keys are passed through here so it can choose. The browser already
    downscales the image to a JPEG before this runs (see the vocab panel's
    downscaleImage), so the size guard here is just a backstop.
    """
    from flask import jsonify
    f = request.files.get("image")
    if not f:
        return jsonify(error="No image received.")
    data = f.read()
    if not data:
        return jsonify(error="The image was empty.")
    if len(data) > 6 * 1024 * 1024:
        return jsonify(error="Image is too large (max 6MB).")
    cfg = load_config()
    kimi_key = os.environ.get("KIMI_API_KEY") or cfg.get("kimi_key", "")
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY") or cfg.get("anthropic_key", "")
    if not (kimi_key or anthropic_key):
        return jsonify(error="No Kimi or Anthropic key set — photo capture needs "
                             "a vision-capable model (DeepSeek's API is "
                             "text-only). Add one in Settings.")
    if kimi_key:
        os.environ["KIMI_API_KEY"] = kimi_key
    if anthropic_key:
        os.environ["ANTHROPIC_API_KEY"] = anthropic_key
    try:
        out = ec.vision_vocab_from_image(data, mime_type=f.mimetype or "image/jpeg")
        return jsonify(items=out["items"], description=out["description"])
    except Exception as e:
        return jsonify(error=str(e)[:300])


def _stem_of(filename):
    return os.path.splitext(safe_name(filename))[0]


@app.route("/lookup")
def lookup():
    """Does this recording already have a saved transcript on disk?"""
    from flask import jsonify
    stem = _stem_of(request.args.get("name", ""))
    if not stem:
        return jsonify(transcript="")
    d = rec_dir(stem, create=False, folder=request.args.get("folder", ""))
    txt = os.path.join(d, stem + ".txt")
    transcript = ""
    if os.path.exists(txt):
        try:
            with open(txt, encoding="utf-8") as f:
                transcript = f.read()
        except Exception:
            transcript = ""
    return jsonify(transcript=transcript)


TJOBS = {}  # transcription jobs: id -> {status, t, done, text, error}


def _run_transcribe(job, audio_path, d, stem, model_name="base", language=None):
    def prog(m):
        TJOBS[job]["status"] = m
        TJOBS[job]["t"] = time.time()
    try:
        text, _w, _dur = ec.transcribe(audio_path, language=language,
                                       model_name=model_name, progress=prog)
        with open(os.path.join(d, stem + ".txt"), "w", encoding="utf-8") as t:
            t.write(text)
        # words Whisper was unsure about — the user should double-check these
        uncertain, seen = [], set()
        for w in _w or []:
            tok = (w.get("w", "") or "").strip().strip(".,!?;:\"'“”‘’()").strip()
            if not tok:
                continue
            if w.get("prob", 1) < 0.55 and tok.lower() not in seen:
                seen.add(tok.lower())
                uncertain.append(tok)
        TJOBS[job]["uncertain"] = uncertain[:12]
        TJOBS[job]["text"] = text
        TJOBS[job]["done"] = True
    except Exception:
        tb = traceback.format_exc()
        print(tb)
        TJOBS[job]["error"] = str(tb).splitlines()[-1][:300]
        TJOBS[job]["done"] = True


@app.route("/transcribe", methods=["POST"])
def transcribe():
    from flask import jsonify
    f = request.files.get("audio")
    if not f or not f.filename:
        return jsonify(error="no audio file")
    name = safe_name(f.filename)
    stem = os.path.splitext(name)[0]
    d = rec_dir(stem, folder=request.form.get("save_folder", ""))
    audio_path = os.path.join(d, name)
    try:
        f.save(audio_path)
    except PermissionError:
        if not os.path.exists(audio_path):
            raise
    model_name = request.form.get("model", "base")
    if model_name not in ("base", "small", "medium", "large-v3", "large-v2"):
        model_name = "base"
    lang = (request.form.get("lang", "") or "").strip() or None   # None = auto-detect
    if lang not in (None, "en", "zh"):
        lang = None
    job = uuid.uuid4().hex[:8]
    TJOBS[job] = {"status": "Starting…", "t": time.time(), "done": False,
                  "text": None, "error": None}
    threading.Thread(target=_run_transcribe,
                     args=(job, audio_path, d, stem, model_name, lang),
                     daemon=True).start()
    return jsonify(job=job)


@app.route("/tprogress/<job>")
def tprogress(job):
    from flask import jsonify
    j = TJOBS.get(job)
    if not j:
        return jsonify(error="unknown job", done=True)
    return jsonify(status=j.get("status", ""), done=j.get("done", False),
                   text=j.get("text"), error=j.get("error"),
                   uncertain=j.get("uncertain"),
                   since=round(time.time() - j.get("t", time.time()), 1))


def _error_page(title, detail):
    """A readable error page instead of a bare 500, with the traceback to copy."""
    import html as _h
    return ("<!doctype html><meta charset='utf-8'>"
            "<body style='font:15px/1.6 -apple-system,Segoe UI,Arial;max-width:820px;"
            "margin:40px auto;padding:0 20px;color:#1a1f36'>"
            "<h2 style='color:#b91c1c'>%s</h2>"
            "<pre style='background:#f4f5f8;padding:14px;border-radius:8px;"
            "white-space:pre-wrap;overflow:auto'>%s</pre>"
            "<p><a href='/?p=newrec'>&larr; Back to the form</a></p></body>"
            % (_h.escape(title), _h.escape(detail)), 200)


def _run_job(job, audio_path, d, stem, transcript, do_azure, do_llm, strictness):
    """Background worker: does the slow analysis and updates JOBS[job]."""
    def prog(m):
        now = time.time()
        j = JOBS[job]
        j["status"] = m
        j["t"] = now
        log = j.setdefault("log", [])
        if not log or log[-1]["m"] != m:          # skip exact repeats
            log.append({"s": round(now - j.get("t0", now), 1), "m": m})
            if len(log) > 40:
                del log[0:len(log) - 40]
    try:
        data = ec.analyze_recording(
            audio_path, reference_text=transcript or None, do_llm=do_llm,
            do_azure=do_azure, strictness=strictness, progress=prog)
        data.setdefault("title", stem)
        prog("Saving results…")
        with open(os.path.join(d, stem + ".result.json"), "w", encoding="utf-8") as r:
            json.dump(data, r, ensure_ascii=False, indent=2)
        if data.get("polished"):
            with open(os.path.join(d, stem + ".polished.txt"), "w", encoding="utf-8") as p:
                p.write(data["polished"])
        ec.log_session(data, os.path.join(LIBRARY, "history.json"))
        prog("Building dashboard…")
        with open(os.path.join(HERE, "dashboard.html"), "w", encoding="utf-8") as h:
            h.write(ec.build_dashboard_for_dir(LIBRARY))
        prog("Done ✓")
        JOBS[job]["status"] = "Done"
        JOBS[job]["done"] = True
    except Exception:
        tb = traceback.format_exc()
        print(tb)
        JOBS[job]["error"] = tb
        JOBS[job]["done"] = True


@app.route("/progress/<job>")
def progress(job):
    from flask import jsonify
    j = JOBS.get(job)
    if not j:
        return jsonify(error="unknown job", done=True)
    return jsonify(status=j.get("status", ""), done=j.get("done", False),
                   error=j.get("error"), log=j.get("log", []),
                   since=round(time.time() - j.get("t", time.time()), 1))


@app.route("/delete_session", methods=["POST"])
def delete_session():
    """Remove one entry (by index) from history.json and rebuild the dashboard.
    Keeps the audio file and analysis on disk — this only clears the progress row."""
    from flask import jsonify
    try:
        i = int((request.get_json(silent=True) or {}).get("i"))
    except (TypeError, ValueError):
        return jsonify(ok=False, error="bad index")
    hp = os.path.join(LIBRARY, "history.json")
    try:
        with open(hp, encoding="utf-8") as f:
            hist = json.load(f)
    except Exception:
        return jsonify(ok=False, error="no history file")
    if not (0 <= i < len(hist)):
        return jsonify(ok=False, error="index out of range")
    hist.pop(i)
    try:
        with open(hp, "w", encoding="utf-8") as f:
            json.dump(hist, f, indent=2, ensure_ascii=False)
        with open(os.path.join(HERE, "dashboard.html"), "w", encoding="utf-8") as h:
            h.write(ec.build_dashboard_for_dir(LIBRARY))
    except Exception as e:
        return jsonify(ok=False, error=str(e)[:150])
    return jsonify(ok=True)


def _waiting_page(job):
    return ("<!doctype html><meta charset='utf-8'>"
            "<title>Analyzing…</title>"
            "<style>"
            "body{font:16px/1.6 -apple-system,Segoe UI,Arial;background:#0d1620;color:#eaf3f2;"
            "display:flex;min-height:100vh;margin:0;align-items:center;justify-content:center}"
            ".box{width:640px;max-width:92vw;padding:32px;text-align:center}"
            ".dot{display:inline-block;width:12px;height:12px;border-radius:50%;background:#43c59e;"
            "margin-right:8px;animation:beat 1s infinite ease-in-out}"
            "@keyframes beat{0%,100%{transform:scale(.7);opacity:.5}50%{transform:scale(1.3);opacity:1}}"
            ".bar{height:6px;background:#24404c;border-radius:6px;overflow:hidden;margin:18px 0}"
            ".bar i{display:block;height:100%;width:35%;background:#46b3c9;border-radius:6px;"
            "animation:slide 1.4s infinite}"
            "@keyframes slide{0%{margin-left:-35%}100%{margin-left:100%}}"
            ".muted{color:#8fa6ad;font-size:14px}"
            ".steps{display:flex;gap:6px;justify-content:center;flex-wrap:wrap;margin:16px 0 8px}"
            ".step{font-size:12.5px;padding:4px 10px;border-radius:999px;background:#172530;"
            "color:#8fa6ad;border:1px solid #22343f}"
            ".step.on{background:rgba(70,179,201,.18);color:#46b3c9;border-color:#46b3c9}"
            ".step.done{background:rgba(67,197,158,.16);color:#43c59e;border-color:#43c59e}"
            "#log{text-align:left;font-family:ui-monospace,Menlo,monospace;font-size:12.5px;"
            "background:#0a1119;border:1px solid #22343f;border-radius:10px;padding:10px 12px;"
            "max-height:190px;overflow:auto;margin:14px 0}"
            ".logrow{padding:1px 0;color:#c7d3d6}.logrow:last-child{color:#eaf3f2}"
            ".ts{color:#5f7b84;display:inline-block;min-width:44px}"
            "</style>"
            "<div class='box'>"
            "<h2><span class='dot'></span>Analyzing your recording</h2>"
            "<div class='bar'><i></i></div>"
            "<div class='steps' id='steps'>"
            "<span class='step' data-k='transcribe'>1 · Transcribe</span>"
            "<span class='step' data-k='grammar'>2 · Grammar</span>"
            "<span class='step' data-k='pron'>3 · Pronunciation</span>"
            "<span class='step' data-k='save'>4 · Save</span>"
            "<span class='step' data-k='dash'>5 · Dashboard</span></div>"
            "<p id='status'>Starting…</p>"
            "<div id='log'></div>"
            "<p class='muted'><span id='elapsed'>0</span>s elapsed · "
            "<span id='beat'>live</span></p>"
            "<p class='muted'>Whisper transcription and Azure scoring can take a "
            "minute or two for longer clips — this log updates live as it works.</p>"
            "</div>"
            "<script>"
            "var job='" + job + "', t0=Date.now();"
            "function esc(s){return (s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;');}"
            "setInterval(function(){document.getElementById('elapsed').textContent="
            "Math.round((Date.now()-t0)/1000);},1000);"
            "function stage(msg){msg=(msg||'').toLowerCase();"
            "  if(msg.indexOf('transcrib')>=0||msg.indexOf('whisper')>=0||msg.indexOf('model')>=0)return 'transcribe';"
            "  if(msg.indexOf('grammar')>=0||msg.indexOf('claude')>=0||msg.indexOf('deepseek')>=0)return 'grammar';"
            "  if(msg.indexOf('pronunciation')>=0||msg.indexOf('azure')>=0||msg.indexOf('scoring')>=0||msg.indexOf('grading')>=0)return 'pron';"
            "  if(msg.indexOf('saving')>=0)return 'save';"
            "  if(msg.indexOf('dashboard')>=0||msg.indexOf('done')>=0)return 'dash';"
            "  return '';}"
            "var ORDER=['transcribe','grammar','pron','save','dash'];"
            "function setSteps(cur){var ci=ORDER.indexOf(cur);"
            "  document.querySelectorAll('.step').forEach(function(el){"
            "    var i=ORDER.indexOf(el.getAttribute('data-k'));el.classList.remove('on','done');"
            "    if(ci<0)return; if(i<ci)el.classList.add('done'); else if(i===ci)el.classList.add('on');});}"
            "function poll(){fetch('/progress/'+job).then(function(r){return r.json();})"
            ".then(function(j){"
            "  if(j.status){document.getElementById('status').textContent=j.status; setSteps(stage(j.status));}"
            "  if(j.log){var el=document.getElementById('log');"
            "    el.innerHTML=j.log.map(function(e){return \"<div class='logrow'><span class='ts'>\"+e.s+\"s</span> \"+esc(e.m)+\"</div>\";}).join('');"
            "    el.scrollTop=el.scrollHeight;}"
            "  document.getElementById('beat').textContent="
            "    (j.since!=null? ('updated '+j.since+'s ago'):'live');"
            "  if(j.error){document.body.innerHTML="
            "    '<div style=\"max-width:820px;margin:40px auto;padding:0 20px\">"
            "<h2 style=\"color:#ff6b6b\">Analysis failed</h2><pre style=\"white-space:pre-wrap;"
            "background:#172530;padding:14px;border-radius:8px\">'+esc(j.error)+'</pre>"
            "<a style=\"color:#46b3c9\" href=\"/?p=newrec\">&larr; Back</a></div>'; return;}"
            "  if(j.done){window.location='/?p=rec0&msg='+encodeURIComponent('\\u2713 Analysis complete — here is your report.'); return;}"
            "  setTimeout(poll,1000);"
            "}).catch(function(){setTimeout(poll,1500);});}"
            "poll();"
            "</script>")


@app.route("/settings", methods=["POST"])
def settings():
    _persist_keys_from_form(request.form)
    return redirect("/?p=settings&msg=" + quote("✓ Settings saved."))


# Photos kept for the Describe-a-photo review loop. Under LIBRARY so the
# existing /VideoAudioFiles/<path> route serves them and the backup rule
# (only .txt/.json from the library) keeps them out of the zip. The prune tool
# and load_transcripts both ignore this folder: a .jpg is not in ec._AV, and
# there is no <name>.txt beside it.
PHOTOS_DIR = os.path.join(LIBRARY, "PhotoDescriptions")
PHOTOS_URL = "/VideoAudioFiles/PhotoDescriptions/"


@app.route("/photo_save", methods=["POST"])
def photo_save():
    """Persist an analyzed photo so it can be reviewed later.

    Only the image lands on disk; the description and word list travel back to
    the client and live in progress.json, which keeps that file small enough to
    stay a synchronous page-load fetch.
    """
    from flask import jsonify
    f = request.files.get("image")
    if not f:
        return jsonify(error="No image received.")
    data = f.read()
    if not data:
        return jsonify(error="The image was empty.")
    if len(data) > 6 * 1024 * 1024:
        return jsonify(error="Image is too large (max 6MB).")
    pid = "p" + uuid.uuid4().hex[:12]
    try:
        os.makedirs(PHOTOS_DIR, exist_ok=True)
        with open(os.path.join(PHOTOS_DIR, pid + ".jpg"), "wb") as out:
            out.write(data)
    except OSError as e:
        return jsonify(error="Could not save the image: %s" % e)
    return jsonify(id=pid, url=PHOTOS_URL + pid + ".jpg")


@app.route("/photo_delete", methods=["POST"])
def photo_delete():
    """Drop a saved photo's image file. The entry itself is removed client-side."""
    from flask import jsonify
    pid = os.path.basename((request.form.get("id") or "").strip())
    if not pid or not re.fullmatch(r"p[0-9a-f]{12}", pid):
        return jsonify(error="bad id")
    try:
        os.remove(os.path.join(PHOTOS_DIR, pid + ".jpg"))
    except FileNotFoundError:
        pass
    except OSError as e:
        return jsonify(error=str(e))
    return jsonify(ok=True)


@app.route("/photo_compare", methods=["POST"])
def photo_compare():
    """Grade a from-memory description against the one the vision model wrote.

    Same word-level aligner the dictation panel uses — recalling a description
    and transcribing a clip are the same comparison, so they get the same
    scoring and the same diff rendering.
    """
    from flask import jsonify
    ref = (request.form.get("ref") or "").strip()
    said = (request.form.get("said") or "").strip()
    if not ref:
        return jsonify(error="This photo has no saved description to compare against.")
    if not said:
        return jsonify(error="Say or type your description first.")
    res = ec.dictation_check(ref, said)
    res["text"] = ref
    return jsonify(res)


@app.route("/prune_media", methods=["POST"])
def prune_media():
    """Delete recording audio whose analysis is already saved beside it."""
    try:
        days = int(request.form.get("older_than", "0"))
    except ValueError:
        days = 0
    deleted, freed, errors = ec.prune_media(LIBRARY, older_than_days=max(0, days))
    if not deleted and not errors:
        return redirect("/?p=settings&msg=" + quote(
            "Nothing matched — no analyzed recording is that old."))
    msg = "✓ Freed %s from %d recording file(s). Scores and transcripts kept." % (
        ec._fmt_bytes(freed), deleted)
    if errors:
        msg = "Freed %s from %d file(s), but %d could not be deleted: %s" % (
            ec._fmt_bytes(freed), deleted, len(errors), "; ".join(errors[:3]))
    return redirect("/?p=settings&msg=" + quote(msg))


@app.route("/prompt", methods=["POST"])
def prompt():
    """Save (or restore) one of the prompts exposed on the Setting Panel."""
    def back(msg):
        return redirect("/?p=settings&msg=" + quote(msg))

    spec = EDITABLE_PROMPTS.get(request.form.get("which", ""))
    if not spec:
        return back("Unknown prompt — nothing was saved.")
    cfg = load_config()
    if request.form.get("reset"):
        cfg.pop(spec["cfg"], None)
        save_config(cfg)
        _apply_prompts(cfg)
        return back("✓ Restored the built-in %s." % spec["title"].lower())
    text = (request.form.get("text") or "").strip()
    if not text:
        return back("The %s can't be empty. Nothing was saved — use Restore "
                    "default if you want the built-in one back." % spec["title"].lower())
    if spec["needs"] not in text:
        return back("The %s must contain %s — %s. Nothing was saved."
                    % (spec["title"].lower(), spec["needs"], spec["why"]))
    save_config({**cfg, spec["cfg"]: text})
    _apply_prompts()
    return back("✓ %s saved." % spec["title"])


@app.route("/save_folder_default", methods=["POST"])
def save_folder_default():
    """Pin — or unpin — the folder New Speaking Analysis opens in.

    Kept apart from `last_save_folder`, which /analyze rewrites on every run:
    following the last recording is the better default until you actually want
    one folder to stick, and then it is the thing in the way.
    """
    from flask import jsonify
    cfg = load_config()
    if (request.form.get("clear") or "") == "1":
        cfg.pop("default_save_folder", None)
        save_config(cfg)
        return jsonify(ok=True, cleared=True)
    # Sanitised on the way in, not on the way out: what gets stored is exactly
    # what /analyze will use, so the field can echo it back honestly.
    folder = safe_folder(request.form.get("folder", ""))
    save_config({**cfg, "default_save_folder": folder})
    return jsonify(ok=True, folder=folder)


@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        f = request.files.get("audio")
        if not f or not f.filename:
            return redirect("/?p=newrec&msg=Please+choose+an+audio+file.")
        name = safe_name(f.filename)
        stem = os.path.splitext(name)[0]
        folder = safe_folder(request.form.get("save_folder", ""))
        d = rec_dir(stem, folder=folder)
        # remember it so the next recording defaults to the same folder
        save_config({**load_config(), "last_save_folder": folder})
        audio_path = os.path.join(d, name)
        try:
            f.save(audio_path)
        except PermissionError:
            if not os.path.exists(audio_path):
                raise

        transcript = (request.form.get("transcript") or "").strip()
        if not transcript and os.path.exists(os.path.join(d, stem + ".txt")):
            with open(os.path.join(d, stem + ".txt"), encoding="utf-8") as t:
                transcript = t.read().strip()
        if transcript:
            with open(os.path.join(d, stem + ".txt"), "w", encoding="utf-8") as t:
                t.write(transcript)

        # keys are configured on the Setting Panel now; this form only carries
        # per-analysis options, so fall back to whatever's already saved there
        keys = _persist_keys_from_form(request.form)

        do_azure = request.form.get("do_azure") == "on"
        do_llm = bool(keys["anthropic_key"] or keys["deepseek_key"])
        strictness = request.form.get("strictness", "strict")

        if do_azure and not transcript:
            return redirect("/?p=newrec&msg=Azure+scoring+needs+the+transcript+you+read.")
        if not do_azure and not do_llm:
            return redirect("/?p=newrec&msg=Nothing+to+run:+tick+Azure,+or+add+a+"
                            "DeepSeek+or+Anthropic+key.")

        # kick off the slow work in the background and show a live progress page
        job = uuid.uuid4().hex[:8]
        _now = time.time()
        JOBS[job] = {"status": "Starting…", "t": _now, "t0": _now, "done": False,
                     "error": None, "log": [{"s": 0.0, "m": "Starting…"}]}
        threading.Thread(
            target=_run_job,
            args=(job, audio_path, d, stem, transcript, do_azure, do_llm, strictness),
            daemon=True,
        ).start()
        return _waiting_page(job)
    except Exception:
        tb = traceback.format_exc()
        print(tb)
        return _error_page("Analysis failed", tb)


def main():
    port = int(os.environ.get("PORT", "8000"))
    url = "http://localhost:%d" % port
    print("English Coach is running at %s  (Ctrl+C to stop)" % url)
    if not os.environ.get("EC_NO_BROWSER"):
        try:
            webbrowser.open(url)
        except Exception:
            pass
    # threaded=True so live-transcribe WebSockets and normal requests coexist
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
