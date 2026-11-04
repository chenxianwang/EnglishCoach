#!/usr/bin/env python3
"""Tests for dictation on a Surrounding-vocabulary review card.

    python3 test_review_dictation.py

The grading itself is `dictation_check`, already covered by test_dictation.py.
What is worth pinning down here is the route around it: which field it reads,
what it refuses, and the fact that the reference comes out of the stored deck
rather than off the form — a client that could name its own reference could
grade you against anything, including what you just typed.
"""

import json
import os
import sys
import tempfile

import english_coach_web as web

PASS, FAIL = [], []


def check(name, got, want):
    if got == want:
        PASS.append(name)
        print("  PASS  %s" % name)
    else:
        FAIL.append(name)
        print("  FAIL  %s\n        got  %r\n        want %r" % (name, got, want))


# A deck of exactly the shape the Capture form and the photo importer write.
DECK = [
    {"id": "w1", "headword": "court barrier", "definition": "the low fence",
     "example": "The court barriers around the table are blue."},
    {"id": "w2", "headword": "paving slab", "definition": "a flat stone",
     "example": ""},
    "not a dict at all",
]

TMP = tempfile.mkdtemp(prefix="rvdict_")
web.PROGRESS_PATH = os.path.join(TMP, "progress.json")
with open(web.PROGRESS_PATH, "w", encoding="utf-8") as f:
    json.dump({"lex_items": DECK}, f)

web.app.config["TESTING"] = True
client = web.app.test_client()
with client.session_transaction() as s:
    s["authed"] = True


def post(**form):
    r = client.post("/dictation_word", data=form)
    return json.loads(r.data.decode("utf-8"))


# -- the two parts a card can dictate -----------------------------------------
r = post(id="w1", part="headword", typed="court barrier")
check("the headword, word for word", (r["score"], r["perfect"]), (100, True))
check("...and the reference comes back for the card to print", r["text"],
      "court barrier")

r = post(id="w1", part="example",
         typed="The court barriers around the table are blue.")
check("the example sentence, word for word", r["score"], 100)

# The whole point of the sentence step: the phrase is audible on its own and
# disappears inside connected speech, and the score has to show that.
r = post(id="w1", part="example", typed="The court barrier on the table are blue")
check("a misheard sentence scores below the phrase", r["score"] < 100, True)
check("...and says which words were missed",
      sorted(w for o in r["ops"] if o["op"] != "equal" for w in o["ref"]),
      ["around", "barriers"])

# -- case and punctuation are not the test ------------------------------------
r = post(id="w1", part="example",
         typed="the court barriers around the table are blue")
check("no capital, no full stop, still perfect", r["score"], 100)

# -- what it refuses ----------------------------------------------------------
check("an unknown part is refused", "error" in post(id="w1", part="scenario",
                                                    typed="x"), True)
check("a missing part is refused", "error" in post(id="w1", typed="x"), True)
check("an empty attempt is refused", "error" in post(id="w1", part="headword",
                                                     typed="   "), True)
check("a word that has left the deck is refused",
      "error" in post(id="gone", part="headword", typed="x"), True)
check("a card with no example says so",
      "example sentence" in post(id="w2", part="example", typed="x")["error"],
      True)
check("...but its headword still works", post(id="w2", part="headword",
                                              typed="paving slab")["score"], 100)

# A deck that has picked up junk — a hand-edited progress.json, a half-merged
# sync — must not take the route down with it.
check("junk in the deck is stepped over, not tripped on",
      "error" in post(id="w9", part="headword", typed="x"), True)

# -- the reference is the stored string, never the client's --------------------
# Sending a `ref` the route does not read is the whole guarantee: if it did,
# echoing your own answer back would score 100 every time.
r = post(id="w1", part="headword", typed="something else entirely",
         ref="something else entirely")
check("a client-supplied reference is ignored", r["score"], 0)
check("...and the real word is what comes back", r["text"], "court barrier")


print()
if FAIL:
    print("%d FAILING" % len(FAIL))
    sys.exit(1)
print("all %d checks passed" % len(PASS))
