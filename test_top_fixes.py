#!/usr/bin/env python3
"""Tests for the no-op filter on "Top fixes — start here".

    python3 test_top_fixes.py

About 7% of the fixes the model returns have an "example" and a "better" that
are the same text. The card paints them as "You said: X / Better: X", which is
how a card announcing a missing article ended up quoting a sentence that had
one. Three different things produce that, and only one of them is real:

  * the model asserts an error its own quote disproves. The Mandarin-L1
    stereotypes — articles, dropped final consonants — are where this happens,
    because they are the easy thing to assume about this speaker;
  * the model notices halfway and retracts inside "why", which the card never
    shows;
  * the fix is about a SOUND. Then identical text is correct — the repair is
    audible and cannot be spelled — and the advice must survive.

So the filter classifies rather than deletes, and the classifier has to be
narrow: every article note in the corpus is worded "makes your English sound
choppy", so matching a bare "sound" reclassified four straight grammar misses
as pronunciation and kept them on screen.
"""

import sys

import english_coach as ec

PASS, FAIL = [], []


def check(name, got, want):
    if got == want:
        PASS.append(name)
        print("  PASS  %s" % name)
    else:
        FAIL.append(name)
        print("  FAIL  %s\n        got  %r\n        want %r" % (name, got, want))


def fix(issue, example, better, why=""):
    return {"issue": issue, "example": example, "better": better, "why": why}


REAL = fix("Wrong verb in fixed phrase",
           "he adopts these two methods", "he uses these two methods",
           "'Adopt' is used for policies, not methods.")

# The card that started this: the article is right there in the quote.
PRINTER = fix("Missing article before 'printer'",
              "the printer produced a long list",
              "the printer produced a long list",
              "The definite article is needed because the printer is specific.")

kept, dropped = ec._usable_top_fixes([REAL, PRINTER])
check("a fix whose 'better' repeats the quote is not shown", len(kept), 1)
check("...and the reader is told one was withheld", dropped, 1)
check("...while the real fix is untouched", kept[0]["issue"], REAL["issue"])

# Curly quotes and a capital are not a correction.
cosmetic = fix("Article usage", "The printer produced a long list.",
               "the printer produced a long list", "…")
check("punctuation-only differences count as no change",
      ec._usable_top_fixes([cosmetic])[1], 1)

real_edit = fix("Article usage", "printer produced a long list",
                "the printer produced a long list", "…")
check("a genuinely missing article still gets through",
      len(ec._usable_top_fixes([real_edit])[0]), 1)

# --- the sound case: identical text is correct, the diff is not ------------
SOUND = fix("Word-final consonant clarity", "trap your opponent",
            "trap your opponent",
            "Dropping the final /p/ in 'trap' reduces clarity.")
kept, dropped = ec._usable_top_fixes([SOUND])
check("a pronunciation fix survives an identical before/after", len(kept), 1)
check("...and is flagged so the card drops the fake diff",
      kept[0].get("_sound_only"), True)
check("...and nothing is reported as hidden", dropped, 0)

check("a phoneme in slashes is enough to read as a sound note",
      ec._fix_is_about_sound(fix("Distinguish /v/ from /w/", "vast", "vast")), True)

# The regression that made the first cut of this filter useless.
check("'sounds choppy' does NOT make an article note a sound note",
      ec._fix_is_about_sound(
          fix("Dropped articles", "I lost it anyway.", "I lost it anyway.",
              "Articles are small but signal fluency; missing them makes your "
              "English sound choppy and less natural.")), False)

# --- what the reader actually sees ----------------------------------------
#: The rest of the report needs scores to render; only top_fixes varies below.
AZ = {"words": [], "accuracy": 92, "fluency": 90, "completeness": 100,
      "pron_score": 91, "prosody": 88}


def report(*fixes):
    return ec._report_body({"top_fixes": list(fixes), "fluency": {}, "azure": AZ})


body = report(REAL, PRINTER)
check("the withdrawn card is gone from the report",
      "Missing article before &#x27;printer&#x27;" in body, False)
check("...and the survivors are renumbered from 1",
      "1. Wrong verb in fixed phrase" in body, True)
check("...and the gap is explained, not silent",
      "1 suggested fix hidden" in body, True)

sound_body = report(SOUND)
check("a sound fix is not printed as a before and after",
      "Better:" in sound_body, False)
check("...it asks for the line again instead",
      "Say again:" in sound_body, True)

# Everything dropped must still leave a heading over the note.
allgone = report(PRINTER)
check("with every fix withdrawn the note keeps its heading",
      allgone.count("Top fixes"), 1)

print("\n%d passed, %d failed" % (len(PASS), len(FAIL)))
sys.exit(1 if FAIL else 0)
