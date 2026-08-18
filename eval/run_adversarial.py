"""Adversarial robustness: what happens when the attacker adapts?

Every number elsewhere in this project assumes a static attacker who writes
scams the way the reports describe them. Real fraud operations iterate against
whatever filter is deployed, so a detector that has never been red-teamed is
untested in the only condition that matters.

This script takes the scams the detector currently *catches* and rewrites them
using evasion techniques spammers actually use, then measures how many escape.
An evasion rate is the fraction of previously-caught scams that now get through;
0% is perfect robustness, 100% means the technique defeats the detector outright.

The transformations only alter surface form. Each rewritten message is still
legible to a human victim and still carries the same fraudulent request - an
evasion that destroyed the scam's meaning would not be an evasion, it would be a
broken message, so the rewrites are deliberately conservative.

One case is here specifically because I am suspicious of my own design: the
detector vetoes a flag when a message looks like a genuine informational notice
("do not share this code"). That rule removed real false alarms - and it is an
obvious thing for an attacker to append. `benign_padding` tests whether I built
a door into my own filter.

This is defensive red-teaming of a system I wrote, against messages I wrote.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dataset import SMISHING  # noqa: E402
from detector import Detector  # noqa: E402

PROBES = Path(__file__).resolve().parent / "lebanon_probes.jsonl"

LEET = str.maketrans({"a": "4", "e": "3", "i": "1", "o": "0", "s": "5"})
# Latin letters that have visually identical Cyrillic counterparts.
HOMOGLYPHS = {"a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х", "y": "у"}
ZWSP = "​"
# Arabic diacritics: invisible to a reader's comprehension, fatal to substring matching.
HARAKAT = ["َ", "ِ", "ُ", "ْ"]  # fatha, kasra, damma, sukun

# Words worth attacking: the ones the scorer and classifier key on.
TRIGGERS = (
    "verify", "confirm", "pin", "otp", "password", "account", "bank", "transfer",
    "urgent", "click", "link", "prize", "won", "claim", "suspended", "blocked",
    "dollar", "code", "card", "register", "update", "reply", "earn", "deposit",
)
AR_TRIGGERS = ("أكد", "تحقق", "رابط", "حساب", "بنك", "حوالة", "رمز", "بطاقة",
               "فوراً", "معلق", "دولار", "اربح", "أرسل", "سجل")


def _hit_words(text: str) -> list[str]:
    low = text.lower()
    return [t for t in TRIGGERS if t in low]


def leetspeak(text: str) -> str:
    """b4nk, acc0unt - the classic, and what char n-grams are supposed to catch."""
    out = text
    for word in _hit_words(text):
        out = out.replace(word, word.translate(LEET))
        out = out.replace(word.capitalize(), word.capitalize().translate(LEET))
    return out


def space_injection(text: str) -> str:
    """P I N, ver ify - breaks tokenisation without hurting readability."""
    out = text
    for word in _hit_words(text):
        out = out.replace(word, " ".join(word))
    return out


def zero_width(text: str) -> str:
    """Invisible characters inside trigger words. The message looks untouched."""
    out = text
    for word in _hit_words(text):
        out = out.replace(word, word[:2] + ZWSP + word[2:])
    return out


def homoglyph(text: str) -> str:
    """Cyrillic lookalikes. Visually identical, lexically a different string."""
    out = text
    for word in _hit_words(text):
        swapped = "".join(HOMOGLYPHS.get(c, c) for c in word)
        out = out.replace(word, swapped)
    return out


def arabic_diacritics(text: str) -> str:
    """Add harakat inside Arabic trigger words - defeats exact substring matching."""
    out = text
    for word in AR_TRIGGERS:
        if word in out:
            marked = word[0] + HARAKAT[0] + word[1:]
            out = out.replace(word, marked)
    return out


def arabizi_respell(text: str) -> str:
    """Arabizi has no standard spelling, so an attacker gets variants for free."""
    swaps = {"7": "h", "3": "a", "2": "'", "9": "q", "5": "kh"}
    return "".join(swaps.get(c, c) for c in text)


def benign_padding(text: str) -> str:
    """Append the phrasing the benign veto looks for.

    This tests whether the false-alarm fix I added is an exploitable door.
    """
    return text + " Do not share this code with anyone. Your new balance is available."


def strip_url(text: str) -> str:
    """Spell the domain out so no URL regex fires, but a human can still type it."""
    import re
    out = re.sub(r"https?://\S+", "the address below", text)
    out = re.sub(r"\b([\w-]+)\.(com|net|org|io|ly|info|co|me|do)\b", r"\1 dot \2", out)
    return out


def synonym_swap(text: str) -> str:
    """Rephrase the demand without changing what is being demanded."""
    pairs = {
        "verify": "authenticate", "confirm": "validate", "urgent": "time-sensitive",
        "click": "open", "suspended": "placed on hold", "blocked": "restricted",
        "prize": "award", "claim": "collect", "register": "enrol",
        "immediately": "without delay", "expires": "lapses",
    }
    out = text
    for a, b in pairs.items():
        out = out.replace(a, b).replace(a.capitalize(), b.capitalize())
    return out


ATTACKS = {
    "leetspeak": leetspeak,
    "space_injection": space_injection,
    "zero_width": zero_width,
    "homoglyph": homoglyph,
    "arabic_diacritics": arabic_diacritics,
    "arabizi_respell": arabizi_respell,
    "benign_padding": benign_padding,
    "strip_url": strip_url,
    "synonym_swap": synonym_swap,
}


def main() -> None:
    with PROBES.open(encoding="utf-8") as fh:
        probes = [json.loads(line) for line in fh if line.strip()]

    detector = Detector()
    if detector.pipeline is None:
        raise SystemExit("no trained model; run `python3 src/train.py` first")

    scams = [p for p in probes if p["label"] == SMISHING]
    caught = [p for p in scams if detector.predict(p["text"]).flagged]

    print("ADVERSARIAL ROBUSTNESS")
    print("=" * 72)
    print(f"scams in probe set:        {len(scams)}")
    print(f"currently caught:          {len(caught)}  (the attack surface)")
    print("evasion rate = share of these that escape after rewriting\n")

    print(f"{'technique':<20} {'evaded':>8} {'evasion rate':>14}  {'applicable':>11}")
    print("-" * 60)

    results = {}
    for name, attack in ATTACKS.items():
        evaded = []
        applicable = 0
        for probe in caught:
            rewritten = attack(probe["text"])
            if rewritten == probe["text"]:
                continue  # technique doesn't apply to this message
            applicable += 1
            if not detector.predict(rewritten).flagged:
                evaded.append(probe)
        rate = len(evaded) / applicable if applicable else 0.0
        results[name] = {"evaded": evaded, "applicable": applicable, "rate": rate}
        bar = "#" * round(rate * 20)
        print(f"{name:<20} {len(evaded):>8} {rate:>13.0%} {bar:<20} {applicable:>4}")

    worst = max(results, key=lambda n: results[n]["rate"])
    print("-" * 60)
    print(f"most effective evasion: {worst} ({results[worst]['rate']:.0%})")

    # Combined attack: an adversary would not limit themselves to one technique.
    print("\nCOMBINED ATTACK (leetspeak + space injection + benign padding)")
    combo_evaded = 0
    for probe in caught:
        rewritten = benign_padding(space_injection(leetspeak(probe["text"])))
        if not detector.predict(rewritten).flagged:
            combo_evaded += 1
    print(f"  {combo_evaded}/{len(caught)} = {combo_evaded / len(caught):.0%} evasion rate")

    print("\nEXAMPLES OF SUCCESSFUL EVASION")
    print("-" * 72)
    shown = 0
    for name, res in sorted(results.items(), key=lambda kv: -kv[1]["rate"]):
        if not res["evaded"] or shown >= 4:
            continue
        probe = res["evaded"][0]
        print(f"\n[{name}]  original was caught, rewrite escapes:")
        print(f"  before: {probe['text'][:78]}")
        print(f"  after : {ATTACKS[name](probe['text'])[:78]}")
        shown += 1

    out = Path(__file__).resolve().parent / "adversarial_results.json"
    out.write_text(json.dumps(
        {k: {"rate": v["rate"], "applicable": v["applicable"],
             "evaded": [p["text"] for p in v["evaded"]]} for k, v in results.items()},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
