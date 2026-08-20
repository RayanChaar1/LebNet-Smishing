"""Does a detector trained on English SMS data work on Lebanese scam messages?

This is the project's central question. The classifier is trained on the Mendeley
corpus, which is English and mostly UK/US in origin. Lebanese scams arrive in
English, Arabic script, and Arabizi (Arabic in Latin letters with digits for
letters - "3a", "7awale", "2alet"), and name local institutions (Whish Money,
OMT, Alfa, fresh dollars, UNHCR cash assistance).

Probe batches
-------------
v1 (54 probes) - one attack pattern per language, written first.
v2 (51 probes) - written afterwards specifically to be harder, and frozen before
    any change was made to the detector:
      * code-switched text, since real Lebanese messages mix all three registers
      * obfuscated text ("b4nk", "W h i s h", zeros for o)
      * more of the recruitment-lure family that v1 showed being missed
      * hard negatives, above all REAL one-time-password texts, which
        legitimately carry an institution, a code and urgency at once and so are
        the strongest possible test of a rule keyed on those signals
v3 (40) / v4 (41) - written after development stopped; see section 3 of the
    output for what each batch is actually worth as an estimate.

Scams reproduce patterns documented publicly by the Lebanese Internal Security
Forces, UNHCR Lebanon and SMEX; they are author-written probes, not collected
traffic, so they test pattern generalisation rather than memorisation.

Reported per language and per batch: recall on scams, false-alarm rate on
legitimate messages, and bootstrap 95% intervals, because 186 probes is a small
sample and point estimates alone would overstate precision.
"""

from __future__ import annotations

import json
import pickle
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dataset import HAM, SMISHING, load  # noqa: E402
from detector import Detector  # noqa: E402

PROBES = Path(__file__).resolve().parent / "lebanon_probes.jsonl"
MODEL = ROOT / "models" / "smishing_clf.pkl"
LANGS = ("en", "ar", "arabizi")
BOOTSTRAP = 2000
SEED = 42


def load_probes() -> list[dict]:
    with PROBES.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def ci(flags: list[bool], rounds: int = BOOTSTRAP) -> tuple[float, float]:
    """Bootstrap 95% interval for a proportion."""
    if not flags:
        return (0.0, 0.0)
    rng = random.Random(SEED)
    n = len(flags)
    means = []
    for _ in range(rounds):
        means.append(sum(rng.choice(flags) for _ in range(n)) / n)
    means.sort()
    return means[int(0.025 * rounds)], means[int(0.975 * rounds)]


def rate(rows: list[dict], key: str) -> str:
    if not rows:
        return "     n/a"
    flags = [bool(r[key]) for r in rows]
    point = sum(flags) / len(flags)
    lo, hi = ci(flags)
    return f"{point:5.0%} [{lo:.0%}-{hi:.0%}]"


def section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def main() -> None:
    if not MODEL.exists():
        raise SystemExit("no trained model; run `python3 src/train.py` first")
    with MODEL.open("rb") as fh:
        bundle = pickle.load(fh)
    classifier, model_name = bundle["pipeline"], bundle["name"]

    probes = load_probes()
    detector = Detector()

    # Baseline: the classifier alone, on every probe regardless of language.
    for probe, pred in zip(probes, classifier.predict([p["text"] for p in probes])):
        probe["base_flagged"] = pred != HAM
        probe["base_pred"] = pred
    # Routed: English to the classifier, Arabic/Arabizi to the rule scorer.
    for probe in probes:
        v = detector.predict(probe["text"])
        probe["routed_flagged"] = v.flagged
        probe["routed_method"] = v.method
        probe["detected_language"] = v.language

    scams = [p for p in probes if p["label"] == SMISHING]
    hams = [p for p in probes if p["label"] == HAM]

    print(f"classifier: {model_name}   probes: {len(probes)} "
          f"({len(scams)} scam / {len(hams)} legitimate)")
    print(f"batches: {dict(Counter(p['batch'] for p in probes))}")
    print("intervals are bootstrap 95% (2000 resamples)")

    # ---------------------------------------------------------------- baseline
    section("1. BASELINE - English-trained classifier on everything")
    print(f"{'language':<10} {'scam recall':>20} {'false alarms':>20}")
    print("-" * 52)
    for lang in LANGS:
        s = [p for p in scams if p["language"] == lang]
        h = [p for p in hams if p["language"] == lang]
        print(f"{lang:<10} {rate(s, 'base_flagged'):>20} {rate(h, 'base_flagged'):>20}")
    print("-" * 52)
    print(f"{'OVERALL':<10} {rate(scams, 'base_flagged'):>20} "
          f"{rate(hams, 'base_flagged'):>20}")

    corpus_scams = [m for m in load() if m.label == SMISHING]
    in_dist = (classifier.predict([m.text for m in corpus_scams]) != HAM).mean()
    base_recall = sum(p["base_flagged"] for p in scams) / len(scams)
    print(f"\nin-distribution recall on the corpus' own smishing class: {in_dist:.1%}")
    print(f"transfer gap on Lebanese probes: {base_recall - in_dist:+.1%}")

    # ------------------------------------------------------------------ routed
    section("2. ROUTED DETECTOR - English to classifier, Arabic/Arabizi to rules")
    print(f"{'language':<10} {'scam recall':>20} {'false alarms':>20}  {'vs baseline':>12}")
    print("-" * 68)
    for lang in LANGS:
        s = [p for p in scams if p["language"] == lang]
        h = [p for p in hams if p["language"] == lang]
        delta = (sum(p["routed_flagged"] for p in s) - sum(p["base_flagged"] for p in s)) / len(s)
        print(f"{lang:<10} {rate(s, 'routed_flagged'):>20} "
              f"{rate(h, 'routed_flagged'):>20}  {delta:>+11.0%}")
    print("-" * 68)
    routed_recall = sum(p["routed_flagged"] for p in scams) / len(scams)
    print(f"{'OVERALL':<10} {rate(scams, 'routed_flagged'):>20} "
          f"{rate(hams, 'routed_flagged'):>20}  {routed_recall - base_recall:>+11.0%}")

    # --------------------------------------------------------------- by batch
    section("3. BY BATCH - v1/v2 development, v3 contaminated, v4 is the honest one")
    print("  v1, v2: development sets. Detector changes were made after seeing")
    print("          their failures, so their scores are FITTED, not estimates.")
    print("  v3:     was held out, but a benign-veto fix was made after seeing")
    print("          its failures, so it is now CONTAMINATED.")
    print("  v4:     written after all tuning stopped, includes pre-obfuscated")
    print("          scams, evaluated once. This is the honest estimate.\n")
    print(f"{'batch':<6} {'n':>4} {'recall (routed)':>20} {'false alarms':>20}")
    print("-" * 54)
    for batch in ("v1", "v2", "v3", "v4"):
        s = [p for p in scams if p["batch"] == batch]
        h = [p for p in hams if p["batch"] == batch]
        print(f"{batch:<6} {len(s) + len(h):>4} {rate(s, 'routed_flagged'):>20} "
              f"{rate(h, 'routed_flagged'):>20}")

    # ------------------------------------------------------------- by pattern
    section("4. RECALL BY ATTACK PATTERN (routed)")
    by_pattern: dict[str, list[dict]] = defaultdict(list)
    for p in scams:
        by_pattern[p["pattern"]].append(p)
    for pattern, group in sorted(by_pattern.items(), key=lambda kv: (
            sum(g["routed_flagged"] for g in kv[1]) / len(kv[1]))):
        caught = sum(g["routed_flagged"] for g in group)
        bar = "#" * round(10 * caught / len(group))
        print(f"  {pattern:<22} {caught:>2}/{len(group):<3} {bar:<10} "
              f"{caught / len(group):>4.0%}")

    section("5. FALSE ALARMS BY LEGITIMATE-MESSAGE TYPE (routed)")
    by_kind: dict[str, list[dict]] = defaultdict(list)
    for p in hams:
        by_kind[p["pattern"]].append(p)
    for kind, group in sorted(by_kind.items(), key=lambda kv: (
            -sum(g["routed_flagged"] for g in kv[1]) / len(kv[1]))):
        fp = sum(g["routed_flagged"] for g in group)
        flag = "  <-- worst" if fp == len(group) and fp else ""
        print(f"  {kind:<24} {fp:>2}/{len(group):<3} {fp / len(group):>4.0%}{flag}")

    # ---------------------------------------------------------------- failures
    section("6. FAILURES")
    missed = [p for p in scams if not p["routed_flagged"]]
    print(f"scams reaching the user unflagged: {len(missed)}/{len(scams)}")
    for p in missed:
        print(f"  [{p['batch']} {p['language']:<7} {p['pattern']:<20}] {p['text'][:56]}")
    wrong = [p for p in hams if p["routed_flagged"]]
    print(f"\nlegitimate messages wrongly flagged: {len(wrong)}/{len(hams)}")
    for p in wrong:
        print(f"  [{p['batch']} {p['language']:<7} {p['pattern']:<20} via "
              f"{p['routed_method']:<10}] {p['text'][:44]}")

    # ------------------------------------------------------- language routing
    section("7. LANGUAGE DETECTION ACCURACY (routing depends on it)")
    correct = sum(p["detected_language"] == p["language"] for p in probes)
    print(f"  {correct}/{len(probes)} = {correct / len(probes):.1%}")
    confusion = Counter(
        (p["language"], p["detected_language"]) for p in probes
        if p["language"] != p["detected_language"]
    )
    for (true, got), n in confusion.most_common():
        print(f"  {n:>3}x  {true} read as {got}")

    out = Path(__file__).resolve().parent / "transfer_results.json"
    out.write_text(json.dumps(probes, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
