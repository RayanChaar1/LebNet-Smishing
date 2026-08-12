"""Does a detector trained on English SMS data work on Lebanese scam messages?

This is the project's central question. The classifier is trained on the
Mendeley corpus, which is English and mostly UK/US in origin. Lebanese scams
arrive in English, Arabic script, and Arabizi (Arabic written in Latin letters
with digits for letters - "3a", "7awale", "2alet"), and reference local
institutions (Whish Money, OMT, Alfa, fresh dollars, UNHCR cash assistance).

The probe set is held out entirely from training. Its scam entries reproduce
attack *patterns* documented publicly by the Lebanese Internal Security Forces,
UNHCR Lebanon, and SMEX; its ham entries are ordinary Lebanese messages that a
detector must not flag. They are author-written probes, not collected messages -
so they test pattern generalisation, not memorisation of real traffic.

Reported per language: recall on scams (are attacks caught?) and false-positive
rate on ham (are ordinary messages wrongly flagged?).
"""

from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dataset import HAM, SMISHING, load  # noqa: E402

PROBES = Path(__file__).resolve().parent / "lebanon_probes.jsonl"
MODEL = ROOT / "models" / "smishing_clf.pkl"
LANGS = ("en", "ar", "arabizi")


def load_probes() -> list[dict]:
    with PROBES.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> None:
    if not MODEL.exists():
        raise SystemExit("no trained model; run `python3 src/train.py` first")
    with MODEL.open("rb") as fh:
        bundle = pickle.load(fh)
    pipe, model_name = bundle["pipeline"], bundle["name"]

    probes = load_probes()
    texts = [p["text"] for p in probes]
    preds = pipe.predict(texts)

    # "Flagged" = predicted anything other than ham. For a user-facing warning,
    # spam and smishing both surface the message, so this is the decision that
    # actually matters; strict smishing recall is reported alongside it.
    for probe, pred in zip(probes, preds):
        probe["pred"] = pred
        probe["flagged"] = pred != HAM

    print(f"model: {model_name}   probes: {len(probes)}")
    print("(trained only on the English Mendeley corpus)\n")

    print(f"{'language':<10} {'scams':>6} {'caught':>7} {'recall':>8} "
          f"{'strict':>8} | {'ham':>4} {'false alarms':>13}")
    print("-" * 66)

    for lang in LANGS:
        scams = [p for p in probes if p["language"] == lang and p["label"] == SMISHING]
        hams = [p for p in probes if p["language"] == lang and p["label"] == HAM]
        caught = sum(p["flagged"] for p in scams)
        strict = sum(p["pred"] == SMISHING for p in scams)
        fp = sum(p["flagged"] for p in hams)
        print(
            f"{lang:<10} {len(scams):>6} {caught:>7} {caught / len(scams):>7.1%} "
            f"{strict / len(scams):>7.1%} | {len(hams):>4} "
            f"{fp}/{len(hams)} ({fp / len(hams):.0%})".rjust(0)
        )

    all_scams = [p for p in probes if p["label"] == SMISHING]
    all_ham = [p for p in probes if p["label"] == HAM]
    overall = sum(p["flagged"] for p in all_scams) / len(all_scams)
    print("-" * 66)
    print(f"{'OVERALL':<10} {len(all_scams):>6} "
          f"{sum(p['flagged'] for p in all_scams):>7} {overall:>7.1%} "
          f"{sum(p['pred'] == SMISHING for p in all_scams) / len(all_scams):>7.1%} | "
          f"{len(all_ham):>4} {sum(p['flagged'] for p in all_ham)}/{len(all_ham)}")

    # In-distribution reference point, so the gap is quantified rather than asserted.
    corpus = load()
    corpus_scams = [m for m in corpus if m.label == SMISHING]
    corpus_pred = pipe.predict([m.text for m in corpus_scams])
    in_dist = (corpus_pred != HAM).mean()
    print(f"\nin-distribution recall on the training corpus' own smishing class: "
          f"{in_dist:.1%}")
    print(f"transfer gap on Lebanese probes: {in_dist - overall:+.1%}")

    print("\nrecall by attack pattern:")
    by_pattern: dict[str, list[dict]] = defaultdict(list)
    for p in all_scams:
        by_pattern[p["pattern"]].append(p)
    for pattern, group in sorted(by_pattern.items()):
        caught = sum(g["flagged"] for g in group)
        print(f"  {pattern:<24} {caught}/{len(group)}  ({caught / len(group):.0%})")

    print("\nmissed scams (would reach the user unflagged):")
    missed = [p for p in all_scams if not p["flagged"]]
    if not missed:
        print("  none")
    for p in missed:
        print(f"  [{p['language']:<7} {p['pattern']:<22}] {p['text'][:66]}")

    # ---- Same probes, through the routed detector (classifier + rule scorer) ----
    from detector import Detector  # noqa: PLC0415

    detector = Detector()
    for probe in probes:
        v = detector.predict(probe["text"])
        probe["routed_flagged"] = v.flagged
        probe["routed_method"] = v.method

    print("\n" + "=" * 66)
    print("ROUTED DETECTOR (English -> classifier, Arabic/Arabizi -> rule scorer)")
    print("=" * 66)
    print(f"{'language':<10} {'scam recall':>13} {'was':>7} | "
          f"{'false alarms':>13} {'was':>7}")
    print("-" * 60)
    for lang in LANGS:
        scams = [p for p in probes if p["language"] == lang and p["label"] == SMISHING]
        hams = [p for p in probes if p["language"] == lang and p["label"] == HAM]
        new_r = sum(p["routed_flagged"] for p in scams) / len(scams)
        old_r = sum(p["flagged"] for p in scams) / len(scams)
        new_fp = sum(p["routed_flagged"] for p in hams) / len(hams)
        old_fp = sum(p["flagged"] for p in hams) / len(hams)
        print(f"{lang:<10} {new_r:>12.1%} {old_r:>7.1%} | {new_fp:>12.1%} {old_fp:>7.1%}")

    new_recall = sum(p["routed_flagged"] for p in all_scams) / len(all_scams)
    new_fp_rate = sum(p["routed_flagged"] for p in all_ham) / len(all_ham)
    old_fp_rate = sum(p["flagged"] for p in all_ham) / len(all_ham)
    print("-" * 60)
    print(f"{'OVERALL':<10} {new_recall:>12.1%} {overall:>7.1%} | "
          f"{new_fp_rate:>12.1%} {old_fp_rate:>7.1%}")
    print(f"\nrecall {overall:.1%} -> {new_recall:.1%} "
          f"({new_recall - overall:+.1%}); "
          f"false alarms {old_fp_rate:.1%} -> {new_fp_rate:.1%} "
          f"({new_fp_rate - old_fp_rate:+.1%})")

    still_missed = [p for p in all_scams if not p["routed_flagged"]]
    print(f"\nstill missed by the routed detector: {len(still_missed)}")
    for p in still_missed:
        print(f"  [{p['language']:<7} {p['pattern']:<22}] {p['text'][:60]}")
    wrongly = [p for p in all_ham if p["routed_flagged"]]
    print(f"\nlegitimate messages still wrongly flagged: {len(wrongly)}")
    for p in wrongly:
        print(f"  [{p['language']:<7} {p['pattern']:<22}] {p['text'][:60]}")

    out = Path(__file__).resolve().parent / "transfer_results.json"
    out.write_text(json.dumps(probes, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
