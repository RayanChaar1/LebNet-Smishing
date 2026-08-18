"""Ablations, significance testing and sensitivity analysis.

Four questions a reviewer should ask that the main evaluation cannot answer:

1. Which feature groups actually earn their place in the classifier?
2. Is the rule scorer secretly just a URL detector wearing six signal families?
3. Is the routed detector's improvement real at this sample size, or noise?
4. Was the rule threshold cherry-picked, or is the operating point stable?

Everything here is measurement. No detector behaviour is changed, so none of it
re-tunes against the held-out v3 batch.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dataset import HAM, SMISHING, load  # noqa: E402
from detector import Detector  # noqa: E402
from lebanese import SIGNALS, score_message  # noqa: E402
from model import FEATURE_BLOCKS, build_features  # noqa: E402

PROBES = Path(__file__).resolve().parent / "lebanon_probes.jsonl"
SEED = 42


def section(title: str) -> None:
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


def load_probes() -> list[dict]:
    with PROBES.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ---------------------------------------------------------------- 1. features
def feature_ablation() -> None:
    section("1. FEATURE ABLATION - what each group contributes to the classifier")
    messages = load()
    X = np.array([m.text for m in messages])
    y = np.array([m.label for m in messages])
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    combos: list[tuple[str, ...]] = [
        ("word",), ("char",), ("handcrafted",),
        ("word", "char"), ("word", "handcrafted"), ("char", "handcrafted"),
        FEATURE_BLOCKS,
    ]
    print(f"{'features':<28} {'macro F1':>9} {'smish recall':>13} {'n features':>11}")
    print("-" * 64)
    full = None
    for blocks in combos:
        pipe = Pipeline([
            ("features", build_features(blocks)),
            ("clf", MultinomialNB(alpha=0.1)),
        ])
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        f1 = f1_score(y_te, pred, average="macro")
        rec = recall_score(y_te, pred, labels=[SMISHING], average="macro", zero_division=0)
        n_feat = pipe.named_steps["features"].transform(X_tr[:1]).shape[1]
        label = "+".join(blocks)
        if blocks == FEATURE_BLOCKS:
            full = f1
            label += "  (shipped)"
        print(f"{label:<28} {f1:>9.3f} {rec:>13.3f} {n_feat:>11,}")

    print(f"\nReading: compare each row against the shipped combination ({full:.3f} macro F1).")
    print("A group that costs features without moving the metric is not paying rent.")


# ------------------------------------------------------------------- 2. rules
def rule_ablation(probes: list[dict]) -> None:
    section("2. RULE ABLATION - is it just a URL detector?")
    # The rule scorer only ever judges Arabic and Arabizi, so measure it there.
    rule_probes = [p for p in probes if p["language"] in ("ar", "arabizi")]
    scams = [p for p in rule_probes if p["label"] == SMISHING]
    hams = [p for p in rule_probes if p["label"] == HAM]
    print(f"rule-path probes: {len(scams)} scam / {len(hams)} legitimate "
          f"(Arabic + Arabizi, all batches)\n")

    def measure(fn) -> tuple[float, float]:
        rec = sum(fn(p["text"]) for p in scams) / len(scams)
        fp = sum(fn(p["text"]) for p in hams) / len(hams)
        return rec, fp

    baseline_rec, baseline_fp = measure(lambda t: score_message(t).is_scam)
    print(f"{'configuration':<34} {'recall':>8} {'false alarms':>13} {'d recall':>9}")
    print("-" * 68)
    print(f"{'all signal families (shipped)':<34} {baseline_rec:>7.0%} "
          f"{baseline_fp:>12.0%} {'':>9}")

    # Disable one family at a time by emptying its term lists.
    for family in list(SIGNALS):
        saved = SIGNALS[family]
        SIGNALS[family] = {k: () for k in saved}
        try:
            rec, fp = measure(lambda t: score_message(t).is_scam)
        finally:
            SIGNALS[family] = saved
        print(f"{'  without ' + family:<34} {rec:>7.0%} {fp:>12.0%} "
              f"{rec - baseline_rec:>+8.0%}")

    # The blunt alternative: flag anything containing a link.
    from lebanese import URL_RE  # noqa: PLC0415
    rec, fp = measure(lambda t: bool(URL_RE.search(t)))
    print(f"\n{'URL presence alone':<34} {rec:>7.0%} {fp:>12.0%} "
          f"{rec - baseline_rec:>+8.0%}")
    print("If 'URL alone' matched the full scorer, the six families would be decoration.")


# ------------------------------------------------------------ 3. significance
def mcnemar(probes: list[dict]) -> None:
    section("3. SIGNIFICANCE - McNemar exact test, baseline vs routed")
    # Paired on the same probes: count where exactly one of the two is correct.
    b = c = 0  # b: only baseline correct;  c: only routed correct
    for p in probes:
        want = p["label"] == SMISHING
        base_ok = p["base_flagged"] == want
        routed_ok = p["routed_flagged"] == want
        if base_ok and not routed_ok:
            b += 1
        elif routed_ok and not base_ok:
            c += 1

    n = b + c
    # Exact two-sided binomial test under H0: a disagreement is a coin flip.
    if n == 0:
        p_value = 1.0
    else:
        tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n
        p_value = min(1.0, 2 * tail)

    print(f"  probes compared:                {len(probes)}")
    print(f"  routed correct, baseline wrong:  {c}")
    print(f"  baseline correct, routed wrong:  {b}")
    print(f"  discordant pairs:                {n}")
    print(f"  exact two-sided p:               {p_value:.2e}")
    verdict = "significant at 0.05" if p_value < 0.05 else "NOT significant at 0.05"
    print(f"\n  {verdict}.")
    print("  Note this pools fitted and held-out batches, so it tests whether routing")
    print("  changed behaviour at all - not how well it generalises. Section 3 of the")
    print("  main evaluation is the honest generalisation number.")


# -------------------------------------------------------------- 4. threshold
def threshold_sweep(probes: list[dict]) -> None:
    section("4. THRESHOLD SENSITIVITY - was 3 cherry-picked?")
    rule_probes = [p for p in probes if p["language"] in ("ar", "arabizi")]
    scams = [p for p in rule_probes if p["label"] == SMISHING]
    hams = [p for p in rule_probes if p["label"] == HAM]

    print(f"{'threshold':<11} {'recall':>8} {'false alarms':>13}   {'note':<28}")
    print("-" * 66)
    for th in range(1, 6):
        rec = sum(score_message(p["text"], threshold=th).is_scam for p in scams) / len(scams)
        fp = sum(score_message(p["text"], threshold=th).is_scam for p in hams) / len(hams)
        note = "shipped" if th == 3 else ""
        print(f"{th:<11} {rec:>7.0%} {fp:>12.0%}   {note:<28}")

    print("\nAlso: with the 'must ask for something' requirement removed entirely,")
    print("at the shipped threshold of 3:")
    rec = sum(score_message(p["text"], require_ask=False).is_scam for p in scams) / len(scams)
    fp = sum(score_message(p["text"], require_ask=False).is_scam for p in hams) / len(hams)
    print(f"  recall {rec:.0%}, false alarms {fp:.0%}")


# ------------------------------------------------------- 5. interpretability
def informative_features() -> None:
    section("5. WHAT THE CLASSIFIER LEARNED - most informative word features")
    messages = load()
    X = np.array([m.text for m in messages])
    y = np.array([m.label for m in messages])

    # Word features only, so the output is readable rather than character soup.
    pipe = Pipeline([
        ("features", build_features(("word",))),
        ("clf", MultinomialNB(alpha=0.1)),
    ])
    pipe.fit(X, y)
    vec = pipe.named_steps["features"].transformer_list[0][1]
    clf = pipe.named_steps["clf"]
    names = np.asarray(vec.get_feature_names_out())

    ham_idx = list(clf.classes_).index(HAM)
    for cls in (SMISHING, "spam"):
        idx = list(clf.classes_).index(cls)
        # Log-odds against ham: what marks this class rather than what is merely frequent.
        odds = clf.feature_log_prob_[idx] - clf.feature_log_prob_[ham_idx]
        top = np.argsort(-odds)[:14]
        print(f"\n  {cls} vs ham:")
        print("   ", ", ".join(names[i] for i in top))

    print("\n  These are the corpus' own priors, and they explain its Lebanon failures:")
    print("  the vocabulary is UK/US retail SMS, with nothing about wallets, fresh")
    print("  dollars, or aid programmes.")


def main() -> None:
    probes = load_probes()

    # Recompute both systems' verdicts so this script stands alone.
    detector = Detector()
    if detector.pipeline is None:
        raise SystemExit("no trained model; run `python3 src/train.py` first")
    base = detector.pipeline.predict([p["text"] for p in probes])
    for probe, pred in zip(probes, base):
        probe["base_flagged"] = pred != HAM
        probe["routed_flagged"] = detector.predict(probe["text"]).flagged

    feature_ablation()
    rule_ablation(probes)
    mcnemar(probes)
    threshold_sweep(probes)
    informative_features()


if __name__ == "__main__":
    main()
