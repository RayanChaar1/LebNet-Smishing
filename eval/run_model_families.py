"""Does more model capacity close the transfer gap?

The project's claim is that the English-trained detector fails on Lebanese
messages because the *training data* contains no Arabic, not because the model is
too weak. That is a claim about data, and the obvious objection to it is "you
only tried simple models."

So this compares four model families of increasing capacity on exactly the same
features and split, and reports each one twice:

  * in-distribution  - the corpus' own held-out test split
  * out-of-distribution - the Lebanese probes it was never trained on

If capacity were the problem, the stronger models should close the gap. If the
data is the problem, every family should score well in-distribution and collapse
identically on Arabic and Arabizi - and the gap will be roughly constant no
matter how much capacity is added.

Families:
  naive Bayes          generative linear baseline
  logistic regression  discriminative linear
  linear SVM           max-margin linear
  MLP                  non-linear neural network on SVD-reduced features
                       (dimensionality reduction first, because 39k sparse
                       features into a dense net is mostly wasted capacity)

A transformer trained from scratch is in eval/run_transformer.py, kept separate
because it needs PyTorch.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dataset import HAM, SMISHING, load  # noqa: E402
from model import build_features  # noqa: E402

PROBES = Path(__file__).resolve().parent / "lebanon_probes.jsonl"
SEED = 42


def families() -> dict[str, Pipeline]:
    return {
        "naive_bayes": Pipeline([
            ("features", build_features()),
            ("clf", MultinomialNB(alpha=0.1)),
        ]),
        "logistic_reg": Pipeline([
            ("features", build_features()),
            ("clf", LogisticRegression(max_iter=2000, C=10.0, class_weight="balanced")),
        ]),
        "linear_svm": Pipeline([
            ("features", build_features()),
            ("clf", LinearSVC(C=1.0, class_weight="balanced")),
        ]),
        # Neural network. SVD first: a dense net over 39k sparse TF-IDF columns
        # spends most of its parameters on features that are almost always zero.
        "mlp_neural_net": Pipeline([
            ("features", build_features()),
            ("reduce", TruncatedSVD(n_components=300, random_state=SEED)),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(256, 64), activation="relu", solver="adam",
                alpha=1e-4, batch_size=128, learning_rate_init=1e-3,
                max_iter=400, early_stopping=True, n_iter_no_change=15,
                random_state=SEED,
            )),
        ]),
    }


def main() -> None:
    messages = load()
    X = np.array([m.text for m in messages])
    y = np.array([m.label for m in messages])
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    with PROBES.open(encoding="utf-8") as fh:
        probes = [json.loads(line) for line in fh if line.strip()]
    probe_texts = [p["text"] for p in probes]

    print("MODEL FAMILY COMPARISON: does capacity close the transfer gap?")
    print("=" * 78)
    print(f"train {len(X_tr)} / test {len(X_te)} in-distribution; "
          f"{len(probes)} Lebanese probes out-of-distribution\n")

    header = (f"{'family':<16} {'in-dist F1':>11} {'in-dist rec':>12} | "
              f"{'probe rec':>10} {'ar+arabizi':>11} {'gap':>7}")
    print(header)
    print("-" * len(header))

    rows = []
    for name, pipe in families().items():
        pipe.fit(X_tr, y_tr)

        pred = pipe.predict(X_te)
        f1 = f1_score(y_te, pred, average="macro")
        in_rec = recall_score(y_te, pred, labels=[SMISHING], average="macro",
                              zero_division=0)

        probe_pred = pipe.predict(probe_texts)
        for probe, p in zip(probes, probe_pred):
            probe["pred"] = p

        scams = [p for p in probes if p["label"] == SMISHING]
        out_rec = sum(p["pred"] != HAM for p in scams) / len(scams)
        non_en = [p for p in scams if p["language"] in ("ar", "arabizi")]
        non_en_rec = sum(p["pred"] != HAM for p in non_en) / len(non_en)

        rows.append({
            "family": name, "in_f1": f1, "in_recall": in_rec,
            "probe_recall": out_rec, "non_en_recall": non_en_rec,
            "gap": out_rec - in_rec,
        })
        print(f"{name:<16} {f1:>11.3f} {in_rec:>12.3f} | "
              f"{out_rec:>9.0%} {non_en_rec:>10.0%} {out_rec - in_rec:>+7.0%}")

    print("-" * len(header))
    best_in = max(rows, key=lambda r: r["in_f1"])
    best_out = max(rows, key=lambda r: r["non_en_recall"])
    spread_in = max(r["in_f1"] for r in rows) - min(r["in_f1"] for r in rows)
    spread_out = (max(r["non_en_recall"] for r in rows)
                  - min(r["non_en_recall"] for r in rows))

    print(f"\nbest in-distribution:      {best_in['family']} (F1 {best_in['in_f1']:.3f})")
    print(f"best on Arabic/Arabizi:    {best_out['family']} "
          f"({best_out['non_en_recall']:.0%})")
    print(f"\nspread across families, in-distribution:  {spread_in:.3f} macro F1")
    print(f"spread across families, Arabic/Arabizi:   {spread_out:.0%} recall")
    print("\nReading: if capacity were the limitation, the neural network would pull")
    print("away from the linear models on the out-of-distribution column. Compare the")
    print("two spreads - a large in-distribution spread with a flat, uniformly poor")
    print("Arabic column is the signature of a data problem, not a capacity problem.")

    out = Path(__file__).resolve().parent / "model_families.json"
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
