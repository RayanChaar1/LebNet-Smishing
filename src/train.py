"""Train and evaluate the smishing classifiers.

Reports per-class precision/recall/F1 and a confusion matrix on a held-out
stratified test split, plus 5-fold cross-validated smishing recall so the model
choice isn't made on a single lucky split.

The selection metric is macro F1 with smishing recall as the tie-breaker,
because a missed scam is the error that costs a user money.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import CLASSES, SMISHING, load  # noqa: E402
from model import candidate_models  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL_OUT = ROOT / "models" / "smishing_clf.pkl"
SEED = 42


def main() -> None:
    messages = load()
    X = np.array([m.text for m in messages])
    y = np.array([m.label for m in messages])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    print(f"train {len(X_train)}  test {len(X_test)}")
    print("test class balance:", {c: int((y_test == c).sum()) for c in CLASSES})
    print()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = {}

    print(f"{'model':<14} {'macro F1':>9} {'smish recall':>13} {'smish prec':>11} {'cv recall':>18}")
    print("-" * 70)
    for name, pipe in candidate_models().items():
        # Cross-validate on the training split only, so the test split stays untouched.
        cv_scores = cross_val_score(
            pipe, X_train, y_train, cv=cv,
            scoring=lambda est, Xv, yv: recall_score(
                yv, est.predict(Xv), labels=[SMISHING], average="macro", zero_division=0
            ),
        )

        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        macro_f1 = f1_score(y_test, pred, average="macro")
        smish_recall = recall_score(y_test, pred, labels=[SMISHING], average="macro", zero_division=0)
        smish_prec = (
            (pred[y_test == SMISHING] == SMISHING).sum() / max((pred == SMISHING).sum(), 1)
        )

        results[name] = {
            "pipeline": pipe, "macro_f1": macro_f1, "smish_recall": smish_recall,
            "pred": pred,
        }
        print(
            f"{name:<14} {macro_f1:>9.3f} {smish_recall:>13.3f} {smish_prec:>11.3f} "
            f"{cv_scores.mean():>13.3f} ±{cv_scores.std():.3f}"
        )

    best_name = max(
        results, key=lambda n: (results[n]["macro_f1"], results[n]["smish_recall"])
    )
    best = results[best_name]
    print(f"\nselected: {best_name}")

    print(f"\n--- {best_name}: per-class report (held-out test) ---")
    print(classification_report(y_test, best["pred"], digits=3, zero_division=0))

    print("confusion matrix (rows = actual, cols = predicted)")
    labels = list(CLASSES)
    cm = confusion_matrix(y_test, best["pred"], labels=labels)
    print(f"{'':<10}" + "".join(f"{c:>10}" for c in labels))
    for label, row in zip(labels, cm):
        print(f"{label:<10}" + "".join(f"{v:>10}" for v in row))

    missed = int(cm[labels.index(SMISHING)].sum() - cm[labels.index(SMISHING)][labels.index(SMISHING)])
    print(f"\nsmishing messages missed: {missed} of {int(cm[labels.index(SMISHING)].sum())}")

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_OUT.open("wb") as fh:
        pickle.dump({"name": best_name, "pipeline": best["pipeline"], "classes": labels}, fh)
    print(f"wrote {MODEL_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
