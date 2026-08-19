"""Train the from-scratch transformer and test whether it closes the transfer gap.

Reports the same two numbers as every other model here - in-distribution and on
the Lebanese probes - plus the diagnostic that actually explains the result: the
share of characters in each probe that the training corpus never contained.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, f1_score, recall_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dataset import CLASSES, HAM, SMISHING, load  # noqa: E402
from transformer import (  # noqa: E402
    SmishingTransformer, Vocab, encode_batch, train,
)

PROBES = Path(__file__).resolve().parent / "lebanon_probes.jsonl"
SEED = 42


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    messages = load()
    X = np.array([m.text for m in messages])
    y = np.array([CLASSES.index(m.label) for m in messages])

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    # Carve a validation slice out of train for model selection, so the test
    # split stays untouched.
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tr, y_tr, test_size=0.15, random_state=SEED, stratify=y_tr
    )

    vocab = Vocab.build(list(X_tr))
    print("CHARACTER-LEVEL TRANSFORMER, TRAINED FROM SCRATCH")
    print("=" * 74)
    print(f"train {len(X_tr)} / val {len(X_va)} / test {len(X_te)}")
    print(f"vocabulary: {len(vocab)} characters (built from the training split only)\n")

    Xtr, Xva, Xte = (encode_batch(vocab, list(a)) for a in (X_tr, X_va, X_te))
    ytr, yva, yte = (torch.tensor(a, dtype=torch.long) for a in (y_tr, y_va, y_te))

    # ham is 81% of the corpus; without weighting the model can score well
    # overall while never predicting smishing at all.
    counts = np.bincount(y_tr, minlength=len(CLASSES))
    weight = torch.tensor(counts.sum() / (len(CLASSES) * counts), dtype=torch.float)

    model = SmishingTransformer(len(vocab), len(CLASSES))
    print(f"  parameters: {model.n_params():,}")
    print("  training:")
    model = train(model, Xtr, ytr, Xva, yva, weight)

    model.eval()
    with torch.no_grad():
        pred = model(Xte).argmax(1).numpy()

    f1 = f1_score(y_te, pred, average="macro")
    smish = CLASSES.index(SMISHING)
    in_rec = recall_score(y_te, pred, labels=[smish], average="macro", zero_division=0)
    print(f"\n  in-distribution: macro F1 {f1:.3f}, smishing recall {in_rec:.3f}")
    print("\n" + classification_report(
        y_te, pred, labels=list(range(len(CLASSES))), target_names=list(CLASSES),
        digits=3, zero_division=0,
    ))

    # ------------------------------------------------------------- the probes
    with PROBES.open(encoding="utf-8") as fh:
        probes = [json.loads(line) for line in fh if line.strip()]
    with torch.no_grad():
        probe_pred = model(encode_batch(vocab, [p["text"] for p in probes])).argmax(1).numpy()
    for probe, p in zip(probes, probe_pred):
        probe["pred"] = CLASSES[p]
        probe["unk_rate"] = vocab.unk_rate(probe["text"])

    print("OUT OF DISTRIBUTION: Lebanese probes")
    print("-" * 74)
    print(f"{'language':<10} {'scam recall':>12} {'false alarms':>13} {'unseen chars':>14}")
    print("-" * 74)
    for lang in ("en", "ar", "arabizi"):
        scams = [p for p in probes if p["language"] == lang and p["label"] == SMISHING]
        hams = [p for p in probes if p["language"] == lang and p["label"] == HAM]
        rec = sum(p["pred"] != HAM for p in scams) / len(scams)
        fp = sum(p["pred"] != HAM for p in hams) / len(hams)
        unk = np.mean([p["unk_rate"] for p in scams + hams])
        print(f"{lang:<10} {rec:>11.0%} {fp:>12.0%} {unk:>13.0%}")

    all_scams = [p for p in probes if p["label"] == SMISHING]
    all_ham = [p for p in probes if p["label"] == HAM]
    out_rec = sum(p["pred"] != HAM for p in all_scams) / len(all_scams)
    out_fp = sum(p["pred"] != HAM for p in all_ham) / len(all_ham)
    print("-" * 74)
    print(f"{'OVERALL':<10} {out_rec:>11.0%} {out_fp:>12.0%}")
    print(f"\ntransfer gap: {out_rec - in_rec:+.0%} "
          f"(in-distribution {in_rec:.0%} -> probes {out_rec:.0%})")

    ar_unk = np.mean([vocab.unk_rate(p["text"]) for p in probes if p["language"] == "ar"])
    print(f"\nThe explanation is in the last column: {ar_unk:.0%} of the characters in "
          f"the Arabic\nprobes never appeared in training, so their embeddings were never "
          f"updated from\ninitialisation. The model is not reasoning about those messages "
          f"at all.")
    print("\nArchitecture was never the bottleneck. What a pretrained multilingual model")
    print("would add here is not attention - it is having seen Arabic before, which this")
    print("corpus cannot supply. That remains untested and is stated as future work.")

    out = Path(__file__).resolve().parent / "transformer_results.json"
    out.write_text(json.dumps({
        "params": model.n_params(), "vocab": len(vocab),
        "in_dist_macro_f1": f1, "in_dist_smishing_recall": float(in_rec),
        "probe_recall": out_rec, "probe_false_alarms": out_fp,
        "per_language": {
            lang: {
                "recall": sum(
                    p["pred"] != HAM for p in probes
                    if p["language"] == lang and p["label"] == SMISHING
                ) / max(1, sum(
                    1 for p in probes
                    if p["language"] == lang and p["label"] == SMISHING
                )),
                "mean_unk_rate": float(np.mean(
                    [p["unk_rate"] for p in probes if p["language"] == lang]
                )),
            }
            for lang in ("en", "ar", "arabizi")
        },
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
