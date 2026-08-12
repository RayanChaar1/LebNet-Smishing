"""The deployed detector: routes each message to whichever method can judge it.

English goes to the supervised classifier, which measured 100% recall on English
Lebanese scams. Arabic and Arabizi go to the knowledge-based scorer, because the
training corpus contains no Arabic at all and the classifier demonstrably cannot
judge those messages - see src/lebanese.py for why supervised learning is not an
option there.

This is a stopgap architecture, and named as one. The right fix is labelled
Lebanese message data; until that exists, routing at least means each message is
handled by a component that has some basis for an opinion about it.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

from dataset import HAM
from lebanese import RuleVerdict, detect_language, score_message

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "smishing_clf.pkl"


@dataclass
class Verdict:
    flagged: bool
    label: str
    language: str
    method: str
    reasons: list[str]

    def explain(self) -> str:
        if not self.flagged:
            return "No scam pattern detected."
        if self.method == "rules":
            pretty = {
                "impersonation": "claims to be a bank, wallet service or agency",
                "money": "mentions money, a transfer or a prize",
                "urgency": "pressures you to act immediately",
                "credential_or_click": "asks for a code, ID, card or a click",
                "url": "contains a link",
            }
            return "Warning - this message " + "; ".join(
                pretty.get(r, r) for r in self.reasons if r in pretty
            ) + "."
        return f"Warning - classified as {self.label} by the trained model."


class Detector:
    def __init__(self, model_path: Path = MODEL):
        self.pipeline = None
        if model_path.exists():
            with model_path.open("rb") as fh:
                self.pipeline = pickle.load(fh)["pipeline"]

    def predict(self, text: str) -> Verdict:
        language = detect_language(text)

        if language == "en" and self.pipeline is not None:
            label = str(self.pipeline.predict([text])[0])
            return Verdict(
                flagged=label != HAM, label=label, language=language,
                method="classifier", reasons=[label],
            )

        verdict: RuleVerdict = score_message(text)
        return Verdict(
            flagged=verdict.is_scam, label=verdict.label, language=language,
            method="rules", reasons=verdict.signals,
        )


def main() -> None:
    detector = Detector()
    samples = [
        "Whish: fi 7awale 250 dollar 3am tentazrak. Fout 3al link w 7ott el PIN taba3 wallet-ak.",
        "Wselet 7awaltak 150 dollar 3a OMT. El reference 8842190. Shoukran.",
        "تنبيه من البنك: تم تعليق حسابك. أكد هويتك فوراً عبر الرابط وإلا ستفقد حسابك.",
        "ماما قالت لا تنسى تمرق عالفرمشية وتجبلها دوا الضغط.",
        "BankOfAmerica Alert 137943. Please follow http://bit.do/cgjK and re-activate",
        "Hi, are we still meeting at the office tomorrow at 9?",
    ]
    for text in samples:
        v = detector.predict(text)
        mark = "SCAM" if v.flagged else "ok  "
        print(f"[{mark}] ({v.language:<7} via {v.method:<10}) {text[:58]}")
        print(f"         {v.explain()}\n")


if __name__ == "__main__":
    main()
