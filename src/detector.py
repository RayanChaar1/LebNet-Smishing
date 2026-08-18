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
            rule = score_message(text)
            asks = rule.explicit_ask or "url" in rule.signals

            # English is an ensemble of the two components, because measurement
            # showed each failing in a different direction:
            #
            #  * The classifier over-flagged legitimate bills, receipts, telecom
            #    notices and real OTP texts - the training corpus taught it that
            #    "institution + money + numbers" is spam. So its verdict is kept
            #    only when the message actually demands something or carries a
            #    link. A statement of fact is not a scam.
            #  * The classifier also under-flagged the recruitment and currency
            #    lures, which its English training data never contained. The rule
            #    scorer catches those, so a rule hit can flag on its own.
            # A bare link must not carry the flag on its own when the message
            # otherwise reads as a genuine notice: real delivery, appointment and
            # OTP texts all contain links. Only an actual demand overrides that.
            informational = rule.benign and not rule.explicit_ask
            # The same benign veto the rule path applies. Dropping it here when
            # this branch became an ensemble re-introduced false alarms on real
            # delivery notices and payment receipts, which carry a link but
            # demand nothing. Kept identical to the rule-path condition so the
            # two halves of the system cannot disagree about what "benign" means.
            vetoed = rule.benign and not rule.explicit_ask and rule.score < 4
            classifier_says_scam = label != HAM and asks and not vetoed and not informational
            if classifier_says_scam:
                flagged, reasons, label_out = True, [label], label
            elif rule.is_scam:
                flagged, reasons, label_out = True, rule.signals, "smishing"
            else:
                flagged, reasons, label_out = False, [], HAM

            return Verdict(
                flagged=flagged, label=label_out, language=language,
                method="classifier+rules", reasons=reasons,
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
