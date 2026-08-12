"""Load and clean the Mendeley SMS phishing dataset.

Source: https://data.mendeley.com/datasets/f45bkkt8pr/1
5,971 English SMS messages labelled ham / spam / smishing, plus URL, EMAIL and
PHONE indicator columns.

Three problems in the published file are handled here rather than silently
inherited:

1. Label casing is inconsistent ("Smishing" 616 + "smishing" 22, "spam" 466 +
   "Spam" 23). Left as-is these become six classes instead of three.
2. The text contains literal U+FFFD replacement characters - the corruption
   happened upstream, before publication. Currency amounts are the main
   casualty ("�305.96" was "£305.96"), and a currency figure is exactly
   the kind of signal a scam detector wants, so their positions are preserved
   as an explicit token rather than dropped.
3. The three indicator columns are strings "Yes"/"No", not booleans.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "Dataset_5971.csv"

# The three real classes, after case folding.
HAM, SPAM, SMISHING = "ham", "spam", "smishing"
CLASSES = (HAM, SPAM, SMISHING)

# U+FFFD stands in for a character destroyed before publication - most often a
# currency symbol. Replacing it with a marker keeps "money is mentioned here"
# available to the model instead of throwing the signal away.
CORRUPT_CHAR = "�"
CURRENCY_MARKER = " CURRENCYTOK "


@dataclass
class Message:
    text: str
    label: str
    has_url: bool
    has_email: bool
    has_phone: bool
    corrupt_chars: int

    @property
    def is_scam(self) -> bool:
        """Binary view: smishing is the class that actually causes harm."""
        return self.label == SMISHING


def _yes(value: str) -> bool:
    return value.strip().casefold() == "yes"


def clean_text(text: str) -> tuple[str, int]:
    """Normalise whitespace and mark positions destroyed upstream."""
    corrupt = text.count(CORRUPT_CHAR)
    # A digit next to the corrupted character means it was almost certainly a
    # currency symbol; keep that as a feature the model can use.
    text = re.sub(rf"{CORRUPT_CHAR}+(?=\s*\d)", CURRENCY_MARKER, text)
    text = text.replace(CORRUPT_CHAR, " ")
    return re.sub(r"\s+", " ", text).strip(), corrupt


def load(path: Path = RAW_CSV) -> list[Message]:
    if not path.exists():
        raise SystemExit(
            f"missing {path}\nDownload Dataset_5971.zip from "
            "https://data.mendeley.com/datasets/f45bkkt8pr/1 and unzip it there."
        )

    messages: list[Message] = []
    with path.open(encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            label = (row["LABEL"] or "").strip().casefold()
            if label not in CLASSES:
                continue  # skip any row whose label isn't one of the three
            text, corrupt = clean_text(row["TEXT"] or "")
            if not text:
                continue
            messages.append(
                Message(
                    text=text,
                    label=label,
                    has_url=_yes(row.get("URL", "")),
                    has_email=_yes(row.get("EMAIL", "")),
                    has_phone=_yes(row.get("PHONE", "")),
                    corrupt_chars=corrupt,
                )
            )
    return messages


def main() -> None:
    import collections

    messages = load()
    print(f"loaded {len(messages)} messages\n")

    counts = collections.Counter(m.label for m in messages)
    print(f"{'class':<10} {'n':>6} {'share':>7} {'has_url':>8} {'avg_len':>8}")
    print("-" * 44)
    for label in CLASSES:
        subset = [m for m in messages if m.label == label]
        url_rate = sum(m.has_url for m in subset) / len(subset)
        avg_len = sum(len(m.text) for m in subset) / len(subset)
        print(
            f"{label:<10} {counts[label]:>6} {counts[label] / len(messages):>6.1%} "
            f"{url_rate:>7.1%} {avg_len:>8.0f}"
        )

    corrupted = [m for m in messages if m.corrupt_chars]
    print(f"\nmessages containing upstream-corrupted characters: {len(corrupted)}"
          f" ({len(corrupted) / len(messages):.1%})")
    by_label = collections.Counter(m.label for m in corrupted)
    print("  by class:", dict(by_label))

    print("\nsample smishing messages:")
    for m in [m for m in messages if m.label == SMISHING][:4]:
        print(f"  - {m.text[:110]}")


if __name__ == "__main__":
    main()
