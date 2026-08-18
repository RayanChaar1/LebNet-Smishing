"""Smishing classifier: feature pipeline plus the candidate models.

Design notes
------------
*Which error is costly.* A missed smishing message can cost a user money they
cannot replace; a false alarm on a real message is an annoyance. So the headline
metric is **recall on the smishing class**, with precision watched to make sure
the model isn't just crying wolf.

*Why character n-grams.* Scam text is deliberately obfuscated ("b4nk",
"Wh1sh", "acc0unt", spaced-out letters). Word features miss those; character
n-grams catch them, and they also give partial robustness to Arabizi later on.

*Why the numeric features.* URL presence alone separates the classes sharply in
this corpus (0.2% of ham vs 15-20% of scam classes), and scam texts run about
twice as long as ham. Those signals are cheap and language-independent, which
matters for the cross-language transfer test.
"""

from __future__ import annotations

import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.svm import LinearSVC

URGENCY_WORDS = (
    "urgent", "immediately", "now", "expire", "expires", "suspend", "suspended",
    "blocked", "verify", "confirm", "click", "claim", "win", "won", "winner",
    "free", "prize", "reward", "refund", "alert", "warning", "act", "final",
)


class HandcraftedFeatures(BaseEstimator, TransformerMixin):
    """Cheap, language-independent signals extracted straight from the text.

    Deliberately not word-based: these are the features expected to survive when
    the same detector meets Arabic or Arabizi text, so they are kept separate
    from the TF-IDF blocks to make that contribution measurable.
    """

    URL_RE = re.compile(r"https?://|www\.|\b\w+\.(?:com|net|org|io|ly|do|me|info)\b", re.I)
    PHONE_RE = re.compile(r"\b\d{5,}\b")
    MONEY_RE = re.compile(r"CURRENCYTOK|[$£€]|\b\d+[.,]\d{2}\b|\b(?:usd|lbp|eur|gbp)\b", re.I)

    def fit(self, X, y=None):  # noqa: N803
        return self

    def transform(self, X):  # noqa: N803
        rows = []
        for text in X:
            n = max(len(text), 1)
            words = text.split()
            lower = text.lower()
            rows.append([
                len(text),
                len(words),
                sum(c.isdigit() for c in text) / n,
                sum(c.isupper() for c in text) / n,
                sum(not c.isalnum() and not c.isspace() for c in text) / n,
                text.count("!"),
                1.0 if self.URL_RE.search(text) else 0.0,
                1.0 if self.PHONE_RE.search(text) else 0.0,
                1.0 if self.MONEY_RE.search(text) else 0.0,
                sum(w in lower for w in URGENCY_WORDS),
                # Fraction of words in ALL CAPS - shouting is a scam tell.
                sum(w.isupper() and len(w) > 2 for w in words) / max(len(words), 1),
            ])
        return np.asarray(rows, dtype=np.float64)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([
            "char_count", "word_count", "digit_ratio", "upper_ratio",
            "punct_ratio", "exclamations", "has_url", "has_long_number",
            "has_money", "urgency_words", "allcaps_word_ratio",
        ])


FEATURE_BLOCKS = ("word", "char", "handcrafted")


def build_features(blocks: tuple[str, ...] = FEATURE_BLOCKS) -> FeatureUnion:
    """Assemble the feature union.

    `blocks` selects which groups to include; it exists so eval/run_ablations.py
    can measure what each one actually contributes rather than assuming.
    """
    available = {
        "word": ("word", TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True,
            strip_accents="unicode",
        )),
        # Character n-grams inside word boundaries catch obfuscation and
        # transliteration that word features cannot see.
        "char": ("char", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True,
            lowercase=True,
        )),
        "handcrafted": ("handcrafted", Pipeline([
            ("extract", HandcraftedFeatures()),
            # MaxAbs keeps the matrix sparse-compatible and non-negative, which
            # MultinomialNB requires.
            ("scale", MaxAbsScaler()),
        ])),
    }
    unknown = set(blocks) - set(available)
    if unknown:
        raise ValueError(f"unknown feature blocks: {sorted(unknown)}")
    return FeatureUnion([available[b] for b in blocks])


def candidate_models() -> dict[str, Pipeline]:
    """The three classical baselines, all with balanced class weights.

    `class_weight="balanced"` matters because ham is 81% of the corpus; without
    it a model can score well overall while missing most scams.
    """
    return {
        "naive_bayes": Pipeline([
            ("features", build_features()),
            ("clf", MultinomialNB(alpha=0.1)),
        ]),
        "logreg": Pipeline([
            ("features", build_features()),
            ("clf", LogisticRegression(
                max_iter=2000, C=10.0, class_weight="balanced",
            )),
        ]),
        "linear_svm": Pipeline([
            ("features", build_features()),
            ("clf", LinearSVC(C=1.0, class_weight="balanced")),
        ]),
    }
