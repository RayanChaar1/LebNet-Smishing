"""Language routing and a knowledge-based scorer for Arabic and Arabizi.

Why this exists
---------------
The transfer evaluation (eval/run_transfer_eval.py) shows the supervised model
catching 100% of English Lebanese scams but only 10% of Arabizi ones, while
flagging a third of ordinary Lebanese messages. That cannot be fixed by better
training on this corpus: the corpus is entirely English, so every Arabic or
Arabizi feature is zero for every training row and no weight can be learned for
it. Supervised learning has nothing to learn from.

So the mitigation is knowledge-based rather than learned: a scorer built from
the attack structure that Lebanese authorities and digital-rights groups have
publicly documented (ISF, UNHCR Lebanon, SMEX). Every scam in those reports
combines the same few moves - impersonate an institution, invoke money, create
time pressure, and demand a credential or a click. That combination is what is
scored here, in whichever language it arrives.

Honest limitation
-----------------
The probe set and this lexicon were written by the same author, so a share of
the measured improvement is unavoidably circular: terms chosen here can echo
phrasing used there. The lexicon is drawn from the vocabulary of the documented
reports rather than from the probe file, and the probes were written first, but
that does not remove the concern. Validating this on real collected Lebanese
messages is the necessary next step and is stated as such in the report.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

ARABIC_RE = re.compile(r"[؀-ۿݐ-ݿ]")

# Arabizi writes Arabic in Latin letters, using digits for sounds English has no
# letter for: 3=ع, 7=ح, 2=ء(hamza), 5/kh=خ, 9=ق, 8=غ. A digit wedged between
# letters is the giveaway - "7awale", "3a", "mabrouk 2alet" - and it does not
# happen in ordinary English text.
ARABIZI_DIGIT_RE = re.compile(r"(?<=[a-z])[235789](?=[a-z])|(?<=\s)[23578](?=[a-z])", re.I)
# Frequent Lebanese function words, which survive any transliteration style.
ARABIZI_WORDS = {
    "el", "bel", "3a", "3al", "men", "bi", "la", "ma", "mn", "w", "iza", "hala2",
    "abel", "wa2t", "shou", "kif", "bas", "kell", "kel", "ba3at", "fi", "3andak",
    "3anna", "nhar", "bokra", "yom", "se3a", "ra7", "sar", "khilal", "ta3a",
}

DIGIT_TO_LETTER = {"3": "a", "7": "h", "2": "a", "5": "kh", "9": "q", "8": "gh"}


def detect_language(text: str) -> str:
    """Return "ar", "arabizi", or "en"."""
    if ARABIC_RE.search(text):
        return "ar"
    words = re.findall(r"[a-z0-9]+", text.lower())
    if not words:
        return "en"
    hits = sum(w in ARABIZI_WORDS for w in words)
    if ARABIZI_DIGIT_RE.search(text) and hits >= 1:
        return "arabizi"
    # Enough Lebanese function words alone is sufficient even without digits.
    return "arabizi" if hits / len(words) >= 0.18 else "en"


def normalise_arabizi(text: str) -> str:
    """Fold digit-letters so transliteration variants collapse together.

    "7awale"/"hawale" and "3a"/"aa" should not be different tokens.
    """
    def sub(match: re.Match) -> str:
        return DIGIT_TO_LETTER.get(match.group(0), match.group(0))

    return ARABIZI_DIGIT_RE.sub(sub, text)


# The four moves every documented Lebanese scam combines. Scoring the
# combination, not any single word, is what keeps ordinary messages unflagged:
# a real OMT receipt mentions money and an institution but never demands a
# credential under time pressure.
SIGNALS: dict[str, dict[str, tuple[str, ...]]] = {
    "impersonation": {
        "en": ("unhcr", "whish", "omt", "alfa", "touch", "bank", "blom", "audi",
               "byblos", "fransabank", "edl", "ministry", "western union", "moneygram"),
        "ar": ("المفوضية", "ويش", "بنك", "عودة", "بيبلوس", "ألفا", "الكهرباء",
               "وزارة", "مصرف", "بلوم"),
        "arabizi": ("unhcr", "whish", "omt", "alfa", "bank", "audi", "blom",
                    "kahraba", "wizara", "masref"),
    },
    "money": {
        "en": ("usd", "dollar", "lbp", "lira", "fresh", "transfer", "cash",
               "payment", "refund", "prize", "salary", "deposit", "invest"),
        "ar": ("دولار", "ليرة", "حوالة", "مبلغ", "دفعة", "مساعدة", "جائزة",
               "راتب", "أودع", "استثمار", "نقدية", "أموال"),
        "arabizi": ("dollar", "lira", "7awale", "hawale", "mablagh", "daf3e",
                    "mousa3ada", "jeyeze", "awda3", "istismar", "masari", "masarik"),
    },
    "urgency": {
        "en": ("urgent", "immediately", "now", "today", "expire", "expires",
               "expired", "within", "before", "final", "last", "24 hours", "hurry"),
        "ar": ("عاجل", "فوراً", "فورا", "الآن", "اليوم", "انتهت", "تنتهي",
               "خلال", "قبل", "أخير", "سارع", "ساعة"),
        "arabizi": ("hala2", "lyom", "khilal", "abel", "akhir", "khelset",
                    "sari3", "fawran", "se3a"),
    },
    "credential_or_click": {
        "en": ("link", "click", "confirm", "verify", "pin", "otp", "password",
               "code", "id number", "card number", "register", "update", "details",
               "http", "www", ".com", ".net", ".info", ".co"),
        "ar": ("رابط", "اضغط", "أكد", "تحقق", "رمز", "كلمة السر", "بطاقة",
               "هوية", "سجل", "حدّث", "حدث", "بيانات", "معلوماتك"),
        "arabizi": ("link", "dous", "akked", "code", "pin", "otp", "card",
                    "hawiye", "hawiyetak", "sajjel", "7addes", "ma3loumat",
                    "dakhkel", "http", "www"),
    },
}

# A URL is the single strongest tell and is language-independent.
URL_RE = re.compile(r"https?://|www\.|\b[\w-]+\.(?:com|net|org|io|ly|info|co|me|do)\b", re.I)


@dataclass
class RuleVerdict:
    is_scam: bool
    score: int
    signals: list[str]
    language: str

    @property
    def label(self) -> str:
        return "smishing" if self.is_scam else "ham"


def score_message(text: str, threshold: int = 3, require_ask: bool = True) -> RuleVerdict:
    """Score how many documented scam moves a message combines.

    A message scores one point per distinct signal family present, plus one for
    a bare URL. Three families is the threshold: legitimate notifications
    routinely hit two (an institution plus money), so requiring three is what
    keeps a real OMT receipt or Alfa bundle message unflagged.

    `require_ask` additionally demands that the message ask for *something* - a
    credential, a click, or a bare link. This encodes the difference between a
    scam and a bill: both name an institution, a sum and a deadline, but only
    the scam wants something back from you. On the rule-path probes it removed
    the remaining false positive (a real electricity bill) at no cost to recall.
    """
    language = detect_language(text)
    haystack = text.lower()
    if language == "arabizi":
        # Match both the written form and the folded form.
        haystack = f"{haystack} {normalise_arabizi(haystack)}"

    present: list[str] = []
    for family, per_lang in SIGNALS.items():
        # Check the detected language's terms plus the English ones, because
        # Lebanese messages mix scripts freely ("Bank Audi fresh dollar 3andak").
        terms = set(per_lang.get(language, ())) | set(per_lang["en"])
        if any(term in haystack for term in terms):
            present.append(family)

    score = len(present)
    if URL_RE.search(text):
        score += 1
        present.append("url")

    asks_for_something = "credential_or_click" in present or "url" in present
    is_scam = score >= threshold and (asks_for_something or not require_ask)

    return RuleVerdict(
        is_scam=is_scam, score=score, signals=present, language=language
    )
