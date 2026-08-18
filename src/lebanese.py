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
from functools import lru_cache

ARABIC_RE = re.compile(r"[؀-ۿݐ-ݿ]")

# Arabizi writes Arabic in Latin letters, using digits for sounds English has no
# letter for: 3=ع, 7=ح, 2=ء(hamza), 5/kh=خ, 9=ق, 8=غ. A digit wedged between
# letters is the giveaway - "7awale", "3a", "mabrouk 2alet" - and it does not
# happen in ordinary English text.
# Matches a digit-letter between letters ("7awale" mid-word) or at the start of a
# word ("7awale", "3a"). The word-initial case was missing, so terms beginning
# with a digit-letter never produced an Arabizi variant at all.
ARABIZI_DIGIT_RE = re.compile(
    r"(?<=[a-z])[235789](?=[a-z])|(?<![a-z0-9])[23578](?=[a-z])", re.I
)
# Frequent Lebanese function words, which survive any transliteration style.
ARABIZI_WORDS = {
    "el", "bel", "3a", "3al", "men", "bi", "la", "ma", "mn", "w", "iza", "hala2",
    "abel", "wa2t", "shou", "kif", "bas", "kell", "kel", "ba3at", "fi", "3andak",
    "3anna", "nhar", "bokra", "yom", "se3a", "ra7", "sar", "khilal", "ta3a",
}

DIGIT_TO_LETTER = {"3": "a", "7": "h", "2": "a", "5": "kh", "9": "q", "8": "gh"}


# ---------------------------------------------------------------------------
# Normalisation for matching.
#
# Added after red-teaming (eval/run_adversarial.py) showed the scorer was
# trivially evadable. Every term table below matches on exact substrings, so any
# surface change defeated it: a single Arabic diacritic evaded 67% of the time,
# leetspeak 28%, spelled-out domains 31%. None of those alter what a human reads,
# which is the definition of an evasion rather than a different message.
#
# Matching therefore runs on a normalised copy. The original text is untouched
# and is still what the user sees.
# ---------------------------------------------------------------------------

# Harakat, tatweel and other marks that carry no lexical weight here.
ARABIC_DIACRITICS_RE = re.compile(r"[ً-ْـٰٓ-ٕ]")
ARABIC_FOLD = str.maketrans({
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",   # alef variants
    "ة": "ه",                                   # taa marbuta
    "ى": "ي",                                   # alef maqsura
    "ؤ": "و", "ئ": "ي",
})

# Cyrillic and Greek characters that render identically to Latin ones.
HOMOGLYPH_FOLD = str.maketrans({
    "а": "a", "с": "c", "е": "e", "о": "o", "р": "p", "х": "x", "у": "y",
    "ѕ": "s", "і": "i", "ј": "j", "ᴏ": "o", "ο": "o", "ε": "e", "ρ": "p",
})

ZERO_WIDTH_RE = re.compile(r"[​-‏⁠﻿­]")
# Leet digits, undone only inside an alphabetic run: "b4nk" is an evasion,
# "250 USD" is the amount and must survive.
LEET_IN_WORD_RE = re.compile(r"(?<=[a-z])[013457](?=[a-z])", re.I)
LEET_FOLD = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t"}
# "P I N", "v e r i f y" - single letters separated by spaces.
SPACED_LETTERS_RE = re.compile(r"\b(?:[a-z]\s){2,}[a-z]\b", re.I)
# "bit dot ly", "example dot com" - a spelled-out domain.
SPELLED_DOT_RE = re.compile(r"\b\w+\s+(?:dot|nokta|نقطة)\s+(?:com|net|org|io|ly|info|co|me|do)\b", re.I)


def normalise_for_matching(text: str) -> str:
    """Fold away surface-level evasions before any term matching."""
    out = ZERO_WIDTH_RE.sub("", text)
    out = out.translate(HOMOGLYPH_FOLD)
    out = ARABIC_DIACRITICS_RE.sub("", out)
    out = out.translate(ARABIC_FOLD)
    out = SPACED_LETTERS_RE.sub(lambda m: m.group(0).replace(" ", ""), out)
    out = LEET_IN_WORD_RE.sub(lambda m: LEET_FOLD.get(m.group(0), m.group(0)), out)
    return re.sub(r"\s+", " ", out)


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
    # Institutions Lebanese scams impersonate: the two telecoms, the money
    # transfer and wallet services, the major banks, the utility, the couriers,
    # and the aid agencies. Kept as one deliberately complete list rather than
    # grown one name at a time whenever a probe slipped through.
    "impersonation": {
        "en": ("unhcr", "unicef", "wfp", "whish", "omt", "bob finance", "alfa",
               "touch", "ogero", "bank", "blom", "audi", "byblos", "fransabank",
               "bankmed", "sgbl", "credit libanais", "edl", "electricite du liban",
               "ministry", "western union", "moneygram", "aramex", "libanpost",
               "dhl", "customs", "isf", "internal security"),
        "ar": ("المفوضية", "يونيسف", "ويش", "بنك", "عودة", "بيبلوس", "ألفا",
               "تاتش", "أوجيرو", "الكهرباء", "كهرباء لبنان", "وزارة", "مصرف",
               "بلوم", "بنكمد", "أرامكس", "ليبان بوست", "الجمارك", "قوى الأمن"),
        "arabizi": ("unhcr", "whish", "omt", "alfa", "touch", "ogero", "bank",
                    "audi", "blom", "byblos", "kahraba", "wizara", "masref",
                    "aramex", "libanpost", "jamerek"),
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
               "http", "www", ".com", ".net", ".info", ".co",
               # Reply-to-enrol is the recruitment lure's only "ask".
               "reply", "send amount", "send work", "send start", "interested"),
        "ar": ("رابط", "اضغط", "أكد", "تحقق", "رمز", "كلمة السر", "بطاقة",
               "هوية", "سجل", "حدّث", "حدث", "بيانات", "معلوماتك",
               "أرسل", "ابعت", "حوّل", "حول المبلغ"),
        "arabizi": ("link", "dous", "akked", "code", "pin", "otp", "card",
                    "hawiye", "hawiyetak", "sajjel", "7addes", "ma3loumat",
                    "dakhkel", "http", "www", "ba3at", "7awwel"),
    },
    # The recruitment lure (ISF's documented remote-work scheme) impersonates
    # nobody and sends no link, so it could never reach a threshold built around
    # those. Its own tell is an unsolicited earnings offer.
    "recruitment": {
        "en": ("hiring", "job", "vacancy", "position", "work from home", "remote work",
               "part time", "online task", "no experience", "earn", "earning",
               "daily income", "per day", "per task", "paid task", "selected your number"),
        "ar": ("نوظف", "وظيفة", "عمل عن بعد", "من المنزل", "دوام جزئي", "مهمة",
               "اربح", "أرباح", "لا حاجة لخبرة", "يومياً", "اخترنا", "تم اختيار رقمك"),
        "arabizi": ("shaghel", "shughl", "wazife", "part time", "online", "men el bet",
                    "erba7", "arba7", "mouhimma", "madfou3a", "bel yom",
                    "nte5abna", "ekhtarna"),
    },
    # A threat against an account the recipient already has. This is its own move:
    # it needs no institution name and no sum of money ("your account has been
    # suspended, verify your identity"), so folding it into impersonation left a
    # whole class of message scoring only two signals.
    "account_threat": {
        "en": ("account has been", "account is", "suspended", "blocked", "frozen",
               "terminated", "deactivated", "lose access", "disconnected",
               "will be closed", "unusual activity", "unauthorised", "unauthorized"),
        "ar": ("تم تعليق", "معلق", "محجوب", "مجمد", "سيتم قطع", "سيتم إغلاق",
               "نشاط غير معتاد", "ستفقد", "إلغاء حسابك"),
        "arabizi": ("m3allaq", "ma7joub", "mjammad", "ra7 yet2ta3", "ra7 yesakker",
                    "nashat ghayr mou3tad", "tekhsar el wousoul"),
    },
    # "Send the money first and we will send it back" - the currency-exchange and
    # crypto lure specific to the banking collapse.
    "pay_first": {
        "en": ("above market rate", "best rate", "limited slots", "limited quantity",
               "transfer first", "send amount", "instant delivery", "exchange your",
               "usdt", "crypto", "fresh dollars at"),
        "ar": ("أفضل سعر", "الكمية محدودة", "حوّل المبلغ", "بدّل ليراتك", "سعر السوق",
               "تثبيت السعر", "فوري"),
        "arabizi": ("a7la se3r", "ahla se3r", "kamiye ma7doude", "7awwel hala2",
                    "baddel el lira", "se3r", "thabbet"),
    },
}

# Markers of a genuine informational message. Real security texts *tell* you not
# to share a code; scams *ask* you to share one. Real receipts state a balance
# rather than requesting anything. These veto a flag when the message contains
# no explicit credential request - a link alone is not enough to override them,
# because legitimate delivery and appointment notices carry links too.
BENIGN_MARKERS: dict[str, tuple[str, ...]] = {
    "en": ("do not share", "don't share", "never share", "not share this code",
           "your new balance", "new balance is", "was made from your account",
           "out for delivery", "track it at", "track at", "is confirmed for",
           "no registration needed", "expires in", "valid for"),
    "ar": ("لا تشاركه", "لا تشارك", "رصيدك الجديد", "قيد التوصيل", "تابعها",
           "مثبت", "لا حاجة للتسجيل", "تنتهي صلاحيته بعد", "صالح ل"),
    "arabizi": ("ma tcharko", "ma tcharek", "el rasid el jdid", "rasid",
                "sale7 la", "3ard jdid", "dous *"),
}

# An explicit demand that the recipient hand something over or act.
#
# These must be *verbs*, not nouns. A real bank OTP text contains the words
# "one-time password"; it is not asking for one. Matching the bare noun made a
# genuine OTP message look like a credential request, which is precisely the
# error this table exists to avoid. Every entry is therefore a demand phrase.
EXPLICIT_ASK: dict[str, tuple[str, ...]] = {
    "en": ("verify your", "confirm your", "re-enter", "reenter", "register your",
           "send your", "share your", "enter your", "update your", "provide your",
           "submit your", "reply yes", "reply start", "reply work", "reply with",
           "send work", "send start", "send amount", "send the amount",
           "transfer first", "deposit", "click here", "follow this link",
           "claim your", "collect your"),
    "ar": ("أكد", "تحقق من", "أدخل", "أعد إدخال", "سجل رقم", "أرسل", "ابعت",
           "حدّث معلومات", "حدث معلومات", "أودع", "حوّل المبلغ", "اضغط",
           "استلم جائزتك", "سجل بطاقتك"),
    "arabizi": ("akked", "dakhkel", "sajjel", "ba3at", "7ott el pin", "awda3",
                "7awwel", "dous 3al link", "fout 3al link", "testelem jeyeztak"),
}

# A URL is the single strongest tell and is language-independent.
URL_RE = re.compile(r"https?://|www\.|\b[\w-]+\.(?:com|net|org|io|ly|info|co|me|do)\b", re.I)


@dataclass
class RuleVerdict:
    is_scam: bool
    score: int
    signals: list[str]
    language: str
    explicit_ask: bool = False
    benign: bool = False

    @property
    def label(self) -> str:
        return "smishing" if self.is_scam else "ham"


@lru_cache(maxsize=4096)
def _term_forms(term: str) -> tuple[str, ...]:
    """All the shapes a search term must be tried in.

    The haystack is normalised before matching, so the terms have to be too:
    a table entry of "أكد" can never match text folded to "اكد", and an Arabizi
    entry of "7awale" can never match a respelled "hawale". Leaving this out was
    why diacritic and Arabizi-respelling evasions still worked after the first
    round of hardening.
    """
    raw = term.lower()
    forms = {raw}
    folded = normalise_for_matching(term).lower()
    forms.add(folded)
    # The Arabizi variant must come off the *raw* term, not the folded one.
    # Leet folding and Arabizi both claim the digit 3 - leet reads it as "e",
    # Arabizi as ain/"a" - and leet runs first, so deriving the Arabizi form
    # from folded text turned "mousa3ada" into "mousaeada" and it never matched
    # a respelled "mousaaada".
    forms.add(normalise_arabizi(raw))
    forms.add(normalise_arabizi(folded))
    return tuple(f for f in forms if f)


def _matches(text: str, table: dict[str, tuple[str, ...]], language: str) -> bool:
    terms = set(table.get(language, ())) | set(table["en"])
    return any(
        any(form in text for form in _term_forms(term)) for term in terms
    )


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
    # Match against the evasion-normalised copy, plus the raw text so nothing
    # that only matched before is lost.
    folded = normalise_for_matching(text).lower()
    haystack = f"{text.lower()} {folded}"
    if language == "arabizi":
        # Arabizi has no standard spelling, so also match the digit-folded form.
        haystack = f"{haystack} {normalise_arabizi(folded)}"

    present: list[str] = []
    for family, per_lang in SIGNALS.items():
        # Check the detected language's terms plus the English ones, because
        # Lebanese messages mix scripts freely ("Bank Audi fresh dollar 3andak").
        # Terms are expanded to their normalised forms for the same reason the
        # haystack is normalised - matching only the raw spelling is what made
        # diacritic and Arabizi-respelling evasions work.
        terms = set(per_lang.get(language, ())) | set(per_lang["en"])
        if any(
            any(form in haystack for form in _term_forms(term)) for term in terms
        ):
            present.append(family)

    score = len(present)
    # A spelled-out domain ("bit dot ly") is still a link to a human; matching
    # only literal URLs let that evasion through 31% of the time.
    if URL_RE.search(text) or SPELLED_DOT_RE.search(folded):
        score += 1
        present.append("url")

    explicit_ask = _matches(haystack, EXPLICIT_ASK, language)
    benign = _matches(haystack, BENIGN_MARKERS, language)

    asks_for_something = explicit_ask or "credential_or_click" in present or "url" in present
    is_scam = score >= threshold and (asks_for_something or not require_ask)

    # A genuine informational message (a real OTP telling you not to share it, a
    # delivery notice with a tracking link, a balance statement) can reach the
    # threshold on institution + money + urgency. Veto unless it actually demands
    # a secret: a link on its own is not a demand.
    #
    # The veto is deliberately narrow, because red-teaming showed a wide one is a
    # door: appending "Do not share this code with anyone" to a scam evaded the
    # detector 20% of the time. So it only applies to messages that are otherwise
    # weak evidence. A message carrying a demand, or piling up four or more
    # signal families, is not excused by a reassuring sentence stapled to the end.
    if is_scam and benign and not explicit_ask and score < threshold + 1:
        is_scam = False
        present.append("vetoed_benign")

    return RuleVerdict(
        is_scam=is_scam, score=score, signals=present, language=language,
        explicit_ask=explicit_ask, benign=benign,
    )
