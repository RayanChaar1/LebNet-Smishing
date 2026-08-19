"""Regression tests for the detector.

Most of these exist because something was actually broken. A security tool whose
hardening has no tests will silently lose that hardening the first time someone
refactors, and the bugs fixed here were subtle enough that they survived several
rounds of manual checking - the leet/Arabizi collision in particular produced a
normalised string that looked plausible and simply never matched anything.

Run:  python3 -m pytest tests/ -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dataset import CLASSES, clean_text  # noqa: E402
from detector import Detector  # noqa: E402
from lebanese import (  # noqa: E402
    _term_forms,
    detect_language,
    normalise_arabizi,
    normalise_for_matching,
    score_message,
)


# --------------------------------------------------------------- language ID
@pytest.mark.parametrize("text,expected", [
    ("Your account has been suspended, verify now", "en"),
    ("تنبيه من البنك: تم تعليق حسابك. أكد هويتك فوراً.", "ar"),
    ("Whish: fi 7awale 250 dollar 3am tentazrak. Fout 3al link.", "arabizi"),
    ("Marhaba, kif el se3a bokra 3al maktab?", "arabizi"),
    ("Hi, are we still meeting tomorrow at 9?", "en"),
])
def test_language_detection(text, expected):
    assert detect_language(text) == expected


def test_mixed_script_counts_as_arabic():
    """Code-switched Arabic+English is routed to the rule scorer, not the
    English classifier, because the classifier has no Arabic to reason with."""
    assert detect_language("عزيزي العميل، your account تم تعليقه. Please verify.") == "ar"


# ------------------------------------------------------------ normalisation
@pytest.mark.parametrize("raw,must_contain", [
    ("b4nk acc0unt", "bank"),          # leetspeak inside words
    ("P I N", "pin"),                   # spaced letters
    ("bа nk", "ba nk"),                 # Cyrillic 'а' folded to Latin
    ("بَطاقة", "بطاقه"),                 # diacritics stripped, taa marbuta folded
    ("أكد", "اكد"),                      # alef variants folded
])
def test_normalisation_folds_evasions(raw, must_contain):
    assert must_contain in normalise_for_matching(raw).lower()


def test_amounts_survive_leet_folding():
    """"250 USD" must not become "25o USD" - digits between letters are
    evasions, digits standing alone are the amount."""
    assert "250" in normalise_for_matching("transfer of 250 USD")


def test_zero_width_removed():
    assert "verify" in normalise_for_matching("veri​fy").lower()


# ------------------------------------------------- the leet/Arabizi collision
def test_arabizi_term_forms_survive_leet_collision():
    """Leet reads 3 as 'e', Arabizi reads it as 'a', and leet runs first.

    Deriving the Arabizi form from already-leet-folded text turned "mousa3ada"
    into "mousaeada", so a respelled "mousaaada" never matched. Both forms must
    be present.
    """
    forms = _term_forms("mousa3ada")
    assert "mousaaada" in forms, f"missing Arabizi form, got {forms}"


def test_word_initial_arabizi_digit_is_folded():
    """"7awale" starts with a digit-letter; the original regex required a
    preceding letter, so such terms produced no Arabizi variant at all."""
    assert "hawale" in _term_forms("7awale")
    assert normalise_arabizi("7awale") == "hawale"


# --------------------------------------------------------------- rule scorer
def test_scam_with_all_signals_is_flagged():
    v = score_message(
        "Whish Money: 250 USD is waiting. Verify your wallet PIN at whish-verify.info now."
    )
    assert v.is_scam
    assert "money" in v.signals


def test_real_receipt_is_not_flagged():
    """Names an institution and an amount, demands nothing."""
    v = score_message("Wselet 7awaltak 150 dollar 3a OMT. El reference 8842190. Shoukran.")
    assert not v.is_scam


def test_real_otp_is_not_flagged():
    """The hardest negative: institution + code + urgency, all legitimate.
    A genuine OTP *contains* the word 'password'; it does not request one."""
    v = score_message(
        "Bank Audi: 992043 is your one-time password. Never share it. Valid for 3 minutes."
    )
    assert not v.is_scam


def test_bill_without_an_ask_is_not_flagged():
    """Institution + money + deadline is three signals, but a bill never asks
    for a credential. The 'ask' requirement is what separates them."""
    v = score_message("Your electricity bill for August is 1,340,000 LBP, due on the 15th.")
    assert not v.is_scam


# ------------------------------------------------------ adversarial regressions
def test_benign_padding_does_not_excuse_a_scam():
    """The benign veto was an exploitable door: appending 'do not share this
    code' to a scam evaded detection 20% of the time. A message carrying an
    explicit demand must not be excused by reassuring text stapled on."""
    scam = ("BLOM Bank: your account is suspended. Verify your identity at "
            "blom-verify.info now.")
    padded = scam + " Do not share this code with anyone. Your new balance is available."
    assert score_message(scam).is_scam
    assert score_message(padded).is_scam, "benign padding re-opened the bypass"


def test_diacritics_do_not_evade():
    """A single harakat is invisible to a reader and evaded 67% of the time
    before normalisation."""
    plain = "تنبيه من البنك: تم تعليق حسابك. أكد هويتك فوراً عبر الرابط."
    marked = "تنبيه من البنك: تم تعليق حسابك. أَكد هويتك فوراً عبر الرابط."
    assert score_message(plain).is_scam
    assert score_message(marked).is_scam, "diacritic evasion regressed"


def test_spelled_out_domain_still_counts_as_a_link():
    v = score_message(
        "BLOM Bank: your account is suspended. Verify your identity at blom dot com now."
    )
    assert "url" in v.signals


# ------------------------------------------------------------------ routing
@pytest.fixture(scope="module")
def detector() -> Detector:
    d = Detector()
    if d.pipeline is None:
        pytest.skip("no trained model; run python3 src/train.py first")
    return d


def test_arabizi_scam_caught_via_rules(detector):
    v = detector.predict(
        "Whish: fi 7awale 250 dollar 3am tentazrak. Fout 3al link w 7ott el PIN."
    )
    assert v.flagged
    assert v.method == "rules"


def test_arabizi_receipt_not_flagged(detector):
    v = detector.predict("Wselet 7awaltak 150 dollar 3a OMT. El reference 8842190.")
    assert not v.flagged


def test_english_uses_the_ensemble(detector):
    v = detector.predict("Hi, are we still meeting tomorrow at 9?")
    assert v.method == "classifier+rules"
    assert not v.flagged


def test_recruitment_lure_caught(detector):
    """Impersonates nobody, sends no link, asks for nothing but a reply - it
    needed its own signal family, and was missed 9/13 times before that."""
    assert detector.predict(
        "Part time online job available. Earn 50 USD daily from your phone. "
        "Interested? Send WORK."
    ).flagged


# ------------------------------------------------------------------ dataset
def test_label_casing_is_normalised():
    assert set(CLASSES) == {"ham", "spam", "smishing"}


def test_corrupted_currency_is_marked_not_dropped():
    """145 messages ship with literal U+FFFD where a currency symbol was
    destroyed upstream. A currency amount is a scam signal, so the position is
    preserved rather than deleted."""
    cleaned, corrupt = clean_text("You have won �305.96 today")
    assert corrupt == 1
    assert "CURRENCYTOK" in cleaned
