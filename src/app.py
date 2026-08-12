"""Streamlit front end: paste a message, get a verdict and the reasons for it.

Run with:  streamlit run src/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from detector import Detector  # noqa: E402
from lebanese import score_message  # noqa: E402

st.set_page_config(page_title="Scam message checker — Lebanon", page_icon="🛡️")

LANG_LABEL = {"en": "English", "ar": "Arabic", "arabizi": "Arabizi (Arabic in Latin letters)"}

EXAMPLES = {
    "— pick an example —": "",
    "Fake Whish transfer (Arabizi)":
        "Whish: fi 7awale 250 dollar 3am tentazrak. Fout 3al link w 7ott el PIN taba3 wallet-ak.",
    "Fake bank block (Arabic)":
        "تنبيه من البنك: تم تعليق حسابك بسبب نشاط غير معتاد. أكد هويتك فوراً عبر الرابط.",
    "Fake aid payment (English)":
        "UNHCR Lebanon: Your cash assistance has been approved. Confirm your details at "
        "unhcr-leb-support.com/claim within 24 hours to receive 400 USD.",
    "Real OMT receipt (Arabizi) — should NOT flag":
        "Wselet 7awaltak 150 dollar 3a OMT. El reference 8842190. Shoukran.",
    "Real message from mum (Arabic) — should NOT flag":
        "ماما قالت لا تنسى تمرق عالفرمشية وتجبلها دوا الضغط.",
}


@st.cache_resource(show_spinner="Loading detector…")
def get_detector() -> Detector:
    return Detector()


detector = get_detector()

st.title("🛡️ Scam message checker")
st.caption(
    "Checks SMS and WhatsApp messages for the scam patterns documented in Lebanon by "
    "the Internal Security Forces, UNHCR Lebanon and SMEX — in English, Arabic, or Arabizi."
)

if detector.pipeline is None:
    st.warning(
        "No trained model found — English messages will fall back to the rule scorer. "
        "Run `python3 src/train.py` first.",
        icon="⚠️",
    )

with st.sidebar:
    st.header("How it works")
    st.markdown(
        "Every documented scam here combines the same few moves:\n\n"
        "1. **impersonates** a bank, wallet service or agency\n"
        "2. mentions **money**\n"
        "3. creates **time pressure**\n"
        "4. **asks** for a code, ID or a click\n\n"
        "A real bill does the first three. Only a scam does the fourth — so the fourth "
        "is required before anything is flagged."
    )
    st.divider()
    st.caption(
        "English is judged by a classifier trained on the "
        "[Mendeley SMS phishing corpus](https://data.mendeley.com/datasets/f45bkkt8pr/1). "
        "That corpus has no Arabic at all, so Arabic and Arabizi are judged by the "
        "rule scorer instead — see the README for the measured reason why."
    )

choice = st.selectbox("Try an example", list(EXAMPLES))
text = st.text_area(
    "Message", value=EXAMPLES[choice], height=130,
    placeholder="Paste the message you received…",
)

if st.button("Check message", type="primary") and text.strip():
    verdict = detector.predict(text)

    if verdict.flagged:
        st.error(f"### ⚠️ Likely a scam\n{verdict.explain()}")
        st.markdown(
            "**Do not** click any link, send a code or PIN, or transfer money. "
            "A real bank or aid agency will never ask for your PIN or one-time code by message."
        )
    else:
        st.success("### ✅ No scam pattern detected\n"
                   "This looks like an ordinary message — but stay cautious if it asks "
                   "for money or a code.")

    col1, col2 = st.columns(2)
    col1.metric("Language detected", LANG_LABEL.get(verdict.language, verdict.language))
    col2.metric("Judged by", "trained classifier" if verdict.method == "classifier" else "rule scorer")

    with st.expander("Why this verdict"):
        if verdict.method == "rules":
            rule = score_message(text)
            names = {
                "impersonation": "Impersonates an institution",
                "money": "Mentions money or a transfer",
                "urgency": "Creates time pressure",
                "credential_or_click": "Asks for a credential or a click",
                "url": "Contains a link",
            }
            for key, label in names.items():
                st.markdown(f"{'✅' if key in rule.signals else '⬜'} {label}")
            st.caption(f"Signal score: {rule.score} (3 or more, including an 'ask', flags the message)")
        else:
            st.markdown(f"The trained classifier labelled this **{verdict.label}**.")
            st.caption(
                "The classifier gives no per-feature reasons. Its measured weakness is "
                "flagging legitimate English bills and telecom notices — see the README."
            )
