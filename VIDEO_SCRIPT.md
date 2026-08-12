# 3-minute demo video script

Target: 3:00. Word counts assume ~150 wpm, so ~450 words of narration total.
Record the screen with the app and a terminal side by side, or cut between them.

---

## 0:00–0:25 — The problem (talking head or title slide)

> Since the 2019 collapse, Lebanese phones have been flooded with scam messages.
> This isn't my impression — the Internal Security Forces have warned about
> WhatsApp fraud rings, SMEX has documented gangs targeting Whish Money users,
> and UNHCR Lebanon keeps issuing alerts about scams that impersonate cash
> assistance to refugees. The people being targeted are often the ones who can
> least afford to lose the money.
>
> So I asked a simple question: if I take the scam-detection data that's publicly
> available and build a detector, does it actually protect someone in Lebanon?

**On screen:** the three source headlines (ISF / SMEX / UNHCR).

---

## 0:25–0:55 — What I built first

> I trained a classifier on the Mendeley SMS phishing corpus — about six
> thousand English messages labelled ham, spam, or smishing. Word and character
> n-grams, plus handcrafted signals like whether there's a link or a currency
> amount. I compared naive Bayes, logistic regression and a linear SVM.
>
> It worked. 97.7% accuracy, and it caught 100% of the smishing in its own test
> set. On paper, that's a finished project.

**On screen:** run `python3 src/train.py`, let the results table and confusion
matrix appear.

---

## 0:55–1:40 — The finding

> Then I tested it on Lebanese messages — a held-out set I built from the
> patterns those reports describe, in English, in Arabic, and in Arabizi, which
> is Arabic written in Latin letters with digits for sounds English doesn't have.
>
> Recall fell from 100% to 56%. On Arabizi it caught one scam in ten. And it was
> wrongly flagging a third of completely ordinary messages.
>
> The Arabizi number is the one that matters, and it's easy to misread. It
> flagged 10% of scams and 12% of normal messages — so it isn't being cautious,
> it isn't discriminating at all. It calls almost everything safe because it
> recognises nothing.

**On screen:** run `python3 eval/run_transfer_eval.py`; highlight the Arabizi row.

---

## 1:40–2:05 — Why more ML wasn't the answer

> My instinct was to train harder. That can't work. The corpus is entirely
> English, so every Arabic feature is zero for every training row — there's no
> weight for the model to learn. And there's no public labelled Lebanese dataset
> to swap in.
>
> Accepting that was the turning point.

**On screen:** the line in `src/lebanese.py` explaining this.

---

## 2:05–2:40 — What worked, and the demo

> Every scam in those reports does the same four things: it impersonates an
> institution, mentions money, applies time pressure, and asks you for a code or
> a click. That structure survives translation, so I scored it directly instead
> of learning it, and routed messages by language.
>
> Recall went from 56% to 87%, and false alarms dropped by more than half — 80%
> recall at zero false alarms on both Arabic and Arabizi.
>
> Here's the part I care about most.

**On screen — do these two live in the app:**

1. Paste the fake Whish transfer in Arabizi → flagged, with the reasons listed.
2. Paste the **real** OMT receipt in Arabizi → not flagged.

> Both mention money. Both name a Lebanese institution. The difference is that
> only one of them asks you for something — and that single rule is what
> removed most of the false alarms.

---

## 2:40–3:00 — Honest close

> Two things I'd want a reviewer to know. The scams still slipping through are
> all one family: the "we're hiring, earn thirty dollars a day" opener that
> asks for nothing yet, so there's nothing to detect. And my probe set is
> written by me, not collected, so the real next step is validating this on
> actual Lebanese messages.
>
> But the main result doesn't depend on my fix at all. A detector trained
> somewhere else looks excellent and quietly fails exactly where people here are
> most exposed. That's worth knowing before you ship one.

---

## Recording checklist

- [ ] `python3 src/train.py` output visible and legible (increase terminal font)
- [ ] `python3 eval/run_transfer_eval.py` output visible
- [ ] App running: `streamlit run src/app.py`
- [ ] Both live demos rehearsed — the contrast is the strongest 15 seconds
- [ ] Keep to 3:00; the honest close matters more than extra results
