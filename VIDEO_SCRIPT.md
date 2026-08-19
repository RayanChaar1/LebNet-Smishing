# 3-minute demo video script

Target: 3:00. Word counts assume ~150 wpm, so ~450 words of narration total.
Record the screen with the app and a terminal side by side, or cut between them.

**This script is slightly over 3:00 if read at a normal pace.** That is deliberate —
it is easier to cut than to pad. If you run long, drop in this order:

1. The naive-Bayes-vs-neural-net comparison detail at 1:20 (keep the transformer's
   0% and the 73%-unseen-characters explanation — that is the memorable part).
2. The second live demo at 1:52 (keep the *scam* one; describe the receipt in words).
3. The middle paragraph of the red-teaming section at 2:22.

Do **not** cut the closing section. Being the person who caught their own
overfitting and reported it is worth more than any accuracy number here.

---

## 0:00–0:22 — The problem (talking head or title slide)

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

## 0:22–0:45 — What I built first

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

## 0:45–1:20 — The finding

> Then I tested it on Lebanese messages I'd built from the patterns those reports
> describe — in English, in Arabic, and in Arabizi, which is Arabic written in
> Latin letters with digits for sounds English doesn't have.
>
> Recall fell from 100% to 64%. On Arabizi it caught one scam in four.
> And it was wrongly flagging almost half of completely ordinary messages.
>
> The Arabizi number is the one that matters, and it's easy to misread. It flagged
> 25% of scams and 13% of normal messages — so it isn't being cautious, it isn't
> discriminating at all. It calls almost everything safe because it recognises
> nothing.

**On screen:** run `python3 eval/run_transfer_eval.py`; highlight the Arabizi row.

---

## 1:20–1:52 — I tried throwing more model at it

> My instinct was to train harder, so I did. Logistic regression, an SVM, a
> neural network, and then a transformer I trained from scratch — attention,
> positional encodings, the whole thing.
>
> In-distribution they're all within three hundredths of each other. On Arabic
> they range from forty-nine percent down to zero. The neural net is twelve times
> worse than naive Bayes, and the transformer — the most sophisticated thing
> here — scores exactly zero.
>
> Here's why. Seventy-three percent of the characters in an Arabic message never
> appear in the training data, so those embeddings were never updated from random
> initialisation. The transformer isn't reasoning about Arabic badly. It can't
> represent it at all.
>
> Capacity wasn't the bottleneck. The data was. That was the turning point.

**On screen:** `python3 eval/run_model_families.py`, then the Arabic row of
`run_transformer.py` showing 0% recall next to 73% unseen characters.

---

## 1:52–2:22 — What worked, and the demo

> Every scam in those reports does the same few things: impersonates an
> institution, mentions money, applies time pressure, and asks you for a code or
> a click. That structure survives translation, so I scored it directly instead
> of learning it, and routed messages by language.

**On screen — do these two live in the app:**

1. Paste the fake Whish transfer in Arabizi → flagged, with reasons listed.
2. Paste the **real** OMT receipt in Arabizi → not flagged.

> Both mention money. Both name a Lebanese institution. Only one asks you for
> something — and that single rule removed most of the false alarms.

---

## 2:22–2:40 — Attacking my own detector

> Then I attacked it myself, because a scam filter that's never been attacked is
> untested. I rewrote the scams the way a real operator would — leetspeak,
> spelled-out domains, Arabic diacritics.
>
> A single Arabic accent mark — invisible when you read it — evaded detection
> 67% of the time. And the rule I'd added to stop false alarms turned out to be a
> door: append "do not share this code" to a scam and it walked straight through.
> I'd built the bypass myself while trying to make it friendlier.
>
> After normalising all of that away, the worst attack drops to 7%.

**On screen:** `python3 eval/run_adversarial.py`, before/after columns.

---

## 2:40–3:00 — The part I am most glad I checked

> After a few rounds of fixing whatever my test set caught, it hit 100% recall
> and zero false alarms. That felt like the finish line. It was not a result at
> all — I had been tuning against my own test data.
>
> So I wrote fresh sets afterwards and ran each once. Two independent held-out
> batches agree: about 75% recall, not 100.
>
> The best failure: a friend texting "can you confirm you got the transfer?"
> gets flagged, because structurally it is a scam — institution, money, a request
> to confirm. What's missing isn't vocabulary, it's knowing who is speaking.
>
> So the finding stands twice over. A detector trained somewhere else fails
> quietly where people here are most exposed — and a detector tuned on its own
> test set will lie to you about it.

---

## Recording checklist

- [ ] `python3 src/train.py` output visible and legible (increase terminal font)
- [ ] `python3 eval/run_transfer_eval.py` output visible
- [ ] `python3 eval/run_adversarial.py` before/after columns visible
- [ ] `python3 eval/run_model_families.py` + `run_transformer.py` (train it beforehand — it takes ~1 min, don't do it live)
- [ ] App running: `streamlit run src/app.py`
- [ ] Both live demos rehearsed — the contrast is the strongest 15 seconds
- [ ] Keep to 3:00; the honest close matters more than extra results
