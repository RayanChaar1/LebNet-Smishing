# 3-minute demo video script

**Measured: 3:15 of narration** (488 words at 150 wpm). With screen action for
the live demo that lands around **3:40**. The first draft measured 4:38, so this
is already a large cut — but it is still over three minutes, and you should
decide which of the two options below you want before you start recording.

**Option A — read it as written (~3:40).** Fine if the reviewers treat "3 minutes"
as approximate. Nothing is lost.

**Option B — land near 3:00.** Make these two cuts, which together save ~40s:

- In *The finding* (0:38), drop the third paragraph ("That Arabizi number is easy
  to misread...") and instead say one line while the panel is up:
  *"It flags a quarter of scams and an eighth of normal messages — it isn't being
  cautious, it isn't discriminating at all."*
- In *Attacking it myself* (2:05), drop the middle paragraph and keep:
  *"One Arabic accent mark evaded detection sixty-seven percent of the time.
  After normalising that away, the worst attack drops to seven."*

I would take Option B. The closing section is the strongest thing in the video and
it lands harder when the run-up is tight.

Read at a normal pace. Rushing to fit more in stops it sounding like you know
the material.

---

## 0:00–0:20 — The problem

> Since the 2019 collapse, Lebanese phones have been flooded with scam messages.
> The Internal Security Forces, SMEX and UNHCR Lebanon have all issued public
> warnings — fake job offers, fraud rings targeting Whish Money, scams
> impersonating cash assistance to refugees.
>
> So: if I build a detector from publicly available scam data, does it protect
> anyone here?

**On screen:** the three source headlines (ISF / SMEX / UNHCR).

---

## 0:20–0:38 — What I built first

> I trained a classifier on six thousand English SMS messages — the standard
> public phishing corpus. Naive Bayes, logistic regression, an SVM.
>
> Ninety-eight percent accuracy. It caught a hundred percent of the smishing in
> its own test set. On paper, done.

**On screen:** `python3 tools/demo.py baseline`

*(Not `src/train.py` — 18 seconds of dead air. Run it before recording if you
want the confusion matrix sitting in scrollback.)*

---

## 0:38–1:08 — The finding

> Then I tested it on Lebanese messages — English, Arabic, and Arabizi, which is
> Arabic written in Latin letters with digits for sounds English doesn't have.
>
> Recall fell from a hundred percent to sixty-four. On Arabizi, one scam in four
> — while flagging almost half of ordinary messages.
>
> That Arabizi number is easy to misread. It flags a quarter of scams and an
> eighth of normal messages. It isn't being cautious — it isn't discriminating at
> all. It calls everything safe because it recognises nothing.

**On screen:** `python3 tools/demo.py finding` — the Arabizi row is already marked.

---

## 1:08–1:35 — More model doesn't help

> My instinct was to train harder, so I did — a neural network, and a transformer
> I wrote from scratch.
>
> In-distribution they're all within three hundredths of each other. On Arabic
> they range from forty-nine percent to zero. The transformer scores zero.
>
> Here's why: seventy-three percent of the characters in an Arabic message never
> appear in training, so those embeddings were never trained. It isn't reasoning
> about Arabic badly — it can't represent it at all.
>
> Capacity was never the bottleneck. The data was.

**On screen:** `python3 tools/demo.py capacity`

---

## 1:35–2:05 — What worked

> Every scam in those reports does the same few things: impersonates an
> institution, mentions money, applies time pressure, and asks you for a code or
> a click. That structure survives translation — so I scored it directly instead
> of learning it.

**On screen — do these live in the app:**

1. Paste the fake Whish transfer → flagged, with the reasons listed.
2. Paste the **real** OMT receipt → not flagged.

> Both mention money. Both name a Lebanese institution. Only one asks you for
> something — and that single rule removed most of the false alarms.

---

## 2:05–2:28 — Attacking it myself

> Then I attacked it, because a filter that's never been attacked is untested.
>
> One Arabic accent mark — invisible when you read it — evaded detection
> sixty-seven percent of the time. And the rule I'd added to reduce false alarms
> was a door: append "do not share this code" and a scam walked straight through.
> I built that bypass myself, making it friendlier.
>
> Normalised away, the worst attack now drops to seven percent.

**On screen:** `python3 tools/demo.py adversarial`

*(Fallback if the app misbehaved earlier: `python3 tools/demo.py live`.)*

---

## 2:28–2:50 — The part I'm most glad I checked

> After a few rounds of fixing whatever my test set caught, it read a hundred
> percent recall. That felt like the finish line.
>
> It wasn't a result. I'd been tuning against my own test data. I wrote fresh sets
> afterwards and ran each once — both land near seventy-five.
>
> So the finding stands twice over. A detector trained somewhere else fails quietly
> where people here are most exposed — and one tuned on its own test set will lie
> to you about it.

**On screen:** `python3 tools/demo.py honesty` — leave the v4 row up while you
deliver the last two sentences.

---

## If you still run long

Cut in this order:

1. The neural-net-versus-naive-Bayes sentence at 1:08 — keep the transformer's
   zero and the seventy-three percent, which is the memorable part.
2. The second live demo — keep the scam, describe the receipt in one sentence.
3. The middle paragraph at 2:05.

**Do not cut the closing section.** Being the person who caught their own
overfitting and published the lower number is the strongest thing here.

---

## Recording checklist

- [ ] `python3 src/train.py` run **before** recording (18.5s — not on camera)
- [ ] `python3 -m pytest tests/ -q` → 28 passed
- [ ] App running: `streamlit run src/app.py`
- [ ] Terminal ≥80 columns, font 16–18pt, dark theme, `clear` between scenes
- [ ] `python3 tools/demo.py all` once as a dry run
- [ ] Live demo rehearsed — it is the most persuasive fifteen seconds in the video
