# Does off-the-shelf scam detection work in Lebanon?

A smishing (SMS/WhatsApp phishing) detector for Lebanon, and a measurement of why
the obvious approach fails here.

## The problem

Since the 2019 financial collapse, Lebanese phones have been a hunting ground.
The pattern is documented publicly, not assumed:

- The **Internal Security Forces** have warned about WhatsApp fraud that offers
  remote work, sends a small real payment into the victim's e-wallet to establish
  trust, then steers them onto a phishing investment site
  ([ISF warning](https://thisisbeirut.com.lb/articles/1304430/isf-warns-of-fraudulent-schemes-on-whatsapp)).
- **SMEX** reports organised fraud rings targeting **Whish Money** users,
  including people running fundraising and humanitarian transfers
  ([SMEX](https://smex.org/digital-fraud-rings-are-targeting-whish-money-users-in-lebanon-heres-how-to-fight-back/)).
- **UNHCR Lebanon** issues repeated alerts about scams impersonating
  **cash-assistance programmes**, aimed at refugees
  ([UNHCR](https://help.unhcr.org/lebanon/en/2025/04/29/be-alert-to-the-latest-scams-on-social-media-2/)).

The people targeted are often those least able to absorb the loss, and the
messages arrive in three written forms: English, Arabic script, and **Arabizi** —
Arabic written in Latin letters with digits standing in for Arabic sounds
(`3`=ع, `7`=ح, `2`=ء), as in *"fi 7awale 250 dollar 3am tentazrak"*.

## The question, and the answer

**Does a scam detector trained on public English SMS data work on Lebanese
messages?** No — and the failure is worse than a uniform drop.

Trained on the [Mendeley SMS phishing corpus](https://data.mendeley.com/datasets/f45bkkt8pr/1)
(5,971 English messages), the classifier reaches **100% recall on its own test
distribution**. On held-out Lebanese probes:

| language | scam recall | false alarms on legitimate messages |
|---|---|---|
| English | 89% [75–100] | 52% [34–69] |
| Arabic script | 64% [44–84] | 65% [43–83] |
| **Arabizi** | **19%** [5–38] | 11% [0–26] |
| overall | 61% [50–72] | 45% [34–56] |

That is a **39-point transfer gap**. Brackets are bootstrap 95% intervals over
2,000 resamples — with samples this small, no rate should be read as a single
point. Two things are worth naming precisely:

1. **The low Arabizi false-alarm rate is not a strength.** The model flags ~19%
   of scams and ~11% of legitimate messages — it is not discriminating at all,
   it is calling nearly everything `ham` because it recognises nothing.
2. **It fails in both directions at once.** Missing a third of the scams while
   wrongly flagging nearly half of ordinary messages makes it unusable: users who
   get false alarms stop trusting the warnings.

### Why this cannot be fixed by training harder

The corpus is entirely English. Every Arabic or Arabizi feature is zero for every
training row, so there is no weight for a supervised model to learn. No amount of
tuning produces Arabic competence from English-only data, and no comparable
labelled Lebanese corpus is public. Supervised learning has nothing to learn from.

### What helps: score the structure instead of the words

Every scam in the documented reports combines the same handful of moves —
**impersonate** an institution, invoke **money**, apply **time pressure**, threaten
an **account**, dangle **earnings**, and **ask** for a credential or a click. That
structure survives translation, so it can be scored directly rather than learned.
Messages are routed by detected language (99% accurate): English to a classifier +
rules ensemble, Arabic and Arabizi to the knowledge-based scorer.

Two design choices did most of the work, and both encode a distinction rather than
a keyword:

- **An ask is required.** A real electricity bill names an institution, a sum and a
  deadline — three signals — but never asks for your PIN. Requiring a demand
  removed most false alarms at no cost to recall.
- **An ask is a verb, not a noun.** A genuine bank OTP text *contains* the words
  "one-time password"; it is not requesting one. Matching the bare noun made real
  OTP messages look like credential requests — the exact error the check existed
  to prevent.

### The result that matters: I overfitted, and then measured it

This is the most important section of this README.

Development used two probe batches. After watching which probes failed, I added
signal families and fixed logic — four rounds of it. The detector ended up at
**100% recall and 0% false alarms** on those batches.

That number is worthless as an estimate, because the test sets had been consumed
as development sets. So I wrote a **third batch after development stopped**,
containing attack patterns absent from the first two (school fees, fake fines,
fake charity, insurance, NGO hiring), fresh phrasing for recurring patterns, and
negatives built to attack the new rules — including *real* public-safety
advisories about scams. It was evaluated **once**, and nothing was changed
afterwards.

| batch | status | scam recall | false alarms |
|---|---|---|---|
| v1 (54) | development — **fitted** | 100% | 0% |
| v2 (51) | development — **fitted** | 100% | 0% |
| **v3 (40)** | **held out, single shot** | **73.7%** | **19.0%** |

The honest headline is **~74% recall at 19% false alarms**, not 100/0. The
development sets hid a 26-point recall drop. Reporting the fitted score would have
overstated this system by more than the entire improvement it claims to make.

For reference, the baseline English-only classifier across all 145 probes: **61%
recall, 45% false alarms**, against 100% recall in its own distribution. The routed
detector over the same 145 is 93% / 6% — but that aggregate is inflated by the two
fitted batches, which is exactly why v3 is reported separately above.

### Where it fails, and why

**All 5 missed scams are new vocabulary, not new structure** — "dear depositor",
school fees, insurance renewal, "forward your family size". The four-signal model
was right; the word lists don't reach phrasing they haven't seen. That is the
ceiling of knowledge-based detection, and it is why the rule scorer is called a
stopgap in the code rather than a solution.

**The most instructive false alarms are the real anti-scam advisories.** Genuine
ISF and UNHCR messages warning people *about* phishing were flagged as phishing.
A warning necessarily names the same institutions, invokes the same urgency, and
mentions PINs and OTPs — it is textually near-identical to the thing it warns
about. Any keyword- or structure-based detector inherits this problem, and it has
a real cost: the messages most worth delivering are the ones most likely to be
suppressed.

The remaining two false alarms are legitimate messages that genuinely *do* demand
action (a university asking a student to confirm a payment plan), which is the
honest limit of "an ask means a scam".

## Ablations and sensitivity

```bash
python3 eval/run_ablations.py
```

**The corpus explains its own failure.** The classifier's most smishing-indicative
words are `claim, prize, guaranteed, have won, awarded, paytm, selected to`; for
spam, `tone, 150p, ringtone, co uk, tones, 8007, uk, noida`. That is UK
premium-SMS and Indian-service spam — `150p` is a UK premium rate, Noida is an
Indian city, Paytm an Indian wallet. Nothing about Whish, OMT, fresh dollars or
cash assistance. The transfer gap is not abstract domain shift; the learned
vocabulary is visibly the wrong country's.

**Feature groups.** Character n-grams are the strongest single block (0.908 macro
F1) and beat word n-grams alone (0.896). The eleven handcrafted signals are weak
in isolation (0.626) and add only +0.004 over word+char — cheap, not important.

**Is it just a URL detector?** No. Flagging on URL presence alone scores **0%
recall** on the rule path, because Arabic and Arabizi scams name a link in words
rather than embedding one. Removing each signal family in turn: credential
request −52% recall, money −43%, urgency −22%, recruitment −17%, impersonation
−11%, account_threat −2%.

**A result against my own design:** the `pay_first` family contributes **+0%** —
one of the six earns nothing and is redundant with the others. I left it in place
rather than deleting it, because removing it would change the shipped system and
there is no unused held-out batch left to re-validate against. It is dead weight,
documented as such.

**Threshold.** A sweep shows 3 sits at a genuine knee (91% recall / 0% false
alarms on the rule path); 4 collapses to 46%, while 2 reaches 100% recall at 10%
false alarms. For a protective tool, 2 is arguably the better operating point —
a missed scam costs money, a false alarm costs a moment — and the choice is a
product decision rather than a technical one.

**Significance.** McNemar's exact test on paired probe verdicts gives p ≈ 6e-15
(53 discordant pairs favouring routing, 1 against). That confirms routing changed
behaviour; it pools the fitted batches and says nothing about generalisation, for
which v3 above is the only honest number.

## Setup

```bash
pip install -r requirements.txt

# Download Dataset_5971.zip from the Mendeley link above into data/raw/ and unzip
python3 src/dataset.py            # profile the corpus
python3 src/train.py              # train + evaluate, writes models/
python3 eval/run_transfer_eval.py # the transfer measurement
streamlit run src/app.py          # the checker UI
```

Everything runs offline on CPU; no API keys.

## Layout

| File | Role |
|---|---|
| `src/dataset.py` | Loads the corpus; fixes label casing and upstream text corruption |
| `src/model.py` | Feature pipeline (word + char n-grams + handcrafted signals) and the three baselines |
| `src/train.py` | Training, 5-fold CV, per-class report, confusion matrix |
| `src/lebanese.py` | Language detection, Arabizi normalisation, the four-signal scorer |
| `src/detector.py` | Routes each message to whichever component can judge it |
| `src/app.py` | Streamlit checker with per-signal explanations |
| `eval/lebanon_probes.jsonl` | 145 Lebanese probes in three batches (v1/v2 development, v3 held out) |
| `eval/run_transfer_eval.py` | Transfer-gap measurement, baseline vs routed, per batch, with bootstrap CIs |

## Model selection

Held-out stratified test split (1,195 messages), macro F1 with smishing recall as
tie-breaker, because a missed scam costs a user money while a false alarm costs
them a moment.

| model | macro F1 | smishing recall | smishing precision | 5-fold CV recall |
|---|---|---|---|---|
| **naive_bayes** | **0.921** | 0.867 | 0.933 | 0.853 ±0.051 |
| linear_svm | 0.897 | 0.867 | 0.888 | 0.873 ±0.043 |
| logreg | 0.891 | 0.852 | 0.886 | 0.865 ±0.046 |

Accuracy 97.7%. A detail worth noting: of the 17 missed smishing messages, **all
17 were labelled `spam`, none `ham`** — the model never called a scam legitimate,
so under a flagged/not-flagged view its harmful-message recall is effectively
complete.

## Honest limitations

- **All probes are author-written.** Their scams reproduce patterns documented by
  the ISF, UNHCR and SMEX, but they are not collected messages. They test pattern
  generalisation, not real traffic. **Validation on real Lebanese messages is the
  necessary next step.**
- **The lexicon shares that author**, so even the v3 result is friendlier than
  reality: I write scam probes in the register I already think in. The most
  trustworthy number in this repo is therefore still the *transfer gap* on the
  untouched baseline classifier, which needs no lexicon at all.
- **The samples are small.** 40 held-out probes puts the v3 recall interval at
  roughly 53–95%; all reported rates carry bootstrap 95% intervals for that
  reason, and none of them should be read to a single point.
- **v1 and v2 scores are fitted, not estimates**, and are reported only to
  demonstrate the size of that distortion.
- **The rule scorer is a stopgap**, and named as one in the code. It encodes
  today's documented patterns; attackers change wording, and a lexicon does not
  adapt on its own.
- **Arabizi has no standard spelling.** The normaliser folds digit-letters, but
  two people transliterate the same word differently.
- **The dataset ships pre-corrupted text.** 145 messages (2.4%) contain literal
  U+FFFD characters where the original had a currency symbol — destroyed before
  publication. Currency amounts are a scam signal, so their positions are
  preserved as an explicit token rather than dropped.

## Ethics

Defensive only: the system classifies messages a user already received. No scam
content is generated for distribution, no infrastructure is probed, and no
personal data is collected — messages are classified in memory and never stored.
The Lebanese institution names appear only as impersonation targets to detect.

Built for the LebNet Tech Fellows 2026 final project (Option 2: AI for Lebanon).
