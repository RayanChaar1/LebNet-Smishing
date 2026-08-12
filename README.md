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
| English | 100% | 38% |
| Arabic script | 60% | 50% |
| **Arabizi** | **10%** | 12% |
| overall | 56.7% | 33.3% |

That is a **43-point transfer gap**. Two things are worth naming precisely:

1. **The low Arabizi false-alarm rate is not a strength.** The model flags ~10%
   of scams and ~12% of legitimate messages — it is not discriminating at all,
   it is calling nearly everything `ham` because it recognises nothing.
2. **It fails in both directions at once.** Missing half the scams while wrongly
   flagging a third of ordinary messages makes it unusable: users who get false
   alarms stop trusting the warnings.

### Why this cannot be fixed by training harder

The corpus is entirely English. Every Arabic or Arabizi feature is zero for every
training row, so there is no weight for a supervised model to learn. No amount of
tuning produces Arabic competence from English-only data, and no comparable
labelled Lebanese corpus is public. Supervised learning has nothing to learn from.

### What actually helps

Every scam in the documented reports combines the same four moves: **impersonate**
an institution, invoke **money**, apply **time pressure**, and **ask** for a
credential or a click. That structure survives translation, so it can be scored
directly rather than learned. Messages are routed by detected language: English
to the classifier, Arabic and Arabizi to the knowledge-based scorer.

| | scam recall | false alarms |
|---|---|---|
| classifier only | 56.7% | 33.3% |
| **routed detector** | **86.7%** | **12.5%** |

Per language, the routed system reaches **80% recall at 0% false alarms** on both
Arabic and Arabizi.

One design detail carried most of the false-alarm reduction: requiring that the
message *ask for something*. A real electricity bill names an institution, a sum
and a deadline — three of the four signals — but never asks for your PIN. Making
the "ask" mandatory removed the remaining rule-path false positive at **zero**
cost to recall.

### Where it still fails

Both residual failure modes are structural, not random:

- **All 4 missed scams are the same family** (`remote_work_invest`). Its opening
  message impersonates nobody, contains no link, and asks for nothing — *"we're
  hiring, earn 30 USD daily, reply YES"*. It is designed to look benign, and it
  genuinely lacks three of the four signals. The hardest scam to detect is the one
  that hasn't asked for anything yet.
- **All 3 remaining false positives are English**, and all come from the trained
  classifier rather than the rules — legitimate bills and telecom notices that the
  Mendeley corpus taught it to read as spam. That is a training-domain mismatch.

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
| `eval/lebanon_probes.jsonl` | 54 held-out Lebanese probes (30 scam / 24 legitimate × 3 languages) |
| `eval/run_transfer_eval.py` | The transfer-gap measurement, baseline vs routed |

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

- **The probe set is author-written.** Its scams reproduce patterns documented by
  the ISF, UNHCR and SMEX, but they are not collected messages. They test pattern
  generalisation, not real traffic.
- **The lexicon shares that author.** Some of the measured improvement is
  therefore circular: terms in the scorer can echo phrasing in the probes. The
  probes were written first and the lexicon drawn from the reports' vocabulary,
  but that does not eliminate the concern. **Validation on real collected
  Lebanese messages is the necessary next step**, and the honest headline result
  here is the *gap* (which needs no lexicon) rather than the size of the fix.
- **54 probes is small.** The per-language rates carry wide confidence intervals.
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
