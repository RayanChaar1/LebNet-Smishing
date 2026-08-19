# Threat model

A detector is only meaningful against a stated adversary. This document says who
the attacker is, what they can do, what the system is and is not trying to stop,
and where it breaks. Everything here is testable, and most of it has been tested
(`eval/run_adversarial.py`).

---

## 1. Assets

What is actually being protected, in order of value to the victim:

| Asset | Why the attacker wants it |
|---|---|
| E-wallet balance (Whish, OMT, BoB) | Directly transferable, effectively irreversible |
| Bank credentials / OTP | Account takeover during a period when moving money is already hard |
| National ID number | Enables impersonation for aid fraud and SIM swap |
| Aid eligibility (UNHCR cash assistance) | Diverts humanitarian payments from the intended recipient |
| Trust in real institutions | Once burned, victims ignore genuine bank and aid messages too |

The last one is the reason false alarms matter as much as misses. A detector that
cries wolf teaches users to dismiss warnings, which is the attacker's goal.

## 2. Adversary

**Who:** organised fraud rings, documented in Lebanon by the ISF, SMEX and UNHCR.
Not nation-state actors, not targeted spear-phishing of specific individuals.

**Capabilities assumed:**

- Send SMS and WhatsApp messages at volume to Lebanese numbers, from foreign
  numbers or spoofed sender IDs.
- Write fluently in Arabic, Arabizi and English, and code-switch mid-sentence.
- Register lookalike domains (`whish-verify.info`, `blom-online-verify.com`).
- Make small real payments into a victim's wallet to establish trust before the
  extraction step — this is the documented ISF pattern and it is why an early
  message in the sequence contains no fraudulent request at all.
- **Read this repository.** It is public. The lexicon, thresholds and
  normalisation rules are all visible to the attacker.
- Iterate: rewrite messages until they get through.

**Capabilities explicitly *not* assumed:**

- Compromising the device or the messaging app.
- Intercepting or modifying SMS in transit.
- Access to the user's contacts or transaction history.
- Breaking cryptography.
- Poisoning the training corpus (it is a fixed published dataset).

## 3. What the system is trying to do

**In scope:** given the text of a single received message, decide whether it
matches a documented fraud pattern, and explain why in language the recipient can
act on.

**Out of scope, deliberately:**

- **Sender reputation.** No access to number reputation, carrier data or send
  volume. A real deployment would have these and they would likely outperform
  everything here — a foreign number blasting 10,000 identical messages is a far
  stronger signal than any wording.
- **Link analysis.** URLs are counted, never fetched or resolved. Fetching an
  attacker-supplied URL from a user's device leaks that the message was read and
  can itself be an attack.
- **Conversation history.** Each message is judged alone, which is why the
  trust-building opener in the ISF pattern is the hardest case (see §5).
- **Blocking or intervention.** The system advises; it never intercepts or
  deletes. Deciding for the user is both out of scope and, given the false-alarm
  rate, unjustifiable.
- **Account recovery** once a victim has already been defrauded.

## 4. Trust boundaries

```
  attacker-controlled                    user's device                   this repo
 ┌────────────────────┐            ┌───────────────────────┐      ┌──────────────────┐
 │ message text       │ ─────────▶ │  detector (local)     │ ◀─── │ lexicon, model   │
 │ (fully untrusted,  │            │  - no network calls   │      │ (public, so also │
 │  adversarial)      │            │  - no storage         │      │  attacker-known) │
 └────────────────────┘            │  - text in, verdict   │      └──────────────────┘
                                   │    out                │
                                   └───────────────────────┘
```

Every byte of input is attacker-controlled and is treated as hostile data, never
as instruction. Nothing is fetched, executed, or persisted. The classifier is
loaded from a local pickle produced by `src/train.py` from a published dataset —
worth naming because unpickling arbitrary files is itself an execution risk, so
this must never load a model from an untrusted source.

## 5. Known attacks, with measurements

Measured in `eval/run_adversarial.py`. Rates are the share of previously-caught
scams that escape after rewriting.

| Attack | Before hardening | Now | Status |
|---|---|---|---|
| Arabic diacritic insertion | 67% | 0% | Mitigated by normalisation |
| Spelled-out domain (`bit dot ly`) | 31% | 0% | Mitigated |
| Homoglyphs (Cyrillic `а` for `a`) | 16% | 0% | Mitigated |
| Zero-width character injection | 21% | 0% | Mitigated |
| Leetspeak (`b4nk`) | 28% | 5% | Largely mitigated |
| Arabizi respelling (`7`↔`h`) | 20% | 4% | Largely mitigated |
| Benign padding (veto exploit) | 20% | 6% | Narrowed, not closed |
| Synonym substitution | 7% | 7% | **Not mitigated** |
| Combined (3 techniques) | 48% | 11% | — |

### Accepted risks

**Synonym and paraphrase attacks (7%).** Rewriting "verify" as "authenticate"
defeats a lexicon by definition. No amount of term-list work fixes this, because
the attacker can always reach for a word not on the list. This is the structural
ceiling of knowledge-based detection and is why the scorer is called a stopgap in
the code.

**The trust-building opener.** The documented ISF sequence begins with a message
that impersonates nobody, contains no link, and asks for nothing — *"we're
hiring, 30 USD a day, reply YES"*. It is designed to be unremarkable. Catching it
requires conversation-level context the system does not have, and a
message-level detector cannot solve it in principle.

**The lexicon is public.** An attacker who reads `src/lebanese.py` knows exactly
which terms are scored and can avoid them. This is a real cost of open-sourcing,
accepted for two reasons: the defensive value of a Lebanese-specific detector
existing at all outweighs it, and a secret lexicon is security by obscurity that
would fail against anyone probing the deployed system anyway. The right long-term
answer is learned detection over real Lebanese data, which does not have this
property.

**Vocabulary drift.** Every miss on both held-out batches was new vocabulary, not
new structure — scholarship fees, fund "recovery", insurance renewal. The lexicon
ages; a deployed version needs a maintenance process, and there is not one.

## 6. Failure modes and who they hurt

| Failure | Consequence | Measured rate (held-out v4) |
|---|---|---|
| Miss a scam | Victim may lose money they cannot replace | 24% of scams |
| Flag a real message | Erodes trust; user starts ignoring warnings | 8% of legitimate messages |
| Flag a genuine anti-scam advisory | **Suppresses the warning itself** | observed on v3 |

That third row is the one to worry about. Real ISF and UNHCR messages warning
people about phishing were flagged as phishing, because a warning names the same
institutions, invokes the same urgency and mentions the same PINs as the fraud it
describes. The messages most worth delivering are the ones most at risk of being
suppressed, and any keyword- or structure-based detector inherits this.

## 7. Ethics and data handling

- **Defensive only.** The system classifies messages a user already received. It
  generates no scam content for distribution, probes no infrastructure, and
  targets no individual.
- **No data collection.** Messages are classified in memory and never written to
  disk, logged, or transmitted. There is no telemetry.
- **No network egress at inference.** Nothing is fetched, including URLs found in
  messages.
- **The adversarial rewrites in `eval/run_adversarial.py`** are applied only to
  the project's own probe messages, to test the project's own detector. They are
  standard red-teaming of a system I wrote.
- **Institution names** appear solely as impersonation targets to detect. Their
  presence is not an accusation against those institutions — they are the victims
  of the impersonation too.
- **Personal data.** The published corpus is third-party English SMS; the Lebanese
  probes are author-written and contain no real personal information, real phone
  numbers, or real account identifiers.

## 8. What would change the picture

Ranked by expected effect, honestly:

1. **Sender metadata** (number reputation, send volume, sender-ID spoofing
   checks). Almost certainly a bigger win than any text model, and unavailable
   here.
2. **Real labelled Lebanese messages.** Would replace the knowledge-based scorer
   with a learned one and remove both the public-lexicon problem and the
   vocabulary-drift problem.
3. **A pretrained multilingual model.** `eval/run_transformer.py` shows a
   transformer trained from scratch reaching 0% recall on Arabic, with 73% of
   Arabic characters unseen in training. The missing ingredient is pretraining on
   Arabic, not architecture. Untested here — no API access — and stated as future
   work rather than assumed.
4. **Conversation context**, for the trust-building opener.
