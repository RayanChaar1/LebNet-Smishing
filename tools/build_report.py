"""Generate the final report PDF.

Kept in the repo so the document is reproducible rather than a loose binary:
    python3 tools/build_report.py
"""

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle
from reportlab.lib import colors
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "Report_Rayan_El_Chaar.pdf"
S = getSampleStyleSheet()

title = ParagraphStyle("T", parent=S["Normal"], fontName="Times-Bold", fontSize=12.5,
                       leading=15, spaceAfter=2, textColor=colors.black)
sub = ParagraphStyle("S", parent=S["Normal"], fontName="Times-Roman", fontSize=9.8,
                     leading=12, spaceAfter=8, textColor=colors.black)
h = ParagraphStyle("H", parent=S["Normal"], fontName="Times-Bold", fontSize=10.3,
                   leading=12.3, spaceBefore=7, spaceAfter=2, textColor=colors.black)
body = ParagraphStyle("B", parent=S["Normal"], fontName="Times-Roman", fontSize=9.3,
                      leading=11.6, alignment=TA_LEFT, spaceAfter=3, textColor=colors.black)
cap = ParagraphStyle("C", parent=S["Normal"], fontName="Times-Italic", fontSize=8.5,
                     leading=10.3, spaceBefore=2, spaceAfter=6, textColor=colors.black)

doc = SimpleDocTemplate(str(OUT), pagesize=letter, topMargin=0.7 * inch,
                        bottomMargin=0.55 * inch, leftMargin=0.85 * inch,
                        rightMargin=0.85 * inch)
st = []


def table(data, widths):
    t = Table(data, colWidths=widths, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.3),
        ("TOPPADDING", (0, 0), (-1, -1), 2.3),
        ("LINEABOVE", (0, 0), (-1, 0), 0.6, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.black),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
    ]))
    return t


def P(text, style=body):
    st.append(Paragraph(text, style))


P("Does Off-the-Shelf Scam Detection Work in Lebanon? Measuring a Cross-Language "
  "Transfer Gap, and Then Measuring My Own Overfitting", title)
P("Rayan El Chaar &nbsp;&middot;&nbsp; rayanchaar22@gmail.com &nbsp;&middot;&nbsp; "
  "LebNet Tech Fellows 2026, Option 2 (AI for Lebanon)", sub)

# The submission form caps video uploads at 10 MB, so the demo video lives on
# Drive and its link is carried here instead. Written by:
#     echo "<drive-url>" > VIDEO_LINK.txt && python3 tools/build_report.py
# and by "<github-url>" > GITHUB_LINK.txt for the repo.
_links = []
for label, fname in (("Demo video", "VIDEO_LINK.txt"), ("Code", "GITHUB_LINK.txt")):
    f = Path(__file__).resolve().parent.parent / fname
    if f.exists() and f.read_text().strip():
        _links.append(f"<b>{label}:</b> {f.read_text().strip()}")
if _links:
    P(" &nbsp;&middot;&nbsp; ".join(_links), sub)

P("1. Abstract", h)
P("Since Lebanon's 2019 financial collapse, SMS and WhatsApp fraud has become a documented "
  "national problem, with public warnings from the Internal Security Forces, UNHCR Lebanon and "
  "SMEX. This project asks whether a scam detector built from publicly available data works on "
  "Lebanese messages. A classifier trained on the Mendeley SMS phishing corpus (5,971 English "
  "messages) reached 97.7% accuracy and 100% recall on its own test distribution. On held-out "
  "Lebanese probes it fell to 64% recall while wrongly flagging 45% of ordinary messages, and to "
  "25% recall on Arabizi (Arabic written in Latin letters). That failure cannot be repaired by "
  "better training: the corpus contains no Arabic, so every Arabic feature is zero for every "
  "training row and there are no weights to learn. I therefore routed messages by detected language "
  "and scored Arabic and Arabizi with a knowledge-based scorer derived from the attack structure in "
  "the published reports. On the batches used during development this reached 100% recall at 0% "
  "false alarms — a figure I do not report as a result, because those batches had been consumed as "
  "development sets. A third batch, written after development stopped and evaluated once, gives the "
  "honest estimate on a clean batch: 76% recall at 8% false alarms, replicated by an earlier "
  "held-out batch at 74%. The distance between 100% and 75% is the "
  "most useful thing this project produced. Two conclusions follow: importing a security model "
  "trained elsewhere gives Lebanese users a false sense of protection precisely where they are most "
  "exposed, and a detector tuned against its own test set overstates itself by more than the entire "
  "improvement it claims.")

P("2. Introduction and Problem Statement", h)
P("The currency collapse turned Lebanese phones into a hunting ground. The Internal Security "
  "Forces have warned about WhatsApp fraud that advertises remote work, sends a small genuine "
  "payment into the victim's e-wallet to build trust, then moves them onto a phishing investment "
  "site. SMEX has reported organised rings targeting Whish Money users, including people running "
  "fundraising and humanitarian transfers. UNHCR Lebanon repeatedly warns about scams impersonating "
  "cash-assistance programmes aimed at refugees. The people targeted are frequently those least "
  "able to absorb the loss.")
P("Two features make this hard. First, the messages arrive in three written forms: English, Arabic "
  "script, and Arabizi, in which Arabic is written in Latin letters using digits for sounds English "
  "has no letter for (3 for the Arabic letter ain, 7 for haa, 2 for hamza) — for example "
  "&ldquo;fi 7awale 250 dollar 3am tentazrak&rdquo;. Second, the scams name local institutions "
  "(Whish Money, OMT, Alfa, fresh dollars, UNHCR cash assistance) that appear in no international "
  "training corpus. My goal was to test whether public data is enough, and to build something that "
  "works if it is not.")

P("3. Methodology", h)
P("<b>Data.</b> The Mendeley SMS Phishing Dataset (5,971 English messages labelled ham 4,844 / "
  "spam 489 / smishing 638). Two defects in the published file were fixed rather than inherited: "
  "label casing was inconsistent (&ldquo;Smishing&rdquo; and &ldquo;smishing&rdquo; as separate "
  "strings, which silently yields six classes instead of three), and 145 messages contain literal "
  "U+FFFD characters where a currency symbol was destroyed before publication. Because a currency "
  "amount is itself a scam signal, those positions are preserved as an explicit token rather than "
  "deleted.")
P("<b>Features and models.</b> Word unigrams and bigrams, character n-grams of length 3&ndash;5 "
  "within word boundaries (these catch deliberate obfuscation such as &ldquo;b4nk&rdquo; that word "
  "features miss), and eleven handcrafted signals: length, digit and uppercase ratios, punctuation "
  "density, URL presence, long digit runs, currency mentions and urgency-word counts. I compared "
  "multinomial naive Bayes, logistic regression and a linear SVM, all with balanced class weights, "
  "because ham is 81% of the corpus and an unweighted model can score well overall while missing "
  "most scams. Selection used macro F1 on a held-out stratified 20% split with smishing recall as "
  "tie-breaker, plus 5-fold cross-validation on the training split only.")
P("<b>Probe batches.</b> 186 Lebanese probes in four batches, none of them in training. Scams "
  "reproduce the patterns described in the ISF, UNHCR and SMEX reports; legitimate entries are "
  "ordinary Lebanese traffic a detector must not flag. v1 (54) covers one pattern per language. v2 "
  "(51) was written to be harder: code-switched text, since real Lebanese messages mix all three "
  "registers in a sentence; obfuscated text; and hard negatives, above all real one-time-password "
  "texts, which legitimately carry an institution, a code and urgency at once. v3 (40) and v4 (41) are described "
  "in section 4 and exists because v1 and v2 stopped being test sets. All probes are author-written, "
  "so they test pattern generalisation rather than memorisation of real traffic.")

P("4. Implementation and Results", h)
P("<b>In-distribution performance.</b> Naive Bayes was selected.")
st.append(table([
    ["model", "macro F1", "smishing recall", "smishing prec.", "5-fold CV recall"],
    ["naive Bayes", "0.921", "0.867", "0.933", "0.853 ± 0.051"],
    ["linear SVM", "0.897", "0.867", "0.888", "0.873 ± 0.043"],
    ["logistic reg.", "0.891", "0.852", "0.886", "0.865 ± 0.046"],
], [1.2 * inch, 0.8 * inch, 1.1 * inch, 1.0 * inch, 1.3 * inch]))
P("Overall accuracy 97.7%. One detail matters: of the 17 missed smishing messages, all 17 were "
  "labelled spam and none ham. The model never called a scam legitimate, so under a "
  "flagged/not-flagged view its harmful-message recall is effectively complete.", cap)

P("<b>The transfer gap.</b> The same model, on the Lebanese probes:")
st.append(table([
    ["language", "scam recall", "false alarms"],
    ["English", "86% [75–97]", "51% [36–67]"],
    ["Arabic script", "68% [52–84]", "61% [45–79]"],
    ["Arabizi", "25% [8–42]", "13% [0–26]"],
    ["overall", "64% [54–74]", "45% [36–56]"],
], [1.4 * inch, 1.45 * inch, 1.45 * inch]))
P("In-distribution recall was 100%; across the Lebanese probes it is 64%, a 36-point gap. Brackets "
  "are bootstrap 95% intervals over 2,000 resamples. The Arabizi row is the one that matters, and "
  "its false-alarm rate is easy to misread: flagging 25% of scams and 13% of legitimate messages "
  "does not mean the model is cautious, it means it is not discriminating at all and is calling "
  "nearly everything safe because it recognises nothing.", cap)
P("<b>Why supervised learning cannot close it.</b> The corpus is entirely English, so every Arabic "
  "and Arabizi feature is zero for every training row. There is no weight for the model to learn, "
  "and no comparable labelled Lebanese corpus is public. Recognising that the standard tool was "
  "structurally the wrong one was the turning point of the project.")
P("<b>The mitigation.</b> Every scam in the documented reports combines the same few moves: "
  "impersonate an institution, invoke money, apply time pressure, threaten an existing account, "
  "dangle earnings, and ask for a credential or a click. That structure survives translation, so it "
  "can be scored directly instead of learned, and messages are routed by detected language (99% "
  "accurate). Two design choices did most of the work, and both encode a distinction rather than a "
  "keyword. First, an ask is required: a real electricity bill names an institution, a sum and a "
  "deadline, which is three signals, but never asks for your PIN. Second, an ask is a verb and not "
  "a noun — a genuine bank message contains the words &ldquo;one-time password&rdquo; without "
  "requesting one, and matching the bare noun made real OTP texts look like credential requests, "
  "the exact error the check existed to prevent.")

P("<b>The overfitting measurement.</b> This is the project's main result.")
P("Development used batches v1 and v2. Having seen which probes failed, I added signal families and "
  "corrected logic over four iterations, ending at 100% recall and 0% false alarms. That number is "
  "not evidence of anything: the test sets had become development sets. I therefore wrote a third "
  "batch after development stopped, containing attack patterns absent from the first two (school "
  "fees, fake traffic fines, fake charity appeals, insurance renewal, NGO hiring), fresh phrasing "
  "for recurring patterns, and negatives built specifically to attack the new rules. It was "
  "evaluated once, and nothing was changed afterwards.")
st.append(table([
    ["probe batch", "status", "scam recall", "false alarms"],
    ["v1 (54)", "development — fitted", "100%", "0%"],
    ["v2 (51)", "development — fitted", "100%", "0%"],
    ["v3 (40)", "contaminated by a later fix", "74% [53–95]", "24% [10–43]"],
    ["v4 (41)", "clean held out, single shot", "76% [59–94]", "8% [0–21]"],
], [1.0 * inch, 1.7 * inch, 1.3 * inch, 1.2 * inch]))
P("The honest headline is roughly 75% recall, not 100/0. The development sets "
  "concealed a 26-point recall drop — larger than the entire improvement the mitigation claims to "
  "make.", cap)

P("<b>Ablations and sensitivity.</b> (eval/run_ablations.py) Character n-grams are the strongest "
  "single feature block (0.908 macro F1) and beat word n-grams alone (0.896); the eleven handcrafted "
  "signals are weak in isolation (0.626) and add only +0.004 over word+char, so they are cheap "
  "rather than important. On the rule path, removing each signal family in turn shows the load is "
  "carried by the credential request (&minus;47% recall), money (&minus;35%), urgency (&minus;16%) "
  "and recruitment (&minus;11%). Two results are worth stating against my own design: the "
  "<i>pay_first</i> family contributes exactly +0%, so one of the six families earns nothing and is "
  "redundant with the others; and flagging on URL presence alone scores 0% recall, which disposes of "
  "the objection that this is a URL detector with extra steps — the Arabic and Arabizi scams name a "
  "link in words rather than embedding one. I left <i>pay_first</i> in place rather than deleting it, "
  "because removing it would change the shipped system and I have no unused held-out batch left to "
  "re-validate against; it is flagged in the README instead. A threshold sweep shows 3 sits at a "
  "genuine knee (85% recall / 5% false alarms), with 4 collapsing to 49% and 2 reaching 100% recall "
  "at 25% false alarms — arguably the better operating point for a protective tool, since a missed "
  "scam costs money and a false alarm costs a moment. McNemar's exact test on the paired probe "
  "verdicts gives p = 6e-15 (53 discordant pairs favouring the routed detector against 1 against), "
  "so routing certainly changed behaviour, though that test pools the fitted batches and says "
  "nothing about generalisation.")

P("<b>Does capacity close the gap? No &mdash; it widens it.</b> The claim that the failure is "
  "caused by the data rather than the model is a claim that invites one objection: that only weak "
  "models were tried. So four families were compared on identical features and splits "
  "(eval/run_model_families.py), then a transformer was trained from scratch "
  "(src/transformer.py).")
st.append(table([
    ["approach", "in-dist macro F1", "Arabic/Arabizi recall"],
    ["naive Bayes", "0.921", "49%"],
    ["MLP neural network", "0.917", "4%"],
    ["logistic regression", "0.891", "4%"],
    ["linear SVM", "0.897", "2%"],
    ["transformer from scratch", "0.812", "0%"],
    ["knowledge-based routing", "—", "~90%"],
], [1.75 * inch, 1.5 * inch, 1.7 * inch]))
P("All four learned families fall within 0.030 macro F1 of one another in-distribution, which makes "
  "them effectively indistinguishable there; out of distribution they span 2% to 49%, and the neural "
  "network is twelve times worse than naive Bayes. Capacity did not merely fail to help. "
  "High-capacity discriminative models fit the English decision boundary sharply and then "
  "confidently assign unseen Arabic to <i>ham</i>, while naive Bayes' smoothing leaves it less "
  "certain &mdash; and that residual uncertainty is what accidentally preserves some recall.", cap)
P("The transformer supplies the mechanism rather than just another data point. It is a "
  "105,000-parameter character-level encoder &mdash; learned embeddings, sinusoidal positions, "
  "multi-head self-attention with a padding mask, pre-norm residual blocks, mean pooling &mdash; and "
  "it reaches 0% recall on Arabic because 73% of the characters in the Arabic probes never appear in "
  "the training corpus. Those embeddings were never updated from random initialisation, so the model "
  "is not reasoning poorly about those messages; it is not representing them at all. Character level "
  "was chosen deliberately to give the neural approach its fairest chance, since a word-level model "
  "has no entry for any Arabic word and the outcome would have been predetermined. The honest "
  "boundary: a transformer trained from scratch on 4,776 messages is not a pretrained language "
  "model, and what a modern multilingual model would contribute here is not attention but prior "
  "exposure to Arabic, which this corpus cannot supply. That is untested for lack of API access and "
  "is recorded as future work rather than assumed.")

P("<b>Threat model and engineering.</b> A detector is only meaningful against a stated adversary, so "
  "THREAT_MODEL.md names the assets (wallet balances, OTPs, national ID numbers, aid eligibility, "
  "and trust in real institutions), the adversary's assumed capabilities &mdash; including that they "
  "can read this public repository and therefore know the lexicon &mdash; and the deliberate scope "
  "exclusions: no sender reputation, no URL fetching, no conversation history, no blocking. Every "
  "byte of input is treated as hostile data and never as instruction; nothing is fetched, executed "
  "or stored. Accepted risks are stated with measurements, including the 7% synonym-substitution "
  "evasion that no lexicon can close by construction. The system also ships as a pipeable CLI "
  "scanning 2,050 messages per second per core (0.489 ms each) with no network calls, so it is "
  "deployable on a handset or an on-premise gateway rather than requiring a cloud round trip, and "
  "with 28 regression tests &mdash; most of them written for bugs that were real, including the "
  "leet/Arabizi digit collision and the benign-padding veto exploit.")

P("<b>Adversarial robustness.</b> (eval/run_adversarial.py) Every figure above assumes a static "
  "attacker who writes scams the way the reports describe them; real operations iterate against "
  "whatever filter is deployed. Rewriting the caught scams with evasion techniques spammers "
  "actually use found the detector trivially breakable. A single Arabic diacritic &mdash; "
  "<i>bataqa</i> written with a fatha, invisible to a reader &mdash; evaded 67% of the time, "
  "because every term table matched exact substrings; spelled-out domains evaded 31%, leetspeak "
  "28%, and three techniques combined 48%. Worse, the benign veto I had added to cut false alarms "
  "turned out to be an exploitable door: appending &ldquo;do not share this code with anyone&rdquo; "
  "to a scam got it through 20% of the time. I had built the bypass myself while trying to make the "
  "system friendlier, which is the general lesson &mdash; every exception added for usability is an "
  "interface an adversary can reach. The fix was to normalise evasions before matching (Arabic "
  "diacritics and alef folding, homoglyphs, zero-width characters, in-word leetspeak, spaced "
  "letters, spelled-out domains), applied to the search terms as well as the text, and to narrow "
  "the veto so it cannot excuse a message carrying an explicit demand. Maximum single-technique "
  "evasion fell to 7% and the combined attack to 11%, with diacritics, homoglyphs, zero-width and "
  "spelled domains all reduced to zero. Two of my own bugs surfaced here: the signal loop matched "
  "raw terms while only the ask and benign tables used normalised ones, and leet folding (3&rarr;e) "
  "ran before Arabizi folding (3&rarr;a), so Arabizi terms normalised to a string that could never "
  "match. Hardening was not free &mdash; false alarms rose on the development batches &mdash; and "
  "that security/usability tradeoff is the shape of the work rather than an aside.")

P("5. Discussion and Analysis", h)
P("<b>The corpus explains its own failure.</b> Inspecting the classifier's most "
  "smishing-indicative words gives <i>claim, prize, guaranteed, have won, awarded, paytm, selected "
  "to</i>, and for spam <i>tone, 150p, ringtone, co uk, tones, 8007, uk, noida</i>. That is UK "
  "premium-SMS and Indian-service spam: 150p is a UK premium rate, Noida is an Indian city, Paytm an "
  "Indian wallet. There is nothing about Whish, OMT, fresh dollars or cash assistance. The transfer "
  "gap is therefore not a mystery to be explained by domain shift in the abstract — the learned "
  "vocabulary is visibly the wrong country's, and this is the mechanism behind every number in "
  "section 4.")
P("The held-out failures are diagnostic rather than random, and they say something specific about "
  "what kind of system this is. <b>All five missed scams are new vocabulary, not new structure</b>: "
  "&ldquo;dear depositor&rdquo;, school fees, insurance renewal, &ldquo;forward your family "
  "size&rdquo;. The four-signal model of an attack was right; the word lists simply do not reach "
  "phrasing they have not seen. That is the ceiling of knowledge-based detection, and it is why the "
  "scorer is called a stopgap in the code rather than a solution. A lexicon cannot generalise, and "
  "attackers rewrite wording for free.")
P("<b>The most instructive false alarms are the real anti-scam advisories.</b> Genuine ISF and "
  "UNHCR messages warning people about phishing were themselves flagged as phishing. A warning "
  "necessarily names the same institutions, invokes the same urgency, and mentions PINs and OTPs; it "
  "is textually almost identical to the thing it warns about. Any keyword- or structure-based "
  "detector inherits this, and the cost is not academic: the messages most worth delivering are the "
  "ones most likely to be suppressed. The two remaining false alarms are legitimate messages that "
  "genuinely do demand action — a university asking a student to confirm a payment plan — which "
  "marks the honest limit of treating an ask as evidence of fraud.")
P("The baseline failure also ran in both directions at once. A system that misses a third of scams "
  "while wrongly flagging nearly half of ordinary messages is not merely weak, it is "
  "counterproductive: users who receive false alarms stop believing the warnings, which removes the "
  "protection the true positives were meant to provide.")
P("<b>Limitations.</b> Every probe is author-written; the scams reproduce documented patterns but "
  "are not collected traffic. The lexicon shares that author, so even the v3 figure is friendlier "
  "than reality, because I write scam probes in the register I already think in. The most "
  "trustworthy number here is therefore the transfer gap on the untouched baseline classifier, "
  "which requires no lexicon at all. Sample sizes are small: 40 held-out probes put the recall "
  "interval at roughly 53&ndash;95%, which is why every rate carries a bootstrap interval and none "
  "should be read as a point estimate. Validation on real collected Lebanese messages is the "
  "necessary next step.")
P("<b>Ethics.</b> The system is defensive only. It classifies messages a user already received, "
  "generates no scam content, probes no infrastructure, and stores nothing — messages are "
  "classified in memory. Lebanese institution names appear solely as impersonation targets to "
  "detect.")

P("6. Reflection on Learnings", h)
P("The most useful habit I picked up was verifying that data exists before designing around it. An "
  "earlier version of this project depended on a source that turned out to sit behind an "
  "authenticated API, and I only discovered that after building toward it. Here I confirmed the "
  "corpus was downloadable before writing a line of modelling code, which cost ten minutes and "
  "saved days.")
P("The second lesson was that a good score can hide a useless system. 97.7% accuracy and 100% "
  "in-distribution recall looked like a finished project, while the model was in fact blind to most "
  "of the population it was meant to protect. The only reason I found out is that I built a test "
  "set which deliberately did not resemble the training data. I now treat an out-of-distribution "
  "probe set as part of the definition of done rather than an optional extra.")
P("The third lesson was sharper, and I learned it on myself. After several rounds of fixing "
  "whatever my probe set caught, the detector scored 100% recall at 0% false alarms, and for a "
  "moment that felt like the finish line. It was not a result at all — I had been tuning against my "
  "own test data, so the score measured memorisation rather than ability. Writing a fresh held-out "
  "batch and committing in advance to publish whatever it said, with no patching afterwards, "
  "dropped the honest figure to about 75% recall. Discarding a perfect score I had "
  "spent a day producing was the least comfortable decision in the project and the one I would "
  "defend hardest, because the 26-point difference between those two numbers is exactly the amount "
  "by which I would otherwise have misled anyone who relied on this.")
P("The hardest technical moment was accepting that more machine learning was not the answer. I "
  "spent time looking for a way to make the classifier handle Arabizi before working out that no "
  "such way exists with this data, because the features are identically zero during training. "
  "Choosing a knowledge-based component felt like a retreat from the more interesting technique, "
  "and it was clearly the right call. The most rewarding part is that the project's two central "
  "results are both negative — the imported model does not work here, and my own fix is "
  "substantially weaker than it first appeared — and are more useful than another accuracy number "
  "would have been, because a Lebanese user protected by an overstated detector is not actually "
  "protected.")

doc.build(st)
print("wrote", OUT)
