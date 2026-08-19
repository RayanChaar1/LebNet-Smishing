# Draft email to the LebNet teaching team

Send this before submitting. Your Aug 1 proposal described a curriculum-grounded
tutor; you're submitting a smishing detector. A short note now prevents a
reviewer opening the submission and thinking it's the wrong project.

Keep it brief — you're informing them, not asking permission, and the proposal
was optional in the first place.

---

**Subject:** Change of final project topic — Rayan El Chaar

Hi,

A quick note ahead of the Aug 20 deadline: my final project changed topic after
I submitted the optional proposal, and I wanted to flag that rather than have it
surface as a surprise.

The proposal described an AI tutor grounded in the CRDP curriculum. What I'm
submitting instead is still Option 2 (AI for Lebanon), but in security:

**"Does off-the-shelf scam detection work in Lebanon?"** — a smishing detector
for SMS and WhatsApp fraud, and a measurement of why the obvious approach fails
here.

The short version: I trained a classifier on the public Mendeley SMS phishing
corpus, which reaches 97.7% accuracy and 100% recall on its own test set. On
Lebanese messages — the scam patterns the ISF, UNHCR Lebanon and SMEX have
publicly documented, in English, Arabic and Arabizi — it drops to 64% recall
while wrongly flagging 45% of ordinary messages, and to 25% recall on Arabizi.
That gap can't be closed by more training, because the corpus contains no Arabic
at all. Routing by language and scoring the documented attack structure recovers
most of it, and I then red-teamed the result to see how it holds up against an
attacker who adapts.

I also want to be upfront that the most useful finding was about my own method:
after several rounds of fixing whatever my test set caught, the detector read
100% recall and 0% false alarms — a number that turned out to be worthless,
because I'd been tuning against my own test data. Held-out batches written after
development stopped put the honest figure at roughly 75% recall.

The tutor project is still in a working state if the change of topic is a
problem — please let me know and I'll discuss.

Thanks,
Rayan El Chaar
rayanchaar22@gmail.com
