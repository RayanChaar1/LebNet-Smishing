# Recording runbook

Everything below was dry-run and timed. The point is that nothing on camera
takes longer than a second and nothing wraps.

---

## Before you hit record (5 minutes)

```bash
cd "~/Desktop/LebNet Smishing"

# 1. Train once, so the model is cached and no scene waits 18 seconds.
python3 src/train.py

# 2. Confirm everything still passes.
python3 -m pytest tests/ -q          # expect: 28 passed

# 3. Start the app in a second window, for the live demo.
streamlit run src/app.py             # http://localhost:8501
```

**Terminal setup**

- Font size 16–18pt. Anything smaller is unreadable once the video is compressed.
- Width ≥ 80 columns. Every demo panel is ≤ 77 wide, so 80 is enough.
- Dark theme, and clear scrollback (`clear`) between scenes.

**Do not** run the raw eval scripts on camera. `run_transfer_eval.py` prints 123
lines at 139 columns and `train.py` takes 18.5 seconds. Use the demo driver.

---

## The scenes

Each is one command, prints instantly, fits the screen.

| Time | Command | Shows |
|---|---|---|
| 0:22 | `python3 tools/demo.py baseline` | 97.7% accuracy, 100% recall |
| 0:45 | `python3 tools/demo.py finding` | the 36-point transfer gap |
| 1:20 | `python3 tools/demo.py capacity` | classical vs neural vs transformer |
| 1:52 | *(app window)* | the two-message contrast |
| 2:22 | `python3 tools/demo.py adversarial` | evasion before/after |
| 2:40 | `python3 tools/demo.py honesty` | the overfitting table |

`python3 tools/demo.py` on its own lists them. `python3 tools/demo.py all` runs
the lot back to back — useful for a rehearsal pass.

If the app misbehaves during the live beat, `python3 tools/demo.py live` prints
the same two verdicts in the terminal as a fallback.

---

## The live demo (1:52) — rehearse this one

It is the most persuasive fifteen seconds in the video, and the only part where
something can go wrong on camera.

1. In the app, paste the **fake Whish transfer**:

   ```
   Whish: fi 7awale 250 dollar 3am tentazrak. Fout 3al link w 7ott el PIN taba3 wallet-ak.
   ```

   → flags, expander shows which signals fired.

2. Then paste the **real OMT receipt**:

   ```
   Wselet 7awaltak 150 dollar 3a OMT. El reference 8842190. Shoukran.
   ```

   → does **not** flag.

Say the line while the second result is on screen: *both mention money, both name
a Lebanese institution, only one asks you for something.*

Both are in the app's example dropdown, so you can select rather than type — but
typing at least the first one looks better on camera.

---

## Timing

The script runs slightly over 3:00 at a normal pace. That is deliberate; cutting
is easier than padding. If you run long, drop in this order:

1. The naive-Bayes-vs-neural detail at 1:20 — keep the transformer's 0% and the
   73%-unseen-characters explanation, which is the memorable part.
2. The second live demo — keep the scam, describe the receipt in words.
3. The middle paragraph of the red-teaming section at 2:22.

**Do not cut the closing section.** Being the person who caught their own
overfitting and published the lower number is the strongest thing in the project.

---

## If something breaks

| Symptom | Fix |
|---|---|
| `no trained model` | `python3 src/train.py` |
| demo panel shows `?` in a column | a results JSON is missing — rerun that eval script once |
| app won't start | port busy: `streamlit run src/app.py --server.port 8503` |
| transformer scene missing numbers | `python3 eval/run_transformer.py` (~1 min, needs torch) |

Nothing in the demo driver recomputes a result — every number is read from the
JSON the eval scripts wrote, so the video cannot disagree with the report.

---

## After recording

1. Send the note in `EMAIL_TO_TEACHING_TEAM.md` (topic changed from the proposal).
2. Submit: the zip on your Desktop, `Report_Rayan_El_Chaar.pdf`, and the video.
3. `git log --oneline` should show a clean history if anyone asks how it was built.
