# Next experiments: what each paper still needs

Written 23 December 2026, before any of these runs. Endpoints and decision rules below are fixed. If one must change, add
a dated note at the end and keep the old text. Every result is reported, whichever way it goes.

## 1. What each paper needs

| Paper | State | Weak point | What to do |
|---|---|---|---|
| **Conference paper** (`conference_paper/paper`) | complete draft, 6 pages | CanDx is compared with a student that was never *trained* with raw cases; losses on known diseases are measured but not fixed; one dataset | **A, C, E** first, then B and D |
| Paper 1 (`agrivlm/paper/final`) | finished, frozen | the data study (plan 08) is missing from the text | text edit only, no GPU |
| Paper 2 (context, AgMMU) and the transfer study | pilot only | a lower AgMMU score may come from the answer format, not from lost ability | **F** |
| Paper 3 (renaming, CCT) | main endpoint failed | the negative result is clear | no more runs; one paragraph in the thesis |
| Paper 4 draft (`agrivlm/paper_dx`) | replaced by the conference paper | claims "parity" with retraining, reports a 66.6% figure that includes training photos | do not submit; **G** gives the honest interval |
| Journal study (`journal_memory_updates`) | pilots only | the update rule helped on PlantWild and hurt on rice | keep its own protocol; C is a possible ingredient. Its reserved test photos are not used here |

The conference paper can be submitted without these runs. A and E would remove the two objections a reviewer is most
likely to raise. C could turn the paper from "we found a problem" into "we found it and reduced it".

## 2. The experiments

Common to A–D: VQA-Bench, the five archived category folds, seeds 0–2, InternVL3-1B, five epochs, the archived training
recipe. New names are scored on 482 photos per seed, known names on the 97 official test photos. Differences are paired
by case. Intervals resample photos (10,000 draws); a second interval resamples categories.

### A. Is it the list, or just training with context?
The student is trained with five raw cases in the prompt, the same way CanDx is trained with its list.
- **Primary (A1):** new-disease naming, CanDx minus raw-trained, all photos stored.
- **Rule:** the claim "a list works better than raw cases" stays if the 95% photo interval is above 0. If not, the paper
  must say that training with any retrieved context explains the gain.
- Secondary: list without renaming minus raw-trained (A2), open questions (A3), trained minus untrained raw cases (A4).

### B. What must the expert supply?
The prompt holds the five names only, with no stored question–answer pairs.
- **Primary (B1):** new-disease naming, names-only minus full CanDx.
- **Rule:** if the lower 95% bound is at least −5 points, the paper may say that labelled photos without written answers
  are enough for naming. Open questions (B2) are reported next to it, because losing the cases may cost more there.

### C. Can the losses on known diseases be reduced? (the new method)
Today a training question always comes with the same list, so the student never sees its list change. In
**variable-library training** every question has four lists, each from a random part of the training library (30–100% of
the other categories; the question's own category always stays). One list is drawn at each use. The answer stays the
same while the competing names change.
- **Primary (C1):** change of known-disease naming after the update, variable minus fixed library (a difference of
  differences).
- **Rule:** success needs both (i) the 95% photo interval of C1 above 0 and (ii) new-disease naming not clearly worse
  (C2: difference above −3 points and lower bound above −6). With (i) only, report a trade-off. Without (i), report a
  negative result.
- C0 repeats it without renaming, to separate the two ideas. Lost and repaired answers are counted for all systems.

### D. Is the comparison with fine-tuning fair?
Fine-tuning on the new photos alone forgets old diseases, but nobody would deploy that. Here the update also replays as
many random old turns as there are new ones. Only the 97 official test photos count, never photos used in training.
- **Primary (D1):** open F1 on known diseases, after minus before, with replay.
- **Rule:** if the lower 95% bound is above −3 points, the paper must say that replay removes most forgetting and compare
  its new-disease naming with CanDx (D4) in the abstract. The intervals will be wide (97 photos); say so.

### E. Does it hold on a second dataset?
PlantWild, 89 classes (59 diseases, 30 healthy). Only its **official training partition** is used: 1,778 photos to store
and train on, 889 other photos to ask about (589 of them diseases). The disease classes form five folds; healthy classes
are always known. Task: naming. The answer must equal the label after normalising case and punctuation. The official
validation and test photos stay untouched for the journal study.
- **Primary (E1):** new-disease naming, CanDx minus raw-trained. **Primary (E2):** known-class naming, after minus before.
- **Rule:** "the gain replicates" if E1 is above 0 (95% interval); "the losses replicate" if E2 is below 0.
- E3–E5 repeat C here. The same photos are asked in every fold; the intervals respect this.
- Limits: labels come from web photos, near-duplicates were removed automatically, and the base model may have seen some
  photos in pretraining. All systems share these limits.

### F. AgMMU: lost ability or lost answer format? (paper 2)
771 questions, the original student against the fine-tuned paper-1 students. Three photo conditions: the question's own
photos, no photos, photos from another inquiry. Two readouts: the option letter (all four cyclic orders) and the
length-normalised probability of each option's text as an answer to the open question.
- **Primary (F1):** under the text readout, the change (tuned minus original) of accuracy with own photos minus accuracy
  with other photos. Whole inquiries are resampled.
- **Rule:** a loss under both readouts supports a real transfer loss. A loss only with letters points to the answer
  format. A wide interval means undecided. None of this proves that knowledge was erased.
- A text score corrected for how likely each option is without the question is a sensitivity check.

### G. Re-analysis of saved predictions (no training)
Photo-level intervals for all headline comparisons, and the difference between CanDx and a student trained on all
categories with its 90% interval. "Equivalent within 5 points" may be written only if that interval lies inside ±5.

## 3. Safeguards
- **Lost files.** The embeddings and prompts were lost on 14 December. They are rebuilt and compared with the archived
  lists of every evaluation photo. Training cannot start unless the first category agrees for at least 99.5% of photos
  and the full order for at least 98%. The archived reference cases were not saved, so they cannot be compared.
- **Reproduction.** One archived CanDx model (fold 0, seed 0) is trained again first (R). Small differences are normal on
  a GPU. If its naming accuracy differs from the archived one by more than about 5 points on either group, stop and look
  before using old and new runs in one table.
- **Several questions.** There is one primary comparison per question and seven in total. The intervals are not adjusted for that;
  the paper must say so.
- **Early looks.** `SEED_LIST=0` gives a progress check. It never stops or changes an experiment.
- **What can be detected.** From the saved runs, the interval for new-disease naming is about ±4 points and for the change
  in known naming about ±2.3. Effects smaller than that will stay open.

## 4. Order and time

Estimates from the measured 25 minutes per fold model (training and answers) on one 3g.47gb slice. A smaller slice is
slower, and waiting for a free slice is not included.

| Job | Content | Models | GPU time |
|---|---|---|---|
| `cf_main1` | R, A, C, D | 76 | 25–32 h |
| `cf_readout` | F | none (reads saved models) | 2–4 h |
| `cf_pw1` | E, first seed of all systems, then the others | 75 | 25–31 h |
| `cf_main2` | finishes `cf_main1` if needed, then B, C0 | 30 | about 13 h |
| `cf_pw2` | finishes `cf_pw1` if needed | – | – |

In total about 65–80 GPU hours: three to five days in the queue, inside one 15-day booking. If time is short, A, C and
the first seed of E matter most.

## 5. After the runs
1. Read `outputs/conf/analysis/report.md` against the rules above.
2. Update the paper: A in Table I, C as a new subsection, D in Table IV, E as a new section, G in the text.
3. If C and E succeed, aim for a stronger venue. If A fails, rewrite the claim before submitting anywhere.

## Changes after 23 December 2026
None.
