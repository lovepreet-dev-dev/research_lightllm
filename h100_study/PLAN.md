# What happens when the photo library grows?

Execution plan fixed 24 December 2026 before new runs. This is an addendum to the [23 December protocol](../conference_paper/experiments/PLAN.md). Preserve all A–G contrasts, seeds, thresholds and negative results. This private, dated plan is not a public preregistration. The archive was already inspected. No new outcome is reported here.

## What is worth the H100 time?

The main paper should test whether a trained reader helps with questions, what it loses after an update, and whether those losses can be reduced. A retrieved name alone beat the reader on 97 official photos (55.7% versus 38.8%). A more complicated reader has to earn its place. The original 35.8% versus 15.1% comparison changes both training and prompt. Renaming helped by 6.2, 6.6 and −1.2 points across seeds. Neither comparison establishes a mechanism.

| Order | Work and fixed comparisons | What changes the claim |
|---|---|---|
| 1 | Project, inherited and new tests. Verify all archived inputs, restore pinned models with owner consent, reconstruct contexts, run G and verify archived scores before training. | A mismatch, missing seed or failed check blocks downstream work. |
| 2 | Two-step smoke across every model family. R repeats fold 0, seed 0. Compare full-library naming with the archive on new and known groups separately. | Stop if either absolute gap exceeds 5 points. Passing does not guarantee the missing reference cases were identical. |
| 3 | A trains on raw cases. Refit fixed CanDx for all 15 fold/seed combinations, including R. C varies distractors. H adds a common one-photo library. | Report the planned archive contrast and a same-rebuild check. If they disagree, withhold causal claims about the prompt. A confidence interval crossing zero leaves the comparison unresolved. |
| 4 | E repeats A and C on a disjoint query set drawn **only** from PlantWild train. Same 5 disease folds, 3 seeds, healthy classes always known. | Require E1 lower bound above zero and E2 upper bound below zero to claim both effects repeat. This is an internal split of a second dataset. |
| 5 | D trains a known-only model, continues on new turns alone and on new plus equally many old turns. B removes reference Q&A from the prompt. C0 turns off renaming. | D uses official test photos only. Replay has more optimizer steps at equal epochs. B still uses names derived from training answers, so isolate prompt content only. |
| 6 | F tests AgMMU response format with all three saved models. Final CPU analysis rechecks complete A–H outputs and exports the reports. | Keep F in the transfer study. Report the text and letter contrasts with inquiry intervals, including null results. |

Each stage runs through PBS. The runner splits long work by seed. Budget about 195 model fits including updates (120 on Agri-LLaVA, 75 on PlantWild), plus F, extra inference, CPU work and queue waits. At the historic 25 minutes per fit this alone is about 81 hours. Allow at least a week of booking and check actual timing after the first seed. Memory size, MIG waits and longer PlantWild evaluations can put a run beyond a booking. Never omit seeds to meet a deadline.

## H. One photo per added class without knowing the answer

The legacy photo1 code calls photo1_choice with the **query's true category**. It adds a single eligible photo of that class to the known library for a novel query and adds none for a known query. This is a diagnostic with privileged information. Retain that condition for reproducibility only.

Choose the lexicographically first training path in **every** held-out class once per fold, before seeing a query. Add all those paths to the known library. Do not replace support when self/CLIP filtering removes it. Run identical support sets for the refit CanDx, raw-trained and variable-library models. Save counts of missing support and post-filter own-class availability. Use only the 97 official test photos for H. Each appears once as new and four times as known per seed. No validation or test query determines the stored paths.

* H1 is refit CanDx minus trained raw naming on new photos. H2 measures known naming before versus after the fixed one-photo update. H3 compares the top retrieved name with refit CanDx on new photos using identical reference scoring. Also report exact top-category accuracy separately. H4 compares variable with refit on new photos. H5–H7 compare refit with trained raw, variable with refit after the full update, and the two changes on known photos. Report pre-update performance as well. These are sensitivity analyses, never replacements for A or C.
* Report each naming contrast with the original token-F1 threshold and a normalized, unambiguous training-alias check. Include per-seed deltas, paired 95% percentile intervals over photos and separately over categories (10,000 draws), correct-to-wrong and wrong-to-correct counts. Do not count repeated predictions as independent photos. No selection by seed, fold, score or cutoff.
* C1 can improve just because the model starts worse. Apply the original C1/C2 rule, then check absolute known accuracy after the update, the starting accuracy and the two transition counts. Do not call a smaller drop a better deployed model if its final score falls. Report uncertainty, including unadjusted multiple comparisons. G6's margin is exploratory given the archive was known. A nonsignificant difference is insufficient for equivalence.

## Publication decisions

Keep Paper 1 frozen. Include the plan-08 data ablation in the thesis or one replacement edition before submission. The failed CCT endpoint belongs in the thesis. Do not submit the older CanDx and conference versions separately. Exclude pooled new-only fine-tuning from performance tables. Keep PlantWild official validation/test and rice validation/test sealed for a distinct journal extension. The training-only pilots had opposite signs across crops. Do not spend the booking tuning that rule on either test set. Any new journal method needs a frozen comparison against simple retrieval, source/duplicate checks and disclosure of this conference work. Preserve separate study protocols.
