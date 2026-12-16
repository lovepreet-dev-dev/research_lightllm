# Evidence review and journal decision

Reviewed 16 December 2026. Numbers below come from existing records. All comparisons motivated by this review are retrospective. The independent tests in the [protocol](PROTOCOL.md) are prospective.

## Why expand Paper 4

| Candidate | What the record supports | Decision |
|---|---|---|
| Paper 1, including the longer revision | The full student scored 87.7 closed accuracy and 41.8 open F1. VQA-only training for five epochs reached 88.3 and 43.1. The reported differences were insignificant. Neither training design establishes a unique advantage of distillation. [Data ablation](../agrivlm/outputs/f08/tab_data.tex) | Keep as an efficiency study. Another optimization on these same 97 test images would add little independent evidence. |
| Context and transfer | The matched AgMMU pilot found a 9.2-point text-only loss and 6.9-point decrease in the gain from images in one prompt setting. Written context changed that pattern. [Pilot and limits](../paper_transfer_audit/PLAN.md) | Worth a separate evaluation paper if it replicates across answer formats. It would require different experiments and a separate claim. |
| Counterfactual case training | The original comparison added 0.6 open F1, p = 0.73. [Full run](../agrivlm/outputs/f13/analysis_full_run.txt) | Report the failed comparison as background. |
| CanDx | The candidate-trained model beats raw retrieval on held-out categories in all three seeds. Adding categories also changes previously correct answers with frozen weights. [Run summary](../agrivlm/outputs/f14c/analysis.txt) | Build the journal study around measured interference during updates and a method to reduce it. |

## What we know about CanDx

**New categories.** The archived five-fold experiment contains 482 images of pests, diseases, nutrient disorders and other conditions. Each category was held out of task-specific training once. Pretraining exposure is unknown. The original run used a name-overlap threshold, with three-seed means added later.

| Comparison | Observation | Interpretation |
|---|---|---|
| CanDx vs supervised fine-tuning with raw retrieved cases | 35.8% vs 15.1% naming, differences of +19.7, +23.0, +19.5 points over seeds | A reproducible benefit of this complete training and context recipe. A trained raw-case control is needed to isolate the contribution of the list. [Per-seed results](../agrivlm/outputs/f14c/per_seed_primary.txt) |
| Memory alone | 52.5% by name overlap, 44.4% exact top-1 category recall, 77.4% exact top-5 recall | The 52.5% and 44.4% measure different outcomes. The stricter category measure should lead the new recognition study. [Original analysis](../agrivlm/outputs/f14/analysis_final.txt) |
| New-category open questions | 40.8 F1 for CanDx, 31.6 for raw cases, 41.8 for full-data supervised training | A nonsignificant difference from 41.8 (p = 0.6408) leaves equivalence unresolved. The 185 open questions outside the identification heuristic scored 40.4 vs 34.2 for raw cases. Audit copied answers and question overlap. [Official scores and breakdown](../agrivlm/outputs/f14c/analysis.txt) |
| Fictitious names | +6.2, +6.6, −1.2 naming points by seed. The judge's mean effect was +2.6, p = 0.092 | Retain as an ablation. Treat its cost on familiar categories explicitly. [Seed record](../agrivlm/outputs/f14c/per_seed_primary.txt) · [Judge](../agrivlm/outputs/f14_judge/judge_analysis.txt) |
| Second backbone | Qwen2.5-VL-3B completed four folds, one seed. Naming gained 14.5 points over raw cases. Open F1 gained 4.2, p = 0.195 | Replication applies to the naming comparison on those folds. [Qwen run](../agrivlm/outputs/f14_q3b/analysis/analysis.txt) |

**Familiar categories.** The December 15 main diagnosis table displays familiar cases with the original library. The archived results also contain the same queries with the expanded library. Rows below use the same weights within each comparison.

| Model and outcome | Original library | Expanded library | Net change from displayed values |
|---|---:|---:|---:|
| CanDx, naming by overlap | 46.7 | 41.3 | −5.4 |
| CanDx, open F1 | 45.4 | 43.8 | −1.6 |
| CanDx without renaming, naming | 51.0 | 48.9 | −2.1 |
| CanDx without renaming, open F1 | 45.7 | 44.5 | −1.2 |

These rows are from sections A and B of the [three-seed output](../agrivlm/outputs/f14c/analysis.txt). The 388 familiar-image appearances are 97 images each repeated across four training folds. The 1,716 familiar-question appearances likewise come from 429 questions. Confidence intervals must preserve this dependence. A net decline of 5.4 points could hide more than 5.4 points of newly introduced errors if the update also repaired some mistakes.

## What the new manuscript must correct

1. **Audit the fine-tuning comparison first.** The new-only update trains on non-validation training images from the held-out categories. The naming analysis then includes all 482 novel items, which include training images from those categories. Its 66.6% figure mixes fitted and held-out observations. Recompute every method on the same untouched test images, report the number of overlaps and keep the old figure historical. The 47.9 vs 41.4 open F1 comparison uses official test questions and needs its own paired, clustered analysis. [Update selection](../agrivlm/future/14_candx/seqft_sets.py) · [Analysis](../agrivlm/future/14_candx/analysis_e.py) · [Results](../agrivlm/outputs/f14e/analysis.txt)
2. **Remove query-dependent enrolment.** The earlier single-photo experiment uses the true query category to select an extra photo from that category alone. This simulates targeted assistance. In the new study, freeze one collection of support photos for every query at a release. Add all new categories together. The original full-memory comparison already draws from an all-category training pool. [Memory construction](../agrivlm/future/14_candx/candidates.py)
3. **Account for everything the expert supplies.** CanDx retrieves labelled question–answer turns in addition to names and photos. Evaluate photo plus label, photo plus label and example answers, and raw cases separately. Record their annotation and storage costs. The existing code includes validation images in the memory even when they are excluded from gradient updates. The next calibration set must be disjoint from training, retrieval, feature fitting and selection. [Original setup](../agrivlm/paper_dx/setup.tex) · [Memory format](../agrivlm/paper_dx/method.tex)
4. **Control label ambiguity.** The folds contain case variants such as `Tea_red_leaf_spot` and `tea_red_leaf_spot`. Review canonical crop–condition IDs and aliases before any new split. Preserve the old spellings when reproducing the historical run. Keep evaluation-only aliases mined from test answers out of prompts, training and the new primary score. [Original folds](../agrivlm/outputs/f14/folds.json) · [Name extraction](../agrivlm/src/agrivlm/cct.py)
5. **State the scope of each claim.** Report answer overlap separately from expert-confirmed correctness. Demonstrate any claim about retained performance with the same model before and after expansion. The original conformal rule escalated every case. Keep it in the historical comparison only. The proposed bound concerns newly introduced errors on previously correct old cases. It says nothing about the overall safety of a diagnosis.

## Closest published work and threats to novelty

| Existing contribution | What our comparison needs to establish |
|---|---|
| RAR retrieves and ranks visual candidates. RAP retrieves editable concepts for multimodal assistants. [RAR](https://arxiv.org/abs/2403.13805) · [RAP, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Hao_RAP_Retrieval-Augmented_Personalization_for_Multimodal_Large_Language_Models_CVPR_2025_paper.pdf) | Candidate prompts and editable memory have precedents. Measure what happens to old outputs under a specified series of library additions. |
| VCPC studies incremental plant recognition. A 2026 study in the target journal also calibrates plant disease prototypes. BiMC calibrates visual and textual prototypes without further training. [VCPC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12312506/) · [Plant prototype calibration](https://doi.org/10.1016/j.aiia.2026.07.005) · [BiMC, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Chen_Enhancing_Few-Shot_Class-Incremental_Learning_via_Training-Free_Bi-Level_Modality_Calibration_CVPR_2025_paper.pdf) | Compete against incremental approaches and a strong frozen-feature method under the same label budget. Track which individual cases break across releases. |
| Negative flips are established in model updates. Margin preservation is already a training objective. A recent agent-memory preprint studies retrieval competition. [Yan et al., CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Yan_Positive-Congruent_Training_Towards_Regression-Free_Model_Updates_CVPR_2021_paper.pdf) · [Ricci et al., AAAI 2026 code](https://github.com/miccunifi/negative_flip_MPT) · [Hu et al., preprint](https://arxiv.org/abs/2604.27003) | Isolate an index change with fixed weights and show the value of selecting the memory view before decoding. |
| Extreme Value Machines model local margins. Neyman–Pearson classification uses held-out scores to limit one error type. [Rudd et al.](https://arxiv.org/abs/1506.06112) · [Tong et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/) | Compare with a global margin under identical calibration and a learned global router. Test how much local information adds. Credit the order-statistic bound to prior work. |
| DARC already tunes the incremental-class bias under an empirical base-risk constraint for degraded support. HyCal combines cosine and Mahalanobis distances. [DARC implementation](https://github.com/Arong-gong/DARC-FSCIL) · [HyCal implementation](https://github.com/EJLEE5826/HyCal-CIL) | Treat DARC as a direct challenge to any generic claim about limiting old-class risk. Isolate whether a per-query switching rule improves on a single bias and whether one budget across releases changes what is protected. |

**Novelty hypothesis.** The contribution to test is estimating which new reference classes tend to displace correct old matches, then using those estimates to select a library view under a cumulative error budget. The study combines this decision with a paired audit of downstream answers. Establishing priority requires a final literature check, especially on regression-aware continual learning, risk-controlled updates and retrieval interference. Avoid priority claims based on this search alone.

## Venue choice

Target an original research article in *Artificial Intelligence in Agriculture*. Its decision-support and agricultural AI scope fits the question, and its recent incremental plant-recognition article sets a relevant comparison. Review current submission terms and publication costs with the authors before submission. [Scope](https://www.keaipublishing.com/en/journals/artificial-intelligence-in-agriculture/) · [Author guide](https://www.keaipublishing.com/en/journals/artificial-intelligence-in-agriculture/guide-for-authors/)

Reserve *Computers and Electronics in Agriculture* for a version with a separately collected, documented author field study. Its scope explicitly treats experiments on previously published data as preliminary and asks authors to collect data under controlled, reported conditions. [Editorial scope](https://www.sciencedirect.com/journal/computers-and-electronics-in-agriculture/about/aims-and-scope)
